"""Torque-level simulated Unitree G1 with NVIDIA's decoupled WBC."""
from collections import deque
from pathlib import Path
import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

WBC = Path(__file__).resolve().parent / 'wbc'


class BodyControl:
    def __init__(self, m, d, arms, *, decoupled=True):
        self.m, self.d, self.arms = m, d, arms
        self.ik = mj.MjData(m)
        self.wrists = [m.body(side + '_wrist_yaw_link').id for side in ('left', 'right')]
        if decoupled:
            config = yaml.safe_load((WBC/'settings.yaml').read_text())
            self.rest = np.r_[config['default_angles'], np.zeros(14)]
            self.kp = np.r_[config['kps'], np.full(14, 95.)]
            self.kd = np.r_[config['kds'], np.full(14, 2.)]
            self.cmd_scale = np.array(config['cmd_scale'])
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.nets = [ort.InferenceSession(str(WBC/(name+'.onnx')), options, providers=['CPUExecutionProvider'])
                         for name in ('Balance','Walk')]
        joint_ids = m.actuator_trnid[:,0]
        self.q, self.v = m.jnt_qposadr[joint_ids], m.jnt_dofadr[joint_ids]
        assert len(set(self.q)) == 29
        self.box_q = m.joint('parcel_free').qposadr[0]
        self.hull = m.geom('parcel_body').id
        self.pads = [m.geom(side+'_palm_pad').id for side in ('left','right') if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,side+'_palm_pad')>=0]
        self.feet = [[m.geom(f'{side}_sole_{i}').id for i in range(4)] for side in ('left','right')]
        bench_names = ('Workshop bench top', 'Lab island top') if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'Workshop bench top') >= 0 else ('bench_0','bench_1')
        self.benches = [m.geom(name).id for name in bench_names]

    def reset(self, pos):
        m,d = self.m,self.d
        mj.mj_resetData(m,d)
        d.qpos[:3] = pos
        d.qpos[3:7] = [2**-.5,0,0,2**-.5]
        d.qpos[self.q] = self.rest
        d.qpos[self.box_q:self.box_q+7] = [3,-2.116,.801,2**-.5,0,0,2**-.5]
        mj.mj_forward(m,d)
        d.qpos[2] += .001 - np.min(self.clearance())
        mj.mj_forward(m,d)
        self.target = self.rest.copy()
        self.wrist_correction = np.zeros(14)
        self.action = np.zeros(15)
        self.history = deque([np.zeros(86)]*6,maxlen=6)
        self.elapsed = 0.
        self.ticks = 0
        self.held_s = self.placed_s = 0.
        self.ever_held = False
        self.held = self.delivered = False
        self.contacts = [False,False]

    def clearance(self):
        feet = np.array(self.feet)
        return (self.d.geom_xpos[feet,2]-self.m.geom_size[feet,0]).min(axis=1)

    def arm_target(self, goals, rotations=None):
        m,d = self.m,self.ik
        d.qpos[:] = self.d.qpos
        for _ in range(8):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            for i,(sid,q,v,bounds) in enumerate(self.arms):
                jp,jr = np.zeros((3,m.nv)),np.zeros((3,m.nv))
                mj.mj_jacSite(m,d,jp,jr,sid)
                J,err = jp[:,v], goals[i]-d.site_xpos[sid]
                if rotations is not None:
                    cur = d.site_xmat[sid].reshape(3,3)
                    err = np.r_[err,.035*np.cross(cur.T,rotations[i].T).sum(axis=0)]
                    J = np.vstack([J,.07*jr[:,v]])
                delta = J.T @ np.linalg.solve(J@J.T + .001*np.eye(len(err)),err)
                d.qpos[q] = np.clip(d.qpos[q]+np.clip(delta,-.12,.12),*bounds.T)
        return d.qpos[self.q[15:]].copy()

    def align_wrist_targets(self, arm_prior, waist, poses):
        """Reconcile the decoded pelvis-frame wrist poses with the arm joint predictions."""
        m, d = self.m, self.ik
        d.qpos[:] = self.d.qpos
        d.qpos[self.q[12:15]] = waist
        d.qpos[self.q[15:]] = arm_prior
        pelvis = self.d.body('pelvis')
        basis = pelvis.xmat.reshape(3, 3)
        # A 10 cm lever arm gives the orientation residual units of metres.
        rotation_weight = .10
        posture_weight = .006
        regularizer = .00015 * np.eye(7)
        for i, (wrist, arm, pose) in enumerate(zip(self.wrists, self.arms, poses)):
            _, q, v, bounds = arm
            prior = arm_prior[7*i:7*i+7]
            goal = pelvis.xpos + basis @ np.asarray(pose[:3])
            # The model decoder returns the first two rows of a rotation matrix.
            rows = np.asarray(pose[3:]).reshape(2, 3)
            rotation = basis @ np.vstack((rows, np.cross(*rows)))
            best = prior.copy()
            best_cost = np.inf
            for iteration in range(16):
                mj.mj_kinematics(m, d)
                error = goal - d.xpos[wrist]
                delta_rotation = rotation @ d.xmat[wrist].reshape(3, 3).T
                quat = np.empty(4)
                angle = np.empty(3)
                mj.mju_mat2Quat(quat, np.ascontiguousarray(delta_rotation).ravel())
                mj.mju_quat2Vel(angle, quat, 1.)
                residual = np.r_[error, rotation_weight * angle]
                bias = prior - d.qpos[q]
                cost = residual @ residual + posture_weight**2 * (bias @ bias)
                if cost < best_cost:
                    best, best_cost = d.qpos[q].copy(), cost
                if iteration == 15 or (np.linalg.norm(error) < .0005 and np.linalg.norm(angle) < .005):
                    break
                mj.mj_comPos(m, d)
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mj.mj_jacBody(m, d, jp, jr, wrist)
                jac = np.vstack((jp[:, v], rotation_weight * jr[:, v]))
                system = jac.T @ jac + regularizer
                rhs = jac.T @ residual + posture_weight**2 * bias
                step = np.linalg.solve(system, rhs)
                blocked = ((d.qpos[q] <= bounds[:, 0] + 1e-6) & (step < 0)) | (
                    (d.qpos[q] >= bounds[:, 1] - 1e-6) & (step > 0))
                if blocked.any():
                    free = ~blocked
                    step[:] = 0.
                    step[free] = np.linalg.solve(system[np.ix_(free, free)], rhs[free])
                d.qpos[q] = np.clip(d.qpos[q] + np.clip(step, -.20, .20), *bounds.T)
            d.qpos[q] = best
        return d.qpos[self.q[15:]].copy()

    def stock_arm_target(self, arm_prior, waist, poses, dt):
        aligned = self.align_wrist_targets(arm_prior, waist, poses)
        # Blend the redundant predictions. Limit only the added correction so a
        # new inference chunk cannot swing the hand abruptly across the rim.
        desired = .35 * (aligned - arm_prior)
        increment = -np.expm1(-dt / .08) * (desired - self.wrist_correction)
        self.wrist_correction += np.clip(increment, -1.5 * dt, 1.5 * dt)
        limits = self.m.jnt_range[self.m.actuator_trnid[15:, 0]]
        return np.clip(arm_prior + self.wrist_correction, *limits.T)

    def lower(self, velocity, height, rpy):
        d = self.d
        gravity = -d.xmat[self.m.body('pelvis').id].reshape(3,3)[2]
        obs = np.r_[velocity*self.cmd_scale,height,rpy,.5*d.qvel[3:6],gravity,
                    d.qpos[self.q]-self.rest,.05*d.qvel[self.v],self.action]
        self.history.append(obs)
        net = self.nets[int(np.linalg.norm(velocity)>.05)]
        self.action = net.run(None,{net.get_inputs()[0].name:np.concatenate(self.history)[None].astype('f')})[0][0]
        self.target[:15] = self.rest[:15]+.25*self.action

    def advance(self, velocity, height, rpy, arm_angles, duration):
        m,d = self.m,self.d
        self.elapsed += duration
        end = round(self.elapsed/m.opt.timestep)
        self.target[15:] = arm_angles
        while self.ticks < end:
            if self.ticks%10 == 0:
                self.lower(velocity,height,rpy)
            torque = self.kp*(self.target-d.qpos[self.q])-self.kd*d.qvel[self.v]
            d.ctrl[:] = np.clip(torque,*m.actuator_ctrlrange.T)
            mj.mj_step(m,d)
            self.ticks += 1
            touched = set()
            for contact in d.contact:
                if self.hull in contact.geom and contact.efc_address>=0 and contact.dist<=0:
                    touched.update(contact.geom)
            self.contacts = [g in touched for g in self.pads]
            z = d.qpos[self.box_q+2]
            lifted = all(self.contacts) and not touched.intersection(self.benches) and z>.851
            self.held_s = self.held_s+m.opt.timestep if lifted else 0.
            self.held = self.held_s>=.4
            self.ever_held |= self.held
            placed = self.ever_held and self.benches[1] in touched and not any(self.contacts)
            self.placed_s = self.placed_s+m.opt.timestep if placed else 0.
            self.delivered |= self.placed_s>=.4
        mj.mj_forward(m,d)
