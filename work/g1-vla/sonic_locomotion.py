"""GEAR-SONIC waypoint locomotion: 30 Hz planned poses, 50 Hz G1 tokens."""
import math
import os
import numpy as np
import onnxruntime as ort
import mujoco as mj
from sonic_controller import SonicBody, sonic_session


class SonicWalkBody(SonicBody):
    def __init__(self, model, data, arms):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.force_spinning_stop", "1")
        use_cuda = os.environ.get('G1_SONIC_DEVICE') == 'cuda'
        super().__init__(model, data, arms, session_options=options, use_cuda=use_cuda)
        self.planner = sonic_session('planner_sonic.onnx', options, use_cuda)
        self.encoder = sonic_session('model_encoder.onnx', options, use_cuda)
        self.providers = {name: session.get_providers()[0] for name, session in
                          [('planner', self.planner), ('encoder', self.encoder), ('decoder', self.decoder)]}

    def reset(self, pos):
        super().reset(pos)
        self.plan = None
        self.plan_time = 0.

    def sample_plan(self, seconds):
        index = np.clip(np.asarray(seconds)*30., 0., len(self.plan)-1)
        low = index.astype(int)
        high = np.minimum(low+1,len(self.plan)-1)
        weight = (index-low)[:,None]
        a,b = self.plan[low],self.plan[high]
        result = a*(1-weight)+b*weight
        # Quaternions may change sign between neighboring frames.
        sign = np.where((a[:,3:7]*b[:,3:7]).sum(axis=1)>0,1.,-1.)[:,None]
        quat = a[:,3:7]*(1-weight)+b[:,3:7]*weight*sign
        result[:,3:7] = quat/np.linalg.norm(quat,axis=1,keepdims=True)
        return result

    def replan(self, velocity, yaw):
        if self.plan is None:
            frame = np.r_[self.d.qpos[:7],self.d.qpos[self.q]]
            context = np.tile(frame,(4,1))
        else:
            context = self.sample_plan(self.d.time-self.plan_time+np.arange(4)/30.)
        forward,side,turn = velocity
        c,s = math.cos(yaw),math.sin(yaw)
        speed = math.hypot(forward,side)
        direction = np.array([c*forward-s*side,s*forward+c*side,0.])/max(speed,1e-6)
        face = yaw+turn*.9
        moving = speed>.04 or abs(turn)>.1
        inputs = dict(context_mujoco_qpos=context[None].astype('f'),
                      target_vel=np.array([max(.26,speed) if moving else -1.],'f'),
                      mode=np.array([int(moving)],'int64'),
                      movement_direction=direction[None].astype('f'),
                      facing_direction=np.array([[math.cos(face),math.sin(face),0.]],'f'),
                      height=np.array([-1.],'f'),random_seed=np.array([123],'int64'),
                      has_specific_target=np.zeros((1,1),'int64'),
                      specific_target_positions=np.zeros((1,4,3),'f'),
                      specific_target_headings=np.zeros((1,4),'f'),
                      allowed_pred_num_tokens=np.array([[1]*6+[0]*5],'int64'))
        poses,count = self.planner.run(None,inputs)
        self.plan = poses[0,:int(count.item())]
        self.plan_time = self.d.time

    def advance_velocity(self, velocity):
        rot = self.d.body('pelvis').xmat.reshape(3,3)
        yaw = math.atan2(rot[1,0],rot[0,0])
        age = self.d.time-self.plan_time
        if self.plan is None or age>=.24-1e-6:
            self.replan(velocity,yaw)
        times = self.d.time-self.plan_time+np.arange(10)*.10
        poses = self.sample_plan(times)
        angles = poses[:,7:][:,self.to_lab]
        speeds = (self.sample_plan(times+.02)[:,7:][:,self.to_lab]-angles)*50.
        c,s = math.cos(yaw),math.sin(yaw)
        heading_inverse = np.array([[c,s,0],[-s,c,0],[0,0,1]])
        matrix = np.empty(9)
        six = np.empty((10,3,2))
        for i,quat in enumerate(poses[:,3:7]):
            mj.mju_quat2Mat(matrix,quat)
            six[i] = heading_inverse @ matrix.reshape(3,3)[:,:2]
        obs = np.zeros((1,1751),'f')
        obs[0,4:644] = np.concatenate((angles.ravel(),speeds.ravel(),six.ravel()))
        token = self.encoder.run(None,{'obs_dict':obs})[0][0]
        self.advance_token(dict(motion_token=token,left_hand_joints=np.zeros(7),right_hand_joints=np.zeros(7)))
