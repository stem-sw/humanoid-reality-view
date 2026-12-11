"""Isaac Sim 6.1 local physics service. The only step input is a vector of joint targets."""
from contextlib import suppress
import base64
import io
import json
import os
from pathlib import Path
import socket
import sys
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
SOCKET=Path(os.environ.get('G1_ISAAC_SOCKET', str(Path(os.environ.get('XDG_RUNTIME_DIR','/tmp'))/'g1-isaac-physx.sock')))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'width':480,'height':320,
                   'create_new_stage':False,'extra_args':['--/app/asyncRendering=false','--/persistent/physics/numThreads=1']})
import omni.usd
import omni.physx as px
import omni.physics.tensors as tensors
from pxr import PhysxSchema, PhysicsSchemaTools, UsdUtils, UsdPhysics

DT=.002
DEX3=os.environ.get("G1_HAND")=="dex3"
APPLE=os.environ.get('G1_SCENE')=='apple'
LIVING=os.environ.get('G1_SCENE')=='living'
sys.path.insert(0,str(HERE.parent/'g1-rv'))
from apple_desk import START, PLATE, PLATE_RADIUS
from living_room import START as LIVING_START
spawn=START if APPLE else (3,-2.116,.801)
ctx=omni.usd.get_context()
if not ctx.open_stage(str(HERE/('g1_dex3_living.usdc' if LIVING else 'g1_dex3_apple.usdc' if APPLE else 'g1_dex3_carton.usdc' if DEX3 else ('g1_dex1.usdc' if os.environ.get('G1_SOLID_BOX')=='1' else 'g1_dex1_carton.usdc')))):raise RuntimeError('Cannot open G1 USD stage')
stage=ctx.get_stage()
if LIVING:
    # The living-room viewer consumes the PhysX tensor state directly.
    import carb.settings
    settings=carb.settings.get_settings()
    settings.set_bool(px.bindings._physx.SETTING_UPDATE_TO_USD,False)
    settings.set_bool(px.bindings._physx.SETTING_UPDATE_VELOCITIES_TO_USD,False)
px_scene=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/physics'))
px_scene.CreateEnableGPUDynamicsAttr(False);px_scene.CreateBroadphaseTypeAttr('MBP')
px_scene.CreateTimeStepsPerSecondAttr(500)
pelvis=stage.GetPrimAtPath('/World/G1/pelvis')
root=PhysxSchema.PhysxArticulationAPI.Apply(pelvis)
root.CreateEnabledSelfCollisionsAttr(DEX3);root.CreateSolverPositionIterationCountAttr(16);root.CreateSolverVelocityIterationCountAttr(4)
if DEX3:
    # Preserve the legacy body's collision filters while permitting thumb/finger/palm contact.
    links=[p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/G1/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    def hand_side(name):
        return name.split('_')[0] if '_hand_' in name or name.endswith('wrist_yaw_link') else None
    for i,p in enumerate(links):
        side=hand_side(p.GetName())
        excluded=[q.GetPath() for q in links[i+1:] if not (side and side==hand_side(q.GetName()))]
        if excluded:UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel().SetTargets(excluded)
for prim in stage.Traverse():
    if prim.GetTypeName()=='PhysicsRevoluteJoint':
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(.01)
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        collision=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(.003);collision.CreateRestOffsetAttr(0.)
if not LIVING:
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath('/World/parcel')).CreateThresholdAttr(0.)
stageid=UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
sim=px.get_physx_simulation_interface()
sim.attach_stage(stageid)
sim.simulate(DT,0.);sim.fetch_results()
view=tensors.create_simulation_view('numpy',stage_id=stageid,backend='physx')
view.set_subspace_roots('/')
robot=view.create_articulation_view('/World/G1/pelvis')
parcel=view.create_rigid_body_view('/World/parcel')
assert robot.count==parcel.count==1,(robot.count,parcel.count)
names=robot.shared_metatype.dof_names
finger_names=[f'{side}_dex1_finger_joint_{i}' for side in ('left','right') for i in (1,2)]
if DEX3:
    from dex3.model import FINGERS, joint_specs
    finger_names=FINGERS
    bounds,max_effort=map(np.asarray,joint_specs())
finger_ids=[names.index(name) for name in finger_names]
indices=np.array([0],dtype=np.int32)
pairs=set()
def contact_event(headers,data):
    for h in headers:
        pair=tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)))
        if not any('/World/parcel/' in p for p in pair):continue
        if h.type==px.bindings._physx.ContactEventType.CONTACT_LOST:pairs.discard(pair)
        else:pairs.add(pair)
subscription=None if LIVING else sim.subscribe_contact_report_events(contact_event)
def transform(raw):return [*raw[:3],raw[6],*raw[3:6]]
class Session:
    def reset(self,msg):
        self.order=np.array([names.index(n) for n in msg['names']])
        assert len(set(self.order))==29 and len(names)==29+len(finger_names)
        self.closed=np.zeros(2,dtype=bool)
        self.prev_signal=None
        self.signal=np.array([10.,0.,10.,0.])
        self.finger_target=np.zeros(14) if DEX3 else np.full(4,.0245)
        self.switches=np.zeros((2,2),dtype=int)
        self.kp,self.kd,self.limit=[np.asarray(msg[k]) for k in ('kp','kd','limit')]
        self.rest=np.asarray(msg['rest']);self.elapsed=0.;self.ticks=0;self.held_s=0.;self.placed_s=0.;self.ever=False
        root_q=np.array([[3,-2.56,.7852,0,0,2**-.5,2**-.5]],'f')
        if LIVING:root_q[0]=[*LIVING_START,0,0,0,1]
        robot.set_root_transforms(root_q,indices);robot.set_root_velocities(np.zeros((1,6),'f'),indices)
        self.effort=np.zeros((1,len(names)),'f');angles=self.effort.copy();angles[0,self.order]=self.rest;angles[0,finger_ids]=self.finger_target
        if APPLE:
            demo=json.loads((HERE.parent/'g1-rv/apple_initial_pose.json').read_text())['joints']
            angles[0,self.order]=demo[:22]+demo[29:36]
            angles[0,finger_ids]=demo[22:29]+demo[36:]
        robot.set_dof_positions(angles,indices);robot.set_dof_velocities(self.effort,indices)
        robot.set_dof_actuation_forces(self.effort,indices)
        parcel.set_transforms(np.array([[*spawn,0,0,2**-.5,2**-.5]],'f'),indices)
        parcel.set_velocities(np.zeros((1,6),'f'),indices);pairs.clear()
        return self.state()
    def contacts(self):
        paths=[p for pair in pairs for p in pair]
        supports=[any(p.endswith('bench_'+str(i)) for p in paths) for i in (0,1)]
        if APPLE:
            supports=[any(supports),any('_apple_plate' in p for p in paths)]
        return [any(side+('_hand_' if DEX3 else '_dex1_') in p and p.endswith('_collision') for p in paths) for side in ('left','right')], supports
    def drive_hands(self, signal):
        current=np.asarray(signal,dtype=float)
        if current.shape!=(4,) or not np.isfinite(current).all():raise ValueError("Invalid hand signals")
        if self.prev_signal is not None:
            close=(current[::2]<5)&(self.prev_signal[::2]>=5)
            release=(current[1::2]>.5)&(self.prev_signal[1::2]<=.5)
            self.closed[close]=True
            self.closed[release]=False
            self.switches[:,0]+=close;self.switches[:,1]+=release
        self.prev_signal=current.copy()
        self.signal=current
    def digits(self):
        return [any('/'+name.replace('joint','link')+'/' in p for pair in pairs for p in pair) for name in finger_names]
    def state(self):
        return dict(engine='Isaac Sim 6.1.0 / PhysX',t=self.ticks*DT,
                    root=transform(robot.get_root_transforms()[0].tolist()),
                    vel=robot.get_root_velocities()[0].tolist(),
                    q=robot.get_dof_positions()[0,self.order].tolist(),
                    dq=robot.get_dof_velocities()[0,self.order].tolist(),
                    box=transform(parcel.get_transforms()[0].tolist()),contacts=self.contacts()[0],
                    finger_target_rad=self.finger_target.tolist() if DEX3 else None, finger_q=robot.get_dof_positions()[0,finger_ids].tolist(),finger_signal=self.signal.tolist(),
                    finger_closed=self.closed.tolist(),hand_events=self.switches.tolist(),
                    finger_contacts=self.digits(),
                    tables=self.contacts()[1],held_s=self.held_s,ever_held=self.ever,placed_s=self.placed_s)
    def step(self,msg):
        target=np.asarray(msg['target']);n=int(msg['n'])
        if target.shape!=(29,) or not np.isfinite(target).all() or not 1<=n<=10:raise ValueError('Invalid PhysX action')
        if msg.get('signal') is not None:self.drive_hands(msg['signal'])
        goal=np.repeat(np.where(self.closed,-.020,.0245),2)
        if msg.get('closure') is not None:
            closure=np.asarray(msg['closure'],dtype=float)
            if closure.shape!=(2,) or not np.isfinite(closure).all():raise ValueError("Invalid Dex1 aperture")
            goal=np.repeat(.0245-.0445*np.clip(closure,0,1),2)
            self.closed=closure>=.5
        if DEX3:
            requested=np.asarray(msg.get('hand_joints'),dtype=float)
            if requested.shape!=(14,) or not np.isfinite(requested).all():raise ValueError("Expected 14 Dex3 joint angles")
            self.finger_target=np.clip(requested,*bounds.T)
        kp, kd = self.kp, self.kd
        if msg.get('bimanual_arm_tracking'):
            kp, kd = kp.copy(), kd.copy()
            kp[15:], kd[15:] = 75., 2.8
            if 'leg_kp' in msg:
                gains=np.asarray([msg['leg_kp'],msg['leg_kd']],dtype=float)
                if gains.shape!=(2,15) or not np.isfinite(gains).all() or (gains<=0).any():
                    raise ValueError('Invalid walking servo gains')
                kp[:15],kd[:15]=gains
        for _ in range(n):
            if not DEX3:self.finger_target+=np.clip(goal-self.finger_target,-.2*DT,.2*DT)
            positions=robot.get_dof_positions()[0];velocities=robot.get_dof_velocities()[0]
            pos=positions[finger_ids];speed=velocities[finger_ids]
            if DEX3:
                self.effort[0,finger_ids]=np.clip(8.*(self.finger_target-pos)-.45*speed,-max_effort,max_effort)
            else:self.effort[0,finger_ids]=np.clip(1500*(self.finger_target-pos)-19*speed,-20.,20.)
            q=positions[self.order];dq=velocities[self.order]
            self.effort[0,self.order]=np.clip(kp*(target-q)-kd*dq,-self.limit,self.limit)
            robot.set_dof_actuation_forces(self.effort,indices)
            return self.state()
class Cameras:
    def __init__(self):
        import omni.replicator.core as rep
        self.rep=rep
        self.products={}
        self.sensors={}
        rep.orchestrator.set_capture_on_play(False)
        names={'rgb0','rgb2','rgb4','rgb6','stereo_left','stereo_right','left_wrist','right_wrist'}
        for prim in stage.Traverse():
            name=prim.GetName()
            if name in names:
                product=rep.create.render_product(str(prim.GetPath()),(480,320))
                self.products[name]=product
                sensor=rep.annotators.get('rgb');sensor.attach(product);self.sensors[name]=sensor
        assert set(self.products)==names
    def read(self):
        from PIL import Image
        px.get_physx_interface().update_transformations(False,True,True,False)
        self.rep.orchestrator.step(rt_subframes=1,delta_time=0.)
        frames={}
        for name,sensor in self.sensors.items():
            rgb=np.asarray(sensor.get_data())
            if rgb.shape[:2]!=(320,480) or not rgb[:,:,:3].any():raise RuntimeError('Missing Isaac RGB '+name)
            out=io.BytesIO();Image.fromarray(rgb[:,:,:3]).save(out,'JPEG',quality=94)
            frames[name]=base64.b64encode(out.getvalue()).decode()
        return frames

session=Session()
cameras=None
if __name__=='__main__':
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        SOCKET.unlink(missing_ok=True);listener.bind(str(SOCKET));SOCKET.chmod(0o600);listener.listen(1)
        print('ISAAC READY',len(names),'DOF',stageid,flush=True)
        while True:
            client,_=listener.accept()
            with suppress(ConnectionResetError, BrokenPipeError),client,client.makefile('rwb') as stream:
                for line in stream:
                    try:
                        msg=json.loads(line)
                        if msg['op']=='reset':out=session.reset(msg)
                        elif msg['op']=='step':out=session.step(msg)
                        elif msg['op']=='cameras':
                            if cameras is None:cameras=Cameras()
                            out=cameras.read()
                        else:raise ValueError('Unknown request')
                    except Exception as exc:
                        traceback.print_exc();out={'error':repr(exc)}
                    stream.write(json.dumps(out,allow_nan=False).encode()+b'\n');stream.flush()
