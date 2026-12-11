"""Local interactive G1 simulation with a closed-loop GR00T policy and an independent NVS viewer."""
import base64
import json
import math
import os
import ipaddress
import hmac
import secrets
import subprocess
from http.cookies import SimpleCookie, CookieError
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, urlsplit
from orbit_view import OrbitView

import base_g1
import cv2
import mujoco as mj
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "g1-rv"))
from scene import DATA, H, W, VH, VW, SIZES, axes, model
from capture import objects
from contact_control import BodyControl
from splat import Splat
from track import detect, fit

PUBLIC = HERE.parents[1] / "outputs/g1_command_dashboard"
POLICY = "http://127.0.0.1:18717"
PORT = int(os.environ.get("G1_DASHBOARD_PORT","18718"))
events = queue.Queue()
shared = {"status": {"mode":"loading", "ready":False}, "image":{}, "stamp":0}
lock = threading.Lock()

living_orbit = None
DT = 1/30
DEFAULT_VIEW = (17,14,2.9,0,-.06)

def update_living_visuals(model, data):
    # These buffers mirror the PhysX state and are used only for drawing.
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    mj.mj_camlight(model, data)

def jpeg(rgb):
    ok, data = cv2.imencode(".jpg",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:raise RuntimeError("Image encoding failed")
    return data.tobytes()

def ask_policy(observation):
    t=time.monotonic()
    r=requests.post(POLICY,json=observation,timeout=(3,45))
    if not r.ok: raise RuntimeError(r.json().get("error",r.reason))
    out=r.json()
    a=np.asarray(out["actions"],dtype=float)
    if a.shape!=(40,23) or not np.isfinite(a).all(): raise ValueError("Invalid policy actions")
    return a,(time.monotonic()-t)*1000

def euler_matrix(angles,sequence="xyz"):
    quat=np.empty(4);mat=np.empty(9)
    mj.mju_euler2Quat(quat,np.asarray(angles,dtype=float),sequence)
    mj.mju_quat2Mat(mat,quat)
    return mat.reshape(3,3)

class Lab:
    def __init__(self, *, threaded_view=False):
        self.sonic=os.environ.get('G1_WBC')=='sonic'
        self.living=os.environ.get('G1_SCENE')=='living'
        self.apple=os.environ.get('G1_SCENE')=='apple'
        self.dex3=os.environ.get('G1_HAND')=='dex3'
        self.m=model(policy_cameras=True, dynamics=True, dex3=self.dex3, apple=self.apple, living=self.living, dex1=os.environ.get('G1_PHYSICS')=='isaac' and not self.dex3,
                     open_carton=os.environ.get('G1_PHYSICS')=='isaac' and os.environ.get('G1_SOLID_BOX')!='1')
        self.d=mj.MjData(self.m);self.viewdata=mj.MjData(self.m)
        self.sensor=mj.Renderer(self.m,height=H,width=W)
        if not threaded_view:self.init_view_renderer()
        schema=json.loads((HERE/"carry_schema.json").read_text())
        joints={self.m.joint(i).name.replace("_joint","").replace("_","").lower():i for i in range(self.m.njnt)}
        self.state_joints=[self.m.jnt_qposadr[joints[n.split(".")[0][1:].lower()]] for n in schema["features"]["observation.state"]["names"]]
        self.arm=[]
        for side in ("left","right"):
            ids=[i for i in range(self.m.njnt) if self.m.joint(i).name.startswith(side+"_") and any(k in self.m.joint(i).name for k in ("shoulder","elbow","wrist"))]
            self.arm.append((self.m.site(side+"_grip").id,self.m.jnt_qposadr[ids],self.m.jnt_dofadr[ids],self.m.jnt_range[ids]))
        self.tool_frames=None
        self.engine="MuJoCo"
        self.native_rgb=os.environ.get("G1_SENSOR")=="isaac" and os.environ.get("G1_PHYSICS")=="isaac"
        self.native_frames={}
        if os.environ.get("G1_PHYSICS")=="isaac":
            sys.path.insert(0,str(HERE.parent/"g1-isaac"))
            from bridge import IsaacBody
            if self.sonic:
                import sonic_controller
                self.sonic_policy=sonic_controller
                if self.living:
                    from sonic_locomotion import SonicWalkBody
                    self.body=SonicWalkBody(self.m,self.d,self.arm)
                else:self.body=sonic_controller.SonicBody(self.m,self.d,self.arm)
            else:
                self.body=IsaacBody(self.m,self.d,self.arm)
            frames=json.loads((HERE.parent/'g1-isaac/dex1/tcp.json').read_text())
            self.tool_frames=[frames[side] for side in ('left','right')]
            self.engine="Isaac Sim 6.1 · PhysX"
        else:
            self.body=BodyControl(self.m,self.d,self.arm)
        roots=[self.m.body(k).id for k in ("pelvis",*SIZES)]
        self.m.geom_group[:]=np.isin(self.m.body_rootid[self.m.geom_bodyid],roots)
        self.policy_render=mj.MjvOption()
        # Reserve group 2 for printed tags. The tracker sees them. Policy cameras do not.
        for idx in range(self.m.ngeom):
            name=self.m.geom(idx).name or ''
            if self.apple and (name in ('bench_0','bench_edge_0') or name.startswith(('leg_0_', 'apple_plate'))):
                self.m.geom_group[idx]=1
            if name.startswith('tag'):
                self.m.geom_group[idx]=2
        self.policy_render.geomgroup[2]=0
        self.only_actors=mj.MjvOption();self.only_actors.geomgroup[:]=0;self.only_actors.geomgroup[1:3]=1;self.only_actors.sitegroup[:]=0
        p=cv2.aruco.DetectorParameters();p.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX;p.cornerRefinementWinSize=2
        self.det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),p)
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None;self.epoch=0;self.view=DEFAULT_VIEW;self.camera_dirty=True
        self.ready=False;self.health_check=0;self.base_ready=False;self.base_health=0;self.reset()
    def init_view_renderer(self):
        self.observer=mj.Renderer(self.m,height=VH,width=VW)
        detail_start = None
        if self.living:
            with np.load(DATA / "living_object_details.npz") as bundle:
                points = bundle["points"]
                detail_start = int(bundle["coarse_count"])
        else:
            points = np.load(DATA / "gaussians.npy")
        if self.apple:
            # Remove the previous surveyed worktable. Composite the new desk and plate at their calibrated poses.
            x,y,z=points[:,:3].T
            former_desk=(abs(x-3)<.47)&(abs(y+1.9)<.33)&(z>.012)&(z<.75)
            points=points[~former_desk]
        atlas = DATA / "living_floor_texture.npz" if self.living else None
        self.gpu=Splat(points,spatial=self.living,floor_atlas=atlas,detail_start=detail_start)
        if self.living:
            from model_occlusion import ModelOcclusion
            self.gpu.actor_occlusion=ModelOcclusion(self.m,self.gpu.depth,VW,VH,self.gpu.f)

    def reset(self):
        self.epoch+=1
        self.body.reset([3.,-2.56,.79])
        self.object_start_z=float(self.d.qpos[self.body.box_q+2])
        self.bilateral=None
        self.base_mode=False;self.base_action=None;self.ego_history=deque(maxlen=12)
        self.held=False;self.delivered=False
        self.assist_origin=None;self.assist_time=0.
        self.use_reflex=False;self.reach_steps=0;self.command_start=0.
        self.simtime=0.;self.stepcount=0;self.chunks=0;self.latency=None
        self.command="";self.mode="idle";self.error="";self.actions=deque()
        self.est=[None,None];self.seen=[0,0];self.images={};self.sensor_dirty=True;self.camera_dirty=True
        self.last_vel=[0.,0.,0.];self.viewer_updates=0
        self.place_objects();mj.mj_forward(self.m,self.d)
    def place_objects(self):
        cart=[5,-3.65+1.56*(1-math.cos(self.simtime*.38)),.205]
        objects(self.m,self.d,{"cart":(cart,np.pi/2)})
    def controls(self):
        while True:
            try: name,p=events.get_nowait()
            except queue.Empty:break
            if name=="view":
                self.view=p;self.camera_dirty=True
            elif name=="reset":self.reset()
            elif name=="goal" and self.living:
                self.set_goal(p)
            elif name=="walk" and self.living:
                if self.mode in ("done","error"):self.reset()
                if self.sonic and self.goal is None:
                    from living_room import WALK_DISTANCE
                    self.set_goal([float(self.start_xy[0]+WALK_DISTANCE),float(self.start_xy[1])])
                else:self.mode="walking"
            elif name=="stop":
                self.epoch+=1;self.mode="paused";self.actions.clear()
            elif name in ("bimanual","bimanual_retreat"):
                from bimanual_lift import BimanualLift
                retreat=name=="bimanual_retreat"
                if retreat and self.mode=="picked" and self.bilateral and not self.bilateral.retreat:
                    self.bilateral.enable_retreat()
                else:
                    self.reset()
                    self.bilateral=BimanualLift(self,retreat=retreat)
                self.command="양손으로 들고 후진" if retreat else "양손 균형 들기"
                self.mode="bimanual"
            elif name=="assist":
                self.base_mode=False;self.base_action=None
                self.use_reflex=False;self.epoch+=1;self.actions.clear();self.command="마커 기반 양손 들기";self.error=""
                if not self.seen[0] or self.est[0] is None:
                    self.mode="error";self.error="상자 마커가 보이지 않아. 장면을 초기화한 뒤 다시 시도해 줘."
                else:
                    self.assist_origin=self.est[0].copy();self.assist_time=0.;self.mode="assist"
            elif name in ("command","pick_command","base_command"):
                self.bilateral=None
                self.base_mode=name=="base_command"
                self.body.wrist_correction.fill(0.)
                self.ego_history.clear();self.base_action=None
                if self.base_mode:
                    if not hasattr(self.body,'closure'):
                        self.mode="error";self.error="순정 G1 모드는 Isaac 장면에서 실행할 수 있어.";continue
                    if not self.sonic:self.ego_history.append((self.stepcount,jpeg(self.render_sensor("stereo_left"))))
                self.use_reflex=name=="pick_command";self.reach_steps=0;self.command_start=self.simtime
                self.epoch+=1;self.command=p;self.mode="running";self.error="";self.actions.clear()
                self.sensor_dirty=True
    def render_sensor(self,name,data=None):
        if self.native_rgb:return self.native_frames[name]
        self.sensor.update_scene(self.d if data is None else data,camera=name,scene_option=None if name.startswith("rgb") else self.policy_render)
        return self.sensor.render()
    def observe(self):
        if self.native_rgb:self.native_frames=self.body.cameras()
        mj.mj_forward(self.m,self.d)
        frames=[];cams=[]
        for k in (0,2,4,6):
            key=f"rgb{k}";cid=self.m.camera(key).id
            frames.append(self.render_sensor(key))
            cams.append(np.r_[self.d.cam_xpos[cid],self.d.cam_xmat[cid].ravel()])
        obs=detect(frames,cams,self.det)
        self.est=[fit(o,last,True,.205 if j==1 else None) for j,(o,last) in enumerate(zip(obs,self.est))]
        self.seen=[len({tuple(a[2]) for a in o}) for o in obs]
        if self.apple:
            from apple_desk import estimate_apple
            samples=[(im,c[:3],c[3:].reshape(3,3),84.) for im,c in zip(frames,cams)]
            for name in ('stereo_left','stereo_right','left_wrist','right_wrist'):
                cam=self.d.camera(name)
                samples.append((self.render_sensor(name).copy(),cam.xpos.copy(),cam.xmat.copy().reshape(3,3),
                                self.m.cam_fovy[self.m.camera(name).id]))
            self.est[0],self.seen[0]=estimate_apple(samples,self.est[0])
        head=np.hstack([self.render_sensor("stereo_"+s) for s in ("left","right")])
        self.images={"head":jpeg(head),"left_wrist":jpeg(self.render_sensor("left_wrist")),"right_wrist":jpeg(self.render_sensor("right_wrist"))}
        self.sensor_dirty=False
    def render_view(self,qpos,estimates,pose,heading=None,*,use_floor=True):
        a,e,r,pan,up=pose;a,e=np.deg2rad([a,e])
        if heading is not None:a+=heading
        target=qpos[:3]+[0,0,.08]+np.array([-np.sin(a)*pan,np.cos(a)*pan,up])
        if heading is not None:target[:2]+=.38*np.array([np.cos(heading),np.sin(heading)])
        offset=r*np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
        if heading is not None:
            from living_navigation import FLOOR
            # Keep the camera inside the two furnished walls, at the same orbit radius.
            scale=1.
            if offset[0]<0:scale=min(scale,(target[0]-FLOOR[0]-.60)/-offset[0])
            if offset[1]>0:scale=min(scale,(FLOOR[3]-.25-target[1])/offset[1])
            if scale<1.:
                offset[:2]*=max(.025,scale)
                offset[2]=math.sqrt(max(0.,r*r-offset[:2]@offset[:2]))
        p=target+offset
        xy=axes(target-p);rot=np.column_stack((xy[:3],xy[3:],np.cross(xy[:3],xy[3:])))
        q=np.empty(4);mj.mju_mat2Quat(q,rot.ravel())
        d=self.viewdata;d.qpos[:]=qpos
        parcel,cart=estimates
        box_adr=self.body.box_q
        pos,yaw=(parcel[:3],parcel[3]) if parcel is not None else ([0,0,-5],0)
        d.qpos[box_adr:box_adr+7]=[*pos,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        objects(self.m,d,{"cart":(cart[:3],cart[3]) if cart is not None else ([0,0,-5],0)})
        mid=self.m.body("observer").mocapid[0];d.mocap_pos[mid]=p;d.mocap_quat[mid]=q
        if self.living:
            update_living_visuals(self.m, d)
        else:
            mj.mj_forward(self.m,d)
        self.observer.update_scene(d,camera="external",scene_option=self.only_actors)
        img=self.observer.render()
        if self.living:
            return jpeg(self.gpu.draw(p,rot,img,actor_data=d,use_floor=use_floor))
        self.observer.enable_depth_rendering();z=self.observer.render();self.observer.disable_depth_rendering()
        return jpeg(self.gpu.draw(p,rot,img,z))
    def view_frame(self,source=None):
        source=self.d if source is None else source
        image=self.render_view(source.qpos,self.est,self.view)
        with lock:
            shared["image"]={"view":image,**self.images};shared["stamp"]+=1
        self.camera_dirty=False;self.viewer_updates+=1
    def step(self,a=None):
        d=self.d
        if self.sonic:
            self.body.advance_token(a)
            self.simtime=d.time
            self.stepcount+=1
            self.held=self.body.held
            self.delivered=self.body.delivered
            self.sensor_dirty=self.camera_dirty=True
            self.place_objects()
            if d.qpos[2]<.36 or d.body('pelvis').xmat[8]<.45:
                self.mode='error'
                self.error='로봇이 균형을 잃어 정지했어.'
                self.actions.clear()
            return
        mrot=d.xmat[self.m.body("pelvis").id].reshape(3,3)
        yaw=np.arctan2(mrot[1,0],mrot[0,0])
        rot=euler_matrix([0,0,yaw])
        if hasattr(self.body,'closure'):
            self.body.closure=None;self.body.waist=None
        if self.base_mode and a is not None:
            self.base_action=a
            if self.dex3:self.body.hand_joints=[*a['left_hand'],*a['right_hand']]
            else:self.body.closure=base_g1.target_closure(a).tolist()
            joints=self.m.actuator_trnid[:,0]
            self.body.waist=np.clip(a["waist"],*self.m.jnt_range[joints[12:15]].T)
            v=np.clip(a["navigate_command"],[-.55,-.55,-1.2],[.55,.55,1.2])
            height=float(np.clip(a["base_height_command"][0],.55,.8));rpy=np.zeros(3)
            arm_prior=np.clip(np.r_[a["left_arm"],a["right_arm"]],*self.m.jnt_range[joints[15:]].T)
            arm=self.body.stock_arm_target(arm_prior,self.body.waist,
                                           (a["left_wrist_eef_9d"],a["right_wrist_eef_9d"]),DT)
        elif a is None:
            # This explicit camera-marker grasp test bypasses the VLA.
            x,y,z,boxyaw=self.assist_origin
            fwd=np.array([np.cos(boxyaw),np.sin(boxyaw),0.])
            left=np.array([-fwd[1],fwd[0],0.])
            center=np.array([x,y,z])
            goal_xy=(center-.344*fwd)[:2]
            xy=np.clip(2.4*(rot[:2,:2].T@(goal_xy-d.qpos[:2])),-.25,.35)
            err=np.arctan2(np.sin(boxyaw-yaw),np.cos(boxyaw-yaw))
            v=np.r_[xy,np.clip(2*err,-.4,.4)]
            ramp=lambda start,span:np.clip((self.assist_time-start)/span,0,1)
            span=.22-.105*ramp(5,1.4)
            center-=.09*(1-ramp(.4,1.3))*fwd
            center[2]+=.018+.16*ramp(7.4,1.8)
            arm=self.body.arm_target([center+span*left,center-span*left])
            height,rpy=.74,np.zeros(3)
            self.assist_time+=DT
        else:
            v=np.clip(a[:3],[-.55,-.55,-1.2],[.55,.55,1.2])
            height=np.clip(a[6],.55,.8);rpy=np.clip(a[3:6],-.4,.4)
            goals=[d.qpos[:3]+rot@a[k:k+3] for k in (7,13)]
            orientations=[rot@euler_matrix(a[k:k+3]) for k in (10,16)]
            if self.tool_frames:
                torso=d.body('torso_link');basis=torso.xmat.reshape(3,3)
                for i,(tool,offset) in enumerate(zip(self.tool_frames,(7,13))):
                    # Dataset EE -> wrist -> IK site at the geometric grasp point.
                    wrist=basis@euler_matrix(a[offset+3:offset+6],tool['euler'])@np.asarray(tool['tool_rotation']).T
                    measured=torso.xpos+basis@(a[offset:offset+3]-np.array(tool['bias']))
                    goals[i]=measured+wrist@(self.m.site_pos[self.arm[i][0]]-tool['offset'])
                    orientations[i]=wrist
            arm=self.body.arm_target(goals,orientations)
            if self.use_reflex:
                # Hand off only after successive policy targets reach for opposite box faces.
                if self.seen[0] and self.est[0] is not None:
                    center=self.est[0][:3]
                    side=rot[:,1]
                    errors=[np.linalg.norm(g-(center+sign*.16*side)) for g,sign in zip(goals,(1,-1))]
                    reaching=max(errors)<.175 and (goals[0]-goals[1])@side>.15
                    self.reach_steps=self.reach_steps+1 if reaching else 0
                else:self.reach_steps=0
                if self.reach_steps>=6 and self.chunks>=2:
                    self.assist_origin=self.est[0].copy();self.assist_time=0.
                    self.actions.clear();self.mode="assist"
                elif self.simtime-self.command_start>=20:
                    self.mode="error";self.actions.clear();self.error="20초 안에 모델의 양손 목표가 상자 양쪽에 도달하지 못했어."
        if hasattr(self.body,'hand_input'):
            self.body.hand_input=None if a is None or self.base_mode else np.asarray(a[19:23]).tolist()
        self.body.advance(v,height,rpy,arm,DT)
        self.simtime=d.time;self.stepcount+=1;self.last_vel=v.tolist()
        if self.base_mode and self.stepcount%12==4:
            self.ego_history.append((self.stepcount,jpeg(self.render_sensor("stereo_left"))))
        self.held=self.body.held;self.delivered=self.body.delivered
        self.place_objects();self.sensor_dirty=True;self.camera_dirty=True
        if d.qpos[2]<.36 or mrot[2,2]<.45:
            self.mode="error";self.error="로봇이 균형을 잃어 정지했어.";self.actions.clear()
        elif a is None and self.assist_time>=11:
            self.mode="picked" if self.body.held else "error"
            if not self.body.held:self.error="들기 종료 시점에 양손 파지 조건을 충족하지 못했어."
    def tick(self):
        self.controls()
        if self.future and self.future.done():
            completed=self.future;self.future=None
            if self.request_epoch==self.epoch and self.mode=="running":
                try:
                    chunk,self.latency=completed.result();self.chunks+=1;self.actions.extend(chunk[:12])
                except Exception as exc:self.mode="error";self.error=str(exc)
        if not self.sonic and not self.ready and time.monotonic()>self.health_check:
            self.health_check=time.monotonic()+2
            try:self.ready=requests.get(POLICY,timeout=.25).ok
            except requests.RequestException:pass
        if time.monotonic()>self.base_health:
            self.base_health=time.monotonic()+5
            try:self.base_ready=requests.get(self.sonic_policy.URL if self.sonic else base_g1.URL,timeout=.3).ok
            except requests.RequestException:self.base_ready=False
        if self.mode=="running" and self.actions:
            for _ in range(min(3,len(self.actions))):
                if self.mode=="running":self.step(self.actions.popleft())
        if self.mode=="bimanual":
            for _ in range(3):
                advanced=self.bilateral.tick()
                self.simtime=self.d.time
                self.stepcount+=int(advanced)
                self.held=self.body.held
                self.sensor_dirty=self.camera_dirty=True
                if not advanced:
                    self.error=self.bilateral.err
                    self.mode="error" if self.error else ("retreated" if self.bilateral.retreat else "picked")
                    break
        if self.mode=="assist":
            for _ in range(3):
                if self.mode=="assist":self.step()
        if self.sensor_dirty:self.observe()
        if self.mode=="running" and (self.base_ready if self.base_mode else self.ready) and not self.actions and self.future is None:
            req={k:base64.b64encode(b).decode() for k,b in self.images.items()}
            req.update(command=self.command,joints=self.d.qpos[self.state_joints].tolist())
            fn=ask_policy
            if self.sonic:
                req=self.sonic_policy.observation(self,jpeg(self.render_sensor("stereo_left")));fn=self.sonic_policy.ask
            elif self.base_mode:
                req=base_g1.observation(self,jpeg(self.render_sensor("stereo_left")));fn=base_g1.ask
            self.request_epoch=self.epoch;self.future=self.pool.submit(fn,req)
        if self.camera_dirty:self.view_frame()
        if self.delivered and self.mode=="running":self.mode="done";self.epoch+=1;self.actions.clear()
        with lock:
            shared["status"]=dict(scene="apple" if self.apple else "box",initial_object_z=self.object_start_z,engine=self.engine,sensor_renderer="Isaac RTX" if self.native_rgb else "MuJoCo OpenGL",mode=self.mode,ready=self.base_ready if self.sonic else self.ready,base_ready=self.base_ready,command=self.command,error=self.error,steps=self.stepcount,
                chunks=self.chunks,ms=self.latency,sim_s=self.simtime,held=self.held,delivered=self.delivered,seen=self.seen,
                bilateral_phase=self.bilateral.state if self.bilateral else None,
                box_retreat_cm=self.bilateral.retreat_cm() if self.bilateral else None,
                tilt_deg=getattr(self.bilateral,"tilt",None),balanced_hold_s=getattr(self.bilateral,"stable",None),
                pick_assisted=self.use_reflex or self.bilateral is not None,contacts=self.body.contacts,box_z=float(self.d.qpos[self.body.box_q+2]),
                floor_mm=(1000*self.body.clearance()).tolist(),held_s=self.body.held_s,
                wbc=("후진 보행 WBC" if self.bilateral and self.bilateral.move_start is not None else "GEAR-SONIC v1.1" if self.sonic else "Decoupled WBC"),decoder_ms=getattr(self.body,"decode_ms",None),
                policy="Bilateral grasp controller" if self.bilateral else self.sonic_policy.MODEL if self.sonic else "nvidia/GR00T-N1.7-3B" if self.base_mode or self.dex3 else "RoboColosseum/g1-carry-box-gr00t-n1.7",
                wrist_error_cm=base_g1.wrist_error_cm(self,self.base_action) if self.base_action and self.base_mode else None,
                hand_type="Dex3-1" if self.dex3 else "Dex1",stock_action=self.base_action,closure_target=getattr(self.body,"closure",None),hand=getattr(self.body,'hand',None),base=self.d.qpos[:3].tolist(),speed=self.last_vel,stamp=shared["stamp"],view=self.view)
    def loop(self):
        while True:
            t=time.monotonic();self.tick();time.sleep(max(.004,.10-(time.monotonic()-t)))
class LivingWalk(Lab):
    """Render a frozen pose while SONIC and Isaac advance the next four control steps."""
    def __init__(self):
        super().__init__(threaded_view=True)
        global living_orbit
        self.orbit=OrbitView(self.view,self.init_view_renderer,self.render_view)
        living_orbit=self.orbit
        self.camera_state=mj.MjData(self.m)
        self.ring_pixels = np.empty((8, H, W, 3), dtype=np.uint8)
        self.ring_cameras = []
        for i in range(8):
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = self.m.camera(f"rgb{i}").id
            self.ring_cameras.append(camera)
        self.marker_workers=ThreadPoolExecutor(max_workers=3)
        self.ring_detectors=[cv2.aruco.ArucoDetector(self.det.getDictionary(),self.det.getDetectorParameters())
                             for _ in range(8)]

    def reset(self):
        from living_room import FOLLOW_VIEW, START
        super().reset()
        self.view=FOLLOW_VIEW
        if hasattr(self,"orbit"):self.orbit.reset(FOLLOW_VIEW)
        self.start_xy=self.d.qpos[:2].copy()
        self.end_walk=None
        self.route=[]
        self.goal=None
        self.nav_message=""
        self.travel=0.
        self.captured_time=None
        self.cart_views=0
        self.walk_arm=np.array([.08,.16,0,.58,0,0,0, .08,-.16,0,.58,0,0,0])
        self.camera_dirty=True

    def place_objects(self,data=None,simtime=None):
        data=self.d if data is None else data
        simtime=self.simtime if simtime is None else simtime
        # A kinematic cart passes the robot on its right without touching the walking lane.
        position=[max(4.45,6.12-.14*simtime), .62, .205]
        pose = (position,np.pi)
        objects(self.m,data,{"cart":pose})

    def capture_ring(self,simtime):
        data=self.camera_state
        self.place_objects(data,simtime)
        update_living_visuals(self.m, data)
        detections=[]
        tiles=[]
        cameras=[]
        for index, camera in enumerate(self.ring_cameras):
            if self.native_rgb:
                image = self.render_sensor(f"rgb{index}", data)
            else:
                # Geometry is identical in these synchronized views. Headlights
                # follow the camera, so both must be updated between renders.
                if index == 0:
                    self.sensor.update_scene(data, camera=camera)
                else:
                    mj.mjv_updateCamera(self.m, data, camera, self.sensor.scene)
                    mj.mjv_makeLights(self.m, data, self.sensor.scene)
                image = self.sensor.render(out=self.ring_pixels[index])
            tiles.append(image)
            cam=data.camera(camera.fixedcamid)
            cameras.append(np.r_[cam.xpos,cam.xmat.ravel()])
            detections.append(self.marker_workers.submit(detect,[tiles[-1]],[cameras[-1]],self.ring_detectors[index]))
        observations=[row for job in detections for row in job.result()[1]]
        detected_origins={tuple(row[2]) for row in observations}
        visible=[i for i,cam in enumerate(cameras) if tuple(cam[:3]) in detected_origins]
        self.cart_views=len(visible)
        self.est[1]=fit(observations,self.est[1],True,.205) if observations else None
        thumbs=[cv2.resize(tile,(336,224),interpolation=cv2.INTER_AREA) for tile in tiles]
        strip=np.vstack([np.hstack(thumbs[:4]),np.hstack(thumbs[4:])])
        self.images={"ring":jpeg(strip),"ring_mask":bytes([sum(1<<i for i in visible)])}
        self.captured_time=simtime

    def set_goal(self,goal):
        from living_navigation import plan
        try:
            route=plan(tuple(self.d.qpos[:2]),tuple(goal))
        except ValueError as exc:
            self.nav_message=str(exc)
            return
        if self.mode=="error":
            self.nav_message="처음으로를 눌러 보행 자세를 복원해 줘."
            return
        self.goal=list(goal)
        self.route=route
        self.end_walk=None
        self.last_progress=self.simtime
        self.best_distance=float("inf")
        self.nav_message=""
        self.mode="walking"

    def navigate(self):
        xy=self.d.qpos[:2]
        delta=np.array(self.route[0])-xy
        distance=np.linalg.norm(delta)
        if len(self.route)>1 and distance<.10:
            self.route.pop(0)
            self.best_distance=float("inf")
            delta=np.array(self.route[0])-xy
            distance=np.linalg.norm(delta)
        final=len(self.route)==1
        if final and distance<(.12 if self.sonic else .09) and self.end_walk is None:self.end_walk=self.simtime
        if self.end_walk is not None:
            if distance>.16:
                self.end_walk=None
            else:
                return np.zeros(3)
        if distance<self.best_distance-.04:
            self.last_progress=self.simtime
            self.best_distance=distance
        if self.simtime-self.last_progress>14.:
            self.mode="error"
            self.error="목표에 가까워지지 않아 보행을 중단했어."
            return np.zeros(3)
        yaw=self.yaw()
        angle=math.atan2(delta[1],delta[0])-yaw
        angle=math.atan2(math.sin(angle),math.cos(angle))
        speed=min(.32,max(.13,distance*.8))
        lateral=np.clip(speed*math.sin(angle),-.14,.14)
        forward=speed*max(0.,math.cos(angle))
        turn=np.clip(1.3*angle,-.62,.62)
        ramp=np.clip((self.simtime-.45)/.5,0,1)
        return np.array([forward,lateral,turn])*ramp

    def yaw(self):
        heading=self.d.body('pelvis').xmat.reshape(3,3)
        return math.atan2(heading[1,0],heading[0,0])

    def walk_step(self):
        from living_room import WALK_DISTANCE
        distance=self.d.qpos[0]-self.start_xy[0]
        t=self.d.time
        if self.goal is not None:
            velocity=self.navigate()
        else:
            if self.end_walk is None and distance>=WALK_DISTANCE:self.end_walk=t
            speed=.32*np.clip((t-.60)/.65,0,1)
            if self.end_walk is not None:speed*=max(0.,1.-(t-self.end_walk)/.45)
            turn=np.clip(-1.2*self.yaw()-.8*(self.d.qpos[1]-self.start_xy[1]),-.45,.45)
            velocity=np.array([speed,0.,turn if speed>.05 else 0.])
        prev=self.d.qpos[:2].copy()
        if self.sonic:self.body.advance_velocity(velocity)
        else:self.body.advance(velocity,.76,np.zeros(3),self.walk_arm,.02)
        self.travel+=float(np.linalg.norm(self.d.qpos[:2]-prev))
        self.simtime=self.d.time
        self.stepcount+=1
        if self.d.qpos[2]<.45 or self.d.body('pelvis').xmat[8]<.65 or (self.goal is None and self.simtime>18):
            self.mode="error"
            self.error="보행을 중단했어요. 처음부터 다시 재생할 수 있어요."
        elif self.end_walk is not None and self.simtime-self.end_walk>=1.25:
            self.mode="done"

    def advance_frame(self):
        for _ in range(4):
            self.walk_step()
            if self.mode!="walking":break

    def tick(self):
        self.controls()
        now=self.simtime
        new_pose=now!=self.captured_time
        self.view=self.orbit.pose
        if new_pose:
            self.camera_state.qpos[:]=self.d.qpos
        status=dict(scene="living",wbc="GEAR-SONIC v1.1" if self.sonic else "Decoupled WBC",
                    sonic_providers=self.body.providers if self.sonic else {},
                    mode=self.mode,sim_s=now,distance=float(np.linalg.norm(self.d.qpos[:2]-self.start_xy)),
                    feet_cm=(100*self.body.clearance()).tolist(),view=self.view,error=self.error,
                    xy=self.d.qpos[:2].tolist(),yaw=self.yaw(),goal=self.goal,route=list(self.route),
                    nav_message=self.nav_message,travel=self.travel)
        motion=self.pool.submit(self.advance_frame) if self.mode=="walking" else None
        try:
            if new_pose:
                self.capture_ring(now)
                self.orbit.update(self.camera_state.qpos,self.est,self.images,now)
            with lock:
                if new_pose:
                    shared["image"]=self.images
                    shared["stamp"]+=1
                shared["status"]=dict(status,cart_views=self.cart_views,stamp=shared["stamp"])
        finally:
            if motion is not None:motion.result()

    def loop(self):
        deadline=time.monotonic()
        while True:
            self.tick()
            now=time.monotonic()
            if self.mode=="walking":
                deadline=max(deadline+.08,now-.24)
            else:
                deadline=now if self.simtime!=self.captured_time else now+.10
            time.sleep(max(0.,deadline-now))

def dashboard_addresses():
    return [os.environ.get("G1_DASHBOARD_HOST", "127.0.0.1")]

def access_key():
    path = Path.home()/".local/state/g1-reality/access-key"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path.read_text().strip()
    with os.fdopen(fd,"w") as file:
        value=secrets.token_urlsafe(24)
        file.write(value)
    return value

def registered_windows_peer(address):
    path = Path.home()/".local/state/g1-reality/windows-node"
    try:
        node_id = path.read_text().strip()
        result = subprocess.run(["tailscale","whois","--json",address], capture_output=True,
                                text=True,timeout=3,check=True)
        identity = json.loads(result.stdout)["Node"]
        return bool(node_id and node_id == identity["StableID"])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return False

class API(BaseHTTPRequestHandler):
    def allowed(self, *, entry=False):
        addr=self.server.server_address[0]
        host=self.headers.get("Host","")
        valid_hosts={f"{addr}:{PORT}"}
        if addr=="127.0.0.1":
            valid_hosts.add(f"localhost:{PORT}")
        if host not in valid_hosts or self.headers.get("Origin") not in (None,"http://"+host):
            self.reply(403,"text/plain",b"Invalid dashboard origin")
            return False
        if addr=="127.0.0.1":
            return True
        token=self.server.access_key
        windows_session = None
        if PORT==18722 and ipaddress.ip_address(addr) in ipaddress.ip_network("100.64.0.0/10"):
            peer = self.client_address[0]
            windows_session = hmac.digest(token.encode(),f"windows:{PORT}:{peer}".encode(),"sha256").hex()
        windows_login = (entry and self.path=="/windows" and windows_session is not None
                         and registered_windows_peer(peer))
        if windows_login or (entry and secrets.compare_digest(self.path.encode(),("/join/"+token).encode())):
            self.send_response(303)
            self.send_header("Location","/")
            cookie = "g1_windows="+windows_session if windows_login else "g1_access="+token
            self.send_header("Set-Cookie",cookie+"; HttpOnly; SameSite=Lax; Path=/")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            return False
        cookies=SimpleCookie()
        try:
            cookies.load(self.headers.get("Cookie",""))
        except CookieError:
            pass
        if windows_session and "g1_windows" in cookies and secrets.compare_digest(cookies["g1_windows"].value.encode(),windows_session.encode()):
            return True
        if "g1_access" in cookies and secrets.compare_digest(cookies["g1_access"].value.encode(),token.encode()):
            return True
        self.reply(403,"text/plain; charset=utf-8","실행 로그의 대시보드 접속 링크를 열어 주세요.".encode())
        return False

    def log_message(self,*args):pass
    def reply(self,status,mime,data,headers=None):
        self.send_response(status);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store")
        for key,value in (headers or {}).items():self.send_header(key,str(value))
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        if not self.allowed(entry=True):return
        path=self.path.split("?")[0]
        if path=="/floor" and os.environ.get("G1_SCENE")=="living":
            from living_navigation import FLOOR,FIXTURES,MARGIN
            return self.reply(200,"application/json",json.dumps(dict(bounds=FLOOR,fixtures=FIXTURES,margin=MARGIN,layout="living")).encode())
        if path=="/":
            page="living.html" if os.environ.get("G1_SCENE")=="living" else "index.html"
            return self.reply(200,"text/html; charset=utf-8",(PUBLIC/page).read_bytes())
        if path=="/frame/orbit" and living_orbit:
            try:after=int(parse_qs(urlsplit(self.path).query).get("after",["-1"])[0])
            except ValueError:return self.reply(400,"text/plain",b"Invalid sequence")
            seq,frame=living_orbit.latest(after)
            if frame is None or seq==after:return self.reply(204,"text/plain",b"")
            return self.reply(200,"image/jpeg",frame["view"],{"X-View-Sequence":seq})
        if path=="/status":
            with lock:status=dict(shared["status"])
            if living_orbit:
                status["view"]=living_orbit.pose
                status["bird_view"]=living_orbit.heading_relative
                status["floor_texture"]=living_orbit.floor_texture
                status["ring_stamp"]=status.get("stamp",0)
                status["stamp"]=living_orbit.sequence
            return self.reply(200,"application/json",json.dumps(status).encode())
        with lock:
            frames=shared["image"]
            image=frames.get(path.removeprefix("/frame/")) if path!="/frame/ring_mask" else None
        if path=="/frame/ring" and "ring" in frames:
            return self.reply(200,"image/jpeg",frames["ring"],{"X-Cart-Mask":frames["ring_mask"][0]})
        if path in ("/frame/living","/frame/view") and living_orbit:
            _,frames=living_orbit.latest()
            if not frames:return self.reply(503,"text/plain",b"Waiting for first view")
            image=frames["view"]
        if path=="/frame/living" and "ring" in frames:
            # Both JPEGs belong to one immutable publication, including during simultaneous requests.
            view=frames["view"]
            return self.reply(200,"application/octet-stream",len(view).to_bytes(4,"big")+frames["ring_mask"]+view+frames["ring"])
        if image:return self.reply(200,"image/jpeg",image)
        self.reply(404,"text/plain",b"Not available")
    def do_POST(self):
        try:
            if not self.allowed():return
            if self.headers.get_content_type()!="application/json":raise ValueError("JSON required")
            size=int(self.headers["Content-Length"])
            if not 0<size<4096:raise ValueError("Invalid request")
            payload=json.loads(self.rfile.read(size));name=self.path.strip("/")
            living=os.environ.get("G1_SCENE")=="living"
            if living and name not in ("walk","view","stop","reset","goal","floor_texture"):raise ValueError("거실 보행 화면에서 지원하지 않는 명령입니다.")
            if os.environ.get("G1_HAND")=="dex3" and name in ("command","pick_command","assist"):
                raise ValueError("Dex3-1 장면에서는 순정 GR00T를 실행해 줘.")
            if name in ("command","pick_command","base_command"):
                p=payload["text"].strip()
                if not 0<len(p)<=400:raise ValueError("명령은 1~400자로 입력해 줘.")
            elif name in ("bimanual","bimanual_retreat") and os.environ.get("G1_WBC")=="sonic" and os.environ.get("G1_SCENE")!="apple":p=None
            elif name=="floor_texture" and living_orbit:
                enabled=payload.get("enabled")
                if type(enabled) is not bool:raise ValueError("바닥 텍스처 설정값을 확인해 줘.")
                living_orbit.set_floor_texture(enabled)
                return self.reply(202,"application/json",b'{"accepted":true}')
            elif name=="goal" and living:
                p=np.asarray(payload["xy"],dtype=float)
                if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError("올바른 지도 위치를 선택해 줘.")
                p=p.tolist()
            elif name=="walk" and living:p=None
            elif name=="view":
                p=np.asarray(payload["pose"],float)
                if p.shape!=(5,) or not np.isfinite(p).all():raise ValueError("Invalid viewpoint")
                p=[float(p[0]%360),float(np.clip(p[1],-12,86)),float(np.clip(p[2],.65,9)),float(np.clip(p[3],-4,4)),float(np.clip(p[4],-1.5,3))]
            elif name in ("stop","reset","assist"):p=None
            else:raise ValueError("Unknown control")
            if name=="view" and living_orbit:living_orbit.orbit(p,heading_relative=payload.get("bird_view") is True)
            else:events.put((name,p))
            self.reply(202,"application/json",b'{"accepted":true}')
        except (KeyError,ValueError,TypeError,AttributeError) as exc:self.reply(400,"application/json",json.dumps({"error":str(exc)}).encode())
if __name__=="__main__":
    token=access_key()
    for addr in dashboard_addresses():
        server=ThreadingHTTPServer((addr,PORT),API)
        server.access_key=token
        print(f"Dashboard: http://{addr}:{PORT}" + ("/" if addr == "127.0.0.1" else "/join/" + token), flush=True)
        threading.Thread(target=server.serve_forever,daemon=True).start()
    (LivingWalk() if os.environ.get("G1_SCENE")=="living" else Lab()).loop()
