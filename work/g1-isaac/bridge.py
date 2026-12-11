"""Feed live Isaac articulation state to the dashboard's cameras, IK and GR00T WBC."""
import base64
import cv2
import json
import os
import socket
from pathlib import Path
import numpy as np
import mujoco as mj
from contact_control import BodyControl

class IsaacBody(BodyControl):
    def __init__(self,m,d,arms, *, decoupled=True):
        super().__init__(m,d,arms,decoupled=decoupled)
        self.connection=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.connection.settimeout(20)
        self.connection.connect(os.environ.get('G1_ISAAC_SOCKET',str(Path(os.environ.get('XDG_RUNTIME_DIR','/tmp'))/'g1-isaac-physx.sock')))
        self.living_walk = os.environ.get("G1_SCENE") == "living"
        self.dex3=os.environ.get("G1_HAND")=="dex3"
        if self.dex3:from dex3.model import FINGERS
        else:from dex1.model import FINGERS
        self.finger_q=[m.joint(name).qposadr[0] for name in FINGERS]
        self.stream=self.connection.makefile('rwb')
    def request(self,op,**fields):
        self.stream.write(json.dumps(dict(op=op,**fields),allow_nan=False).encode()+b'\n');self.stream.flush()
        s=json.loads(self.stream.readline())
        if 'error' in s:raise RuntimeError(s['error'])
        return s
    def cameras(self):
        frames=self.request('cameras')
        return {name:cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(raw),np.uint8),1),cv2.COLOR_BGR2RGB)
                for name,raw in frames.items()}
    def call(self,op,**fields):
        s=self.request(op,**fields)
        d=self.d
        d.qpos[:7]=s['root'];d.qpos[self.q]=s['q'];d.qpos[self.box_q:self.box_q+7]=s['box']
        d.qvel[self.v]=s['dq'];d.qvel[:3]=s['vel'][:3];d.time=s['t']
        d.qpos[self.finger_q]=s['finger_q']
        self.hand={k:s[k] for k in ('finger_q','finger_closed','finger_signal','hand_events','finger_contacts','tables','ever_held','placed_s')}
        self.hand['box_xyz']=s['box'][:3]
        if self.dex3:self.hand['finger_target_rad']=s['finger_target_rad']
        mj.mj_kinematics(self.m,d)
        R=d.xmat[self.m.body('pelvis').id].reshape(3,3)
        d.qvel[3:6]=R.T@np.array(s['vel'][3:])
        self.contacts=s['contacts'];self.held_s=s['held_s'];self.held=self.held_s>=.4
        self.ever_held=s['ever_held'];self.delivered=s['placed_s']>=.4
        # The living walk reads link and collision-shape poses from kinematics.
        # Its physics step already ran in Isaac and its cameras have separate data.
        if not self.living_walk:
            mj.mj_forward(self.m,d)
    def reset(self,pos):
        self.hand_joints=[0.]*14 if self.dex3 else None
        self.hand_input=None
        self.closure=None
        self.waist=None
        super().reset(pos)
        self.call('reset',names=[self.m.joint(j).name for j in self.m.actuator_trnid[:,0]],
                  kp=self.kp.tolist(),kd=self.kd.tolist(),rest=self.rest.tolist(),limit=self.m.actuator_ctrlrange[:,1].tolist())
    def advance(self,velocity,height,rpy,arm_angles,duration):
        self.elapsed+=duration;end=round(self.elapsed/.002)
        self.target[15:]=arm_angles
        while self.ticks<end:
            if self.ticks%10==0:self.lower(velocity,height,rpy)
            if self.waist is not None:self.target[12:15]=self.waist
            n=min(end-self.ticks,10-self.ticks%10)
            self.call('step',target=self.target.tolist(),n=n,signal=self.hand_input,closure=self.closure,hand_joints=self.hand_joints)
            self.ticks+=n
