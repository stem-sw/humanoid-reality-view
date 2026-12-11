"""Sim-side observation and actuator mapping for the stock REAL_G1 policy."""
import base64
import numpy as np
import requests

URL='http://127.0.0.1:18719'
SIDES=('left','right')

def closures_from_positions(q):
    return np.clip((.0245-np.asarray(q).reshape(2,2).mean(axis=1))/.0445,0,1)

def finger_posture(side, closure):
    # REAL_G1's four index/middle flexion axes are mirrored. The Dex1 has one aperture.
    sign=-1 if side=='left' else 1
    return [sign*1.5*closure]*4+[0.,-sign*.7*closure,-sign*.7*closure]

def target_closure(action):
    return np.clip([sign*np.mean(action[side+'_hand'][:4])/1.5 for side,sign in zip(SIDES,(-1,1))],0,1)

def wrist_error_cm(lab, action):
    pelvis = lab.d.body('pelvis')
    basis = pelvis.xmat.reshape(3, 3).T
    distances = []
    for side in SIDES:
        wrist = lab.d.body(side + '_wrist_yaw_link')
        actual = basis @ (wrist.xpos - pelvis.xpos)
        goal = action[side + '_wrist_eef_9d'][:3]
        distances.append(float(100 * np.linalg.norm(actual - goal)))
    return distances

def observation(lab,now):
    d=lab.d
    pelvis=d.body('pelvis');basis=pelvis.xmat.reshape(3,3).T
    state={'waist':d.qpos[lab.body.q[12:15]].tolist()}
    q=lab.body.hand['finger_q']
    measured=None if lab.dex3 else closures_from_positions(q)
    for i,side in enumerate(SIDES):
        wrist=d.body(side+'_wrist_yaw_link')
        eef=np.r_[basis@(wrist.xpos-pelvis.xpos),(basis@wrist.xmat.reshape(3,3))[:2].ravel()]
        state[side+'_wrist_eef_9d']=eef.tolist()
        state[side+'_hand']=q[i*7:(i+1)*7] if lab.dex3 else finger_posture(side,measured[i])
        state[side+'_arm']=d.qpos[lab.arm[i][1]].tolist()
    wanted=max(0,lab.stepcount-20)
    prev=min(lab.ego_history,key=lambda item:abs(item[0]-wanted))[1] if lab.ego_history else now
    return dict(state=state,command=lab.command,ego_now=base64.b64encode(now).decode(),ego_prev=base64.b64encode(prev).decode())

def ask(observation):
    import time
    t=time.monotonic()
    resp=requests.post(URL,json=observation,timeout=(3,45));resp.raise_for_status()
    actions=resp.json()['actions']
    if len(actions)!=40 or any(not np.isfinite(v).all() for row in actions for v in row.values()):
        raise ValueError('Invalid stock GR00T action chunk')
    return actions,(time.monotonic()-t)*1000
