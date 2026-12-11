"""Native UNITREE_G1_SONIC action interface for the local G1 PhysX scene."""
from collections import deque
import base64
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import requests

from bridge import IsaacBody

ASSETS = Path(__file__).resolve().parent / 'sonic'
URL = 'http://127.0.0.1:18721'
MODEL = 'kiteml/gr00t-n1.7-g1-sonic-desk-apple'


def sonic_session(filename, options, use_cuda):
    providers = ['CPUExecutionProvider']
    if use_cuda:
        providers.insert(0, ('CUDAExecutionProvider', {
            'use_tf32': '0',
            'cudnn_conv_algo_search': 'DEFAULT',
            'cudnn_conv1d_pad_to_nc1d': '1',
            'cudnn_conv_use_max_workspace': '0',
            'gpu_mem_limit': str(3 * 1024**3),
            'arena_extend_strategy': 'kSameAsRequested',
        }))
    session = ort.InferenceSession(str(ASSETS / 'wbc' / filename), options, providers=providers)
    if use_cuda:
        session.disable_fallback()
        if session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError(f'{filename}: SONIC CUDA provider failed to initialize')
    return session


class SonicBody(IsaacBody):
    def __init__(self, model, data, arms, *, spin=True, session_options=None, use_cuda=False):
        super().__init__(model, data, arms, decoupled=False)
        if not self.dex3:
            raise ValueError('The desk-apple policy requires Dex3 hands')
        params = json.loads((ASSETS/'parameters.json').read_text())
        self.kp, self.kd, self.rest, self.scale, self.to_lab, self.to_hw = (
            np.array(params[name]) for name in ('kp','kd','rest','scale','to_lab','to_hw'))
        options = session_options
        if options is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            if not spin:
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.decoder = sonic_session('model_decoder.onnx', options, use_cuda)
        expected = ['left_hip_pitch','left_hip_roll','left_hip_yaw','left_knee',
                    'left_ankle_pitch','left_ankle_roll']
        leg = [name.replace('left','right') for name in expected]
        arm = ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']
        expected += leg + ['waist_yaw','waist_roll','waist_pitch']
        expected += [side+'_'+joint for side in ('left','right') for joint in arm]
        actual = [model.joint(i).name for i in model.actuator_trnid[:,0]]
        if actual != [name+'_joint' for name in expected]:
            raise ValueError('G1 actuator order does not match the SONIC controller')
        assert self.decoder.get_inputs()[0].shape == [1,994]
        self.decode_ms = 0.

    def reset(self, pos):
        super().reset(pos)
        self.last_action = np.zeros(29)
        self.sonic_history = deque(maxlen=10)

    def gravity(self):
        return -self.d.body('pelvis').xmat.reshape(3,3)[2].copy()

    def advance_token(self, action, *, arm_reference=None, leg_control=None):
        q = self.d.qpos[self.q]
        frame = (self.d.qvel[3:6].copy(), (q-self.rest)[self.to_lab],
                 self.d.qvel[self.v][self.to_lab], self.last_action, self.gravity())
        if not self.sonic_history:
            self.sonic_history.extend([frame]*9)
        self.sonic_history.append(frame)
        grouped = [np.concatenate(group) for group in zip(*self.sonic_history)]
        obs = np.concatenate([action['motion_token'], *grouped]).astype(np.float32)[None,:]
        t = time.perf_counter()
        self.last_action = self.decoder.run(['action'], {'obs_dict':obs})[0][0]
        self.decode_ms = 1000*(time.perf_counter()-t)
        self.target = self.rest + self.scale*self.last_action[self.to_hw]
        servo={}
        if leg_control is not None:
            lower,kp,kd,mix=leg_control
            # Blend both impedances before PhysX's 500 Hz torque loop.
            k0=(1-mix)*self.kp[:15]
            k1=mix*kp
            self.target[:15]=(k0*self.target[:15]+k1*lower)/(k0+k1)
            servo['leg_kp']=(k0+k1).tolist()
            servo['leg_kd']=((1-mix)*self.kd[:15]+mix*kd).tolist()
        if arm_reference is not None:
            self.target[15:] = arm_reference
        # Desk-apple training commands use thumb 0/1/2, middle 0/1, index 0/1.
        # The simulation and GR00T observation use index, middle, thumb.
        hands = np.array([action[k] for k in ('left_hand_joints','right_hand_joints')])
        self.hand_joints = hands[:,[5,6,3,4,0,1,2]].ravel().tolist()
        self.call('step',target=self.target.tolist(),n=10,hand_joints=self.hand_joints,bimanual_arm_tracking=arm_reference is not None,**servo)
        self.ticks += 10


def observation(lab, rgb_jpeg):
    b = lab.body
    q = lab.d.qpos[b.q].tolist()
    hands = b.hand['finger_q']
    state = dict(left_leg=q[:6],right_leg=q[6:12],waist=q[12:15],
                 left_arm=q[15:22],right_arm=q[22:],left_hand=hands[:7],
                 right_hand=hands[7:],projected_gravity=b.gravity().tolist())
    return dict(state=state,command=lab.command,ego_now=base64.b64encode(rgb_jpeg).decode())


def ask(req):
    t = time.monotonic()
    response = requests.post(URL,json=req,timeout=(3,90))
    if not response.ok:
        raise RuntimeError(response.json().get('error', response.reason))
    actions = response.json()['actions']
    for name, size in [('motion_token',64),('left_hand_joints',7),('right_hand_joints',7)]:
        values = np.asarray([a[name] for a in actions])
        if values.shape != (40,size) or not np.isfinite(values).all():
            raise ValueError('Invalid GR00T output '+name)
    return actions, 1000*(time.monotonic()-t)
