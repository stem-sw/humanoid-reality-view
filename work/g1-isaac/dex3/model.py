"""Dex3-1 joint order and grip geometry from NVIDIA's 43-DOF Unitree G1 model."""
from pathlib import Path
import xml.etree.ElementTree as ET

ASSETS=Path(__file__).resolve().parent
SOURCE=ASSETS/'g1_29dof_with_hand.xml'
DIGITS=('index_0','index_1','middle_0','middle_1','thumb_0','thumb_1','thumb_2')
FINGERS=[f'{side}_hand_{digit}_joint' for side in ('left','right') for digit in DIGITS]

def joint_specs():
    src=ET.parse(SOURCE)
    joints=[src.find(f".//joint[@name='{name}']") for name in FINGERS]
    return ([list(map(float,j.get('range').split())) for j in joints],
            [float(j.get('actuatorfrcrange').split()[1]) for j in joints])

def attach(root):
    src=ET.parse(SOURCE)
    assets=root.find('asset')
    for mesh in src.findall('asset/mesh'):
        if '_hand_' not in mesh.get('name',''):continue
        mesh.set('file',str(ASSETS/mesh.get('file')))
        if assets.find(f"mesh[@name='{mesh.get('name')}']") is None:assets.append(mesh)
    if root.find(".//default[@class='finger_motor']") is None:
        root.find('default').append(src.find(".//default[@class='finger_motor']"))
    for side in ('left','right'):
        path=f".//body[@name='{side}_wrist_yaw_link']"
        wrist=root.find(path);source=src.find(path)
        for child in list(wrist):
            if child.tag=='inertial' or child.get('mesh','').endswith('_rubber_hand'):wrist.remove(child)
        wrist.append(source.find('inertial'))
        for child in source:
            if child.tag=='body' or '_hand_palm_' in child.get('mesh',''):wrist.append(child)
        for body in wrist.iter('body'):
            for i,g in enumerate(body.findall('geom')):
                if body is wrist and '_hand_palm_' not in g.get('mesh',''):continue
                label=side+'_hand_palm_link' if body is wrist else body.get('name')
                collision=g.get('contype')!='0'
                g.set('name',label+'_'+str(i)+('_collision' if collision else '_visual'))
                if collision:g.set('rgba','0 0 0 0')
