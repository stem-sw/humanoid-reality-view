"""Known lab map, calibrated camera rig, and catalogued rigid object meshes."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import mujoco as mj

KIT = Path(__file__).resolve().parents[2] / 'assets/scene'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/g1_reality_view'
DATA = Path(__file__).parent
W,H = 480,320
VW,VH = 768,432
RATE = 10
FRAMES = 146
SIZES = {'parcel':(.105,.145,.077),'cart':(.28,.21,.11)}
MARKERS = {}
def vec(x):
    return ' '.join(f'{v:.8g}' for v in x)
def box(parent,name,pos,size,color):
    return ET.SubElement(parent,'geom',name=name,type='box',pos=vec(pos),size=vec(size),rgba=vec((*color,1)))
def axes(direction):
    f=np.array(direction,dtype=float)
    f/=np.linalg.norm(f)
    right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    return np.r_[right,np.cross(right,f)]
def tag(body,index,center,normal,up,side):
    # A physical printed marker with a white quiet zone. Corners in OpenCV dictionary order.
    center=np.array(center); normal=np.array(normal); up=np.array(up); right=np.cross(up,normal)
    basis=np.column_stack([right,up,normal])
    quat=np.zeros(4); mj.mju_mat2Quat(quat,basis.ravel())
    b=ET.SubElement(body,'body',pos=vec(center),quat=vec(quat))
    box(b,f'tag{index}_paper',(0,0,0),(side*.61,side*.61,.0006),(.99,.99,.99))
    bits=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),index,6)
    for row,col in np.argwhere(bits==0):
        box(b,f'tag{index}_{row}_{col}',((col-2.5)*side/6,(2.5-row)*side/6,.001),(side/12+.00001,side/12+.00001,.0004),(.012,.012,.012))
    MARKERS[index]=np.array([center+(a*right+b*up)*side/2+normal*.0014 for a,b in [(-1,1),(1,1),(1,-1),(-1,-1)]])
def model(*, policy_cameras=False, dynamics=False, dex1=False, open_carton=False, dex3=False, apple=False, living=False):
    tree=ET.parse(KIT/'gantry.xml'); root=tree.getroot();world=root.find('worldbody')
    root.find('compiler').set('meshdir',str(KIT/'meshes'))
    for e in list(root):
        if e.tag in ('contact','equality','sensor','keyframe') or e.tag=='actuator' and not dynamics:root.remove(e)
    for e in list(world):
        if e.tag=='camera' or e.tag!='light' and e.get('name') not in ('pelvis','Blue_Kitchen','Living','Factory cell','Gantry envelope','surround'):world.remove(e)
    if living:
        from living_room import furnish
        furnish(world)
    for side in ('left','right'):
        ET.SubElement(world.find(f".//body[@name='{side}_wrist_yaw_link']"),'site',name=side+'_grip',pos='.097 0 0',size='.001',rgba='0 0 0 0')
    box(world,'aisle',(6,-2,-.05),(6,2,.05),(.47,.51,.53))
    for x in np.arange(.25,12,.55):
        box(world,f'aisle_stripe_{x:.2f}',(x,-3.2,.002),(.16,.022,.002),(.93,.71,.20))
    for i,x in enumerate((3,6)):
        frame=(.13,.27,.34); top=(.69,.53,.35)
        box(world,f'bench_{i}',(x,-1.9,.697),(.44,.29,.027),top)
        for sx in (-.38,.38):
            for sy in (-.23,.23):box(world,f'leg_{i}_{sx}_{sy}',(x+sx,-1.9+sy,.34),(.026,.026,.34),frame)
        box(world,f'bench_edge_{i}',(x,-2.19,.665),(.44,.008,.018),[(.22,.54,.82),(.50,.71,.34)][i])
    torso=world.find(".//body[@name='torso_link']")
    mount=ET.SubElement(torso,'body',name='crown',pos='.02 0 .53')
    ET.SubElement(mount,'geom',type='cylinder',pos='0 0 -.044',size='.031 .034',rgba='.30 .32 .34 1')
    ET.SubElement(mount,'geom',type='cylinder',size='.095 .018',rgba='.12 .15 .17 1')
    for i in range(8):
        yaw=i*np.pi/4; a,b=np.cos(yaw),np.sin(yaw)
        p=np.array([.108*a,.108*b,0])
        box(mount,f'cam_case_{i}',p,(.017,.017,.015),(.08,.13,.15))
        ET.SubElement(mount,'camera',name=f'rgb{i}',pos=vec(p+[.026*a,.026*b,0]),xyaxes=vec(axes([a,b,-.79])),fovy='84')
    if policy_cameras:
        for side,sign in (("left",1),("right",-1)):
            wrist=world.find(f".//body[@name='{side}_wrist_yaw_link']")
            ET.SubElement(wrist,'camera',name=side+'_wrist',
                          pos='.101 0 .076' if dex1 or dex3 else '.025 0 .045',
                          xyaxes=vec(axes([.9,0,-.35] if dex1 or dex3 else [1,-.35*sign,-.55])),
                          fovy='57.6' if dex1 or dex3 else '85')
            ET.SubElement(mount,'camera',name='stereo_'+side,pos=vec([.148,.032*sign-(.078 if apple else 0),.018]),
                          xyaxes=vec(axes([1,0,-2.82 if apple else -.66])),fovy='37.34' if apple else '77')
    for i,(name,(sx,sy,sz)) in enumerate(SIZES.items()):
        b=ET.SubElement(world,'body',name=name,mocap='true',pos='0 0 -4')
        box(b,name+'_body',(0,0,0),(sx,sy,sz),[(.99,.31,.055),(.045,.61,.59)][i])
        if i==0:
            for y in (-.09,.09):box(b,'parcel_band'+str(y),(0,y,sz),(.105,.009,.001),(.24,.20,.18))
        else:
            for x in (-.20,.20):
                for y in (-.16,.16):
                    ET.SubElement(b,'geom',type='cylinder',size='.065 .031',pos=vec((x,y,-.14)),quat='.7071 .7071 0 0',rgba='.09 .11 .13 1')
            for y in (-.15,.15):box(b,'rail'+str(y),(-.23,y,.24),(.012,.012,.14),(.27,.32,.35))
            box(b,'handle',(-.23,0,.38),(.018,.165,.015),(.19,.22,.25))
        tag(b,10*i,(0,0,sz+.002),(0,0,1),(1,0,0),.154 if i==0 else .30)
        for k,(n,depth) in enumerate([((1,0,0),sx),((0,1,0),sy),((-1,0,0),sx),((0,-1,0),sy)]):
            tag(b,10*i+1+k,np.array(n)*(depth+.002),n,(0,0,1),.115 if i==0 else .172)
    holder=ET.SubElement(world,'body',name='observer',mocap='true',pos='0 0 2')
    ET.SubElement(holder,'camera',name='external',fovy='43')
    if dynamics:
        actuators=root.find('actuator')
        robot_joints={j.get('name') for j in world.find("body[@name='pelvis']").iter('joint')}
        for motor in list(actuators):
            if motor.get('joint') not in robot_joints: actuators.remove(motor)
        parcel=world.find("body[@name='parcel']")
        del parcel.attrib['mocap']
        parcel.insert(0, ET.Element('freejoint',name='parcel_free'))
        for g in parcel.iter('geom'):
            g.set('contype','0');g.set('conaffinity','0');g.set('mass','0')
        hull=parcel.find("geom[@name='parcel_body']")
        hull.attrib.update(contype='1',conaffinity='1',mass='0.38',friction='1.2 .005 .0001')
        if apple:
            from apple_desk import add_apple_and_plate
            add_apple_and_plate(root,world,parcel)
        elif open_carton:
            # Same footprint and mass; the thin walls provide a graspable carton rim.
            sx,sy,sz=SIZES['parcel'];t=.0015
            parcel.remove(hull)
            for g in list(parcel.findall('geom')):
                if g.get('name','').startswith('parcel_band'):parcel.remove(g)
            for b in list(parcel.findall('body')):
                if b.find("geom[@name='tag0_paper']") is not None:parcel.remove(b)
            carton=(.68,.48,.31)
            for name,center,half,mass in [
                ('parcel_body',(0,0,-sz+t),(sx,sy,t),.10),
                ('wall_left',(0,sy-t,0),(sx,t,sz),.07),
                ('wall_right',(0,-sy+t,0),(sx,t,sz),.07),
                ('wall_front',(sx-t,0,0),(t,sy-2*t,sz),.07),
                ('wall_back',(-sx+t,0,0),(t,sy-2*t,sz),.07)]:
                g=box(parcel,name,center,half,carton)
                g.attrib.update(contype='1',conaffinity='1',mass=str(mass),friction='1.2 .005 .0001')
        for side in ('left','right'):
            wrist=world.find(f".//body[@name='{side}_wrist_yaw_link']")
            for i in range(4):
                sole=world.find(f".//geom[@name='{side}_sole_{i}']")
                sole.attrib.update(priority='1',solref='.006 1',solimp='.97 .998 .001',margin='.0006')
            if dex1 or dex3: continue
            ET.SubElement(wrist,'geom',name=side+'_palm_pad',type='sphere',pos='.097 0 0',size='.029',
                          rgba='.27 .28 .29 1',mass='.025',friction='1.5 .005 .0001',condim='4')
        if dex1 or dex3:
            import sys
            sys.path.insert(0,str(DATA.parent/'g1-isaac'))
            if dex3:
                from dex3.model import attach
            else:
                from dex1.model import attach
            attach(root)
        # The controller's reference observation period is 20 ms.
        root.find('option').set('timestep','.002')
    root.find('visual/map').set('znear','.001')
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
def camera_pose(m,d,base,progress):
    ang=-1.48+.77*np.sin(2*np.pi*progress-.7)
    target=np.array([base[0],base[1]+.17,.71]); p=target+[2.18*np.cos(ang),2.18*np.sin(ang),1.05+.14*np.cos(progress*2*np.pi)]
    ax=axes(target-p); mat=np.column_stack((ax[:3],ax[3:],np.cross(ax[:3],ax[3:])))
    q=np.zeros(4);mj.mju_mat2Quat(q,mat.ravel())
    k=m.body('observer').mocapid[0];d.mocap_pos[k]=p;d.mocap_quat[k]=q
def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
def motion(t):
    s=lambda a,b:smooth((t-a)/(b-a))
    x=3+3*s(4.7,10.5)
    y=-2.505-.31*(s(3.4,4.7)-s(10.5,11.9))
    yaw=np.pi/2*(1-s(3.55,4.85)+s(10.2,11.75))
    f=np.array([np.cos(yaw),np.sin(yaw),0]); l=np.array([-f[1],f[0],0])
    base=np.array([x,y,.744+.012*np.sin(np.pi*2*(t-4.7)/.52)*(s(4.45,5)-s(10.25,10.8))])
    z=.724+.077+.16*(s(2.2,3.45)-s(11.85,12.85))
    core=np.r_[base[:2],z]+f*.389
    grip=core+f*(-.13*(1-s(.45,1.45)+s(13.35,14.35)))
    span=.148+.065*(1-s(1.1,2.15)+s(13,13.85))
    return base,yaw,core,[grip+l*span,grip-l*span]
