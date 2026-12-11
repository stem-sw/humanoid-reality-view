"""Scene geometry shared by the Dex3 renderer and the Isaac physics export."""
import math
import xml.etree.ElementTree as ET

DESK_TOP = .825
RADIUS = .036
START = (2.87, -2.214, DESK_TOP + RADIUS)
PLATE = (3.035, -2.294)
PLATE_RADIUS = .080
COMMAND = "Pick up the apple from the table and place it onto the plate next to it."

def add_apple_and_plate(root, world, fruit):
    for child in list(fruit):
        if child.tag != 'freejoint':
            fruit.remove(child)
    # An apple tapers at the bottom and rests on a small base. Use the same
    # profile for the visual mesh and the convex contact surface in PhysX.
    rings=[(-.036,.010),(-.034,.018),(-.028,.024),(-.018,.031),
           (.000,.036),(.014,.037),(.026,.032),(.034,.022),(.029,.010)]
    vertices=[(0,0,-.036)]
    faces=[]
    n=40
    for level,(z,radius) in enumerate(rings):
        for j in range(n):
            a=2*math.pi*j/n
            radius_j=radius*(1.+.035*math.cos(5*a))
            vertices.append((radius_j*math.cos(a),radius_j*math.sin(a),z))
            k=1+level*n+j
            nxt=1+level*n+(j+1)%n
            if level==0:faces.append((0,nxt,k))
            else:faces.extend(((k-n,nxt-n,k),(nxt-n,nxt,k)))
    cap=len(vertices)
    vertices.append((0,0,.027))
    for j in range(n):faces.append((cap,1+(len(rings)-1)*n+j,1+(len(rings)-1)*n+(j+1)%n))
    ET.SubElement(root.find('asset'),'mesh',name='desk_apple_skin',
                  vertex=' '.join(str(v) for pt in vertices for v in pt),
                  face=' '.join(str(v) for tri in faces for v in tri))
    ET.SubElement(fruit,'inertial',pos='0 0 -.002',mass='.15',diaginertia='.000073 .000073 .000077')
    ET.SubElement(fruit,'geom',name='parcel_body',type='mesh',mesh='desk_apple_skin',
                  rgba='.75 .039 .017 1',friction='1 .005 .0001')
    ET.SubElement(fruit, 'geom', name='apple_stem', type='capsule', fromto='0 0 .026 .003 0 .044',
                  size='.0016', rgba='.20 .10 .03 1', contype='0', conaffinity='0', mass='0')
    ET.SubElement(fruit, 'geom', name='apple_leaf', type='sphere', pos='.005 0 .040', size='.003',
                  rgba='.19 .35 .05 1', contype='0', conaffinity='0', mass='0')
    # Bring the near edge and work surface into the left arm's workspace.
    for geom in world.findall('geom'):
        name=geom.get('name','')
        if name in ('bench_0','bench_edge_0') or name.startswith('leg_0_'):
            x,y,z=map(float,geom.get('pos').split())
            geom.set('pos', f'{x} {y-.20} {z+DESK_TOP-.724}')
    world.find("geom[@name='bench_0']").set('rgba','.88 .83 .73 1')
    x,y=PLATE
    ET.SubElement(world,'geom',name='apple_plate',type='cylinder',size=f'{PLATE_RADIUS} .003',
                  pos=f'{x} {y} {DESK_TOP+.003}',rgba='.22 .36 .50 1')
    for i in range(24):
        a,b=2*math.pi*i/24,2*math.pi*(i+1)/24
        points=[(x+PLATE_RADIUS*math.cos(theta),y+PLATE_RADIUS*math.sin(theta),DESK_TOP+.007) for theta in (a,b)]
        ET.SubElement(world,'geom',name=f'apple_plate_rim_{i}',type='capsule',size='.0035',
                      fromto=' '.join(str(v) for point in points for v in point),rgba='.22 .36 .50 1')


def estimate_apple(images, previous):
    """Estimate the red fruit centre from RGB contours, calibrated poses and fruit radius."""
    import cv2
    import numpy as np
    estimates, rays, origins = [], [], []
    for rgb, origin, rotation, fovy in images:
        h,w=rgb.shape[:2]
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        hue,sat,val=cv2.split(hsv)
        mask=(((hue<8)|(hue>172))&(sat>120)&(val>45)).astype('uint8')
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        focal=.5*h/np.tan(np.deg2rad(fovy/2))
        for contour in sorted(contours,key=cv2.contourArea,reverse=True):
            (x,y),r=cv2.minEnclosingCircle(contour)
            if r<4 or min(x-r,y-r,w-x-r,h-y-r)<0 or cv2.contourArea(contour)<.54*np.pi*r*r:continue
            ray=rotation@np.array([(x-(w-1)/2)/focal,((h-1)/2-y)/focal,-1])
            xyz=origin+ray*(RADIUS*focal/r)
            if not (2.35<xyz[0]<3.6 and -2.85<xyz[1]<-1.65 and .02<xyz[2]<1.45):continue
            estimates.append(xyz)
            rays.append(ray/np.linalg.norm(ray))
            origins.append(origin.copy())
            break
    if not estimates:return previous,0
    midpoint=np.median(estimates,axis=0)
    keep=np.linalg.norm(np.array(estimates)-midpoint,axis=1)<.14
    if not any(keep):return previous,0
    rays=np.array(rays)[keep]
    # Regularize depth with apparent size when camera baselines are nearly parallel.
    A=np.eye(3)-rays[:,:,None]*rays[:,None,:]
    size_position=np.median(np.array(estimates)[keep],axis=0)
    centre=np.linalg.solve(A.sum(axis=0)+.1*np.eye(3),
                           np.einsum('nij,nj->i',A,np.array(origins)[keep])+.1*size_position)
    return np.r_[centre,0.],int(sum(keep))
