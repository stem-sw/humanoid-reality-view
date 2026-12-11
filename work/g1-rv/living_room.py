"""Layout and survey viewpoints for the living-room walking scene (metres)."""
import math
import xml.etree.ElementTree as ET

START = (4.65, 1.55, .7852)
WALK_DISTANCE = 2.05
FOLLOW_VIEW = (-78., 25., 3.8, 0., -.24)


def furnish(world):
    for name in ('Blue_Kitchen','Factory cell','Gantry envelope','surround'):
        element=world.find(f".//*[@name='{name}']")
        if element is not None and element in list(world):world.remove(element)
    room=world.find("body[@name='Living']")
    floor=room.find("geom[@name='Living floor']")
    floor.attrib.update(pos='6 1.35 -.04',size='3.45 2.75 .04',rgba='.61 .46 .32 1')
    wall=room.find("geom[@name='Living room accent wall']")
    wall.attrib.update(pos='6 4.04 1.50',size='3.45 .04 1.50',rgba='.54 .64 .55 1')
    room.find("geom[@name='Living room skirting']").attrib.update(pos='6 3.988 .06',size='3.45 .02 .06')
    ET.SubElement(room,'geom',name='Living side wall',type='box',pos='2.56 1.35 1.5',
                  size='.03 2.7 1.5',rgba='.79 .75 .65 1')
    # Turn the TV console onto the side wall so the front of the room stays open for the observer.
    for g in room.findall('geom'):
        name=g.get('name','')
        if name.startswith(('TV ','Wall mounted TV','Floating oak','Media cabinet')):
            x,y,z=map(float,g.get('pos').split())
            g.set('pos',f'{2.59+y-.13} {1.55-(x-6.37)} {z}')
            g.set('quat','.70710678 0 0 -.70710678')
    for i in range(27):
        y=-1.33+i*.205
        ET.SubElement(room,'geom',name=f'Parquet seam {i}',type='box',pos=f'6 {y} .0002',
                      size='3.45 .002 .0002',rgba='.43 .32 .23 1',contype='0',conaffinity='0')
        for j in range(4):
            x=2.8+j*1.65+(i%3)*.40
            if x<9.4:
                ET.SubElement(room,'geom',name=f'Parquet joint {i}_{j}',type='box',pos=f'{x} {y+.1025} .0002',
                              size='.002 .101 .0002',rgba='.43 .32 .23 1',contype='0',conaffinity='0')


def survey():
    poses=[]
    for x in (3.4,4.95,6.5,8.4):
        for y in (-.7,1.45,3.1):
            for yaw in (0,60,120,180,240,300):
                a=math.radians(yaw+7)
                poses.append(([x,y,1.72],[math.cos(a),math.sin(a),-.40]))
    for x in (3.4,4.7,6.1,7.6,8.8):
        for y in (-.7,1.1,2.7):
            poses.append(([x,y,2.85],[.1,.15,-1.]))
    return poses
