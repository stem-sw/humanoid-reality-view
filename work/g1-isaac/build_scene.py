"""Export the existing lab's geometry, calibration and G1 joint model to an Isaac USD stage."""
import sys
from pathlib import Path
import re
import numpy as np
import mujoco as mj
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics as P, UsdShade, UsdLux, Vt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'g1-rv'))
from scene import model

def vec(v): return Gf.Vec3f(*map(float,v))
def quat(rot):
    q=np.empty(4);mj.mju_mat2Quat(q,np.ascontiguousarray(rot).ravel())
    return Gf.Quatf(float(q[0]),vec(q[1:]))

def pose(prim,p,R):
    xf=UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
    xf.AddOrientOp().Set(quat(R))
    return xf

def main(open_carton=True,dex3=False,apple=False,living=False):
    from apple_desk import START
    m=model(policy_cameras=True,dynamics=True,dex1=not dex3,dex3=dex3,open_carton=open_carton,apple=apple,living=living);d=mj.MjData(m)
    d.qpos[:7]=[3,-2.56,.7852,2**-.5,0,0,2**-.5]
    q=m.joint('parcel_free').qposadr[0]
    d.qpos[q:q+7]=[*(START if apple else (3,-2.116,.801)),2**-.5,0,0,2**-.5]
    mid=m.body('cart').mocapid[0];d.mocap_pos[mid]=[5,-3.65,.205]
    mj.mj_forward(m,d)
    stage=Usd.Stage.CreateNew(str(HERE/('g1_dex3_living.usdc' if living else 'g1_dex3_apple.usdc' if apple else 'g1_dex3_carton.usdc' if dex3 else ('g1_dex1_carton.usdc' if open_carton else 'g1_dex1.usdc'))));UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    P.Scene.Define(stage,'/World/physics').CreateGravityDirectionAttr().Set(vec([0,0,-1]))
    UsdGeom.Xform.Define(stage,'/World/G1')
    mat=UsdShade.Material.Define(stage,'/World/rubber')
    pm=P.MaterialAPI.Apply(mat.GetPrim());pm.CreateStaticFrictionAttr(1.25);pm.CreateDynamicFrictionAttr(1.0);pm.CreateRestitutionAttr(0.)
    roots={0:'/World/lab'}
    pelvis=m.body('pelvis').id
    for j in range(m.njnt):
        i=m.jnt_bodyid[j];name=m.body(i).name
        path=('/World/G1/' if m.body_rootid[i]==pelvis else '/World/')+name
        body=UsdGeom.Xform.Define(stage,path).GetPrim()
        pose(body,d.xpos[i],d.xmat[i].reshape(3,3));roots[i]=path
        P.RigidBodyAPI.Apply(body)
        mass=P.MassAPI.Apply(body)
        members=np.where(m.body_weldid==i)[0]
        weights=m.body_mass[members]; total=weights.sum()
        R=d.xmat[i].reshape(3,3)
        center=(d.xipos[members]*weights[:,None]).sum(axis=0)/total
        tensor=np.zeros((3,3))
        for b in members:
            axes=d.ximat[b].reshape(3,3);delta=d.xipos[b]-center
            tensor+=axes@np.diag(m.body_inertia[b])@axes.T+m.body_mass[b]*(np.eye(3)*(delta@delta)-np.outer(delta,delta))
        eigen,axes=np.linalg.eigh(R.T@tensor@R)
        if np.linalg.det(axes)<0:axes[:,0]*=-1
        mass.CreateMassAttr(float(total));mass.CreateCenterOfMassAttr(vec(R.T@(center-d.xpos[i])))
        mass.CreateDiagonalInertiaAttr(vec(eigen))
        mass.CreatePrincipalAxesAttr(quat(axes))
    P.ArticulationRootAPI.Apply(stage.GetPrimAtPath(roots[pelvis]))
    for j in range(m.njnt):
        if m.jnt_type[j]==mj.mjtJoint.mjJNT_FREE:continue
        child=m.jnt_bodyid[j];parent=m.body_weldid[m.body_parentid[child]]
        slide=m.jnt_type[j]==mj.mjtJoint.mjJNT_SLIDE
        cls=P.PrismaticJoint if slide else P.RevoluteJoint
        joint=cls.Define(stage,'/World/G1/joints/'+m.joint(j).name)
        joint.CreateBody0Rel().SetTargets([roots[parent]]);joint.CreateBody1Rel().SetTargets([roots[child]])
        R0=d.xmat[parent].reshape(3,3);R1=d.xmat[child].reshape(3,3)
        local1=m.jnt_pos[j]; anchor=d.xpos[child]+R1@local1
        joint.CreateLocalPos0Attr(vec(R0.T@(anchor-d.xpos[parent])));joint.CreateLocalPos1Attr(vec(local1))
        axis=m.jnt_axis[j];unit=np.eye(3)[np.argmin(abs(axis))]
        y=np.cross(axis,unit);y/=np.linalg.norm(y);basis=np.column_stack([axis,y,np.cross(axis,y)])
        joint.CreateLocalRot0Attr(quat(R0.T@R1@basis));joint.CreateLocalRot1Attr(quat(basis))
        joint.CreateAxisAttr('X');joint.CreateLowerLimitAttr(float(m.jnt_range[j,0] if slide else np.rad2deg(m.jnt_range[j,0])))
        joint.CreateUpperLimitAttr(float(m.jnt_range[j,1] if slide else np.rad2deg(m.jnt_range[j,1])))
    for i in range(m.ngeom):
        b=m.geom_bodyid[i];root=m.body_weldid[b];dyn=root in roots and root!=0
        name=m.geom(i).name or 'geom'
        if m.geom_type[i]==mj.mjtGeom.mjGEOM_PLANE:continue
        path=roots.get(root,'/World/lab')+'/g'+str(i)+'_'+re.sub('[^A-Za-z0-9_]','_',name)
        size=m.geom_size[i];kind=m.geom_type[i]
        if kind==mj.mjtGeom.mjGEOM_MESH:
            mesh=m.geom_dataid[i];start=m.mesh_vertadr[mesh];startf=m.mesh_faceadr[mesh]
            points=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
            faces=m.mesh_face[startf:startf+m.mesh_facenum[mesh]].astype('i')
            shape=UsdGeom.Mesh.Define(stage,path);shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,'i')));shape.CreateSubdivisionSchemeAttr('none')
        elif kind==mj.mjtGeom.mjGEOM_BOX:
            shape=UsdGeom.Cube.Define(stage,path);shape.CreateSizeAttr(2.)
        elif kind==mj.mjtGeom.mjGEOM_SPHERE:
            shape=UsdGeom.Sphere.Define(stage,path);shape.CreateRadiusAttr(float(size[0]))
        elif kind in (mj.mjtGeom.mjGEOM_CYLINDER,mj.mjtGeom.mjGEOM_CAPSULE):
            cls=UsdGeom.Cylinder if kind==mj.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule
            shape=cls.Define(stage,path);shape.CreateRadiusAttr(float(size[0]));shape.CreateHeightAttr(2*float(size[1]))
        else:continue
        R=d.xmat[root].reshape(3,3) if dyn else np.eye(3); origin=d.xpos[root] if dyn else np.zeros(3)
        xf=pose(shape,R.T@(d.geom_xpos[i]-origin),R.T@d.geom_xmat[i].reshape(3,3))
        if kind==mj.mjtGeom.mjGEOM_BOX:xf.AddScaleOp().Set(vec(size))
        shape.CreateDisplayColorAttr([vec(m.geom_rgba[i,:3])])
        if name.endswith("_collision"):shape.CreatePurposeAttr("guide")
        active=bool(m.geom_contype[i] or m.geom_conaffinity[i])
        collidable = active and (dyn or (living and m.body(b).name=='Living') or name in ('aisle','bench_0','bench_1') or name.startswith(('leg_','apple_plate')))
        if collidable:
            prim=shape.GetPrim();P.CollisionAPI.Apply(prim)
            if kind==mj.mjtGeom.mjGEOM_MESH:P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose='physics')
    for i in range(m.ncam):
        b=m.cam_bodyid[i];root=m.body_weldid[b];dyn=root in roots and root!=0
        path=roots.get(root,'/World/lab')+'/'+m.camera(i).name;cam=UsdGeom.Camera.Define(stage,path)
        R=d.xmat[root].reshape(3,3) if dyn else np.eye(3);p=d.xpos[root] if dyn else np.zeros(3)
        pose(cam,R.T@(d.cam_xpos[i]-p),R.T@d.cam_xmat[i].reshape(3,3))
        cam.CreateFocalLengthAttr(18.);h=36.*np.tan(np.deg2rad(m.cam_fovy[i]/2))
        cam.CreateVerticalApertureAttr(h);cam.CreateHorizontalApertureAttr(1.5*h);cam.CreateClippingRangeAttr((.02,80))
    UsdLux.DomeLight.Define(stage,'/World/Sky').CreateIntensityAttr(800)
    light=UsdLux.DistantLight.Define(stage,'/World/Sun');light.CreateIntensityAttr(2000);light.AddRotateXYZOp().Set((25,-35,0))
    stage.GetRootLayer().Save()
    print('G1 joints',m.njnt-2,'stage',stage.GetRootLayer().identifier)
if __name__=='__main__':main(dex3='--dex3' in sys.argv,apple='--apple' in sys.argv,living='--living' in sys.argv)
