"""Estimate the two tagged rigid poses from 8 synchronized RGBs, then draw the known map."""
from capture import encoder,end,visual,objects
from scene import *
from time import perf_counter as clock
import json
cv2.setNumThreads(1)
K=np.array([[H/2/np.tan(np.deg2rad(42)),0,(W-1)/2],[0,H/2/np.tan(np.deg2rad(42)),(H-1)/2],[0,0,1]])
CV=np.diag([1.,-1,-1])
def detect(frames,cams,det):
    obs=[[],[]]
    for img,c in zip(frames,cams):
        corners,ids,_=det.detectMarkers(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY))
        if ids is None:continue
        R=c[3:].reshape(3,3)@CV
        for j,uv in zip(ids.flat,corners):
            if j in MARKERS:obs[j//10].append((MARKERS[j],uv[0].astype('d'),c[:3],R))
    return obs
def fit(obs,prev,refine,ground_z=None):
    if not obs:return prev
    best=max(obs,key=lambda r:cv2.contourArea(r[1].astype('f')))
    xyz,uv,org,R=best
    ok,rot,tr=cv2.solvePnP(xyz,uv,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:return prev
    rot=R@cv2.Rodrigues(rot)[0]
    state=np.r_[org+R@tr[:,0],np.arctan2(rot[1,0],rot[0,0])]
    if not refine:return state
    # Jointly minimize reprojection across cameras. Standing objects have a gravity-aligned z-axis.
    pts=np.concatenate([r[0] for r in obs]);img=np.concatenate([r[1] for r in obs])
    C=np.repeat([r[2] for r in obs],4,axis=0);B=np.repeat([r[3].T for r in obs],4,axis=0)
    def score(candidate):
        co,si=np.cos(candidate[3]),np.sin(candidate[3])
        rotated=pts@np.array([[co,si,0],[-si,co,0],[0,0,1]])
        q=np.einsum('nij,nj->ni',B,rotated+candidate[:3]-C)
        if min(q[:,2])<=.02:return 1e9
        error=np.linalg.norm(q[:,:2]/q[:,2,None]*K[0,0]+K[:2,2]-img,axis=1)
        return np.mean(np.minimum(error,5)+.08*error)+(0 if ground_z is None else 20*abs(candidate[2]-ground_z))
    candidates=[state]
    if prev is not None:candidates.append(prev.copy())
    state=min(candidates,key=score).copy()
    for it in range(12):
        co,si=np.cos(state[3]),np.sin(state[3]);w=pts@np.array([[co,si,0],[-si,co,0],[0,0,1]])
        q=np.einsum('nij,nj->ni',B,w+state[:3]-C)
        z=np.maximum(q[:,2],.025);xy=q[:,:2]/z[:,None]
        res=img-(xy*K[0,0]+K[:2,2])
        deriv=(B[:,:2]-xy[:,:,None]*B[:,2:3])*K[0,0]/z[:,None,None]
        dr=np.c_[-w[:,1],w[:,0],np.zeros(len(w))]
        J=np.concatenate([deriv,np.einsum('nij,nj->ni',deriv,dr)[:,:,None]],axis=2)
        weight=np.minimum(1,2.5/np.maximum(np.linalg.norm(res,axis=1),1e-4))**.5
        J=(weight[:,None,None]*J).reshape(-1,4);r=(weight[:,None]*res).ravel()
        if ground_z is not None:
            # Wheel radius plus axle offset from the catalog, with the flat floor at z=0.
            J=np.vstack((J,[0,0,170,0]));r=np.r_[r,170*(ground_z-state[2])]
        dx=np.linalg.lstsq(J,r,rcond=None)[0];step=1.
        before=score(state)
        while step>1/64 and score(state+step*dx)>before:step/=2
        state+=step*dx
        if np.linalg.norm(dx)<1e-6:break
    return state
def main():
    m=model();d=mj.MjData(m);rig=np.load(DATA/'rig.npz');rgb=np.load(DATA/'rgb.npy',mmap_mode='r')
    detp=cv2.aruco.DetectorParameters();detp.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX;detp.cornerRefinementWinSize=2
    det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),detp)
    r=mj.Renderer(m,height=VH,width=VW)
    prev=[None,None];hist=[];baseline=[];seen=[];times=[];masks=[]
    best_prev=[None,None];primary=[]
    target=encoder('reality_view.mp4',VW,VH)
    selectors=[np.where(m.body_rootid[m.geom_bodyid]==m.body(n).id)[0] for n in SIZES]
    for i in range(FRAMES):
        inputs=rgb[i].copy()
        start=clock();obs=detect(inputs,rig['cameras'][i],det)
        startfit=clock();prev=[fit(o,p,True,.205 if j==1 else None) for j,(o,p) in enumerate(zip(obs,prev))]
        state=np.array([p if p is not None else [0,0,-4,0] for p in prev]);stopfit=clock()
        d.qpos[:]=rig['q'][i];mid=m.body('observer').mocapid[0];ref=rig['external'][i];d.mocap_pos[mid]=ref[:3];d.mocap_quat[mid]=ref[3:]
        objects(m,d,{n:(p[:3],p[3]) for n,p in zip(SIZES,state)});mj.mj_forward(m,d);image=visual(r,d,'external');stop=clock()
        target.stdin.write(image.tobytes())
        ids=[];single=[]
        for j,o in enumerate(obs):
            if o:
                picked=max(o,key=lambda row:cv2.contourArea(row[1].astype('f')))[2]
                camera_id=np.argmin(np.linalg.norm(rig['cameras'][i,:,:3]-picked,axis=1))
                selected=[row for row in o if np.array_equal(row[2],picked)]
            else:
                camera_id=-1;selected=[]
            ids.append(int(camera_id))
            best_prev[j]=fit(selected,best_prev[j],True,.205 if j==1 else None);single.append(best_prev[j])
        primary.append(ids);baseline.append([p if p is not None else [np.nan]*4 for p in single])
        r.enable_segmentation_rendering();seg=visual(r,d,'external');r.disable_segmentation_rendering()
        masks.append(np.stack([np.isin(seg[:,:,0],s)&(seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM) for s in selectors]))
        seen.append([[len({tuple(a[2]) for a in o}),len(o)] for o in obs]);hist.append(state);times.append([startfit-start,stopfit-startfit,stop-stopfit])
    end(target);r.close();np.savez(DATA/'result.npz',poses=hist,baseline=baseline,primary=primary,seen=seen,times=times,mask=np.packbits(masks,axis=-1))
if __name__=='__main__':main()
