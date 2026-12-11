from scene import *
import subprocess, math
def encoder(name,w,h):
    return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(RATE),'-i','-','-c:v','libx264','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/name)],stdin=subprocess.PIPE)
def end(p):
    p.stdin.close()
    if p.wait(): raise RuntimeError('video encoding failed')
def ik(m,d):
    specs=[]
    for side in ('left','right'):
        joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(side+'_') and any(s in m.joint(j).name for s in ('shoulder','elbow','wrist'))]
        specs.append((m.site(side+'_grip').id,m.jnt_qposadr[joints],m.jnt_dofadr[joints],m.jnt_range[joints]))
    def solve(goals):
        for it in range(45):
            mj.mj_forward(m,d)
            errors=[]
            for goal,(site,q,v,lim) in zip(goals,specs):
                e=goal-d.site_xpos[site];errors.append(np.linalg.norm(e))
                jac=np.zeros((3,m.nv));mj.mj_jacSite(m,d,jac,None,site);J=jac[:,v]
                dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*.0012,e)
                d.qpos[q]=np.clip(d.qpos[q]+np.clip(dq,-.17,.17),*lim.T)
            if max(errors)<.0006: break
        mj.mj_forward(m,d)
        return np.array([d.site_xpos[s[0]].copy() for s in specs])
    return solve
def prep(m,d,solve,i):
    t=i/RATE;base,yaw,core,goals=motion(t)
    d.qpos[:3]=base;d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    for side,sgn in [('left',1),('right',-1)]:
        amp=(smooth((t-4.2)/.8)-smooth((t-10.1)/.8))
        swing=amp*np.sin(2*np.pi*(t-4.7)/1.02)*sgn
        for joint,val in [('hip_pitch',-.13-.39*swing),('knee',.26+.39*max(swing,0)),('ankle_pitch',-.13+.22*swing)]:
            d.qpos[m.joint(side+'_'+joint+'_joint').qposadr]=val
    mj.mj_forward(m,d)
    soles=[]
    for side in ('left','right'):
        mesh=m.mesh(side+'_ankle_roll_link').id
        geom=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==mesh))[0]
        vert=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
        soles.append(np.min(vert@d.geom_xmat[geom].reshape(3,3)[2]+d.geom_xpos[geom,2]))
    d.qpos[2]-=min(soles)
    actual=solve(goals)
    return t,base,yaw,core,actual
def objects(m,d,poses):
    for name,(pos,yaw) in poses.items():
        mid=m.body(name).mocapid[0]
        d.mocap_pos[mid]=pos;d.mocap_quat[mid]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
def visual(r,d,cam):
    r.update_scene(d,camera=cam)
    return r.render()
def main():
    m=model();d=mj.MjData(m);sol=ik(m,d)
    for side in ('left','right'):d.qpos[m.joint(side+'_elbow_joint').qposadr]=1.
    r=mj.Renderer(m,height=VH,width=VW); e=encoder('gt.mp4',VW,VH)
    truth=[];enc=[];cams=[];ref=[];tips=[]; stages=[]
    attached=False;delivered=False;pos=None
    for i in range(FRAMES):
        t,base,yaw,core,hands=prep(m,d,sol,i); tips.append(hands)
        if pos is None:pos=core.copy()
        center=hands.mean(axis=0)
        if not attached and not delivered and t<3 and np.linalg.norm(center-pos)<.011 and np.linalg.norm(hands[0]-hands[1])<.305: attached=True
        if attached:pos=center.copy()
        if attached and t>=12.8 and abs(pos[2]-(.724+.077))<.006 and np.linalg.norm(pos[:2]-[6,-2.116])<.012:attached=False;delivered=True;pos[2]=.801
        stage='carry' if attached else ('placed' if delivered else 'approach')
        parcel_yaw=yaw if attached else np.pi/2
        # An independently moving trolley passes alongside the robot.
        cart=np.array([5.00,-3.65+3.12*smooth((t-3.5)/4.5),.205])
        poses={'parcel':(pos,parcel_yaw),'cart':(cart,np.pi/2)}
        stages.append(stage);objects(m,d,poses);camera_pose(m,d,base,i/(FRAMES-1));mj.mj_forward(m,d)
        rgb=visual(r,d,'external');e.stdin.write(rgb.tobytes())
        if i in (16,63,131):cv2.imwrite(str(OUT/f'gt_{i:03d}.jpg'),rgb[:,:,::-1])
        enc.append(d.qpos.copy());cams.append([[*d.cam_xpos[m.camera(f'rgb{k}').id],*d.cam_xmat[m.camera(f'rgb{k}').id].ravel()] for k in range(8)])
        mid=m.body('observer').mocapid[0];ref.append(np.r_[d.mocap_pos[mid],d.mocap_quat[mid]])
        truth.append([np.r_[p,y] for p,y in poses.values()])
    end(e);r.close()
    np.savez(DATA/'ground_truth.npz',poses=truth,stages=stages,tips=tips)
    np.savez(DATA/'rig.npz',q=enc,cameras=cams,external=ref)
    assert delivered, (pos,stages[-1])
    print('GT ready',np.unique(stages,return_counts=True),flush=True)
    r=mj.Renderer(m,height=H,width=W); big=mj.Renderer(m,height=VH,width=VW)
    e=encoder('head_8view.mp4',W*2,H)
    mm=np.lib.format.open_memmap(DATA/'rgb.npy',mode='w+',dtype='uint8',shape=(FRAMES,8,H,W,3))
    masks=[]; selectors=[]
    for name in SIZES:
        body=m.body(name).id;children=[j for j in range(m.nbody) if m.body_rootid[j]==body]
        selectors.append(np.where(np.isin(m.geom_bodyid,children))[0])
    for i in range(FRAMES):
        d.qpos[:]=enc[i];objects(m,d,{name:(p[:3],p[3]) for name,p in zip(SIZES,truth[i])});mid=m.body('observer').mocapid[0];d.mocap_pos[mid]=ref[i][:3];d.mocap_quat[mid]=ref[i][3:];mj.mj_forward(m,d)
        for k in range(8):mm[i,k]=visual(r,d,f'rgb{k}')
        small=[cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA) for a in mm[i]]
        for k,img in enumerate(small):cv2.putText(img,f'{45*k:03d} deg',(7,18),0,.48,(255,255,255),1,cv2.LINE_AA)
        e.stdin.write(np.vstack([np.hstack(small[:4]),np.hstack(small[4:])]).tobytes())
        big.enable_segmentation_rendering();seg=visual(big,d,'external');big.disable_segmentation_rendering()
        masks.append(np.stack([np.isin(seg[:,:,0],s)&(seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM) for s in selectors]))
    mm.flush();np.savez_compressed(DATA/'gt_masks.npz',mask=np.packbits(masks,axis=-1));end(e);r.close();big.close()
if __name__=='__main__':main()
