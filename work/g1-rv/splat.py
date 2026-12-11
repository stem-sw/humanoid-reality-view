"""GPU screen-space covariance projection and depth-sorted alpha blending of survey Gaussians."""
from scene import *
from OpenGL import GL as gl
from OpenGL.GL import shaders
from time import perf_counter as clock
from capture import objects,encoder,end
import json,sys
from track import detect, fit
VERT="""#version 330 core
layout(location=0) in vec3 world;
layout(location=1) in vec3 color;
layout(location=2) in vec3 normal;
uniform vec3 origin, rightv, upv, fw;
uniform float width,height,focal,base_radius;
uniform int detail_start;
out vec3 rgb;
flat out vec3 invcov;
flat out float diam;
flat out float z;
void main(){
 vec3 p=world-origin; z=dot(p,fw);
 vec2 uv=vec2(dot(p,rightv),dot(p,upv))/max(z,.05);
 gl_Position=vec4(uv*2.*focal/vec2(width,height),0,1);
 vec2 n=vec2(dot(normal,rightv),dot(normal,upv))-uv*dot(normal,fw);
 float radius=gl_VertexID >= detail_start ? .0075 : base_radius;
 float sz=pow(radius*focal/max(z,.05),2);
 float a=sz*(1.+uv.x*uv.x-.91*n.x*n.x)+.3;
 float b=sz*(uv.x*uv.y-.91*n.x*n.y);
 float c=sz*(1.+uv.y*uv.y-.91*n.y*n.y)+.3;
 float det=max(a*c-b*b,.02); invcov=vec3(c,-2.*b,a)/det;
 float eig=(a+c+sqrt((a-c)*(a-c)+4.*b*b))*.5;
 diam=clamp(ceil(5.8*sqrt(eig)),2.,120.);gl_PointSize=diam;rgb=color;
}
"""
FRAG="""#version 330 core
in vec3 rgb;
flat in vec3 invcov;
flat in float diam;
flat in float z;
uniform sampler2D foreground;
out vec4 pixel;
void main(){
 if(z>texelFetch(foreground,ivec2(gl_FragCoord.xy),0).r+.002) discard;
 vec2 p=(gl_PointCoord-vec2(.5))*diam;
 float q=dot(invcov,vec3(p.x*p.x,p.x*p.y,p.y*p.y));
 if(q>8.4) discard;
 pixel=vec4(rgb,.94*exp(-.5*q));
}
"""
class Splat:
    def __init__(self,points,*,spatial=False,floor_atlas=None,detail_start=None):
        self.context=mj.GLContext(VW,VH);self.context.make_current()
        self.device=gl.glGetString(gl.GL_RENDERER).decode();self.prog=shaders.compileProgram(shaders.compileShader(VERT,gl.GL_VERTEX_SHADER),shaders.compileShader(FRAG,gl.GL_FRAGMENT_SHADER))
        self.vao=gl.glGenVertexArrays(1);gl.glBindVertexArray(self.vao)
        vbo=gl.glGenBuffers(1);gl.glBindBuffer(gl.GL_ARRAY_BUFFER,vbo);gl.glBufferData(gl.GL_ARRAY_BUFFER,points.nbytes,points,gl.GL_STATIC_DRAW)
        import ctypes
        for j in range(3):
            gl.glEnableVertexAttribArray(j);gl.glVertexAttribPointer(j,3,gl.GL_FLOAT,False,36,ctypes.c_void_p(12*j))
        self.order=gl.glGenBuffers(1);gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER,self.order)
        self.xyz=np.ascontiguousarray(points[:,:3])
        self.spatial=None
        if spatial:
            from spatial_order import SpatialOrder
            self.spatial=SpatialOrder(self.xyz)
        self.frame,self.depth=gl.glGenTextures(2)
        for tex,fmt,channels,dtype in [(self.frame,gl.GL_RGB8,gl.GL_RGB,gl.GL_UNSIGNED_BYTE),(self.depth,gl.GL_R32F,gl.GL_RED,gl.GL_FLOAT)]:
            gl.glBindTexture(gl.GL_TEXTURE_2D,tex);gl.glTexImage2D(gl.GL_TEXTURE_2D,0,fmt,VW,VH,0,channels,dtype,None)
            for p in (gl.GL_TEXTURE_MAG_FILTER,gl.GL_TEXTURE_MIN_FILTER):gl.glTexParameteri(gl.GL_TEXTURE_2D,p,gl.GL_NEAREST)
        self.fbo=gl.glGenFramebuffers(1);gl.glBindFramebuffer(gl.GL_FRAMEBUFFER,self.fbo);gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER,gl.GL_COLOR_ATTACHMENT0,gl.GL_TEXTURE_2D,self.frame,0)
        assert gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)==gl.GL_FRAMEBUFFER_COMPLETE
        gl.glViewport(0,0,VW,VH);gl.glUseProgram(self.prog);gl.glEnable(gl.GL_PROGRAM_POINT_SIZE);gl.glEnable(gl.GL_POINT_SPRITE);gl.glPointParameteri(gl.GL_POINT_SPRITE_COORD_ORIGIN,gl.GL_LOWER_LEFT)
        gl.glEnable(gl.GL_BLEND);gl.glBlendFunc(gl.GL_SRC_ALPHA,gl.GL_ONE_MINUS_SRC_ALPHA)
        self.u={n:gl.glGetUniformLocation(self.prog,n) for n in ('origin','rightv','upv','fw','width','height','focal','foreground')}
        gl.glUniform1f(gl.glGetUniformLocation(self.prog, "base_radius"), .0135 if "--fine" in sys.argv else .022)
        gl.glUniform1i(gl.glGetUniformLocation(self.prog, "detail_start"), len(points) if detail_start is None else int(detail_start))
        self.f=VH/2/np.tan(np.deg2rad(43/2))
        for n,val in [('width',VW),('height',VH),('focal',self.f)]:gl.glUniform1f(self.u[n],val)
        gl.glUniform1i(self.u['foreground'],0)
        self.floor = None
        if floor_atlas is not None:
            from floor_texture import FloorTexture
            self.floor = FloorTexture(self, points, floor_atlas, VW, VH)

    def draw(self,p,rot,fg,depth=None,*,actor_data=None,use_floor=True):
        self.context.make_current()
        if actor_data is not None:
            self.actor_occlusion.draw(actor_data,p,rot)
        elif depth is not None:
            gl.glBindTexture(gl.GL_TEXTURE_2D,self.depth)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D,0,0,0,VW,VH,gl.GL_RED,gl.GL_FLOAT,np.ascontiguousarray(depth[::-1]))
        else:
            raise ValueError("Supply actor geometry or a foreground depth image")
        gl.glBindTexture(gl.GL_TEXTURE_2D,self.frame)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D,0,0,0,VW,VH,gl.GL_RGB,gl.GL_UNSIGNED_BYTE,np.ascontiguousarray(fg[::-1]))
        textured = use_floor and self.floor is not None and p[2] > self.floor.height
        if textured:
            self.floor.draw(self.depth, p, rot)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER,self.fbo)
        gl.glUseProgram(self.prog)
        gl.glBindVertexArray(self.vao)
        gl.glBindTexture(gl.GL_TEXTURE_2D,self.floor.nearest if textured else self.depth)
        for n,v in [('origin',p),('rightv',rot[:,0]),('upv',rot[:,1]),('fw',-rot[:,2])]:gl.glUniform3fv(self.u[n],1,v.astype('f'))
        if self.spatial is not None:
            idx=self.spatial.indices(p,rot,VW/(2*self.f),VH/(2*self.f))
        else:
            r=rot.astype('f'); shift=p.astype('f')@r; cp=self.xyz@r-shift;z=-cp[:,2]
            ids=np.flatnonzero((z>.1)&(np.abs(cp[:,0])<z*(VW/2)/self.f+.15)&(np.abs(cp[:,1])<z*(VH/2)/self.f+.15))
            idx=ids[np.argsort((-z[ids]*200).astype('i'),kind='stable')].astype('I')
        if textured:
            idx = idx[self.floor.keep[idx]]
        gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER,idx.nbytes,idx,gl.GL_STREAM_DRAW);gl.glDrawElements(gl.GL_POINTS,len(idx),gl.GL_UNSIGNED_INT,None)
        return np.frombuffer(gl.glReadPixels(0,0,VW,VH,gl.GL_RGB,gl.GL_UNSIGNED_BYTE),np.uint8).reshape(VH,VW,3)[::-1].copy()
def main():
    m=model();d=mj.MjData(m);rig=np.load(DATA/'rig.npz');est=np.load(DATA/'result.npz');r=mj.Renderer(m,height=VH,width=VW)
    actors=[m.body(n).id for n in ('pelvis','parcel','cart')]
    m.geom_group[:]=np.isin(m.body_rootid[m.geom_bodyid],actors).astype(int)
    opt=mj.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[1]=1;opt.sitegroup[:]=0
    fine='--fine' in sys.argv
    measure='--benchmark' in sys.argv
    gpu=Splat(np.load(DATA/('gaussians_fine.npy' if fine else 'gaussians.npy')));p=None if measure else encoder('gaussian_fine.mp4' if fine else 'gaussian_reality_view.mp4',VW,VH);times=[]
    if measure:
        rgb=np.load(DATA/'rgb.npy',mmap_mode='r')
        detp=cv2.aruco.DetectorParameters();detp.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX;detp.cornerRefinementWinSize=2
        det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),detp)
        prev=[None,None]
    q=rig['q'];ext=rig['external'];cams=rig['cameras']
    for idx in range(FRAMES*(3 if measure else 1)):
        i=idx%FRAMES
        if i==0:prev=[None,None]
        t=clock()
        if measure:
            obs=detect(rgb[i],cams[i],det)
            prev=[fit(o,p0,True,.205 if j==1 else None) for j,(o,p0) in enumerate(zip(obs,prev))]
            state=[v if v is not None else [0,0,-4,0] for v in prev]
        else:state=est['poses'][i]
        traced=clock()
        d.qpos[:]=q[i];mid=m.body('observer').mocapid[0];ref=ext[i];d.mocap_pos[mid]=ref[:3];d.mocap_quat[mid]=ref[3:]
        objects(m,d,{n:(v[:3],v[3]) for n,v in zip(SIZES,state)});mj.mj_forward(m,d)
        r.update_scene(d,camera='external',scene_option=opt);fg=r.render();r.enable_depth_rendering();depth=r.render();r.disable_depth_rendering()
        cam=m.camera('external').id;im=gpu.draw(d.cam_xpos[cam],d.cam_xmat[cam].reshape(3,3),fg,depth)
        times.append([traced-t,clock()-traced])
        if measure:continue
        p.stdin.write(im.tobytes())
        if i in (16,63,131):cv2.imwrite(str(OUT/(('fine' if fine else 'gs')+f'_{i:03d}.jpg')),im[:,:,::-1])
    if p:end(p)
    np.save(DATA/(('fine_' if fine else '')+('benchmark.npy' if measure else 'splat_times.npy')),times);print(gpu.device);r.close();gpu.context.free()
if __name__=='__main__':main()
