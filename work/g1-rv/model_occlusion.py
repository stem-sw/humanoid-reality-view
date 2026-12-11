"""Rasterize only the known robot/cart surfaces for virtual-camera occlusion testing."""
import ctypes
import itertools

import mujoco as mj
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL import shaders


VERTEX = """#version 330 core
layout(location=0) in vec3 local_point;
layout(location=1) in float geom_id;
uniform sampler2D poses;
uniform vec3 origin, rightv, upv, forward;
uniform vec2 projection;
out float eye_depth;
void main() {
    int id = int(geom_id);
    vec4 point = vec4(local_point, 1);
    vec3 delta = vec3(dot(texelFetch(poses, ivec2(0,id),0),point),
                      dot(texelFetch(poses, ivec2(1,id),0),point),
                      dot(texelFetch(poses, ivec2(2,id),0),point)) - origin;
    eye_depth = dot(delta, forward);
    gl_Position = vec4(dot(delta,rightv)*projection.x, dot(delta,upv)*projection.y,
                       eye_depth - .02, eye_depth);
}"""
FRAGMENT = """#version 330 core
in float eye_depth;
out float nearest_surface;
void main() { nearest_surface = eye_depth; }"""


def geometry(model, index):
    kind = model.geom_type[index]
    size = model.geom_size[index]
    if kind == mj.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[index]
        va, fa = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        return (model.mesh_vert[va:va+model.mesh_vertnum[mesh]],
                model.mesh_face[fa:fa+model.mesh_facenum[mesh]])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        verts = np.array(list(itertools.product((-1, 1), repeat=3))) * size
        faces = []
        for axis in range(3):
            for side in (-1, 1):
                a,b,c,d = np.flatnonzero(verts[:,axis] == side*size[axis])
                faces.extend(((a,b,c),(c,b,d)))
        return verts, faces
    theta = np.linspace(0, 2*np.pi, 33)
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        radii = [0.,size[0],size[0],0.]
        heights = [-size[1],-size[1],size[1],size[1]]
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        lat = np.linspace(-np.pi/2, np.pi/2, 13)
        radii, heights = size[0]*np.cos(lat), size[0]*np.sin(lat)
    else:
        raise ValueError(f'Unsupported visible actor shape {kind}')
    rings = [np.column_stack((r*np.cos(theta),r*np.sin(theta),np.full(len(theta),h)))
             for r,h in zip(radii,heights)]
    faces = []
    for ring in range(len(rings)-1):
        for col in range(len(theta)-1):
            a = ring*len(theta)+col
            b = a+len(theta)
            faces.extend(((a,a+1,b),(b,a+1,b+1)))
    return np.vstack(rings), faces


class ModelOcclusion:
    def __init__(self, model, destination, width, height, focal):
        self.ids = np.flatnonzero(np.isin(model.geom_group, (1,2)) & (model.geom_rgba[:,3]>0))
        self.program = shaders.compileProgram(shaders.compileShader(VERTEX,gl.GL_VERTEX_SHADER),
                                               shaders.compileShader(FRAGMENT,gl.GL_FRAGMENT_SHADER))
        self.vao = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.vao)
        vertices, faces, offset = [], [], 0
        for draw_id,index in enumerate(self.ids):
            v,f = geometry(model,index)
            vertices.append(np.column_stack((v,np.full(len(v),draw_id))))
            faces.append(np.asarray(f)+offset)
            offset += len(v)
        for target, data in [(gl.GL_ARRAY_BUFFER,np.vstack(vertices).astype('f')),
                             (gl.GL_ELEMENT_ARRAY_BUFFER,np.vstack(faces).astype('I'))]:
            buf = gl.glGenBuffers(1)
            gl.glBindBuffer(target,buf)
            gl.glBufferData(target,data.nbytes,data,gl.GL_STATIC_DRAW)
        self.count = data.size
        for attr,dim,offset in [(0,3,0),(1,1,12)]:
            gl.glEnableVertexAttribArray(attr)
            gl.glVertexAttribPointer(attr,dim,gl.GL_FLOAT,False,16,ctypes.c_void_p(offset))
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER,self.fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER,gl.GL_COLOR_ATTACHMENT0,gl.GL_TEXTURE_2D,destination,0)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)!=gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError('Incomplete actor occlusion framebuffer')
        self.poses = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D,self.poses)
        gl.glTexImage2D(gl.GL_TEXTURE_2D,0,gl.GL_RGBA32F,3,len(self.ids),0,gl.GL_RGBA,gl.GL_FLOAT,None)
        for filt in (gl.GL_TEXTURE_MIN_FILTER,gl.GL_TEXTURE_MAG_FILTER):
            gl.glTexParameteri(gl.GL_TEXTURE_2D,filt,gl.GL_NEAREST)
        gl.glUseProgram(self.program)
        gl.glUniform2f(gl.glGetUniformLocation(self.program,'projection'),2*focal/width,2*focal/height)
        self.uniforms = [gl.glGetUniformLocation(self.program,k) for k in ('origin','rightv','upv','forward')]

    def draw(self,data,origin,rotation):
        transforms=np.empty((len(self.ids),3,4),'f')
        transforms[:,:,:3]=data.geom_xmat[self.ids].reshape(-1,3,3)
        transforms[:,:,3]=data.geom_xpos[self.ids]
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER,self.fbo)
        gl.glClearBufferfv(gl.GL_COLOR,0,np.full(4,1.e4,'f'))
        gl.glBindVertexArray(self.vao)
        gl.glUseProgram(self.program)
        gl.glBindTexture(gl.GL_TEXTURE_2D,self.poses)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D,0,0,0,3,len(self.ids),gl.GL_RGBA,gl.GL_FLOAT,transforms)
        for loc,val in zip(self.uniforms,(origin,rotation[:,0],rotation[:,1],-rotation[:,2])):
            gl.glUniform3fv(loc,1,val.astype('f'))
        gl.glBlendEquation(gl.GL_MIN)
        gl.glDrawElements(gl.GL_TRIANGLES,self.count,gl.GL_UNSIGNED_INT,None)
        gl.glBlendEquation(gl.GL_FUNC_ADD)
