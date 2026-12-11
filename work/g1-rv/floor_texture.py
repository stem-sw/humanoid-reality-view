"""Project a survey-derived ground texture into the same view as actors and splats."""

import cv2
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL import shaders

VERTEX = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0, 1);
}"""
FRAGMENT = """#version 330 core
uniform sampler2D ground, actor;
uniform vec3 origin, rightv, upv, forward;
uniform vec2 size_px, first_texel;
uniform float height_m, spacing, focal;
uniform vec4 exposure;
layout(location=0) out vec4 rgb;
layout(location=1) out float nearest;
void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * size_px) / focal;
    vec3 ray = forward + uv.x * rightv + uv.y * upv;
    nearest = texelFetch(actor, ivec2(gl_FragCoord.xy), 0).r;
    rgb = vec4(0);
    if (ray.z >= -0.0001) return;
    float t = (height_m - origin.z) / ray.z;
    if (t <= 0.1 || t >= nearest) return;
    vec2 xy = origin.xy + t * ray.xy;
    vec2 st = ((xy - first_texel) / spacing + 0.5) / vec2(textureSize(ground, 0));
    vec4 texel = texture(ground, st);
    if (texel.a < 0.99) return;
    float tilt = clamp((-forward.z - exposure.x) / (exposure.y - exposure.x), 0, 1);
    rgb = vec4(texel.rgb * mix(exposure.z, exposure.w, tilt), 1);
    nearest = t;
}"""


class FloorTexture:
    def __init__(self, gpu, points, archive, width, height):
        with np.load(archive) as data:
            rgba = data["rgba"]
            first = data["origin"]
            spacing = float(data["step"])
            self.height = float(data["plane"])
            exposure = data["exposure"]
        # Keep boundary splats where the texture footprint is only partially supported.
        interior = cv2.erode(rgba[:, :, 3], np.ones((5, 5), np.uint8))
        x, y = np.rint((points[:, :2] - first) / spacing).astype(int).T
        ny, nx = interior.shape
        inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        x, y = x.clip(0, nx - 1), y.clip(0, ny - 1)
        dz = points[:, 2] - self.height
        delta = np.abs(points[:, 3:6] * 255 - rgba[y, x, :3]).mean(axis=1)
        ground = (dz < 0.055) | ((dz < 0.18) & (delta < 17))
        self.keep = ~(inside & (interior[y, x] == 255) & ground)

        self.program = shaders.compileProgram(
            shaders.compileShader(VERTEX, gl.GL_VERTEX_SHADER),
            shaders.compileShader(FRAGMENT, gl.GL_FRAGMENT_SHADER),
        )
        self.vao = gl.glGenVertexArrays(1)
        self.texture, self.nearest = gl.glGenTextures(2)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D,
            0,
            gl.GL_RGBA8,
            nx,
            ny,
            0,
            gl.GL_RGBA,
            gl.GL_UNSIGNED_BYTE,
            rgba,
        )
        for p in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, p, gl.GL_LINEAR)
        for p in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, p, gl.GL_CLAMP_TO_BORDER)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.nearest)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D,
            0,
            gl.GL_R32F,
            width,
            height,
            0,
            gl.GL_RED,
            gl.GL_FLOAT,
            None,
        )
        for p in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, p, gl.GL_NEAREST)
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        for attachment, texture in (
            (gl.GL_COLOR_ATTACHMENT0, gpu.frame),
            (gl.GL_COLOR_ATTACHMENT1, self.nearest),
        ):
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER, attachment, gl.GL_TEXTURE_2D, texture, 0
            )
        gl.glDrawBuffers(2, [gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT1])
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Incomplete floor texture framebuffer")
        gl.glUseProgram(self.program)

        def loc(name):
            return gl.glGetUniformLocation(self.program, name)

        gl.glUniform2f(loc("size_px"), width, height)
        gl.glUniform2f(loc("first_texel"), *first)
        gl.glUniform4f(loc("exposure"), *exposure)
        gl.glUniform1f(loc("spacing"), spacing)
        gl.glUniform1f(loc("height_m"), self.height)
        gl.glUniform1f(loc("focal"), gpu.f)
        gl.glUniform1i(loc("ground"), 1)
        gl.glUniform1i(loc("actor"), 0)
        self.pose_uniforms = [loc(k) for k in ("origin", "rightv", "upv", "forward")]

    def draw(self, actor_depth, origin, rotation):
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glUseProgram(self.program)
        gl.glBindVertexArray(self.vao)
        gl.glBindTexture(gl.GL_TEXTURE_2D, actor_depth)
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        for loc, value in zip(
            self.pose_uniforms,
            (origin, rotation[:, 0], rotation[:, 1], -rotation[:, 2]),
        ):
            gl.glUniform3fv(loc, 1, value.astype("f"))
        gl.glDisablei(gl.GL_BLEND, 1)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
