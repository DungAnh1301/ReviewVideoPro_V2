"""GPU Preview Renderer (OpenGL shader) cho Studio Khung Hình — ReviewVideo Pro V2.

Xử lý màu và ghép lớp của khung preview dùng GPU (RTX/Intel/AMD qua OpenGL):
  - Nạp khung video (BGR uint8) trực tiếp lên texture + mipmap do GPU tạo.
  - Smart HDR, 8-Color HSL, Light/Color, làm nét, vignette: tính trong fragment shader.
  - Bộ lọc CapCut PC gốc: LUT 64³ đóng gói thành atlas 512×512 RGBA32F, tra tam tuyến tính
    bằng phần cứng texture filtering (GL_LINEAR) + trộn cường độ %.
  - Nền blur dùng ảnh Gaussian nhỏ, cùng công thức với CPU preview và bản xuất.
  - Ghép lớp: nền trong khung, video graded, viền crop bo góc, phần video tràn khung mờ 28%,
    chế độ so sánh GỐC/HDR (split).
Overlay chữ/khung kéo (title, sub karaoke, safe-zone, handles) vẫn vẽ bằng QPainter đè lên trên.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject

from core.canvas_backgrounds import blur_work_size, render_live_blur_bgr

# Raw OpenGL constants (desktop GL, tương thích OpenGL 3.3+)
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_RGB8 = 0x8051
GL_RGB = 0x1907
GL_BGR = 0x80E0
GL_RGBA = 0x1908
GL_RGBA32F = 0x8814
GL_FLOAT = 0x1406
GL_UNSIGNED_BYTE = 0x1401
GL_LINEAR = 0x2601
GL_LINEAR_MIPMAP_LINEAR = 0x2703
GL_CLAMP_TO_EDGE = 0x812F
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_UNPACK_ALIGNMENT = 0x0CF5
GL_BLEND = 0x0BE2
GL_DEPTH_TEST = 0x0B71
GL_SCISSOR_TEST = 0x0C11
GL_TRIANGLES = 0x0004

_VERT_SRC = """
#version 330 core
void main() {
    // Attribute-less full-screen triangle
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

_FRAG_SRC = r"""
#version 330 core
out vec4 fragColor;

uniform float u_dpr;
uniform vec2 u_view;
uniform vec4 u_crect;
uniform vec4 u_vrect;
uniform vec4 u_hrect;
uniform float u_rad;
uniform float u_step_x;
uniform float u_step_y;

uniform sampler2D u_tex;
uniform sampler2D u_lut_atlas;
uniform sampler2D u_bg_tex;

uniform int u_has_frame;
uniform int u_split_on;
uniform float u_split_x;

// Grading
uniform int u_color_enabled;
uniform float u_hdr;
uniform float u_bright;
uniform float u_contrast;
uniform float u_highlights;
uniform float u_shadows;
uniform float u_sat;
uniform float u_vib;
uniform float u_temp;
uniform float u_tint;
uniform float u_sharpen;
uniform float u_vignette;
uniform int u_hsl_active;
uniform vec4 u_hsl_p0[8];   // center_deg, half_width_deg, dh_deg_shift, ds_scale
uniform vec4 u_hsl_p1[8];   // dl_shift, active(1/0), -, -
uniform int u_use_filter;
uniform float u_filter_intensity;
uniform float u_filter_sharp;
uniform vec4 u_vig_rect;    // vùng crop trong uv nguồn (x0, y0, w, h)

// Background
uniform int u_bg_mode;      // 1 black | 2 color | 3 texture(blur/style/image) | 4 gradient
uniform vec3 u_bg_color;
uniform float u_bg_tex_aspect;

vec3 rgb2hsv(vec3 c) {
    float mx = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float d = mx - mn;
    float h = 0.0;
    if (d > 1e-6) {
        if (mx == c.r) h = mod(60.0 * ((c.g - c.b) / d), 360.0);
        else if (mx == c.g) h = 60.0 * ((c.b - c.r) / d) + 120.0;
        else h = 60.0 * ((c.r - c.g) / d) + 240.0;
    }
    float s = (mx <= 1e-6) ? 0.0 : d / mx;
    return vec3(h, s, mx);
}

vec3 hsv2rgb(vec3 hsv) {
    float h = mod(hsv.x, 360.0);
    float s = clamp(hsv.y, 0.0, 1.0);
    float v = clamp(hsv.z, 0.0, 1.0);
    float c = v * s;
    float hp = h / 60.0;
    float x = c * (1.0 - abs(mod(hp, 2.0) - 1.0));
    vec3 rgb;
    if (hp < 1.0) rgb = vec3(c, x, 0.0);
    else if (hp < 2.0) rgb = vec3(x, c, 0.0);
    else if (hp < 3.0) rgb = vec3(0.0, c, x);
    else if (hp < 4.0) rgb = vec3(0.0, x, c);
    else if (hp < 5.0) rgb = vec3(x, 0.0, c);
    else rgb = vec3(c, 0.0, x);
    return rgb + vec3(v - c);
}

vec3 capcutLut(vec3 img) {
    // LUT 64³: tile k = blue index (k%8, k//8); trong tile: cột = R, hàng = G
    float bv = clamp(img.b, 0.0, 1.0) * 63.0;
    float k0 = floor(bv);
    float fk = bv - k0;
    float k1 = min(k0 + 1.0, 63.0);
    vec2 t0 = vec2(mod(k0, 8.0), floor(k0 / 8.0));
    vec2 t1 = vec2(mod(k1, 8.0), floor(k1 / 8.0));
    vec2 in_tile = (clamp(img.rg, 0.0, 1.0) * 63.0 + 0.5) / 64.0;
    vec3 a = texture(u_lut_atlas, (t0 + in_tile) / 8.0).rgb;
    vec3 b = texture(u_lut_atlas, (t1 + in_tile) / 8.0).rgb;
    return mix(a, b, fk);
}

vec3 gradeRGB(vec3 c) {
    if (u_color_enabled == 0) return clamp(c, 0.0, 1.0);
    vec3 img = clamp(c, 0.0, 1.0);

    // 1. HDR (không clarity — khớp bản render FFmpeg bake cube skip_spatial)
    if (u_hdr > 0.001) {
        float luma = 0.299 * img.r + 0.587 * img.g + 0.114 * img.b;
        float shadow_lift = pow(clamp(1.0 - luma, 0.0, 1.0), 2.0) * (0.28 * u_hdr);
        float hi_compress = pow(clamp(luma, 0.0, 1.0), 2.4) * (-0.16 * u_hdr);
        img = clamp(img + vec3(shadow_lift + hi_compress), 0.0, 1.0);
        float mean_c = (img.r + img.g + img.b) / 3.0;
        img = clamp(mix(vec3(mean_c), img, 1.0 + 0.18 * u_hdr), 0.0, 1.0);
    }
    // 2. Highlights & Shadows
    if (abs(u_highlights) > 0.001 || abs(u_shadows) > 0.001) {
        float luma = 0.299 * img.r + 0.587 * img.g + 0.114 * img.b;
        float delta = 0.0;
        if (abs(u_shadows) > 0.001) delta += pow(clamp(1.0 - luma, 0.0, 1.0), 1.8) * (u_shadows * 0.32);
        if (abs(u_highlights) > 0.001) delta += pow(clamp(luma, 0.0, 1.0), 1.8) * (u_highlights * 0.28);
        img = clamp(img + vec3(delta), 0.0, 1.0);
    }
    // 3. Brightness & Contrast
    if (abs(u_bright) > 0.001) img = clamp(img + vec3(u_bright * 0.45), 0.0, 1.0);
    if (abs(u_contrast) > 0.001) {
        float f = 1.0 + u_contrast * 0.65;
        img = clamp((img - 0.5) * f + 0.5, 0.0, 1.0);
    }
    // 4. Temperature & Tint
    if (abs(u_temp) > 0.001) {
        img.r = clamp(img.r * (1.0 + u_temp * 0.16), 0.0, 1.0);
        img.b = clamp(img.b * (1.0 - u_temp * 0.16), 0.0, 1.0);
    }
    if (abs(u_tint) > 0.001) {
        img.g = clamp(img.g * (1.0 - u_tint * 0.12), 0.0, 1.0);
        img.r = clamp(img.r * (1.0 + u_tint * 0.06), 0.0, 1.0);
        img.b = clamp(img.b * (1.0 + u_tint * 0.06), 0.0, 1.0);
    }
    // 5. Global Saturation & Smart Vibrance
    if (abs(u_sat) > 0.001 || abs(u_vib) > 0.001) {
        float luma = 0.299 * img.r + 0.587 * img.g + 0.114 * img.b;
        if (abs(u_sat) > 0.001) {
            float f = max(0.0, 1.0 + u_sat * 0.85);
            img = clamp(mix(vec3(luma), img, f), 0.0, 1.0);
        }
        if (abs(u_vib) > 0.001) {
            float cur_sat = max(img.r, max(img.g, img.b)) - min(img.r, min(img.g, img.b));
            float f = 1.0 + u_vib * 0.75 * (1.0 - cur_sat);
            img = clamp(mix(vec3(luma), img, f), 0.0, 1.0);
        }
    }
    // 6. 8-Color HSL
    if (u_hsl_active == 1) {
        vec3 hsv = rgb2hsv(img);
        float gate = clamp(hsv.y * 4.5, 0.0, 1.0);
        float h_shift = 0.0;
        float s_scale = 1.0;
        float v_shift = 0.0;
        for (int i = 0; i < 8; i++) {
            if (u_hsl_p1[i].y > 0.5) {
                float diff = abs(hsv.x - u_hsl_p0[i].x);
                diff = min(diff, 360.0 - diff);
                float t = clamp(diff / max(1.0, u_hsl_p0[i].y), 0.0, 1.0);
                float w = 0.5 * (1.0 + cos(t * 3.141592653589793)) * gate;
                h_shift += w * u_hsl_p0[i].z;
                s_scale += w * u_hsl_p0[i].w;
                v_shift += w * u_hsl_p1[i].x;
            }
        }
        hsv.x = mod(hsv.x + h_shift, 360.0);
        hsv.y = clamp(hsv.y * max(0.0, s_scale), 0.0, 1.0);
        hsv.z = clamp(hsv.z + v_shift, 0.0, 1.0);
        img = clamp(hsv2rgb(hsv), 0.0, 1.0);
    }
    // 8. Bộ lọc CapCut PC gốc (LUT 64³ + cường độ)
    if (u_use_filter == 1) {
        img = clamp(mix(img, capcutLut(img), u_filter_intensity), 0.0, 1.0);
    }
    return img;
}

vec3 gradedAt(vec2 uv) {
    return gradeRGB(texture(u_tex, uv).rgb);
}

// Grade + phóng toàn cục + làm nét chung + vignette (đúng thứ tự chuỗi FFmpeg:
// lut3d → unsharp(cg_sharpen) → vignette). Chưa gồm pass làm nét riêng của bộ lọc CapCut.
vec3 spatialBase(vec2 uv) {
    vec3 g0 = gradedAt(uv);
    vec2 dx = vec2(u_step_x, 0.0);
    vec2 dy = vec2(0.0, u_step_y);
    // Làm nét chung (cg_sharpen): Gaussian sigma 1.2 xấp xỉ 3×3
    if (u_sharpen > 0.001) {
        vec3 blur = g0 * 0.1747
            + (gradedAt(uv + dx) + gradedAt(uv - dx) + gradedAt(uv + dy) + gradedAt(uv - dy)) * 0.1216
            + (gradedAt(uv + dx + dy) + gradedAt(uv + dx - dy) + gradedAt(uv - dx + dy) + gradedAt(uv - dx - dy)) * 0.0847;
        g0 = clamp(g0 + (g0 - blur) * (u_sharpen * 1.15), 0.0, 1.0);
    }
    // Vignette theo vùng crop (giống FFmpeg: sau crop/scale)
    if (u_vignette > 0.001) {
        vec2 nuv = (clamp(uv, 0.0, 1.0) - u_vig_rect.xy) / max(u_vig_rect.zw, vec2(1e-4));
        vec2 n = nuv * 2.0 - 1.0;
        float mask = clamp(1.0 - dot(n, n) * (0.42 * u_vignette), 0.18, 1.0);
        g0 *= mask;
    }
    return g0;
}

vec3 gradedSpatial(vec2 uv) {
    vec3 g0 = spatialBase(uv);
    vec2 dx = vec2(u_step_x, 0.0);
    vec2 dy = vec2(0.0, u_step_y);
    // Pass làm nét riêng của bộ lọc CapCut (4K/Sống động...): kernel 4 lân cận,
    // chạy SAU vignette và lấy lân cận trên ảnh đã grade+vignette (giống unsharp cuối chuỗi FFmpeg)
    if (u_filter_sharp > 0.02) {
        float a = min(u_filter_sharp, 2.5);
        vec3 nb = spatialBase(uv + dx) + spatialBase(uv - dx) + spatialBase(uv + dy) + spatialBase(uv - dy);
        g0 = clamp(g0 * (1.0 + a) - nb * (a * 0.25), 0.0, 1.0);
    }
    return g0;
}

vec3 gradientColor(vec2 q) {
    float t = clamp(q.x * (u_crect.z * u_crect.z) / max(u_crect.z * u_crect.z + u_crect.w * u_crect.w, 1e-4)
                  + q.y * (u_crect.w * u_crect.w) / max(u_crect.z * u_crect.z + u_crect.w * u_crect.w, 1e-4), 0.0, 1.0);
    vec3 c0 = vec3(0.1176, 0.1608, 0.2314);   // #1E293B
    vec3 c1 = vec3(0.0588, 0.0902, 0.1647);   // #0F172A
    vec3 c2 = vec3(0.1176, 0.1059, 0.2941);   // #1E1B4B
    if (t < 0.5) return mix(c0, c1, t * 2.0);
    return mix(c1, c2, (t - 0.5) * 2.0);
}

vec3 bgTexColor(vec2 q, float canvas_aspect) {
    vec2 sc = vec2(1.0);
    if (u_bg_tex_aspect > canvas_aspect) sc.x = canvas_aspect / u_bg_tex_aspect;
    else sc.y = u_bg_tex_aspect / canvas_aspect;
    vec2 uv = (q - 0.5) * sc + 0.5;
    return texture(u_bg_tex, uv).rgb;
}

float sdRoundBox(vec2 p, vec2 b, float r) {
    r = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

void main() {
    vec2 p = vec2(gl_FragCoord.x / u_dpr, u_view.y - gl_FragCoord.y / u_dpr);
    vec3 stage = vec3(0.0275, 0.0392, 0.0627);   // #070A10
    vec3 outCol = stage;

    vec2 cmin = u_crect.xy;
    vec2 cmax = cmin + u_crect.zw;
    bool in_crect = (p.x >= cmin.x && p.x < cmax.x && p.y >= cmin.y && p.y < cmax.y);

    vec2 hc = u_hrect.xy + u_hrect.zw * 0.5;
    float hd = sdRoundBox(p - hc, u_hrect.zw * 0.5, u_rad);
    float in_h = clamp(0.5 - hd, 0.0, 1.0);

    vec2 vuv = (p - u_vrect.xy) / max(u_vrect.zw, vec2(1e-4));
    bool in_v = (vuv.x >= 0.0 && vuv.x <= 1.0 && vuv.y >= 0.0 && vuv.y <= 1.0);

    vec3 vcol = vec3(0.0);
    float vcov = 0.0;
    if (u_has_frame == 1 && in_h > 0.0 && in_v) {
        vcov = in_h;
        if (u_split_on == 1 && p.x < u_split_x) {
            vcol = texture(u_tex, vuv).rgb;
        } else {
            vcol = gradedSpatial(vuv);
        }
    }

    if (in_crect) {
        vec2 q = (p - cmin) / u_crect.zw;
        float ca = u_crect.z / max(u_crect.w, 1.0);
        vec3 bg = gradientColor(q);
        if (u_bg_mode == 1) bg = vec3(0.0);
        else if (u_bg_mode == 2) bg = u_bg_color;
        else if (u_bg_mode == 3) bg = bgTexColor(q, ca);
        outCol = bg;
        if (vcov > 0.0) outCol = mix(outCol, vcol, vcov);
    } else {
        if (vcov > 0.0) outCol = mix(stage, vcol, 0.28 * vcov);
    }
    fragColor = vec4(outCol, 1.0);
}
"""


def _build_lut_atlas(eff_rgb: np.ndarray) -> np.ndarray:
    """Đóng gói LUT 64³ [b,g,r,3] RGB float [0..1] thành atlas 512×512 RGBA32F (8×8 ô 64×64)."""
    atlas = np.empty((512, 512, 4), dtype=np.float32)
    for k in range(64):
        ty, tx = divmod(k, 8)
        atlas[ty * 64:(ty + 1) * 64, tx * 64:(tx + 1) * 64, :3] = eff_rgb[k]
        atlas[ty * 64:(ty + 1) * 64, tx * 64:(tx + 1) * 64, 3] = 1.0
    return np.ascontiguousarray(atlas)


class PreviewGPURenderer:
    """Bộ render OpenGL cho khung preview. Mọi hàm phải gọi khi GL context đang current."""

    def __init__(self, fn: Any):
        self.fn = fn
        self.prog: QOpenGLShaderProgram | None = None
        self.vao: QOpenGLVertexArrayObject | None = None
        self._locs: dict[str, int] = {}
        self.video_tex: int = 0
        self.frame_sz: tuple[int, int] = (0, 0)
        self._bgr_upload = True
        self._lut_tex: dict[str, int] = {}
        self._bg_tex: dict[str, int] = {}
        self._bg_aspects: dict[str, float] = {}
        self._frame_bgr: np.ndarray | None = None
        self._live_bg_tex = 0
        self._live_bg_size = (0, 0)
        self._live_bg_key: tuple[int, int, int] | None = None
        self._error: str = ""

    # ------------------------------------------------------------------ init
    def initialize(self) -> bool:
        fn = self.fn
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERT_SRC):
            self._error = "vertex: " + str(prog.log())
            return False
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SRC):
            self._error = "fragment: " + str(prog.log())
            return False
        if not prog.link():
            self._error = "link: " + str(prog.log())
            return False
        self.prog = prog
        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            self._error = "VAO create failed"
            return False
        self.vao = vao
        # Texture video
        self.video_tex = self._gen_tex()
        fn.glBindTexture(GL_TEXTURE_2D, self.video_tex)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        # 1×1 placeholder để texture luôn hợp lệ trước khi có khung
        placeholder = np.zeros((1, 1, 3), dtype=np.uint8)
        fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 1, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, placeholder)
        fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
        # Unit 1/2 mặc định trỏ về texture 0
        fn.glActiveTexture(GL_TEXTURE0 + 1)
        fn.glBindTexture(GL_TEXTURE_2D, 0)
        fn.glActiveTexture(GL_TEXTURE0 + 2)
        fn.glBindTexture(GL_TEXTURE_2D, 0)
        fn.glActiveTexture(GL_TEXTURE0)
        return True

    def last_error(self) -> str:
        return self._error

    def _gen_tex(self) -> int:
        buf = np.zeros(1, dtype=np.uintc)
        self.fn.glGenTextures(1, buf)
        return int(buf[0])

    def _del_tex(self, tex: int) -> None:
        if not tex:
            return
        buf = np.zeros(1, dtype=np.uintc)
        buf[0] = int(tex)
        self.fn.glDeleteTextures(1, buf)

    # --------------------------------------------------------------- textures
    def upload_frame(self, bgr: np.ndarray) -> None:
        if bgr is None or bgr.size == 0:
            return
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        self._frame_bgr = bgr
        self._live_bg_key = None
        h, w = bgr.shape[:2]
        fn = self.fn
        fn.glBindTexture(GL_TEXTURE_2D, self.video_tex)
        if self._bgr_upload:
            fmt = GL_BGR
            data = bgr[:, :, :3]
        else:
            fmt = GL_RGB
            data = np.ascontiguousarray(bgr[:, :, :3][:, :, ::-1])
        # BẮT BUỘC set GL_UNPACK_ALIGNMENT=1 khi nạp ảnh RGB/BGR (3 byte/px) rồi TRẢ LẠI 4,
        # nếu để 1 sẽ làm lệch dữ liệu glyph atlas khi QPainter vẽ chữ (chữ bị méo/chồng nét).
        try:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            if (w, h) != self.frame_sz:
                while fn.glGetError() != 0:
                    pass
                fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, int(w), int(h), 0, fmt, GL_UNSIGNED_BYTE, data)
                err = fn.glGetError()
                if err != 0 and self._bgr_upload:
                    # Driver không nhận GL_BGR → chuyển sang nạp RGB đã đảo kênh
                    self._bgr_upload = False
                    rgb = np.ascontiguousarray(bgr[:, :, :3][:, :, ::-1])
                    fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, int(w), int(h), 0, GL_RGB, GL_UNSIGNED_BYTE, rgb)
                    err = fn.glGetError()
                if err != 0:
                    raise RuntimeError(f"glTexImage2D error 0x{err:x}")
                self.frame_sz = (int(w), int(h))
                fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
                fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            else:
                fn.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, int(w), int(h), fmt, GL_UNSIGNED_BYTE, data)
            fn.glGenerateMipmap(GL_TEXTURE_2D)
        finally:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)

    def get_live_bg_texture(self, width: int, height: int, strength: int) -> tuple[int, float]:
        """Refresh a reusable small texture once per video frame or blur change."""
        if self._frame_bgr is None:
            return 0, 1.0
        bw, bh = blur_work_size(width, height)
        key = (bw, bh, strength)
        if self._live_bg_key != key:
            bgr = render_live_blur_bgr(self._frame_bgr, bw, bh, strength)
            fn = self.fn
            if not self._live_bg_tex:
                self._live_bg_tex = self._gen_tex()
            fn.glActiveTexture(GL_TEXTURE0 + 2)
            fn.glBindTexture(GL_TEXTURE_2D, self._live_bg_tex)
            fmt = GL_BGR if self._bgr_upload else GL_RGB
            data = bgr if self._bgr_upload else np.ascontiguousarray(bgr[:, :, ::-1])
            try:
                fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
                if self._live_bg_size != (bw, bh):
                    fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, bw, bh, 0, fmt, GL_UNSIGNED_BYTE, data)
                    fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                    fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                    fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                    fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
                    self._live_bg_size = (bw, bh)
                else:
                    fn.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, bw, bh, fmt, GL_UNSIGNED_BYTE, data)
            finally:
                fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
                fn.glActiveTexture(GL_TEXTURE0)
            self._live_bg_key = key
        return self._live_bg_tex, width / height

    def get_lut_texture(self, effect_id: str, eff_rgb: np.ndarray) -> int:
        """Tạo (cache) texture atlas 512×512 RGBA32F cho bộ lọc CapCut."""
        tex = self._lut_tex.get(effect_id)
        if tex:
            return tex
        fn = self.fn
        atlas = _build_lut_atlas(eff_rgb)
        tex = self._gen_tex()
        fn.glActiveTexture(GL_TEXTURE0 + 1)
        fn.glBindTexture(GL_TEXTURE_2D, tex)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        try:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 512, 512, 0, GL_RGBA, GL_FLOAT, atlas)
        finally:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
        fn.glActiveTexture(GL_TEXTURE0)
        self._lut_tex[effect_id] = tex
        return tex

    def get_static_bg_texture(self, key: str, bgr: np.ndarray | None) -> tuple[int, float]:
        """Tạo (cache) texture cho nền style/custom image. Trả về (texture_id, aspect)."""
        if not key or bgr is None or bgr.size == 0:
            return 0, 1.0
        tex = self._bg_tex.get(key)
        if tex:
            return tex, self._bg_aspects.get(key, 1.0)
        fn = self.fn
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        h, w = bgr.shape[:2]
        tex = self._gen_tex()
        fn.glActiveTexture(GL_TEXTURE0 + 2)
        fn.glBindTexture(GL_TEXTURE_2D, tex)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        fn.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        fmt = GL_BGR if self._bgr_upload else GL_RGB
        data = bgr[:, :, :3] if self._bgr_upload else np.ascontiguousarray(bgr[:, :, :3][:, :, ::-1])
        try:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            fn.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, int(w), int(h), 0, fmt, GL_UNSIGNED_BYTE, data)
        finally:
            fn.glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
        fn.glActiveTexture(GL_TEXTURE0)
        if len(self._bg_tex) >= 6:
            # giới hạn cache
            for old_k in list(self._bg_tex.keys())[:2]:
                old_t = self._bg_tex.pop(old_k, 0)
                self._bg_aspects.pop(old_k, None)
                if old_t:
                    self._del_tex(old_t)
        self._bg_tex[key] = tex
        self._bg_aspects[key] = float(w) / max(1.0, float(h))
        return tex, self._bg_aspects[key]

    # --------------------------------------------------------------- uniforms
    def _loc(self, name: str) -> int:
        loc = self._locs.get(name)
        if loc is None:
            loc = int(self.prog.uniformLocation(name)) if self.prog is not None else -1
            self._locs[name] = loc
        return loc

    def _u1f(self, name: str, v: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            self.fn.glUniform1f(loc, float(v))

    def _u1i(self, name: str, v: int) -> None:
        loc = self._loc(name)
        if loc >= 0:
            self.fn.glUniform1i(loc, int(v))

    def _u2f(self, name: str, x: float, y: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            self.fn.glUniform2f(loc, float(x), float(y))

    def _u3f(self, name: str, x: float, y: float, z: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            self.fn.glUniform3f(loc, float(x), float(y), float(z))

    def _u4f(self, name: str, x: float, y: float, z: float, w: float) -> None:
        loc = self._loc(name)
        if loc >= 0:
            self.fn.glUniform4f(loc, float(x), float(y), float(z), float(w))

    # ----------------------------------------------------------------- render
    def render(self, prm: dict[str, Any]) -> None:
        if self.prog is None or self.vao is None:
            return
        fn = self.fn
        w = float(prm["view_w"])
        h = float(prm["view_h"])
        dpr = float(prm["dpr"])
        fn.glViewport(0, 0, int(round(w * dpr)), int(round(h * dpr)))
        fn.glDisable(GL_BLEND)
        fn.glDisable(GL_DEPTH_TEST)
        fn.glDisable(GL_SCISSOR_TEST)

        # Bind textures
        fn.glActiveTexture(GL_TEXTURE0)
        fn.glBindTexture(GL_TEXTURE_2D, self.video_tex if prm.get("has_frame") else 0)
        fn.glActiveTexture(GL_TEXTURE0 + 1)
        fn.glBindTexture(GL_TEXTURE_2D, int(prm.get("lut_tex") or 0))
        fn.glActiveTexture(GL_TEXTURE0 + 2)
        fn.glBindTexture(GL_TEXTURE_2D, int(prm.get("bg_tex") or 0))
        fn.glActiveTexture(GL_TEXTURE0)

        self.prog.bind()
        self._u1i("u_tex", 0)
        self._u1i("u_lut_atlas", 1)
        self._u1i("u_bg_tex", 2)

        self._u1f("u_dpr", dpr)
        self._u2f("u_view", w, h)
        cr = prm["crect"]
        self._u4f("u_crect", cr.left(), cr.top(), cr.width(), cr.height())
        vr = prm["vrect"]
        self._u4f("u_vrect", vr.left(), vr.top(), vr.width(), vr.height())
        hr = prm["hrect"]
        self._u4f("u_hrect", hr.left(), hr.top(), hr.width(), hr.height())
        self._u1f("u_rad", float(prm["rad"]))
        self._u1f("u_step_x", float(prm["step_x"]))
        self._u1f("u_step_y", float(prm["step_y"]))
        self._u1i("u_has_frame", int(prm["has_frame"]))
        self._u1i("u_split_on", int(prm["split_on"]))
        self._u1f("u_split_x", float(prm["split_x"]))

        g = prm["grade"]
        self._u1i("u_color_enabled", int(g["enabled"]))
        self._u1f("u_hdr", g["hdr"])
        self._u1f("u_bright", g["bright"])
        self._u1f("u_contrast", g["contrast"])
        self._u1f("u_highlights", g["highlights"])
        self._u1f("u_shadows", g["shadows"])
        self._u1f("u_sat", g["sat"])
        self._u1f("u_vib", g["vib"])
        self._u1f("u_temp", g["temp"])
        self._u1f("u_tint", g["tint"])
        self._u1f("u_sharpen", g["sharpen"])
        self._u1f("u_vignette", g["vignette"])
        self._u1i("u_hsl_active", int(g["hsl_active"]))
        loc0 = self._loc("u_hsl_p0")
        if loc0 >= 0:
            fn.glUniform4fv(loc0, 8, [float(x) for x in np.asarray(g["hsl_p0"], dtype=np.float32).ravel()])
        loc1 = self._loc("u_hsl_p1")
        if loc1 >= 0:
            fn.glUniform4fv(loc1, 8, [float(x) for x in np.asarray(g["hsl_p1"], dtype=np.float32).ravel()])
        self._u1i("u_use_filter", int(g["use_filter"]))
        self._u1f("u_filter_intensity", g["filter_intensity"])
        self._u1f("u_filter_sharp", g["filter_sharp"])
        self._u4f("u_vig_rect", *g["vig_rect"])

        self._u1i("u_bg_mode", int(prm["bg_mode"]))
        bc = prm["bg_color"]
        self._u3f("u_bg_color", bc[0], bc[1], bc[2])
        self._u1f("u_bg_tex_aspect", float(prm.get("bg_tex_aspect") or 1.0))

        self.vao.bind()
        fn.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.vao.release()
        self.prog.release()
        # Trả texture unit về 0/Bind 0 để QPainter (glyph cache chữ) vẽ overlay sạch sẽ
        fn.glActiveTexture(GL_TEXTURE0 + 2)
        fn.glBindTexture(GL_TEXTURE_2D, 0)
        fn.glActiveTexture(GL_TEXTURE0 + 1)
        fn.glBindTexture(GL_TEXTURE_2D, 0)
        fn.glActiveTexture(GL_TEXTURE0)
        fn.glBindTexture(GL_TEXTURE_2D, 0)
