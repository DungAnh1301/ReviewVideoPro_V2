"""CapCut & AutoTT-Style Interactive Frame, Crop, 8-Color HSL HDR & Karaoke Subtitle Studio for ReviewVideo Pro V2.

Features:
- Built-in Costa Rica 4K HDR reference clip (`assets/color_grading_sample.mp4`) auto-loaded directly
  inside the preview frame, with Play/Pause, timeline scrub, and draggable Before/After Split-Screen (`GỐC | HDR`).
- Full AutoTT / CapCut Outer Workspace:
  - Drag video body freely (-150%..+150% X/Y)
  - Drag 4 corners = uniform zoom
  - Drag 4 edge squares in Transform mode = single-edge stretch (opposite edge stays pinned!)
  - Drag 4 edge squares in Crop mode (`✂️ Cắt cạnh`) = non-destructive L/R/T/B crop without squishing!
- Exact CapCut 8-Color HSL (Red, Orange, Yellow, Green, Cyan, Blue, Purple, Magenta -> Hue / Sat / Lum)
  + Smart HDR + Light + Color + Sharpen + Vignette, backed by 33x33x33 `.cube` 3D LUT export for FFmpeg.
- Draggable Title box (NO separate Part badge) + Draggable Live Animated Karaoke Subtitle.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QOpenGLContext,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPixmapCache,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core import canvas_library, capcut_text_animations, capcut_text_styles
from core.canvas_backgrounds import (
    CANVAS_STYLES,
    QUICK_BG_COLORS,
    render_live_blur_bgr,
    render_style_background_bgr,
    render_style_preview_bgr,
    style_settings,
)
from core.color_grading import (
    COLOR_PRESETS,
    HSL_CHANNELS,
    apply_color_grading_bgr,
    apply_color_grading_preview_bgr,
    default_hsl_map,
    has_active_grading,
)
from core.bkt_db import ASPECT_RATIO_MAP, DEFAULT_FRAME_SUB_CONFIG
from core.v2_frame_sub_renderer import title_header_colors


SOURCE_SUBTITLE_TIP = "Phụ đề theo ngôn ngữ gốc của video. Tool bỏ qua phụ đề tiếng Việt."


def hex_to_ass_bgr(hex_color: str, alpha: str = "00") -> str:
    """Convert `#RRGGBB` to ASS `&HAABBGGRR` format (mandatory BGR order for FFmpeg/libass)."""
    c = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(c) != 6:
        c = "FFFFFF"
    r, g, b = c[0:2], c[2:4], c[4:6]
    return f"&H{alpha}{b}{g}{r}".upper()


def _resolve_asset_path(rel_name: str) -> Path | None:
    """Resolve asset path: prefer external exe_dir/assets so user can swap sample clip, fallback to _MEIPASS."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "assets" / rel_name)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets" / rel_name)
    candidates.append(Path(__file__).resolve().parent.parent / "assets" / rel_name)
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


_CAPCUT_FONT_PATHS_REGISTERED: set[str] = set()


class _CaptionImportWorker(QThread):
    resultReady = Signal(object)

    def run(self) -> None:
        from core.capcut_caption_library import import_selected, scan_templates
        try:
            items = scan_templates()
            self.resultReady.emit(import_selected(items, {item["id"] for item in items}))
        except Exception as error:
            self.resultReady.emit({"error": str(error)})


def _register_capcut_fonts() -> None:
    """Nạp font Title Pill CapCut gốc trong assets/fonts để preview Studio khớp với render.

    Bắt buộc gọi SAU khi QApplication đã được tạo (gọi ở module import sẽ crash Qt).
    """
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        return
    p = _resolve_asset_path("fonts/Metropolis-Medium.ttf")
    paths = ([p] if p is not None else []) + list((capcut_text_styles.LIBRARY_DIR / "fonts").glob("*.*"))
    for path in paths:
        if str(path) in _CAPCUT_FONT_PATHS_REGISTERED:
            continue
        try:
            if QFontDatabase.addApplicationFontFromData(path.read_bytes()) >= 0:
                _CAPCUT_FONT_PATHS_REGISTERED.add(str(path))
        except Exception:
            pass


def _paint_subtitle_shadow(painter: QPainter, path: QPainterPath, shadow: dict[str, Any]) -> None:
    color = QColor(shadow["color"])
    color.setAlphaF(shadow["alpha"])
    outline = float(shadow.get("outline", 0))
    blur = float(shadow.get("blur", 0))
    if blur <= 0:
        if outline > 0:
            painter.strokePath(path, QPen(color, outline * 2, Qt.PenStyle.SolidLine,
                                         Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.fillPath(path, color)
        return
    padding = outline + 3 * blur + 2
    rect = path.boundingRect().adjusted(-padding, -padding, padding, padding).toAlignedRect()
    mask = QImage(rect.width(), rect.height(), QImage.Format.Format_RGBA8888)
    mask.fill(Qt.GlobalColor.transparent)
    mask_painter = QPainter(mask)
    mask_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    mask_painter.translate(-rect.left(), -rect.top())
    if outline > 0:
        mask_painter.strokePath(path, QPen(QColor("#FFFFFF"), outline * 2, Qt.PenStyle.SolidLine,
                                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    mask_painter.fillPath(path, QColor("#FFFFFF"))
    mask_painter.end()
    rgba = np.frombuffer(mask.bits(), dtype=np.uint8).reshape(mask.height(), mask.width(), 4).copy()
    alpha = cv2.GaussianBlur(rgba[:, :, 3], (0, 0), blur)
    rgba[:, :, :3] = (color.red(), color.green(), color.blue())
    rgba[:, :, 3] = np.rint(alpha.astype(np.float32) * shadow["alpha"]).astype(np.uint8)
    image = QImage(rgba.data, mask.width(), mask.height(), rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
    painter.drawImage(QPointF(rect.left(), rect.top()), image)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _resize_preview_bgr(bgr: np.ndarray, max_w: int = 640) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w > max_w:
        nh = max(2, int(round(h * (max_w / float(w)))))
        return cv2.resize(bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    return bgr


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except Exception:
        return float(default)
    if x != x or x in (float("inf"), float("-inf")):
        return float(default)
    return x


def _round_cfg_int(v: Any, default: int = 0) -> int:
    return int(round(_safe_float(v, float(default))))


def _fmt_pct_val(v: Any) -> str:
    """Hiển thị % gọn: số nguyên nếu tròn, 1 chữ số thập phân nếu đang kéo lẻ (0.1%)."""
    x = _safe_float(v, 0.0)
    if abs(x - round(x)) < 0.049:
        return f"{int(round(x))}%"
    s = f"{x:.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    return f"{s}%"


def _ensure_hsl_dict(cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    base = default_hsl_map()
    raw = cfg.get("hsl")
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in base and isinstance(v, dict):
                base[k] = {
                    "h": int(v.get("h", 0)),
                    "s": int(v.get("s", 0)),
                    "l": int(v.get("l", 0)),
                }
    cfg["hsl"] = base
    return base


class CapCutPreviewCanvas(QOpenGLWidget):
    """Interactive live stage with outer overflow workspace, Transform/Crop edge dragging, HDR & split compare.

    Toàn bộ xử lý màu/LUT/blur/ghép lớp của preview chạy trên GPU (OpenGL shader —
    xem `studios/capcut_preview_gpu.py`). Nếu máy không tạo được GL context/shader,
    tự động fallback về đường vẽ CPU cũ.
    """

    positionChanged = Signal(float, float)       # offset_x_pct, offset_y_pct (độ chính xác 0.01% để kéo mượt 1:1)
    scaleChanged = Signal(float, float)          # scale_x_pct, scale_y_pct
    cropChanged = Signal(float, float, float, float) # left, right, top, bottom (0..45)
    titleYChanged = Signal(float)                # part_header_y_pct
    partYChanged = Signal(float)                 # part_badge_y_pct
    subYChanged = Signal(float)                  # sub_y_pct
    videoProgress = Signal(int, int)             # cur_frame, total_frames

    SAMPLE_WORDS = ["WAIT", "UNTIL", "YOU", "SEE", "THE", "FINAL", "REVEAL"]

    def __init__(self, cfg: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        _register_capcut_fonts()
        self.cfg = copy.deepcopy(DEFAULT_FRAME_SUB_CONFIG)
        self.cfg.update(cfg or {})
        _ensure_hsl_dict(self.cfg)
        self.setMinimumSize(300, 420)
        self.setMouseTracking(True)
        try:
            self.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.NoPartialUpdate)
        except Exception:
            pass

        # Media state
        self._raw_bgr: np.ndarray | None = None
        self._orig_pixmap: QPixmap | None = None
        self._graded_pixmap: QPixmap | None = None
        self._bg_pixmap: QPixmap | None = None
        self._bg_custom_cache_path: str = ""
        self._bg_custom_pixmap: QPixmap | None = None
        self._frame_key = None
        self._frame_pixmap: QPixmap | None = None
        self._video_cap: cv2.VideoCapture | None = None
        self._video_total_frames: int = 0
        self._video_cur_frame: int = 0
        self._video_playing: bool = False
        self._media_path: str = ""
        self._video_fps: float = 30.0
        self._play_anchor_time: float = 0.0
        self._play_anchor_frame: int = 0
        # GPU preview state
        self._gpu = None
        self._gpu_ok: bool = False
        self._gpu_failed: bool = False
        self._src_size: tuple[int, int] = (0, 0)
        self._unrotated_frame: np.ndarray | None = None
        self._pending_frame: np.ndarray | None = None
        self._gpu_static_bg_key: str = ""
        self._gpu_static_bg_bgr: np.ndarray | None = None
        self._gpu_lut_cache: dict[str, Any] = {}
        self._gpu_last_error: str = ""

        # Modes
        self._split_compare: bool = False
        self._split_ratio: float = 0.50
        self.uniform_scale = False
        self._crop_mode: bool = False  # False = Transform/Stretch | True = Crop edges (L/R/T/B)

        # Drag state
        self._drag_mode: str = ""
        self._drag_start = QPointF()
        self._orig_ox = 0.0
        self._orig_oy = 0.0
        self._orig_sx = 100.0
        self._orig_sy = 100.0
        self._orig_vrect = QRectF()
        self._orig_crop = (0.0, 0.0, 0.0, 0.0)
        self._orig_title_y = 12.0
        self._orig_part_y = 85.0
        self._orig_sub_y = 76.0
        self._guides: list[tuple[str, float]] = []   # đường gióng từ tính (CapCut-style snapping)
        self._hud_text: str = ""                     # tooltip cạnh con trỏ khi kéo (giống CapCut)
        self._hud_pos = QPointF()
        self._title_rect = QRectF()
        self._part_rect = QRectF()
        self._video_box = QRectF()
        self._word_tick = 0
        self._word_progress = 0.0
        self._subtitle_anim_anchor = time.monotonic()
        self._cpu_preview_sig_cache: tuple | None = None

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick_karaoke)
        self._sync_caption_timer()

        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._tick_video_frame)
        self._video_timer.setInterval(33)

        # Mở Studio mặc định PAUSED (chỉ hiện khung đầu) để không decode/upload video liên tục gây lag GUI.
        self.load_builtin_grading_clip()

    def closeEvent(self, event):
        self._anim_timer.stop()
        self._release_video()
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_caption_timer()
        if self._video_playing and self._video_cap is not None and not self._video_timer.isActive():
            self._play_anchor_time = time.monotonic()
            self._play_anchor_frame = self._video_cur_frame
            self._video_timer.start()

    def hideEvent(self, event):
        # Ẩn/đóng dialog thì dừng mọi timer để GUI chính không bị chậm vì repaint ngầm.
        self._anim_timer.stop()
        self._video_timer.stop()
        super().hideEvent(event)

    def _preview_grade_sig(self) -> tuple:
        c = self.cfg
        return (
            c.get("color_enabled", True), c.get("hdr_strength", 0), c.get("cg_brightness", 0),
            c.get("cg_contrast", 0), c.get("cg_highlights", 0), c.get("cg_shadows", 0),
            c.get("cg_saturation", 0), c.get("cg_vibrance", 0), c.get("cg_temp", 0), c.get("cg_tint", 0),
            c.get("cg_sharpen", 0), c.get("cg_vignette", 0), c.get("capcut_filter", ""),
            c.get("capcut_filter_intensity", 100), str(c.get("hsl") or {}),
            c.get("aspect_ratio", "9:16"), c.get("bg_mode", "blur"), c.get("bg_blur_strength", 24),
            style_settings(c), c.get("bg_image_path", ""), c.get("bg_color", "#0B0F17"),
        )

    def _release_video(self) -> None:
        self._video_timer.stop()
        self._video_playing = False
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
        self._video_total_frames = 0
        self._video_cur_frame = 0
        self._play_anchor_time = 0.0
        self._play_anchor_frame = 0

    def load_builtin_grading_clip(self, autoplay: bool = False) -> bool:
        mp4 = _resolve_asset_path("color_grading_sample.mp4")
        if mp4 is not None and self.load_sample_media(str(mp4), autoplay=autoplay):
            return True
        jpg = _resolve_asset_path("color_grading_sample.jpg")
        if jpg is not None and self.load_sample_media(str(jpg), autoplay=False):
            return True
        return False

    def load_sample_media(self, path: str, autoplay: bool = True) -> bool:
        ext = os.path.splitext(path)[1].lower()
        self._release_video()
        if ext in (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"):
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return False
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                return False
            self._video_cap = cap
            self._video_total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps < 5.0 or fps > 60.0:
                fps = 30.0
            self._video_fps = fps
            # Bắn timer dày gấp đôi khoảng cách 2 khung (≈16ms @30fps) + đồng bộ theo đồng hồ thực
            # để nhịp phát luôn đúng real-time, không bị trôi/giật do độ trễ bộ đếm Qt.
            self._video_timer.setInterval(max(10, int(round(500.0 / fps))))
            self._video_cur_frame = 0
            self._play_anchor_time = time.monotonic()
            self._play_anchor_frame = 0
            self._media_path = path
            self._set_raw_frame(frame)
            self._video_playing = bool(autoplay)
            if self._video_playing:
                self._video_timer.start()
            self.videoProgress.emit(0, self._video_total_frames)
            return True
        else:
            data = np.fromfile(path, dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None
            if frame is None:
                return False
            self._media_path = path
            self._set_raw_frame(frame)
            self.videoProgress.emit(0, 0)
            return True

    def _set_raw_frame(self, bgr: np.ndarray) -> None:
        self._unrotated_frame = bgr
        turns = int(self.cfg.get("video_quarter_turns") or 0) % 4
        if turns:
            bgr = cv2.rotate(bgr, (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)[turns - 1])
        h, w = bgr.shape[:2]
        self._src_size = (int(w), int(h))
        if self._gpu_ok:
            # GPU path: không resize / không tính màu trên CPU — chỉ giữ frame chờ nạp lên texture
            self._raw_bgr = bgr
            self._pending_frame = bgr
        elif not self._gpu_failed:
            # Chưa khởi tạo GL xong (lần load đầu trong __init__): giữ frame gốc, GPU sẽ lo khi vẽ
            self._raw_bgr = bgr
            self._pending_frame = bgr
        else:
            self._raw_bgr = _resize_preview_bgr(bgr, max_w=640)
            self._orig_pixmap = _bgr_to_qpixmap(self._raw_bgr)
            self._recompute_graded_pixmap()
        self.update()

    def _recompute_graded_pixmap(self) -> None:
        if self._gpu_ok:
            return
        self._cpu_preview_sig_cache = self._preview_grade_sig()
        if self._raw_bgr is None:
            self._graded_pixmap = None
            self._bg_pixmap = None
            return
        raw_preview = _resize_preview_bgr(self._raw_bgr, max_w=640)
        if raw_preview.shape != self._raw_bgr.shape:
            self._raw_bgr = raw_preview
        if self._orig_pixmap is None or self._orig_pixmap.width() != self._raw_bgr.shape[1] or self._orig_pixmap.height() != self._raw_bgr.shape[0]:
            self._orig_pixmap = _bgr_to_qpixmap(self._raw_bgr)
        if has_active_grading(self.cfg):
            graded = apply_color_grading_preview_bgr(self._raw_bgr, self.cfg)
            self._graded_pixmap = _bgr_to_qpixmap(graded)
        else:
            self._graded_pixmap = self._orig_pixmap
        self._recompute_bg_pixmap()

    def _has_frame(self) -> bool:
        if self._gpu_ok:
            return (
                self._src_size[0] > 0
                and self._src_size[1] > 0
                and (self._pending_frame is not None or (self._gpu is not None and self._gpu.frame_sz[0] > 0))
            )
        return self._raw_bgr is not None

    def _recompute_bg_pixmap(self) -> None:
        mode = str(self.cfg.get("bg_mode") or "blur")
        ar = str(self.cfg.get("aspect_ratio") or "9:16")
        cw, ch = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
        bw = 260
        bh = max(64, int(round(bw * (float(ch) / max(1.0, float(cw))))))
        if mode == "blur":
            src = self._raw_bgr
            if src is not None:
                strength = int(self.cfg.get("bg_blur_strength", 24))
                self._bg_pixmap = _bgr_to_qpixmap(render_live_blur_bgr(src, bw, bh, strength))
            else:
                self._bg_pixmap = None
        elif mode == "style":
            self._bg_pixmap = _bgr_to_qpixmap(self._style_preview(cw, ch))
        elif mode == "image":
            img_p = str(self.cfg.get("bg_image_path") or "")
            if img_p and os.path.isfile(img_p):
                if img_p != self._bg_custom_cache_path or self._bg_custom_pixmap is None:
                    data = np.fromfile(img_p, dtype=np.uint8)
                    raw = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None
                    self._bg_custom_pixmap = _bgr_to_qpixmap(_resize_preview_bgr(raw, 480)) if raw is not None else None
                    self._bg_custom_cache_path = img_p
                self._bg_pixmap = self._bg_custom_pixmap
            else:
                self._bg_pixmap = None
        else:
            self._bg_pixmap = None

    def _style_preview(self, cw: int, ch: int) -> np.ndarray:
        key = f"style:{style_settings(self.cfg)}:{cw}x{ch}"
        if key != self._gpu_static_bg_key or self._gpu_static_bg_bgr is None:
            try:
                self._gpu_static_bg_bgr = render_style_preview_bgr(self.cfg, cw, ch)
            except OSError:
                self._gpu_static_bg_bgr = np.zeros((ch // 3, cw // 3, 3), np.uint8)
            self._gpu_static_bg_key = key
        return self._gpu_static_bg_bgr

    def _frame_preview(self, cw: int, ch: int) -> QPixmap | None:
        key = str(self.cfg.get("frame_overlay") or "")
        if self._frame_key != (key, cw, ch):
            self._frame_key = (key, cw, ch)
            self._frame_pixmap = None
            if key:
                try:
                    frame = canvas_library.load_image(key, cw, ch, frame=True)
                except (OSError, ValueError):
                    return None
                pixels = frame.tobytes()
                img = QImage(pixels, cw, ch, cw * 4, QImage.Format.Format_RGBA8888)
                self._frame_pixmap = QPixmap.fromImage(img)
        return self._frame_pixmap

    def _tick_video_frame(self) -> None:
        if self._video_cap is None or not self._video_playing:
            return
        now = time.monotonic()
        if self._play_anchor_time <= 0.0:
            self._play_anchor_time = now
            self._play_anchor_frame = self._video_cur_frame
        total = max(1, int(self._video_total_frames))
        fps = max(5.0, float(self._video_fps or 30.0))
        target = self._play_anchor_frame + int((now - self._play_anchor_time) * fps)
        if target >= total:
            # Hết vòng → quay lại đầu, neo lại đồng hồ
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._video_cur_frame = 0
            self._play_anchor_time = now
            self._play_anchor_frame = 0
            ok, frame = self._video_cap.read()
            if not ok or frame is None:
                return
            self._set_raw_frame(frame)
            self.videoProgress.emit(0, self._video_total_frames)
            return
        if target <= self._video_cur_frame:
            # Timer bắn sớm hơn khung kế tiếp → chờ tick sau (không vẽ trùng khung)
            return
        skip_n = target - self._video_cur_frame - 1
        if skip_n > 4:
            # Tụt quá xa (treo/mất focus) → bỏ bớt khung cũ và neo lại để không giật nhanh bù
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self._video_cur_frame = target - 1
            skip_n = 0
            self._play_anchor_time = now
            self._play_anchor_frame = target
        for _ in range(skip_n):
            if not self._video_cap.grab():
                break
        ok, frame = self._video_cap.read()
        if not ok or frame is None:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._play_anchor_time = now
            self._play_anchor_frame = 0
            self._video_cur_frame = 0
            ok, frame = self._video_cap.read()
            if not ok or frame is None:
                return
            self._set_raw_frame(frame)
            self.videoProgress.emit(0, self._video_total_frames)
            return
        self._video_cur_frame = target
        self._set_raw_frame(frame)
        self.videoProgress.emit(self._video_cur_frame, self._video_total_frames)

    def is_video_loaded(self) -> bool:
        return self._video_cap is not None

    def is_playing(self) -> bool:
        return self._video_playing

    def toggle_play(self) -> bool:
        if self._video_cap is None:
            return False
        self._video_playing = not self._video_playing
        if self._video_playing:
            self._play_anchor_time = time.monotonic()
            self._play_anchor_frame = self._video_cur_frame
            self._video_timer.start()
        else:
            self._video_timer.stop()
        return self._video_playing

    def seek_frame(self, frame_idx: int) -> None:
        if self._video_cap is None or self._video_total_frames <= 0:
            return
        idx = max(0, min(self._video_total_frames - 1, int(frame_idx)))
        self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._video_cap.read()
        if ok and frame is not None:
            self._video_cur_frame = idx
            self._play_anchor_time = time.monotonic()
            self._play_anchor_frame = idx
            self._set_raw_frame(frame)

    def set_split_compare(self, enabled: bool) -> None:
        self._split_compare = bool(enabled)
        self.update()

    def set_crop_mode(self, enabled: bool) -> None:
        self._crop_mode = bool(enabled)
        self.update()

    def _paint_capcut_word_animation(self, painter: QPainter, canvas: QRectF, scale_px: float) -> None:
        words_per_line = max(1, min(6, int(self.cfg.get("sub_words_per_line") or 2)))
        animation = capcut_text_animations.get_animation(str(self.cfg.get("sub_capcut_animation") or ""))
        if animation is not None:
            words_per_line = animation.get("words_per_page") or words_per_line
        group_index = (self._word_tick // words_per_line) * words_per_line
        words = self.SAMPLE_WORDS[group_index:group_index + words_per_line]
        if self.cfg.get("sub_uppercase", False):
            words = [word.upper() for word in words]
        active = self._word_tick - group_index
        size = max(24, min(160, int(self.cfg.get("sub_font_size") or 88)))
        font = QFont(str(self.cfg.get("sub_font") or "Arial Black"))
        font.setWeight(QFont.Weight.Normal if capcut_text_styles.font_path(self.cfg) else QFont.Weight.Black)
        font.setPixelSize(size)
        metrics = QFontMetricsF(font)
        widths = [metrics.horizontalAdvance(word) for word in words]
        pop_scale = capcut_text_animations.peak_scale(self.cfg)
        outline_width = max(0, float(self.cfg.get("sub_outline_width", 4))) * 1.35
        safe_width = float(self.cfg.get("canvas_width") or 1080) - 96 - 2 * outline_width * pop_scale
        centers, fit = capcut_text_animations.word_layout(widths, metrics.horizontalAdvance(" "), safe_width, pop_scale)
        y = canvas.top() + float(self.cfg.get("sub_y_pct") or 76) * canvas.height() / 100
        shadows = capcut_text_styles.shadow_layers(self.cfg)
        imported_style = capcut_text_styles.get_style(str(self.cfg.get("sub_capcut_style") or ""))
        for index, (word, center) in enumerate(zip(words, centers)):
            if index > active:
                continue
            scale, opacity = capcut_text_animations.word_transform(self.cfg, self._word_progress) if index == active else (1.0, 1.0)
            path = QPainterPath()
            path.addText(0, 0, font, word)
            bounds = path.boundingRect()
            path.translate(-bounds.center().x(), -bounds.center().y())
            painter.save()
            painter.translate(canvas.center().x() + center * scale_px, y)
            painter.scale(scale_px, scale_px)
            painter.setOpacity(opacity)
            for shadow in shadows:
                painter.save()
                painter.translate(shadow["dx"], shadow["dy"])
                painter.scale(fit * scale, fit * scale)
                _paint_subtitle_shadow(painter, path, shadow)
                painter.restore()
            if self.cfg.get("sub_shadow", True) and imported_style is None:
                painter.save()
                painter.translate(4, 4)
                painter.scale(fit * scale, fit * scale)
                painter.fillPath(path, QColor(0, 0, 0, 128))
                painter.restore()
            painter.scale(fit * scale, fit * scale)
            if outline_width > 0:
                painter.strokePath(path, QPen(QColor(self.cfg.get("sub_outline_color") or "#000000"),
                                             outline_width * 2, Qt.PenStyle.SolidLine,
                                             Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            color = self.cfg.get("sub_active_color") if index == active else self.cfg.get("sub_text_color")
            painter.fillPath(path, QColor(color or "#FFFFFF"))
            painter.restore()

    def _paint_caption_scene(self, painter: QPainter, canvas: QRectF) -> None:
        from core.capcut_caption_scene import CaptionScene
        signature = repr({key: value for key, value in self.cfg.items()
                          if key.startswith("sub_") or key in ("canvas_width", "canvas_height")})
        try:
            if signature != getattr(self, "_caption_scene_signature", None):
                words = [{"start": index * 0.52, "end": (index + 1) * 0.52, "text": word}
                         for index, word in enumerate(self.SAMPLE_WORDS)]
                cues = [{"start": 0, "end": len(words) * 0.52,
                         "text": " ".join(self.SAMPLE_WORDS), "words": words}]
                self._caption_scene = CaptionScene(self.cfg, cues)
                self._caption_scene_signature = signature
            scene = self._caption_scene
            top, height = scene.overlay_region()
            frame = scene.frame((self._word_tick + self._word_progress) * 0.52, top, height)
            image = QImage(frame.tobytes(), frame.width, frame.height, frame.width * 4, QImage.Format.Format_RGBA8888).copy()
            target = QRectF(canvas.left(), canvas.top() + top * canvas.height() / scene.height,
                            canvas.width(), height * canvas.height() / scene.height)
            painter.drawImage(target, image)
            self._caption_scene_error = ""
        except (OSError, ValueError, KeyError) as error:
            self._caption_scene_error = str(error)
            painter.setPen(QColor("#EF4444"))
            painter.drawText(canvas, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, str(error))

    def _sync_caption_timer(self) -> None:
        if not self.cfg.get("sub_enabled", True):
            self._anim_timer.stop()
            return
        animation = str(self.cfg.get("sub_capcut_animation") or "")
        animated = capcut_text_styles.scene_style(self.cfg) or capcut_text_animations.get_animation(animation)
        self._anim_timer.setInterval(33 if animated else 520)
        if self.isVisible() and not self._anim_timer.isActive():
            self._anim_timer.start()

    def _tick_karaoke(self) -> None:
        if capcut_text_styles.scene_style(self.cfg) or capcut_text_animations.get_animation(str(self.cfg.get("sub_capcut_animation") or "")):
            elapsed = time.monotonic() - self._subtitle_anim_anchor
            self._word_tick = int(elapsed / 0.52) % len(self.SAMPLE_WORDS)
            self._word_progress = (elapsed % 0.52) / 0.52
        else:
            self._word_tick = (self._word_tick + 1) % len(self.SAMPLE_WORDS)
        self.update()

    def set_config(self, cfg: dict[str, Any]) -> None:
        previous_turns = self.cfg.get("video_quarter_turns", 0)
        previous_animation = self.cfg.get("sub_capcut_animation", "")
        previous_style = self.cfg.get("sub_capcut_style", "")
        self.cfg.update(cfg or {})
        animation_key = str(self.cfg.get("sub_capcut_animation") or "")
        self._sync_caption_timer()
        if animation_key != previous_animation or self.cfg.get("sub_capcut_style", "") != previous_style:
            self._subtitle_anim_anchor = time.monotonic()
            self._word_tick = 0
            self._word_progress = 0.0
        self.cfg["video_quarter_turns"] = int(cfg.get("video_quarter_turns") or 0) % 4
        if self._unrotated_frame is not None and previous_turns != self.cfg["video_quarter_turns"]:
            self._set_raw_frame(self._unrotated_frame)
        self.cfg["part_header_bold"] = bool(cfg.get("part_header_bold", False))
        _ensure_hsl_dict(self.cfg)
        if not self._gpu_ok:
            # CPU fallback: chỉ tính lại màu + nền khi thông số màu/nền thực sự đổi (kéo tiêu đề/Part/Sub không cần tính lại).
            sig = self._preview_grade_sig()
            if sig != self._cpu_preview_sig_cache:
                self._cpu_preview_sig_cache = sig
                self._recompute_graded_pixmap()
        self.update()

    @staticmethod
    def _num(v: Any, default: float = 0.0) -> float:
        """Ép số an toàn (chấp nhận cả int/float/str cũ trong config)."""
        try:
            x = float(v)
        except Exception:
            return float(default)
        if x != x or x in (float("inf"), float("-inf")):
            return float(default)
        return x

    @staticmethod
    def _r2(v: float) -> float:
        return round(float(v), 2)

    def _get_scales(self) -> tuple[float, float]:
        from core.v2_frame_sub_renderer import _axis_scale_pct
        return _axis_scale_pct(self.cfg, "x"), _axis_scale_pct(self.cfg, "y")

    def _get_crops(self) -> tuple[float, float, float, float]:
        cl = max(0.0, min(45.0, self._num(self.cfg.get("crop_left_pct", 0), 0.0)))
        cr = max(0.0, min(45.0, self._num(self.cfg.get("crop_right_pct", 0), 0.0)))
        ct = max(0.0, min(45.0, self._num(self.cfg.get("crop_top_pct", 0), 0.0)))
        cb = max(0.0, min(45.0, self._num(self.cfg.get("crop_bottom_pct", 0), 0.0)))
        return cl, cr, ct, cb

    def _canvas_rect(self) -> QRectF:
        ar = str(self.cfg.get("aspect_ratio") or "9:16")
        cw, ch = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
        avail_w = max(120.0, self.width() * 0.68)
        avail_h = max(160.0, self.height() * 0.80)
        scale = min(avail_w / cw, avail_h / ch)
        w, h = cw * scale, ch * scale
        x = (self.width() - w) / 2.0
        y = (self.height() - h) / 2.0 - 6.0
        return QRectF(x, y, w, h)

    def _base_video_size(self, crect: QRectF) -> tuple[float, float]:
        w, h = self._src_size
        if w > 0 and h > 0:
            src_ar = float(w) / max(1.0, float(h))
        else:
            src_pm = self._graded_pixmap or self._orig_pixmap
            src_ar = (
                float(src_pm.width()) / max(1.0, float(src_pm.height()))
                if src_pm is not None
                else (16.0 / 9.0)
            )
        base_w = crect.width()
        base_h = base_w / src_ar
        if base_h > crect.height():
            base_h = crect.height()
            base_w = base_h * src_ar
        return base_w, base_h

    def _video_rect(self, crect: QRectF) -> QRectF:
        base_w, base_h = self._base_video_size(crect)
        sx_pct, sy_pct = self._get_scales()
        vw = base_w * (sx_pct / 100.0)
        vh = base_h * (sy_pct / 100.0)
        ox = (self._num(self.cfg.get("video_offset_x_pct", 0), 0.0) / 100.0) * crect.width()
        oy = (self._num(self.cfg.get("video_offset_y_pct", 0), 0.0) / 100.0) * crect.height()
        vx = crect.center().x() - vw / 2.0 + ox
        vy = crect.center().y() - vh / 2.0 + oy
        return QRectF(vx, vy, vw, vh)

    def _cropped_video_rect(self, vrect: QRectF) -> QRectF:
        cl, cr, ct, cb = self._get_crops()
        if not (cl or cr or ct or cb):
            return QRectF(vrect)
        x0 = vrect.left() + vrect.width() * (cl / 100.0)
        x1 = vrect.right() - vrect.width() * (cr / 100.0)
        y0 = vrect.top() + vrect.height() * (ct / 100.0)
        y1 = vrect.bottom() - vrect.height() * (cb / 100.0)
        return QRectF(x0, y0, max(0.01, x1 - x0), max(0.01, y1 - y0))

    def _sub_hit_rect(self, crect: QRectF) -> QRectF:
        sy = crect.top() + (self._num(self.cfg.get("sub_y_pct", 76), 76.0) / 100.0) * crect.height()
        return QRectF(crect.left() + 8, sy - 26, crect.width() - 16, 52)

    def _hit_video_handle(self, pos: QPointF, hrect: QRectF) -> str:
        r = 12.0
        for tag, pt in (
            ("tl", hrect.topLeft()),
            ("tr", hrect.topRight()),
            ("bl", hrect.bottomLeft()),
            ("br", hrect.bottomRight()),
        ):
            if abs(pos.x() - pt.x()) <= r and abs(pos.y() - pt.y()) <= r:
                return tag
        if abs(pos.x() - hrect.left()) <= 9.0 and hrect.top() <= pos.y() <= hrect.bottom():
            return "l"
        if abs(pos.x() - hrect.right()) <= 9.0 and hrect.top() <= pos.y() <= hrect.bottom():
            return "r"
        if abs(pos.y() - hrect.top()) <= 9.0 and hrect.left() <= pos.x() <= hrect.right():
            return "t"
        if abs(pos.y() - hrect.bottom()) <= 9.0 and hrect.left() <= pos.x() <= hrect.right():
            return "b"
        return ""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            crect = self._canvas_rect()
            vrect = self._video_rect(crect)
            hrect = self._cropped_video_rect(vrect)
            self._guides = []
            self._hud_text = ""
            self._hud_pos = pos

            # 0. Split compare divider
            if self._split_compare and crect.contains(pos):
                sx = crect.left() + crect.width() * self._split_ratio
                if abs(pos.x() - sx) <= 10.0:
                    self._drag_mode = "split"
                    self.setCursor(Qt.CursorShape.SplitHCursor)
                    return
            # 1. Check 8 video handles FIRST when outside or on edge so handles never lose to overlays
            h_tag = self._hit_video_handle(pos, hrect)
            if h_tag:
                self._drag_mode = h_tag
                self._drag_start = pos
                self._orig_sx, self._orig_sy = self._get_scales()
                self._orig_ox = self._num(self.cfg.get("video_offset_x_pct", 0), 0.0)
                self._orig_oy = self._num(self.cfg.get("video_offset_y_pct", 0), 0.0)
                self._orig_vrect = QRectF(vrect)
                self._orig_crop = self._get_crops()
                self.update()
                return
            # 2. Check Title box
            if self.cfg.get("show_part_header", True) and self._title_rect.adjusted(-4, -4, 4, 4).contains(pos):
                self._drag_mode = "title"
                self._drag_start = pos
                self._orig_title_y = self._num(self.cfg.get("part_header_y_pct", 12), 12.0)
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                self.update()
                return
            # 2b. Check AutoTT Part Badge box (`Part 1`)
            if self.cfg.get("show_part_badge", True) and self._part_rect.adjusted(-4, -4, 4, 4).contains(pos):
                self._drag_mode = "part"
                self._drag_start = pos
                self._orig_part_y = self._num(self.cfg.get("part_badge_y_pct", 85), 85.0)
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                self.update()
                return
            # 3. Check Karaoke Subtitle box
            if self.cfg.get("sub_enabled", True) and self._sub_hit_rect(crect).contains(pos):
                self._drag_mode = "sub"
                self._drag_start = pos
                self._orig_sub_y = self._num(self.cfg.get("sub_y_pct", 76), 76.0)
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                self.update()
                return
            # 4. Drag video body freely (anywhere inside vrect or crect!)
            if hrect.contains(pos) or vrect.contains(pos) or crect.contains(pos):
                self._drag_mode = "video"
                self._drag_start = pos
                self._orig_ox = self._num(self.cfg.get("video_offset_x_pct", 0), 0.0)
                self._orig_oy = self._num(self.cfg.get("video_offset_y_pct", 0), 0.0)
                self._orig_vrect = QRectF(vrect)
                self._orig_visible = QRectF(hrect)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position()
        crect = self._canvas_rect()
        vrect = self._video_rect(crect)
        hrect = self._cropped_video_rect(vrect)

        if self._drag_mode == "split":
            self._split_ratio = max(0.05, min(0.95, (pos.x() - crect.left()) / max(1.0, crect.width())))
            self._hud_text = f"{self._split_ratio * 100.0:.0f}%"
            self._hud_pos = pos
            self.update()
            return

        if self._drag_mode in ("tl", "tr", "bl", "br", "l", "r", "t", "b"):
            self._hud_pos = pos
            if self._crop_mode:
                # Crop mượt 1:1 theo con trỏ (độ chính xác 0.01%, không nhảy từng % như trước)
                cl, cr, ct, cb = self._orig_crop
                ow = max(1.0, self._orig_vrect.width())
                oh = max(1.0, self._orig_vrect.height())
                dx = pos.x() - self._drag_start.x()
                dy = pos.y() - self._drag_start.y()
                if "l" in self._drag_mode:
                    cl = max(0.0, min(45.0, cl + (dx / ow) * 100.0))
                if "r" in self._drag_mode:
                    cr = max(0.0, min(45.0, cr - (dx / ow) * 100.0))
                if "t" in self._drag_mode:
                    ct = max(0.0, min(45.0, ct + (dy / oh) * 100.0))
                if "b" in self._drag_mode:
                    cb = max(0.0, min(45.0, cb - (dy / oh) * 100.0))
                cl, cr, ct, cb = self._r2(cl), self._r2(cr), self._r2(ct), self._r2(cb)
                self.cfg["crop_left_pct"] = cl
                self.cfg["crop_right_pct"] = cr
                self.cfg["crop_top_pct"] = ct
                self.cfg["crop_bottom_pct"] = cb
                sw, sh = self._src_size
                if sw > 0 and sh > 0:
                    cw_px = max(1, int(round(sw * (1.0 - (cl + cr) / 100.0))))
                    ch_px = max(1, int(round(sh * (1.0 - (ct + cb) / 100.0))))
                    self._hud_text = f"{cw_px} × {ch_px}"
                else:
                    self._hud_text = f"L {cl:.1f}  R {cr:.1f}  T {ct:.1f}  B {cb:.1f}"
                self.cropChanged.emit(cl, cr, ct, cb)
                self.update()
                return

            # Chuẩn CapCut PC (center-locked, mượt 1:1 theo con trỏ):
            # - Kéo 4 GÓC TRÒN = scale đồng đều giữ tỷ lệ (chiếu delta chuột lên đường chéo góc).
            #   Giữ Shift nếu muốn kéo góc tự do 2 trục.
            # - Kéo 4 CẠNH VUÔNG = co giãn riêng trục Ngang (X) hoặc Dọc (Y).
            base_w, base_h = self._base_video_size(crect)
            dx = pos.x() - self._drag_start.x()
            dy = pos.y() - self._drag_start.y()
            mode = self._drag_mode
            is_corner = mode in ("tl", "tr", "bl", "br")
            free_corner = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            # Scale about the visible centre, including asymmetric crops.
            full_base_w, full_base_h = base_w, base_h
            cl, cr, ct, cb = self._orig_crop
            base_w *= 1 - (cl + cr) / 100
            base_h *= 1 - (ct + cb) / 100
            if (is_corner or self.uniform_scale) and not free_corner:
                sign_x = 1.0 if mode in ("tr", "br") else -1.0
                sign_y = 1.0 if mode in ("bl", "br") else -1.0
                w0 = max(1e-3, (self._orig_sx / 100.0) * base_w)
                h0 = max(1e-3, (self._orig_sy / 100.0) * base_h)
                ratio = 1.0 + 2.0 * (dx * sign_x * w0 + dy * sign_y * h0) / (w0 * w0 + h0 * h0)
                if mode in ('l', 'r'):
                    ratio = 1 + 2 * dx * (1 if mode == 'r' else -1) / w0
                elif mode in ('t', 'b'):
                    ratio = 1 + 2 * dy * (1 if mode == 'b' else -1) / h0
                r_lo = max(40.0 / self._orig_sx, 40.0 / self._orig_sy)
                r_hi = min(400.0 / self._orig_sx, 400.0 / self._orig_sy)
                ratio = max(r_lo, min(r_hi, ratio))
                sx = self._orig_sx * ratio
                sy = self._orig_sy * ratio
            else:
                sx = self._orig_sx
                sy = self._orig_sy
                if mode in ("tr", "br", "r"):
                    sx = self._orig_sx + (2.0 * dx / max(0.01, base_w)) * 100.0
                elif mode in ("tl", "bl", "l"):
                    sx = self._orig_sx - (2.0 * dx / max(0.01, base_w)) * 100.0
                if mode in ("bl", "br", "b"):
                    sy = self._orig_sy + (2.0 * dy / max(0.01, base_h)) * 100.0
                elif mode in ("tl", "tr", "t"):
                    sy = self._orig_sy - (2.0 * dy / max(0.01, base_h)) * 100.0
                sx = max(40.0, min(400.0, sx))
                sy = max(40.0, min(400.0, sy))
            sx = self._r2(sx)
            sy = self._r2(sy)
            self.cfg["video_scale_x_pct"] = sx
            self.cfg["video_scale_y_pct"] = sy
            self.cfg["video_zoom_pct"] = sx
            self._hud_text = f"X {sx:.1f}%  Y {sy:.1f}%"
            if cl != cr or ct != cb:
                ox = self._orig_ox + (self._orig_sx - sx) * full_base_w * (cl - cr) / (200 * crect.width())
                oy = self._orig_oy + (self._orig_sy - sy) * full_base_h * (ct - cb) / (200 * crect.height())
                ox, oy = (max(-150., min(150., v)) for v in (ox, oy))
                self.cfg.update(video_offset_x_pct=ox, video_offset_y_pct=oy)
                self.positionChanged.emit(ox, oy)
            self.scaleChanged.emit(sx, sy)
            self.update()
            return

        if self._drag_mode == "title":
            self._hud_pos = pos
            dy_pct = ((pos.y() - self._drag_start.y()) / max(1.0, crect.height())) * 100.0
            new_y = self._r2(max(4.0, min(88.0, self._orig_title_y + dy_pct)))
            self.cfg["part_header_y_pct"] = new_y
            self._hud_text = f"Y {new_y:.1f}%"
            self.titleYChanged.emit(new_y)
            self.update()
            return
        if self._drag_mode == "part":
            self._hud_pos = pos
            dy_pct = ((pos.y() - self._drag_start.y()) / max(1.0, crect.height())) * 100.0
            new_y = self._r2(max(5.0, min(94.0, self._orig_part_y + dy_pct)))
            self.cfg["part_badge_y_pct"] = new_y
            self._hud_text = f"Y {new_y:.1f}%"
            self.partYChanged.emit(new_y)
            self.update()
            return
        if self._drag_mode == "sub":
            self._hud_pos = pos
            dy_pct = ((pos.y() - self._drag_start.y()) / max(1.0, crect.height())) * 100.0
            new_y = self._r2(max(15.0, min(92.0, self._orig_sub_y + dy_pct)))
            self.cfg["sub_y_pct"] = new_y
            self._hud_text = f"Y {new_y:.1f}%"
            self.subYChanged.emit(new_y)
            self.update()
            return
        if self._drag_mode == "video":
            # Kéo 1:1 theo con trỏ + hút (magnetic snap) vào tâm & mép khung như CapCut
            cw = max(1.0, crect.width())
            ch = max(1.0, crect.height())
            vw, vh = self._orig_visible.width(), self._orig_visible.height()
            shift = self._orig_visible.center() - self._orig_vrect.center()
            ox_px = (self._orig_ox / 100.0) * cw + (pos.x() - self._drag_start.x())
            oy_px = (self._orig_oy / 100.0) * ch + (pos.y() - self._drag_start.y())
            snap_px = 5.0
            guides: list[tuple[str, float]] = []

            bx_px = None
            bx_guide = 0.0
            best = snap_px + 1e-6
            for cand_px, guide_x in (
                (0.0, crect.center().x()),
                (-(cw - vw) / 2.0, crect.left()),
                ((cw - vw) / 2.0, crect.right()),
            ):
                cand_px -= shift.x()
                d = abs(ox_px - cand_px)
                if d <= snap_px and d < best - 1e-8:
                    best, bx_px, bx_guide = d, cand_px, guide_x
            if bx_px is not None and abs(bx_px) <= 1.5 * cw:
                ox_pct = (bx_px / cw) * 100.0
                guides.append(("v", bx_guide))
            else:
                ox_pct = self._r2(max(-150.0, min(150.0, (ox_px / cw) * 100.0)))

            by_px = None
            by_guide = 0.0
            best = snap_px + 1e-6
            for cand_px, guide_y in (
                (0.0, crect.center().y()),
                (-(ch - vh) / 2.0, crect.top()),
                ((ch - vh) / 2.0, crect.bottom()),
            ):
                cand_px -= shift.y()
                d = abs(oy_px - cand_px)
                if d <= snap_px and d < best - 1e-8:
                    best, by_px, by_guide = d, cand_px, guide_y
            if by_px is not None and abs(by_px) <= 1.5 * ch:
                oy_pct = (by_px / ch) * 100.0
                guides.append(("h", by_guide))
            else:
                oy_pct = self._r2(max(-150.0, min(150.0, (oy_px / ch) * 100.0)))

            self._guides = guides
            self.cfg["video_offset_x_pct"] = ox_pct
            self.cfg["video_offset_y_pct"] = oy_pct
            self._hud_text = f"X {ox_pct:+.1f}%  Y {oy_pct:+.1f}%"
            self._hud_pos = pos
            self.positionChanged.emit(ox_pct, oy_pct)
            self.update()
            return

        # Hover cursor feedback
        if self._split_compare and crect.contains(pos) and abs(pos.x() - (crect.left() + crect.width() * self._split_ratio)) <= 10.0:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            h_tag = self._hit_video_handle(pos, hrect)
            if h_tag in ("tl", "br"):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif h_tag in ("tr", "bl"):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            elif h_tag in ("l", "r"):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif h_tag in ("t", "b"):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            elif (
                (self.cfg.get("show_part_header", True) and self._title_rect.adjusted(-4, -4, 4, 4).contains(pos))
                or (self.cfg.get("show_part_badge", True) and self._part_rect.adjusted(-4, -4, 4, 4).contains(pos))
                or (self.cfg.get("sub_enabled", True) and self._sub_hit_rect(crect).contains(pos))
            ):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
            elif hrect.contains(pos) or vrect.contains(pos) or crect.contains(pos):
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_mode = ""
        self._guides = []
        self._hud_text = ""
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()
        super().mouseReleaseEvent(event)

    def _draw_video_pixmap(self, p: QPainter, vrect: QRectF, hrect: QRectF, rad: float, pm: QPixmap | None, alpha_mult: float = 1.0) -> None:
        p.save()
        p.setOpacity(alpha_mult)
        vpath = QPainterPath()
        vpath.addRoundedRect(hrect, rad, rad)
        p.setClipPath(vpath, Qt.ClipOperation.IntersectClip)
        if pm is not None:
            p.drawPixmap(vrect.toRect(), pm)
        else:
            vgrad = QLinearGradient(vrect.topLeft(), vrect.bottomRight())
            vgrad.setColorAt(0.0, QColor("#1D4ED8"))
            vgrad.setColorAt(0.5, QColor("#4F46E5"))
            vgrad.setColorAt(1.0, QColor("#0284C7"))
            p.fillRect(vrect, QBrush(vgrad))
        p.restore()

    # ------------------------------------------------------------------ GPU preview
    def initializeGL(self):
        self._gpu_ok = False
        self._gpu_failed = False
        if os.environ.get("RVP_PREVIEW_CPU", "").strip().lower() in ("1", "true", "yes"):
            self._gpu_failed = True
            self._gpu_last_error = "forced CPU fallback (RVP_PREVIEW_CPU=1)"
        ctx = QOpenGLContext.currentContext() if not self._gpu_failed else None
        if ctx is None or not ctx.isValid():
            self._gpu_failed = True
            self._gpu_last_error = "no GL context"
        else:
            try:
                from studios.capcut_preview_gpu import PreviewGPURenderer
                rend = PreviewGPURenderer(ctx.functions())
                if rend.initialize():
                    self._gpu = rend
                    self._gpu_ok = True
                else:
                    self._gpu_failed = True
                    self._gpu_last_error = rend.last_error()
            except Exception as e:
                self._gpu_failed = True
                self._gpu_last_error = str(e)
                self._gpu = None
        if self._gpu_failed:
            # Fallback CPU: dựng lại pixmap preview từ frame gốc đã nạp trước đó
            if self._raw_bgr is not None:
                self._raw_bgr = _resize_preview_bgr(self._raw_bgr, max_w=640)
                self._orig_pixmap = None
                self._recompute_graded_pixmap()
            return
        # GPU sẵn sàng: bỏ toàn bộ pixmap/chỉnh màu CPU
        self._orig_pixmap = None
        self._graded_pixmap = None
        self._bg_pixmap = None
        if self._pending_frame is None and self._raw_bgr is not None:
            self._pending_frame = self._raw_bgr

    def _gpu_grade_params(self, cw: int, ch: int, vig_rect: tuple[float, float, float, float]) -> dict[str, Any]:
        from core.color_grading import COLOR_PRESETS, HSL_CHANNELS, has_active_grading  # noqa: F401
        from core import capcut_lut_filters

        def ci(v: Any, lo: int, hi: int, default: int = 0) -> int:
            try:
                return max(lo, min(hi, int(v)))
            except Exception:
                return default

        cfg = self.cfg
        active = bool(has_active_grading(cfg))
        grade: dict[str, Any] = {
            "enabled": 1 if active else 0,
            "hdr": ci(cfg.get("hdr_strength", 0), 0, 100) / 100.0,
            "bright": ci(cfg.get("cg_brightness", 0), -50, 50) / 100.0,
            "contrast": ci(cfg.get("cg_contrast", 0), -50, 50) / 50.0,
            "highlights": ci(cfg.get("cg_highlights", 0), -50, 50) / 50.0,
            "shadows": ci(cfg.get("cg_shadows", 0), -50, 50) / 50.0,
            "sat": ci(cfg.get("cg_saturation", 0), -50, 50) / 50.0,
            "vib": ci(cfg.get("cg_vibrance", 0), -50, 50) / 50.0,
            "temp": ci(cfg.get("cg_temp", 0), -50, 50) / 50.0,
            "tint": ci(cfg.get("cg_tint", 0), -50, 50) / 50.0,
            "sharpen": ci(cfg.get("cg_sharpen", 0), 0, 100) / 100.0,
            "vignette": ci(cfg.get("cg_vignette", 0), 0, 100) / 100.0,
            "hsl_active": 0,
            "hsl_p0": np.zeros((8, 4), dtype=np.float32),
            "hsl_p1": np.zeros((8, 4), dtype=np.float32),
            "use_filter": 0,
            "filter_intensity": 0.0,
            "filter_sharp": 0.0,
            "vig_rect": tuple(float(x) for x in vig_rect),
            "_lut_tex": 0,
        }
        if not active:
            return grade
        # 8-Color HSL
        hsl_cfg = cfg.get("hsl")
        if isinstance(hsl_cfg, dict):
            p0 = grade["hsl_p0"]
            p1 = grade["hsl_p1"]
            for i, chd in enumerate(HSL_CHANNELS):
                if i >= 8:
                    break
                vals = hsl_cfg.get(chd["key"])
                if not isinstance(vals, dict):
                    continue
                dh = ci(vals.get("h", 0), -100, 100)
                ds = ci(vals.get("s", 0), -100, 100)
                dl = ci(vals.get("l", 0), -100, 100)
                if dh == 0 and ds == 0 and dl == 0:
                    continue
                p0[i] = (float(chd["center"]) * 2.0, float(chd["half_width"]) * 2.0, (dh / 100.0) * 32.0, (ds / 100.0) * 0.85)
                p1[i] = ((dl / 100.0) * 0.30, 1.0, 0.0, 0.0)
                grade["hsl_active"] = 1
        # Bộ lọc CapCut PC gốc (LUT atlas 512×512)
        fid = str(cfg.get("capcut_filter") or "").strip()
        try:
            raw_i = cfg.get("capcut_filter_intensity", 100)
            inten = 100.0 if raw_i is None else float(raw_i)
        except Exception:
            inten = 100.0
        inten = max(0.0, min(1.0, inten / 100.0))
        if fid and inten > 0.0001:
            try:
                eff, sharp = capcut_lut_filters._effective_lut(fid)
            except Exception:
                eff, sharp = None, 0.0
            if eff is not None:
                tex = self._gpu_lut_cache.get(fid)
                if not tex:
                    tex = self._gpu.get_lut_texture(fid, eff)
                    self._gpu_lut_cache[fid] = int(tex)
                grade["_lut_tex"] = int(tex)
                grade["use_filter"] = 1
                grade["filter_intensity"] = float(inten)
                if sharp > 0.0:
                    try:
                        grade["filter_sharp"] = float(
                            capcut_lut_filters.filter_sharpen_amount(cfg, max_dim=max(int(cw), int(ch)))
                        )
                    except Exception:
                        grade["filter_sharp"] = 0.0
        return grade

    def _gpu_params(self) -> dict[str, Any]:
        cfg = self.cfg
        ar = str(cfg.get("aspect_ratio") or "9:16")
        cw, ch = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
        crect = self._canvas_rect()
        vrect = self._video_rect(crect)
        hrect = self._cropped_video_rect(vrect)
        scale_px = crect.width() / float(cw)
        rad = float(cfg.get("video_corner_radius", 0)) * scale_px

        sw, sh = self._src_size
        has_frame = bool(sw > 0 and sh > 0)
        # Bước làm nét tương đương frame preview 640px như công thức CPU trước đây
        if sw >= sh:
            step_x = 1.2 / 640.0
            step_y = 1.2 / max(1.0, 640.0 * sh / max(1, sw))
        else:
            step_y = 1.2 / 640.0
            step_x = 1.2 / max(1.0, 640.0 * sw / max(1, sh))

        cl, cr, ct, cb = self._get_crops()
        vig_rect = (
            cl / 100.0,
            ct / 100.0,
            max(0.05, 1.0 - (cl + cr) / 100.0),
            max(0.05, 1.0 - (ct + cb) / 100.0),
        )
        grade = self._gpu_grade_params(cw, ch, vig_rect)

        # Background
        bg_mode_raw = str(cfg.get("bg_mode") or "blur").strip().lower()
        bg_tex = 0
        bg_tex_aspect = 1.0
        bg_color = (0.043, 0.059, 0.090)
        bg_mode = 4
        if bg_mode_raw == "black":
            bg_mode = 1
        elif bg_mode_raw == "color":
            qc = QColor(str(cfg.get("bg_color") or "#0B0F17"))
            if not qc.isValid():
                qc = QColor("#0B0F17")
            bg_color = (qc.redF(), qc.greenF(), qc.blueF())
            bg_mode = 2
        elif bg_mode_raw == "style":
            bgr = self._style_preview(cw, ch)
            bg_tex, bg_tex_aspect = self._gpu.get_static_bg_texture(self._gpu_static_bg_key, bgr)
            bg_mode = 3
        elif bg_mode_raw == "image":
            img_p = str(cfg.get("bg_image_path") or "")
            key = ""
            try:
                if img_p and os.path.isfile(img_p):
                    key = f"img:{img_p}:{int(os.path.getmtime(img_p))}"
                    if key != self._gpu_static_bg_key:
                        data = np.fromfile(img_p, dtype=np.uint8)
                        raw = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None
                        self._gpu_static_bg_bgr = _resize_preview_bgr(raw, 480) if raw is not None else None
                        self._gpu_static_bg_key = key
            except Exception:
                key = ""
            if key and self._gpu_static_bg_bgr is not None:
                bg_tex, bg_tex_aspect = self._gpu.get_static_bg_texture(key, self._gpu_static_bg_bgr)
                bg_mode = 3
        else:  # blur
            if has_frame:
                strength = int(cfg.get("bg_blur_strength", 24) or 24)
                bg_tex, bg_tex_aspect = self._gpu.get_live_bg_texture(cw, ch, strength)
                bg_mode = 3

        split_on = bool(self._split_compare and has_frame)
        split_x = crect.left() + crect.width() * self._split_ratio
        return {
            "view_w": float(self.width()),
            "view_h": float(self.height()),
            "dpr": float(self.devicePixelRatioF() or 1.0),
            "crect": crect,
            "vrect": vrect,
            "hrect": hrect,
            "rad": rad,
            "step_x": step_x,
            "step_y": step_y,
            "has_frame": 1 if has_frame else 0,
            "split_on": 1 if split_on else 0,
            "split_x": float(split_x),
            "grade": grade,
            "lut_tex": grade.pop("_lut_tex", 0),
            "bg_mode": bg_mode,
            "bg_color": bg_color,
            "bg_tex": bg_tex,
            "bg_tex_aspect": bg_tex_aspect,
        }

    def _render_gpu_scene(self) -> None:
        if self._gpu is None:
            return
        if self._pending_frame is not None:
            self._gpu.upload_frame(self._pending_frame)
            self._pending_frame = None
        prm = self._gpu_params()
        self._gpu.render(prm)

    def _cpu_fallback_from_gpu(self) -> None:
        self._gpu_ok = False
        self._gpu_failed = True
        self._gpu = None
        if self._raw_bgr is not None:
            self._raw_bgr = _resize_preview_bgr(self._raw_bgr, max_w=640)
            self._orig_pixmap = None
            self._recompute_graded_pixmap()

    def paintGL(self):
        p = QPainter(self)
        crect = self._canvas_rect()
        vrect = self._video_rect(crect)
        hrect = self._cropped_video_rect(vrect)
        if self._gpu_ok and self._gpu is not None:
            native = False
            try:
                p.beginNativePainting()
                native = True
                self._render_gpu_scene()
                p.endNativePainting()
                native = False
            except Exception as e:
                self._gpu_last_error = str(e)
                if native:
                    try:
                        p.endNativePainting()
                    except Exception:
                        try:
                            p.beginNativePainting()
                            p.endNativePainting()
                        except Exception:
                            pass
                self._cpu_fallback_from_gpu()
            else:
                self._paint_overlays(p, crect, vrect, hrect)
                p.end()
                return
        self._paint_cpu_scene(p)
        p.end()

    # ------------------------------------------------------------------ CPU fallback
    def _paint_cpu_scene(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 0. Outer stage background
        p.fillRect(self.rect(), QColor("#070A10"))
        crect = self._canvas_rect()
        vrect = self._video_rect(crect)
        hrect = self._cropped_video_rect(vrect)
        self._video_box = hrect
        ar = str(self.cfg.get("aspect_ratio") or "9:16")
        cw, ch = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
        scale_px = crect.width() / float(cw)
        rad = float(self.cfg.get("video_corner_radius", 0)) * scale_px

        pm_graded = self._graded_pixmap or self._orig_pixmap
        pm_orig = self._orig_pixmap or pm_graded

        # 1. Draw DIMMED overflowing video OUTSIDE the main crop frame
        self._draw_video_pixmap(p, vrect, hrect, rad, pm_graded, alpha_mult=0.28)

        # 2. Inside main export frame `crect`
        p.save()
        clip_path = QPainterPath()
        clip_path.addRect(crect)
        p.setClipPath(clip_path)

        bg_mode = str(self.cfg.get("bg_mode") or "blur")
        if bg_mode == "black":
            p.fillRect(crect, QColor("#000000"))
        elif bg_mode == "color":
            p.fillRect(crect, QColor(str(self.cfg.get("bg_color") or "#0B0F17")))
        elif self._bg_pixmap is not None and bg_mode in ("blur", "style", "image"):
            # Center-crop draw bg pixmap to fill crect cleanly
            pm_bg = self._bg_pixmap
            sc = max(crect.width() / max(1.0, float(pm_bg.width())), crect.height() / max(1.0, float(pm_bg.height())))
            dw, dh = pm_bg.width() * sc, pm_bg.height() * sc
            dx = crect.center().x() - dw / 2.0
            dy = crect.center().y() - dh / 2.0
            p.drawPixmap(QRectF(dx, dy, dw, dh).toRect(), pm_bg)
        else:
            grad = QLinearGradient(crect.topLeft(), crect.bottomRight())
            grad.setColorAt(0.0, QColor("#1E293B"))
            grad.setColorAt(0.5, QColor("#0F172A"))
            grad.setColorAt(1.0, QColor("#1E1B4B"))
            p.fillRect(crect, QBrush(grad))

        if self._split_compare and pm_orig is not None and pm_graded is not None:
            split_x = crect.left() + crect.width() * self._split_ratio
            p.save()
            p.setClipRect(QRectF(crect.left(), crect.top(), split_x - crect.left(), crect.height()), Qt.ClipOperation.IntersectClip)
            self._draw_video_pixmap(p, vrect, hrect, rad, pm_orig, alpha_mult=1.0)
            p.restore()
            p.save()
            p.setClipRect(QRectF(split_x, crect.top(), crect.right() - split_x, crect.height()), Qt.ClipOperation.IntersectClip)
            self._draw_video_pixmap(p, vrect, hrect, rad, pm_graded, alpha_mult=1.0)
            p.restore()
        else:
            self._draw_video_pixmap(p, vrect, hrect, rad, pm_graded, alpha_mult=1.0)
        p.restore()

        self._paint_overlays(p, crect, vrect, hrect)

    # ------------------------------------------------------------------ Overlays (QPainter)
    def _paint_overlays(self, p: QPainter, crect: QRectF, vrect: QRectF, hrect: QRectF) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._video_box = hrect
        ar = str(self.cfg.get("aspect_ratio") or "9:16")
        cw, ch = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
        scale_px = crect.width() / float(cw)
        rad = float(self.cfg.get("video_corner_radius", 0)) * scale_px
        sx_pct, sy_pct = self._get_scales()

        # Clip cùng khung xuất crect như trước
        p.save()
        clip_path = QPainterPath()
        clip_path.addRect(crect)
        p.setClipPath(clip_path)

        frame = self._frame_preview(cw, ch)
        if frame is not None:
            p.drawPixmap(crect, frame, QRectF(frame.rect()))

        # Split compare divider + labels (video đã được GPU/CPU tách 2 nửa)
        has_any_frame = self._raw_bgr is not None or (self._gpu_ok and self._src_size[0] > 0)
        if self._split_compare and has_any_frame:
            split_x = crect.left() + crect.width() * self._split_ratio
            p.setPen(QPen(QColor("#FACC15"), 2.0))
            p.drawLine(QPointF(split_x, crect.top()), QPointF(split_x, crect.bottom()))
            p.setBrush(QColor(15, 23, 42, 200))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(crect.left() + 6, crect.bottom() - 28, 44, 20), 5, 5)
            p.drawRoundedRect(QRectF(crect.right() - 50, crect.bottom() - 28, 44, 20), 5, 5)
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            p.setPen(QColor("#E2E8F0"))
            p.drawText(QRectF(crect.left() + 6, crect.bottom() - 28, 44, 20), Qt.AlignmentFlag.AlignCenter, "GỐC")
            p.setPen(QColor("#FACC15"))
            p.drawText(QRectF(crect.right() - 50, crect.bottom() - 28, 44, 20), Qt.AlignmentFlag.AlignCenter, "HDR")

        # TikTok Safe-Zone guide (80% line)
        p.setPen(QPen(QColor(245, 158, 11, 95), 1.0, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(crect.left(), crect.top() + crect.height() * 0.80), QPointF(crect.right(), crect.top() + crect.height() * 0.80))

        # Center crosshair guide while dragging
        if self._drag_mode in ("video", "tl", "tr", "bl", "br", "l", "r", "t", "b"):
            p.setPen(QPen(QColor(52, 211, 153, 120), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(crect.center().x(), crect.top()), QPointF(crect.center().x(), crect.bottom()))
            p.drawLine(QPointF(crect.left(), crect.center().y()), QPointF(crect.right(), crect.center().y()))

        # 3. Draggable Top Title Box (AutoTT sharp_sync / rounded_custom + CapCut white_pill / dark_pill / shadow_text)
        from core.v2_frame_sub_renderer import format_part_badge

        self._title_rect = QRectF()
        hstyle = str(self.cfg.get("part_header_style") or "white_pill").strip().lower()
        title_background, title_foreground = title_header_colors(self.cfg)
        is_sharp = (hstyle == "sharp_sync")
        is_combined = str(self.cfg.get("part_layout_mode") or "combined").strip().lower() == "combined"
        p_fmt = str(self.cfg.get("part_badge_fmt") or ("part" if is_sharp else "Part"))
        p_lbl_combined = format_part_badge(p_fmt, 1) if (is_combined and self.cfg.get("show_part_badge", True)) else ""
        if self.cfg.get("show_part_header", True):
            hy = crect.top() + (self._num(self.cfg.get("part_header_y_pct", 12), 12.0) / 100.0) * crect.height()
            h_fsize = max(8, int(round(int(self.cfg.get("part_header_font_size", 56)) * scale_px)))
            if hstyle == "white_pill":
                h_font = QFont("Metropolis")
                h_font.setWeight(QFont.Weight.Medium)
            else:
                h_font = QFont("Segoe UI")
                h_font.setWeight(QFont.Weight.Bold)
            if self.cfg.get("part_header_bold", False):
                h_font.setWeight(QFont.Weight.Black if hstyle != "white_pill" else QFont.Weight.Bold)
            h_font.setPixelSize(h_fsize)
            p.setFont(h_font)
            if is_sharp:
                title_lines = ["College Student Pulled Over", "Arrested for DUI"]
            else:
                title_lines = ["How did she sit still for a", "throat tattoo?"]
            if p_lbl_combined:
                title_lines[-1] = f"{title_lines[-1]} - {p_lbl_combined}"
            sample_title = "\n".join(title_lines)
            fm = QFontMetrics(h_font)
            widest = max(fm.horizontalAdvance(ln) for ln in title_lines)
            if is_sharp:
                tw = crect.width() * 0.86
                th = fm.height() * len(title_lines) + max(10.0, 48.0 * scale_px)
            else:
                tw = min(crect.width() - 16, widest + max(14.0, 52.0 * scale_px))
                th = fm.height() * len(title_lines) + max(8.0, 34.0 * scale_px)
            hrect_t = QRectF(crect.center().x() - tw / 2.0, hy - th / 2.0, tw, th)
            self._title_rect = hrect_t
            rad_h = max(5.0, h_fsize * 0.44)
            if hstyle in ("sharp_sync", "rounded_custom"):
                p.setBrush(QColor(title_background))
                p.setPen(QPen(QColor("#34D399"), 2.0) if self._drag_mode == "title" else Qt.PenStyle.NoPen)
                if is_sharp:
                    p.drawRect(hrect_t)
                else:
                    p.drawRoundedRect(hrect_t, rad_h, rad_h)
                p.setPen(QColor(title_foreground))
            elif hstyle == "white_pill":
                p.setBrush(QColor(title_background))
                p.setPen(QPen(QColor("#34D399"), 2.0) if self._drag_mode == "title" else Qt.PenStyle.NoPen)
                p.drawRoundedRect(hrect_t, rad_h, rad_h)
                p.setPen(QColor(title_foreground))
            elif hstyle == "dark_pill":
                background_color = QColor(title_background)
                background_color.setAlpha(228)
                p.setBrush(background_color)
                p.setPen(QPen(QColor("#34D399") if self._drag_mode == "title" else QColor("#38BDF8"), 1.6))
                p.drawRoundedRect(hrect_t, rad_h, rad_h)
                p.setPen(QColor(title_foreground))
            else:
                if self._drag_mode == "title":
                    p.setPen(QPen(QColor("#34D399"), 1.5, Qt.PenStyle.DashLine))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRect(hrect_t)
                p.setPen(QColor(title_foreground))
            p.drawText(hrect_t, Qt.AlignmentFlag.AlignCenter, sample_title)

        # 3b. Draggable AutoTT Part Badge (`Part 1` / `part1` / `#1`) — Exact Pixel Size WYSIWYG!
        # Ở chế độ Gộp, Part nằm cuối hộp tiêu đề nên không vẽ hộp Part riêng.
        self._part_rect = QRectF()
        if self.cfg.get("show_part_badge", True) and not is_combined:
            py = crect.top() + (self._num(self.cfg.get("part_badge_y_pct", 85), 85.0) / 100.0) * crect.height()
            p_fsize = max(9, int(round(int(self.cfg.get("part_badge_font_size", 64)) * scale_px)))
            p_font = QFont("Segoe UI")
            p_font.setWeight(QFont.Weight.Bold)
            p_font.setPixelSize(p_fsize)
            p.setFont(p_font)
            p_fmt = str(self.cfg.get("part_badge_fmt") or ("part" if is_sharp else "Part"))
            p_lbl = format_part_badge(p_fmt, 1)
            fm_p = QFontMetrics(p_font)
            pw = min(crect.width() - 24, fm_p.horizontalAdvance(p_lbl) + (max(14.0, 92.0 * scale_px) if is_sharp else max(12.0, 56.0 * scale_px)))
            ph = fm_p.height() + (max(8.0, 48.0 * scale_px) if is_sharp else max(6.0, 26.0 * scale_px))
            prect = QRectF(crect.center().x() - pw / 2.0, py - ph / 2.0, pw, ph)
            self._part_rect = prect
            p.setBrush(QColor(str(self.cfg.get("part_badge_bg_color") or "#056ED9")))
            p.setPen(QPen(QColor("#34D399"), 2.0) if self._drag_mode == "part" else Qt.PenStyle.NoPen)
            if is_sharp:
                p.drawRect(prect)
            else:
                p.drawRoundedRect(prect, max(4.0, p_fsize * 0.26), max(4.0, p_fsize * 0.26))
            p.setPen(QColor(str(self.cfg.get("part_badge_text_color") or "#FFFFFF")))
            p.drawText(prect, Qt.AlignmentFlag.AlignCenter, p_lbl)

        # 4. Imported caption animation or the existing karaoke preview.
        animation = capcut_text_animations.get_animation(str(self.cfg.get("sub_capcut_animation") or ""))
        scene = capcut_text_styles.scene_style(self.cfg)
        if self.cfg.get("sub_enabled", True) and scene is not None:
            self._paint_caption_scene(p, crect)
        if self.cfg.get("sub_enabled", True) and scene is None and animation is not None:
            self._paint_capcut_word_animation(p, crect, scale_px)
        if self.cfg.get("sub_enabled", True) and scene is None and animation is None:
            wpl = max(1, min(4, int(self.cfg.get("sub_words_per_line", 2))))
            group_idx = (self._word_tick // wpl) * wpl
            line_words = self.SAMPLE_WORDS[group_idx : group_idx + wpl] or self.SAMPLE_WORDS[:wpl]
            if self.cfg.get("sub_uppercase", False):
                line_words = [word.upper() for word in line_words]
            active_in_line = self._word_tick - group_idx

            sy = crect.top() + (self._num(self.cfg.get("sub_y_pct", 76), 76.0) / 100.0) * crect.height()
            base_fs = max(9, int(round(int(self.cfg.get("sub_font_size", 88)) * scale_px)))
            pop_scale = max(100, min(140, int(self.cfg.get("sub_pop_scale_pct", 118)))) / 100.0
            font_fam = str(self.cfg.get("sub_font") or "Arial Black")
            normal_col = QColor(str(self.cfg.get("sub_text_color") or "#FFFFFF"))
            active_col = QColor(str(self.cfg.get("sub_active_color") or "#FFE600"))
            outline_col = QColor(str(self.cfg.get("sub_outline_color") or "#000000"))
            outline_w = max(0.0, float(self.cfg.get("sub_outline_width", 4)) * scale_px * 1.35)
            shadow_layers = capcut_text_styles.shadow_layers(self.cfg)
            has_capcut_style = capcut_text_styles.get_style(str(self.cfg.get("sub_capcut_style") or "")) is not None

            space_px = max(4.0, base_fs * 0.32)
            word_metrics: list[tuple[str, QFont, float, bool]] = []
            tot_w = 0.0
            for wi, word in enumerate(line_words):
                is_act = (wi == active_in_line)
                wf = QFont(font_fam)
                wf.setWeight(QFont.Weight.Normal if capcut_text_styles.font_path(self.cfg) else QFont.Weight.Black)
                wf.setPixelSize(max(9, int(round(base_fs * (pop_scale if is_act else 1.0)))))
                ww = float(QFontMetrics(wf).horizontalAdvance(word))
                word_metrics.append((word, wf, ww, is_act))
                tot_w += ww + (space_px if wi > 0 else 0.0)

            cur_x = crect.center().x() - tot_w / 2.0
            for word, wf, ww, is_act in word_metrics:
                tpath = QPainterPath()
                fm_w = QFontMetrics(wf)
                baseline_y = sy + fm_w.ascent() / 2.5
                tpath.addText(cur_x, baseline_y, wf, word)
                for shadow in shadow_layers:
                    p.save()
                    factor = scale_px * (pop_scale if is_act else 1.0)
                    p.translate(shadow["dx"] * factor, shadow["dy"] * factor)
                    scaled_shadow = dict(shadow, blur=shadow.get("blur", 0) * factor,
                                         outline=shadow.get("outline", 0) * factor)
                    _paint_subtitle_shadow(p, tpath, scaled_shadow)
                    p.restore()
                if self.cfg.get("sub_shadow", True) and not has_capcut_style:
                    p.save()
                    p.translate(2, 2)
                    p.fillPath(tpath, QColor(0, 0, 0, 175))
                    p.restore()
                if outline_w > 0.2:
                    p.strokePath(tpath, QPen(outline_col, outline_w * 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.fillPath(tpath, active_col if is_act else normal_col)
                cur_x += ww + space_px

        # 4b. CapCut Crop overlay: làm tối phần ngoài vùng cắt + lưới 3×3 (rule-of-thirds)
        if self._crop_mode:
            dim_path = QPainterPath()
            dim_path.setFillRule(Qt.FillRule.OddEvenFill)
            dim_path.addRect(crect)
            dim_path.addRect(hrect)
            p.fillPath(dim_path, QColor(5, 8, 14, 152))
            p.save()
            p.setPen(QPen(QColor(255, 255, 255, 90), 1.0))
            for i in (1, 2):
                gx = hrect.left() + hrect.width() * i / 3.0
                gy = hrect.top() + hrect.height() * i / 3.0
                p.drawLine(QPointF(gx, hrect.top()), QPointF(gx, hrect.bottom()))
                p.drawLine(QPointF(hrect.left(), gy), QPointF(hrect.right(), gy))
            p.restore()

        p.restore()

        # 4c. Magnetic alignment guides (CapCut-style) when moving video
        for gkind, gpos in self._guides:
            p.setPen(QPen(QColor(250, 204, 21, 235), 1.6))
            if gkind == "v":
                p.drawLine(QPointF(gpos, crect.top()), QPointF(gpos, crect.bottom()))
            else:
                p.drawLine(QPointF(crect.left(), gpos), QPointF(crect.right(), gpos))

        # 5. Main export frame border
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#38BDF8"), 2.0))
        p.drawRect(crect)

        # 6. Full Video Bounding Box + 8 Handles DRAWN ON TOP
        is_vid_active = self._drag_mode in ("video", "tl", "tr", "bl", "br", "l", "r", "t", "b")
        box_col = QColor("#F59E0B") if self._crop_mode else (QColor("#34D399") if is_vid_active else QColor("#E2E8F0"))
        p.setPen(QPen(box_col, 1.8 if self._crop_mode else 1.6, Qt.PenStyle.SolidLine if self._crop_mode else Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(hrect)

        p.setBrush(box_col if (self._crop_mode or is_vid_active) else QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#0F172A"), 1.3))
        for pt in (hrect.topLeft(), hrect.topRight(), hrect.bottomLeft(), hrect.bottomRight()):
            p.drawEllipse(pt, 5.5, 5.5)
        for pt in (
            QPointF(hrect.center().x(), hrect.top()),
            QPointF(hrect.center().x(), hrect.bottom()),
            QPointF(hrect.left(), hrect.center().y()),
            QPointF(hrect.right(), hrect.center().y()),
        ):
            p.drawRect(QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))

        # Status line at bottom
        mode_txt = "✂️ CẮT CẠNH (CROP)" if self._crop_mode else "↔ KÉO GIÃN & DI CHUYỂN"
        hdr_v = int(self.cfg.get("hdr_strength", 0)) if self.cfg.get("color_enabled", True) else 0
        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(
            QRectF(8, self.height() - 20, self.width() - 16, 18),
            Qt.AlignmentFlag.AlignCenter,
            f"{mode_txt}  •  Khung {ar} ({cw}×{ch})  •  X:{sx_pct:.0f}% Y:{sy_pct:.0f}%  •  HDR {hdr_v}%",
        )

        # 7. Floating value tooltip next to cursor while dragging (CapCut-style HUD)
        if self._drag_mode and self._hud_text:
            hud_font = QFont("Segoe UI", 9)
            hud_font.setWeight(QFont.Weight.DemiBold)
            p.setFont(hud_font)
            fm_h = QFontMetrics(hud_font)
            tw = fm_h.horizontalAdvance(self._hud_text) + 16
            th = fm_h.height() + 8
            hx = float(self._hud_pos.x()) + 14.0
            hy = float(self._hud_pos.y()) - th - 10.0
            hx = max(4.0, min(float(self.width()) - tw - 4.0, hx))
            hy = max(4.0, min(float(self.height()) - th - 22.0, hy))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 23, 42, 232))
            p.drawRoundedRect(QRectF(hx, hy, tw, th), 6.0, 6.0)
            p.setPen(QColor(248, 250, 252))
            p.drawText(QRectF(hx, hy, tw, th), Qt.AlignmentFlag.AlignCenter, self._hud_text)


class _PatternTile(QAbstractButton):
    """A keyboard-accessible square swatch with its own selection indicator."""

    def __init__(self, style: dict[str, str], parent: QWidget):
        super().__init__(parent)
        self.key = style["key"]
        self.category = style["category"]
        self.setCheckable(True)
        self.setToolTip(style["label"])
        self.setAccessibleName(style["label"])
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.thumbnail = QPixmapCache.find("canvas:" + self.key)

    def load_thumbnail(self) -> None:
        try:
            self.thumbnail = _bgr_to_qpixmap(render_style_background_bgr(self.key, 128, 128))
        except OSError as exc:
            self.thumbnail = QPixmap()
            self.setToolTip(str(exc))
            self.setEnabled(False)
            self.update()
            return
        QPixmapCache.insert("canvas:" + self.key, self.thumbnail)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(frame, 7, 7)
        painter.setClipPath(path)
        if self.thumbnail is None or self.thumbnail.isNull():
            painter.fillRect(frame, QColor("#243444"))
            if not self.isEnabled():
                painter.setPen(QColor("#FFB96E"))
                painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, "!")
        else:
            painter.drawPixmap(self.rect(), self.thumbnail)
        painter.setClipping(False)
        selected = self.isChecked()
        border = "#43E3BF" if selected else "#B3CCDD" if self.underMouse() or self.hasFocus() else "#33FFFFFF"
        painter.setPen(QPen(QColor(border), 2 if selected else 1))
        painter.drawPath(path)
        if selected:
            center = QPointF(frame.right() - 10, frame.bottom() - 10)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#43E3BF"))
            painter.drawEllipse(center, 8, 8)
            painter.setPen(QPen(QColor("#06251F"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPolyline([center + QPointF(-3, 0), center + QPointF(-1, 2), center + QPointF(4, -3)])


class _PatternGallery(QWidget):
    selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.group = QButtonGroup(self)
        self.tiles = {}
        for style in CANVAS_STYLES:
            self.add_style(style)
        self.group.buttonClicked.connect(lambda tile: self.selected.emit(tile.key))
        self._visible_tiles = list(self.tiles.values())
        # Draw one thumbnail per event-loop turn, only while the gallery is on screen.
        self._loader = QTimer(self)
        self._loader.timeout.connect(self._load_next)

    def add_style(self, style: dict[str, str]) -> None:
        tile = _PatternTile(style, self)
        self.tiles[tile.key] = tile
        self.group.addButton(tile)

    def filter_category(self, category: str) -> None:
        self._visible_tiles = []
        for tile in self.tiles.values():
            show = not category or category == tile.category
            tile.setVisible(show)
            if show:
                self._visible_tiles.append(tile)
        self._arrange()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._arrange()

    def hideEvent(self, event) -> None:
        self._loader.stop()
        super().hideEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self) -> None:
        gap = 6
        columns = 10 if self.width() >= 440 else 9
        if len(self._visible_tiles) <= 12 or self.width() < 370:
            columns = 6
        side = min(72, max(1, (self.width() + gap) // columns - gap))
        for index, tile in enumerate(self._visible_tiles):
            row, col = divmod(index, columns)
            tile.setGeometry(col * (side + gap), row * (side + gap), side, side)
        rows = (len(self._visible_tiles) + columns - 1) // columns
        self.setFixedHeight(max(0, rows * (side + gap) - gap))
        if self.isVisible():
            self._loader.start(0)

    def _load_next(self) -> None:
        for tile in self._visible_tiles:
            if tile.thumbnail is None:
                tile.load_thumbnail()
                return
        self._loader.stop()


class CapCutFrameSubStudioWidget(QWidget):
    """Full embeddable CapCut/AutoTT-Style Frame, Crop, 8-Color HSL HDR & Karaoke Subtitle Editor."""

    configSaved = Signal(dict)
    configChanged = Signal(dict)

    def __init__(
        self,
        initial_cfg: dict[str, Any] | None = None,
        account_label: str = "",
        parent: QWidget | None = None,
        show_save_button: bool = True,
    ):
        super().__init__(parent)
        _register_capcut_fonts()
        self.cfg = copy.deepcopy(DEFAULT_FRAME_SUB_CONFIG)
        if isinstance(initial_cfg, dict):
            self.cfg.update(copy.deepcopy(initial_cfg))
        _ensure_hsl_dict(self.cfg)
        self._account_label = account_label
        self._show_save_button = bool(show_save_button)
        self._syncing = False
        self._active_hsl_key = "red"
        self._build_ui()
        self._reload_capcut_filters(refresh=False)
        self._sync_ui_from_cfg()

    def _build_ui(self) -> None:
        from PySide6.QtWidgets import QAbstractSpinBox, QSizePolicy

        def _fit_combo(c: QComboBox) -> QComboBox:
            c.setMinimumWidth(0)
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(6)
            c.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            return c

        def _clean_spn(sp: QSpinBox) -> QSpinBox:
            sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            sp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return sp

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # Left: Live Preview Stage + Transport + Transform/Crop toggle
        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.lbl_header = QLabel(f"🎬 Khung · HDR · Sub — {self._account_label or 'Mẫu chung'}")
        self.lbl_header.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC; background: transparent;")
        self.lbl_header.setMinimumWidth(0)
        self.lbl_header.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        left_col.addWidget(self.lbl_header)

        self.canvas = CapCutPreviewCanvas(self.cfg)
        self.canvas.positionChanged.connect(self._on_canvas_pos_dragged)
        self.canvas.scaleChanged.connect(self._on_canvas_scale_dragged)
        self.canvas.cropChanged.connect(self._on_canvas_crop_dragged)
        self.canvas.titleYChanged.connect(self._on_canvas_title_dragged)
        self.canvas.partYChanged.connect(self._on_canvas_part_dragged)
        self.canvas.subYChanged.connect(self._on_canvas_sub_dragged)
        self.canvas.videoProgress.connect(self._on_video_progress)
        left_col.addWidget(self.canvas, 1)

        # Video transport + Split Compare bar (compact buttons so left col stays <= 360px!)
        _sm_btn = "padding: 5px 8px; font-size: 11.5px;"
        play_bar = QHBoxLayout()
        play_bar.setSpacing(5)
        self.btn_play = QPushButton("⏸ Dừng" if self.canvas.is_playing() else "▶ Phát")
        self.btn_play.setStyleSheet(_sm_btn)
        self.btn_play.clicked.connect(self._toggle_play)
        play_bar.addWidget(self.btn_play)

        self.sld_seek = QSlider(Qt.Orientation.Horizontal)
        self.sld_seek.setRange(0, max(1, self.canvas._video_total_frames - 1))
        self.sld_seek.sliderMoved.connect(self._on_seek_moved)
        play_bar.addWidget(self.sld_seek, 1)

        self.btn_split = QPushButton("🌓 Gốc/HDR")
        self.btn_split.setCheckable(True)
        self.btn_split.setStyleSheet(_sm_btn)
        self.btn_split.toggled.connect(self.canvas.set_split_compare)
        play_bar.addWidget(self.btn_split)

        self.btn_crop_mode = QPushButton("✂️ Crop")
        self.btn_crop_mode.setCheckable(True)
        self.btn_crop_mode.setStyleSheet(_sm_btn)
        self.btn_crop_mode.setToolTip("Bật để kéo 4 ô vuông cạnh cắt viền video thay vì kéo giãn")
        self.btn_crop_mode.toggled.connect(self.canvas.set_crop_mode)
        play_bar.addWidget(self.btn_crop_mode)
        left_col.addLayout(play_bar)

        # Media & reset bar
        img_bar = QHBoxLayout()
        img_bar.setSpacing(5)
        btn_builtin = QPushButton("🎨 Clip HDR")
        btn_builtin.setStyleSheet(_sm_btn)
        btn_builtin.clicked.connect(self._load_builtin_clip)
        btn_load_media = QPushButton("🎞️ Nạp clip...")
        btn_load_media.setStyleSheet(_sm_btn)
        btn_load_media.clicked.connect(self._pick_sample_media)
        btn_reset = QPushButton("↺ Reset khung")
        btn_reset.setStyleSheet(_sm_btn)
        btn_reset.clicked.connect(self._reset_transform)
        img_bar.addWidget(btn_builtin, 1)
        img_bar.addWidget(btn_load_media, 1)
        img_bar.addWidget(btn_reset, 1)
        left_col.addLayout(img_bar)
        root.addLayout(left_col, 4)

        # Right: 2 Clean Tabs (1. Khung · Sub Nhảy | 2. Chỉnh Màu HDR & HSL CapCut)
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        self.ctrl_tabs = QTabWidget()

        # --- TAB 1: Khung Hình, Tiêu Đề & Sub Nhảy ---
        scroll_frame = QScrollArea()
        scroll_frame.setWidgetResizable(True)
        scroll_frame.setFrameShape(QFrame.Shape.NoFrame)
        scroll_frame.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        frame_host = QWidget()
        ctrl = QVBoxLayout(frame_host)
        ctrl.setContentsMargins(6, 6, 6, 6)
        ctrl.setSpacing(8)

        gb_frame = QGroupBox("📐 Khung Hình Video")
        fl = QFormLayout(gb_frame)
        self._frame_form = fl
        fl.setContentsMargins(8, 12, 8, 8)
        fl.setHorizontalSpacing(8)
        fl.setVerticalSpacing(7)
        fl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        ar_row = QHBoxLayout()
        ar_row.setSpacing(4)
        self._ar_btns: dict[str, QPushButton] = {}
        for ar in ("9:16", "3:4", "4:3", "4:5", "1:1", "16:9"):
            b = QPushButton(ar)
            b.setCheckable(True)
            b.setMinimumWidth(0)
            b.setStyleSheet("padding: 4px 4px; font-size: 11.5px;")
            b.clicked.connect(lambda _=False, ratio=ar: self._set_aspect_ratio(ratio))
            ar_row.addWidget(b, 1)
            self._ar_btns[ar] = b
        fl.addRow("Tỷ lệ:", ar_row)

        self.cmb_bg = _fit_combo(QComboBox())
        self.cmb_bg.addItem("🌫️ Làm mờ video (CapCut Blur)", "blur")
        self.cmb_bg.addItem(f"Hoa văn ({len(CANVAS_STYLES)} mẫu)", "style")
        self.cmb_bg.addItem("🎨 Màu nền tùy chọn (Color)", "color")
        self.cmb_bg.addItem("📂 Ảnh nền riêng (.jpg/.png)", "image")
        self.cmb_bg.addItem("⬛ Nền đen thuần", "black")
        self.cmb_bg.currentIndexChanged.connect(self._on_controls_changed)
        bg_row = QHBoxLayout()
        bg_row.setSpacing(4)
        bg_row.addWidget(self.cmb_bg, 1)
        self.btn_bg_color = QPushButton("Màu")
        self.btn_bg_color.setStyleSheet("padding: 4px 8px; font-size: 11.5px;")
        self.btn_bg_color.clicked.connect(lambda: self._pick_color("bg_color"))
        bg_row.addWidget(self.btn_bg_color)
        self.btn_bg_img = QPushButton("📂 Ảnh")
        self.btn_bg_img.setStyleSheet("padding: 4px 8px; font-size: 11.5px;")
        self.btn_bg_img.clicked.connect(self._pick_bg_image)
        bg_row.addWidget(self.btn_bg_img)
        self.btn_add_art = QPushButton("＋ Thêm")
        self.btn_add_art.setStyleSheet("color:#7CE6CC; border-color:#298671; padding:4px 10px; font-weight:600;")
        self.btn_add_art.setToolTip(
            "Chọn một hoặc nhiều ảnh từ máy. Ảnh thường làm nền, ảnh có vùng trong suốt làm khung phủ."
        )
        self.btn_add_art.clicked.connect(self._import_art)
        bg_row.addWidget(self.btn_add_art)
        fl.addRow("Kiểu nền:", bg_row)

        self.cmb_frame_overlay = _fit_combo(QComboBox())
        self.cmb_frame_overlay.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cmb_frame_overlay.addItem("Không dùng khung", "")
        self.cmb_frame_overlay.setToolTip("Khung phủ nằm trên video, bên dưới các lớp chữ.")
        self.cmb_frame_overlay.currentIndexChanged.connect(self._on_controls_changed)
        fl.addRow("Khung phủ:", self.cmb_frame_overlay)

        # CapCut Blur Levels + Slider (shown when bg_mode == blur)
        self.bg_blur_box = QWidget()
        self.bg_blur_box.setStyleSheet("background: transparent;")
        blur_v = QVBoxLayout(self.bg_blur_box)
        blur_v.setContentsMargins(0, 0, 0, 0)
        blur_v.setSpacing(4)
        blur_pills = QHBoxLayout()
        blur_pills.setSpacing(4)
        for bl_lbl, bl_val in (("Nhẹ", 12), ("Vừa", 26), ("Mạnh", 44), ("Rất mạnh", 68)):
            bp = QPushButton(bl_lbl)
            bp.setMinimumWidth(0)
            bp.setStyleSheet("padding:3px 4px; font-size:11px;")
            bp.clicked.connect(lambda _=False, v=bl_val: self.sld_blur.setValue(v))
            blur_pills.addWidget(bp, 1)
        blur_v.addLayout(blur_pills)
        self.sld_blur = self._make_slider(4, 80, 24)
        self.lbl_blur = QLabel("24")
        blur_v.addWidget(self._wrap_slider(self.sld_blur, self.lbl_blur))
        fl.addRow("Độ mờ:", self.bg_blur_box)

        # Quick Color Swatches (shown when bg_mode == color)
        self.bg_color_swatches = QWidget()
        self.bg_color_swatches.setStyleSheet("background: transparent;")
        sw_row = QHBoxLayout(self.bg_color_swatches)
        sw_row.setContentsMargins(0, 0, 0, 0)
        sw_row.setSpacing(4)
        for cname, chx in QUICK_BG_COLORS:
            sb = QPushButton()
            sb.setFixedSize(20, 20)
            sb.setToolTip(f"{cname} ({chx})")
            sb.setStyleSheet(f"background:{chx}; border:1px solid #64748B; border-radius:4px;")
            sb.clicked.connect(lambda _=False, h=chx: self._set_bg_color_quick(h))
            sw_row.addWidget(sb)
        sw_row.addStretch()
        fl.addRow("Màu nhanh:", self.bg_color_swatches)

        self.bg_style_box = QWidget()
        self.bg_style_box.setObjectName("patternPanel")
        self.bg_style_box.setStyleSheet("QWidget#patternPanel { background: transparent; }")
        sg = QVBoxLayout(self.bg_style_box)
        sg.setContentsMargins(0, 0, 0, 0)
        sg.setSpacing(7)
        header = QHBoxLayout()
        self.lbl_bg_style = QLabel()
        self.lbl_bg_style.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_bg_style.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_bg_style.setStyleSheet("color:#88e6cf; font-weight:600;")
        header.addWidget(self.lbl_bg_style, 1)
        self.cmb_bg_category = QComboBox()
        self.cmb_bg_category.setAccessibleName("Lọc nhóm hoa văn")
        self.cmb_bg_category.addItem("Tất cả", "")
        for category in dict.fromkeys(item["category"] for item in CANVAS_STYLES):
            self.cmb_bg_category.addItem(category, category)
        header.addWidget(self.cmb_bg_category)
        sg.addLayout(header)
        self.bg_gallery = _PatternGallery()
        self.bg_gallery.selected.connect(self._set_bg_style)
        self.cmb_bg_category.currentIndexChanged.connect(
            lambda: self.bg_gallery.filter_category(self.cmb_bg_category.currentData())
        )
        self._add_library_items(canvas_library.library_files())
        sg.addWidget(self.bg_gallery)
        adjustments = QHBoxLayout()
        self.sld_bg_zoom = self._make_slider(100, 250, 100)
        self.sld_bg_dim = self._make_slider(0, 80, 0)
        self.lbl_bg_zoom, self.lbl_bg_dim = QLabel(), QLabel()
        for label, slider, value in (
            ("Phóng nền", self.sld_bg_zoom, self.lbl_bg_zoom),
            ("Làm tối", self.sld_bg_dim, self.lbl_bg_dim),
        ):
            slider.setAccessibleName(label)
            adjustments.addWidget(QLabel(label))
            adjustments.addWidget(self._wrap_slider(slider, value), 1)
        reset_style = QPushButton("↺")
        reset_style.setFixedWidth(28)
        reset_style.setStyleSheet("padding: 1px; font-size: 16px;")
        reset_style.setToolTip("Đặt lại độ phóng và độ tối của nền")
        reset_style.setAccessibleName(reset_style.toolTip())
        reset_style.clicked.connect(self._reset_bg_adjustments)
        adjustments.addWidget(reset_style)
        sg.addLayout(adjustments)
        fl.addRow(self.bg_style_box)

        fit_row = QHBoxLayout()
        fit_row.setSpacing(4)
        for f_lbl, f_mode in (
            ("🖼️ Mẫu 3:4 CapCut", "capcut_34"),
            ("⛶ Tràn đều (0 méo)", "cover_uniform"),
            ("🔲 Vừa ngang 100%", "fit_width"),
        ):
            fb = QPushButton(f_lbl)
            fb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            fb.setStyleSheet("padding:3px 1px; font-size:11px;")
            fb.clicked.connect(lambda _=False, m=f_mode: self._apply_quick_fit_preset(m))
            fit_row.addWidget(fb, 1)
        fl.addRow("Khớp nhanh:", fit_row)

        self.chk_uniform = QCheckBox("Khóa tỷ lệ ngang / dọc")
        self.chk_uniform.setToolTip("Giữ tỷ lệ hiện tại khi kéo cạnh hoặc thanh trượt. Giữ Shift khi kéo để chỉnh tự do.")
        self.chk_uniform.toggled.connect(self._toggle_uniform)
        transform_row = QHBoxLayout()
        transform_row.addWidget(self.chk_uniform, 1)
        self.btn_rotate = QPushButton("↻ 90°")
        self.btn_rotate.setToolTip("Xoay video 90° theo chiều kim đồng hồ trước khi cắt")
        self.btn_rotate.clicked.connect(self._rotate_video)
        transform_row.addWidget(self.btn_rotate)
        fl.addRow(transform_row)
        self.sld_sx = self._make_slider(40, 400, 100)
        self.lbl_sx = QLabel("100%")
        fl.addRow("Giãn Ngang:", self._wrap_slider(self.sld_sx, self.lbl_sx))

        self.sld_sy = self._make_slider(40, 400, 100)
        self.lbl_sy = QLabel("100%")
        fl.addRow("Giãn Dọc:", self._wrap_slider(self.sld_sy, self.lbl_sy))

        self.sld_ox = self._make_slider(-150, 150, 0)
        self.lbl_ox = QLabel("0%")
        fl.addRow("Dịch ngang:", self._wrap_slider(self.sld_ox, self.lbl_ox))

        self.sld_oy = self._make_slider(-150, 150, 0)
        self.lbl_oy = QLabel("0%")
        fl.addRow("Dịch dọc:", self._wrap_slider(self.sld_oy, self.lbl_oy))

        self.lbl_crop_info = QLabel("Trái 0% • Phải 0% • Trên 0% • Dưới 0%")
        self.lbl_crop_info.setStyleSheet("color:#FBBF24; font-size:11px; background:transparent;")
        self.lbl_crop_info.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        fl.addRow("Cắt viền:", self.lbl_crop_info)
        crop_row = QHBoxLayout()
        self.crop_aspect = QComboBox()
        self.crop_aspect.addItems(list(ASPECT_RATIO_MAP))
        crop_row.addWidget(self.crop_aspect)
        crop_apply = QPushButton("Cắt giữa")
        crop_apply.setToolTip("Cắt phần video đã co giãn theo tỷ lệ đã chọn. Có thể kéo cạnh để chỉnh tiếp.")
        crop_apply.clicked.connect(lambda: self._crop_center(self.crop_aspect.currentText()))
        crop_clear = QPushButton("Bỏ cắt")
        crop_clear.clicked.connect(lambda: self._crop_center(None))
        crop_row.addWidget(crop_apply)
        crop_row.addWidget(crop_clear)
        fl.addRow("Crop nhanh:", crop_row)

        self.sld_rad = self._make_slider(0, 48, 0)
        self.lbl_rad = QLabel("0px")
        fl.addRow("Bo góc:", self._wrap_slider(self.sld_rad, self.lbl_rad))
        ctrl.addWidget(gb_frame)
        ctrl.addStretch()
        scroll_frame.setWidget(frame_host)
        self.ctrl_tabs.addTab(scroll_frame, "📐 Khung · Nền")

        # --- TAB 2: Tiêu Đề & Hộp Part (Chuẩn AutoTT — Kéo thả trực tiếp) ---
        scroll_tp = QScrollArea()
        scroll_tp.setWidgetResizable(True)
        scroll_tp.setFrameShape(QFrame.Shape.NoFrame)
        scroll_tp.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tp_host = QWidget()
        tp_lay = QVBoxLayout(tp_host)
        tp_lay.setContentsMargins(8, 8, 8, 8)
        tp_lay.setSpacing(10)

        gb_head = QGroupBox("🏷️ Hộp Tiêu Đề (Kéo trực tiếp trên khung)")
        hl = QFormLayout(gb_head)
        hl.setContentsMargins(10, 14, 10, 10)
        hl.setHorizontalSpacing(10)
        hl.setVerticalSpacing(8)
        hl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.chk_part_head = QCheckBox("Hiển thị hộp tiêu đề trên khung")
        self.chk_part_head.toggled.connect(self._on_controls_changed)
        hl.addRow(self.chk_part_head)

        self.cmb_head_style = _fit_combo(QComboBox())
        self.cmb_head_style.addItem("🟦 Hộp vuông chuẩn AutoTT (sharp_sync)", "sharp_sync")
        self.cmb_head_style.addItem("🟥 Hộp bo góc màu tùy chọn (AutoTT)", "rounded_custom")
        self.cmb_head_style.addItem("⚪ Hộp trắng bo tròn (CapCut chuẩn)", "white_pill")
        self.cmb_head_style.addItem("⚫ Hộp tối viền sáng", "dark_pill")
        self.cmb_head_style.addItem("✨ Chữ đổ bóng không nền", "shadow_text")
        self.cmb_head_style.currentIndexChanged.connect(self._on_controls_changed)
        hl.addRow("Kiểu hộp:", self.cmb_head_style)

        hbg_row = QHBoxLayout()
        hbg_row.setSpacing(4)
        self.btn_head_bg = QPushButton("Nền Tiêu đề")
        self.btn_head_bg.setStyleSheet("padding:4px 8px; font-size:11.5px;")
        self.btn_head_bg.clicked.connect(lambda: self._pick_color("part_header_bg_color"))
        hbg_row.addWidget(self.btn_head_bg, 1)
        self._head_bg_buttons = [self.btn_head_bg]
        for hx in ("#056ED9", "#FF2D55", "#000000", "#FFFFFF", "#FACC15"):
            sw = QPushButton()
            sw.setFixedSize(20, 20)
            sw.setStyleSheet(f"background:{hx}; border:1px solid #64748B; border-radius:4px;")
            sw.clicked.connect(lambda _=False, h=hx: self._set_part_color("part_header_bg_color", h))
            hbg_row.addWidget(sw)
            self._head_bg_buttons.append(sw)
        hl.addRow("Màu nền:", hbg_row)

        hfg_row = QHBoxLayout()
        hfg_row.setSpacing(4)
        self.btn_head_fg = QPushButton("Chữ Tiêu đề")
        self.btn_head_fg.setStyleSheet("padding:4px 8px; font-size:11.5px;")
        self.btn_head_fg.clicked.connect(lambda: self._pick_color("part_header_text_color"))
        hfg_row.addWidget(self.btn_head_fg, 1)
        for hx in ("#FFFFFF", "#000000", "#FACC15", "#38BDF8", "#34D399"):
            sw = QPushButton()
            sw.setFixedSize(20, 20)
            sw.setStyleSheet(f"background:{hx}; border:1px solid #64748B; border-radius:4px;")
            sw.clicked.connect(lambda _=False, h=hx: self._set_part_color("part_header_text_color", h))
            hfg_row.addWidget(sw)
        hl.addRow("Màu chữ:", hfg_row)

        self.spn_head_size = _clean_spn(QSpinBox())
        self.spn_head_size.setRange(20, 120)
        self.spn_head_size.valueChanged.connect(self._on_controls_changed)
        hl.addRow("Cỡ chữ:", self.spn_head_size)
        self.chk_title_bold = QCheckBox("In đậm tiêu đề")
        self.chk_title_bold.setStyleSheet("font-weight: bold;")
        self.chk_title_bold.toggled.connect(self._toggle_title_bold)
        hl.addRow(self.chk_title_bold)

        self.sld_head_y = self._make_slider(4, 88, 12)
        self.lbl_head_y = QLabel("12%")
        hl.addRow("Vị trí Y:", self._wrap_slider(self.sld_head_y, self.lbl_head_y))
        tp_lay.addWidget(gb_head)

        # Hộp Part chuẩn AutoTT (Part 1, Part 2... kéo thả độc lập!)
        gb_part = QGroupBox("🔢 Hộp Part")
        self.gb_part = gb_part
        pl = QFormLayout(gb_part)
        pl.setContentsMargins(10, 14, 10, 10)
        pl.setHorizontalSpacing(10)
        pl.setVerticalSpacing(8)
        pl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.chk_part_badge = QCheckBox("Hiển thị nhãn Part (Part 1, Part 2...)")
        self.chk_part_badge.toggled.connect(self._on_controls_changed)
        pl.addRow(self.chk_part_badge)

        self.part_pos_box = QWidget()
        ppos_l = QVBoxLayout(self.part_pos_box)
        ppos_l.setContentsMargins(0, 0, 0, 0)
        ppos_l.setSpacing(4)
        self.part_pos_group = QButtonGroup(self)
        self.part_pos_group.setExclusive(True)
        self.rad_part_combined = QRadioButton("1. Cùng tiêu đề (Title + Part)")
        self.rad_part_below = QRadioButton("2. Bên dưới (như hiện tại)")
        self.part_pos_group.addButton(self.rad_part_combined, 0)
        self.part_pos_group.addButton(self.rad_part_below, 1)
        self.rad_part_below.setChecked(True)
        self.rad_part_combined.toggled.connect(self._on_controls_changed)
        self.rad_part_below.toggled.connect(self._on_controls_changed)
        ppos_l.addWidget(self.rad_part_combined)
        ppos_l.addWidget(self.rad_part_below)
        pl.addRow(self.part_pos_box)

        self.edt_part_fmt = QLineEdit()
        self.edt_part_fmt.setPlaceholderText("VD: Part, #, Phần, part, Tập")
        self.edt_part_fmt.setToolTip("Tool tự thêm số thứ tự. Nhập # để hiện #1, #2 hoặc Part để hiện Part 1, Part 2.")
        self.edt_part_fmt.textChanged.connect(self._on_controls_changed)
        pl.addRow("Chữ nhãn:", self.edt_part_fmt)

        # Các điều khiển chỉ dùng khi Part nằm ở hộp riêng bên dưới
        self.part_below_box = QWidget()
        pb_l = QFormLayout(self.part_below_box)
        pb_l.setContentsMargins(0, 0, 0, 0)
        pb_l.setHorizontalSpacing(10)
        pb_l.setVerticalSpacing(8)
        pb_l.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        pbg_row = QHBoxLayout()
        pbg_row.setSpacing(4)
        self.btn_part_bg = QPushButton("Nền Part")
        self.btn_part_bg.setStyleSheet("padding:4px 8px; font-size:11.5px;")
        self.btn_part_bg.clicked.connect(lambda: self._pick_color("part_badge_bg_color"))
        pbg_row.addWidget(self.btn_part_bg, 1)
        for hx in ("#056ED9", "#FF2D55", "#000000", "#FFFFFF", "#FACC15"):
            sw = QPushButton()
            sw.setFixedSize(20, 20)
            sw.setStyleSheet(f"background:{hx}; border:1px solid #64748B; border-radius:4px;")
            sw.clicked.connect(lambda _=False, h=hx: self._set_part_color("part_badge_bg_color", h))
            pbg_row.addWidget(sw)
        pb_l.addRow("Màu nền:", pbg_row)

        pfg_row = QHBoxLayout()
        pfg_row.setSpacing(4)
        self.btn_part_fg = QPushButton("Chữ Part")
        self.btn_part_fg.setStyleSheet("padding:4px 8px; font-size:11.5px;")
        self.btn_part_fg.clicked.connect(lambda: self._pick_color("part_badge_text_color"))
        pfg_row.addWidget(self.btn_part_fg, 1)
        for hx in ("#FFFFFF", "#000000", "#FACC15", "#38BDF8", "#34D399"):
            sw = QPushButton()
            sw.setFixedSize(20, 20)
            sw.setStyleSheet(f"background:{hx}; border:1px solid #64748B; border-radius:4px;")
            sw.clicked.connect(lambda _=False, h=hx: self._set_part_color("part_badge_text_color", h))
            pfg_row.addWidget(sw)
        pb_l.addRow("Màu chữ:", pfg_row)

        self.spn_part_size = _clean_spn(QSpinBox())
        self.spn_part_size.setRange(24, 110)
        self.spn_part_size.valueChanged.connect(self._on_controls_changed)
        pb_l.addRow("Cỡ chữ Part:", self.spn_part_size)

        self.sld_part_y = self._make_slider(5, 94, 85)
        self.lbl_part_y = QLabel("85%")
        pb_l.addRow("Vị trí Y Part:", self._wrap_slider(self.sld_part_y, self.lbl_part_y))

        pl.addRow(self.part_below_box)
        tp_lay.addWidget(gb_part)
        tp_lay.addStretch()
        scroll_tp.setWidget(tp_host)
        self.ctrl_tabs.addTab(scroll_tp, "🏷️ Tiêu Đề · Part")

        # --- TAB 3: Sub Nhảy Karaoke ---
        scroll_sub = QScrollArea()
        scroll_sub.setWidgetResizable(True)
        scroll_sub.setFrameShape(QFrame.Shape.NoFrame)
        scroll_sub.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sub_host = QWidget()
        sub_lay = QVBoxLayout(sub_host)
        sub_lay.setContentsMargins(8, 8, 8, 8)
        sub_lay.setSpacing(10)

        gb_sub_templates = QGroupBox("Mẫu phụ đề CapCut")
        template_layout = QVBoxLayout(gb_sub_templates)
        template_layout.setContentsMargins(10, 14, 10, 10)
        template_layout.setSpacing(8)
        self.chk_sub = QCheckBox("Bật phụ đề gốc")
        self.chk_sub.setToolTip(SOURCE_SUBTITLE_TIP)
        self.chk_sub.toggled.connect(self._on_controls_changed)
        template_layout.addWidget(self.chk_sub)

        self.cmb_sub_style = _fit_combo(QComboBox())
        self.cmb_sub_style.setAccessibleName("Chọn mẫu phụ đề")
        self.cmb_sub_style.setMinimumHeight(34)
        self.cmb_sub_style.setMaxVisibleItems(12)
        self.cmb_sub_style.addItem("Tùy chỉnh · Karaoke của tool", "")
        for style in capcut_text_styles.list_styles():
            self.cmb_sub_style.addItem(style["label"], style["id"])
        self.cmb_sub_style.currentIndexChanged.connect(self._on_controls_changed)
        template_layout.addWidget(self.cmb_sub_style)

        template_actions = QHBoxLayout()
        template_actions.setSpacing(6)
        self.btn_choose_sub_template = QPushButton("Chọn mẫu phụ đề ▾")
        self.btn_choose_sub_template.setMinimumHeight(34)
        self.btn_choose_sub_template.setToolTip("Mở danh sách mẫu. Chọn mẫu để xem chuyển động ngay trên khung preview.")
        self.btn_choose_sub_template.clicked.connect(self.cmb_sub_style.showPopup)
        template_actions.addWidget(self.btn_choose_sub_template, 1)
        self.btn_scan_sub_templates = QPushButton("↻ Quét mẫu")
        self.btn_scan_sub_templates.setToolTip("Quét toàn bộ mẫu phụ đề đã tải trong CapCut. Đối chiếu ID, dữ liệu nguồn và tài nguyên thư viện.")
        self.btn_scan_sub_templates.clicked.connect(self._scan_sub_templates)
        template_actions.addWidget(self.btn_scan_sub_templates)
        template_layout.addLayout(template_actions)
        sub_lay.addWidget(gb_sub_templates)

        gb_sub = QGroupBox("🎤 Tùy chỉnh phụ đề")
        sl = QFormLayout(gb_sub)
        sl.setContentsMargins(10, 14, 10, 10)
        sl.setHorizontalSpacing(10)
        sl.setVerticalSpacing(8)
        sl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.cmb_sub_animation = _fit_combo(QComboBox())
        self.cmb_sub_animation.addItem("Karaoke của tool", "")
        for animation in capcut_text_animations.list_animations():
            self.cmb_sub_animation.addItem(animation["label"], animation["id"])
        self.cmb_sub_animation.addItem("Theo mẫu phụ đề đã chọn", "__scene__")
        self.cmb_sub_animation.model().item(self.cmb_sub_animation.count() - 1).setEnabled(False)
        self.cmb_sub_animation.setToolTip("Chọn chuyển động đã nhập từ animation phụ đề CapCut.")
        self.cmb_sub_animation.currentIndexChanged.connect(self._on_controls_changed)
        sl.addRow("Chuyển động:", self.cmb_sub_animation)
        self.lbl_sub_template_info = QLabel()
        self.lbl_sub_template_info.setWordWrap(True)
        self.lbl_sub_template_info.setStyleSheet("color:#FBBF24; font-size:11px;")
        sl.addRow(self.lbl_sub_template_info)

        self.cmb_font = _fit_combo(QComboBox())
        for f_name in ("Arial Black", "Impact", "Segoe UI Black", "Tahoma", "Montserrat", "Verdana"):
            self.cmb_font.addItem(f_name, f_name)
        for style in capcut_text_styles.list_styles():
            family = style.get("font_family")
            if family and self.cmb_font.findData(family) < 0:
                self.cmb_font.addItem(family, family)
        self.cmb_font.currentIndexChanged.connect(self._on_controls_changed)
        sl.addRow("Font chữ:", self.cmb_font)

        self.spn_sub_size = _clean_spn(QSpinBox())
        self.spn_sub_size.setRange(24, 160)
        self.spn_sub_size.valueChanged.connect(self._on_controls_changed)
        sl.addRow("Cỡ chữ Sub:", self.spn_sub_size)

        self.spn_wpl = _clean_spn(QSpinBox())
        self.spn_wpl.setRange(1, 4)
        self.spn_wpl.valueChanged.connect(self._on_controls_changed)
        sl.addRow("Từ / nhịp:", self.spn_wpl)

        col_row = QHBoxLayout()
        col_row.setSpacing(4)
        self.btn_sub_text_col = QPushButton("Chữ")
        self.btn_sub_text_col.setStyleSheet("padding:4px 6px; font-size:11.5px;")
        self.btn_sub_text_col.clicked.connect(lambda: self._pick_color("sub_text_color"))
        self.btn_sub_act_col = QPushButton("Từ nhảy")
        self.btn_sub_act_col.setStyleSheet("padding:4px 6px; font-size:11.5px;")
        self.btn_sub_act_col.clicked.connect(lambda: self._pick_color("sub_active_color"))
        self.btn_sub_out_col = QPushButton("Viền")
        self.btn_sub_out_col.setStyleSheet("padding:4px 6px; font-size:11.5px;")
        self.btn_sub_out_col.clicked.connect(lambda: self._pick_color("sub_outline_color"))
        col_row.addWidget(self.btn_sub_text_col, 1)
        col_row.addWidget(self.btn_sub_act_col, 1)
        col_row.addWidget(self.btn_sub_out_col, 1)
        sl.addRow("Màu sắc:", col_row)

        quick_act = QHBoxLayout()
        quick_act.setSpacing(4)
        self._sub_quick_buttons = []
        for lbl, hx in (("Vàng", "#FFE600"), ("Xanh", "#22C55E"), ("Đỏ", "#FF3B30"), ("Cyan", "#00E5FF")):
            qb = QPushButton(lbl)
            qb.setMinimumWidth(0)
            qb.setStyleSheet(f"background:{hx}; color:#0F172A; font-weight:700; padding:3px 4px; border-radius:4px; font-size:11px;")
            qb.clicked.connect(lambda _=False, h=hx: self._set_active_color(h))
            quick_act.addWidget(qb, 1)
            self._sub_quick_buttons.append(qb)
        sl.addRow("Màu nhanh:", quick_act)

        self.spn_outline = _clean_spn(QSpinBox())
        self.spn_outline.setRange(0, 24)
        self.spn_outline.valueChanged.connect(self._on_controls_changed)
        sl.addRow("Độ dày viền:", self.spn_outline)

        self.sld_sub_y = self._make_slider(15, 92, 76)
        self.lbl_sub_y = QLabel("76%")
        sl.addRow("Vị trí Y:", self._wrap_slider(self.sld_sub_y, self.lbl_sub_y))

        self.sld_pop = self._make_slider(100, 140, 118)
        self.lbl_pop = QLabel("118%")
        sl.addRow("Độ nảy:", self._wrap_slider(self.sld_pop, self.lbl_pop))

        self.chk_shadow = QCheckBox("Đổ bóng chữ nổi bật")
        self.chk_shadow.toggled.connect(self._on_controls_changed)
        sl.addRow(self.chk_shadow)
        sub_lay.addWidget(gb_sub)
        sub_lay.addStretch()
        scroll_sub.setWidget(sub_host)
        self._sub_tab = self.ctrl_tabs.addTab(scroll_sub, "🎤 Sub Nhảy")

        # --- TAB 2: Chỉnh Màu HDR & HSL 8 Màu Giống CapCut ---
        scroll_hdr = QScrollArea()
        scroll_hdr.setWidgetResizable(True)
        scroll_hdr.setFrameShape(QFrame.Shape.NoFrame)
        scroll_hdr.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        hdr_host = QWidget()
        hlay = QVBoxLayout(hdr_host)
        hlay.setContentsMargins(6, 6, 6, 6)
        hlay.setSpacing(8)

        # Group A: Quick Presets
        gb_presets = QGroupBox("✨ Bộ Lọc HDR Nhanh")
        pv = QVBoxLayout(gb_presets)
        pv.setContentsMargins(8, 12, 8, 8)
        pv.setSpacing(6)
        top_hdr = QHBoxLayout()
        self.chk_color_enabled = QCheckBox("Bật chỉnh màu HDR")
        self.chk_color_enabled.toggled.connect(self._on_controls_changed)
        btn_reset_hdr = QPushButton("↺ Màu gốc")
        btn_reset_hdr.setStyleSheet("padding:4px 8px; font-size:11.5px;")
        btn_reset_hdr.clicked.connect(lambda: self._apply_color_preset("none"))
        top_hdr.addWidget(self.chk_color_enabled, 1)
        top_hdr.addWidget(btn_reset_hdr)
        pv.addLayout(top_hdr)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(5)
        self._preset_btns: dict[str, QPushButton] = {}
        for idx, (pkey, pdata) in enumerate(COLOR_PRESETS.items()):
            pb = QPushButton(pdata["label"])
            pb.setCheckable(True)
            pb.setMinimumWidth(0)
            pb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pb.setStyleSheet("padding:4px 6px; font-size:11.5px;")
            pb.clicked.connect(lambda _=False, k=pkey: self._apply_color_preset(k))
            preset_grid.addWidget(pb, idx // 2, idx % 2)
            self._preset_btns[pkey] = pb
        pv.addLayout(preset_grid)
        hlay.addWidget(gb_presets)

        # Group A2: Bộ Lọc CapCut PC Gốc (LUT 64³ trích trực tiếp từ CapCut cache)
        gb_cc_filter = QGroupBox("🎞️ Bộ Lọc CapCut PC Gốc (LUT)")
        ccv = QVBoxLayout(gb_cc_filter)
        ccv.setContentsMargins(8, 12, 8, 8)
        ccv.setSpacing(6)
        cc_row = QHBoxLayout()
        cc_row.setSpacing(5)
        self.cmb_capcut_filter = _fit_combo(QComboBox())
        self.cmb_capcut_filter.currentIndexChanged.connect(self._on_controls_changed)
        btn_reload_cc = QPushButton("↻ Quét CapCut")
        btn_reload_cc.setStyleSheet("padding:4px 6px; font-size:11px;")
        btn_reload_cc.clicked.connect(lambda: self._reload_capcut_filters(refresh=True))
        cc_row.addWidget(self.cmb_capcut_filter, 1)
        cc_row.addWidget(btn_reload_cc)
        ccv.addLayout(cc_row)
        cc_form = QFormLayout()
        cc_form.setSpacing(6)
        self.sld_capcut_filter = self._make_slider(0, 100, 100)
        self.lbl_capcut_filter = QLabel("100%")
        cc_form.addRow("Cường độ lọc (%):", self._wrap_slider(self.sld_capcut_filter, self.lbl_capcut_filter))
        ccv.addLayout(cc_form)
        self.lbl_cc_filter_hint = QLabel("Kéo cường độ 0–100%. Mức đã chọn được lưu trong cấu hình kênh và áp dụng khi xuất video.")
        self.lbl_cc_filter_hint.setWordWrap(True)
        self.lbl_cc_filter_hint.setStyleSheet("color:#94A3B8; font-size:10.5px; background:transparent;")
        ccv.addWidget(self.lbl_cc_filter_hint)
        hlay.addWidget(gb_cc_filter)

        # Group B: EXACT CapCut 8-Color HSL Picker (4x2 Grid — Zero Horizontal Overflow!)
        gb_hsl = QGroupBox("🎨 HSL 8 Kênh Màu")
        hsl_v = QVBoxLayout(gb_hsl)
        hsl_v.setContentsMargins(8, 12, 8, 8)
        hsl_v.setSpacing(6)

        dot_grid = QGridLayout()
        dot_grid.setSpacing(5)
        self._hsl_btns: dict[str, QPushButton] = {}
        for idx, ch in enumerate(HSL_CHANNELS):
            k = ch["key"]
            b = QPushButton(ch["label"])
            b.setCheckable(True)
            b.setMinimumWidth(0)
            b.setMinimumHeight(28)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _=False, ck=k: self._select_hsl_channel(ck))
            dot_grid.addWidget(b, idx // 4, idx % 4)
            self._hsl_btns[k] = b
        hsl_v.addLayout(dot_grid)

        hsl_form = QFormLayout()
        hsl_form.setSpacing(6)
        self.sld_hsl_h = self._make_slider(-100, 100, 0)
        self.lbl_hsl_h = QLabel("0")
        hsl_form.addRow("Sắc độ:", self._wrap_slider(self.sld_hsl_h, self.lbl_hsl_h))

        self.sld_hsl_s = self._make_slider(-100, 100, 0)
        self.lbl_hsl_s = QLabel("0")
        hsl_form.addRow("Bão hòa:", self._wrap_slider(self.sld_hsl_s, self.lbl_hsl_s))

        self.sld_hsl_l = self._make_slider(-100, 100, 0)
        self.lbl_hsl_l = QLabel("0")
        hsl_form.addRow("Độ sáng:", self._wrap_slider(self.sld_hsl_l, self.lbl_hsl_l))
        hsl_v.addLayout(hsl_form)

        hsl_btns_row = QHBoxLayout()
        btn_rst_ch = QPushButton("↺ Reset màu đang chọn")
        btn_rst_ch.clicked.connect(self._reset_current_hsl_channel)
        btn_rst_all_hsl = QPushButton("↺ Reset cả 8 màu HSL")
        btn_rst_all_hsl.clicked.connect(self._reset_all_hsl)
        hsl_btns_row.addWidget(btn_rst_ch)
        hsl_btns_row.addWidget(btn_rst_all_hsl)
        hsl_v.addLayout(hsl_btns_row)
        hlay.addWidget(gb_hsl)

        # Group C: Light & HDR
        gb_light = QGroupBox("☀️ HDR & Ánh Sáng (CapCut Adjust)")
        lf = QFormLayout(gb_light)
        lf.setSpacing(7)
        self.sld_hdr = self._make_slider(0, 100, 0)
        self.lbl_hdr = QLabel("0")
        lf.addRow("✨ Tăng cường HDR:", self._wrap_slider(self.sld_hdr, self.lbl_hdr))

        self.sld_bright = self._make_slider(-50, 50, 0)
        self.lbl_bright = QLabel("0")
        lf.addRow("Độ sáng (Brightness):", self._wrap_slider(self.sld_bright, self.lbl_bright))

        self.sld_contrast = self._make_slider(-50, 50, 0)
        self.lbl_contrast = QLabel("0")
        lf.addRow("Tương phản (Contrast):", self._wrap_slider(self.sld_contrast, self.lbl_contrast))

        self.sld_high = self._make_slider(-50, 50, 0)
        self.lbl_high = QLabel("0")
        lf.addRow("Vùng sáng (Highlights):", self._wrap_slider(self.sld_high, self.lbl_high))

        self.sld_shad = self._make_slider(-50, 50, 0)
        self.lbl_shad = QLabel("0")
        lf.addRow("Vùng tối (Shadows):", self._wrap_slider(self.sld_shad, self.lbl_shad))
        hlay.addWidget(gb_light)

        # Group D: Global Color & Effects
        gb_color = QGroupBox("🌡️ Màu Tổng Thể & Chi Tiết")
        cf = QFormLayout(gb_color)
        cf.setSpacing(7)
        self.sld_sat = self._make_slider(-50, 50, 0)
        self.lbl_sat = QLabel("0")
        cf.addRow("Độ bão hòa (Saturation):", self._wrap_slider(self.sld_sat, self.lbl_sat))

        self.sld_vib = self._make_slider(-50, 50, 0)
        self.lbl_vib = QLabel("0")
        cf.addRow("Độ rực rỡ (Vibrance):", self._wrap_slider(self.sld_vib, self.lbl_vib))

        self.sld_temp = self._make_slider(-50, 50, 0)
        self.lbl_temp = QLabel("0")
        cf.addRow("Nhiệt độ (Lạnh ↔ Ấm):", self._wrap_slider(self.sld_temp, self.lbl_temp))

        self.sld_tint = self._make_slider(-50, 50, 0)
        self.lbl_tint = QLabel("0")
        cf.addRow("Sắc thái (Xanh ↔ Hồng):", self._wrap_slider(self.sld_tint, self.lbl_tint))

        self.sld_sharp = self._make_slider(0, 100, 0)
        self.lbl_sharp = QLabel("0")
        cf.addRow("Làm nét (Sharpen):", self._wrap_slider(self.sld_sharp, self.lbl_sharp))

        self.sld_vig = self._make_slider(0, 100, 0)
        self.lbl_vig = QLabel("0")
        cf.addRow("Viền tối (Vignette):", self._wrap_slider(self.sld_vig, self.lbl_vig))
        hlay.addWidget(gb_color)
        hlay.addStretch()
        scroll_hdr.setWidget(hdr_host)
        self.ctrl_tabs.addTab(scroll_hdr, "✨ Màu HDR")

        right_col.addWidget(self.ctrl_tabs, 1)

        if self._show_save_button:
            btn_save = QPushButton("💾 Lưu Template Khung Hình, Màu HDR & Sub Nhảy")
            btn_save.setStyleSheet(
                "background:#2563EB; color:#FFFFFF; font-weight:700; padding:10px 16px; border-radius:8px; font-size:13px;"
            )
            btn_save.clicked.connect(self._emit_save)
            right_col.addWidget(btn_save)
        root.addLayout(right_col, 5)

    def _make_slider(self, lo: int, hi: int, val: int) -> QSlider:
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        s.valueChanged.connect(self._on_controls_changed)
        return s

    @staticmethod
    def _wrap_slider(sld: QSlider, lbl: QLabel) -> QWidget:
        w = QWidget()
        w.setStyleSheet("background: transparent;")
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(6)
        l.addWidget(sld, 1)
        lbl.setFixedWidth(36)
        lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        l.addWidget(lbl)
        return w

    def _refresh_hsl_dot_styles(self) -> None:
        hsl = _ensure_hsl_dict(self.cfg)
        for ch in HSL_CHANNELS:
            k = ch["key"]
            btn = self._hsl_btns[k]
            vals = hsl.get(k, {"h": 0, "s": 0, "l": 0})
            modified = any(int(vals.get(x, 0)) != 0 for x in ("h", "s", "l"))
            selected = (k == self._active_hsl_key)
            btn.setChecked(selected)
            btn.setText(f"{ch['label']}•" if modified else ch["label"])
            border = "2.5px solid #FFFFFF" if selected else "1px solid #334155"
            btn.setStyleSheet(
                f"background:{ch['hex']}; color:#0F172A; font-weight:800; font-size:11px;"
                f"border:{border}; border-radius:14px; padding:2px 4px;"
            )

    def _select_hsl_channel(self, channel_key: str) -> None:
        self._active_hsl_key = channel_key
        hsl = _ensure_hsl_dict(self.cfg)
        vals = hsl.get(channel_key, {"h": 0, "s": 0, "l": 0})
        self._syncing = True
        try:
            self.sld_hsl_h.setValue(int(vals.get("h", 0)))
            self.sld_hsl_s.setValue(int(vals.get("s", 0)))
            self.sld_hsl_l.setValue(int(vals.get("l", 0)))
            self.lbl_hsl_h.setText(f"{int(vals.get('h', 0)):+d}" if vals.get("h", 0) else "0")
            self.lbl_hsl_s.setText(f"{int(vals.get('s', 0)):+d}" if vals.get("s", 0) else "0")
            self.lbl_hsl_l.setText(f"{int(vals.get('l', 0)):+d}" if vals.get("l", 0) else "0")
            self._refresh_hsl_dot_styles()
        finally:
            self._syncing = False

    def _reset_current_hsl_channel(self) -> None:
        hsl = _ensure_hsl_dict(self.cfg)
        hsl[self._active_hsl_key] = {"h": 0, "s": 0, "l": 0}
        self._select_hsl_channel(self._active_hsl_key)
        self.canvas.set_config(self.cfg)

    def _reset_all_hsl(self) -> None:
        self.cfg["hsl"] = default_hsl_map()
        self._select_hsl_channel(self._active_hsl_key)
        self.canvas.set_config(self.cfg)

    def _toggle_play(self) -> None:
        playing = self.canvas.toggle_play()
        self.btn_play.setText("⏸ Dừng" if playing else "▶ Phát")

    def _on_video_progress(self, cur: int, total: int) -> None:
        self.sld_seek.blockSignals(True)
        if total > 0:
            self.sld_seek.setEnabled(True)
            self.sld_seek.setRange(0, max(1, total - 1))
            self.sld_seek.setValue(min(cur, max(1, total - 1)))
        else:
            self.sld_seek.setEnabled(False)
            self.sld_seek.setValue(0)
        self.sld_seek.blockSignals(False)

    def _on_seek_moved(self, val: int) -> None:
        self.canvas.seek_frame(val)

    def _load_builtin_clip(self) -> None:
        self.canvas.load_builtin_grading_clip()
        self.btn_play.setText("⏸ Dừng" if self.canvas.is_playing() else "▶ Phát")

    def _pick_sample_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn clip hoặc ảnh mẫu để chỉnh khung & màu HDR",
            "",
            "Video & Images (*.mp4 *.mov *.mkv *.avi *.webm *.jpg *.jpeg *.png *.webp)",
        )
        if path:
            self.canvas.load_sample_media(path, autoplay=True)
            self.btn_play.setText("⏸ Dừng" if self.canvas.is_playing() else "▶ Phát")

    def _apply_color_preset(self, preset_key: str) -> None:
        pdata = COLOR_PRESETS.get(preset_key)
        if not pdata:
            return
        self.cfg["color_preset"] = preset_key
        self.cfg["color_enabled"] = True
        self.cfg.update(copy.deepcopy(pdata["values"]))
        if preset_key == "none":
            # "Màu gốc" = trả toàn bộ về nguyên bản (bỏ cả bộ lọc CapCut đang chọn)
            self.cfg["capcut_filter"] = ""
            self.cfg["capcut_filter_intensity"] = 100
        _ensure_hsl_dict(self.cfg)
        self._sync_ui_from_cfg()

    def _reload_capcut_filters(self, refresh: bool = False) -> None:
        """Nạp danh sách bộ lọc CapCut PC trích được từ cache CapCut vào combobox."""
        try:
            from core import capcut_lut_filters
            if refresh:
                capcut_lut_filters.bundle_all_filters(refresh=True)
            filters = capcut_lut_filters.list_capcut_filters()
        except Exception:
            filters = []
        cur = str(self.cfg.get("capcut_filter") or "").strip()
        prev_sync = self._syncing
        self._syncing = True
        try:
            self.cmb_capcut_filter.clear()
            self.cmb_capcut_filter.addItem("— Không dùng bộ lọc CapCut —", "")
            for f in filters:
                self.cmb_capcut_filter.addItem(f"🎞️ {f['label']}", f["id"])
            idx = self.cmb_capcut_filter.findData(cur)
            if idx < 0 and cur:
                self.cmb_capcut_filter.addItem(f"⚠️ {cur} (không có trong cache CapCut)", cur)
                idx = self.cmb_capcut_filter.count() - 1
            self.cmb_capcut_filter.setCurrentIndex(max(0, idx))
            self.lbl_cc_filter_hint.setText(
                f"Đã nạp {len(filters)} LUT. Kéo cường độ 0–100%, lưu theo cấu hình kênh và áp dụng khi xuất video."
            )
        finally:
            self._syncing = prev_sync

    def _scan_sub_templates(self) -> None:
        if getattr(self, "_caption_import_worker", None) is not None:
            return
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        worker = _CaptionImportWorker(app)
        self._caption_import_worker = worker
        workers = getattr(app, "_caption_import_workers", [])
        app._caption_import_workers = workers
        workers.append(worker)
        worker.resultReady.connect(self._on_sub_templates_imported)
        worker.finished.connect(lambda: workers.remove(worker))
        worker.finished.connect(worker.deleteLater)
        app.aboutToQuit.connect(worker.wait)
        self.btn_scan_sub_templates.setEnabled(False)
        self.btn_scan_sub_templates.setText("Đang quét tài nguyên CapCut…")
        worker.start()

    def _on_sub_templates_imported(self, result: dict[str, Any]) -> None:
        self._caption_import_worker = None
        self.btn_scan_sub_templates.setEnabled(True)
        self.btn_scan_sub_templates.setText("↻ Quét mẫu")
        if result.get("error"):
            QMessageBox.warning(self, "Quét phụ đề CapCut", result["error"])
            return
        previous_sync = self._syncing
        self._syncing = True
        try:
            key = self.cfg.get("sub_capcut_style", "")
            self.cmb_sub_style.clear()
            self.cmb_sub_style.addItem("Tùy chỉnh · Karaoke của tool", "")
            for record in capcut_text_styles.list_styles():
                self.cmb_sub_style.addItem(record["label"], record["id"])
                family = record.get("font_family")
                if family and self.cmb_font.findData(family) < 0:
                    self.cmb_font.addItem(family, family)
            self.cmb_sub_style.setCurrentIndex(max(0, self.cmb_sub_style.findData(key)))
            _register_capcut_fonts()
        finally:
            self._syncing = previous_sync
        # Force a fresh scene when the selected preset's source was updated.
        self.canvas._caption_scene_signature = None
        self.canvas.update()
        rows = result.get("results", [])
        counts = {status: sum(row["status"] == status for row in rows) for status in
                  ("imported", "updated", "skipped", "pending_validation", "needs_attention")}
        summary = (f"Tìm thấy {len(rows)} mẫu đã tải. Thêm {counts['imported']}, cập nhật {counts['updated']}, "
                   f"đã có {counts['skipped']}, chờ kiểm tra video {counts['pending_validation']}.")
        failures = [f"{row['id']} — {row['reason']}" for row in rows if row["status"] == "needs_attention"]
        if failures:
            summary += "\n\nCần xử lý thêm\n" + "\n".join(failures)
        QMessageBox.information(self, "Quét phụ đề CapCut", summary)

    def set_account_label(self, name: str) -> None:
        self._account_label = name
        parts = "Khung · HDR · Sub" if self.ctrl_tabs.isTabVisible(self._sub_tab) else "Khung · HDR"
        self.lbl_header.setText(f"🎬 {parts} — {name or 'Mẫu chung'}")

    def set_subtitles_available(self, available: bool) -> None:
        self.ctrl_tabs.setTabEnabled(self._sub_tab, available)
        self.ctrl_tabs.setTabVisible(self._sub_tab, available)
        if not available:
            self.chk_sub.setChecked(False)
        self.set_account_label(self._account_label)

    def load_config(self, cfg: dict[str, Any], account_label: str = "") -> None:
        self.cfg = copy.deepcopy(DEFAULT_FRAME_SUB_CONFIG)
        if isinstance(cfg, dict):
            self.cfg.update(copy.deepcopy(cfg))
        _ensure_hsl_dict(self.cfg)
        if not self.ctrl_tabs.isTabVisible(self._sub_tab):
            self.cfg["sub_enabled"] = False
        if account_label:
            self.set_account_label(account_label)
        self._sync_ui_from_cfg()

    def get_config(self) -> dict[str, Any]:
        return copy.deepcopy(self.cfg)

    def _sync_ui_from_cfg(self) -> None:
        self._syncing = True
        try:
            ar = str(self.cfg.get("aspect_ratio") or "9:16")
            # Luôn đồng bộ canvas_width/height theo ASPECT_RATIO_MAP (config cũ 3:4 lưu 1080x1440 sẽ tự lên 1440x1920)
            _cw_ar, _ch_ar = ASPECT_RATIO_MAP.get(ar, (1080, 1920))
            self.cfg["canvas_width"] = _cw_ar
            self.cfg["canvas_height"] = _ch_ar
            for k, b in self._ar_btns.items():
                b.setChecked(k == ar)
            bg_i = self.cmb_bg.findData(self.cfg.get("bg_mode", "blur"))
            if bg_i >= 0:
                self.cmb_bg.setCurrentIndex(bg_i)
            self.sld_blur.setValue(int(self.cfg.get("bg_blur_strength", 24)))
            cur_st, zoom, dim = style_settings(self.cfg)
            self.sld_bg_zoom.setValue(zoom)
            self.sld_bg_dim.setValue(dim)
            self._select_bg_tile(cur_st)
            frame_key = str(self.cfg.get("frame_overlay") or "")
            if self.cmb_frame_overlay.findData(frame_key) < 0:
                self.cmb_frame_overlay.addItem(f"Thiếu khung · {canvas_library.asset_label(frame_key)}", frame_key)
            self.cmb_frame_overlay.setCurrentIndex(self.cmb_frame_overlay.findData(frame_key))
            z = _round_cfg_int(self.cfg.get("video_zoom_pct", 100), 100)
            self.sld_sx.setValue(_round_cfg_int(self.cfg.get("video_scale_x_pct", z), 100))
            self.sld_sy.setValue(_round_cfg_int(self.cfg.get("video_scale_y_pct", z), 100))
            self.sld_ox.setValue(_round_cfg_int(self.cfg.get("video_offset_x_pct", 0), 0))
            self.sld_oy.setValue(_round_cfg_int(self.cfg.get("video_offset_y_pct", 0), 0))
            self.sld_rad.setValue(int(self.cfg.get("video_corner_radius", 0)))
            self._update_crop_label()

            pl_mode = str(self.cfg.get("part_layout_mode") or "combined").strip().lower()
            _is_comb = pl_mode == "combined"
            self.rad_part_combined.setChecked(_is_comb)
            self.rad_part_below.setChecked(not _is_comb)
            self.chk_uniform.setChecked(bool(self.cfg.get("uniform_scale_locked", False)))
            self.chk_title_bold.setChecked(bool(self.cfg.get("part_header_bold", False)))
            self.chk_part_head.setChecked(bool(self.cfg.get("show_part_header", True)))
            hs_i = self.cmb_head_style.findData(self.cfg.get("part_header_style", "white_pill"))
            if hs_i >= 0:
                self.cmb_head_style.setCurrentIndex(hs_i)
            self.spn_head_size.setValue(int(self.cfg.get("part_header_font_size", 44)))
            self.sld_head_y.setValue(_round_cfg_int(self.cfg.get("part_header_y_pct", 12), 12))
            self.chk_part_badge.setChecked(bool(self.cfg.get("show_part_badge", True)))
            self.edt_part_fmt.setText(str(self.cfg.get("part_badge_fmt") or "Part "))
            self.spn_part_size.setValue(int(self.cfg.get("part_badge_font_size", 52)))
            self.sld_part_y.setValue(_round_cfg_int(self.cfg.get("part_badge_y_pct", 85), 85))
            self.chk_sub.setChecked(bool(self.cfg.get("sub_enabled", True)))
            sub_style = str(self.cfg.get("sub_capcut_style") or "")
            if sub_style and self.cmb_sub_style.findData(sub_style) < 0:
                self.cmb_sub_style.addItem(f"Mẫu đã lưu · {sub_style}", sub_style)
            self.cmb_sub_style.setCurrentIndex(max(0, self.cmb_sub_style.findData(sub_style)))
            sub_animation = str(self.cfg.get("sub_capcut_animation") or "")
            scene = capcut_text_styles.scene_style(self.cfg)
            if scene:
                sub_animation = "__scene__"
            if sub_animation and self.cmb_sub_animation.findData(sub_animation) < 0:
                self.cmb_sub_animation.addItem(f"Animation đã lưu · {sub_animation}", sub_animation)
            self.cmb_sub_animation.setCurrentIndex(max(0, self.cmb_sub_animation.findData(sub_animation)))
            fi = self.cmb_font.findData(self.cfg.get("sub_font", "Arial Black"))
            if fi >= 0:
                self.cmb_font.setCurrentIndex(fi)
            self.spn_sub_size.setValue(int(self.cfg.get("sub_font_size", 58)))
            adaptive = bool(scene and scene["caption_scene"]["motion"].get("adaptive_pages"))
            self.spn_wpl.setRange(0 if adaptive else 1, 24 if scene else 4)
            self.spn_wpl.setSpecialValueText("Theo mẫu" if adaptive else "")
            self.spn_wpl.setValue(int(self.cfg.get("sub_words_per_line", 2)))
            self.spn_outline.setValue(int(self.cfg.get("sub_outline_width", 4)))
            self.sld_sub_y.setValue(_round_cfg_int(self.cfg.get("sub_y_pct", 76), 76))
            self.sld_pop.setValue(int(self.cfg.get("sub_pop_scale_pct", 118)))
            self.chk_shadow.setChecked(bool(self.cfg.get("sub_shadow", True)))

            # Bộ lọc CapCut PC gốc (LUT trích từ cache CapCut)
            cc_id = str(self.cfg.get("capcut_filter") or "").strip()
            cc_idx = self.cmb_capcut_filter.findData(cc_id)
            if cc_idx < 0:
                self._reload_capcut_filters(refresh=False)
                cc_idx = self.cmb_capcut_filter.findData(cc_id)
            self.cmb_capcut_filter.setCurrentIndex(cc_idx if cc_idx >= 0 else 0)
            cc_inten = self.cfg.get("capcut_filter_intensity", 100)
            self.sld_capcut_filter.setValue(int(100 if cc_inten is None else cc_inten))

            # HDR & 8-Color HSL controls
            self.chk_color_enabled.setChecked(bool(self.cfg.get("color_enabled", True)))
            cur_preset = str(self.cfg.get("color_preset") or "none")
            for pk, pb in self._preset_btns.items():
                pb.setChecked(pk == cur_preset)
            self.sld_hdr.setValue(int(self.cfg.get("hdr_strength", 0)))
            self.sld_bright.setValue(int(self.cfg.get("cg_brightness", 0)))
            self.sld_contrast.setValue(int(self.cfg.get("cg_contrast", 0)))
            self.sld_high.setValue(int(self.cfg.get("cg_highlights", 0)))
            self.sld_shad.setValue(int(self.cfg.get("cg_shadows", 0)))
            self.sld_sat.setValue(int(self.cfg.get("cg_saturation", 0)))
            self.sld_vib.setValue(int(self.cfg.get("cg_vibrance", 0)))
            self.sld_temp.setValue(int(self.cfg.get("cg_temp", 0)))
            self.sld_tint.setValue(int(self.cfg.get("cg_tint", 0)))
            self.sld_sharp.setValue(int(self.cfg.get("cg_sharpen", 0)))
            self.sld_vig.setValue(int(self.cfg.get("cg_vignette", 0)))

            hsl = _ensure_hsl_dict(self.cfg)
            ch_v = hsl.get(self._active_hsl_key, {"h": 0, "s": 0, "l": 0})
            self.sld_hsl_h.setValue(int(ch_v.get("h", 0)))
            self.sld_hsl_s.setValue(int(ch_v.get("s", 0)))
            self.sld_hsl_l.setValue(int(ch_v.get("l", 0)))

            self._refresh_hsl_dot_styles()
            self._refresh_color_buttons()
        finally:
            self._syncing = False
        # Refresh display labels without writing normalized widget values back to the channel.
        self._refresh_control_labels()

    def _update_crop_label(self) -> None:
        cl = _safe_float(self.cfg.get("crop_left_pct", 0))
        cr = _safe_float(self.cfg.get("crop_right_pct", 0))
        ct = _safe_float(self.cfg.get("crop_top_pct", 0))
        cb = _safe_float(self.cfg.get("crop_bottom_pct", 0))

        def _f(x: float) -> str:
            return f"{int(round(x))}" if abs(x - round(x)) < 0.049 else f"{x:.1f}"

        self.lbl_crop_info.setText(f"Trái {_f(cl)}% • Phải {_f(cr)}% • Trên {_f(ct)}% • Dưới {_f(cb)}%")

    def _refresh_color_buttons(self) -> None:
        title_background, title_foreground = title_header_colors(self.cfg)
        header_colors = {
            "part_header_bg_color": title_background,
            "part_header_text_color": title_foreground,
        }
        for key, btn in (
            ("bg_color", self.btn_bg_color),
            ("part_header_bg_color", self.btn_head_bg),
            ("part_header_text_color", self.btn_head_fg),
            ("part_badge_bg_color", self.btn_part_bg),
            ("part_badge_text_color", self.btn_part_fg),
            ("sub_text_color", self.btn_sub_text_col),
            ("sub_active_color", self.btn_sub_act_col),
            ("sub_outline_color", self.btn_sub_out_col),
        ):
            hx = header_colors.get(key) or str(self.cfg.get(key) or "#FFFFFF")
            btn.setStyleSheet(f"border: 2px solid {hx}; padding: 4px 8px; border-radius: 5px;")
        background_enabled = str(self.cfg.get("part_header_style") or "white_pill").strip().lower() != "shadow_text"
        background_tooltip = (
            "Chọn màu nền tiêu đề." if background_enabled
            else "Chọn kiểu hộp có nền để đổi màu nền tiêu đề."
        )
        for button in self._head_bg_buttons:
            button.setEnabled(background_enabled)
            button.setToolTip(background_tooltip)

    def _toggle_title_bold(self, enabled: bool) -> None:
        if not self._syncing:
            self.cfg["part_header_bold"] = enabled
            self.canvas.set_config(self.cfg)
            self.configChanged.emit(self.get_config())

    def _rotate_video(self) -> None:
        self.cfg["video_quarter_turns"] = (int(self.cfg.get("video_quarter_turns") or 0) + 1) % 4
        self.canvas.set_config(self.cfg)
        self.configChanged.emit(self.get_config())

    def _toggle_uniform(self, enabled: bool) -> None:
        self.canvas.uniform_scale = enabled
        if not self._syncing:
            self.cfg["uniform_scale_locked"] = enabled
            self.configChanged.emit(self.get_config())

    def _crop_center(self, aspect: str | None) -> None:
        x = y = 0.0
        if aspect:
            rect = self.canvas._video_rect(self.canvas._canvas_rect())
            w, h = ASPECT_RATIO_MAP[aspect]
            factor = rect.width() * h / (rect.height() * w)
            x, y = max(0., 50 * (1 - 1 / factor)), max(0., 50 * (1 - factor))
            if max(x, y) > 45:
                self.lbl_crop_info.setText("Vượt giới hạn cắt 45% mỗi cạnh. Hãy chỉnh tỷ lệ video.")
                return
        self._on_canvas_crop_dragged(x, x, y, y)
        self.canvas.set_config(self.cfg)
        self.configChanged.emit(self.get_config())

    def _apply_quick_fit_preset(self, mode: str) -> None:
        if mode == "capcut_34":
            # Mẫu khung chỉ thay đổi hình học và nền của video.
            self._set_aspect_ratio("3:4")
            self.cfg.update({
                "video_zoom_pct": 116.0,
                "video_scale_x_pct": 116.0,
                "video_scale_y_pct": 171.0,
                "video_offset_x_pct": 0.0,
                "video_offset_y_pct": 0.0,
                "bg_mode": "blur",
                "bg_blur_strength": 68,
            })
            self._sync_ui_from_cfg()
            return
        rect = self.canvas._canvas_rect()
        bw, bh = self.canvas._base_video_size(rect)
        cl, cr, ct, cb = self.canvas._get_crops()
        width = bw * (1 - (cl + cr) / 100)
        height = bh * (1 - (ct + cb) / 100)
        scale = rect.width() / width
        if mode == "cover_uniform":
            scale = max(scale, rect.height() / height)
        pct = max(40., min(400., scale * 100))
        self._on_canvas_scale_dragged(pct, pct)
        self._on_canvas_pos_dragged(pct * bw * (cr - cl) / (200 * rect.width()),
                                    pct * bh * (cb - ct) / (200 * rect.height()))
        self.canvas.set_config(self.cfg)
        self.configChanged.emit(self.get_config())

    def _set_aspect_ratio(self, ratio: str) -> None:
        w, h = ASPECT_RATIO_MAP.get(ratio, (1080, 1920))
        self.cfg["aspect_ratio"] = ratio
        self.cfg["canvas_width"] = w
        self.cfg["canvas_height"] = h
        for k, b in self._ar_btns.items():
            b.setChecked(k == ratio)
        self.canvas.set_config(self.cfg)

    def _set_active_color(self, hex_col: str) -> None:
        self.cfg["sub_active_color"] = hex_col
        self._refresh_color_buttons()
        self.canvas.set_config(self.cfg)

    def _set_part_color(self, key: str, hex_col: str) -> None:
        if key in ("part_header_bg_color", "part_header_text_color"):
            background, foreground = title_header_colors(self.cfg)
            self.cfg["part_header_bg_color"] = background
            self.cfg["part_header_text_color"] = foreground
            self.cfg["part_header_custom_colors"] = True
        self.cfg[key] = hex_col.upper()
        self._refresh_color_buttons()
        self.canvas.set_config(self.cfg)
        self.configChanged.emit(self.get_config())

    def _pick_color(self, key: str) -> None:
        background, foreground = title_header_colors(self.cfg)
        header_colors = {
            "part_header_bg_color": background,
            "part_header_text_color": foreground,
        }
        cur = QColor(header_colors.get(key) or str(self.cfg.get(key) or "#FFFFFF"))
        chosen = QColorDialog.getColor(cur, self, "Chọn màu")
        if chosen.isValid():
            self._set_part_color(key, chosen.name())

    def _set_bg_color_quick(self, hx: str) -> None:
        self.cfg["bg_color"] = hx.upper()
        ci = self.cmb_bg.findData("color")
        if ci >= 0 and self.cmb_bg.currentIndex() != ci:
            self.cmb_bg.setCurrentIndex(ci)
        self._refresh_color_buttons()
        self.canvas.set_config(self.cfg)

    def _select_bg_tile(self, key: str) -> None:
        tile = self.bg_gallery.tiles.get(key)
        if tile is None:
            self._add_library_items([key])
            tile = self.bg_gallery.tiles[key]
        if self.cmb_bg_category.currentData() not in ("", tile.category):
            self.cmb_bg_category.setCurrentIndex(0)
        tile.setChecked(True)
        label = tile.accessibleName()
        if canvas_library.is_background(key) and not (canvas_library.LIBRARY_DIR / key).is_file():
            label = f"Thiếu ảnh · {label}"
        self.lbl_bg_style.setText(label)
        self.lbl_bg_style.setToolTip(label)

    def _add_library_items(self, keys: list[str]) -> None:
        group = canvas_library.BACKGROUND_GROUP
        for key in keys:
            label = canvas_library.asset_label(key)
            if canvas_library.is_background(key):
                if self.cmb_bg_category.findData(group) < 0:
                    self.cmb_bg_category.insertItem(1, group, group)
                if key not in self.bg_gallery.tiles:
                    self.bg_gallery.add_style({"key": key, "label": label, "category": group})
                elif not self.bg_gallery.tiles[key].isEnabled():
                    tile = self.bg_gallery.tiles[key]
                    tile.setEnabled(True)
                    tile.thumbnail = None
                    tile.setToolTip(label)
            else:
                index = self.cmb_frame_overlay.findData(key)
                if index < 0:
                    self.cmb_frame_overlay.addItem(label, key)
                else:
                    self.cmb_frame_overlay.setItemText(index, label)
        self.cmb_bg.setItemText(self.cmb_bg.findData("style"), f"Hoa văn ({len(self.bg_gallery.tiles)} mẫu)")
        self.bg_gallery.filter_category(self.cmb_bg_category.currentData())

    def _import_art(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Thêm ảnh nền hoặc khung trong suốt", "", "Ảnh (*.jpg *.jpeg *.png *.webp)"
        )
        if not paths:
            return
        imported, errors = [], []
        for path in paths:
            try:
                imported.append(canvas_library.import_image(path))
            except (OSError, ValueError) as exc:
                errors.append(f"{Path(path).name} — {exc}")
        if imported:
            self.canvas._frame_key = None
            self.canvas._gpu_static_bg_key = ""
            self._add_library_items(imported)
            background = next((k for k in imported if canvas_library.is_background(k)), None)
            overlay = next((k for k in imported if not canvas_library.is_background(k)), None)
            if background:
                self.cmb_bg_category.setCurrentIndex(self.cmb_bg_category.findData(canvas_library.BACKGROUND_GROUP))
                self._set_bg_style(background)
            if overlay:
                self.cmb_frame_overlay.setCurrentIndex(self.cmb_frame_overlay.findData(overlay))
        if errors:
            QMessageBox.warning(self, "Ảnh chưa thêm được", "\n".join(errors))

    def _set_bg_style(self, style_key: str) -> None:
        self.cfg["bg_style"] = style_key
        self._select_bg_tile(style_key)
        if self.cmb_bg.currentData() != "style":
            self.cmb_bg.setCurrentIndex(self.cmb_bg.findData("style"))
        else:
            self.canvas.set_config(self.cfg)
            self.configChanged.emit(self.get_config())

    def _reset_bg_adjustments(self) -> None:
        self.sld_bg_zoom.setValue(100)
        self.sld_bg_dim.setValue(0)

    def _pick_bg_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh nền tùy chọn (Canvas Background)", "", "Images (*.jpg *.jpeg *.png *.webp)"
        )
        if path:
            self.cfg["bg_image_path"] = path
            ii = self.cmb_bg.findData("image")
            if ii >= 0 and self.cmb_bg.currentIndex() != ii:
                self.cmb_bg.setCurrentIndex(ii)
            self.canvas.set_config(self.cfg)

    def _reset_transform(self) -> None:
        self.cfg.pop("video_quarter_turns", None)
        self.cfg.update(video_scale_x_pct=100, video_scale_y_pct=100, video_zoom_pct=100,
                        video_offset_x_pct=0, video_offset_y_pct=0, video_corner_radius=0,
                        crop_left_pct=0, crop_right_pct=0, crop_top_pct=0, crop_bottom_pct=0)
        self._sync_ui_from_cfg()

    def _on_canvas_pos_dragged(self, ox: float, oy: float) -> None:
        self.sld_ox.blockSignals(True)
        self.sld_oy.blockSignals(True)
        self.sld_ox.setValue(_round_cfg_int(ox, 0))
        self.sld_oy.setValue(_round_cfg_int(oy, 0))
        self.lbl_ox.setText(_fmt_pct_val(ox))
        self.lbl_oy.setText(_fmt_pct_val(oy))
        self.sld_ox.blockSignals(False)
        self.sld_oy.blockSignals(False)
        self.cfg["video_offset_x_pct"] = ox
        self.cfg["video_offset_y_pct"] = oy

    def _on_canvas_scale_dragged(self, sx: float, sy: float) -> None:
        self.sld_sx.blockSignals(True)
        self.sld_sy.blockSignals(True)
        self.sld_sx.setValue(_round_cfg_int(sx, 100))
        self.sld_sy.setValue(_round_cfg_int(sy, 100))
        self.lbl_sx.setText(_fmt_pct_val(sx))
        self.lbl_sy.setText(_fmt_pct_val(sy))
        self.sld_sx.blockSignals(False)
        self.sld_sy.blockSignals(False)
        self.cfg["video_scale_x_pct"] = sx
        self.cfg["video_scale_y_pct"] = sy
        self.cfg["video_zoom_pct"] = sx

    def _on_canvas_crop_dragged(self, cl: float, cr: float, ct: float, cb: float) -> None:
        self.cfg["crop_left_pct"] = cl
        self.cfg["crop_right_pct"] = cr
        self.cfg["crop_top_pct"] = ct
        self.cfg["crop_bottom_pct"] = cb
        self._update_crop_label()

    def _on_canvas_title_dragged(self, ty: float) -> None:
        self.sld_head_y.blockSignals(True)
        self.sld_head_y.setValue(_round_cfg_int(ty, 12))
        self.lbl_head_y.setText(_fmt_pct_val(ty))
        self.sld_head_y.blockSignals(False)
        self.cfg["part_header_y_pct"] = ty

    def _on_canvas_part_dragged(self, py: float) -> None:
        self.sld_part_y.blockSignals(True)
        self.sld_part_y.setValue(_round_cfg_int(py, 85))
        self.lbl_part_y.setText(_fmt_pct_val(py))
        self.sld_part_y.blockSignals(False)
        self.cfg["part_badge_y_pct"] = py

    def _on_canvas_sub_dragged(self, sy: float) -> None:
        self.sld_sub_y.blockSignals(True)
        self.sld_sub_y.setValue(_round_cfg_int(sy, 76))
        self.lbl_sub_y.setText(_fmt_pct_val(sy))
        self.sld_sub_y.blockSignals(False)
        self.cfg["sub_y_pct"] = sy

    def _on_controls_changed(self) -> None:
        if self._syncing:
            return
        sender = self.sender()
        if sender in (self.sld_sx, self.sld_sy):
            sx, sy = self.canvas._get_scales()
            if self.chk_uniform.isChecked():
                factor = sender.value() / (sx if sender is self.sld_sx else sy)
                factor = min(400 / max(sx, sy), max(40 / min(sx, sy), factor))
                sx, sy = sx * factor, sy * factor
            elif sender is self.sld_sx:
                sx = sender.value()
            else:
                sy = sender.value()
            self._on_canvas_scale_dragged(sx, sy)
            self.canvas.set_config(self.cfg)
            self.configChanged.emit(self.get_config())
            return
        if sender in (self.sld_ox, self.sld_oy):
            ox = self.sld_ox.value() if sender is self.sld_ox else self.cfg.get("video_offset_x_pct", 0)
            oy = self.sld_oy.value() if sender is self.sld_oy else self.cfg.get("video_offset_y_pct", 0)
            self._on_canvas_pos_dragged(ox, oy)
            self.canvas.set_config(self.cfg)
            self.configChanged.emit(self.get_config())
            return
        elif sender is self.cmb_bg:
            self.cfg["bg_mode"] = str(self.cmb_bg.currentData() or "blur")
        elif sender is self.cmb_frame_overlay:
            self.cfg["frame_overlay"] = self.cmb_frame_overlay.currentData() or ""
        elif sender is self.sld_blur:
            self.cfg["bg_blur_strength"] = int(self.sld_blur.value())
        elif sender is self.sld_bg_zoom:
            self.cfg["bg_style_zoom_pct"] = self.sld_bg_zoom.value()
        elif sender is self.sld_bg_dim:
            self.cfg["bg_style_dim_pct"] = self.sld_bg_dim.value()
        elif sender is self.sld_rad:
            self.cfg["video_corner_radius"] = int(self.sld_rad.value())
        elif sender is self.chk_part_head:
            self.cfg["show_part_header"] = bool(self.chk_part_head.isChecked())
        elif sender is self.cmb_head_style:
            self.cfg["part_header_style"] = str(self.cmb_head_style.currentData() or "white_pill")
            self._refresh_color_buttons()
        elif sender is self.spn_head_size:
            self.cfg["part_header_font_size"] = int(self.spn_head_size.value())
        elif sender is self.sld_head_y:
            self.cfg["part_header_y_pct"] = sender.value()
        elif sender is self.chk_part_badge:
            self.cfg["show_part_badge"] = bool(self.chk_part_badge.isChecked())
        elif sender is self.edt_part_fmt:
            self.cfg["part_badge_fmt"] = self.edt_part_fmt.text()
        elif sender is self.spn_part_size:
            self.cfg["part_badge_font_size"] = int(self.spn_part_size.value())
        elif sender is self.sld_part_y:
            self.cfg["part_badge_y_pct"] = sender.value()
        elif sender is self.chk_sub:
            self.cfg["sub_enabled"] = bool(self.chk_sub.isChecked())
        elif sender is self.cmb_sub_style:
            key = str(self.cmb_sub_style.currentData() or "")
            if key and capcut_text_styles.get_style(key) is not None:
                capcut_text_styles.apply_style(self.cfg, key)
                self._sync_ui_from_cfg()
                return
            self.cfg["sub_capcut_style"] = key
        elif sender is self.cmb_sub_animation:
            key = str(self.cmb_sub_animation.currentData() or "")
            if key and capcut_text_animations.get_animation(key) is not None:
                capcut_text_animations.apply_animation(self.cfg, key)
                self._sync_ui_from_cfg()
                return
            self.cfg["sub_capcut_animation"] = key
        elif sender is self.cmb_font:
            self.cfg["sub_font"] = str(self.cmb_font.currentData() or "Arial Black")
        elif sender is self.spn_sub_size:
            self.cfg["sub_font_size"] = int(self.spn_sub_size.value())
        elif sender is self.spn_wpl:
            self.cfg["sub_words_per_line"] = int(self.spn_wpl.value())
        elif sender is self.spn_outline:
            self.cfg["sub_outline_width"] = int(self.spn_outline.value())
        elif sender is self.sld_sub_y:
            self.cfg["sub_y_pct"] = sender.value()
        elif sender is self.sld_pop:
            self.cfg["sub_pop_scale_pct"] = int(self.sld_pop.value())
        elif sender is self.chk_shadow:
            self.cfg["sub_shadow"] = bool(self.chk_shadow.isChecked())
        elif sender is self.chk_color_enabled:
            self.cfg["color_enabled"] = bool(self.chk_color_enabled.isChecked())
        elif sender is self.sld_hdr:
            self.cfg["hdr_strength"] = int(self.sld_hdr.value())
        elif sender is self.sld_bright:
            self.cfg["cg_brightness"] = int(self.sld_bright.value())
        elif sender is self.sld_contrast:
            self.cfg["cg_contrast"] = int(self.sld_contrast.value())
        elif sender is self.sld_high:
            self.cfg["cg_highlights"] = int(self.sld_high.value())
        elif sender is self.sld_shad:
            self.cfg["cg_shadows"] = int(self.sld_shad.value())
        elif sender is self.sld_sat:
            self.cfg["cg_saturation"] = int(self.sld_sat.value())
        elif sender is self.sld_vib:
            self.cfg["cg_vibrance"] = int(self.sld_vib.value())
        elif sender is self.sld_temp:
            self.cfg["cg_temp"] = int(self.sld_temp.value())
        elif sender is self.sld_tint:
            self.cfg["cg_tint"] = int(self.sld_tint.value())
        elif sender is self.sld_sharp:
            self.cfg["cg_sharpen"] = int(self.sld_sharp.value())
        elif sender is self.sld_vig:
            self.cfg["cg_vignette"] = int(self.sld_vig.value())
        elif sender is self.cmb_capcut_filter:
            self.cfg["capcut_filter"] = str(self.cmb_capcut_filter.currentData() or "")
        elif sender is self.sld_capcut_filter:
            self.cfg["capcut_filter_intensity"] = int(self.sld_capcut_filter.value())
        elif sender in (self.rad_part_combined, self.rad_part_below):
            if not sender.isChecked():
                return
            self.cfg["part_layout_mode"] = "combined" if sender is self.rad_part_combined else "separate"
        elif sender in (self.sld_hsl_h, self.sld_hsl_s, self.sld_hsl_l):
            key = {self.sld_hsl_h: "h", self.sld_hsl_s: "s", self.sld_hsl_l: "l"}[sender]
            self.cfg["hsl"][self._active_hsl_key][key] = sender.value()
        self._refresh_control_labels()

    def _refresh_control_labels(self) -> None:
        self.lbl_blur.setText(str(self.cfg["bg_blur_strength"]))
        bm = self.cfg["bg_mode"]
        self._frame_form.setRowVisible(self.cmb_frame_overlay, self.cmb_frame_overlay.count() > 1)
        self._frame_form.setRowVisible(self.bg_blur_box, bm == "blur")
        self._frame_form.setRowVisible(self.bg_color_swatches, bm == "color")
        self._frame_form.setRowVisible(self.bg_style_box, bm == "style")
        self.lbl_bg_zoom.setText(f"{self.sld_bg_zoom.value()}%")
        self.lbl_bg_dim.setText(f"{self.sld_bg_dim.value()}%")
        self.btn_bg_color.setVisible(bm == "color")
        self.btn_bg_img.setVisible(bm == "image")
        _combined_layout = self.cfg["part_layout_mode"] == "combined"
        _show_part = bool(self.chk_part_badge.isChecked())
        if self.part_pos_box.isEnabled() != _show_part:
            self.part_pos_box.setEnabled(_show_part)
        # Ẩn bớt điều khiển không dùng: khi Part đi cùng tiêu đề hoặc khi tắt nhãn Part
        _below_hidden = _combined_layout or not _show_part
        if self.part_below_box.isHidden() != _below_hidden:
            self.part_below_box.setHidden(_below_hidden)
        self.lbl_capcut_filter.setText(f"{self.cfg['capcut_filter_intensity']}%")

        hsl = _ensure_hsl_dict(self.cfg)
        hh, hs, hl = int(self.sld_hsl_h.value()), int(self.sld_hsl_s.value()), int(self.sld_hsl_l.value())
        _hsl_sig = (
            self._active_hsl_key,
            tuple((ch["key"], any(int((hsl.get(ch["key"]) or {}).get(x, 0)) != 0 for x in ("h", "s", "l"))) for ch in HSL_CHANNELS),
        )
        if _hsl_sig != getattr(self, "_hsl_dot_sig", None):
            self._hsl_dot_sig = _hsl_sig
            self._refresh_hsl_dot_styles()

        self.lbl_sx.setText(_fmt_pct_val(self.cfg['video_scale_x_pct']))
        self.lbl_sy.setText(_fmt_pct_val(self.cfg['video_scale_y_pct']))
        self.lbl_ox.setText(_fmt_pct_val(self.cfg['video_offset_x_pct']))
        self.lbl_oy.setText(_fmt_pct_val(self.cfg['video_offset_y_pct']))
        self.lbl_rad.setText(f"{self.cfg['video_corner_radius']}px")
        self.lbl_head_y.setText(_fmt_pct_val(self.cfg['part_header_y_pct']))
        self.lbl_part_y.setText(_fmt_pct_val(self.cfg['part_badge_y_pct']))
        self.lbl_sub_y.setText(_fmt_pct_val(self.cfg['sub_y_pct']))
        self.lbl_pop.setText(f"{self.cfg['sub_pop_scale_pct']}%")
        self.cmb_sub_style.setToolTip(self.cmb_sub_style.currentText())
        animation = capcut_text_animations.get_animation(str(self.cfg.get("sub_capcut_animation") or ""))
        scene = capcut_text_styles.scene_style(self.cfg)
        motion = scene["caption_scene"]["motion"] if scene else {}
        self.spn_wpl.setEnabled(not (motion.get("adaptive_pages") or motion.get("words_per_page") or (animation and animation.get("words_per_page"))))
        self.spn_wpl.setToolTip(
            f"{motion['words_per_page']} từ mỗi trang, tối đa {motion.get('max_lines', 1)} dòng theo mẫu."
            if motion.get("words_per_page") else "Số từ mỗi nhịp phụ đề.")
        self.cmb_sub_animation.setEnabled(scene is None)
        self.sld_pop.setEnabled(scene is None or motion.get("mode") in ("word_elastic", "word_pop"))
        active_color = scene is None or bool(motion.get("active_color"))
        self.btn_sub_act_col.setEnabled(active_color)
        for button in self._sub_quick_buttons:
            button.setEnabled(active_color)
        has_outline = scene is None or bool(scene["style"].get("strokes"))
        self.spn_outline.setEnabled(has_outline)
        self.btn_sub_out_col.setEnabled(has_outline)
        self.lbl_sub_template_info.setText(" \n".join(scene.get("limitations", [])) if scene else "")
        self.lbl_sub_template_info.setVisible(bool(scene and scene.get("limitations")))

        self.lbl_hsl_h.setText(f"{hh:+d}" if hh else "0")
        self.lbl_hsl_s.setText(f"{hs:+d}" if hs else "0")
        self.lbl_hsl_l.setText(f"{hl:+d}" if hl else "0")
        self.lbl_hdr.setText(f"{self.cfg['hdr_strength']}")
        self.lbl_bright.setText(f"{self.cfg['cg_brightness']:+d}" if self.cfg["cg_brightness"] else "0")
        self.lbl_contrast.setText(f"{self.cfg['cg_contrast']:+d}" if self.cfg["cg_contrast"] else "0")
        self.lbl_high.setText(f"{self.cfg['cg_highlights']:+d}" if self.cfg["cg_highlights"] else "0")
        self.lbl_shad.setText(f"{self.cfg['cg_shadows']:+d}" if self.cfg["cg_shadows"] else "0")
        self.lbl_sat.setText(f"{self.cfg['cg_saturation']:+d}" if self.cfg["cg_saturation"] else "0")
        self.lbl_vib.setText(f"{self.cfg['cg_vibrance']:+d}" if self.cfg["cg_vibrance"] else "0")
        self.lbl_temp.setText(f"{self.cfg['cg_temp']:+d}" if self.cfg["cg_temp"] else "0")
        self.lbl_tint.setText(f"{self.cfg['cg_tint']:+d}" if self.cfg["cg_tint"] else "0")
        self.lbl_sharp.setText(f"{self.cfg['cg_sharpen']}")
        self.lbl_vig.setText(f"{self.cfg['cg_vignette']}")

        self.canvas.set_config(self.cfg)
        self.configChanged.emit(self.get_config())

    def _emit_save(self) -> None:
        self.configSaved.emit(self.get_config())


class CapCutFrameSubDialog(QDialog):
    """AutoTT-style standalone Studio Dialog: spacious 9:16 live stage + 4 clean tabs + Cancel/Apply footer."""

    def __init__(self, initial_cfg: dict[str, Any], account_name: str, parent: QWidget | None = None,
                 *, subtitles_available: bool = True):
        super().__init__(parent)
        sub_label = " · Sub Nhảy" if subtitles_available else ""
        self.setWindowTitle(f"👁️ Studio Khung Hình · Tiêu Đề & Part{sub_label} · Màu HDR — {account_name}")
        self.resize(1020, 660)
        self.setMinimumSize(860, 560)
        self.saved_cfg: dict[str, Any] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        self.studio = CapCutFrameSubStudioWidget(
            initial_cfg,
            account_label=account_name,
            parent=self,
            show_save_button=False,
        )
        self.studio.set_subtitles_available(subtitles_available)
        lay.addWidget(self.studio, 1)

        bot = QHBoxLayout()
        bot.setContentsMargins(4, 2, 4, 0)
        bot.setSpacing(8)
        tip = QLabel("👆 Kéo góc hoặc cạnh để co giãn video. Kéo trực tiếp các thành phần trên khung mẫu để đổi vị trí.")
        tip.setWordWrap(True)
        tip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tip.setStyleSheet("color: #34d399; font-size: 11px; font-weight: 600; background: transparent;")
        bot.addWidget(tip, 1)

        btn_cancel = QPushButton("Hủy")
        btn_cancel.setMinimumHeight(30)
        btn_cancel.setMinimumWidth(84)
        btn_cancel.clicked.connect(self.reject)

        btn_apply = QPushButton("💾 Áp Dụng && Đóng")
        btn_apply.setProperty("class", "btn-success")
        btn_apply.setStyleSheet(
            "background-color: #059669; color: #ffffff; border: 1px solid #10b981; "
            "border-radius: 5px; font-weight: 700; font-size: 12px; padding: 5px 18px;"
        )
        btn_apply.setMinimumHeight(30)
        btn_apply.clicked.connect(self._on_apply_clicked)

        bot.addWidget(btn_cancel)
        bot.addWidget(btn_apply)
        lay.addLayout(bot)

    def _stop_timers(self) -> None:
        try:
            if hasattr(self.studio, "canvas"):
                self.studio.canvas._anim_timer.stop()
                self.studio.canvas._video_timer.stop()
                if self.studio.canvas._video_cap is not None:
                    self.studio.canvas._video_cap.release()
                    self.studio.canvas._video_cap = None
        except Exception:
            pass

    def _on_apply_clicked(self) -> None:
        self.saved_cfg = self.studio.get_config()
        self._stop_timers()
        self.accept()

    def reject(self) -> None:
        self._stop_timers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_timers()
        super().closeEvent(event)
