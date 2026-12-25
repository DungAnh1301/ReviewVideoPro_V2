"""Đánh giá mức độ giống CapCut của Studio Khung Hình — ReviewVideo Pro V2.

Bộ chấm điểm tự động (CLI + import được từ code khác), chấm theo 4 nhóm có trọng số:

  1. THAO TÁC KÉO / CHỈNH KHUNG  (40%)
       - Kéo video 1:1 theo con trỏ, mượt dưới 1% (0.01% / bước), không nhảy bậc
       - Hút tâm / mép khung (magnetic snap) + đường gióng + HUD giá trị cạnh con trỏ
       - Scale 4 góc giữ đúng tỷ lệ (chiếu delta chuột lên đường chéo góc), bám con trỏ
       - Scale 4 cạnh theo từng trục, Shift + kéo góc tự do 2 trục
       - Crop mode: kéo cạnh/góc 1:1, làm tối ngoài vùng cắt + lưới 3×3, HUD kích thước pixel
       - Kéo Title / Part badge / Subtitle mượt (số lẻ %)

  2. CHẤT LƯỢNG HÌNH ẢNH PREVIEW GPU  (25%)
       - So khớp ảnh preview GPU (OpenGL shader) với pipeline CPU chuẩn (fallback)
         trên các cấu hình: lọc CapCut "Trời trong xanh", combo HDR+HSL+4K+sharpen+vignette,
         nền style, nền màu, chế độ so sánh GỐC/HDR.
       - Chấm theo MAE ảnh thu nhỏ 1/4 (bền với việc GPU lấy mẫu full-res còn CPU resize 640px).

  3. HIỆU NĂNG GPU  (20%)
       - FPS phát thực tế so với FPS nguồn (mục tiêu 30 fps)
       - % CPU tiêu thụ khi phát preview
       - Thời gian vẽ 1 khung khi kéo (paintGL + đọc framebuffer)
       - Không gọi xử lý màu CPU trong chế độ GPU
       - (Ghi chú) mức giảm lag máy so với CPU

  4. ĐỘ ĐẦY ĐỦ TÍNH NĂNG KIỂU CAPCUT  (15%)
       - Checklist tự kiểm chứng từ kết quả các nhóm trên + kiểm tra renderer.

Cách chạy:
    python -X utf8 -m studios.capcut_compat_eval
    python -X utf8 -m studios.capcut_compat_eval --json ket_qua.json
    python -X utf8 -m studios.capcut_compat_eval --quick

Lưu ý: cần chạy với nền tảng Qt có OpenGL (mặc định trên Windows). Nếu đang đặt
QT_QPA_PLATFORM=offscreen thì GPU preview sẽ fallback CPU và điểm nhóm GPU = 0.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core import capcut_lut_filters
from core.color_grading import default_hsl_map
from core.bkt_db import ASPECT_RATIO_MAP, DEFAULT_FRAME_SUB_CONFIG, BKTDatabase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "bkt_studio.db"
DEFAULT_FRAME_JPG = PROJECT_ROOT / "assets" / "color_grading_sample.jpg"
DEFAULT_FRAME_MP4 = PROJECT_ROOT / "assets" / "color_grading_sample.mp4"

SKY_FILTER_ID = "7661910111266409735"   # Trời trong xanh
SHARP_FILTER_ID = "7426678351957332497"  # 4K (có pass làm nét riêng)

CATEGORY_LABELS = {
    "interaction": "THAO TÁC KÉO / CHỈNH KHUNG",
    "visual": "CHẤT LƯỢNG HÌNH ẢNH PREVIEW GPU",
    "performance": "HIỆU NĂNG GPU",
    "features": "ĐỘ ĐẦY ĐỦ TÍNH NĂNG KIỂU CAPCUT",
}
CATEGORY_WEIGHTS = {
    "interaction": 0.40,
    "visual": 0.25,
    "performance": 0.20,
    "features": 0.15,
}


@dataclass
class ScoreItem:
    group: str
    name: str
    score: float            # 0..100
    measured: str
    weight: float = 1.0
    detail: str = ""


@dataclass
class EvalReport:
    overall: float
    categories: dict[str, float]
    items: list[ScoreItem] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_pct": round(self.overall, 2),
            "categories_pct": {k: round(v, 2) for k, v in self.categories.items()},
            "weights": CATEGORY_WEIGHTS,
            "items": [asdict(it) for it in self.items],
            "metrics": self.metrics,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Helpers chung
# ---------------------------------------------------------------------------
def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(v)))


def _track_score(err_px: float, full_ok_px: float = 0.10, zero_at_px: float = 20.1) -> float:
    """Điểm theo sai số bám con trỏ (px): <= full_ok_px = 100%, giảm tuyến tính tới 0."""
    if err_px <= full_ok_px:
        return 100.0
    return _clamp(100.0 * (1.0 - (err_px - full_ok_px) / max(1e-6, zero_at_px - full_ok_px)))


def _spin(app: Any, ms: float) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < ms / 1000.0:
        app.processEvents()
        time.sleep(0.002)


def _ensure_app() -> Any:
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def _mev(kind: str, x: float, y: float, mods: Any = None) -> Any:
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    if mods is None:
        mods = Qt.KeyboardModifier.NoModifier
    types = {
        "press": QEvent.Type.MouseButtonPress,
        "move": QEvent.Type.MouseMove,
        "release": QEvent.Type.MouseButtonRelease,
    }
    btn = Qt.MouseButton.NoButton if kind == "move" else Qt.MouseButton.LeftButton
    btns = Qt.MouseButton.NoButton if kind == "release" else Qt.MouseButton.LeftButton
    return QMouseEvent(types[kind], QPointF(x, y), QPointF(x, y), btn, btns, mods)


def _grab_bgr(widget: Any) -> np.ndarray:
    """Đọc framebuffer của QOpenGLWidget/QWidget ra ảnh BGR uint8."""
    from PySide6.QtGui import QImage
    img = widget.grabFramebuffer() if hasattr(widget, "grabFramebuffer") else widget.grab().toImage()
    if img.format() != QImage.Format.Format_RGB888:
        img = img.convertToFormat(QImage.Format.Format_RGB888)
    ww, hh = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(hh, img.bytesPerLine())[:, : ww * 3].reshape(hh, ww, 3)
    return cv2.cvtColor(arr.copy(), cv2.COLOR_RGB2BGR)


def _mask_from_rect(shape: tuple[int, int], widget_wh: tuple[int, int], rect: Any, inset_px: float = 2.0) -> np.ndarray:
    sh, sw = shape[:2]
    ww, wh = max(1.0, float(widget_wh[0])), max(1.0, float(widget_wh[1]))
    sx, sy = sw / ww, sh / wh
    m = np.zeros((sh, sw), dtype=bool)
    x0 = max(0, int(math.ceil((rect.left() + inset_px) * sx)))
    x1 = min(sw, int(math.floor((rect.right() - inset_px) * sx)))
    y0 = max(0, int(math.ceil((rect.top() + inset_px) * sy)))
    y1 = min(sh, int(math.floor((rect.bottom() - inset_px) * sy)))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def _ssim_channel(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    k = min(11, min(a.shape[0], a.shape[1]))
    if k % 2 == 0:
        k -= 1
    if k < 3:
        mse = float(np.mean((a - b) ** 2))
        return 1.0 if mse <= 1e-9 else max(0.0, 1.0 - math.sqrt(mse) / 255.0)
    mu1 = cv2.GaussianBlur(a, (k, k), 1.5)
    mu2 = cv2.GaussianBlur(b, (k, k), 1.5)
    s1 = cv2.GaussianBlur(a * a, (k, k), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (k, k), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (k, k), 1.5) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
    return float(np.mean(m))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    if a.ndim == 2:
        return _ssim_channel(a, b)
    return float(np.mean([_ssim_channel(a[..., c], b[..., c]) for c in range(a.shape[2])]))


def _compare_region(gpu_bgr: np.ndarray, cpu_bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return {"mae_quarter": 99.0, "mae_raw": 99.0, "match_pct": 0.0, "ssim": 0.0, "pixels": 0}
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    ga = gpu_bgr[y0:y1, x0:x1]
    cb = cpu_bgr[y0:y1, x0:x1]
    diff = np.abs(ga.astype(np.int16) - cb.astype(np.int16))
    match_pct = float((diff.max(axis=2) <= 12).mean() * 100.0)
    raw_mae = float(diff.mean())
    nh = max(8, ga.shape[0] // 4)
    nw = max(8, ga.shape[1] // 4)
    da = cv2.resize(ga, (nw, nh), interpolation=cv2.INTER_AREA)
    db = cv2.resize(cb, (nw, nh), interpolation=cv2.INTER_AREA)
    mae_q = float(np.abs(da.astype(np.float32) - db.astype(np.float32)).mean())
    ssim_q = _ssim(da, db)
    return {
        "mae_quarter": mae_q,
        "mae_raw": raw_mae,
        "match_pct": match_pct,
        "ssim": ssim_q,
        "pixels": int(mask.sum()),
    }


# ---------------------------------------------------------------------------
# Cấu hình / dữ liệu mẫu
# ---------------------------------------------------------------------------
def _make_base_cfg(reset_geometry: bool = True) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_FRAME_SUB_CONFIG)
    cfg.update({
        "aspect_ratio": "3:4",
        "canvas_width": 1440,
        "canvas_height": 1920,
        "color_enabled": True,
        "color_preset": "none",
        "hdr_strength": 0,
        "bg_mode": "blur",
        "bg_blur_strength": 24,
        "capcut_filter": "",
        "capcut_filter_intensity": 100,
        "show_part_header": True,
        "show_part_badge": True,
        "sub_enabled": True,
    })
    if reset_geometry:
        cfg.update({
            "video_scale_x_pct": 100.0,
            "video_scale_y_pct": 100.0,
            "video_zoom_pct": 100.0,
            "video_offset_x_pct": 0.0,
            "video_offset_y_pct": 0.0,
            "crop_left_pct": 0.0,
            "crop_right_pct": 0.0,
            "crop_top_pct": 0.0,
            "crop_bottom_pct": 0.0,
        })
    return cfg


def _load_chase_cfg_if_any(db_path: Path) -> dict[str, Any] | None:
    try:
        if not db_path.is_file():
            return None
        db = BKTDatabase(str(db_path))
        ch = db.get_channel(1)
        if ch and isinstance(ch.get("config"), dict):
            fs = ch["config"].get("frame_sub")
            if isinstance(fs, dict) and fs:
                cfg = _make_base_cfg(reset_geometry=False)
                cfg.update(copy.deepcopy(fs))
                return cfg
    except Exception:
        pass
    return None


def _find_filters() -> tuple[str | None, str | None]:
    """Chọn id bộ lọc CapCut có sẵn (ưu tiên 'Trời trong xanh' và '4K')."""
    available: set[str] = set()
    try:
        for it in capcut_lut_filters.list_capcut_filters():
            fid = it.get("id") if isinstance(it, dict) else str(it)
            if fid:
                available.add(str(fid))
    except Exception:
        pass
    sky = SKY_FILTER_ID if (not available or SKY_FILTER_ID in available) else (next(iter(available), None))
    sharp = SHARP_FILTER_ID if (not available or SHARP_FILTER_ID in available) else (next(iter(available), None))
    # Xác nhận LUT thực sự nạp được
    def _usable(fid: str | None) -> bool:
        if not fid:
            return False
        try:
            eff, _ = capcut_lut_filters._effective_lut(fid)
            return eff is not None and getattr(eff, "shape", (0,))[0] == 64
        except Exception:
            return False
    if not _usable(sky):
        sky = next((x for x in sorted(available) if _usable(x)), None)
    if not _usable(sharp):
        sharp = sky
    return sky, sharp


def _prepare_sample_frame(tmp_dir: Path) -> Path:
    if DEFAULT_FRAME_JPG.is_file():
        return DEFAULT_FRAME_JPG
    if DEFAULT_FRAME_MP4.is_file():
        cap = cv2.VideoCapture(str(DEFAULT_FRAME_MP4))
        ok, fr = cap.read()
        cap.release()
        if ok and fr is not None:
            p = tmp_dir / "sample_frame.png"
            cv2.imwrite(str(p), fr)
            return p
    # Ảnh test tổng hợp: dải màu + vùng da + bầu trời + độ phân giải 1280×720
    h, w = 720, 1280
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        img[:, x] = (int(40 + 180 * x / w), int(30 + 150 * (1 - x / w)), int(60 + 160 * x / w))
    cv2.rectangle(img, (0, 0), (w, int(h * 0.35)), (230, 150, 70), -1)       # trời xanh (BGR)
    cv2.circle(img, (int(w * 0.35), int(h * 0.55)), 110, (150, 180, 225), -1)  # da
    cv2.rectangle(img, (int(w * 0.6), int(h * 0.4)), (int(w * 0.9), int(h * 0.9)), (30, 160, 40), -1)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    p = tmp_dir / "sample_frame_generated.png"
    cv2.imwrite(str(p), img)
    return p


def _prepare_sample_video(tmp_dir: Path) -> Path | None:
    if DEFAULT_FRAME_MP4.is_file():
        return DEFAULT_FRAME_MP4
    frame_p = _prepare_sample_frame(tmp_dir)
    img = cv2.imread(str(frame_p))
    if img is None:
        return None
    vid_p = tmp_dir / "sample_video_generated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(vid_p), fourcc, 30.0, (img.shape[1], img.shape[0]))
    for i in range(90):
        vw.write(img)
    vw.release()
    return vid_p if vid_p.is_file() else None


# ---------------------------------------------------------------------------
# 1. Đánh giá thao tác kéo / chỉnh khung
# ---------------------------------------------------------------------------
def _eval_interaction(app: Any, frame_path: Path, base_cfg: dict[str, Any]) -> tuple[list[ScoreItem], dict[str, Any]]:
    from PySide6.QtCore import QPointF, Qt
    from studios.capcut_frame_sub_studio import CapCutPreviewCanvas

    items: list[ScoreItem] = []
    m: dict[str, Any] = {}

    cfg = copy.deepcopy(base_cfg)
    w = CapCutPreviewCanvas(cfg)
    w.resize(460, 760)
    w.move(-4000, -4000)
    w.show()
    _spin(app, 260)
    _spin(app, 60)
    w._video_timer.stop()
    w._video_playing = False
    w.load_sample_media(str(frame_path), autoplay=False)
    _spin(app, 220)
    w.repaint()
    app.processEvents()
    gpu_ok = bool(getattr(w, "_gpu_ok", False))
    m["gpu_preview_active"] = gpu_ok
    m["gpu_error"] = str(getattr(w, "_gpu_last_error", ""))

    def reset(**kw: Any) -> None:
        w.cfg.update({
            "video_scale_x_pct": 100.0, "video_scale_y_pct": 100.0, "video_zoom_pct": 100.0,
            "video_offset_x_pct": 0.0, "video_offset_y_pct": 0.0,
            "crop_left_pct": 0.0, "crop_right_pct": 0.0, "crop_top_pct": 0.0, "crop_bottom_pct": 0.0,
        })
        w.cfg.update(kw)
        w.set_crop_mode(False)
        w._guides = []
        w._hud_text = ""
        w.update()
        app.processEvents()

    def body_press_point(crect: Any) -> Any:
        return QPointF(crect.left() + crect.width() * 0.25, crect.top() + crect.height() * 0.45)

    # ---------------- 1a. Kéo video 1:1 + mượt dưới 1% ----------------
    try:
        reset(video_offset_x_pct=20.0, video_offset_y_pct=-15.0)
        crect = w._canvas_rect()
        vr0 = w._video_rect(crect)
        press = body_press_point(crect)
        w.mousePressEvent(_mev("press", press.x(), press.y()))
        errs: list[float] = []
        centers: set[tuple[float, float]] = set()
        for i in range(1, 41):
            w.mouseMoveEvent(_mev("move", press.x() + i, press.y() + i * 0.5))
            vr = w._video_rect(w._canvas_rect())
            exp_cx = vr0.center().x() + i
            exp_cy = vr0.center().y() + i * 0.5
            errs.append(max(abs(vr.center().x() - exp_cx), abs(vr.center().y() - exp_cy)))
            centers.add((round(vr.center().x(), 3), round(vr.center().y(), 3)))
        w.mouseReleaseEvent(_mev("release", press.x() + 40, press.y() + 20))
        move_err = float(max(errs))
        move_uniq = len(centers) / 40.0
        m["move_max_err_px"] = move_err
        m["move_unique_ratio"] = move_uniq
        items.append(ScoreItem("interaction", "Kéo video 1:1 theo con trỏ", _track_score(move_err),
                               f"lệch tối đa {move_err:.3f} px trên 40 bước 1 px", 1.0,
                               "Video phải di chuyển đúng bằng delta con trỏ (như CapCut), không trễ/không lệch."))
        items.append(ScoreItem("interaction", "Kéo mượt dưới 1% (không nhảy bậc)", _clamp(move_uniq * 100.0),
                               f"{len(centers)}/40 vị trí khác nhau", 1.0,
                               "Trước đây offset làm tròn % nguyên → nhảy 2–4 px mỗi bước; nay lưu 0.01%."))
    except Exception as e:
        items.append(ScoreItem("interaction", "Kéo video 1:1 theo con trỏ", 0.0, f"lỗi: {e}", 1.0))
        items.append(ScoreItem("interaction", "Kéo mượt dưới 1% (không nhảy bậc)", 0.0, "lỗi", 1.0))
        move_err, move_uniq = 99.0, 0.0

    # ---------------- 1b. Magnetic snap + guides + HUD ----------------
    try:
        reset()
        crect = w._canvas_rect()
        press = body_press_point(crect)
        w.mousePressEvent(_mev("press", press.x(), press.y()))
        states: dict[float, dict[str, Any]] = {}
        for dx in (2.0, 4.0, 6.0, 9.0, 15.0, 25.0):
            w.mouseMoveEvent(_mev("move", press.x() + dx, press.y()))
            vr = w._video_rect(w._canvas_rect())
            states[dx] = {
                "off": float(w.cfg["video_offset_x_pct"]),
                "shift": float(vr.center().x() - crect.center().x()),
                "guides": len(w._guides),
                "hud": str(w._hud_text),
            }
        w.mouseMoveEvent(_mev("move", press.x() - 3.0, press.y()))
        vr = w._video_rect(w._canvas_rect())
        neg_snap_ok = abs(float(w.cfg["video_offset_x_pct"])) < 1e-9 and len(w._guides) >= 1
        # Chụp ảnh lúc đang hút tâm (dx = 2 px, offset = 0) để kiểm chứng guides + HUD vẽ ra thật
        w.mouseMoveEvent(_mev("move", press.x() + 2.0, press.y()))
        app.processEvents()
        shot_snap = _grab_bgr(w)
        guides_at_snap = len(w._guides)
        hud_at_snap = str(w._hud_text)
        w.mouseReleaseEvent(_mev("release", press.x() + 2.0, press.y()))
        app.processEvents()
        shot_off = _grab_bgr(w)
        cleared_ok = (not w._guides) and (not w._hud_text)

        widget_wh = (w.width(), w.height())
        # Đường gióng dọc tâm đi qua cột giữa crect
        cx_px = int(round(crect.center().x() * shot_snap.shape[1] / max(1, widget_wh[0])))
        y_top = int(round(crect.top() * shot_snap.shape[0] / max(1, widget_wh[1])))
        y_bot = int(round(crect.bottom() * shot_snap.shape[0] / max(1, widget_wh[1])))
        col_diff = np.abs(shot_snap[y_top:y_bot, max(0, cx_px - 1):cx_px + 2].astype(np.int16)
                          - shot_off[y_top:y_bot, max(0, cx_px - 1):cx_px + 2].astype(np.int16)).max(axis=2)
        guides_visible_ratio = float((col_diff > 18).any(axis=1).mean()) if col_diff.size else 0.0
        # Vùng HUD cạnh con trỏ
        scx, scy = shot_snap.shape[1] / max(1, widget_wh[0]), shot_snap.shape[0] / max(1, widget_wh[1])
        hx0 = max(0, int((press.x() - 10) * scx)); hx1 = min(shot_snap.shape[1], int((press.x() + 170) * scx))
        hy0 = max(0, int((press.y() - 52) * scy)); hy1 = min(shot_snap.shape[0], int((press.y() + 10) * scy))
        hud_diff = np.abs(shot_snap[hy0:hy1, hx0:hx1].astype(np.int16) - shot_off[hy0:hy1, hx0:hx1].astype(np.int16)).max(axis=2)
        hud_visible_px = int((hud_diff > 22).sum())

        checks = {
            "snap_2px": states[2.0]["off"] == 0.0 and abs(states[2.0]["shift"]) < 1e-6 and states[2.0]["guides"] >= 1,
            "snap_4px": states[4.0]["off"] == 0.0 and abs(states[4.0]["shift"]) < 1e-6,
            "free_6px": abs(states[6.0]["shift"] - 6.0) < 0.05 and states[6.0]["guides"] < states[2.0]["guides"],
            "free_9px": abs(states[9.0]["shift"] - 9.0) < 0.05,
            "free_15px": abs(states[15.0]["shift"] - 15.0) < 0.05,
            "free_25px": abs(states[25.0]["shift"] - 25.0) < 0.05,
            "snap_neg3px": bool(neg_snap_ok),
            "guides_drawn": guides_visible_ratio >= 0.45,
            "hud_drawn": hud_visible_px >= 40,
            "hud_text_ok": ("X" in hud_at_snap and "Y" in hud_at_snap),
            "clear_on_release": bool(cleared_ok),
        }
        m["snap_checks"] = checks
        m["snap_guides_visible_ratio"] = guides_visible_ratio
        m["snap_hud_visible_px"] = hud_visible_px
        snap_score = 100.0 * sum(1 for v in checks.values() if v) / len(checks)
        items.append(ScoreItem("interaction", "Hút tâm/mép + đường gióng + HUD (CapCut-style)", snap_score,
                               f"{sum(checks.values())}/{len(checks)} tiêu chí | guides={guides_visible_ratio*100:.0f}% cột tâm | HUD={hud_visible_px} px",
                               1.2, "Kéo gần tâm (≤5 px) tự hút về 0% và hiện đường gióng vàng + HUD X/Y cạnh con trỏ."))
    except Exception as e:
        items.append(ScoreItem("interaction", "Hút tâm/mép + đường gióng + HUD (CapCut-style)", 0.0, f"lỗi: {e}", 1.2))
        m["snap_checks"] = {}

    # ---------------- 1c. Scale góc giữ tỷ lệ + bám con trỏ ----------------
    try:
        reset()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        br = hrect.bottomRight()
        ratio0 = w._get_scales()[1] / w._get_scales()[0]
        w.mousePressEvent(_mev("press", br.x(), br.y()))
        ratio_errs: list[float] = []
        sizes: list[tuple[float, float]] = []
        for i in range(1, 31):
            w.mouseMoveEvent(_mev("move", br.x() + i * 0.8, br.y() + i * 0.8))
            sx, sy = w._get_scales()
            ratio_errs.append(abs(sy / sx - ratio0))
            vr = w._video_rect(w._canvas_rect())
            sizes.append((vr.width(), vr.height()))
        w.mouseReleaseEvent(_mev("release", br.x() + 24, br.y() + 24))
        unique_ratio = len({(round(x, 3), round(y, 3)) for x, y in sizes}) / 30.0
        widths = np.array([x for x, _ in sizes])
        steps = np.diff(np.concatenate([[vrect.width()], widths]))
        corner_ratio_err = float(max(ratio_errs))

        # Bám con trỏ khi kéo chéo đúng tỷ lệ
        reset()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        br = hrect.bottomRight()
        w0, h0 = vrect.width(), vrect.height()
        w.mousePressEvent(_mev("press", br.x(), br.y()))
        err_diag: list[float] = []
        for i in range(1, 26):
            dx = i * 0.7
            dy = dx * (h0 / max(1e-6, w0))
            w.mouseMoveEvent(_mev("move", br.x() + dx, br.y() + dy))
            corner = w._video_rect(w._canvas_rect()).bottomRight()
            err_diag.append(math.hypot(corner.x() - (br.x() + dx), corner.y() - (br.y() + dy)))
        w.mouseReleaseEvent(_mev("release", br.x() + 17.5, br.y() + 17.5 * h0 / max(1e-6, w0)))
        corner_track_err = float(max(err_diag))

        m["corner_ratio_err"] = corner_ratio_err
        m["corner_unique_ratio"] = unique_ratio
        m["corner_track_err_px"] = corner_track_err
        ratio_score = _clamp(100.0 - corner_ratio_err * 20000.0)
        items.append(ScoreItem("interaction", "Scale 4 góc giữ đúng tỷ lệ khung hình", ratio_score,
                               f"lệch tỷ lệ tối đa {corner_ratio_err:.6f}", 1.0,
                               "Kéo góc tròn phóng đều X/Y (không méo mặt/người), giữ Shift để kéo tự do 2 trục."))
        items.append(ScoreItem("interaction", "Góc scale bám con trỏ (chiếu chéo) + mượt", 0.5 * _track_score(corner_track_err) + 0.5 * _clamp(unique_ratio * 100.0),
                               f"lệch {corner_track_err:.3f} px | {int(round(unique_ratio*30))}/30 bước khác nhau | bước rộng {steps.min():.2f}–{steps.max():.2f} px",
                               1.0, "Delta chuột được chiếu lên đường chéo góc nên không giật/đổi trục như công thức cũ."))
    except Exception as e:
        items.append(ScoreItem("interaction", "Scale 4 góc giữ đúng tỷ lệ khung hình", 0.0, f"lỗi: {e}", 1.0))
        items.append(ScoreItem("interaction", "Góc scale bám con trỏ (chiếu chéo) + mượt", 0.0, "lỗi", 1.0))
        corner_ratio_err, corner_track_err, unique_ratio = 99.0, 99.0, 0.0

    # ---------------- 1d. Scale cạnh 1:1 + Shift kéo góc tự do ----------------
    try:
        reset()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        pt = QPointF(hrect.right(), hrect.center().y())
        w.mousePressEvent(_mev("press", pt.x(), pt.y()))
        errs: list[float] = []
        uniq: set[float] = set()
        for i in range(1, 21):
            w.mouseMoveEvent(_mev("move", pt.x() + i, pt.y()))
            right = w._video_rect(w._canvas_rect()).right()
            errs.append(abs(right - (pt.x() + i)))
            uniq.add(round(right, 3))
        w.mouseReleaseEvent(_mev("release", pt.x() + 20, pt.y()))
        edge_err = float(max(errs))
        edge_uniq = len(uniq) / 20.0
        m["edge_track_err_px"] = edge_err
        m["edge_unique_ratio"] = edge_uniq
        items.append(ScoreItem("interaction", "Scale cạnh trái/phải/trên/dưới 1:1", 0.5 * _track_score(edge_err) + 0.5 * _clamp(edge_uniq * 100.0),
                               f"lệch mép {edge_err:.3f} px | {len(uniq)}/20 bước khác nhau", 1.0,
                               "Kéo cạnh vuông co giãn riêng trục X hoặc Y, mép bám con trỏ 1:1."))

        reset()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        br = hrect.bottomRight()
        w.mousePressEvent(_mev("press", br.x(), br.y()))
        w.mouseMoveEvent(_mev("move", br.x() + 30.0, br.y() + 0.0, mods=Qt.KeyboardModifier.ShiftModifier))
        sx_s, sy_s = w._get_scales()
        w.mouseReleaseEvent(_mev("release", br.x() + 30.0, br.y()))
        shift_ok = sx_s > 110.0 and abs(sy_s - 100.0) < 0.05
        m["shift_free_corner_ok"] = bool(shift_ok)
        items.append(ScoreItem("interaction", "Shift + kéo góc = kéo giãn tự do 2 trục", 100.0 if shift_ok else 0.0,
                               f"X={sx_s:.2f}% Y={sy_s:.2f}% (gốc 100/100)", 0.8))
    except Exception as e:
        items.append(ScoreItem("interaction", "Scale cạnh trái/phải/trên/dưới 1:1", 0.0, f"lỗi: {e}", 1.0))
        items.append(ScoreItem("interaction", "Shift + kéo góc = kéo giãn tự do 2 trục", 0.0, "lỗi", 0.8))
        edge_err, edge_uniq, shift_ok = 99.0, 0.0, False

    # ---------------- 1e. Crop mode mượt 1:1 + HUD pixel + làm tối + lưới 3×3 ----------------
    try:
        reset()
        w.set_crop_mode(True)
        w.update()
        app.processEvents()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        lh = QPointF(hrect.left(), hrect.center().y())
        w.mousePressEvent(_mev("press", lh.x(), lh.y()))
        errs = []
        uniq_l: set[float] = set()
        huds: list[str] = []
        for i in range(1, 31):
            w.mouseMoveEvent(_mev("move", lh.x() + i, lh.y()))
            hr = w._cropped_video_rect(w._video_rect(w._canvas_rect()))
            errs.append(abs(hr.left() - (lh.x() + i)))
            uniq_l.add(round(hr.left(), 3))
            huds.append(str(w._hud_text))
        w.mouseReleaseEvent(_mev("release", lh.x() + 30, lh.y()))
        crop_err = float(max(errs))
        crop_uniq = len(uniq_l) / 30.0
        crop_left_val = float(w.cfg["crop_left_pct"])
        crop_hud_ok = bool(huds and "×" in huds[-1] and all(p.isdigit() for p in huds[-1].replace("×", " ").split()))

        # Kéo góc crop dưới-phải
        w.set_crop_mode(True)
        w.update()
        app.processEvents()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        brc = hrect.bottomRight()
        w.mousePressEvent(_mev("press", brc.x(), brc.y()))
        w.mouseMoveEvent(_mev("move", brc.x() - 20.0, brc.y() - 12.0))
        hr2 = w._cropped_video_rect(w._video_rect(w._canvas_rect()))
        crop_corner_ok = abs((hr2.right() - brc.x()) - (-20.0)) < 0.08 and abs((hr2.bottom() - brc.y()) - (-12.0)) < 0.08
        w.mouseReleaseEvent(_mev("release", brc.x() - 20.0, brc.y() - 12.0))

        # Kiểm tra kẹp biên 0..45%
        reset()
        w.set_crop_mode(True)
        w.update()
        app.processEvents()
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        lh = QPointF(hrect.left(), hrect.center().y())
        w.mousePressEvent(_mev("press", lh.x(), lh.y()))
        w.mouseMoveEvent(_mev("move", lh.x() + 1000.0, lh.y()))
        clamp_ok = abs(float(w.cfg["crop_left_pct"]) - 45.0) < 1e-6
        w.mouseReleaseEvent(_mev("release", lh.x() + 1000.0, lh.y()))

        m["crop_track_err_px"] = crop_err
        m["crop_unique_ratio"] = crop_uniq
        m["crop_corner_ok"] = bool(crop_corner_ok)
        m["crop_hud_ok"] = bool(crop_hud_ok)
        m["crop_clamp_ok"] = bool(clamp_ok)
        items.append(ScoreItem("interaction", "Crop cạnh/góc 1:1 + kẹp biên 0–45% + HUD kích thước",
                               0.5 * _track_score(crop_err) + 0.5 * _clamp(crop_uniq * 100.0) if (crop_corner_ok and crop_hud_ok and clamp_ok) else 0.0,
                               f"lệch mép {crop_err:.3f} px | {len(uniq_l)}/30 bước | HUD='{huds[-1] if huds else ''}' | góc={'OK' if crop_corner_ok else 'LỖI'} | kẹp={'OK' if clamp_ok else 'LỖI'}",
                               1.2, "Crop không phá hủy dữ liệu gốc; Thêm làm tối ngoài vùng cắt + lưới 3×3 như CapCut."))

        # Làm tối ngoài crop + lưới 3×3 (so ảnh crop mode bật/tắt trên cùng cấu hình crop 10%)
        reset()
        w.cfg.update({"crop_left_pct": 10.0, "crop_right_pct": 10.0, "crop_top_pct": 10.0, "crop_bottom_pct": 10.0})
        w.set_crop_mode(False)
        w.update()
        app.processEvents()
        shot_off = _grab_bgr(w)
        w.set_crop_mode(True)
        w.update()
        app.processEvents()
        shot_on = _grab_bgr(w)
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        m_in = _mask_from_rect(shot_off.shape, (w.width(), w.height()), crect, inset_px=3)
        m_out_h = _mask_from_rect(shot_off.shape, (w.width(), w.height()), hrect, inset_px=-2)
        outside = m_in & (~m_out_h)
        gray_off = cv2.cvtColor(shot_off, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_on = cv2.cvtColor(shot_on, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if outside.any():
            dim_ratio = float(gray_on[outside].mean() / max(1.0, gray_off[outside].mean()))
        else:
            dim_ratio = 1.0
        dim_score = _clamp((0.98 - dim_ratio) / (0.98 - 0.85) * 100.0)
        # Lưới 3×3: dòng dọc tại 1/3 và 2/3 vùng crop phải sáng hơn ảnh nền crop-off
        sx_g, sy_g = shot_on.shape[1] / max(1, w.width()), shot_on.shape[0] / max(1, w.height())
        grid_hits = []
        for frac in (1.0 / 3.0, 2.0 / 3.0):
            gx = int(round((hrect.left() + hrect.width() * frac) * sx_g))
            y0 = int(round((hrect.top() + 4) * sy_g)); y1 = int(round((hrect.bottom() - 4) * sy_g))
            if y1 > y0:
                col_diff = np.abs(shot_on[y0:y1, max(0, gx - 1):gx + 2].astype(np.int16)
                                  - shot_off[y0:y1, max(0, gx - 1):gx + 2].astype(np.int16)).max(axis=2)
                grid_hits.append(float((col_diff > 10).any(axis=1).mean()))
        grid_ratio = float(max(grid_hits)) if grid_hits else 0.0
        grid_ok = grid_ratio >= 0.45
        m["crop_dim_ratio"] = dim_ratio
        m["crop_grid_visible_ratio"] = grid_ratio
        items.append(ScoreItem("interaction", "Crop overlay: làm tối ngoài vùng cắt + lưới 3×3",
                               0.6 * dim_score + 0.4 * (100.0 if grid_ok else 0.0),
                               f"độ sáng ngoài crop còn {dim_ratio*100:.0f}% | lưới phủ {grid_ratio*100:.0f}% cột mốc",
                               0.8, "Giống CapCut: vùng bỏ đi tối đi, vùng giữ lại có lưới chia 3 để canh bố cục."))
    except Exception as e:
        items.append(ScoreItem("interaction", "Crop cạnh/góc 1:1 + kẹp biên 0–45% + HUD kích thước", 0.0, f"lỗi: {e}", 1.2))
        items.append(ScoreItem("interaction", "Crop overlay: làm tối ngoài vùng cắt + lưới 3×3", 0.0, "lỗi", 0.8))
        crop_err, crop_uniq, crop_corner_ok, crop_hud_ok, clamp_ok = 99.0, 0.0, False, False, False
        m.setdefault("crop_dim_ratio", 1.0)
        m.setdefault("crop_grid_visible_ratio", 0.0)

    # ---------------- 1f. Kéo Title / Part / Sub mượt (số lẻ %) ----------------
    overlay_scores: list[float] = []
    overlay_details: list[str] = []
    try:
        for which, key, lo, hi, default in (
            ("title", "part_header_y_pct", 4.0, 88.0, 12.0),
            ("part", "part_badge_y_pct", 5.0, 94.0, 85.0),
            ("sub", "sub_y_pct", 15.0, 92.0, 76.0),
        ):
            reset()
            w.cfg[key] = w._num(w.cfg.get(key, default), default)
            w.repaint()
            app.processEvents()
            crect = w._canvas_rect()
            if which == "title":
                base_pt = w._title_rect.center()
            elif which == "part":
                base_pt = w._part_rect.center()
            else:
                base_pt = w._sub_hit_rect(crect).center()
            orig = float(w.cfg[key])
            w.mousePressEvent(_mev("press", base_pt.x(), base_pt.y()))
            errs_o: list[float] = []
            uniq_o: set[float] = set()
            for i in range(1, 21):
                dy = i * 0.8
                w.mouseMoveEvent(_mev("move", base_pt.x(), base_pt.y() + dy))
                val = float(w.cfg[key])
                exp = orig + (dy / crect.height()) * 100.0
                if lo <= exp <= hi:
                    errs_o.append(abs(val - exp) / 100.0 * crect.height())
                uniq_o.add(round(val, 4))
            w.mouseReleaseEvent(_mev("release", base_pt.x(), base_pt.y() + 16.0))
            o_err = float(max(errs_o)) if errs_o else 99.0
            o_uniq = len(uniq_o) / 20.0
            sc = 0.5 * _track_score(o_err) + 0.5 * _clamp(o_uniq * 100.0)
            overlay_scores.append(sc)
            overlay_details.append(f"{which}: lệch {o_err:.3f} px, {len(uniq_o)}/20 bước")
        m["overlay_drag_ok"] = all(s >= 95.0 for s in overlay_scores)
        items.append(ScoreItem("interaction", "Kéo Title / Part badge / Subtitle mượt (số lẻ %)", float(np.mean(overlay_scores)),
                               " | ".join(overlay_details), 0.8,
                               "Vị trí dọc lưu 0.01% (trước đây làm tròn % nguyên) và renderer FFmpeg cũng nhận số lẻ."))
    except Exception as e:
        items.append(ScoreItem("interaction", "Kéo Title / Part badge / Subtitle mượt (số lẻ %)", 0.0, f"lỗi: {e}", 0.8))
        m["overlay_drag_ok"] = False

    # Ghi nhận độ chính xác số lẻ % thực tế trong config
    try:
        reset()
        crect = w._canvas_rect()
        press = body_press_point(crect)
        # Đi 7 px (ngoài ngưỡng hút 5 px) để giá trị offset không bị snap về 0
        w.mousePressEvent(_mev("press", press.x(), press.y()))
        w.mouseMoveEvent(_mev("move", press.x() + 7.0, press.y()))
        ox_val = float(w.cfg["video_offset_x_pct"])
        w.mouseReleaseEvent(_mev("release", press.x() + 7.0, press.y()))
        m["float_precision_ok"] = bool(abs(ox_val - round(ox_val)) > 1e-6)
        m["sample_offset_after_7px"] = ox_val
    except Exception:
        m["float_precision_ok"] = False

    try:
        w._anim_timer.stop()
        w.close()
        app.processEvents()
    except Exception:
        pass
    return items, m


# ---------------------------------------------------------------------------
# 2. Đánh giá chất lượng hình ảnh GPU so với CPU chuẩn
# ---------------------------------------------------------------------------
def _render_canvas(app: Any, cfg: dict[str, Any], frame_path: Path, force_cpu: bool = False,
                   split: bool = False, size: tuple[int, int] = (420, 720)) -> dict[str, Any]:
    from studios.capcut_frame_sub_studio import CapCutPreviewCanvas
    old_env = os.environ.get("RVP_PREVIEW_CPU")
    if force_cpu:
        os.environ["RVP_PREVIEW_CPU"] = "1"
    else:
        os.environ.pop("RVP_PREVIEW_CPU", None)
    w = None
    try:
        w = CapCutPreviewCanvas(copy.deepcopy(cfg))
        w.resize(*size)
        w.move(-4000, -4000)
        w.show()
        _spin(app, 220)
        _spin(app, 50)
        w._video_timer.stop()
        w._video_playing = False
        w.load_sample_media(str(frame_path), autoplay=False)
        _spin(app, 160)
        if split:
            w.set_split_compare(True)
            _spin(app, 100)
        w.repaint()
        app.processEvents()
        bgr = _grab_bgr(w)
        crect = w._canvas_rect()
        vrect = w._video_rect(crect)
        hrect = w._cropped_video_rect(vrect)
        res = {
            "bgr": bgr,
            "widget_wh": (w.width(), w.height()),
            "crect": (crect.left(), crect.top(), crect.width(), crect.height()),
            "hrect": (hrect.left(), hrect.top(), hrect.width(), hrect.height()),
            "gpu_ok": bool(w._gpu_ok),
            "gpu_failed": bool(w._gpu_failed),
            "error": str(w._gpu_last_error),
            "lut_tex_ids": [int(t) for t in w._gpu_lut_cache.values()],
        }
        res["lut_on_gpu"] = bool(res["gpu_ok"] and any(t > 0 for t in res["lut_tex_ids"]))
        return res
    finally:
        try:
            if w is not None:
                w._anim_timer.stop()
                w.close()
                app.processEvents()
        except Exception:
            pass
        if old_env is None:
            os.environ.pop("RVP_PREVIEW_CPU", None)
        else:
            os.environ["RVP_PREVIEW_CPU"] = old_env


def _rect_from_tuple(t: tuple[float, float, float, float]) -> Any:
    from PySide6.QtCore import QRectF
    return QRectF(t[0], t[1], t[2], t[3])


def _eval_visual(app: Any, frame_path: Path, base_cfg: dict[str, Any], chase_cfg: dict[str, Any] | None,
                 sky_id: str | None, sharp_id: str | None, quick: bool = False) -> tuple[list[ScoreItem], dict[str, Any]]:
    items: list[ScoreItem] = []
    m: dict[str, Any] = {}
    no_ov = {"show_part_header": False, "show_part_badge": False, "sub_enabled": False}

    base_no_ov = copy.deepcopy(base_cfg)
    base_no_ov.update(no_ov)

    hsl_heavy = {
        "red": {"h": 0, "s": 18, "l": 6}, "orange": {"h": 0, "s": 10, "l": 10},
        "green": {"h": 6, "s": 22, "l": 8}, "cyan": {"h": 0, "s": 24, "l": 6},
        "blue": {"h": -4, "s": 26, "l": -6}, "yellow": {"h": 0, "s": 0, "l": 0},
        "purple": {"h": 0, "s": 0, "l": 0}, "magenta": {"h": 0, "s": 0, "l": 0},
    }
    cases: list[tuple[str, str, dict[str, Any], str, bool, float]] = []

    # Case 1: cấu hình thật của kênh Chase (nếu có DB) hoặc cấu hình chuẩn + lọc Trời trong xanh
    cfg1 = copy.deepcopy(chase_cfg) if chase_cfg is not None else copy.deepcopy(base_cfg)
    cfg1.update(no_ov)
    if sky_id:
        if not str(cfg1.get("capcut_filter") or "").strip():
            cfg1["capcut_filter"] = sky_id
            cfg1["capcut_filter_intensity"] = 100
    cases.append(("config_that_kenh", "Cấu hình thật kênh Chase (blur + lọc CapCut)", cfg1, "hrect", False, 1.2))

    # Case 2: combo nặng HDR + HSL + 4K + sharpen + vignette
    cfg2 = copy.deepcopy(base_no_ov)
    cfg2.update({
        "hdr_strength": 56, "cg_contrast": 14, "cg_vibrance": 16, "cg_temp": 4,
        "cg_sharpen": 32, "cg_vignette": 25, "hsl": hsl_heavy,
        "capcut_filter": sharp_id or sky_id or "", "capcut_filter_intensity": 90 if sharp_id else 100,
    })
    cases.append(("combo_nang_hdr_hsl_4k", "Combo HDR 56 + HSL + 4K 90 + sharpen 32 + vignette 25", cfg2, "hrect", False, 1.3))

    # Case 3: nền style (neon_purple)
    cfg3 = copy.deepcopy(base_no_ov)
    cfg3.update({"bg_mode": "style", "bg_style": "neon_purple", "hdr_strength": 48, "cg_temp": -12,
                 "capcut_filter": sky_id or "", "capcut_filter_intensity": 100})
    cases.append(("nen_style", "Nền style neon_purple + HDR 48 + temp -12 + lọc CapCut", cfg3, "crect", False, 1.0))

    # Case 4: nền màu + video thu nhỏ 60%
    cfg4 = copy.deepcopy(base_no_ov)
    cfg4.update({"bg_mode": "color", "bg_color": "#0B0F17", "video_scale_x_pct": 60.0, "video_scale_y_pct": 60.0,
                 "capcut_filter": sky_id or "", "capcut_filter_intensity": 100})
    cases.append(("nen_mau_thu_nho", "Nền màu + thu nhỏ video 60% (kiểm tra overflow 28%)", cfg4, "crect", False, 0.8))

    # Case 5: split compare GỐC/HDR
    cfg5 = copy.deepcopy(cfg2)
    cases.append(("split_so_sanh", "So sánh GỐC | HDR (split) trên combo nặng", cfg5, "hrect", True, 1.0))

    if quick:
        cases = [c for c in cases if c[0] in ("config_that_kenh", "combo_nang_hdr_hsl_4k")]

    gpu_ok_any = False
    lut_on_gpu = False
    cpu_fallback_ok = False
    for key, name, cfg, region, split, weight in cases:
        try:
            g = _render_canvas(app, cfg, frame_path, force_cpu=False, split=split)
            c = _render_canvas(app, cfg, frame_path, force_cpu=True, split=split)
            # Nhánh ép CPU (RVP_PREVIEW_CPU=1) phải thực sự vẽ bằng pipeline CPU và ra ảnh có nội dung
            if (not c["gpu_ok"]) and c["bgr"].size > 0 and float(c["bgr"].std()) > 4.0:
                cpu_fallback_ok = True
            gpu_ok_any = gpu_ok_any or g["gpu_ok"]
            lut_on_gpu = lut_on_gpu or g.get("lut_on_gpu", False)
            if not g["gpu_ok"]:
                items.append(ScoreItem("visual", name, 0.0,
                                       f"GPU preview không khả dụng: {g['error'][:80]}", weight))
                m[key] = {"gpu_ok": False, "error": g["error"]}
                continue
            rect_t = g["hrect"] if region == "hrect" else g["crect"]
            if region == "hrect":
                rect_h = _rect_from_tuple(g["hrect"]).intersected(_rect_from_tuple(g["crect"]))
                rect_t = (rect_h.left(), rect_h.top(), rect_h.width(), rect_h.height())
            mask = _mask_from_rect(g["bgr"].shape, g["widget_wh"], _rect_from_tuple(rect_t), inset_px=2.0)
            cmp = _compare_region(g["bgr"], c["bgr"], mask)
            sim_raw = _clamp(100.0 - 7.0 * cmp["mae_quarter"])
            sim_ssim = _clamp(cmp["ssim"] * 100.0)
            score = 0.6 * sim_raw + 0.4 * sim_ssim
            m[key] = dict(cmp, score=score, gpu_ok=True)
            items.append(ScoreItem("visual", name, score,
                                   f"MAE 1/4={cmp['mae_quarter']:.2f}/255 | SSIM={cmp['ssim']:.3f} | khớp pixel≤12: {cmp['match_pct']:.1f}%",
                                   weight,
                                   "So ảnh GPU thật với pipeline CPU fallback trên cùng khung/thiết lập."))
        except Exception as e:
            items.append(ScoreItem("visual", name, 0.0, f"lỗi: {e}", weight))
            m[key] = {"error": str(e)}

    m["gpu_ok_any"] = gpu_ok_any
    m["lut_on_gpu"] = lut_on_gpu
    m["cpu_fallback_ok"] = cpu_fallback_ok
    m["cases_scored"] = [c[0] for c in cases]
    return items, m


# ---------------------------------------------------------------------------
# 3. Đánh giá hiệu năng GPU
# ---------------------------------------------------------------------------
def _eval_perf(app: Any, base_cfg: dict[str, Any], video_path: Path | None, frame_path: Path,
               sky_id: str | None, sharp_id: str | None) -> tuple[list[ScoreItem], dict[str, Any]]:
    from PySide6.QtCore import QTimer
    from studios.capcut_frame_sub_studio import CapCutPreviewCanvas
    import studios.capcut_frame_sub_studio as studio_mod

    items: list[ScoreItem] = []
    m: dict[str, Any] = {}
    heavy = copy.deepcopy(base_cfg)
    heavy.update({
        "bg_mode": "blur", "bg_blur_strength": 24,
        "hdr_strength": 56, "cg_contrast": 14, "cg_vibrance": 16, "cg_temp": 4,
        "cg_sharpen": 32, "cg_vignette": 25,
        "capcut_filter": sharp_id or sky_id or "", "capcut_filter_intensity": 90 if sharp_id else 100,
        "show_part_header": True, "show_part_badge": True, "sub_enabled": True,
    })

    counts = {"grade_preview": 0, "grade_slow": 0}
    orig_prev = studio_mod.apply_color_grading_preview_bgr
    orig_slow = studio_mod.apply_color_grading_bgr

    def wrap_prev(*a: Any, **k: Any) -> Any:
        counts["grade_preview"] += 1
        return orig_prev(*a, **k)

    def wrap_slow(*a: Any, **k: Any) -> Any:
        counts["grade_slow"] += 1
        return orig_slow(*a, **k)

    w = None
    try:
        w = CapCutPreviewCanvas(copy.deepcopy(heavy))
        w.resize(460, 760)
        w.move(-4000, -4000)
        w.show()
        _spin(app, 300)
        _spin(app, 60)
        gpu_ok = bool(w._gpu_ok)
        m["gpu_ok"] = gpu_ok
        m["gpu_error"] = str(w._gpu_last_error)

        # ---- 3a. FPS phát thực tế + CPU% ----
        fps_eff = 0.0
        src_fps = 30.0
        cpu_pct = 0.0
        frames_n = 0
        if video_path is not None and video_path.is_file():
            cap = cv2.VideoCapture(str(video_path))
            try:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            finally:
                cap.release()
            if src_fps < 5.0 or src_fps > 61.0:
                src_fps = 30.0
            studio_mod.apply_color_grading_preview_bgr = wrap_prev
            studio_mod.apply_color_grading_bgr = wrap_slow
            try:
                w.load_sample_media(str(video_path), autoplay=True)
                stamps: list[tuple[float, int]] = []
                w.videoProgress.connect(lambda cur, total: stamps.append((time.perf_counter(), cur)))
                cpu0 = time.process_time()
                t0 = time.perf_counter()
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(app.quit)
                timer.start(2200)
                app.exec()
                t1 = time.perf_counter()
                cpu1 = time.process_time()
                frames_n = len(stamps)
                if frames_n >= 6:
                    span = stamps[-1][0] - stamps[0][0]
                    if span > 1e-6:
                        fps_eff = (stamps[-1][1] - stamps[0][1]) / span
                cpu_pct = 100.0 * (cpu1 - cpu0) / max(1e-6, t1 - t0)
            finally:
                studio_mod.apply_color_grading_preview_bgr = orig_prev
                studio_mod.apply_color_grading_bgr = orig_slow
        w._video_timer.stop()
        w._video_playing = False
        target_fps = min(30.0, src_fps)
        fps_score = _clamp(min(1.0, fps_eff / max(1.0, target_fps)) * 100.0) if frames_n >= 6 else 0.0
        cpu_score = 100.0 if cpu_pct <= 8.0 else _clamp(100.0 * (1.0 - (cpu_pct - 8.0) / 42.0))
        m.update({"playback_fps": fps_eff, "playback_frames": frames_n, "source_fps": src_fps,
                  "cpu_pct_one_core": cpu_pct})
        items.append(ScoreItem("performance", "FPS phát preview (mục tiêu 30 fps)", fps_score,
                               f"{fps_eff:.1f} fps / {target_fps:.0f} fps nguồn ({frames_n} khung trong 2.2s)", 1.1,
                               "Đo trên combo nặng nhất (HDR 56 + HSL + sharpen 32 + vignette 25 + lọc 4K 90 + blur)."))
        items.append(ScoreItem("performance", "Mức tiêu thụ CPU khi phát preview", cpu_score,
                               f"{cpu_pct:.1f}% 1 nhân (~{cpu_pct/max(1, os.cpu_count() or 1):.2f}% tổng {os.cpu_count()} luồng)", 1.2,
                               "Toàn bộ màu/LUT/blur/ghép lớp do GPU làm; CPU chỉ decode OpenCV."))

        # ---- 3b. Thời gian vẽ 1 khung khi kéo (paused, grabFramebuffer ép vẽ + đọc kết quả) ----
        w.load_sample_media(str(frame_path), autoplay=False)
        _spin(app, 180)
        w.set_config(heavy)
        _spin(app, 100)
        paint_ms: list[float] = []
        for i in range(24):
            w.cfg["video_offset_x_pct"] = float((i - 12) * 0.7)
            w.cfg["video_offset_y_pct"] = float(((i % 7) - 3) * 0.5)
            t0 = time.perf_counter()
            _ = w.grabFramebuffer()
            paint_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(paint_ms)) if paint_ms else 999.0
        p95_ms = float(np.percentile(paint_ms, 95)) if paint_ms else 999.0
        paint_score = 100.0 if med_ms <= 16.7 else _clamp(100.0 * (1.0 - (med_ms - 16.7) / 33.3))
        m.update({"paint_median_ms": med_ms, "paint_p95_ms": p95_ms})
        items.append(ScoreItem("performance", "Thời gian vẽ 1 khung khi kéo (paintGL + đọc khung)", paint_score,
                               f"trung vị {med_ms:.2f} ms | p95 {p95_ms:.2f} ms (ngân sách 60 fps = 16.7 ms)", 1.0,
                               "Khung hình đã nằm sẵn trên GPU; kéo chỉ đổi uniform hình học, không xử lý lại ảnh."))

        # ---- 3c. Không gọi xử lý màu CPU trong chế độ GPU ----
        cpu_calls = counts["grade_preview"] + counts["grade_slow"]
        zero_ok = (not gpu_ok) or cpu_calls == 0
        m["cpu_grading_calls"] = int(cpu_calls)
        if not gpu_ok:
            score_zero = 0.0
            detail_zero = "GPU không khả dụng — đang fallback CPU"
        else:
            score_zero = 100.0 if zero_ok else 0.0
            detail_zero = f"{cpu_calls} lần gọi hàm xử lý màu CPU trong lúc phát + kéo"
        items.append(ScoreItem("performance", "Offload màu/LUT/blur khỏi CPU (0 lệnh xử lý màu CPU)", score_zero,
                               detail_zero, 1.0,
                               "Không gọi apply_color_grading_preview_bgr/apply_color_grading_bgr khi GPU bật."))
    except Exception as e:
        items.append(ScoreItem("performance", "FPS phát preview (mục tiêu 30 fps)", 0.0, f"lỗi: {e}", 1.1))
        items.append(ScoreItem("performance", "Mức tiêu thụ CPU khi phát preview", 0.0, "lỗi", 1.2))
        items.append(ScoreItem("performance", "Thời gian vẽ 1 khung khi kéo (paintGL + đọc khung)", 0.0, "lỗi", 1.0))
        items.append(ScoreItem("performance", "Offload màu/LUT/blur khỏi CPU (0 lệnh xử lý màu CPU)", 0.0, "lỗi", 1.0))
    finally:
        studio_mod.apply_color_grading_preview_bgr = orig_prev
        studio_mod.apply_color_grading_bgr = orig_slow
        try:
            if w is not None:
                w._anim_timer.stop()
                w._video_timer.stop()
                w.close()
                app.processEvents()
        except Exception:
            pass
    return items, m


# ---------------------------------------------------------------------------
# 4. Checklist tính năng kiểu CapCut
# ---------------------------------------------------------------------------
def _eval_features(inter_m: dict[str, Any], vis_m: dict[str, Any], perf_m: dict[str, Any],
                   base_cfg: dict[str, Any], sky_id: str | None, tmp_dir: Path) -> tuple[list[ScoreItem], dict[str, Any]]:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    gpu_ok = bool(inter_m.get("gpu_preview_active") or vis_m.get("gpu_ok_any"))
    add("Preview OpenGL (QOpenGLWidget + shader) đang chạy", gpu_ok,
        str(inter_m.get("gpu_error") or "")[:70])
    add("Lọc CapCut PC 64³ nạp dạng texture atlas trên GPU", bool(vis_m.get("lut_on_gpu")),
        "LUT atlas 512×512 RGBA32F, nội suy tam tuyến tính bằng GL_LINEAR")
    try:
        n_filters = len(capcut_lut_filters.list_capcut_filters())
    except Exception:
        n_filters = 0
    add(f"Có bộ lọc CapCut PC gốc ({n_filters} bộ lọc)", n_filters >= 1)
    add("Kéo video 1:1 + lưu số lẻ 0.01%", inter_m.get("move_max_err_px", 99) <= 0.15 and inter_m.get("move_unique_ratio", 0) >= 0.99
        and bool(inter_m.get("float_precision_ok")),
        f"lệch {inter_m.get('move_max_err_px', 99):.3f} px, {inter_m.get('move_unique_ratio', 0)*100:.0f}% bước rời nhau, offset sau 7 px = {inter_m.get('sample_offset_after_7px', 0):.2f}%")
    add("Hút tâm/mép + đường gióng + HUD giá trị", all(inter_m.get("snap_checks", {}).values()) if inter_m.get("snap_checks") else False,
        f"{sum(1 for v in inter_m.get('snap_checks', {}).values() if v)}/{len(inter_m.get('snap_checks', {}))} tiêu chí")
    add("Scale góc giữ tỷ lệ + bám con trỏ", inter_m.get("corner_ratio_err", 9) < 1e-3 and inter_m.get("corner_track_err_px", 99) <= 0.15,
        f"lệch tỷ lệ {inter_m.get('corner_ratio_err', 9):.6f}, bám {inter_m.get('corner_track_err_px', 99):.3f} px")
    add("Scale cạnh trục X/Y 1:1 + Shift kéo tự do", inter_m.get("edge_track_err_px", 99) <= 0.15 and bool(inter_m.get("shift_free_corner_ok")),
        f"lệch mép {inter_m.get('edge_track_err_px', 99):.3f} px")
    add("Crop mode: 1:1, kẹp biên, HUD pixel, làm tối ngoài + lưới 3×3",
        inter_m.get("crop_track_err_px", 99) <= 0.15 and bool(inter_m.get("crop_corner_ok")) and bool(inter_m.get("crop_hud_ok"))
        and bool(inter_m.get("crop_clamp_ok")) and inter_m.get("crop_dim_ratio", 1.0) <= 0.87 and inter_m.get("crop_grid_visible_ratio", 0.0) >= 0.4,
        f"lệch {inter_m.get('crop_track_err_px', 99):.3f} px, tối còn {inter_m.get('crop_dim_ratio', 1)*100:.0f}%, lưới {inter_m.get('crop_grid_visible_ratio', 0)*100:.0f}%")
    add("Kéo Title / Part badge / Subtitle mượt (số lẻ %)", bool(inter_m.get("overlay_drag_ok")))
    add("Đủ tỉ lệ khung (9:16, 3:4, 4:3, 4:5, 1:1, 16:9)", all(k in ASPECT_RATIO_MAP for k in ("9:16", "3:4", "4:3", "4:5", "1:1", "16:9")),
        "3:4 = 1440×1920, 4:3 = 1440×1080")
    # Renderer nhận số lẻ cho Title/Part/Sub
    renderer_float_ok = False
    try:
        from core.v2_frame_sub_renderer import build_karaoke_ass, render_title_overlay_png
        cfg_t = copy.deepcopy(base_cfg)
        cfg_t.update({"part_header_y_pct": 23.4, "part_badge_y_pct": 71.3, "sub_y_pct": 63.2,
                      "show_part_header": True, "show_part_badge": True, "sub_enabled": True})
        png = render_title_overlay_png("Test tiêu đề số lẻ", cfg_t, tmp_dir / "eval_title_float.png", part_label="Part 1")
        ass = build_karaoke_ass([{"start": 0.0, "end": 1.0, "text": "hello world"}], cfg_t, tmp_dir / "eval_sub_float.ass")
        renderer_float_ok = bool(png and Path(png).is_file() and ass and Path(ass).is_file())
    except Exception:
        renderer_float_ok = False
    add("Renderer FFmpeg nhận vị trí overlay số lẻ (WYSIWYG)", renderer_float_ok)
    add("Fallback CPU khả dụng khi máy không có OpenGL", bool(vis_m.get("cpu_fallback_ok")),
        "Đã ép RVP_PREVIEW_CPU=1 và render thành công ảnh bằng pipeline CPU để đối chiếu")
    passed = sum(1 for _, ok, _ in checks if ok)
    items: list[ScoreItem] = []
    for name, ok, detail in checks:
        items.append(ScoreItem("features", name, 100.0 if ok else 0.0, ("✓ " + detail).strip() if ok else ("✗ " + detail).strip(), 1.0))
    return items, {"passed": passed, "total": len(checks), "checks": {n: bool(ok) for n, ok, _ in checks}}


# ---------------------------------------------------------------------------
# Tổng hợp + in báo cáo
# ---------------------------------------------------------------------------
def run_evaluation(db_path: str | Path | None = None, quick: bool = False) -> EvalReport:
    """Chạy toàn bộ bài đánh giá và trả về EvalReport (overall = % giống CapCut)."""
    app = _ensure_app()
    tmp_dir = Path(tempfile.gettempdir()) / "rvp_capcut_eval"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dbp = Path(db_path) if db_path else DEFAULT_DB
    frame_path = _prepare_sample_frame(tmp_dir)
    video_path = _prepare_sample_video(tmp_dir)
    base_cfg = _make_base_cfg(reset_geometry=True)
    chase_cfg = _load_chase_cfg_if_any(dbp)
    sky_id, sharp_id = _find_filters()

    inter_items, inter_m = _eval_interaction(app, frame_path, base_cfg)
    vis_items, vis_m = _eval_visual(app, frame_path, base_cfg, chase_cfg, sky_id, sharp_id, quick=bool(quick))
    perf_items, perf_m = _eval_perf(app, base_cfg, video_path, frame_path, sky_id, sharp_id)
    feat_items, feat_m = _eval_features(inter_m, vis_m, perf_m, base_cfg, sky_id, tmp_dir)

    items = inter_items + vis_items + perf_items + feat_items
    cats: dict[str, float] = {}
    for g in CATEGORY_WEIGHTS:
        gs = [it for it in items if it.group == g]
        if gs:
            tw = sum(max(1e-9, it.weight) for it in gs)
            cats[g] = sum(it.score * max(1e-9, it.weight) for it in gs) / tw
        else:
            cats[g] = 0.0
    overall = sum(cats[g] * CATEGORY_WEIGHTS[g] for g in CATEGORY_WEIGHTS)
    metrics = {
        "interaction": inter_m,
        "visual": vis_m,
        "performance": perf_m,
        "features": feat_m,
        "filters": {"sky_id": sky_id, "sharp_id": sharp_id},
        "frame": str(frame_path),
        "video": str(video_path) if video_path else "",
    }
    notes: list[str] = []
    notes.append("Nhóm 'Chất lượng hình ảnh' đang so preview GPU với pipeline CPU chuẩn của app (cùng khung/cấu hình), "
                 "chưa so trực tiếp với video xuất từ CapCut thật vì repo không có mẫu export CapCut.")
    if not (inter_m.get("gpu_preview_active") or vis_m.get("gpu_ok_any")):
        notes.append("GPU/OpenGL không khả dụng trong phiên chạy này (có thể do QT_QPA_PLATFORM=offscreen) — preview đang fallback CPU.")
    try:
        cpu_n = os.cpu_count() or 1
        cpu_pct = float(perf_m.get("cpu_pct_one_core", 0.0))
        notes.append(f"CPU phát preview ~{cpu_pct:.1f}% 1 nhân (~{cpu_pct / cpu_n:.2f}% tổng {cpu_n} luồng); toàn bộ màu/LUT/blur/ghép lớp nằm trên GPU.")
    except Exception:
        pass
    return EvalReport(overall=float(_clamp(overall)), categories=cats, items=items, metrics=metrics, notes=notes)


def format_report(rep: EvalReport) -> str:
    lines: list[str] = []
    lines.append("=" * 96)
    lines.append("  ĐÁNH GIÁ MỨC ĐỘ GIỐNG CAPCUT — STUDIO KHUNG HÌNH (ReviewVideo Pro V2)")
    lines.append("=" * 96)
    cur_group = ""
    for it in rep.items:
        if it.group != cur_group:
            cur_group = it.group
            lines.append("")
            lines.append(f"── {CATEGORY_LABELS.get(cur_group, cur_group)} — {rep.categories.get(cur_group, 0.0):.1f}% "
                         f"(trọng số {CATEGORY_WEIGHTS.get(cur_group, 0.0) * 100:.0f}%) " + "─" * 20)
        mark = "✓" if it.score >= 99.5 else ("•" if it.score >= 60.0 else "✗")
        lines.append(f"  {mark} {it.name}: {it.score:.1f}%")
        if it.measured:
            lines.append(f"      → {it.measured}")
    lines.append("")
    lines.append("-" * 96)
    for g, w in CATEGORY_WEIGHTS.items():
        lines.append(f"  {CATEGORY_LABELS[g]:<40} {rep.categories.get(g, 0.0):6.1f}%   × {w*100:>4.0f}%")
    lines.append("-" * 96)
    lines.append(f"  TỔNG KẾT: {rep.overall:.1f}% mức độ giống CapCut")
    lines.append("=" * 96)
    for n in rep.notes:
        lines.append("  • " + n)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Đánh giá mức độ giống CapCut của Studio Khung Hình (ReviewVideo Pro V2)")
    parser.add_argument("--json", dest="json_path", default="", help="Ghi kết quả chi tiết ra file JSON")
    parser.add_argument("--db", dest="db_path", default="", help="Đường dẫn SQLite bkt_studio.db (mặc định data/bkt_studio.db)")
    parser.add_argument("--quick", action="store_true", help="Chạy nhanh (bỏ vài case visual phụ)")
    args = parser.parse_args(argv)

    # Không ép offscreen: cần nền tảng Qt có OpenGL để đo GPU thật
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() in ("offscreen", "minimal"):
        print("[CẢNH BÁO] QT_QPA_PLATFORM đang là offscreen/minimal → QOpenGLWidget sẽ fallback CPU, điểm GPU = 0.",
              file=sys.stderr)

    rep = run_evaluation(db_path=args.db_path or None, quick=bool(args.quick))
    print(format_report(rep))
    if args.json_path:
        outp = Path(args.json_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nĐã ghi JSON: {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
