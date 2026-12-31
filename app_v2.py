# -*- coding: utf-8 -*-
"""ReviewVideo Pro V2 — Compact AutoTT-Style Studio Edition.

Architecture (Ultra-Compact Carbon-Emerald Studio):
- Slim 162px Left Rail (exact AutoTT proportions: zero bloated headers, zero nested tabs, crisp 11.5-12px typography):
  1. 🚀 Chạy & Auto-Up   — 2-Column Horizontal QSplitter Workbench (Queue + Controls | Full-Height Live Log Console)
  2. 📺 Kho YouTube      — Compact Table + Search & Actions + 1-Window 2-Tab Motif & Frame/HDR/Part Studio
  3. 👤 Nick TikTok      — Single-Toolbar Dense Table (double-click to edit / 1-click swap YouTube channel & 3-tier Sticky VPN)
  4. ⚙️ Hệ Thống         — 0-Scroll 2x2 Grid (AI Brain Cloud Sync | YouTube Cookie | GPM + ExpressVPN | Storage & DB)
- Completely isolated from `E:\\reviewVideo` (V1) and `E:\\AutoTT`.
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
import re
import shutil
import sqlite3
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import cloud_sync, hardware_manager, vps_login
from core.api_pool import (
    DEFAULT_API_POOL_GID,
    DEFAULT_API_POOL_SHEET_ID,
    add_api_pool_entry,
    api_choice_groups,
    api_sources,
    apply_api_pool_entries,
    apply_api_pool_entry,
    fetch_api_pool,
    model_names,
    normalize_api_pool_entry,
    save_local_models,
    source_row,
    update_api_models,
)
from core.antigravity_processor import AntigravityProcessor
from core.config_manager import load_config as load_core_config, save_config as save_core_config
from core.v2_pipeline_worker import V2PipelineWorker
from core.vpn_resolver import detect_expressvpn_cli, list_expressvpn_locations
from core.vps_client import (
    ConvitconVPSClient,
    DEFAULT_SERVER_URL,
    extract_youtube_video_id,
)
from core.vps_notes import sync_vps_channel_notes
from core.channel_schedule import (
    VIETNAM_TZ, AccountForecast, ScheduleView, account_video_forecast, channel_schedule_view, source_week_text,
)
from core.bkt_db import BKTDatabase, DuplicateActionStoryJob, clear_fast_chop_subtitles, merge_account_config
from core.watch_priority import WATCH_MAX_DELAY_SEC
from core.canvas_backgrounds import background_label
from studios.capcut_frame_sub_studio import SOURCE_SUBTITLE_TIP, CapCutFrameSubDialog, CapCutFrameSubStudioWidget


# ======================================================================
# AUTOTT-STYLE COMPACT CARBON-EMERALD THEME
# ======================================================================
DARK_QSS = """
QWidget {
    background-color: #0b1015;
    color: #e2e8f0;
    font-family: "Segoe UI", -apple-system, Arial, sans-serif;
    font-size: 12px;
    selection-background-color: #059669;
    selection-color: #ffffff;
}
QMainWindow, QDialog {
    background-color: #090d12;
}
QLabel, QCheckBox {
    background-color: transparent;
}
QCheckBox {
    spacing: 6px;
    color: #e2e8f0;
    font-weight: 500;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #3b4f63;
    background: #090e13;
}
QCheckBox::indicator:checked {
    background: #10b981;
    border-color: #34d399;
}

/* Slim 162px Left Navigation Rail */
QFrame#slimSidebar {
    background-color: #0d131b;
    border-right: 1px solid #1e2d3d;
}
QPushButton.side-nav {
    text-align: left;
    background-color: transparent;
    color: #94a3b8;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 5px;
    padding: 6px 9px;
    font-size: 12px;
    font-weight: 600;
    min-height: 22px;
}
QPushButton.side-nav:hover {
    background-color: #15202d;
    color: #f8fafc;
}
QPushButton.side-nav:checked {
    background-color: #0b2922;
    color: #34d399;
    border: 1px solid #115e46;
    border-left: 3px solid #10b981;
    font-weight: 700;
}

/* Compact GroupBoxes */
QGroupBox {
    background-color: #101720;
    border: 1px solid #1e2c3a;
    border-radius: 6px;
    margin-top: 9px;
    padding: 8px 8px 6px 8px;
    font-weight: 700;
    font-size: 11px;
    color: #cbd5e1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 1px 6px;
    background-color: #15202b;
    border: 1px solid #283b4e;
    border-radius: 4px;
    color: #38bdf8;
    font-size: 11px;
}

/* Compact Buttons */
QPushButton {
    background-color: #16212d;
    color: #e2e8f0;
    border: 1px solid #263749;
    border-radius: 5px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 11.5px;
    min-height: 21px;
}
QPushButton:hover {
    background-color: #1e2d3d;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton:pressed {
    background-color: #101820;
}
QPushButton:disabled {
    background-color: #0e141b;
    color: #475569;
    border-color: #18222d;
}
QPushButton.btn-primary {
    background-color: #0369a1;
    color: #ffffff;
    border: 1px solid #0ea5e9;
}
QPushButton.btn-primary:hover {
    background-color: #0284c7;
    border-color: #38bdf8;
}
QPushButton.btn-success {
    background-color: #059669;
    color: #ffffff;
    border: 1px solid #10b981;
}
QPushButton.btn-success:hover {
    background-color: #10b981;
    color: #042f2e;
    border-color: #34d399;
}
QPushButton.btn-danger {
    background-color: #9f1239;
    color: #ffffff;
    border: 1px solid #f43f5e;
}
QPushButton.btn-danger:hover {
    background-color: #e11d48;
    border-color: #fb7185;
}

/* Compact Inputs */
QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #090e13;
    color: #f8fafc;
    border: 1px solid #223242;
    border-radius: 5px;
    padding: 3px 7px;
    min-height: 21px;
}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #10b981;
    background-color: #0c131a;
}
QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled, QComboBox:disabled {
    background-color: #0a0f14;
    color: #475569;
    border-color: #16202a;
}
QComboBox QAbstractItemView {
    background-color: #0f1720;
    color: #f1f5f9;
    border: 1px solid #283b4e;
    selection-background-color: #059669;
    selection-color: #ffffff;
    padding: 2px;
}

/* Dense Pro Tables */
QTableWidget {
    background-color: #0c1218;
    alternate-background-color: #101820;
    color: #e2e8f0;
    gridline-color: #192531;
    border: 1px solid #1e2c3a;
    border-radius: 6px;
    selection-background-color: #0c3b2e;
    selection-color: #ffffff;
    outline: none;
    font-size: 11.5px;
}
QTableWidget::item {
    padding: 2px 6px;
    border-bottom: 1px solid #131d27;
}
QTableWidget::item:selected {
    background-color: #0f3d30;
    color: #ffffff;
}
QHeaderView::section {
    background-color: #121b24;
    color: #94a3b8;
    padding: 5px 6px;
    border: none;
    border-right: 1px solid #1c2936;
    border-bottom: 2px solid #10b981;
    font-weight: 700;
    font-size: 11px;
}

/* Sub-tabs */
QTabWidget::pane {
    border: 1px solid #1e2c3a;
    background-color: #0d141b;
    border-radius: 6px;
    top: -1px;
}
QTabBar::tab {
    background-color: #111922;
    color: #94a3b8;
    padding: 5px 12px;
    margin-right: 4px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    border: 1px solid #1e2c3a;
    font-weight: 700;
    font-size: 11.5px;
}
QTabBar::tab:selected {
    background-color: #0b2922;
    color: #34d399;
    border-color: #10b981;
}

QSplitter::handle {
    background-color: #16212d;
    width: 3px;
}
QScrollBar:vertical { background: #0b1015; width: 8px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #263749; border-radius: 4px; min-height: 24px; }
QStatusBar { background: #090d12; color: #94a3b8; border-top: 1px solid #192531; font-size: 11px; }
"""


def _compact_combo(cmb: QComboBox) -> QComboBox:
    cmb.setMinimumWidth(0)
    cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cmb.setMinimumContentsLength(6)
    cmb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return cmb


def _clean_spin(spn: QAbstractSpinBox, max_w: int = 0) -> QAbstractSpinBox:
    spn.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spn.setAlignment(Qt.AlignmentFlag.AlignCenter)
    spn.setMinimumWidth(52)
    if max_w > 0:
        spn.setMaximumWidth(max_w)
    return spn


def _labeled(label_txt: str, widget: QWidget, tooltip: str = "") -> QWidget:
    box = QWidget()
    box.setStyleSheet("background: transparent;")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    lb = QLabel(label_txt)
    lb.setStyleSheet("color: #94a3b8; font-size: 10.5px; font-weight: 600; background: transparent;")
    if tooltip:
        lb.setToolTip(tooltip)
        widget.setToolTip(tooltip)
    lay.addWidget(lb)
    lay.addWidget(widget)
    return box


class _AsyncTaskWorker(QThread):
    """Generic background QThread so NO GUI button ever freezes or lags the main Qt event loop."""

    done = Signal(object, str)  # (result, error_str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.done.emit(res, "")
        except Exception as exc:
            self.done.emit(None, str(exc))


class AddApiDialog(QDialog):
    """Test and save the exact credentials entered here without changing the active AI."""

    def __init__(self, parent, sheet_id: str, gid: str, current: dict | None = None,
                 *, keep_one_of: set[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Cập nhật model" if current else "Thêm API")
        self.setMinimumWidth(530)
        self.current = current
        self.keep_one_of = keep_one_of
        self.local_models = ""
        self.sheet_id, self.gid = sheet_id, gid
        self.saved_entry: dict[str, Any] | None = None
        self._busy = False
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.fields = {}
        for key, label, example in (
            ("name", "Tên", "Tên hiển thị trong danh sách AI"),
            ("api", "API Key", "Dán khóa API"),
            ("url", "Web URL", "https://api.example.com/v1"),
            ("model", "Model", "Nhập nhiều model cách nhau bằng dấu phẩy"),
        ):
            field = QLineEdit()
            field.setPlaceholderText(example)
            if key == "api":
                field.setEchoMode(QLineEdit.EchoMode.Password)
            if current and key != "model":
                field.setText(current[key])
                field.setReadOnly(True)
            self.fields[key] = field
            form.addRow(label, field)
        layout.addLayout(form)
        bar = QHBoxLayout()
        self.fetch_btn = QPushButton("Lấy danh sách model")
        self.fetch_btn.setAutoDefault(False)
        self.fetch_btn.clicked.connect(self._fetch_models)
        self.counter = QLabel()
        bar.addWidget(self.fetch_btn)
        bar.addStretch()
        bar.addWidget(self.counter)
        layout.addLayout(bar)
        self.models = QListWidget()
        self.models.setMinimumHeight(125)
        self.models.setMaximumHeight(260)
        self.models.itemChanged.connect(self._checked_models_changed)
        self.fields["model"].textChanged.connect(self._sync_checks)
        for key in ("api", "url"):
            self.fields[key].textChanged.connect(self._reset_catalog)
        layout.addWidget(self.models)
        if current:
            if self.keep_one_of is None:
                self.keep_one_of = {current["model"]}
            original = source_row(current)
            names = [r["model"] for r in parent._api_pool_records if source_row(r) == original]
            self.fields["model"].setText(", ".join(names))
        self._reset_catalog()
        hint = ("Tích model cần dùng hoặc nhập tay. Test chỉ gọi model đầu tiên trong ô Model."
                + (" Lưu trên máy giữ nguyên các model trên Sheet." if current else ""))
        self.status = QLabel(hint)
        for field in self.fields.values():
            field.textChanged.connect(lambda _: self.status.setText(hint))
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.test_btn = QPushButton("Test model đầu")
        self.save_btn = QPushButton("Lưu lên Sheet")
        self.save_btn.setProperty("class", "btn-primary")
        cancel = QPushButton("Hủy")
        for button in (self.test_btn, self.save_btn, cancel):
            button.setAutoDefault(False)
        self.test_btn.clicked.connect(lambda: self._submit(save=False))
        self.save_btn.clicked.connect(lambda: self._submit(save=True))
        cancel.clicked.connect(self.reject)
        actions.addWidget(self.test_btn)
        actions.addStretch()
        actions.addWidget(cancel)
        if current:
            self.local_btn = QPushButton("Lưu trên máy")
            self.local_btn.setAutoDefault(False)
            self.local_btn.clicked.connect(lambda: self._submit(save=True, local=True))
            actions.addWidget(self.local_btn)
        actions.addWidget(self.save_btn)
        layout.addLayout(actions)

    def _reset_catalog(self) -> None:
        self._show_models([])

    def _show_models(self, available: list[str]) -> None:
        selected = model_names(self.fields["model"].text())
        self.models.blockSignals(True)
        try:
            self.models.clear()
            for name in dict.fromkeys([*selected, *available]):
                item = QListWidgetItem(name, self.models)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
                if available and name not in available:
                    item.setToolTip("Đã lưu trước đó. Web không trả về model này trong lần tải vừa rồi.")
        finally:
            self.models.blockSignals(False)
        self.models.setVisible(bool(self.models.count()))
        self._sync_checks()

    def _sync_checks(self) -> None:
        selected = set(model_names(self.fields["model"].text()))
        self.counter.setText(f"Đã chọn {len(selected)} model")
        self.models.blockSignals(True)
        try:
            for i in range(self.models.count()):
                item = self.models.item(i)
                item.setCheckState(Qt.CheckState.Checked if item.text() in selected else Qt.CheckState.Unchecked)
        finally:
            self.models.blockSignals(False)

    def _checked_models_changed(self, item) -> None:
        names = model_names(self.fields["model"].text())
        if item.checkState() == Qt.CheckState.Checked:
            names.append(item.text())
        else:
            names = [name for name in names if name != item.text()]
        self.fields["model"].setText(", ".join(dict.fromkeys(names)))

    def _fetch_models(self) -> None:
        from review_engine.api_transport import fetch_api_models

        url, key = (self.fields[k].text().strip() for k in ("url", "api"))
        if not url or not key:
            self.status.setText("Điền API Key và Web URL trước khi lấy danh sách.")
            return
        self._busy = True
        self.setEnabled(False)
        self.status.setText("Đang lấy danh sách model…")

        def done(names, error):
            self._busy = False
            self.setEnabled(True)
            if error:
                self.status.setText("⚠️ " + error.replace(key, "***"))
                return
            self._show_models(names)
            self.status.setText(f"Web trả về {len(names)} model. Tích model cần dùng rồi bấm Lưu.")

        self.parent()._run_async(lambda: fetch_api_models(url, key), done)

    def reject(self) -> None:
        if not self._busy:
            super().reject()

    def _submit(self, save: bool, local: bool = False) -> None:
        raw = {key: edit.text().strip() for key, edit in self.fields.items()}
        try:
            entry = normalize_api_pool_entry(raw)
        except ValueError as exc:
            self.status.setText(f"⚠️ {exc}")
            return

        names = model_names(entry["model"])
        if save and self.keep_one_of and self.keep_one_of.isdisjoint(names):
            self.status.setText("Hãy giữ lại ít nhất một model hiện có để duy trì lựa chọn này.")
            return
        if local:
            original = model_names(source_row(self.current)["model"])
            if not set(original).issubset(names):
                self.status.setText("Lưu trên máy chỉ thêm model riêng. Để bỏ model chung, chọn Lưu lên Sheet.")
                return
            self.local_models = entry["model"]
            self.accept()
            return
        self._busy = True
        self.setEnabled(False)
        self.status.setText("Đang lưu lên Google Sheet…" if save else "Đang kiểm tra API…")

        def _job():
            if save:
                if self.current:
                    return update_api_models(self.current, entry["model"], sheet_id=self.sheet_id, gid=self.gid)
                return add_api_pool_entry(entry, sheet_id=self.sheet_id, gid=self.gid)
            from review_engine.api_transport import test_api_entry

            test_api_entry({**entry, "model": names[0]})

        def _done(result, err):
            self._busy = False
            self.setEnabled(True)
            if err:
                self.status.setText("⚠️ " + err.replace(entry["api"], "***"))
            elif save:
                self.saved_entry = result
                self.accept()
            else:
                self.status.setText(f"✅ {names[0]} đã phản hồi.")

        self.parent()._run_async(_job, _done)


# ======================================================================
# DIALOG 1: AUTOTT 1-PASTE ADD YOUTUBE CHANNEL
# ======================================================================
class AddChannelDialog(QDialog):
    """AutoTT-style 1-paste dialog: paste any YouTube channel/video/@handle link -> auto-fetch Avatar + Name + URL."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("➕ Thêm Kênh YouTube Nguồn")
        self.setMinimumWidth(500)
        self._fetch_worker: _AsyncTaskWorker | None = None
        self._fetched_info: dict[str, str] = {}
        self._last_queried_url: str = ""
        self._user_edited_name: bool = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        url_row = QHBoxLayout()
        url_row.setSpacing(6)
        self.edt_url = QLineEdit()
        self.edt_url.setPlaceholderText("Dán link kênh / video / @handle YouTube (tự lấy Tên & Avatar sau 0.3s)...")
        self.btn_fetch = QPushButton("🔍 Lấy")
        self.btn_fetch.setProperty("class", "btn-primary")
        self.btn_fetch.clicked.connect(self._trigger_fetch_now)
        url_row.addWidget(self.edt_url, 1)
        url_row.addWidget(self.btn_fetch)
        lay.addLayout(url_row)

        self.preview_card = QFrame()
        self.preview_card.setStyleSheet(
            "QFrame { background: #101720; border: 1px solid #1e2c3a; border-radius: 7px; padding: 6px; }"
        )
        pv_lay = QHBoxLayout(self.preview_card)
        pv_lay.setContentsMargins(6, 4, 6, 4)
        pv_lay.setSpacing(10)
        self.lbl_avatar = QLabel("📺")
        self.lbl_avatar.setFixedSize(48, 48)
        self.lbl_avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_avatar.setStyleSheet(
            "background: #16212d; border-radius: 24px; font-size: 19px; border: 1px solid #283b4e;"
        )
        pv_text = QVBoxLayout()
        pv_text.setSpacing(1)
        self.lbl_pv_name = QLabel("Chưa nhập link YouTube")
        self.lbl_pv_name.setStyleSheet("font-size: 13px; font-weight: 700; color: #f8fafc; border: none;")
        self.lbl_pv_meta = QLabel("Dán link phía trên — tự động nhận diện Tên kênh, @handle & Avatar...")
        self.lbl_pv_meta.setWordWrap(True)
        self.lbl_pv_meta.setStyleSheet("font-size: 11px; color: #94a3b8; border: none;")
        pv_text.addWidget(self.lbl_pv_name)
        pv_text.addWidget(self.lbl_pv_meta)
        pv_lay.addWidget(self.lbl_avatar)
        pv_lay.addLayout(pv_text, 1)
        lay.addWidget(self.preview_card)

        row_meta = QGridLayout()
        row_meta.setHorizontalSpacing(8)
        self.edt_name = QLineEdit()
        self.edt_name.setPlaceholderText("(Tự điền theo YouTube)")
        self.edt_name.textEdited.connect(lambda _: setattr(self, "_user_edited_name", True))
        self.edt_notes = QLineEdit()
        self.edt_notes.setPlaceholderText("Ghi chú chủ đề (tùy chọn)...")
        row_meta.addWidget(_labeled("Tên kênh", self.edt_name), 0, 0)
        row_meta.addWidget(_labeled("Ghi chú", self.edt_notes), 0, 1)
        row_meta.setColumnStretch(0, 3)
        row_meta.setColumnStretch(1, 2)
        lay.addLayout(row_meta)
        self.copy_last_motif = QCheckBox("Sao chép cấu hình kênh vừa chỉnh làm mẫu cho kênh mới")
        lay.addWidget(self.copy_last_motif)

        bot = QHBoxLayout()
        bot.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("✅ Thêm & Setup Motip")
        btn_ok.setProperty("class", "btn-success")
        btn_ok.clicked.connect(self._validate)
        bot.addWidget(btn_cancel)
        bot.addWidget(btn_ok)
        lay.addLayout(bot)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(320)
        self._debounce.timeout.connect(self._trigger_fetch_now)
        self.edt_url.textChanged.connect(self._on_url_changed)
        self.edt_url.setFocus()

    def _on_url_changed(self, text: str) -> None:
        raw = text.strip()
        if not raw:
            self._debounce.stop()
            self.lbl_pv_name.setText("Chưa nhập link YouTube")
            self.lbl_pv_meta.setText("Dán link phía trên — tự động nhận diện Tên kênh, @handle & Avatar...")
            self.lbl_avatar.setPixmap(QPixmap())
            self.lbl_avatar.setText("📺")
            return
        if "youtube.com" in raw.lower() or "youtu.be" in raw.lower() or raw.startswith("@") or raw.startswith("UC"):
            self._debounce.start()

    def _trigger_fetch_now(self) -> None:
        raw = self.edt_url.text().strip()
        if not raw or raw == self._last_queried_url:
            return
        self._last_queried_url = raw
        self.btn_fetch.setEnabled(False)
        self.btn_fetch.setText("⏳...")
        self.lbl_pv_name.setText("⏳ Đang nhận diện kênh YouTube...")
        self.lbl_pv_meta.setText(raw)

        def _task() -> dict[str, str]:
            from core.channel_avatar import fetch_channel_info_and_avatar
            return fetch_channel_info_and_avatar(raw)

        self._fetch_worker = _AsyncTaskWorker(_task, self)
        self._fetch_worker.done.connect(self._on_fetch_done)
        self._fetch_worker.start()

    def _on_fetch_done(self, info: object, err: str = "") -> None:
        self.btn_fetch.setEnabled(True)
        self.btn_fetch.setText("🔍 Lấy")
        if err:
            self.lbl_pv_name.setText("⚠️ Không kết nối được YouTube")
            self.lbl_pv_meta.setText(str(err)[:120])
            return
        data = info if isinstance(info, dict) else {}
        self._fetched_info = data
        ch_name = str(data.get("channel_name") or "").strip()
        handle = str(data.get("handle") or "").strip()
        ch_id = str(data.get("channel_id") or "").strip()
        canon_url = str(data.get("channel_url") or "").strip()
        av_path = str(data.get("avatar_path") or "").strip()

        if ch_name:
            self.lbl_pv_name.setText(f"✅ {ch_name}")
            if not self._user_edited_name or not self.edt_name.text().strip():
                self.edt_name.setText(ch_name)
                self._user_edited_name = False
        else:
            self.lbl_pv_name.setText("⚠️ Không đọc được tên kênh tự động")

        meta_parts = [p for p in (handle, ch_id, canon_url) if p]
        self.lbl_pv_meta.setText(" · ".join(meta_parts[:2]) if meta_parts else "Kiểm tra lại link hoặc gõ tên kênh.")

        if av_path and Path(av_path).is_file():
            ic = ReviewVideoV2Window._make_circle_icon(av_path, size=46)
            if ic is not None and not ic.isNull():
                self.lbl_avatar.setText("")
                self.lbl_avatar.setPixmap(ic.pixmap(46, 46))

    def get_normalized_url(self) -> str:
        canon = str(self._fetched_info.get("channel_url") or "").strip()
        return canon or self.edt_url.text().strip()

    def _validate(self) -> None:
        raw = self.edt_url.text().strip()
        if not raw and not self.edt_name.text().strip():
            QMessageBox.warning(self, "Thiếu link YouTube", "Vui lòng dán link kênh hoặc @handle YouTube!")
            return
        if raw and not self.edt_name.text().strip():
            try:
                from core.channel_avatar import fetch_channel_info_and_avatar
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                info = fetch_channel_info_and_avatar(raw)
                self._fetched_info = info
                if info.get("channel_name"):
                    self.edt_name.setText(info["channel_name"])
            except Exception:
                pass
            finally:
                QApplication.restoreOverrideCursor()
        if not self.edt_name.text().strip():
            from core.channel_avatar import normalize_youtube_channel_input
            norm = normalize_youtube_channel_input(raw)
            fallback = (norm.get("handle") or norm.get("channel_id") or "").lstrip("@")
            if fallback:
                self.edt_name.setText(fallback)
            else:
                QMessageBox.warning(self, "Thiếu tên kênh", "Không tự nhận diện được tên kênh — hãy nhập tên kênh!")
                return
        if self._fetch_worker is not None and self._fetch_worker.isRunning():
            self._fetch_worker.wait(1500)
        self.accept()


def _music_controls():
    """One independent set of controls per narration mode, even before saving."""
    row = QWidget()
    mix_row = QHBoxLayout(row)
    mix_row.setContentsMargins(0, 0, 0, 0)
    mix_row.setSpacing(10)
    mix_row.addWidget(QLabel("Nhạc nền"))
    music = QComboBox()
    for label, value in (("Tự chọn theo nội dung", "auto"), ("Kể chuyện", "story"),
                         ("Êm dịu", "calm"), ("Sôi động", "drive"), ("Tắt", "off")):
        music.addItem(label, value)
    music.setToolTip("Nhạc tự tạo có sẵn trong tool. Nhạc tự hạ khi có lời đọc.")
    mix_row.addWidget(music)
    trim = _clean_spin(QSpinBox(), max_w=85)
    trim.setRange(-16, 4)
    trim.setSuffix(" dB")
    trim.setToolTip("Chỉnh riêng độ lớn nhạc nền. Mức mặc định là -2 dB.")
    music.currentIndexChanged.connect(
        lambda _index: trim.setEnabled(music.currentData() != 'off'))
    mix_row.addWidget(trim)
    effects = QCheckBox("Hiệu ứng theo cảnh")
    effects.setToolTip("Thêm âm thanh chuyển cảnh và chuyển động theo hình ảnh đã phân tích.")
    mix_row.addWidget(effects)
    mix_row.addStretch()
    return row, music, trim, effects


def _subtitle_preference(cfg: dict[str, Any]) -> bool:
    # Older Motifs stored the Thu Gọn switch separately from the Studio checkbox.
    mode = str(cfg.get("subtitle_mode") or "original").strip().lower()
    return mode != "off" and bool((cfg.get("frame_sub") or {}).get("sub_enabled", True))


def _motif_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = merge_account_config(raw)
    enabled = _subtitle_preference(cfg)
    cfg["frame_sub"]["sub_enabled"] = enabled
    cfg["subtitle_mode"] = "original" if enabled else "off"
    return cfg


# ======================================================================
# DIALOG 2: COMPACT 0-SCROLL CHANNEL MOTIF DIALOG (AUTOTT PATTERN)
# ======================================================================
class ChannelMotifDialog(QDialog):
    """AutoTT-style Motif Dialog — 1 cửa sổ 2 tab: (1) Thông tin kênh & Chế độ dựng, (2) Khung Hình · Part · Sub · HDR (nhúng Studio)."""

    def __init__(self, channel: dict[str, Any], parent=None):
        super().__init__(parent)
        self.channel = channel
        self.cfg = _motif_config(channel["config"])
        self.frame_sub = self.cfg["frame_sub"]
        # A temporary mode switch can be undone until the user saves the Motif.
        self._subtitles_before_chop = True if self.cfg["work_mode"] == "fast_chop" else None
        self.setWindowTitle(f"⚙️ Cấu Hình Motip Kênh — {channel['name']}")
        self.resize(1080, 760)
        self.setMinimumSize(940, 660)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)

        # ═══ TAB 1: THÔNG TIN KÊNH + CHẾ ĐỘ DỰNG ═══
        page_main = QWidget()
        lay_main = QVBoxLayout(page_main)
        lay_main.setContentsMargins(8, 8, 8, 8)
        lay_main.setSpacing(8)

        # ── 1. THÔNG TIN KÊNH (1 hàng gọn) ──
        gb_info = QGroupBox("📺 1. Thông Tin Kênh YouTube")
        g_info = QGridLayout(gb_info)
        g_info.setContentsMargins(8, 10, 8, 6)
        g_info.setHorizontalSpacing(8)
        self.edt_name = QLineEdit(channel["name"])
        self.edt_url = QLineEdit(str(channel.get("youtube_url") or ""))
        self.edt_notes = QLineEdit(str(channel.get("notes") or ""))
        self.edt_notes.setPlaceholderText("Ghi chú...")
        g_info.addWidget(_labeled("Tên kênh", self.edt_name), 0, 0)
        g_info.addWidget(_labeled("Link / @Handle", self.edt_url), 0, 1)
        g_info.addWidget(_labeled("Ghi chú", self.edt_notes), 0, 2)
        members = channel.get("members") or []
        self.edt_extra_youtube_urls = QPlainTextEdit()
        self.edt_extra_youtube_urls.setPlainText('\n'.join(
            str(m.get("youtube_url") or "") for m in members if m["id"] != channel.get("id")))
        self.edt_extra_youtube_urls.setPlaceholderText("Dán thêm link kênh YouTube hoặc @handle, mỗi dòng một kênh")
        self.edt_extra_youtube_urls.setFixedHeight(58)
        self.edt_extra_youtube_urls.setToolTip("Các link trong ô này dùng chung nick TikTok và Motip của kênh đang mở. Xóa một dòng để bỏ link đó khỏi nhóm.")
        g_info.addWidget(_labeled("Thêm link YouTube vào kênh này · Dùng chung nick và Motip", self.edt_extra_youtube_urls), 1, 0, 1, 3)
        g_info.setColumnStretch(0, 2)
        g_info.setColumnStretch(1, 3)
        g_info.setColumnStretch(2, 2)
        lay_main.addWidget(gb_info)

        # ── 2. CHẾ ĐỘ & THÔNG SỐ DỰNG (Tự ẩn mục thừa theo chế độ) ──
        gb_mode = QGroupBox("🎬 2. Chế Độ Dựng & Thông Số")
        gm = QVBoxLayout(gb_mode)
        gm.setContentsMargins(8, 10, 8, 8)
        gm.setSpacing(6)

        r_top = QGridLayout()
        r_top.setHorizontalSpacing(8)
        self.cmb_mode = _compact_combo(QComboBox())
        self.cmb_mode.addItem("🎙️ Review AI (Kể Chuyện Bám Sát Video)", "review")
        self.cmb_mode.addItem("✂️ Thu Gọn Video Gốc (100% tiếng gốc)", "condense")
        self.cmb_mode.addItem("🎬 Phóng Sự 50/50 (AI + tiếng gốc)", "documentary")
        self.cmb_mode.addItem("⚡ Băm Nhanh (Giữ tiếng gốc · AI tạo hashtag)", "fast_chop")
        self.cmb_mode.addItem("🎬 Action Story AI (Kể chuyện hành động liên tục)", "action_story")

        self.cmb_export = _compact_combo(QComboBox())
        self._normal_auto_up_label = "🚀 Render MP4 GPU ➔ Auto-Up cuốn chiếu"
        self.cmb_export.addItem(self._normal_auto_up_label, "mp4_auto_up")
        self.cmb_export.addItem("🎬 Chỉ Render MP4 GPU (Cất kho)", "mp4_only")
        self.cmb_export.addItem("📦 Xuất CapCut PC Draft", "capcut_draft")

        r_top.addWidget(_labeled("Chế độ dựng", self.cmb_mode), 0, 0)
        r_top.addWidget(_labeled("Đầu ra", self.cmb_export), 0, 1)
        r_top.setColumnStretch(0, 1)
        r_top.setColumnStretch(1, 1)
        gm.addLayout(r_top)

        self.lbl_action_story = QLabel(
            "Mỗi Part dài hơn 01:30 sau tốc độ. AI mở bằng cảnh nổi bật và kể liên tục. "
            "Chỉ xuất MP4 để kiểm tra thời lượng, chưa hỗ trợ CapCut Draft."
        )
        self.lbl_action_story.setWordWrap(True)
        self.lbl_action_story.setStyleSheet("color: #6ee7b7;")
        gm.addWidget(self.lbl_action_story)

        r_nums = QGridLayout()
        self._number_layout = r_nums
        r_nums.setHorizontalSpacing(8)
        self.spn_pct = _clean_spin(QSpinBox())
        self.spn_pct.setRange(3, 100)
        self.spn_pct.setSuffix("%")

        self.spn_auto_extra = _clean_spin(QSpinBox())
        self.spn_auto_extra.setRange(0, 15)
        self.spn_auto_extra.setSpecialValueText("0 (Tắt)")
        self.spn_auto_extra.setPrefix("+")
        self.spn_auto_extra.setSuffix(" vid")

        self.spn_parts = _clean_spin(QSpinBox())
        self.spn_parts.setRange(0, 10)
        self.spn_parts.setSpecialValueText("0 (Tắt)")

        self.spn_speed = _clean_spin(QDoubleSpinBox())
        self.spn_speed.setRange(0.75, 2.00)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setSuffix("x")

        self.spn_vol = _clean_spin(QSpinBox())
        self.spn_vol.setRange(20, 1000)
        self.spn_vol.setSingleStep(20)
        self.spn_vol.setSuffix("%")

        self.spn_trim_start = _clean_spin(QSpinBox())
        self.spn_trim_start.setRange(0, 300)
        self.spn_trim_start.setSuffix("s")

        self.spn_trim_end = _clean_spin(QSpinBox())
        self.spn_trim_end.setRange(0, 300)
        self.spn_trim_end.setSuffix("s")

        self._bx_pct = _labeled("Thời lượng", self.spn_pct, "Tỷ lệ thời lượng thành phẩm so với gốc (chuẩn V1)")
        self._bx_extra = _labeled("Gom cùng kênh", self.spn_auto_extra, "0 = Chỉ chạy link dán; >0 = Giữ Link #1 làm Hook rồi tự gom thêm +N video cùng kênh (chuẩn V1)")
        self._bx_parts = _labeled("Chia Part (>=1p10s)", self.spn_parts, "0 = Xuất 1 video; >=2 = Chia Part tự khóa cứng mỗi Part >= 1 phút 10 giây chuẩn BKT!")
        self._parts_label = self._bx_parts.findChild(QLabel)
        self._normal_parts_label = self._parts_label.text()
        self._normal_parts_tip = self.spn_parts.toolTip()
        self._parts_before_story: int | None = None
        self._story_parts: int | None = None
        self._bx_speed = _labeled("Tốc độ", self.spn_speed)
        self._bx_vol = _labeled("Âm lượng", self.spn_vol)
        self._bx_ts = _labeled("Cắt đầu", self.spn_trim_start, "Băm Nhanh: cắt bỏ N giây đầu")
        self._bx_te = _labeled("Cắt đuôi", self.spn_trim_end, "Băm Nhanh: cắt bỏ N giây cuối")

        for idx, bx in enumerate((self._bx_pct, self._bx_extra, self._bx_ts, self._bx_te, self._bx_parts, self._bx_speed, self._bx_vol)):
            r_nums.addWidget(bx, 0, idx)
            r_nums.setColumnStretch(idx, 1)
        gm.addLayout(r_nums)

        # Voice row (100% real Review V1 Markets + CapCut & GPT-SoVITS Voice Catalog + Preview & GSV Manager!)
        self._voice_box = QWidget()
        vg = QGridLayout(self._voice_box)
        vg.setContentsMargins(0, 0, 0, 0)
        vg.setHorizontalSpacing(8)
        self.cmb_lang = _compact_combo(QComboBox())
        for l_lbl, l_val in (
            ("🇺🇸 [US] English (en-US)", "en-US"),
            ("🇬🇧 [UK] English (en-GB)", "en-GB"),
            ("🇻🇳 [VN] Tiếng Việt (vi-VN)", "vi-VN"),
            ("🇯🇵 [JP] 日本語 (ja-JP)", "ja-JP"),
            ("🇨🇳 [CN] 中文 (zh-CN)", "zh-CN"),
            ("🇰🇷 [KR] 한국어 (ko-KR)", "ko-KR"),
            ("🇪🇸 [ES] Español (es-ES)", "es-ES"),
            ("🇩🇪 [DE] Deutsch (de-DE)", "de-DE"),
            ("🇫🇷 [FR] Français (fr-FR)", "fr-FR"),
            ("🇹🇭 [TH] ไทย (th-TH)", "th-TH"),
            ("🇮🇩 [ID] Bahasa (id-ID)", "id-ID"),
            ("🇧🇷 [BR] Português (pt-BR)", "pt-BR"),
        ):
            self.cmb_lang.addItem(l_lbl, l_val)
        self.cmb_vprov = _compact_combo(QComboBox())
        self.cmb_vprov.addItem("🎙️ CapCut TTS", "capcut")
        self.cmb_vprov.addItem("🧬 Tự Train (GPT-SoVITS)", "gptsovits")
        self.cmb_voice = _compact_combo(QComboBox())

        v_act_w = QWidget()
        v_act_h = QHBoxLayout(v_act_w)
        v_act_h.setContentsMargins(0, 0, 0, 0)
        v_act_h.setSpacing(4)
        v_act_h.addWidget(self.cmb_voice, 1)
        self.btn_preview_v = QPushButton("▶")
        self.btn_preview_v.setFixedWidth(30)
        self.btn_preview_v.setToolTip("Nghe thử giọng đọc đang chọn (chuẩn Review V1)")
        self.btn_preview_v.clicked.connect(self._preview_selected_voice)
        self.btn_gsv_mgr = QPushButton("🧬")
        self.btn_gsv_mgr.setFixedWidth(30)
        self.btn_gsv_mgr.setToolTip("Mở Kho Giọng / Train GPT-SoVITS 1-Click (chuẩn Review V1)")
        self.btn_gsv_mgr.clicked.connect(self._open_gptsovits_studio)
        v_act_h.addWidget(self.btn_preview_v)
        v_act_h.addWidget(self.btn_gsv_mgr)

        vg.addWidget(_labeled("Thị trường & Ngôn ngữ", self.cmb_lang), 0, 0)
        vg.addWidget(_labeled("Nguồn giọng", self.cmb_vprov), 0, 1)
        vg.addWidget(_labeled("Giọng đọc (kho thật V1)", v_act_w), 0, 2)
        vg.setColumnStretch(0, 2)
        vg.setColumnStretch(1, 1)
        vg.setColumnStretch(2, 3)
        gm.addWidget(self._voice_box)

        # Mode-specific controls and the shared post caption.
        eg = QHBoxLayout()
        eg.setSpacing(8)
        self.cmb_hook = _compact_combo(QComboBox())
        self.cmb_hook.addItem("Không dùng Hook", "none")
        self.cmb_hook.addItem("Chỉ đầu video", "start_only")
        self.cmb_hook.addItem("Chỉ giữa video", "middle_only")
        self.cmb_hook.addItem("Đầu + Giữa video", "start_and_middle")

        self.cmb_sub_mode = _compact_combo(QComboBox())
        self.cmb_sub_mode.addItem("Giữ ngôn ngữ gốc", "original")
        self.cmb_sub_mode.addItem("Tắt phụ đề", "off")

        self._bx_hook = _labeled("Hook giữ chân", self.cmb_hook)
        self._bx_subm = _labeled("Phụ đề Thu Gọn", self.cmb_sub_mode, SOURCE_SUBTITLE_TIP)
        self.edt_review_angle = QLineEdit(str(self.cfg.get('review_angle') or ''))
        self.edt_review_angle.setMaxLength(280)
        self.edt_review_angle.setPlaceholderText('Tự đổi góc kể')
        self.edt_review_angle.setToolTip('Để trống để thay đổi góc kể theo lịch sử. Có thể gợi ý góc kể và giọng văn, ví dụ giải thích từ góc nhìn người trong cuộc.')
        self._bx_angle = _labeled('Góc kể Review', self.edt_review_angle)
        eg.addWidget(self._bx_hook, 2)
        eg.addWidget(self._bx_subm, 2)
        eg.addWidget(self._bx_angle, 3)
        eg.addWidget(QLabel("Bài đăng dùng tiêu đề gốc và hashtag do AI tạo."))
        gm.addLayout(eg)

        # Compact switches strip
        chk_row = QHBoxLayout()
        chk_row.setSpacing(12)
        self.chk_auto_voice = QCheckBox("AI chọn giọng")
        self.chk_keep_orig = QCheckBox("Âm gốc lọc giọng")
        self.chk_keep_orig.setToolTip(
            "Chỉ lấy tiếng môi trường ở đoạn không phát hiện giọng gốc, giảm thêm khi có lời đọc. "
            "Không tách được nhạc có sẵn trong nguồn. Các đoạn thoại chèn theo Hook được giữ riêng."
        )
        self.spn_orig_pct = _clean_spin(QSpinBox(), max_w=54)
        self.spn_orig_pct.setRange(0, 100)
        self.spn_orig_pct.setSuffix("%")
        self.chk_keep_orig.toggled.connect(self.spn_orig_pct.setEnabled)
        self.chk_mirror = QCheckBox("🪞 Lật gương")
        self.chk_max_q = QCheckBox("✨ AI Max Quality")
        chk_row.addWidget(self.chk_auto_voice)
        chk_row.addWidget(self.chk_keep_orig)
        chk_row.addWidget(self.spn_orig_pct)
        self.chk_story_orig = QCheckBox("Âm gốc lọc giọng")
        self.chk_story_orig.setToolTip(
            "Chỉ dùng tiếng môi trường ở đoạn không phát hiện lời gốc. "
            "Bộ lọc không tách nhạc có sẵn trong video nguồn."
        )
        self.spn_story_orig = _clean_spin(QSpinBox(), max_w=65)
        self.spn_story_orig.setRange(0, 100)
        self.spn_story_orig.setSuffix("%")
        self.chk_story_orig.toggled.connect(self.spn_story_orig.setEnabled)
        chk_row.addWidget(self.chk_story_orig)
        chk_row.addWidget(self.spn_story_orig)
        chk_row.addWidget(self.chk_mirror)
        chk_row.addWidget(self.chk_max_q)
        chk_row.addStretch()
        gm.addLayout(chk_row)

        self._review_sound, self.cmb_review_music, self.spn_review_trim, self.chk_review_fx = _music_controls()
        self._story_sound, self.cmb_story_music, self.spn_story_trim, self.chk_story_fx = _music_controls()
        self.cmb_story_music.setItemText(self.cmb_story_music.findData('auto'), 'Tự đổi theo cảnh')
        self.cmb_story_music.setToolTip(
            'Tự đổi theo cảnh chọn nhạc theo diễn biến và hạ âm lượng khi có lời đọc. '
            'Chọn một phong cách khác để giữ cùng một bản nhạc suốt Part.'
        )
        gm.addWidget(self._story_sound)
        gm.addWidget(self._review_sound)
        lay_main.addWidget(gb_mode)
        lay_main.addStretch()
        self.tabs.addTab(page_main, "📺 Kênh & Chế độ dựng")

        # ═══ TAB 2: KHUNG HÌNH, TIÊU ĐỀ & PART, SUB NHẢY & MÀU HDR (STUDIO NHÚNG) ═══
        page_vis = QWidget()
        vis_lay = QVBoxLayout(page_vis)
        vis_lay.setContentsMargins(8, 8, 8, 8)
        vis_lay.setSpacing(6)

        quick_bar = QWidget()
        gv = QHBoxLayout(quick_bar)
        gv.setContentsMargins(0, 0, 0, 0)
        gv.setSpacing(8)

        self.chk_q_title = QCheckBox("Tiêu đề gốc")
        self.chk_q_part = QCheckBox("Part")
        self.chk_q_sub = QCheckBox("Phụ đề gốc")
        self.chk_q_sub.setToolTip(SOURCE_SUBTITLE_TIP)
        self.chk_q_hdr = QCheckBox("HDR")
        for ck in (self.chk_q_title, self.chk_q_part, self.chk_q_sub, self.chk_q_hdr):
            ck.toggled.connect(self._on_quick_visual_toggled)
            gv.addWidget(ck)

        self.lbl_vis_summary = QLabel("")
        self.lbl_vis_summary.setStyleSheet(
            "color: #38bdf8; background: #0c1824; border: 1px solid #1e3a5f; border-radius: 4px; padding: 2px 7px; font-weight: 700; font-size: 11px;"
        )
        gv.addWidget(self.lbl_vis_summary)
        gv.addStretch()
        vis_lay.addWidget(quick_bar)

        self.studio = CapCutFrameSubStudioWidget(
            self.frame_sub,
            account_label=channel["name"],
            parent=page_vis,
            show_save_button=False,
        )
        self.studio.configChanged.connect(self._on_studio_config_changed)
        vis_lay.addWidget(self.studio, 1)
        self.tabs.addTab(page_vis, "🎨 Khung Hình · Part · Sub · HDR")

        # Footer (luôn hiển thị ở cả 2 tab)
        bot = QHBoxLayout()
        bot.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setMinimumWidth(80)
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("💾 Lưu Motip Kênh")
        btn_save.setProperty("class", "btn-success")
        btn_save.setMinimumHeight(28)
        btn_save.setMinimumWidth(140)
        btn_save.clicked.connect(self._on_save)
        bot.addWidget(btn_cancel)
        bot.addWidget(btn_save)
        lay.addLayout(bot)

        self.cmb_lang.currentIndexChanged.connect(lambda _: self._populate_real_v1_voices())
        self.cmb_vprov.currentIndexChanged.connect(lambda _: self._populate_real_v1_voices())
        self.chk_auto_voice.toggled.connect(lambda _: self._sync_voice_enabled_state())
        self.edt_name.textChanged.connect(self._sync_studio_account_label)
        self._load_values()
        self.cmb_sub_mode.currentIndexChanged.connect(
            lambda _: self.chk_q_sub.setChecked(self.cmb_sub_mode.currentData() == "original")
        )
        self.cmb_mode.currentIndexChanged.connect(lambda _: self._sync_mode_ui())

    def _populate_real_v1_voices(self, desired_voice_id: str = "") -> None:
        prov = str(self.cmb_vprov.currentData() or "capcut").strip().lower()
        is_gsv = (prov == "gptsovits")
        cur_vid = desired_voice_id or str(self.cmb_voice.currentData() or self.cfg.get("voice_id") or "").strip()
        self.btn_gsv_mgr.setVisible(is_gsv)
        self.chk_auto_voice.setVisible(not is_gsv and str(self.cmb_mode.currentData() or "review") not in ("fast_chop", "condense"))

        self.cmb_voice.blockSignals(True)
        self.cmb_voice.clear()
        match_idx = 0
        if is_gsv:
            try:
                from core.gptsovits_voices import list_gptsovits_voices

                gsv_list = list_gptsovits_voices()
                for i, v in enumerate(gsv_list):
                    tag = "✅" if v.get("ready") else ("☁️" if v.get("drive_url") else "⚠️")
                    self.cmb_voice.addItem(f"{tag} {v['name']} [{v['language']}]", v["id"])
                    if cur_vid and v["id"] == cur_vid:
                        match_idx = i
            except Exception:
                pass
            if self.cmb_voice.count() == 0:
                self.cmb_voice.addItem("(Chưa có giọng — bấm 🧬 để thêm/train)", "")
        else:
            try:
                from core.voice_engine import list_capcut_voices

                loc = str(self.cmb_lang.currentData() or "en-US")
                voices = list_capcut_voices(locale=loc)
                for i, v in enumerate(voices):
                    self.cmb_voice.addItem(f"{v['name']} ({v['id']})", v["id"])
                    if cur_vid and v["id"] == cur_vid:
                        match_idx = i
            except Exception:
                pass
            if self.cmb_voice.count() == 0:
                self.cmb_voice.addItem("Jessie (DiT_en_female_jessie)", "DiT_en_female_jessie")
        self.cmb_voice.setCurrentIndex(match_idx)
        self.cmb_voice.blockSignals(False)
        self._sync_voice_enabled_state()

    def _sync_voice_enabled_state(self) -> None:
        prov = str(self.cmb_vprov.currentData() or "capcut").strip().lower()
        manual_ok = (prov == "gptsovits") or (not self.chk_auto_voice.isChecked())
        self.cmb_voice.setEnabled(manual_ok)
        self.btn_preview_v.setEnabled(manual_ok and bool(self.cmb_voice.currentData()))

    def _preview_selected_voice(self) -> None:
        vid = str(self.cmb_voice.currentData() or "").strip()
        if not vid:
            return
        prov = str(self.cmb_vprov.currentData() or "capcut").strip().lower()
        loc = str(self.cmb_lang.currentData() or "en-US")
        self.btn_preview_v.setEnabled(False)
        self.btn_preview_v.setText("⏳")

        def _task() -> str:
            import tempfile
            from core.voice_engine import VoiceEngine

            samples = {
                "vi": "Xin chào, đây là giọng đọc thử nghiệm chuẩn Review Video Pro.",
                "ja": "こんにちは、これはテスト音声です。",
                "zh": "你好，这是测试语音。",
                "ko": "안녕하세요, 테스트 음성입니다.",
            }
            txt = samples.get(loc.split("-")[0].lower(), "Wait until you see what happens in the very next scene.")
            out_wav = os.path.join(tempfile.gettempdir(), f"v2_voice_prev_{os.getpid()}.wav")
            VoiceEngine(voice_id=vid, provider=prov).synthesize_text(txt, out_wav)
            return out_wav

        def _done(wav_p: object, err: str = "") -> None:
            self.btn_preview_v.setText("▶")
            self._sync_voice_enabled_state()
            if err or not wav_p or not os.path.isfile(str(wav_p)):
                QMessageBox.warning(self, "Nghe thử giọng", f"⚠️ {err or 'Không tạo được file nghe thử.'}")
                return
            try:
                import winsound
                winsound.PlaySound(str(wav_p), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception:
                os.startfile(str(wav_p))

        self._pv_worker = _AsyncTaskWorker(_task, self)
        self._pv_worker.done.connect(_done)
        self._pv_worker.start()

    def _open_gptsovits_studio(self) -> None:
        try:
            from studios.gptsovits_dialog import GPTSoVITSManagerDialog

            dlg = GPTSoVITSManagerDialog(self)
            dlg.exec()
            self._populate_real_v1_voices()
        except Exception as exc:
            QMessageBox.warning(self, "GPT-SoVITS", f"⚠️ Không mở được bảng GPT-SoVITS: {exc}")

    def _load_values(self) -> None:
        c = self.cfg
        mi = self.cmb_mode.findData(c.get("work_mode", "review"))
        if mi >= 0:
            self.cmb_mode.setCurrentIndex(mi)
        ei = self.cmb_export.findData(c.get("export_mode", "mp4_auto_up"))
        if self.cmb_mode.currentData() == "action_story" and (ei < 0 or not c.get("export_mode")):
            ei = self.cmb_export.findData("mp4_only")
        if ei >= 0:
            self.cmb_export.setCurrentIndex(ei)
        self.cmb_lang.blockSignals(True)
        self.cmb_vprov.blockSignals(True)
        li = self.cmb_lang.findData(c.get("country_locale", "en-US"))
        if li >= 0:
            self.cmb_lang.setCurrentIndex(li)
        vpi = self.cmb_vprov.findData(c.get("voice_provider", "capcut"))
        if vpi >= 0:
            self.cmb_vprov.setCurrentIndex(vpi)
        self.cmb_lang.blockSignals(False)
        self.cmb_vprov.blockSignals(False)

        self.chk_auto_voice.blockSignals(True)
        self.chk_auto_voice.setChecked(bool(c.get("auto_voice_by_ai", True)))
        self.chk_auto_voice.blockSignals(False)
        self._populate_real_v1_voices(desired_voice_id=str(c.get("voice_id") or "DiT_en_female_jessie"))

        self.spn_pct.setValue(int(c.get("duration_percent", 30)))
        self.spn_auto_extra.setValue(int(c.get("auto_channel_extra_count", 0)))
        self.spn_parts.setValue(int(c.get("split_parts", 2)))
        self.spn_speed.setValue(float(c.get("final_speed", 1.20)))
        self.spn_vol.setValue(int(c.get("final_volume_pct", 1000)))
        self.spn_trim_start.setValue(int(c.get("trim_start_sec", 5)))
        self.spn_trim_end.setValue(int(c.get("trim_end_sec", 10)))

        raw_h = str(c.get("hook_placement") or "middle_only")
        if raw_h == "off":
            raw_h = "none"
        hi = self.cmb_hook.findData(raw_h)
        if hi >= 0:
            self.cmb_hook.setCurrentIndex(hi)
        self.edt_review_angle.setText(str(c.get("review_angle") or ""))

        from core.review_soundtrack import settings as music_settings, story_original_pct
        for prefix, music, trim, effects in (
                ('review', self.cmb_review_music, self.spn_review_trim, self.chk_review_fx),
                ('action', self.cmb_story_music, self.spn_story_trim, self.chk_story_fx)):
            mix = music_settings(c, prefix)
            music.setCurrentIndex(music.findData(mix['style']))
            trim.setValue(mix['trim_db'])
            trim.setEnabled(mix['style'] != 'off')
            effects.setChecked(mix['effects'])
        self.chk_story_orig.setChecked(bool(c.get('action_keep_original_audio', False)))
        self.spn_story_orig.setValue(story_original_pct(c))
        self.spn_story_orig.setEnabled(self.chk_story_orig.isChecked())
        self.chk_keep_orig.setChecked(bool(c.get("keep_original_audio", False)))
        self.spn_orig_pct.setValue(int(c.get("original_audio_volume_pct", 15)))
        self.spn_orig_pct.setEnabled(self.chk_keep_orig.isChecked())
        self.chk_mirror.setChecked(bool(c.get("random_mirror", True)))
        self.chk_max_q.setChecked(bool(c.get("max_quality_ai", True)))

        self._sync_quick_visual_checks()
        self._sync_mode_ui()

    def _current_frame_sub(self) -> dict[str, Any]:
        studio = getattr(self, "studio", None)
        if studio is not None:
            try:
                return studio.get_config()
            except Exception:
                pass
        return self.frame_sub

    def _sync_quick_visual_checks(self, fs: dict[str, Any] | None = None) -> None:
        if not isinstance(fs, dict):
            fs = self._current_frame_sub()
        for ck, key, dflt in (
            (self.chk_q_title, "show_part_header", True),
            (self.chk_q_part, "show_part_badge", True),
            (self.chk_q_sub, "sub_enabled", True),
            (self.chk_q_hdr, "color_enabled", True),
        ):
            ck.blockSignals(True)
            ck.setChecked(bool(fs.get(key, dflt)))
            ck.blockSignals(False)
        sub_mode = "original" if self.chk_q_sub.isChecked() else "off"
        self.cmb_sub_mode.setCurrentIndex(self.cmb_sub_mode.findData(sub_mode))
        ar = fs.get("aspect_ratio", "9:16")
        bg = background_label(fs)
        hdr = int(fs.get("hdr_strength", 0))
        cc_txt = ""
        try:
            cc_id = str(fs.get("capcut_filter") or "").strip()
            if cc_id and bool(fs.get("color_enabled", True)):
                from core import capcut_lut_filters
                cc_info = capcut_lut_filters.get_filter_info(cc_id)
                cc_name = (cc_info or {}).get("name") or f"Filter {cc_id}"
                _cc_i = fs.get("capcut_filter_intensity", 100)
                cc_txt = f" · Lọc CapCut: {cc_name} {int(100 if _cc_i is None else _cc_i)}%"
        except Exception:
            cc_txt = ""
        self.lbl_vis_summary.setText(f"{ar} · {bg} · HDR {hdr}%{cc_txt}")

    def _on_quick_visual_toggled(self) -> None:
        studio = getattr(self, "studio", None)
        if studio is not None:
            fs = studio.get_config()
            fs["show_part_header"] = self.chk_q_title.isChecked()
            fs["show_part_badge"] = self.chk_q_part.isChecked()
            fs["sub_enabled"] = self.chk_q_sub.isChecked()
            fs["color_enabled"] = self.chk_q_hdr.isChecked()
            self.frame_sub = copy.deepcopy(fs)
            studio.load_config(fs, account_label=self.edt_name.text().strip() or self.channel["name"])
            self._sync_quick_visual_checks(fs)
            return
        self.frame_sub["show_part_header"] = self.chk_q_title.isChecked()
        self.frame_sub["show_part_badge"] = self.chk_q_part.isChecked()
        self.frame_sub["sub_enabled"] = self.chk_q_sub.isChecked()
        self.frame_sub["color_enabled"] = self.chk_q_hdr.isChecked()
        self._sync_quick_visual_checks()

    def _on_studio_config_changed(self, cfg: dict[str, Any]) -> None:
        if not isinstance(cfg, dict):
            return
        self.frame_sub = copy.deepcopy(cfg)
        self._sync_quick_visual_checks(cfg)

    def _sync_studio_account_label(self, text: str) -> None:
        self.studio.set_account_label(text.strip() or self.channel["name"])

    def _stop_studio_preview(self) -> None:
        try:
            studio = getattr(self, "studio", None)
            canvas = getattr(studio, "canvas", None) if studio is not None else None
            if canvas is not None:
                canvas._anim_timer.stop()
                canvas._video_timer.stop()
                canvas._release_video()
        except Exception:
            pass

    def reject(self) -> None:
        self._stop_studio_preview()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_studio_preview()
        super().closeEvent(event)

    def _sync_mode_ui(self) -> None:
        m = str(self.cmb_mode.currentData() or "review")
        is_fc = m == "fast_chop"
        is_cond = m == "condense"
        is_rev = m == "review"
        is_doc = m == "documentary"
        is_story = m == "action_story"
        self.cmb_export.setItemText(
            self.cmb_export.findData("mp4_auto_up"),
            "🚀 Render MP4 GPU ➔ Auto-Up sau khi kiểm tra đủ Part" if is_story else self._normal_auto_up_label,
        )
        self.lbl_action_story.setVisible(is_story)
        for column in range(4):
            self._number_layout.setColumnStretch(column, 0 if is_story else 1)
        draft = self.cmb_export.findData("capcut_draft")
        self.cmb_export.model().item(draft).setEnabled(not is_story)
        if is_story and self._parts_before_story is None:
            self._parts_before_story = self.spn_parts.value()
            self._draft_before_story = self.cmb_export.currentIndex() == draft
            if self._draft_before_story:
                self.cmb_export.setCurrentIndex(self.cmb_export.findData("mp4_only"))
            self.spn_parts.setSpecialValueText("")
            self.spn_parts.setMinimum(1)
            if self._story_parts is not None:
                self.spn_parts.setValue(self._story_parts)
        elif not is_story and self._parts_before_story is not None:
            self._story_parts = self.spn_parts.value()
            self.spn_parts.setMinimum(0)
            self.spn_parts.setSpecialValueText("0 (Tắt)")
            self.spn_parts.setValue(self._parts_before_story)
            self._parts_before_story = None
            if self._draft_before_story:
                self.cmb_export.setCurrentIndex(draft)
        self._parts_label.setText("Số Part" if is_story else self._normal_parts_label)
        tip = "Chọn 1–10 câu chuyện độc lập, mỗi Part dài hơn 90 giây sau tốc độ." if is_story else self._normal_parts_tip
        if is_fc:
            self.spn_parts.setSpecialValueText("0 (Tự động)")
            tip = (
                "0 = Tự tính số Part. 1 = Giữ một Part. Từ 2 trở lên, tìm khoảng nghỉ âm thanh "
                "quanh mốc chia đều, tối đa lệch 30 giây hoặc 15% thời lượng trung bình mỗi Part. "
                "Mỗi Part chia ra dài hơn 70 giây sau tốc độ. Thiếu thời lượng sẽ tự giảm số Part."
            )
        elif not is_story:
            self.spn_parts.setSpecialValueText("0 (Tắt)")
        self.spn_parts.setToolTip(tip)
        self._parts_label.setToolTip(tip)
        self._bx_pct.setVisible(not is_fc and not is_story)
        self._bx_extra.setVisible(is_rev or is_cond)
        self._bx_ts.setVisible(is_fc)
        self._bx_te.setVisible(is_fc)
        self._voice_box.setVisible(not is_fc and not is_cond)
        self._bx_hook.setVisible(is_rev or is_doc)
        self._bx_subm.setVisible(is_cond)
        self.chk_q_sub.setVisible(not is_fc)
        self.chk_q_sub.setEnabled(not is_fc)
        self.tabs.setTabText(1, "🎨 Khung Hình · Part · HDR" if is_fc else "🎨 Khung Hình · Part · Sub · HDR")
        if is_fc and self._subtitles_before_chop is None:
            self._subtitles_before_chop = self.chk_q_sub.isChecked()
        self.studio.set_subtitles_available(not is_fc)
        if not is_fc and self._subtitles_before_chop is not None:
            self.studio.chk_sub.setChecked(self._subtitles_before_chop)
            self._subtitles_before_chop = None
        self._bx_angle.setVisible(is_rev)
        self._review_sound.setVisible(is_rev)
        self._story_sound.setVisible(is_story)
        self.chk_story_orig.setVisible(is_story)
        self.spn_story_orig.setVisible(is_story)
        self.spn_vol.setToolTip(
            "Khi phối âm, tool giới hạn mức tăng âm để tránh vỡ tiếng. "
            "Dùng 100% để nghe ở mức chuẩn." if is_rev or is_story else ""
        )
        is_gsv = str(self.cmb_vprov.currentData() or "capcut") == "gptsovits"
        self.chk_auto_voice.setVisible((not is_fc) and (not is_cond) and (not is_gsv))
        self.chk_keep_orig.setVisible(is_rev)
        self.spn_orig_pct.setVisible(is_rev)
        self.chk_mirror.setVisible(not is_story)
        self.chk_max_q.setVisible(not is_fc)
        self._sync_voice_enabled_state()

    def _on_save(self) -> None:
        if not self.edt_name.text().strip():
            QMessageBox.warning(self, "Thiếu tên kênh", "Vui lòng nhập tên kênh YouTube!")
            return
        self.frame_sub = self._current_frame_sub()
        self.cfg["work_mode"] = str(self.cmb_mode.currentData() or "review")
        self.cfg["export_mode"] = str(self.cmb_export.currentData() or "mp4_auto_up")
        if self.cfg["work_mode"] == "action_story" and self.cmb_export.currentData() != "mp4_auto_up":
            self.cfg["export_mode"] = "mp4_only"
        self.cfg["country_locale"] = str(self.cmb_lang.currentData() or "en-US")
        self.cfg["voice_provider"] = str(self.cmb_vprov.currentData() or "capcut")
        vdata = self.cmb_voice.currentData()
        self.cfg["voice_id"] = str(vdata if vdata else "DiT_en_female_jessie")
        self.cfg["duration_percent"] = int(self.spn_pct.value())
        self.cfg["auto_channel_extra_count"] = int(self.spn_auto_extra.value())
        self.cfg["split_parts"] = int(self.spn_parts.value())
        self.cfg["final_speed"] = round(float(self.spn_speed.value()), 2)
        self.cfg["final_volume_pct"] = int(self.spn_vol.value())
        self.cfg["trim_start_sec"] = int(self.spn_trim_start.value())
        self.cfg["trim_end_sec"] = int(self.spn_trim_end.value())
        self.cfg["hook_placement"] = str(self.cmb_hook.currentData() or "middle_only")
        self.cfg["subtitle_mode"] = "original" if self.frame_sub.get("sub_enabled", True) else "off"
        self.cfg["review_angle"] = self.edt_review_angle.text().strip()
        if self.cfg['work_mode'] == 'review':
            self.cfg['review_music'] = self.cmb_review_music.currentData()
            self.cfg['review_music_trim_db'] = self.spn_review_trim.value()
            self.cfg['review_effects'] = self.chk_review_fx.isChecked()
        elif self.cfg['work_mode'] == 'action_story':
            self.cfg['action_music'] = self.cmb_story_music.currentData()
            self.cfg['action_music_trim_db'] = self.spn_story_trim.value()
            self.cfg['action_effects'] = self.chk_story_fx.isChecked()
            self.cfg['action_keep_original_audio'] = self.chk_story_orig.isChecked()
            self.cfg['action_original_audio_volume_pct'] = self.spn_story_orig.value()
        self.cfg["auto_voice_by_ai"] = bool(self.chk_auto_voice.isChecked())
        self.cfg["keep_original_audio"] = bool(self.chk_keep_orig.isChecked())
        self.cfg["original_audio_volume_pct"] = int(self.spn_orig_pct.value())
        self.cfg["random_mirror"] = bool(self.chk_mirror.isChecked())
        self.cfg["max_quality_ai"] = bool(self.chk_max_q.isChecked())
        self.cfg["frame_sub"] = copy.deepcopy(self.frame_sub)
        clear_fast_chop_subtitles(self.cfg)
        self._stop_studio_preview()
        self.accept()


# ======================================================================
# DIALOG 3: TIKTOK BKT ACCOUNT DIALOG (CLEAN 3-TIER VPN)
# ======================================================================
class _SourceOptionDelegate(QStyledItemDelegate):
    """Keep the source name and assignment separate from its VPS statistics."""

    HOURS = Qt.ItemDataRole.UserRole + 1
    WEEK = Qt.ItemDataRole.UserRole + 2

    def sizeHint(self, option, index):
        hours = index.data(self.HOURS)
        if not hours:
            return super().sizeHint(option, index).expandedTo(QSize(0, 30))
        rows = 2 + hours.count("\n")
        return QSize(0, rows * option.fontMetrics.height() + 10)

    def paint(self, painter, option, index):
        hours = index.data(self.HOURS)
        if not hours:
            super().paint(painter, option, index)
            return
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        title, week = cell.text, index.data(self.WEEK) or ""
        cell.text = ""
        painter.save()
        try:
            cell.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, cell, painter, cell.widget)
            painter.setFont(cell.font)
            fm = cell.fontMetrics
            selected = bool(cell.state & QStyle.StateFlag.State_Selected)
            enabled = bool(cell.state & QStyle.StateFlag.State_Enabled)
            primary = cell.palette.highlightedText().color() if selected else cell.palette.text().color()
            if not enabled:
                primary = QColor("#94a3b8")
            left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            top = cell.rect.adjusted(32 if not cell.icon.isNull() else 9, 4, -9, 0)
            top.setHeight(fm.height())
            painter.setPen(primary)
            available = max(0, top.width() - fm.horizontalAdvance(week) - 10)
            painter.drawText(top, left, fm.elidedText(title, Qt.TextElideMode.ElideRight, available))
            if enabled and not selected:
                painter.setPen(QColor("#94a3b8" if week.startswith("—") else "#6ee7b7"))
            painter.drawText(top, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, week)
            if enabled and not selected:
                painter.setPen(QColor("#7dd3fc" if "UTC+7" in hours else "#94a3b8"))
            top.translate(0, 1)
            for line in hours.splitlines():
                top.translate(0, fm.height())
                painter.drawText(top, left, line)
        finally:
            painter.restore()


class BKTAccountDialog(QDialog):
    """Add / Edit a TikTok BKT account with live dual-avatar preview (TikTok Avatar + Assigned YouTube Avatar)."""

    def __init__(self, db: BKTDatabase, account: dict[str, Any] | None = None, parent=None):
        super().__init__(parent)
        self.db = db
        self.account = account
        self._tt_worker: _AsyncTaskWorker | None = None
        self._last_tt_handle: str = ""
        self._channels_by_id: dict[int, dict[str, Any]] = {}
        self._groups_by_id = {g["id"]: g for g in db.list_channel_groups()}
        self.setWindowTitle(f"👤 {'Sửa' if account else 'Thêm'} Nick TikTok BKT")
        self.setMinimumWidth(520)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        # Dual-Avatar Preview Header (TikTok Account <-- Assigned YouTube Channel)
        pv_card = QFrame()
        pv_card.setStyleSheet("QFrame { background: #101720; border: 1px solid #1e2c3a; border-radius: 7px; padding: 5px; }")
        pv_row = QHBoxLayout(pv_card)
        pv_row.setContentsMargins(6, 4, 6, 4)
        pv_row.setSpacing(8)

        self.lbl_tt_av = QLabel("🎵")
        self.lbl_tt_av.setFixedSize(40, 40)
        self.lbl_tt_av.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_tt_av.setStyleSheet("background: #16212d; border-radius: 20px; font-size: 16px; border: 1px solid #283b4e;")
        self.lbl_tt_info = QLabel("Nick TikTok\nChưa nhập")
        self.lbl_tt_info.setStyleSheet("font-size: 11.5px; font-weight: 700; color: #f8fafc; border: none;")

        lbl_arrow = QLabel("⟵")
        lbl_arrow.setStyleSheet("font-size: 15px; font-weight: 900; color: #10b981; border: none; padding: 0 4px;")

        self.lbl_yt_av = QLabel("📺")
        self.lbl_yt_av.setFixedSize(40, 40)
        self.lbl_yt_av.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_yt_av.setStyleSheet("background: #16212d; border-radius: 20px; font-size: 16px; border: 1px solid #283b4e;")
        self.lbl_yt_info = QLabel("Kênh YouTube\nChưa gán")
        self.lbl_yt_info.setStyleSheet("font-size: 11.5px; font-weight: 700; color: #38bdf8; border: none;")

        pv_row.addWidget(self.lbl_tt_av)
        pv_row.addWidget(self.lbl_tt_info, 1)
        pv_row.addWidget(lbl_arrow)
        pv_row.addWidget(self.lbl_yt_av)
        pv_row.addWidget(self.lbl_yt_info, 1)
        lay.addWidget(pv_card)

        fl = QFormLayout()
        fl.setSpacing(7)

        self.edt_name = QLineEdit(str((account or {}).get("name") or ""))
        self.edt_name.setPlaceholderText("Gõ username hoặc dán link TikTok (VD: emily.carter326)...")

        self.cmb_channel = _compact_combo(QComboBox())
        self.cmb_channel.setIconSize(QSize(22, 22))
        self.cmb_channel.setStyleSheet("QComboBox { combobox-popup: 0; }")
        self.cmb_channel.setItemDelegate(_SourceOptionDelegate(self.cmb_channel))
        self.cmb_channel.view().setUniformItemSizes(False)
        self.cmb_channel.view().setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.cmb_channel.setMaxVisibleItems(9)
        self.cmb_channel.addItem("— Chưa gán kênh YouTube nào —", 0)
        self._group_hints = {}
        parent_cache = getattr(parent, "_avatar_cache", {}) if parent is not None else {}
        for ch in db.list_channels():
            cid_i = int(ch["id"])
            self._channels_by_id[cid_i] = ch
            if ch.get("group_id"):
                continue
            st_tag = f"🟢 {ch['assigned_accounts']}" if int(ch.get("assigned_count") or 0) > 0 else "🟡 Dự bị"
            ch_key = ch["name"].strip().lower()
            ico = parent_cache.get(ch_key)
            if isinstance(ico, QIcon):
                self.cmb_channel.addItem(ico, f"{ch['name']}  [{st_tag}]", cid_i)
            else:
                self.cmb_channel.addItem(f"{ch['name']}  [{st_tag}]", cid_i)
        for group in self._groups_by_id.values():
            self.cmb_channel.addItem(f"{group['name']} ({len(group['members'])} kênh)", -int(group["id"]))
            option = self.cmb_channel.model().item(self.cmb_channel.count() - 1)
            owners = group.get("accounts") or []
            occupied = any(int(owner["id"]) != int((account or {}).get("id") or 0) for owner in owners)
            option.setEnabled(not occupied)
            self._group_hints[-int(group["id"])] = (
                f"Nhóm đã gán nick {', '.join(owner['name'] for owner in owners)}. Một nhóm YouTube chỉ gán một nick TikTok."
                if occupied else "Các nguồn YouTube trong nhóm dùng chung một nick TikTok và một Motip.")
        cur_cid = -int(account["group_id"]) if (account or {}).get("group_id") else int((account or {}).get("channel_id") or 0)
        ci = self.cmb_channel.findData(cur_cid)
        if ci >= 0:
            self.cmb_channel.setCurrentIndex(ci)

        self.edt_gpm = QLineEdit(str((account or {}).get("gpm_profile_id") or ""))
        self.edt_gpm.setPlaceholderText("UUID hoặc Tên Profile GPM Login")

        self.cmb_country = _compact_combo(QComboBox())
        self.cmb_country.addItem("— Không chọn (Random mọi VPN) —", "")
        for c_code in ("US", "UK", "DE", "FR", "ES", "IT", "CA", "AU", "JP", "KR", "SG", "BR", "MX", "NL", "PL", "SE", "TH", "VN"):
            self.cmb_country.addItem(c_code, c_code)
        init_cc = str((account or {}).get("country") or "").strip().upper()
        ci_cc = self.cmb_country.findData(init_cc)
        if ci_cc >= 0:
            self.cmb_country.setCurrentIndex(ci_cc)
        elif init_cc:
            self.cmb_country.addItem(init_cc, init_cc)
            self.cmb_country.setCurrentIndex(self.cmb_country.count() - 1)
        else:
            self.cmb_country.setCurrentIndex(0)

        self.cmb_vpn = _compact_combo(QComboBox())
        self.cmb_vpn.setEditable(True)
        self._initial_vpn = str((account or {}).get("vpn_location") or "").strip()
        self._populate_vpn_for_country(preserve_value=self._initial_vpn)
        self.cmb_country.currentIndexChanged.connect(lambda _: self._populate_vpn_for_country(preserve_value=""))

        self.cmb_status = _compact_combo(QComboBox())
        for lbl, val in (("🟢 Đang chạy (active)", "active"), ("⏸️ Tạm dừng (paused)", "paused"), ("🟡 Dự bị (backup)", "backup")):
            self.cmb_status.addItem(lbl, val)
        si = self.cmb_status.findData(str((account or {}).get("status") or "active"))
        if si >= 0:
            self.cmb_status.setCurrentIndex(si)

        self.edt_notes = QLineEdit(str((account or {}).get("notes") or ""))
        self.edt_notes.setPlaceholderText("Ghi chú nick...")

        fl.addRow("Tên Nick BKT:", self.edt_name)
        fl.addRow("Kênh / Nhóm YouTube", self.cmb_channel)
        self.lbl_source_hours = QLabel()
        self.lbl_source_hours.setStyleSheet("color: #7dd3fc;")
        self.lbl_source_week = QLabel()
        self.lbl_source_week.setStyleSheet("color: #6ee7b7;")
        stats = QHBoxLayout()
        stats.addWidget(self.lbl_source_hours, 1)
        stats.addWidget(self.lbl_source_week)
        fl.addRow("Giờ đăng (UTC+7)", stats)
        fl.addRow("GPM Profile:", self.edt_gpm)
        fl.addRow("Quốc gia:", self.cmb_country)
        fl.addRow("ExpressVPN:", self.cmb_vpn)
        fl.addRow("Trạng thái:", self.cmb_status)
        fl.addRow("Ghi chú:", self.edt_notes)
        lay.addLayout(fl)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        btns.button(QDialogButtonBox.StandardButton.Save).setText("💾 Lưu Nick")
        btns.button(QDialogButtonBox.StandardButton.Save).setProperty("class", "btn-success")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        btns.accepted.connect(self._validate)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._tt_debounce = QTimer(self)
        self._tt_debounce.setSingleShot(True)
        self._tt_debounce.setInterval(350)
        self._tt_debounce.timeout.connect(self._fetch_tt_preview)
        self.edt_name.textChanged.connect(self._on_tt_name_changed)
        self.cmb_channel.currentIndexChanged.connect(lambda _: self._sync_yt_preview())
        self._refresh_source_schedules()
        self._sync_yt_preview()
        if self.edt_name.text().strip():
            self._fetch_tt_preview()

    def _on_tt_name_changed(self, txt: str) -> None:
        from core.channel_avatar import normalize_tiktok_handle

        raw = txt.strip()
        if "tiktok.com/@" in raw.lower():
            clean_h = normalize_tiktok_handle(raw)
            if clean_h and clean_h != raw:
                self.edt_name.blockSignals(True)
                self.edt_name.setText(clean_h)
                self.edt_name.blockSignals(False)
                raw = clean_h
        if not raw:
            self._tt_debounce.stop()
            self.lbl_tt_av.setPixmap(QPixmap())
            self.lbl_tt_av.setText("🎵")
            self.lbl_tt_info.setText("Nick TikTok\nChưa nhập")
            return
        self.lbl_tt_info.setText(f"@{raw.lstrip('@')}\n⏳ Đang lấy avatar...")
        self._tt_debounce.start()

    def _fetch_tt_preview(self) -> None:
        from core.channel_avatar import fetch_tiktok_profile_info, normalize_tiktok_handle

        handle = normalize_tiktok_handle(self.edt_name.text().strip())
        if not handle or handle.lower() == self._last_tt_handle:
            return
        self._last_tt_handle = handle.lower()

        def _task():
            return fetch_tiktok_profile_info(handle)

        self._tt_worker = _AsyncTaskWorker(_task, self)
        self._tt_worker.done.connect(self._on_tt_fetched)
        self._tt_worker.start()

    def _on_tt_fetched(self, info: object, _err: str = "") -> None:
        data = info if isinstance(info, dict) else {}
        nick = str(data.get("channel_name") or "").strip()
        hd = str(data.get("handle") or f"@{self.edt_name.text().strip().lstrip('@')}").strip()
        av_p = str(data.get("avatar_path") or "").strip()
        self.lbl_tt_info.setText(f"{hd}\n{nick}" if nick and nick.lower() != hd.lstrip("@").lower() else f"{hd}\n✅ Đã nhận diện")
        if av_p and Path(av_p).is_file():
            ic = ReviewVideoV2Window._make_circle_icon(av_p, size=38)
            if ic is not None and not ic.isNull():
                self.lbl_tt_av.setText("")
                self.lbl_tt_av.setPixmap(ic.pixmap(38, 38))

    def _refresh_source_schedules(self) -> None:
        """Read the same VPS snapshot as Nick TikTok without rebuilding the selection."""
        from core.post_status import now_utc

        lookup = getattr(self.parent(), "_channel_schedule_view", None)
        now = now_utc()
        for row in range(1, self.cmb_channel.count()):
            item = self.cmb_channel.model().item(row)
            cid = self.cmb_channel.itemData(row)
            members = self._groups_by_id[-cid]["members"] if cid < 0 else [self._channels_by_id[cid]]
            sources = [(member["name"], lookup(member, now=now) if lookup else channel_schedule_view(member, {}, []))
                       for member in members]
            forecast = account_video_forecast(sources, now)
            views = [view for _, view in sources]
            week = source_week_text(views)
            hint = [self._group_hints.get(cid, ""), f"{item.text()} · {week}", forecast.text]
            if any(view.week_count is None for view in views):
                hint.append("Chưa đủ dữ liệu 7 ngày. Dấu ≥ chỉ tổng của các kênh đã có số liệu."
                            if week.startswith("≥") else "Chưa đủ dữ liệu 7 ngày từ VPS.")
            hint.append(forecast.tooltip)
            item.setData(week, _SourceOptionDelegate.WEEK)
            item.setData(forecast.wrapped_text, _SourceOptionDelegate.HOURS)
            item.setData(f"{item.text()} · {week} · {forecast.text}", Qt.ItemDataRole.AccessibleTextRole)
            item.setToolTip("\n".join(part for part in hint if part))
        self._sync_source_stats()

    def _sync_source_stats(self) -> None:
        hours = self.cmb_channel.currentData(_SourceOptionDelegate.HOURS) or "Chưa gán kênh"
        week = self.cmb_channel.currentData(_SourceOptionDelegate.WEEK) or ""
        hint = self.cmb_channel.currentData(Qt.ItemDataRole.ToolTipRole) or ""
        self.lbl_source_hours.setText(hours.removesuffix(" (UTC+7)"))
        self.lbl_source_week.setText(week)
        for widget in (self.cmb_channel, self.lbl_source_hours, self.lbl_source_week):
            widget.setToolTip(hint)

    def _sync_yt_preview(self) -> None:
        self._sync_source_stats()
        cid = int(self.cmb_channel.currentData() or 0)
        if cid < 0:
            group = self._groups_by_id.get(-cid)
            if group:
                self.lbl_yt_av.setPixmap(QPixmap())
                self.lbl_yt_av.setText("📁")
                self.lbl_yt_info.setText(f"{group['name']}\n{len(group['members'])} kênh → 1 nick · Motip chung")
                self.lbl_yt_info.setToolTip(', '.join(m['name'] for m in group['members']))
                return
        self.lbl_yt_info.setToolTip("")
        ch = self._channels_by_id.get(cid)
        if not ch:
            self.lbl_yt_av.setPixmap(QPixmap())
            self.lbl_yt_av.setText("📺")
            self.lbl_yt_info.setText("Kênh YouTube\nChưa gán")
            return
        self.lbl_yt_info.setText(f"{ch['name']}\n{ch.get('youtube_url') or ''}"[:48])
        parent_cache = getattr(self.parent(), "_avatar_cache", {}) if self.parent() is not None else {}
        ch_key = ch["name"].strip().lower()
        ic = parent_cache.get(ch_key)
        if isinstance(ic, QIcon) and not ic.isNull():
            self.lbl_yt_av.setText("")
            self.lbl_yt_av.setPixmap(ic.pixmap(38, 38))
        else:
            self.lbl_yt_av.setPixmap(QPixmap())
            self.lbl_yt_av.setText("📺")

    def _populate_vpn_for_country(self, preserve_value: str = "") -> None:
        from core.vpn_resolver import get_vpn_regions_for_country, list_expressvpn_locations

        cc = str(self.cmb_country.currentData() or "").strip().upper()
        cur_txt = preserve_value if preserve_value else ""
        regions = get_vpn_regions_for_country(cc) if cc else sorted(list_expressvpn_locations(), key=str.lower)

        self.cmb_vpn.blockSignals(True)
        self.cmb_vpn.clear()
        self.cmb_vpn.addItem("— Không chọn (Tự random & ghim) —", "")
        for r in regions:
            self.cmb_vpn.addItem(r, r)
        self.cmb_vpn.addItem("Không dùng VPN", "none")

        if cur_txt:
            if cur_txt.lower() in ("none", "off", "không dùng vpn"):
                idx = self.cmb_vpn.findData("none")
                self.cmb_vpn.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                idx = self.cmb_vpn.findText(cur_txt)
                if idx >= 0:
                    self.cmb_vpn.setCurrentIndex(idx)
                else:
                    self.cmb_vpn.setEditText(cur_txt)
        else:
            self.cmb_vpn.setCurrentIndex(0)
        self.cmb_vpn.blockSignals(False)

    def _validate(self) -> None:
        from core.channel_avatar import normalize_tiktok_handle

        raw = self.edt_name.text().strip()
        if not raw:
            QMessageBox.warning(self, "Thiếu tên nick", "Vui lòng nhập tên Nick TikTok BKT!")
            return
        clean_h = normalize_tiktok_handle(raw)
        if clean_h and "tiktok.com" in raw.lower():
            self.edt_name.setText(clean_h)
        if self._tt_worker is not None and self._tt_worker.isRunning():
            self._tt_worker.wait(1200)
        self.accept()

    def get_payload(self) -> dict[str, Any]:
        vpn_data = self.cmb_vpn.currentData()
        vpn_txt = self.cmb_vpn.currentText().strip()
        if vpn_txt.startswith(("—", "🤖")):
            vpn_txt = ""
        elif vpn_txt.lower() == "không dùng vpn" or str(vpn_data or "").lower() == "none":
            vpn_txt = "none"
        cc = str(self.cmb_country.currentData() or "").strip().upper()
        cid = int(self.cmb_channel.currentData() or 0)
        return {
            "name": self.edt_name.text().strip(),
            "channel_id": cid if cid > 0 else None,
            "group_id": -cid if cid < 0 else None,
            "gpm_profile_id": self.edt_gpm.text().strip(),
            "country": cc,
            "vpn_location": vpn_txt,
            "status": str(self.cmb_status.currentData() or "active"),
            "notes": self.edt_notes.text().strip(),
        }


# ======================================================================
# QT 6.11+ WINDOWS QPA MODAL-CRASH GUARD
# ======================================================================
# Qt 6.11's qwindows.dll dereferences QWindowsWindow::windowsWindowOf(modalWindow())
# without a null check in QWindowsContext::windowsProc (ActivateWindowEvent ->
# QWindowsWindow::alertWindow()). If QGuiApplication's modalWindowList still holds a
# window whose native handle was already destroyed (or is mid-teardown), the next
# WM_ACTIVATE sent to any window still flagged BlockedByModal crashes the process with
# an access violation at [rbx+0x68] (0xc0000005). The guard below intercepts that
# precise WM_ACTIVATE, lets Windows keep running, and removes the stale modal entry
# via Qt's own hideModalWindow path so blocked windows become usable again.
_WM_ACTIVATE = 0x0006


class _WinMsg(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("_pad", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


def _is_stale_modal_window(win: Any) -> bool:
    try:
        if win is None:
            return False
        # A healthy entry in QGuiApplication's modalWindowList is a visible,
        # modal QWindow. A hidden or non-modal entry there is stale: Qt kept
        # it in the list while its native QWindowsWindow was already destroyed.
        if not win.isVisible():
            return True
        return win.modality() == Qt.WindowModality.NonModal
    except Exception:
        return False


def _sanitize_stale_modal_windows() -> bool:
    """Drop dead entries from QGuiApplication's modal list; return True if any were fixed."""
    removed = False
    for _ in range(16):
        try:
            win = QApplication.modalWindow()
            if win is None or not _is_stale_modal_window(win):
                break
            # QWindow::setVisible(False) only calls hideModalWindow() while
            # isModal() is true, and returns early when the native window is
            # still alive although the QWindow is already hidden. Tear the
            # platform window down first so the entry leaves modalWindowList.
            win.setModality(Qt.WindowModality.ApplicationModal)
            win.destroy()
            win.setVisible(False)
            removed = True
        except Exception:
            break
    return removed


class _ModalCrashGuard(QAbstractNativeEventFilter):
    def nativeEventFilter(self, eventType, message):
        try:
            if bytes(eventType) != b"windows_generic_MSG":
                return False
            msg = ctypes.cast(int(message), ctypes.POINTER(_WinMsg)).contents
            if msg.message != _WM_ACTIVATE:
                return False
            if not _is_stale_modal_window(QApplication.modalWindow()):
                return False
            # Repair the stale modal list *before* qwindows.dll reaches
            # QWindowsWindow::alertWindow(), then swallow this activation.
            _sanitize_stale_modal_windows()
            return (True, 0)
        except Exception:
            return False


def _install_modal_crash_guard() -> None:
    if os.name != "nt":
        return
    app = QApplication.instance()
    if app is None or getattr(app, "_modal_crash_guard", None) is not None:
        return
    guard = _ModalCrashGuard()
    app.installNativeEventFilter(guard)
    app._modal_crash_guard = guard


class UpdateCheckWorker(QThread):
    """Kiểm tra bản phát hành mới nhất trên GitHub Release ở luồng nền."""

    finished_check = Signal(bool, dict, str)

    def run(self):
        from core import update_manager

        try:
            manifest = update_manager.check_for_update()
            self.finished_check.emit(True, manifest, "")
        except Exception as exc:
            self.finished_check.emit(False, {}, str(exc))


class UpdateDownloadWorker(QThread):
    """Tải gói cập nhật + xác minh SHA-256 ở luồng nền."""

    finished_download = Signal(bool, str, dict, str)
    progress_changed = Signal(int, int)

    def __init__(self, manifest: dict):
        super().__init__()
        self.manifest = manifest

    def run(self):
        from core import update_manager

        try:
            pkg = update_manager.download_update(
                self.manifest,
                progress=lambda done, total: self.progress_changed.emit(int(done), int(total)),
            )
            self.finished_download.emit(True, str(pkg), self.manifest, "")
        except Exception as exc:
            self.finished_download.emit(False, "", self.manifest, str(exc))


class _ConvitconBridge(QObject):
    """Send network results to Qt only while the originating login is current."""

    delivered = Signal(object, tuple)

    def __init__(self, window):
        super().__init__(window)
        self.active = True
        self.delivered.connect(self._deliver)

    def _deliver(self, callback, args):
        if self.active:
            callback(*args)

    def forward(self, callback):
        def send(*args):
            if self.active:
                try:
                    self.delivered.emit(callback, args)
                except RuntimeError:
                    # Qt can already be shutting down when a network timeout ends.
                    pass
        return send

    def run(self, fn, on_done):
        done = self.forward(on_done)

        def work():
            try:
                result = fn()
            except Exception as exc:
                done(None, str(exc))
            else:
                done(result, "")

        threading.Thread(target=work, name="ReviewVideoV2-VPS", daemon=True).start()


_WEB_STATES = {
    "present": ("#34d399", "Đã có kênh này trong tài khoản Convitcon đang đăng nhập."),
    "missing": ("#fb7185", "Chưa tìm thấy kênh trong tài khoản Convitcon này. Tích Canh V2 để thêm kênh."),
    "unchecked": ("#94a3b8", "Chưa quét danh sách kênh trên Convitcon."),
    "no_link": ("#60caff", "Thiếu link YouTube hoặc @handle. Bổ sung trong Motip để đối chiếu."),
    "same_name": ("#fbbf24", "Có kênh trùng tên. Kiểm tra lại link hoặc Channel ID trước khi bật Canh V2."),
}

_WATCH_DAY_HINT = "Sau khi đăng thành công, kênh nhận video mới từ 00:00 UTC kế tiếp (07:00 giờ Việt Nam)."
_WATCH_TOGGLE_HINT = "Bật hoặc tắt canh trên ReviewVideo V2 ở máy này.\n" + _WATCH_DAY_HINT


def _web_status_icon(state: str, color: str) -> QIcon:
    # Use the same logical size on standard and high-DPI screens.
    pixmap = QPixmap(48, 48)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    tint = QColor(color)
    tint.setAlpha(36)
    painter.setBrush(tint)
    if state == "same_name":
        triangle = QPainterPath()
        triangle.moveTo(12, 3)
        triangle.lineTo(22, 20)
        triangle.lineTo(2, 20)
        triangle.closeSubpath()
        painter.drawPath(triangle)
        painter.drawLine(12, 9, 12, 13)
        painter.drawPoint(12, 17)
    elif state == "no_link":
        # Two open chain links, with a gap at the center.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.translate(12, 12)
        painter.rotate(-45)
        for _ in range(2):
            link = QPainterPath()
            link.moveTo(-3, -4)
            link.lineTo(-7, -4)
            link.cubicTo(-12.5, -4, -12.5, 4, -7, 4)
            link.lineTo(-3, 4)
            painter.drawPath(link)
            painter.drawLine(0, -9, 0, -6)
            painter.rotate(180)
    else:
        painter.drawEllipse(3, 3, 18, 18)
        if state == "present":
            painter.drawLine(8, 12, 11, 15)
            painter.drawLine(11, 15, 16, 9)
        elif state == "missing":
            painter.drawLine(9, 9, 15, 15)
            painter.drawLine(9, 15, 15, 9)
        else:
            painter.drawLine(12, 7, 12, 12)
            painter.drawLine(12, 12, 15, 14)
    painter.end()
    return QIcon(pixmap)


def _watch_completion(job: dict[str, Any]) -> tuple[str, str]:
    """Show elapsed time only when both the YouTube and completion clocks are known."""
    if job.get("source_kind") != "watch" or job.get("status") != "completed":
        return "", ""
    published = job.get("published_ts")
    completed = job.get("completed_ts")
    if not isinstance(published, int) or not isinstance(completed, int) or not 0 < published <= completed:
        return "", ""
    hours, remainder = divmod(completed - published, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        elapsed = f"{hours}h{minutes:02d}p{seconds:02d}s"
    elif minutes:
        elapsed = f"{minutes}p{seconds:02d}s"
    else:
        elapsed = f"{seconds}s"
    start = datetime.fromtimestamp(published, VIETNAM_TZ)
    end = datetime.fromtimestamp(completed, VIETNAM_TZ)
    tooltip = (f"YouTube đăng lúc {start:%H:%M:%S · %d/%m/%Y}\n"
               f"Hoàn tất lúc {end:%H:%M:%S · %d/%m/%Y}\n"
               f"Tổng thời gian {elapsed} · Giờ Việt Nam")
    return elapsed, tooltip


class _JobStatusDelegate(QStyledItemDelegate):
    """Keep native selection and use smaller type for the watch duration."""

    def paint(self, painter, option, index):
        status, _, elapsed = (index.data() or "").partition("\n")
        if not elapsed:
            super().paint(painter, option, index)
            return
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        cell.text = ""
        cell.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, cell, painter, cell.widget)
        painter.save()
        try:
            selected = cell.state & QStyle.StateFlag.State_Selected
            painter.setPen(cell.palette.highlightedText().color() if selected else cell.palette.text().color())
            painter.setFont(cell.font)
            top = cell.rect.adjusted(9, 2, -2, -cell.rect.height() // 2)
            left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            painter.drawText(top, left, status)
            font = cell.font
            if font.pixelSize() > 0:
                font.setPixelSize(max(1, font.pixelSize() - 1))
            else:
                font.setPointSizeF(font.pointSizeF() * 0.88)
            painter.setFont(font)
            painter.setPen(QColor("#6ee7b7"))
            bottom = cell.rect.adjusted(9, cell.rect.height() // 2 - 1, -2, -2)
            painter.drawText(bottom, left, elapsed)
        finally:
            painter.restore()


class _WebStatusDelegate(QStyledItemDelegate):
    """Center the status icon while keeping the table's native row selection."""

    def paint(self, painter, option, index):
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        icon = QIcon(cell.icon)
        cell.icon = QIcon()
        cell.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, cell, painter, cell.widget)
        bounds = QStyle.alignedRect(cell.direction, Qt.AlignmentFlag.AlignCenter, QSize(24, 24), cell.rect)
        icon.paint(painter, bounds)


# ======================================================================
# MAIN STUDIO WINDOW (AUTOTT ULTRA-COMPACT EDITION)
# ======================================================================
class ReviewVideoV2Window(QMainWindow):
    def __init__(self):
        super().__init__()
        _install_modal_crash_guard()
        self.setWindowTitle("ReviewVideo Pro V2 — YouTube Motif & BKT Auto-Up Studio")
        self.resize(1220, 680)
        self.setMinimumSize(980, 580)

        ico_p = APP_ROOT / "assets" / "app_icon.ico"
        if ico_p.is_file():
            self.setWindowIcon(QIcon(str(ico_p)))

        self.data_dir = APP_ROOT / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = BKTDatabase(self.data_dir / "bkt_studio.db")
        recovered = self.db.recover_orphaned_jobs()
        retired = self.db.reset_watch_session()

        self.settings_path = self.data_dir / "v2_settings.json"
        self.v2_settings = self._load_v2_settings()
        self._worker: V2PipelineWorker | None = None
        self._bg_workers: list[QThread] = []
        self._youtube_channel_ids: dict[str, str] = {}
        self._vps_login_path = self.data_dir / "convitcon_login.dpapi"
        self._vps_remembered = bool(self.v2_settings.get("convitcon_username") and self._vps_login_path.is_file())
        self._vps_retry = QTimer(self)
        self._vps_retry.setSingleShot(True)
        self._vps_retry.timeout.connect(self._restore_convitcon_login)
        self._new_convitcon_client()
        self._watch_auto_resume = False
        self._api_pool_records: list[dict[str, Any]] = []
        self._avatar_cache: dict[str, QIcon] = {}
        self._avatar_inflight: set[str] = set()
        self.upd_worker: UpdateCheckWorker | None = None
        self._update_dl_worker: UpdateDownloadWorker | None = None
        self._pending_update: tuple[Path, str, bool] | None = None

        root = QWidget()
        self.setCentralWidget(root)
        h_main = QHBoxLayout(root)
        h_main.setContentsMargins(0, 0, 0, 0)
        h_main.setSpacing(0)

        # ---- SLIM 162PX LEFT SIDEBAR (EXACT AUTOTT PROPORTIONS) ----
        sidebar = QFrame()
        sidebar.setObjectName("slimSidebar")
        sidebar.setFixedWidth(162)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(8, 10, 8, 10)
        sb_lay.setSpacing(5)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(2, 0, 2, 6)
        brand = QLabel("⚡ ReviewV2")
        brand.setStyleSheet("font-size: 14.5px; font-weight: 900; color: #10b981; border: none;")
        ver = QLabel("PRO")
        ver.setStyleSheet(
            "font-size: 9.5px; font-weight: 700; color: #38bdf8; background: #102030; "
            "border: 1px solid #1e3a5f; border-radius: 4px; padding: 1px 4px;"
        )
        brand_row.addWidget(brand)
        brand_row.addStretch()
        brand_row.addWidget(ver)
        sb_lay.addLayout(brand_row)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = (
            ("🚀 Chạy & Auto-Up", 0),
            ("📺 Kho YouTube", 1),
            ("👤 Nick TikTok", 2),
            ("⚙️ Hệ Thống", 3),
        )
        for text, idx in nav_items:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setProperty("class", "side-nav")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.nav_group.addButton(btn, idx)
            sb_lay.addWidget(btn)
        self.nav_group.button(0).setChecked(True)
        self.nav_group.idClicked.connect(self._switch_page)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: #1e2d3d; margin: 4px 0px;")
        sb_lay.addWidget(sep)

        btn_open_out_sb = QPushButton("📂 Mở Kho MP4")
        btn_open_out_sb.clicked.connect(self._open_v2_output_dir)
        sb_lay.addWidget(btn_open_out_sb)

        sb_lay.addStretch()

        # Compact status box at bottom of slim rail
        st_box = QFrame()
        st_box.setStyleSheet("background: #080d12; border: 1px solid #192635; border-radius: 6px;")
        st_lay = QVBoxLayout(st_box)
        st_lay.setContentsMargins(7, 6, 7, 6)
        st_lay.setSpacing(3)
        st_style = "font-size: 10px; font-weight: 700; color: #94a3b8; border: none; background: transparent;"
        self.lbl_sb_ai = QLabel("🟢 AI: —")
        self.lbl_sb_ai.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_sb_ai.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_sb_quota = QLabel("⚪ Quota: —")
        self.lbl_sb_gpu = QLabel("🟢 GPU: —")
        self.lbl_sb_pool = QLabel("📺 Kênh: 0")
        self.lbl_sb_accs = QLabel("👤 Nick: 0")
        for lbl in (self.lbl_sb_ai, self.lbl_sb_quota, self.lbl_sb_gpu, self.lbl_sb_pool, self.lbl_sb_accs):
            lbl.setWordWrap(True)
            lbl.setStyleSheet(st_style)
            st_lay.addWidget(lbl)
        sb_lay.addWidget(st_box)

        from core import update_manager as _um_ver
        self.lbl_sb_version = QLabel(f"Phiên bản v{_um_ver.current_version()}")
        self.lbl_sb_version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sb_version.setToolTip(f"Repo cập nhật: {_um_ver.github_repo()}")
        self.lbl_sb_version.setStyleSheet(
            "font-size: 10px; color: #64748b; border: none; background: transparent;"
        )
        sb_lay.addWidget(self.lbl_sb_version)

        h_main.addWidget(sidebar)

        # ---- RIGHT WORKSPACES ----
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_page_run())
        self.stack.addWidget(self._build_page_channels())
        self.stack.addWidget(self._build_page_accounts())
        self.stack.addWidget(self._build_page_settings())
        h_main.addWidget(self.stack, 1)

        self._refresh_all_views()
        if "--self-test" not in sys.argv:
            if self._vps_remembered:
                self._vps_retry.start(0)
            self._trigger_background_cloud_sync()
            self._trigger_background_api_pool_sync()
            self._trigger_background_filter_prewarm()
            # Tự động kiểm tra bản cập nhật mới trên GitHub Release khi khởi động (im lặng).
            QTimer.singleShot(4000, lambda: self._check_github_update(silent=True))
        if retired:
            self._append_run_log(f"⏭️ [Canh] Đã bỏ qua {retired} bài từ phiên trước. Chỉ nhận video mới.")
        if recovered:
            self.statusBar().showMessage(f"♻️ Đã phục hồi an toàn {recovered} tác vụ gián đoạn trước đó.")
        else:
            self.statusBar().showMessage("Sẵn sàng — Dán link YouTube tự nhận Kênh & Motip ➔ Render GPU ➔ Auto-Up TikTok!")

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1:
            self._refresh_channels_table()
        elif idx == 2:
            self._refresh_accounts_table()
        elif idx == 3:
            self._refresh_selected_ai_status(load_core_config())
        elif idx == 0:
            self._refresh_queue_table()
            self._refresh_sidebar_status()

    def _load_v2_settings(self) -> dict[str, Any]:
        defaults = {
            "ai_provider": "gemini_cli",
            "xingchi_api_keys": [],
            "agentrouter_api_keys": [],
            "api_pool_sheet_id": DEFAULT_API_POOL_SHEET_ID,
            "api_pool_gid": DEFAULT_API_POOL_GID,
            "api_pool_records_meta": [],
            "api_pool_selected_id": "",
            "youtube_cookie_path": "",
            "gpm_api_url": "http://127.0.0.1:13600",
            "expressvpn_cli": detect_expressvpn_cli(),
            "output_dir": str(APP_ROOT / "output_v2"),
            "hide_chrome_desktop2": False,
            "chrome_scale": 0.80,
            "convitcon_username": "",
            "last_motif_config": None,
        }
        if self.settings_path.is_file():
            try:
                loaded = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    defaults.update(loaded)
            except Exception:
                pass
        return defaults

    def _save_v2_settings_file(self) -> None:
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.v2_settings, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.settings_path)

    def _remember_last_motif_config(self, cfg: dict[str, Any]) -> None:
        """Ghi nhớ cấu hình Motip vừa sửa để khi thêm/mở kênh mới tự lấy y nguyên bộ config này làm nền (không bị về mặc định!)."""
        self.v2_settings["last_motif_config"] = _motif_config(cfg)
        self._save_v2_settings_file()

    def _get_seed_motif_config(self) -> dict[str, Any]:
        """Lấy cấu hình Motip gần nhất vừa chỉnh (hoặc kênh sửa gần nhất trong DB) cho kênh mới."""
        saved = self.v2_settings.get("last_motif_config")
        if isinstance(saved, dict) and saved:
            return _motif_config(saved)
        return _motif_config(self.db.get_latest_channel_config())

    def _refresh_all_views(self) -> None:
        self._refresh_channels_table()
        self._refresh_accounts_table()
        self._refresh_queue_table()
        self._refresh_sidebar_status()

    def _refresh_sidebar_status(self) -> None:
        core_cfg = load_core_config()
        ai_be = str(core_cfg.get("ai_backend") or "agy").strip().lower()
        if ai_be == "codex":
            ai_lbl = self.cmb_codex_prov.currentText() or self.cmb_codex_prov.placeholderText()
        else:
            m_short = str(core_cfg.get("agy_preferred_model") or "neon").split(":")[-1]
            ai_lbl = f"AGY {m_short}"
        hw = hardware_manager.get_hardware_profile() or {}
        enc = str(hw.get("encoder") or "libx264")
        chs = self.db.list_channels()
        ch_active = sum(1 for c in chs if int(c.get("assigned_count") or 0) > 0)
        ch_backup = len(chs) - ch_active
        accs = self.db.list_accounts()

        ai_icon = "⚪"
        try:
            from review_engine.ai_preflight import cached_selection_result, resolve_primary_provider

            _prim = resolve_primary_provider(core_cfg)
            _pr = cached_selection_result(_prim, core_cfg)
            if _pr is not None:
                ai_icon = _pr.icon
                if ai_be == "codex" and len(self._selected_api_group()) > 1 and _pr.ok and _pr.model:
                    ai_lbl += f" · {_pr.model}"
        except Exception:
            pass
        self.lbl_sb_ai.setText(f"{ai_icon} AI: {ai_lbl[:50]}")
        self.lbl_sb_ai.setToolTip(ai_lbl)
        self.lbl_sb_gpu.setText(f"⚡ GPU: {enc}")
        self.lbl_sb_pool.setText(f"📺 Kênh: {ch_active} chạy · {ch_backup} dự")
        posted_today_cnt = 0
        try:
            from core.post_status import get_accounts_today_status

            _tmap = get_accounts_today_status(self.db, [int(a["id"]) for a in accs])
            posted_today_cnt = sum(1 for st in _tmap.values() if st.get("posted_today"))
        except Exception:
            pass
        self.lbl_sb_accs.setText(f"👤 Nick BKT: {len(accs)}\n📤 Đã đăng hôm nay (UTC): {posted_today_cnt}/{len(accs)}")

    # ==================================================================
    # PAGE 0: 2-COLUMN HORIZONTAL WORKBENCH (AUTOTT TAB_RENDER STYLE)
    # ==================================================================
    def _build_page_run(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---- LEFT COL: LINK INPUT + RUN BAR + COMPACT QUEUE TABLE ----
        left_w = QWidget()
        left_w.setMinimumWidth(380)
        lv = QVBoxLayout(left_w)
        lv.setContentsMargins(0, 0, 4, 0)
        lv.setSpacing(6)

        gb_in = QGroupBox("📥 Dán Link Video YouTube")
        in_lay = QVBoxLayout(gb_in)
        in_lay.setContentsMargins(6, 8, 6, 6)
        in_lay.setSpacing(5)

        self.txt_urls = QPlainTextEdit()
        self.txt_urls.setPlaceholderText(
            "Mỗi dòng 1 link video YouTube. Với Action Story AI, dán link kênh hoặc @handle để lấy video mới nhất."
        )
        self.txt_urls.setFixedHeight(62)
        in_lay.addWidget(self.txt_urls)

        act_bar = QHBoxLayout()
        act_bar.setSpacing(5)
        self.btn_enqueue = QPushButton("+ Hàng Đợi")
        self.btn_enqueue.setProperty("class", "btn-primary")
        self.btn_enqueue.setMinimumHeight(28)
        self.btn_enqueue.clicked.connect(self._enqueue_youtube_links)

        self.btn_run_auto_up = QPushButton("⚡ Render && Đăng")
        self.btn_run_auto_up.setProperty("class", "btn-success")
        self.btn_run_auto_up.setMinimumHeight(28)
        self.btn_run_auto_up.clicked.connect(lambda: self._start_v2_queue(auto_up=True))

        self.btn_run_only = QPushButton("🎬 Chỉ MP4")
        self.btn_run_only.setMinimumHeight(28)
        self.btn_run_only.clicked.connect(lambda: self._start_v2_queue(auto_up=False))

        self.btn_stop_queue = QPushButton("⏹️")
        self.btn_stop_queue.setProperty("class", "btn-danger")
        self.btn_stop_queue.setFixedWidth(32)
        self.btn_stop_queue.setMinimumHeight(28)
        self.btn_stop_queue.setEnabled(False)
        self.btn_stop_queue.clicked.connect(self._stop_v2_queue)

        btn_retry = QPushButton("↻ Lỗi")
        btn_retry.setMinimumHeight(28)
        btn_retry.setToolTip("Thử lại các bài dán tay. Với bài Canh đã đăng dở, chọn Đăng Tiếp Bài Này.")
        btn_retry.clicked.connect(self._retry_failed_jobs)

        btn_del_job = QPushButton("🗑️")
        btn_del_job.setFixedWidth(30)
        btn_del_job.setMinimumHeight(28)
        btn_del_job.setToolTip("Xóa bài đang chọn khỏi hàng đợi")
        btn_del_job.clicked.connect(self._delete_selected_job)

        act_bar.addWidget(self.btn_enqueue, 2)
        act_bar.addWidget(self.btn_run_auto_up, 3)
        act_bar.addWidget(self.btn_run_only, 2)
        act_bar.addWidget(self.btn_stop_queue)
        act_bar.addWidget(btn_retry)
        act_bar.addWidget(btn_del_job)
        in_lay.addLayout(act_bar)
        lv.addWidget(gb_in)

        self.tbl_jobs = QTableWidget(0, 7)
        self.tbl_jobs.setAlternatingRowColors(True)
        self.tbl_jobs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_jobs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tbl_jobs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_jobs.verticalHeader().setVisible(False)
        self.tbl_jobs.verticalHeader().setDefaultSectionSize(34)
        self.tbl_jobs.setIconSize(QSize(22, 22))
        self.tbl_jobs.setHorizontalHeaderLabels(["#", "Kênh YouTube", "Nick BKT", "Link YouTube", "Chế Độ", "Trạng Thái", ""])
        hj = self.tbl_jobs.horizontalHeader()
        hj.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl_jobs.setColumnWidth(0, 38)
        self.tbl_jobs.setColumnWidth(1, 126)
        self.tbl_jobs.setColumnWidth(2, 112)
        self.tbl_jobs.setColumnWidth(4, 78)
        self.tbl_jobs.setColumnWidth(5, 96)
        self.tbl_jobs.setItemDelegateForColumn(5, _JobStatusDelegate(self.tbl_jobs))
        self.tbl_jobs.setColumnWidth(6, 32)
        self.tbl_jobs.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tbl_jobs.customContextMenuRequested.connect(self._on_job_context_menu)
        self.tbl_jobs.cellDoubleClicked.connect(self._on_job_double_clicked)
        QShortcut(QKeySequence.StandardKey.Delete, self.tbl_jobs, self._delete_selected_job)
        lv.addWidget(self.tbl_jobs, 1)
        splitter.addWidget(left_w)

        # ---- RIGHT COL: FULL-HEIGHT LIVE LOG CONSOLE ----
        right_w = QWidget()
        right_w.setMinimumWidth(280)
        rv = QVBoxLayout(right_w)
        rv.setContentsMargins(4, 0, 0, 0)
        rv.setSpacing(4)

        log_hdr = QHBoxLayout()
        lbl_log = QLabel("📜 Nhật Ký Trực Tiếp")
        lbl_log.setStyleSheet("color: #34d399; font-weight: 700; font-size: 11px;")
        log_hdr.addWidget(lbl_log)
        log_hdr.addStretch()
        btn_clr = QPushButton("🧹 Xóa")
        btn_clr.clicked.connect(lambda: self.txt_run_log.clear())
        log_hdr.addWidget(btn_clr)
        rv.addLayout(log_hdr)

        self.txt_run_log = QPlainTextEdit()
        self.txt_run_log.setReadOnly(True)
        self.txt_run_log.setMaximumBlockCount(1500)
        self.txt_run_log.setStyleSheet(
            "background-color: #080c10; color: #e2e8f0; font-family: Consolas, monospace; "
            "font-size: 11.5px; border: 1px solid #1e2c3a; padding: 5px;"
        )
        self.txt_run_log.setPlaceholderText("Nhật ký soi kênh YouTube, Render GPU cuốn chiếu & Auto-Up TikTok Studio...")
        # Tự nạp lại 120 dòng log gần nhất từ data/v2_live.log để tắt/dis mở lại biết ngay đang dừng ở đâu!
        try:
            lp = self.data_dir / "v2_live.log"
            if lp.is_file():
                tail_lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-120:]
                if tail_lines:
                    self.txt_run_log.setPlainText("\n".join(tail_lines))
                    self.txt_run_log.moveCursor(QTextCursor.MoveOperation.End)
                    sb = self.txt_run_log.verticalScrollBar()
                    if sb is not None:
                        sb.setValue(sb.maximum())
        except Exception:
            pass
        rv.addWidget(self.txt_run_log, 1)
        splitter.addWidget(right_w)

        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 5)
        splitter.setSizes([590, 450])
        root.addWidget(splitter, 1)
        return w

    @staticmethod
    def _resolve_youtube_channel_hints(url: str) -> tuple[list[str], str, str]:
        from core.channel_avatar import fetch_channel_info_and_avatar, normalize_youtube_channel_input

        norm = normalize_youtube_channel_input(url)
        clean_url = norm.get("channel_url") or url
        hints: list[str] = [url]
        if clean_url and clean_url not in hints:
            hints.append(clean_url)
        disp = ""
        title = ""
        try:
            q = urllib.parse.urlencode({"url": clean_url, "format": "json"})
            req = urllib.request.Request(f"https://www.youtube.com/oembed?{q}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6.0) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
            a_url = str(data.get("author_url") or "").strip()
            a_name = str(data.get("author_name") or "").strip()
            title = str(data.get("title") or "").strip()
            if a_url:
                hints.append(a_url)
            if a_name:
                hints.append(a_name)
            disp = a_name or a_url
        except Exception:
            pass
        if len(hints) <= 2:
            try:
                info = fetch_channel_info_and_avatar(clean_url) or {}
                for k in ("channel_url", "handle", "channel_id", "channel_name"):
                    v = str(info.get(k) or "").strip()
                    if v and v not in hints:
                        hints.append(v)
                disp = disp or str(info.get("channel_name") or info.get("handle") or "")
            except Exception:
                pass
        return hints, disp, title

    @staticmethod
    def _latest_action_story_video(channel_url: str, registered_url: str) -> tuple[str, str]:
        """Read the public Videos tab in its default newest-first order. Never substitute an older duplicate."""
        import yt_dlp
        from core.channel_avatar import normalize_youtube_channel_input

        tab = channel_url.rstrip("/") + "/videos"
        opts = dict(quiet=True, no_warnings=True, skip_download=True, extract_flat="in_playlist",
                    playlistend=30, socket_timeout=12, retries=1, extractor_retries=1)
        with yt_dlp.YoutubeDL(opts) as ydl:
            listing = ydl.extract_info(tab, download=False) or {}
        expected = normalize_youtube_channel_input(registered_url)
        requested = normalize_youtube_channel_input(channel_url)
        actual_id = str(listing.get("channel_id") or requested["channel_id"])
        actual_handle = urllib.parse.unquote(str(listing.get("uploader_id") or requested["handle"])).casefold()
        if ((expected["channel_id"] and expected["channel_id"] != actual_id)
                or (expected["handle"] and urllib.parse.unquote(expected["handle"]).casefold() != actual_handle)):
            raise ValueError("Không xác minh được kênh trùng với Kho YouTube.")
        for item in listing.get("entries") or []:
            if not isinstance(item, dict):
                continue
            if (item.get("live_status") not in (None, "", "not_live")
                    or item.get("is_live") or item.get("was_live") or item.get("is_upcoming")
                    or item.get("availability") not in (None, "", "public")
                    or item.get("is_short") or item.get("duration") == 0
                    or any("/shorts/" in str(item.get(k) or "") for k in ("url", "webpage_url"))):
                continue
            if actual_id and item.get("channel_id") and actual_id != item["channel_id"]:
                continue
            video_id = extract_youtube_video_id(item.get("id") or item.get("url") or "")
            if video_id:
                return f"https://www.youtube.com/watch?v={video_id}", str(item.get("title") or video_id).strip()
        raise ValueError("Không thấy video thường công khai trong 30 mục mới nhất. Hãy dán link video cụ thể.")

    def _run_async(self, fn, on_done) -> None:
        w = _AsyncTaskWorker(fn, self)
        self._bg_workers.append(w)

        def _cleanup(res, err):
            try:
                self._bg_workers.remove(w)
            except ValueError:
                pass
            on_done(res, err)

        w.done.connect(_cleanup)
        # Release completed callbacks, including any credentials used for an API test.
        w.finished.connect(w.deleteLater)
        w.start()

    def _new_convitcon_client(self) -> None:
        self._vps_client = client = ConvitconVPSClient()
        self._vps_bridge = bridge = _ConvitconBridge(self)
        client.on_status_change = bridge.forward(self._on_convitcon_status)
        client.on_channels_updated = bridge.forward(self._on_convitcon_channels)
        client.on_new_video = bridge.forward(self._on_convitcon_video_ready)
        client.on_auth_expired = bridge.forward(self._on_convitcon_auth_expired)
        client.on_log = bridge.forward(self._append_run_log)
        # The SSE connected event triggers the first scan. Fall back to HTTP if it is slow.
        self._vps_scan_timer = QTimer(bridge)
        self._vps_scan_timer.setSingleShot(True)
        self._vps_scan_timer.timeout.connect(lambda: client.request_channel_sync(initial=True))
        self._vps_schedule_timer = QTimer(bridge)
        self._vps_schedule_timer.setInterval(5 * 60 * 1000)
        self._vps_schedule_timer.timeout.connect(self._refresh_periodic_convitcon_schedules)
        self._vps_schedule_debounce = QTimer(bridge)
        self._vps_schedule_debounce.setSingleShot(True)
        self._vps_schedule_debounce.timeout.connect(self._refresh_convitcon_schedules)
        self._vps_schedules: dict[str, dict[str, Any]] = {}
        self._vps_schedules_loaded = False
        self._vps_schedule_error = ""
        self._vps_schedule_busy = False
        self._vps_schedule_resolving: set[str] = set()
        self._vps_schedule_resolved: set[str] = set()
        self._vps_logged_in = False
        self._vps_connecting = False
        self._vps_paused = False
        self._vps_channels: list[dict[str, Any]] = []
        self._vps_channels_scan_complete = False
        self._watch_registration_ids: set[int] = set()
        self._vps_note_sync_busy = False
        self._vps_note_pending_ids: set[int] = set()
        self._vps_note_pending_all = False
        self._vps_note_retry = QTimer(bridge)
        self._vps_note_retry.setSingleShot(True)
        self._vps_note_retry.timeout.connect(lambda: self._sync_watched_vps_channel_notes())

    def _close_convitcon_client(self) -> None:
        if not self._vps_bridge.active:
            return
        self._vps_retry.stop()
        self._vps_scan_timer.stop()
        self._vps_schedule_timer.stop()
        self._vps_schedule_debounce.stop()
        self._vps_bridge.active = False
        self._vps_note_retry.stop()
        self._vps_client.close()
        self._vps_bridge.deleteLater()
        self._watch_auto_resume = False
        if self.db.reset_watch_session():
            self._refresh_queue_table()

    def _update_convitcon_controls(self) -> None:
        busy = self._vps_connecting
        signed_in = self._vps_logged_in
        editable = not (busy or signed_in or self._vps_remembered)
        self.edt_convitcon_username.setEnabled(editable)
        self.edt_convitcon_password.setEnabled(editable)
        placeholder = "Đã đăng nhập" if signed_in else "Mật khẩu"
        self.edt_convitcon_password.setPlaceholderText("Đã lưu đăng nhập" if self._vps_remembered else placeholder)
        self.btn_convitcon_login.setEnabled(not busy and (not signed_in or self._vps_paused))
        self.btn_convitcon_login.setText("Đang kết nối…" if busy else "🔌 Kết nối")
        self.btn_convitcon_stop.setEnabled(signed_in and not self._vps_paused)
        self.btn_convitcon_logout.setEnabled(signed_in or busy or self._vps_login_path.is_file())

    def _restore_convitcon_login(self) -> None:
        if not self._vps_remembered or self._vps_connecting or self._vps_logged_in or not self._vps_bridge.active:
            return
        try:
            username, password = vps_login.load_login(self._vps_login_path)
            if username != self.v2_settings.get("convitcon_username"):
                raise ValueError("Saved VPS account changed")
        except (OSError, ValueError):
            self._vps_remembered = False
            self._update_convitcon_controls()
            self._on_convitcon_status(False, "Không đọc được đăng nhập đã lưu. Hãy nhập lại mật khẩu.")
            return
        self._login_convitcon(username, password, automatic=True)

    def _connect_convitcon_async(self) -> None:
        if self._vps_connecting:
            return
        if self._vps_logged_in:
            if self._vps_paused:
                self._vps_paused = False
                self._vps_scan_timer.start(10000)
                self._vps_client.start_watching()
                self._vps_schedule_timer.start()
                self._refresh_convitcon_schedules()
                self._update_convitcon_controls()
                self._on_convitcon_status(True, "Đang nối lại luồng canh…")
            return
        if self._vps_remembered:
            self._restore_convitcon_login()
            return
        username = self.edt_convitcon_username.text().strip()
        password = self.edt_convitcon_password.text().strip()
        if not username or not password:
            QMessageBox.information(self, "Đăng nhập VPS", "Nhập tài khoản và mật khẩu web trước.")
            return
        self._login_convitcon(username, password, automatic=False)

    def _login_convitcon(self, username: str, password: str, *, automatic: bool) -> None:
        self._vps_retry.stop()
        self._vps_connecting = True
        self._update_convitcon_controls()
        client = self._vps_client

        def _done(result, err):
            self._vps_connecting = False
            ok, message = result or (False, err or "Không có phản hồi từ máy chủ.")
            if not ok:
                if automatic:
                    self._on_convitcon_auth_expired(message)
                else:
                    self._update_convitcon_controls()
                    self._on_convitcon_status(False, message)
                    QMessageBox.warning(self, "Đăng nhập VPS thất bại", message)
                return
            self._vps_logged_in = True
            self.edt_convitcon_password.clear()
            if not automatic:
                try:
                    vps_login.save_login(self._vps_login_path, username, password)
                    self.v2_settings["convitcon_username"] = username
                    self._save_v2_settings_file()
                    self._vps_remembered = True
                except OSError:
                    self._forget_convitcon_login()
                    self._append_run_log("⚠️ Đã kết nối VPS nhưng không lưu được đăng nhập trên máy này.")
            self._update_convitcon_controls()
            self._on_convitcon_status(True, "Đã đăng nhập · đang quét Kho YouTube…")
            self._vps_scan_timer.start(10000)
            self._vps_schedule_timer.start()
            self._refresh_convitcon_schedules()
            client.start_watching()

        self._vps_bridge.run(lambda: client.login(DEFAULT_SERVER_URL, username, password), _done)

    def _stop_convitcon_stream(self) -> None:
        self._vps_paused = True
        self._vps_scan_timer.stop()
        self._vps_schedule_timer.stop()
        self._vps_schedule_debounce.stop()
        self._vps_client.stop_watching()
        self._watch_auto_resume = False
        if self.db.reset_watch_session():
            self._refresh_queue_table()
        self._vps_schedule_error = "Đã tạm dừng cập nhật giờ đăng. Bấm Kết nối để tiếp tục."
        self._refresh_channel_schedule_cells()
        self._update_convitcon_controls()
        self.lbl_convitcon_status.setText("Tạm dừng canh. Bấm Kết nối để tiếp tục.")

    def _forget_convitcon_login(self) -> bool:
        self._vps_remembered = False
        self.v2_settings["convitcon_username"] = ""
        # Disable startup even if Windows temporarily prevents removal of the encrypted file.
        cleared = True
        try:
            self._vps_login_path.unlink(missing_ok=True)
        except OSError:
            cleared = False
        try:
            self._save_v2_settings_file()
        except OSError:
            cleared = False
        return cleared

    def _logout_convitcon(self) -> None:
        self._close_convitcon_client()
        self._new_convitcon_client()
        self.edt_convitcon_password.clear()
        self.edt_convitcon_username.clear()
        cleared = self._forget_convitcon_login()
        self.tbl_channels.setEnabled(True)
        self._refresh_channels_table()
        self._update_convitcon_controls()
        status = "Đã đăng xuất" if cleared else "Đã ngắt VPS. Không xóa được hết dữ liệu đăng nhập trên máy."
        self._on_convitcon_status(False, status)

    def _on_convitcon_status(self, connected: bool, status: str) -> None:
        if self._vps_paused:
            return
        if self._vps_logged_in and not self._vps_remembered:
            status = f"{status} · Lưu đăng nhập thất bại, lần sau cần nhập lại."
            connected = False
        self.lbl_convitcon_status.setText(str(status))
        color = "#34d399" if connected else "#fbbf24"
        self.lbl_convitcon_status.setStyleSheet(f"color:{color}; font-size:11px;")

    def _on_convitcon_channels(self, channels: list[dict[str, Any]]) -> None:
        if not self._vps_logged_in or self._vps_client.auth_expired:
            return
        self._vps_scan_timer.stop()
        first_scan = not self._vps_channels_scan_complete
        self._vps_channels = list(channels or [])
        self._vps_channels_scan_complete = True
        self._refresh_channels_table()
        if not first_scan or not (
            self._vps_schedule_busy or self._vps_schedules_loaded or self._vps_schedule_error
        ):
            self._vps_schedule_debounce.start(300)
        if first_scan:
            self._append_run_log(f"🔎 Đã quét Kho YouTube: thấy {len(self._vps_channels)} kênh trên Convitcon.")
            self._sync_watched_vps_channel_notes(remote_channels=self._vps_channels)
            self._ensure_watched_channel_registrations()
        self._resolve_convitcon_schedule_channels()

    def _refresh_periodic_convitcon_schedules(self) -> None:
        if not self._vps_logged_in or self._vps_paused:
            return
        self._vps_schedule_resolved.clear()
        self._refresh_convitcon_schedules()
        self._resolve_convitcon_schedule_channels()

    def _resolve_convitcon_schedule_channels(self) -> None:
        """Resolve source aliases against public YouTube metadata off the GUI thread."""
        if not self._vps_logged_in or self._vps_paused or not self._vps_channels_scan_complete:
            return
        client = self._vps_client
        pending: dict[str, str] = {}
        for channel in self.db.list_channels():
            source_url = str(channel.get("youtube_url") or "").strip()
            identity = client._channel_identity(source_url)
            if (
                not identity or identity.startswith("id:")
                or identity in self._youtube_channel_ids
                or identity in self._vps_schedule_resolving
                or identity in self._vps_schedule_resolved
                or client.find_matching_channel(self._vps_channels, source_url, allow_name_fallback=False)
            ):
                continue
            pending[identity] = source_url
        if not pending:
            return
        self._vps_schedule_resolving.update(pending)
        self._refresh_channel_schedule_cells()

        def _resolve_one(item):
            identity, source_url = item
            if client._closed:
                return identity, ""
            from core.channel_avatar import fetch_channel_info_and_avatar
            try:
                info = fetch_channel_info_and_avatar(source_url)
                channel_id = str((info or {}).get("channel_id") or "").strip()
            except Exception:
                return identity, ""
            if client._closed or not re.fullmatch(r"UC[A-Za-z0-9_-]{22}", channel_id):
                return identity, ""
            return identity, channel_id

        def _resolve_all():
            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="ReviewVideoV2-Schedule-Resolve") as pool:
                return dict(pool.map(_resolve_one, pending.items()))

        def _done(result, _err):
            if client is not self._vps_client or client._closed:
                return
            self._vps_schedule_resolving.difference_update(pending)
            self._vps_schedule_resolved.update(pending)
            self._youtube_channel_ids.update({identity: cid for identity, cid in (result or {}).items() if cid})
            self._refresh_channel_schedule_cells()

        self._vps_bridge.run(_resolve_all, _done)

    def _refresh_convitcon_schedules(self) -> None:
        if not self._vps_logged_in or self._vps_paused or self._vps_schedule_busy:
            return
        self._vps_schedule_busy = True
        client = self._vps_client

        def _done(result, err):
            if client is not self._vps_client:
                return
            self._vps_schedule_busy = False
            ok, schedules, message = result or (False, {}, str(err or "VPS chưa trả giờ đăng."))
            self._vps_schedule_error = "" if ok else message
            if self._vps_paused:
                self._vps_schedule_error = "Đã tạm dừng cập nhật giờ đăng. Bấm Kết nối để tiếp tục."
            if ok:
                self._vps_schedules = schedules
                self._vps_schedules_loaded = True
                self._append_run_log(f"🕒 [Giờ đăng] Đã tải thống kê {len(schedules)} kênh từ Convitcon.")
                self._resolve_convitcon_schedule_channels()
            else:
                self._append_run_log(f"⚠️ [Giờ đăng] {message}")
            self._refresh_channel_schedule_cells()

        try:
            self._vps_bridge.run(client.fetch_channel_schedules_checked, _done)
        except Exception as exc:
            _done(None, str(exc))

    def _on_convitcon_auth_expired(self, message: str) -> None:
        rejected = self._vps_client.login_rejected
        paused = self._vps_paused
        self._close_convitcon_client()
        self._new_convitcon_client()
        if rejected:
            if not self._forget_convitcon_login():
                self._append_run_log("⚠️ Không xóa được đăng nhập VPS đã hết hiệu lực.")
            message = "Tài khoản hoặc mật khẩu VPS đã thay đổi. Hãy đăng nhập lại."
        elif not paused and self._vps_remembered:
            self._vps_retry.start(30000)
            message = "Chưa kết nối được VPS. Tự thử lại sau 30 giây."
        self.tbl_channels.setEnabled(True)
        self._refresh_channels_table()
        self._update_convitcon_controls()
        self._on_convitcon_status(False, message)
        self._append_run_log(f"🔒 {message}")

    def _sync_watched_vps_channel_notes(
        self, channel_ids: list[int] | None = None, remote_channels: list[dict[str, Any]] | None = None
    ) -> None:
        if not self._vps_logged_in:
            return
        if not self.db.list_vps_note_targets(channel_ids) and not (
            channel_ids is None and self.db.list_managed_vps_notes(self._vps_client.username)
        ) and not (
            channel_ids is None and (remote_channels is None or any(c.get("id") and c.get("channel_id") for c in remote_channels))
        ):
            return
        if channel_ids is None:
            self._vps_note_pending_all = True
        else:
            self._vps_note_pending_ids.update(int(cid) for cid in channel_ids if int(cid) > 0)
        if self._vps_note_sync_busy:
            return
        target_ids = None if self._vps_note_pending_all else list(self._vps_note_pending_ids)
        self._vps_note_pending_all = False
        self._vps_note_pending_ids.clear()
        self._vps_note_sync_busy = True
        self._vps_note_retry.stop()
        client = self._vps_client

        def _sync():
            return sync_vps_channel_notes(
                self.db, client, target_ids, remote_channels=remote_channels,
                include_unassigned_web=target_ids is None,
            )

        def _done(result, err):
            if client is not self._vps_client:
                return
            self._vps_note_sync_busy = False
            if err:
                self._append_run_log(f"⚠️ Không đồng bộ được Note Nick lên VPS: {err}")
            for channel_name, ok, message in (result or {}).get("results", []):
                prefix = "✅" if ok else "⚠️"
                self._append_run_log(f"{prefix} Note VPS · {channel_name}: {message}")
            if self._vps_note_pending_all or self._vps_note_pending_ids:
                pending = None if self._vps_note_pending_all else list(self._vps_note_pending_ids)
                self._sync_watched_vps_channel_notes(pending)
            elif err or (result or {}).get("retry_needed"):
                self._vps_note_retry.start(30000)

        self._vps_bridge.run(_sync, _done)

    def _on_channel_watch_item_changed(self, item: QTableWidgetItem) -> None:
        if self._refreshing_channels_table or item.column() != 7:
            return
        channel_id = int(item.data(Qt.ItemDataRole.UserRole) or 0)
        if not channel_id:
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        channel = self.db.get_channel(channel_id)
        if not channel:
            self._refresh_channels_table()
            return
        collection = self.db.get_channel_collection(channel_id)
        if collection and collection["member_count"] > 1:
            if enabled and not self._vps_logged_in:
                QMessageBox.information(self, "Chưa kết nối VPS", "Hãy đăng nhập VPS trong Hệ Thống trước khi bật Canh.")
                self._refresh_channels_table()
                return
            ids = self.db.set_collection_watch(channel_id, enabled)
            self._refresh_channels_table()
            if enabled:
                self._ensure_watched_channel_registrations(ids, force=True, show_errors=True)
            else:
                self._append_run_log(f"⏸️ Đã tắt Canh cho {channel['name']} và các link trong cùng nhóm.")
            return
        if not enabled:
            self.db.set_channel_watch(channel_id, False)
            self._append_run_log(f"⏸️ Đã tắt Canh cho kênh '{channel['name']}'.")
            self._refresh_channels_table()
            return
        if not self._vps_logged_in:
            QMessageBox.information(self, "Chưa kết nối VPS", "Hãy đăng nhập VPS trong Hệ Thống trước khi bật Canh.")
            self._refresh_channels_table()
            return
        channel_url = str(channel.get("youtube_url") or "").strip()
        if not channel_url:
            QMessageBox.warning(self, "Thiếu link kênh", "Kênh cần có link YouTube hoặc @handle để bật Canh.")
            self._refresh_channels_table()
            return

        self.tbl_channels.setEnabled(False)
        self.statusBar().showMessage(f"Đang kiểm tra / đăng ký kênh '{channel['name']}' trên VPS...")

        def _done(result, err):
            self.tbl_channels.setEnabled(True)
            ok, remote, message = result if result else (False, None, str(err or "Không có phản hồi từ VPS."))
            remote_id = str((remote or {}).get("channel_id") or "").strip()
            if err or not ok or not remote_id:
                reason = str(err or message or "VPS không trả Channel ID.")
                self._append_run_log(f"❌ Không bật được Canh cho '{channel['name']}': {reason}")
                self._refresh_channels_table()
                QMessageBox.warning(self, "Không đăng ký được kênh", reason)
                return
            self.db.set_vps_channel_id(channel_id, remote_id)
            self.db.set_channel_watch(channel_id, True)
            active_accounts = self.db.find_active_accounts_for_channel(channel_id)
            if active_accounts:
                self._append_run_log(
                    f"👁️ Đang canh '{channel['name']}' qua VPS · {len(active_accounts)} Nick active."
                )
            else:
                self._append_run_log(
                    f"👁️ Đang canh '{channel['name']}' qua VPS · khi chưa có nick TikTok hoạt động, tool sẽ bỏ qua video mới."
                )
            self._refresh_channels_table()
            self._sync_watched_vps_channel_notes([channel_id])
            self.statusBar().showMessage(f"Đã bật Canh cho '{channel['name']}' trên {DEFAULT_SERVER_URL}.")

        client = self._vps_client
        self._vps_bridge.run(lambda: client.ensure_channel(channel_url), _done)

    def _ensure_watched_channel_registrations(self, channel_ids=None, *, force=False, show_errors=False) -> None:
        if not getattr(self, "_vps_logged_in", False) or getattr(self, "_vps_paused", False):
            return
        if not hasattr(self, "_watch_registration_ids"):
            self._watch_registration_ids = set()
        target_ids = set(channel_ids) if channel_ids is not None else None
        channels = [c for c in self.db.list_watched_channels()
                    if (target_ids is None or c["id"] in target_ids)
                    and c["id"] not in self._watch_registration_ids
                    and (force or not c.get("vps_channel_id"))]
        if not channels:
            return
        self._watch_registration_ids.update(c["id"] for c in channels)
        client = self._vps_client

        def _register():
            results = []
            for channel in channels:
                try:
                    ok, remote, message = client.ensure_channel(channel["youtube_url"])
                    remote_id = str((remote or {}).get("channel_id") or "").strip()
                    results.append((channel["id"], channel["name"], bool(ok and remote_id), remote_id, message))
                except Exception as exc:
                    results.append((channel["id"], channel["name"], False, "", str(exc)))
            return results

        def _done(results, err):
            self._watch_registration_ids.difference_update(c["id"] for c in channels)
            failures, enabled_ids = [], []
            if err:
                failures.append(str(err))
            for cid, name, ok, remote_id, message in results or []:
                current = self.db.get_channel(cid)
                if not current or not current.get("watch_enabled"):
                    continue
                if not ok:
                    failures.append(f"{name} — {message or 'VPS chưa trả Channel ID'}")
                    continue
                self.db.set_vps_channel_id(cid, remote_id)
                enabled_ids.append(cid)
                self._append_run_log(f"👁️ Đã bật Canh cho link {name}, dùng chung nick và Motip trong nhóm.")
            self._refresh_channels_table()
            if enabled_ids:
                self._sync_watched_vps_channel_notes(enabled_ids)
            if failures:
                message = '\n'.join(failures)
                self._append_run_log(f"⚠️ Một số link chưa bật Canh được.\n{message}")
                if show_errors:
                    QMessageBox.warning(self, "Chưa bật Canh đủ các link", message)

        self._vps_bridge.run(_register, _done)

    def _on_convitcon_video_ready(self, payload: dict[str, Any]) -> None:
        if self._vps_paused:
            return
        client = getattr(self, "_vps_client", None)
        if client is not None and payload.get("_stream_generation") != client.stream_generation:
            return  # A queued GUI callback from a connection that has already been replaced.
        self._vps_schedule_debounce.start(2000)
        remote_id = str(payload.get("channel_id") or "").strip()
        channel = self.db.find_channel_by_vps_id(remote_id)
        if not channel or not channel.get("watch_enabled"):
            return
        source_url = str(payload.get("url") or "").strip()
        video_id = extract_youtube_video_id(source_url) or str(payload.get("video_id") or "").strip()
        if not video_id or not source_url:
            self._append_run_log(f"⚠️ VPS gửi video thiếu ID hoặc link cho kênh '{channel['name']}'.")
            return
        title = str(payload.get("title") or video_id).strip()
        historical = any(
            str(payload.get(key) or "").strip().lower() not in {"", "false", "0", "no"}
            for key in ("is_history", "is_replay", "is_backfill", "is_catchup", "is_catch_up",
                        "history", "replay", "backfill", "catch_up", "catchup")
        ) or any(
            str(payload.get(key, "")).strip().lower() in {"history", "replay", "backfill", "catchup", "catch_up", "catch-up"}
            for key in ("source", "origin")
        )
        result = self.db.queue_watched_video(
            int(channel["id"]), video_id, source_url, title, published_ts=payload.get("published_ts"),
            stream_since=client.stream_since if client is not None else 0, historical=historical,
        )
        live_skip = {
            "unknown_publish_time": "không xác minh được giờ phát hành YouTube",
            "history": "đây là thông báo lịch sử",
            "before_watch": "video ra trước khi bật Canh hoặc kết nối lại",
            "old_notification": f"thông báo đến muộn hơn {WATCH_MAX_DELAY_SEC} giây",
        }.get(result.get("skip_reason"))
        if live_skip:
            self._append_run_log(f"⏭️ [Canh] {channel['name']} · Bỏ qua '{title}' vì {live_skip}. Muốn chạy hãy dán link.")
            return
        if result.get("skip_reason") == "group_posted_today":
            self._append_run_log(f"⏭️ [Canh] Nhóm {channel.get('group_name') or ''} đã chọn video khác cho các nick hôm nay. Bỏ qua '{title}', nhận video mới từ 00:00 UTC.")
            self._refresh_queue_table()
            return
        if result.get("skip_reason") == "posted_today":
            self._append_run_log(
                f"⏭️ [Canh] {channel['name']} đã đăng hôm nay. Bỏ qua '{title}', nhận lại từ 00:00 UTC."
            )
            self._refresh_queue_table()
            return
        if result.get("skip_reason") == "no_active_account":
            self._append_run_log(
                f"⏭️ [Canh] {channel['name']} · Bỏ qua '{title}' vì chưa có nick TikTok hoạt động. Gắn nick sau sẽ không chạy lại."
            )
            return
        if result.get("skip_reason") == "before_assignment":
            self._append_run_log(f"⏭️ [Canh] {channel['name']} · Bỏ qua '{title}' vì video ra trước khi gắn hoặc bật lại nick.")
            return
        if result.get("skip_reason") == "previously_skipped":
            self._append_run_log(f"⏭️ [Canh] {channel['name']} · Video '{title}' đã được bỏ qua trước đó.")
            return
        jobs = result.get("jobs") or []
        superseded = result.get("superseded_job_ids") or []
        if superseded:
            job_labels = ', '.join(f"#{jid}" for jid in superseded)
            self._append_run_log(f"⏭️ [Canh] Ưu tiên video mới của {channel['name']}. Các bài pending {job_labels} cùng kênh/nhóm và nick đã chuyển sang Bỏ qua.")
            self._refresh_queue_table()
        if not jobs:
            return
        self._watch_auto_resume = True
        for job in jobs:
            self._append_run_log(
                f"⚡ [Canh · Job #{job['job_id']}] {title} ➔ '{channel['name']}' ➔ Nick #{job['account_id']} · ưu tiên kế tiếp."
            )
        self._refresh_queue_table()
        self._refresh_accounts_table()
        if self._worker is None or not self._worker.isRunning():
            QTimer.singleShot(0, self._resume_watched_queue_if_pending)

    def _resume_watched_queue_if_pending(self) -> None:
        if not self._watch_auto_resume:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        started = self._start_v2_queue(
            auto_up=True, silent=True, job_source_filter="watch"
        )
        if not started:
            self._watch_auto_resume = False

    def _confirm_nicks_posted_today(
        self,
        posted_items: list[tuple[str, dict[str, Any]]],
        action_label: str,
        reject_hint: str = "Bấm 'Không' để hủy — sẽ KHÔNG chạy.",
    ) -> bool:
        """Hộp thoại xác nhận khi Nick BKT đã đăng hôm nay. Trả về True nếu người dùng đồng ý."""
        if not posted_items:
            return True
        from core.post_status import format_confirm_line

        lines = [format_confirm_line(name, st) for name, st in posted_items]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Nick đã đăng hôm nay")
        box.setText(
            f"⚠️ Có {len(posted_items)} Nick BKT HÔM NAY ĐÃ ĐĂNG rồi:\n\n"
            + "\n".join(lines[:12])
            + ("\n…" if len(lines) > 12 else "")
        )
        box.setInformativeText(
            f"Bạn có chắc muốn {action_label} cho (các) Nick này không?\n{reject_hint}"
        )
        btn_yes = box.addButton("✅ Vẫn tiếp tục", QMessageBox.ButtonRole.YesRole)
        btn_no = box.addButton("❌ Không (Bỏ qua)", QMessageBox.ButtonRole.NoRole)
        box.setDefaultButton(btn_no)
        box.setEscapeButton(btn_no)
        box.exec()
        return box.clickedButton() is btn_yes

    def _enqueue_youtube_links(self) -> None:
        raw_lines = [ln.strip() for ln in self.txt_urls.toPlainText().splitlines() if ln.strip()]
        urls = [u for u in raw_lines if ("youtube.com" in u.lower() or "youtu.be" in u.lower() or u.startswith("@"))]
        if not urls:
            QMessageBox.warning(self, "Thiếu link YouTube", "Vui lòng dán ít nhất 1 link YouTube hợp lệ!")
            return

        self.btn_enqueue.setEnabled(False)
        self.btn_enqueue.setText("⏳ Đang soi...")
        self.statusBar().showMessage(f"⏳ Đang soi kênh YouTube cho {len(urls)} link...")

        def _resolve_all():
            from core.channel_avatar import normalize_youtube_channel_input

            resolved = []
            for url in urls:
                try:
                    norm = normalize_youtube_channel_input(url)
                    is_channel = bool(norm["handle"] or norm["channel_id"])
                    hints = [url, norm["channel_url"]]
                    ch = self.db.find_channel_by_hints(hints) if is_channel else None
                    name = title = ""
                    if not ch or ch["config"].get("work_mode") != "action_story":
                        hints, name, title = self._resolve_youtube_channel_hints(url)
                        if is_channel:
                            ch = self.db.find_channel_by_hints(hints)
                    src = url
                    if is_channel and ch and ch["config"].get("work_mode") == "action_story":
                        src, title = self._latest_action_story_video(norm["channel_url"], ch["youtube_url"])
                    elif url.startswith("@"):
                        raise ValueError("Dán @handle chỉ áp dụng cho kênh đã bật Action Story AI.")
                    resolved.append((src, hints, name, title, ""))
                except Exception as exc:
                    resolved.append((url, [], "", "", str(exc)))
            return resolved

        def _on_resolved(resolved_list, err):
            self.btn_enqueue.setEnabled(True)
            self.btn_enqueue.setText("+ Hàng Đợi")
            try:
                if err or not resolved_list:
                    QMessageBox.warning(self, "Lỗi soi link", f"Không kiểm tra được link YouTube: {err}")
                    return
                from core.post_status import format_confirm_line, get_accounts_today_status

                unmatched: list[str] = []
                matched: list[tuple[str, dict[str, Any], str, dict[str, Any]]] = []
                titles = {}
                for u, hints, ch_disp, title, error in resolved_list:
                    if error:
                        unmatched.append(f"❌ {u} — {error}")
                        self._append_run_log(unmatched[-1])
                        continue
                    ch, matched_accs = self.db.find_channel_and_accounts_for_youtube(hints)
                    if not ch:
                        tag = f" (Kênh: {ch_disp})" if ch_disp else ""
                        unmatched.append(f"❌ CHƯA CÓ KÊNH: {u}{tag}")
                        self._append_run_log(f"❌ [Báo lỗi] Chưa có kênh trong Kho YouTube: {u}{tag}")
                        continue
                    if not matched_accs:
                        unmatched.append(f"⚠️ KÊNH DỰ BỊ '{ch['name']}' chưa gán Nick BKT: {u}")
                        self._append_run_log(f"⚠️ [Kênh Dự Bị] '{ch['name']}' chưa gán vào Nick TikTok BKT nào: {u}")
                        continue
                    wmode = str(ch["config"].get("work_mode") or "review")
                    if wmode == "action_story":
                        if not extract_youtube_video_id(u):
                            unmatched.append(f"❌ Action Story AI chưa xác định được video từ {u}")
                            self._append_run_log(unmatched[-1])
                            continue
                        titles[u] = title
                    for acc in matched_accs:
                        matched.append((u, ch, wmode, acc))

                # Nick nào HÔM NAY ĐÃ ĐĂNG → hỏi xác nhận trước khi thêm vào hàng đợi.
                # Không bấm xác nhận (hoặc đóng hộp thoại) = KHÔNG thêm, do đó sẽ không chạy.
                today_map: dict[int, dict[str, Any]] = {}
                if matched:
                    try:
                        today_map = get_accounts_today_status(
                            self.db, [int(acc["id"]) for _u, _ch, _wm, acc in matched], include_capcut=False,
                        )
                    except Exception:
                        today_map = {}
                posted_ids = {aid for aid, st in today_map.items() if st.get("posted_today")}
                skip_posted_ids: set[int] = set()
                if posted_ids:
                    seen_aid: set[int] = set()
                    posted_items: list[tuple[str, dict[str, Any]]] = []
                    for _u, _ch, _wm, acc in matched:
                        aid = int(acc["id"])
                        if aid in posted_ids and aid not in seen_aid:
                            seen_aid.add(aid)
                            posted_items.append((str(acc["name"]), today_map[aid]))
                    if not self._confirm_nicks_posted_today(
                        posted_items,
                        "thêm video mới vào hàng đợi",
                        reject_hint="Bấm 'Không' để bỏ qua — video sẽ KHÔNG được thêm vào hàng đợi và sẽ không chạy.",
                    ):
                        skip_posted_ids = set(posted_ids)
                        for u, _ch, _wm, acc in matched:
                            aid = int(acc["id"])
                            if aid in skip_posted_ids:
                                st_line = format_confirm_line(str(acc["name"]), today_map[aid]).lstrip("• ")
                                self._append_run_log(
                                    f"⏭️ [Không thêm - Nick đã đăng hôm nay] {st_line} → bỏ qua link {u} (chưa xác nhận)."
                                )

                added = 0
                duplicates = 0
                for u, ch, wmode, acc in matched:
                    aid = int(acc["id"])
                    if aid in skip_posted_ids:
                        continue
                    if wmode == "action_story":
                        try:
                            jid = self.db.add_job(aid, u, work_mode=wmode, channel_id=int(ch["id"]),
                                                  video_id=extract_youtube_video_id(u), title=titles[u])
                        except (sqlite3.IntegrityError, DuplicateActionStoryJob) as exc:
                            if isinstance(exc, sqlite3.IntegrityError) and exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                                raise
                            duplicates += 1
                            self._append_run_log(f"⏭️ Action Story AI · Nick '{acc['name']}' đã có video {u}. Giữ bài cũ.")
                            continue
                        self._append_run_log(f"🎬 Action Story AI · {titles[u] or u}")
                    else:
                        jid = self.db.add_job(aid, u, work_mode=wmode, channel_id=int(ch["id"]))
                    pinned_vpn = acc.get("vpn_location") or "tự ghim khi chạy"
                    posted_note = " · ⚠️ Nick đã đăng hôm nay (đã xác nhận)" if aid in posted_ids else ""
                    self._append_run_log(
                        f"✅ [Job #{jid}] {u} ➔ Kênh '{ch['name']}' ({wmode}) ➔ Nick '{acc['name']}' (VPN: {pinned_vpn}){posted_note}"
                    )
                    added += 1

                if added > 0:
                    self.txt_urls.clear()
                self._refresh_queue_table()
                self._refresh_accounts_table()
                skip_note = f" · bỏ qua {len(skip_posted_ids)} Nick đã đăng hôm nay" if skip_posted_ids else ""
                if duplicates:
                    skip_note += f" · giữ {duplicates} bài đã có"
                self.statusBar().showMessage(
                    f"✅ Đã xếp {added} bài vào hàng đợi ({len(unmatched)} link bị chặn{skip_note})."
                )
                if unmatched:
                    QMessageBox.warning(
                        self,
                        "Link chưa khớp Kênh / Nick BKT",
                        "Các link sau chưa được đưa vào hàng đợi:\n\n" + "\n".join(unmatched[:10]),
                    )
            except Exception as exc:
                self._append_run_log(f"❌ [Lỗi thêm hàng đợi] {exc}")
                QMessageBox.warning(self, "Lỗi thêm hàng đợi", str(exc))

        self._run_async(_resolve_all, _on_resolved)

    def _refresh_queue_table(self) -> None:
        jobs = self.db.list_jobs(limit=250, queue_order=True)
        self.tbl_jobs.setRowCount(len(jobs))
        if any(j["work_mode"] == "action_story" for j in jobs) and self.tbl_jobs.columnWidth(4) < 112:
            self.tbl_jobs.setColumnWidth(4, 112)
        for r, j in enumerate(jobs):
            ch_name = str(j.get("channel_name") or "").strip()
            acc_name = str(j.get("account_name") or f"Acc#{j['account_id']}").strip()
            mode = j["work_mode"]
            source = j["source_url"]
            elapsed, timing_tip = _watch_completion(j)
            if mode == "action_story" or elapsed:
                self.tbl_jobs.setRowHeight(r, 42)
            elif self.tbl_jobs.rowHeight(r) == 42:
                self.tbl_jobs.setRowHeight(r, self.tbl_jobs.verticalHeader().defaultSectionSize())
            if mode == "action_story":
                mode = "Action Story AI"
                source = j.get("title") or source
                try:
                    rendered = json.loads(j.get("mp4_parts_json") or "[]")
                    channel = json.loads(j.get("channel_config_json") or "{}")
                    if rendered and j["status"] in ("completed", "rendered", "uploading"):
                        mode += f" · {len(rendered)} Part"
                    elif channel.get("work_mode") == "action_story":
                        count = max(1, min(10, int(channel.get('split_parts', 2))))
                        done = f"{len(rendered)}/" if j["status"] == "rendering" else ""
                        mode += f" · {done}{count} Part"
                except (AttributeError, TypeError, ValueError):
                    pass
            members_only = (j["status"] == "skipped" and
                            "chỉ dành cho hội viên" in str(j.get("error_msg") or "").casefold())
            status_text = "Bỏ qua" if j["status"] == "skipped" else j["status"]
            if elapsed:
                status_text += f"\n{elapsed}"
            if members_only:
                status_text = "Bỏ qua · Hội viên"
                status_width = self.tbl_jobs.fontMetrics().horizontalAdvance(status_text) + 20
                if self.tbl_jobs.columnWidth(5) < status_width:
                    self.tbl_jobs.setColumnWidth(5, status_width)
            vals = [
                f"#{j['id']}",
                ch_name or "—",
                acc_name,
                source,
                (f"Canh · {mode}" if j.get("source_kind") == "watch" else mode),
                status_text,
            ]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if c == 5 and timing_tip:
                    it.setToolTip(timing_tip)
                if c == 5 and j["status"] == "skipped":
                    it.setToolTip(str(j.get("error_msg") or ""))
                    it.setForeground(QColor("#fbbf24" if members_only else "#94a3b8"))
                if j["work_mode"] == "action_story" and c in (3, 4):
                    it.setToolTip(f"{source}\n{j['source_url']}\n{vals[4]}")
                it.setData(Qt.ItemDataRole.UserRole, int(j["id"]))
                it.setData(Qt.ItemDataRole.UserRole + 1, str(j.get("output_dir") or ""))
                if c == 1 and ch_name:
                    ch_key = ch_name.lower()
                    if ch_key in self._avatar_cache:
                        it.setIcon(self._avatar_cache[ch_key])
                    else:
                        self._ensure_channel_avatar_async(ch_name, str(j.get("channel_youtube_url") or ""))
                elif c == 2 and acc_name and not acc_name.startswith("Acc#"):
                    tt_key = f"tt:{acc_name.lstrip('@').lower()}"
                    if tt_key in self._avatar_cache:
                        it.setIcon(self._avatar_cache[tt_key])
                    else:
                        self._ensure_tiktok_avatar_async(acc_name)
                self.tbl_jobs.setItem(r, c, it)
            jid_row = int(j["id"])
            btn_x = QPushButton("✕")
            btn_x.setToolTip(f"Xóa ngay Job #{jid_row} (nếu đang chạy sẽ tự ngắt & xóa sạch cache config cũ!)")
            btn_x.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_x.setStyleSheet(
                "QPushButton { background: transparent; color: #f87171; border: none; font-weight: 900; font-size: 12px; padding: 0px; }"
                "QPushButton:hover { background: #451a1a; color: #ffffff; border-radius: 4px; }"
            )
            btn_x.clicked.connect(lambda _=False, _id=jid_row: self._delete_jobs_by_ids([_id]))
            self.tbl_jobs.setCellWidget(r, 6, btn_x)

    def _delete_jobs_by_ids(self, jids: list[int]) -> None:
        """Xóa tức thì 1 hoặc nhiều Job khỏi danh sách:
        1) Nếu Job đang chạy -> ngắt ngay FFmpeg / AI / Chrome Uploader.
        2) Xóa khỏi SQLite `jobs`.
        3) Dọn ngầm toàn bộ thư mục MP4 & cache kịch bản `runs/` cũ (giữ lại video gốc đã tải) để thêm lại nhận 100% config mới!
        """
        import threading
        import time

        clean_ids = sorted({int(x) for x in jids if int(x or 0) > 0})
        if not clean_ids:
            return
        snapshots: list[dict[str, Any]] = []
        for jid in clean_ids:
            j_info = self.db.get_job(jid)
            if j_info:
                snapshots.append(j_info)
            if self._worker is not None and self._worker.isRunning():
                self._worker.cancel_single_job(jid)
            self.db.delete_job(jid)

        self._refresh_queue_table()
        self._refresh_accounts_table()
        self.statusBar().showMessage(f"🗑️ Đã xóa {len(clean_ids)} bài & reset cache config cũ — đổi Motip rồi thêm lại sẽ nhận 100% config mới!")

        out_root = Path(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))

        def _bg_purge() -> None:
            time.sleep(0.45)  # Đợi FFmpeg/tiến trình con nhả file handle trên Windows
            for snap in snapshots:
                jid = int(snap["id"])
                od = str(snap.get("output_dir") or "").strip()
                if od and os.path.isdir(od):
                    shutil.rmtree(od, ignore_errors=True)
                # Quét xóa các thư mục job_<jid>_* và _fast_chop_tmp/job_<jid> còn sót
                if out_root.is_dir():
                    shutil.rmtree(out_root / "_fast_chop_tmp" / f"job_{jid}", ignore_errors=True)
                    for sub_acc in out_root.iterdir():
                        if sub_acc.is_dir():
                            for cand in sub_acc.glob(f"job_{jid}_*"):
                                if cand.is_dir():
                                    shutil.rmtree(cand, ignore_errors=True)
                # Xóa cache kịch bản AI/cắt cảnh phụ thuộc config (`runs/`, `variant_history.json`, `comprehension.json`)
                # nhưng GIỮ NGUYÊN `source_video.mp4` & `source_video_low.mp4` để thêm lại không tốn công tải lại YouTube!
                src_u = str(snap.get("source_url") or "").strip()
                if src_u:
                    try:
                        import hashlib

                        temp_root = APP_ROOT / "temp"
                        if temp_root.is_dir():
                            for fname in ("basic_preview_16x9", "youtube_16x9_review"):
                                h10 = hashlib.md5(f"{src_u}|{fname}".encode("utf-8")).hexdigest()[:10]
                                for s_dir in temp_root.glob(f"*_{h10}"):
                                    if s_dir.is_dir():
                                        shutil.rmtree(s_dir / "runs", ignore_errors=True)
                                        for fn in ("variant_history.json", "comprehension.json"):
                                            (s_dir / fn).unlink(missing_ok=True)
                                        for cond_d in s_dir.glob("condense_*"):
                                            if cond_d.is_dir():
                                                shutil.rmtree(cond_d, ignore_errors=True)
                    except Exception:
                        pass

        threading.Thread(target=_bg_purge, daemon=True).start()

    def _delete_selected_job(self) -> None:
        jids: list[int] = []
        for idx in self.tbl_jobs.selectionModel().selectedRows():
            it = self.tbl_jobs.item(idx.row(), 0)
            if it is not None and it.data(Qt.ItemDataRole.UserRole):
                jids.append(int(it.data(Qt.ItemDataRole.UserRole)))
        if not jids and self.tbl_jobs.currentRow() >= 0:
            it = self.tbl_jobs.item(self.tbl_jobs.currentRow(), 0)
            if it is not None and it.data(Qt.ItemDataRole.UserRole):
                jids.append(int(it.data(Qt.ItemDataRole.UserRole)))
        if jids:
            self._delete_jobs_by_ids(jids)

    def _on_job_context_menu(self, pos) -> None:
        it = self.tbl_jobs.itemAt(pos)
        if it is None:
            return
        jid = int(it.data(Qt.ItemDataRole.UserRole) or 0)
        out_dir = str(it.data(Qt.ItemDataRole.UserRole + 1) or "")
        menu = QMenu(self)
        if out_dir and os.path.isdir(out_dir):
            a_up = QAction("📤 Đăng Tiếp Bài Này (Dùng MP4 Đã Render)", self)
            a_up.triggered.connect(lambda: self._resume_upload_single_job(jid))
            menu.addAction(a_up)
            a_open = QAction("📂 Mở thư mục MP4 bài này", self)
            a_open.triggered.connect(lambda: os.startfile(out_dir))
            menu.addAction(a_open)
        a_del = QAction(f"🗑️ Xóa ngay Job #{jid} (Ngắt chạy & Xóa cache config cũ)", self)
        a_del.triggered.connect(lambda: self._delete_jobs_by_ids([jid]))
        menu.addAction(a_del)
        menu.exec(self.tbl_jobs.viewport().mapToGlobal(pos))

    def _resume_upload_single_job(self, jid: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Đang chạy", "Hàng đợi Render & Auto-Up đang chạy rồi!")
            return
        prev_job = self.db.get_job(int(jid)) or {}
        if not prev_job:
            return
        prev_status = str(prev_job.get("status") or "completed")
        self.db.update_job_stage(int(jid), status="pending", error_msg="", owner_pid=0)
        self._refresh_queue_table()
        if not self._start_v2_queue(auto_up=True, only_job_id=int(jid)):
            self.db.update_job_stage(int(jid), status=prev_status,
                                     error_msg=str(prev_job.get("error_msg") or ""), owner_pid=0)
            self._refresh_queue_table()

    def _on_job_double_clicked(self, row: int, _col: int) -> None:
        it = self.tbl_jobs.item(row, 0)
        if it is not None:
            out_dir = str(it.data(Qt.ItemDataRole.UserRole + 1) or "")
            if out_dir and os.path.isdir(out_dir):
                os.startfile(out_dir)

    def _start_v2_queue(
        self,
        auto_up: bool = True,
        silent: bool = False,
        job_source_filter: str | None = None,
        only_job_id: int | None = None,
    ) -> bool:
        if self._worker is not None and self._worker.isRunning():
            if not silent:
                QMessageBox.information(self, "Đang chạy", "Hàng đợi Render & Auto-Up đang chạy rồi!")
            return False
        if self.db.skip_posted_watch_jobs(enforce_group_daily=auto_up, resume_job_id=only_job_id):
            self._refresh_queue_table()
        pending = [
            job for job in self.db.list_jobs(limit=1000, queue_order=True)
            if job.get("status") == "pending"
            and (not job_source_filter or job.get("source_kind") == job_source_filter)
            and (only_job_id is None or int(job["id"]) == int(only_job_id))
        ]
        if not pending:
            if not silent:
                QMessageBox.information(self, "Hàng đợi trống", "Chưa có link YouTube nào đang chờ ('pending')!")
            return False
        deferred_accounts: set[int] = set()
        deferred_job_ids: set[int] = set()
        continuing_jobs: list[dict[str, Any]] = []
        if auto_up:
            from core.post_status import get_accounts_today_status, is_job_upload_continuation

            uploadable_jobs: list[dict[str, Any]] = []
            for j in pending:
                aid = int(j.get("account_id") or 0)
                ch_id = j.get("channel_id")
                if not ch_id:
                    acc_tmp = self.db.get_account(aid) or {}
                    ch_id = acc_tmp.get("channel_id")
                ch_obj = self.db.get_channel(int(ch_id)) if ch_id else None
                if ch_obj:
                    cfg_j = ch_obj.get("config") or {}
                else:
                    cfg_j = (self.db.get_account(aid) or {}).get("config") or {}
                if str(cfg_j.get("export_mode") or "mp4_auto_up").strip().lower() != "mp4_auto_up":
                    continue
                if is_job_upload_continuation(j):
                    continuing_jobs.append(j)
                    continue
                uploadable_jobs.append(j)
            try:
                start_today_map = get_accounts_today_status(
                    self.db, [int(j.get("account_id") or 0) for j in uploadable_jobs], include_capcut=False,
                ) if uploadable_jobs else {}
            except Exception:
                start_today_map = {}
            start_posted_ids = {aid for aid, st in start_today_map.items() if st.get("posted_today")}
            if silent and start_posted_ids:
                # A Nick can have posted for a different channel before being reassigned.
                continuing_accounts = {int(j.get("account_id") or 0) for j in continuing_jobs}
                deferred_accounts = start_posted_ids - continuing_accounts
                deferred_job_ids = {int(j["id"]) for j in uploadable_jobs
                                    if int(j.get("account_id") or 0) in start_posted_ids}
                pending = [job for job in pending if int(job["id"]) not in deferred_job_ids
                           and int(job.get("account_id") or 0) not in deferred_accounts]
                if job_source_filter == "watch":
                    self.db.skip_blocked_watch_jobs(deferred_job_ids)
                    self._refresh_queue_table()
                    message = (f"Bỏ qua {len(deferred_job_ids)} bài Canh vì nick đã đăng hôm nay. "
                               "Muốn chạy video này, hãy dán link thủ công.")
                else:
                    message = (f"{len(deferred_job_ids)} bài mới trên {len(start_posted_ids)} nick đã đăng hôm nay "
                               "cần xác nhận bằng nút Render & Đăng.")
                self._append_run_log(f"[Canh] {message}")
                if not pending:
                    self.statusBar().showMessage(message)
                    return False
            elif start_posted_ids:
                seen_start: set[int] = set()
                start_posted_items: list[tuple[str, dict[str, Any]]] = []
                for j in uploadable_jobs:
                    aid = int(j.get("account_id") or 0)
                    if aid in start_posted_ids and aid not in seen_start:
                        seen_start.add(aid)
                        start_posted_items.append(
                            (str(j.get("account_name") or f"Nick #{aid}"), start_today_map[aid])
                        )
                if not self._confirm_nicks_posted_today(
                    start_posted_items,
                    "bắt đầu Render & Đăng",
                    reject_hint="Bấm 'Không' để hủy — hàng đợi sẽ KHÔNG chạy.",
                ):
                    self._append_run_log(
                        "⏹️ [Hủy chạy] Nick đã đăng hôm nay nhưng chưa được xác nhận → KHÔNG chạy hàng đợi."
                    )
                    self.statusBar().showMessage("⏹️ Đã hủy chạy hàng đợi vì Nick đã đăng hôm nay (chưa xác nhận).")
                    return False
        for job in continuing_jobs:
            self._append_run_log(
                f"♻️ [Đăng tiếp · Job #{job['id']}] Bài đã đăng một phần. "
                "Tiếp tục các Part còn thiếu từ MP4 đã lưu, bỏ qua Part đã đăng."
            )
        out_root = Path(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))
        out_root.mkdir(parents=True, exist_ok=True)
        allowed_job_ids = {int(only_job_id)} if only_job_id is not None else None
        if silent and continuing_jobs:
            # Check newly arriving jobs again after completing these retries.
            allowed_job_ids = {int(job["id"]) for job in pending}
        self._worker = V2PipelineWorker(
            db=self.db,
            v2_settings=self.v2_settings,
            output_root=out_root,
            auto_upload=bool(auto_up),
            parent=self,
            job_source_filter=job_source_filter,
            deferred_accounts=deferred_accounts,
            allowed_job_ids=allowed_job_ids,
            deferred_job_ids=deferred_job_ids,
        )
        self._worker.log_line.connect(self._append_run_log)
        self._worker.queue_changed.connect(self._refresh_queue_table)
        self._worker.queue_changed.connect(self._refresh_accounts_table)
        self._worker.queue_changed.connect(self._refresh_sidebar_status)
        self._worker.finished_all.connect(self._on_v2_queue_finished)
        self.btn_run_auto_up.setEnabled(False)
        self.btn_run_only.setEnabled(False)
        self.btn_stop_queue.setEnabled(True)
        source_label = " · chỉ video Canh" if job_source_filter == "watch" else ""
        self._append_run_log(
            f"▶️ Bắt đầu chạy {len(pending)} bài{source_label} "
            f"({'Render + Auto-Up' if auto_up else 'Chỉ Render MP4'})..."
        )
        self._worker.start()
        return True

    def _stop_v2_queue(self) -> None:
        self._watch_auto_resume = False
        if self.db.reset_watch_session():
            self._refresh_queue_table()
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.btn_stop_queue.setEnabled(False)

    def _retry_failed_jobs(self) -> None:
        cnt = self.db.retry_failed_jobs()
        self._refresh_queue_table()
        self.statusBar().showMessage(f"🔄 Đã đưa {cnt} bài lỗi quay lại 'pending'.")

    def _append_run_log(self, line: str) -> None:
        if hasattr(self, "txt_run_log"):
            self.txt_run_log.appendPlainText(line)
            self.txt_run_log.moveCursor(QTextCursor.MoveOperation.End)
            self.txt_run_log.ensureCursorVisible()
            sb = self.txt_run_log.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())
        try:
            with open(self.data_dir / "v2_live.log", "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().strftime('%H:%M:%S')} {line}\n")
        except Exception:
            pass

    def _on_v2_queue_finished(self, summary: str) -> None:
        self.btn_run_auto_up.setEnabled(True)
        self.btn_run_only.setEnabled(True)
        self.btn_stop_queue.setEnabled(False)
        self._refresh_queue_table()
        self._refresh_accounts_table()
        self._refresh_sidebar_status()
        self.statusBar().showMessage(f"🏁 {summary}")
        if self._watch_auto_resume:
            QTimer.singleShot(300, self._resume_watched_queue_if_pending)
        if getattr(self, "_pending_update", None):
            QTimer.singleShot(800, self._apply_pending_update_if_any)

    # ==================================================================
    # PAGE 1: YOUTUBE CHANNELS POOL (COMPACT COLUMNS + DOUBLE-CLICK)
    # ==================================================================
    def _build_page_channels(self) -> QWidget:
        pg = QWidget()
        lay = QVBoxLayout(pg)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        tb = QHBoxLayout()
        tb.setSpacing(6)

        self.cmb_ch_filter = QComboBox()
        self.cmb_ch_filter.setFixedWidth(128)
        self.cmb_ch_filter.addItem("Tất cả kênh", "all")
        self.cmb_ch_filter.addItem("● Đang gắn", "active")
        self.cmb_ch_filter.addItem("○ Dự bị", "backup")
        self.cmb_ch_filter.currentIndexChanged.connect(self._refresh_channels_table)
        tb.addWidget(self.cmb_ch_filter)

        self.edt_ch_search = QLineEdit()
        self.edt_ch_search.setMinimumWidth(90)
        self.edt_ch_search.setPlaceholderText("Tìm kênh, @handle, ghi chú...")
        self.edt_ch_search.textChanged.connect(self._refresh_channels_table)
        tb.addWidget(self.edt_ch_search, 1)

        self.lbl_ch_stats = QLabel("0 kênh")
        self.lbl_ch_stats.setToolTip("Tổng số kênh (● Đang gắn Nick · ○ Kho dự bị)")
        self.lbl_ch_stats.setStyleSheet("color: #38bdf8; font-weight: 700; font-size: 11px; padding: 0 2px;")
        tb.addWidget(self.lbl_ch_stats)
        lay.addLayout(tb)

        actions = QHBoxLayout()
        actions.setSpacing(6)

        btn_add_ch = QPushButton("+ Thêm Kênh")
        btn_add_ch.setProperty("class", "btn-success")
        btn_add_ch.clicked.connect(self._add_channel_dialog)
        actions.addWidget(btn_add_ch)

        btn_edit_ch = self.btn_edit_channel = QPushButton("⚙️ Sửa / Thêm link")
        btn_edit_ch.setToolTip("Mở kênh để thêm link YouTube hoặc chỉnh Motip dùng chung")
        btn_edit_ch.setProperty("class", "btn-primary")
        btn_edit_ch.clicked.connect(self._edit_selected_channel)
        actions.addWidget(btn_edit_ch)

        btn_vis_ch = QPushButton("👁️ Khung/HDR")
        btn_vis_ch.setToolTip("Mở Studio của kênh đang chọn")
        btn_vis_ch.clicked.connect(self._open_studio_for_selected_channel)
        actions.addWidget(btn_vis_ch)

        btn_del_ch = QPushButton("🗑️")
        btn_del_ch.setProperty("class", "btn-danger")
        btn_del_ch.setFixedWidth(30)
        btn_del_ch.setToolTip("Xóa kênh đang chọn")
        btn_del_ch.clicked.connect(self._delete_selected_channel)
        actions.addWidget(btn_del_ch)

        btn_ref_ch = QPushButton("↻")
        btn_ref_ch.setFixedWidth(30)
        btn_ref_ch.setToolTip("Làm mới Kho YouTube và quét lại Convitcon khi đã đăng nhập")
        btn_ref_ch.clicked.connect(self._refresh_channel_pool)
        actions.addWidget(btn_ref_ch)
        actions.addStretch()
        self.chk_ch_details = QCheckBox("Link / ghi chú")
        self.chk_ch_details.setToolTip("Hiện thêm cột link và ghi chú. Rê chuột vào tên kênh để xem nhanh thông tin đầy đủ.")
        actions.addWidget(self.chk_ch_details)
        lay.addLayout(actions)

        self.tbl_channels = QTableWidget(0, 10)
        check_mark = Path(__file__).resolve().parent / "assets" / "check_white.png"
        self.tbl_channels.setStyleSheet(f"""
            QTableWidget::indicator {{
                width: 14px; height: 14px; margin-left: 18px;
                border: 1px solid #607b93; border-radius: 4px; background: #0b131c;
            }}
            QTableWidget::indicator:checked {{
                border-color: #10b981; background: #059669; image: url("{check_mark.as_posix()}");
            }}
        """)
        self.tbl_channels.setAlternatingRowColors(True)
        self.tbl_channels.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_channels.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_channels.verticalHeader().setVisible(False)
        self.tbl_channels.verticalHeader().setDefaultSectionSize(34)
        self.tbl_channels.setIconSize(QSize(24, 24))
        self.tbl_channels.setWordWrap(False)
        self.tbl_channels.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tbl_channels.setHorizontalHeaderLabels([
            "Kênh YouTube",
            "Link / @Handle",
            "Nick TikTok",
            "Chế độ",
            "Khung hình",
            "Ghi chú",
            "Web",
            "Canh V2",
            "Số kênh",
            "Giờ đăng dự kiến (VN)",
        ])
        hc = self.tbl_channels.horizontalHeader()
        hc.setMinimumSectionSize(36)
        hc.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hc.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        hc.setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
        hc.setSectionResizeMode(8, QHeaderView.ResizeMode.Fixed)
        hc.setSectionResizeMode(9, QHeaderView.ResizeMode.Interactive)
        self.tbl_channels.setColumnWidth(6, 48)
        self.tbl_channels.setColumnWidth(7, 64)
        self.tbl_channels.setColumnWidth(8, 60)
        self.tbl_channels.setColumnWidth(9, 226)
        self.tbl_channels.setColumnHidden(1, True)
        self.tbl_channels.setColumnHidden(5, True)
        self.chk_ch_details.toggled.connect(self._toggle_channel_details)
        self._web_icons = {state: _web_status_icon(state, color) for state, (color, _) in _WEB_STATES.items()}
        self.tbl_channels.setItemDelegateForColumn(6, _WebStatusDelegate(self.tbl_channels))
        self.tbl_channels.horizontalHeaderItem(6).setToolTip(
            "Trạng thái kênh trên Convitcon. Rê chuột vào biểu tượng để xem chi tiết."
        )
        self.tbl_channels.horizontalHeaderItem(7).setToolTip(_WATCH_TOGGLE_HINT)
        self.tbl_channels.horizontalHeaderItem(9).setToolTip(
            "Giờ đăng dự kiến theo Việt Nam (UTC+7), lấy từ thống kê Convitcon.\n"
            "Chấm xanh trước giờ cho biết kênh có video dài mỗi ngày trong 7 ngày trọn vẹn gần nhất."
        )
        daily_pixmap = QPixmap(32, 32)
        daily_pixmap.setDevicePixelRatio(2)
        daily_pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(daily_pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#10b981"))
        painter.drawEllipse(3, 3, 10, 10)
        painter.end()
        self._daily_schedule_icon = QIcon(daily_pixmap)
        self._refreshing_channels_table = False
        self.tbl_channels.itemChanged.connect(self._on_channel_watch_item_changed)
        self.tbl_channels.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tbl_channels.customContextMenuRequested.connect(self._on_channel_context_menu)
        self.tbl_channels.cellDoubleClicked.connect(self._on_channel_double_clicked)
        lay.addWidget(self.tbl_channels, 1)
        return pg

    def _toggle_channel_details(self, visible: bool) -> None:
        self.tbl_channels.setColumnHidden(1, not visible)
        self.tbl_channels.setColumnHidden(5, not visible)

    @staticmethod
    def _make_circle_icon(img_path: str, size: int = 32) -> QIcon | None:
        if not img_path or not os.path.isfile(img_path):
            return None
        pm = QPixmap(img_path)
        if pm.isNull():
            return None
        pm = pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        out = QPixmap(size, size)
        out.fill(Qt.GlobalColor.transparent)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        path.addEllipse(0, 0, size, size)
        painter.setClipPath(path)
        painter.drawPixmap((size - pm.width()) // 2, (size - pm.height()) // 2, pm)
        painter.end()
        return QIcon(out)

    def _ensure_channel_avatar_async(self, ch_name: str, yt_url: str) -> None:
        if "--self-test" in sys.argv:
            return
        key = ch_name.strip().lower()
        if not key or key in self._avatar_cache or key in self._avatar_inflight:
            return
        url = (yt_url or "").strip()
        if not url:
            return
        if url.startswith("@"):
            url = f"https://www.youtube.com/{url}"
        self._avatar_inflight.add(key)

        def _fetch():
            from core.channel_avatar import fetch_channel_info_and_avatar
            return fetch_channel_info_and_avatar(url)

        def _done(info, _err):
            self._avatar_inflight.discard(key)
            channel_id = str((info or {}).get("channel_id") or "").strip()
            identity = ConvitconVPSClient._channel_identity(url)
            if identity and re.fullmatch(r"UC[A-Za-z0-9_-]{22}", channel_id):
                self._youtube_channel_ids[identity] = channel_id
                self._refresh_channel_schedule_cells()
            av_p = str((info or {}).get("avatar_path") or "")
            ico = self._make_circle_icon(av_p, 28)
            if ico:
                self._avatar_cache[key] = ico
                for r in range(self.tbl_channels.rowCount()):
                    it = self.tbl_channels.item(r, 0)
                    if it and it.text().strip().lower() == key:
                        it.setIcon(ico)
                for r in range(self.tbl_accounts.rowCount()):
                    it = self.tbl_accounts.item(r, 1)
                    if it and it.text().strip().lower() == key:
                        it.setIcon(ico)
                for r in range(self.tbl_jobs.rowCount()):
                    it = self.tbl_jobs.item(r, 1)
                    if it and it.text().strip().lower() == key:
                        it.setIcon(ico)

        self._run_async(_fetch, _done)

    def _ensure_tiktok_avatar_async(self, acc_name: str) -> None:
        if "--self-test" in sys.argv:
            return
        from core.channel_avatar import normalize_tiktok_handle

        handle = normalize_tiktok_handle(acc_name)
        if not handle:
            return
        tt_key = f"tt:{handle.lower()}"
        if tt_key in self._avatar_cache or tt_key in self._avatar_inflight:
            return
        self._avatar_inflight.add(tt_key)

        def _fetch():
            from core.channel_avatar import fetch_tiktok_profile_info
            return fetch_tiktok_profile_info(handle)

        def _done(info, _err):
            self._avatar_inflight.discard(tt_key)
            av_p = str((info or {}).get("avatar_path") or "")
            ico = self._make_circle_icon(av_p, 28)
            if ico:
                self._avatar_cache[tt_key] = ico
                h_low = handle.lower()
                for r in range(self.tbl_accounts.rowCount()):
                    it = self.tbl_accounts.item(r, 0)
                    if it and it.text().strip().lstrip("@").lower() == h_low:
                        it.setIcon(ico)
                for r in range(self.tbl_channels.rowCount()):
                    it = self.tbl_channels.item(r, 2)
                    if it and it.text().replace("🟢", "").strip().lstrip("@").lower() == h_low:
                        it.setIcon(ico)
                for r in range(self.tbl_jobs.rowCount()):
                    it = self.tbl_jobs.item(r, 2)
                    if it and it.text().strip().lstrip("@").lower() == h_low:
                        it.setIcon(ico)

        self._run_async(_fetch, _done)

    def _channel_web_status(self, channel: dict[str, Any]) -> str:
        if not self._vps_channels_scan_complete:
            return "unchecked"
        url = str(channel.get("youtube_url") or "").strip()
        if not url:
            return "no_link"
        if self._vps_client.find_matching_channel(
            self._vps_channels, url, allow_name_fallback=False,
            resolved_ids=getattr(self, "_youtube_channel_ids", {}),
        ):
            return "present"
        if self._vps_client.find_matching_channel(self._vps_channels, url, channel["name"]):
            return "same_name"
        return "missing"

    def _channel_schedule_view(self, channel: dict[str, Any], *, now: datetime | None = None) -> ScheduleView:
        return channel_schedule_view(
            channel, getattr(self, "_vps_schedules", {}), getattr(self, "_vps_channels", []),
            connected=getattr(self, "_vps_logged_in", False),
            fetched=getattr(self, "_vps_schedules_loaded", False),
            error=getattr(self, "_vps_schedule_error", ""),
            resolved_ids=getattr(self, "_youtube_channel_ids", {}),
            resolving=getattr(self, "_vps_schedule_resolving", set()),
            now=now,
        )

    def _set_channel_schedule_cell(self, row: int, channel: dict[str, Any]) -> None:
        view = self._channel_schedule_view(channel)
        item = QTableWidgetItem(view.text)
        item.setData(Qt.ItemDataRole.UserRole, int(channel["id"]))
        item.setToolTip(view.tooltip)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, view.tooltip)
        item.setForeground(QColor("#7dd3fc" if view.next_at or view.daily_regular else "#94a3b8"))
        if view.daily_regular:
            item.setIcon(self._daily_schedule_icon)
        self.tbl_channels.setItem(row, 9, item)

    def _set_channel_web_status_cell(self, row: int, channel: dict[str, Any]) -> None:
        state = self._channel_web_status(channel)
        description = _WEB_STATES[state][1]
        item = QTableWidgetItem(self._web_icons[state], "")
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        item.setToolTip(description)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, description)
        item.setData(Qt.ItemDataRole.UserRole, int(channel["id"]))
        self.tbl_channels.setItem(row, 6, item)

    def _refresh_channel_schedule_cells(self) -> None:
        channels = {int(channel["id"]): channel for channel in self.db.list_channel_collections()}
        self._refreshing_channels_table = True
        try:
            for row in range(self.tbl_channels.rowCount()):
                channel_id = int(self.tbl_channels.item(row, 0).data(Qt.ItemDataRole.UserRole) or 0)
                if channel_id in channels:
                    self._set_channel_web_status_cell(row, channels[channel_id])
                    self._set_channel_schedule_cell(row, channels[channel_id])
        finally:
            self._refreshing_channels_table = False
        if hasattr(self, "tbl_accounts") and self.tbl_accounts.isVisible():
            self._refresh_accounts_table(load_avatars=False)

    def _refresh_channels_table(self) -> None:
        q = self.edt_ch_search.text().strip() if hasattr(self, "edt_ch_search") else ""
        flt = str(self.cmb_ch_filter.currentData() or "all") if hasattr(self, "cmb_ch_filter") else "all"
        all_chs = self.db.list_channel_collections(search=q)
        active_cnt = sum(1 for c in all_chs if int(c.get("assigned_count") or 0) > 0)
        backup_cnt = len(all_chs) - active_cnt
        if hasattr(self, "lbl_ch_stats"):
            self.lbl_ch_stats.setText(f"{len(all_chs)} ({active_cnt}●/{backup_cnt}○)")

        chs = [
            c for c in all_chs
            if flt == "all"
            or (flt == "active" and int(c.get("assigned_count") or 0) > 0)
            or (flt == "backup" and int(c.get("assigned_count") or 0) == 0)
        ]

        self._refreshing_channels_table = True
        self.tbl_channels.setRowCount(len(chs))
        mode_labels = {"review": "Review AI", "condense": "Thu Gọn", "documentary": "Phóng Sự 50/50", "fast_chop": "⚡ Băm Nhanh"}
        for r, c in enumerate(chs):
            assigned = str(c.get("assigned_accounts") or "").strip()
            st_txt = f"🟢 {assigned}" if assigned else "🟡 Dự bị"
            cfg = c["config"]
            fs = cfg.get("frame_sub") or {}
            wm = cfg.get("work_mode", "review")
            if wm == "fast_chop":
                m_txt = f"⚡ Băm Nhanh · -{cfg.get('trim_start_sec',5)}s/-{cfg.get('trim_end_sec',10)}s · {cfg.get('split_parts',2)}P"
            elif wm == "action_story":
                count = max(1, min(10, int(cfg.get("split_parts", 2))))
                speed = f"{float(cfg.get('final_speed', 1.20)):.2f}".replace(".", ",")
                m_txt = f"Action Story AI · {count} Part · {speed}× · > 01:30/Part"
            else:
                m_txt = f"{mode_labels.get(wm, 'Review AI')} · {cfg.get('duration_percent',30)}% · {cfg.get('split_parts',2)}P"
            p_tag = "Part" if fs.get("show_part_badge", True) else "NoPart"
            f_txt = f"{fs.get('aspect_ratio','9:16')} · {background_label(fs)} · {p_tag}"
            if wm != "fast_chop":
                f_txt += " · Sub gốc" if _subtitle_preference(cfg) else " · NoSub"
            ch_key = c["name"].strip().lower()
            vals = [c["name"], c.get("youtube_url") or "—", st_txt, m_txt, f_txt, c.get("notes") or ""]
            for col, val in enumerate(vals):
                it = QTableWidgetItem(val)
                it.setToolTip(val)
                if col == 3 and wm == "action_story":
                    it.setText(f"Action Story · {count}P")
                it.setData(Qt.ItemDataRole.UserRole, int(c["id"]))
                if col == 0:
                    details = [c["name"], *c.get("youtube_urls", [str(c.get("youtube_url") or "")])]
                    if c.get("group_name"):
                        details.append(f"Nhóm {c['group_name']}")
                    if c.get("notes"):
                        details.append(str(c["notes"]))
                    it.setToolTip("\n".join(text for text in details if text))
                    if ch_key in self._avatar_cache and isinstance(self._avatar_cache[ch_key], QIcon):
                        it.setIcon(self._avatar_cache[ch_key])
                    else:
                        self._ensure_channel_avatar_async(c["name"], str(c.get("youtube_url") or ""))
                elif col == 2 and assigned:
                    first_acc = assigned.split(",")[0].strip().lstrip("@")
                    tt_key = f"tt:{first_acc.lower()}"
                    if tt_key in self._avatar_cache and isinstance(self._avatar_cache[tt_key], QIcon):
                        it.setIcon(self._avatar_cache[tt_key])
                    else:
                        self._ensure_tiktok_avatar_async(first_acc)
                self.tbl_channels.setItem(r, col, it)
            self._set_channel_web_status_cell(r, c)

            watch_item = QTableWidgetItem()
            watch_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            watch_item.setData(Qt.ItemDataRole.UserRole, int(c["id"]))
            watch_item.setCheckState(
                Qt.CheckState.Checked if bool(c.get("watch_enabled")) else Qt.CheckState.Unchecked
            )
            remote_id = str(c.get("vps_channel_id") or "").strip()
            day_hint = (
                f"Nhóm {c['group_name']} chọn một video nguồn mỗi ngày UTC cho nick đang gán, gồm toàn bộ Part."
                if c.get("group_id") else _WATCH_DAY_HINT
            )
            watch_item.setToolTip(
                f"Đã bật Canh trên {DEFAULT_SERVER_URL} · {remote_id}\n{day_hint}"
                if bool(c.get("watch_enabled")) and remote_id
                else "Bật hoặc tắt Canh trên ReviewVideo V2 ở máy này.\n" + day_hint
            )
            self.tbl_channels.setItem(r, 7, watch_item)
            group_item = QTableWidgetItem(f"{c.get('member_count', 1)} kênh")
            group_item.setData(Qt.ItemDataRole.UserRole, int(c["id"]))
            group_item.setToolTip('\n'.join([str(c.get("group_name") or c["name"]), *c.get("youtube_urls", [])]))
            self.tbl_channels.setItem(r, 8, group_item)
            self._set_channel_schedule_cell(r, c)

        self._refreshing_channels_table = False
        self._refresh_sidebar_status()
        if hasattr(self, "tbl_accounts") and self.tbl_accounts.isVisible():
            self._refresh_accounts_table(load_avatars=False)

    def _refresh_channel_pool(self) -> None:
        self._vps_schedule_resolved.clear()
        self._refresh_channels_table()
        if not self._vps_logged_in:
            return

        self.statusBar().showMessage("Đang quét lại danh sách kênh trên Convitcon...")

        def _done(result, err):
            if err:
                self.statusBar().showMessage(f"Không quét được danh sách web: {err}", 5000)
                return
            ok, channels, message = result or (False, [], "Không có phản hồi từ máy chủ.")
            if not ok:
                self.statusBar().showMessage(f"Không quét được danh sách web: {message}", 5000)
                return
            self.statusBar().showMessage(
                f"Đã quét xong: thấy {len(channels)} kênh trên Convitcon.", 5000
            )
            self._sync_watched_vps_channel_notes(remote_channels=channels)

        self._vps_bridge.run(self._vps_client.fetch_my_channels_checked, _done)

    def _selected_channel_id(self) -> int:
        row = self.tbl_channels.currentRow()
        if row < 0:
            return 0
        it = self.tbl_channels.item(row, 0)
        return int(it.data(Qt.ItemDataRole.UserRole) or 0) if it is not None else 0

    def _edit_selected_channel(self) -> None:
        cid = self._selected_channel_id()
        if not cid:
            QMessageBox.information(self, "Chọn kênh", "Hãy chọn 1 kênh YouTube trong bảng rồi bấm '⚙️ Motip'!")
            return
        self._open_channel_editor(cid)

    @staticmethod
    def _build_channel_videos_browser_url(raw_url: str, fallback_name: str = "") -> str:
        raw = str(raw_url or "").strip().rstrip("/")
        if not raw:
            q = urllib.parse.quote_plus(str(fallback_name or "").strip())
            return f"https://www.youtube.com/results?search_query={q}" if q else "https://www.youtube.com"
        if raw.startswith("@"):
            url = f"https://www.youtube.com/{raw}"
        elif raw.upper().startswith("UC") and "/" not in raw and "." not in raw:
            url = f"https://www.youtube.com/channel/{raw}"
        elif not raw.lower().startswith(("http://", "https://")):
            url = f"https://www.youtube.com/@{raw.lstrip('@')}" if "." not in raw else f"https://{raw}"
        else:
            url = raw
        low = url.lower()
        if ("youtube.com/" in low) and not any(
            seg in low for seg in ("/videos", "/shorts", "/streams", "/playlists", "/watch", "/results", "/featured")
        ):
            url = url.rstrip("/") + "/videos"
        return url

    def _open_channel_in_browser(self, channel_id: int) -> None:
        import webbrowser

        ch = self.db.get_channel(int(channel_id))
        if not ch:
            return
        target_url = self._build_channel_videos_browser_url(str(ch.get("youtube_url") or ""), str(ch.get("name") or ""))
        opened = QDesktopServices.openUrl(QUrl(target_url))
        if not opened:
            webbrowser.open(target_url)
        self.statusBar().showMessage(f"🌐 Đã mở danh sách video kênh '{ch['name']}' trên trình duyệt: {target_url}")

    def _open_studio_for_selected_channel(self) -> None:
        cid = self._selected_channel_id()
        if not cid:
            QMessageBox.information(self, "Chọn kênh", "Hãy chọn 1 kênh YouTube trong bảng trước!")
            return
        ch = self.db.get_channel(cid)
        if not ch:
            return
        cfg = _motif_config(ch["config"])
        subtitles_available = cfg["work_mode"] != "fast_chop"
        dlg = CapCutFrameSubDialog(cfg["frame_sub"], account_name=ch["name"], parent=self,
                                   subtitles_available=subtitles_available)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_cfg:
            cfg["frame_sub"] = dlg.saved_cfg
            enabled = subtitles_available and dlg.saved_cfg.get("sub_enabled", True)
            cfg["frame_sub"]["sub_enabled"] = enabled
            cfg["subtitle_mode"] = "original" if enabled else "off"
            clear_fast_chop_subtitles(cfg)
            self.db.upsert_channel(
                name=ch["name"],
                youtube_url=str(ch.get("youtube_url") or ""),
                notes=str(ch.get("notes") or ""),
                config=cfg,
                channel_id=cid,
            )
            self._remember_last_motif_config(cfg)
            self._refresh_all_views()
            self.statusBar().showMessage(f"💾 Đã lưu cấu hình Studio cho '{ch['name']}'.")

    def _delete_selected_channel(self) -> None:
        cid = self._selected_channel_id()
        if not cid:
            return
        ch = self.db.get_channel(cid)
        if ch:
            self._delete_channel_by_id(cid, ch["name"])

    def _on_channel_context_menu(self, pos) -> None:
        it = self.tbl_channels.itemAt(pos)
        if it is None:
            return
        cid = int(it.data(Qt.ItemDataRole.UserRole) or 0)
        ch = self.db.get_channel(cid)
        if not ch:
            return
        menu = QMenu(self)
        a_open_web = QAction(f"🌐 Mở kênh '{ch['name']}' trên trình duyệt (Chọn video)", self)
        a_open_web.triggered.connect(lambda: self._open_channel_in_browser(cid))
        a_edit = QAction(f"⚙️ Sửa / Thêm link YouTube cho '{ch['name']}'", self)
        a_edit.triggered.connect(lambda: self._open_channel_editor(cid))
        a_vis = QAction("👁️ Mở Studio Khung Hình · Part · HDR", self)
        a_vis.triggered.connect(self._open_studio_for_selected_channel)
        a_del = QAction("🗑️ Xóa kênh", self)
        a_del.triggered.connect(lambda: self._delete_channel_by_id(cid, ch["name"]))
        menu.addAction(a_open_web)
        menu.addSeparator()
        menu.addAction(a_edit)
        menu.addAction(a_vis)
        menu.addSeparator()
        menu.addAction(a_del)
        menu.exec(self.tbl_channels.viewport().mapToGlobal(pos))

    def _on_channel_double_clicked(self, row: int, _col: int) -> None:
        it = self.tbl_channels.item(row, 0)
        if it is not None:
            cid = int(it.data(Qt.ItemDataRole.UserRole) or 0)
            if cid:
                self._open_channel_editor(cid)

    def _open_channel_editor(self, channel_id: int) -> None:
        ch = self.db.get_channel_collection(int(channel_id))
        if not ch:
            return
        dlg = ChannelMotifDialog(ch, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                new_name = dlg.edt_name.text().strip() or ch["name"]
                before_ids = list(ch["member_ids"])
                self.db.save_channel_collection(
                    int(ch["id"]),
                    name=new_name,
                    youtube_url=dlg.edt_url.text().strip(),
                    notes=dlg.edt_notes.text().strip(),
                    config=dlg.cfg,
                    extra_urls=dlg.edt_extra_youtube_urls.toPlainText().splitlines(),
                )
                self._remember_last_motif_config(dlg.cfg)
                self._refresh_all_views()
                after = self.db.get_channel_collection(int(ch["id"]))
                self._sync_watched_vps_channel_notes(before_ids + after["member_ids"])
                self._ensure_watched_channel_registrations(after["member_ids"])
                self.statusBar().showMessage(f"💾 Đã lưu {new_name} · {after['member_count']} kênh dùng chung nick và Motip.")
            except Exception as exc:
                QMessageBox.warning(self, "Lỗi lưu kênh", str(exc))

    def _add_channel_dialog(self) -> None:
        dlg = AddChannelDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                final_url = dlg.get_normalized_url()
                ch_name = dlg.edt_name.text().strip()
                seed_cfg = self._get_seed_motif_config() if dlg.copy_last_motif.isChecked() else None
                new_id = self.db.upsert_channel(
                    name=ch_name,
                    youtube_url=final_url,
                    notes=dlg.edt_notes.text().strip(),
                    config=seed_cfg,
                )
                av_path = str(dlg._fetched_info.get("avatar_path") or "").strip()
                if av_path and Path(av_path).is_file():
                    ico = self._make_circle_icon(av_path, 28)
                    if ico:
                        self._avatar_cache[ch_name.lower()] = ico
                self._refresh_channels_table()
                self._open_channel_editor(new_id)
            except Exception as exc:
                QMessageBox.warning(self, "Lỗi thêm kênh", str(exc))

    def _delete_channel_by_id(self, cid: int, name: str) -> None:
        if QMessageBox.question(self, "Xác nhận xóa kênh", f"Xóa kênh YouTube '{name}' khỏi kho?") == QMessageBox.StandardButton.Yes:
            username = self._vps_client.username or self.v2_settings.get("convitcon_username", "")
            self.db.set_vps_note_owner(int(cid), username)
            self.db.delete_channel(int(cid))
            self._refresh_all_views()
            self._sync_watched_vps_channel_notes([int(cid)])

    # ==================================================================
    # PAGE 2: TIKTOK BKT ACCOUNTS (AUTOTT SINGLE-TOOLBAR + DOUBLE-CLICK)
    # ==================================================================
    def _build_page_accounts(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        tb = QHBoxLayout()
        tb.setSpacing(6)

        btn_add = QPushButton("+ Thêm Nick BKT")
        btn_add.setProperty("class", "btn-success")
        btn_add.clicked.connect(self._add_account)
        tb.addWidget(btn_add)

        btn_edit = QPushButton("🔄 Sửa / Đổi Kênh")
        btn_edit.setProperty("class", "btn-primary")
        btn_edit.clicked.connect(self._edit_selected_account)
        tb.addWidget(btn_edit)

        btn_del = QPushButton("🗑️ Xóa")
        btn_del.setProperty("class", "btn-danger")
        btn_del.clicked.connect(self._delete_selected_account)
        tb.addWidget(btn_del)

        self.edt_search_acc = QLineEdit()
        self.edt_search_acc.setPlaceholderText("Tìm nick BKT, kênh YouTube, GPM ID...")
        self.edt_search_acc.textChanged.connect(self._refresh_accounts_table)
        tb.addWidget(self.edt_search_acc, 1)

        self.cmb_status_filter = QComboBox()
        for lbl, val in (
            ("Tất cả Nick", "all"),
            ("🟢 Đang chạy", "active"),
            ("⏸️ Tạm dừng", "paused"),
            ("🟡 Dự bị", "backup"),
            ("✅ Đã đăng hôm nay", "posted_today"),
            ("⚪ Chưa đăng hôm nay", "unposted_today"),
        ):
            self.cmb_status_filter.addItem(lbl, val)
        self.cmb_status_filter.setToolTip(
            "Chưa đăng hôm nay xếp nick sắp có video lên đầu.\n"
            "Đã đăng hôm nay gồm cả nick đã xuất dự án CapCut thành công."
        )
        self.cmb_status_filter.currentIndexChanged.connect(self._refresh_accounts_table)
        tb.addWidget(self.cmb_status_filter)

        btn_ref = QPushButton("↻")
        btn_ref.setFixedWidth(30)
        btn_ref.clicked.connect(self._refresh_accounts_table)
        tb.addWidget(btn_ref)
        lay.addLayout(tb)

        self.tbl_accounts = QTableWidget(0, 7)
        self.tbl_accounts.setAlternatingRowColors(True)
        self.tbl_accounts.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_accounts.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_accounts.verticalHeader().setVisible(False)
        self.tbl_accounts.verticalHeader().setDefaultSectionSize(40)
        self.tbl_accounts.setIconSize(QSize(26, 26))
        self.tbl_accounts.setHorizontalHeaderLabels(
            ["Nick TikTok BKT", "Kênh / Nhóm", "GPM Profile ID", "Quốc Gia", "VPN Cố Định", "Trạng Thái", "Đăng hôm nay · Dự báo video"]
        )
        self.tbl_accounts.horizontalHeaderItem(6).setToolTip(
            "Dòng 1 là trạng thái đăng TikTok hoặc xuất CapCut hôm nay (UTC).\n"
            "Bên dưới là các khung giờ đăng YouTube từ VPS Convitcon theo giờ Việt Nam (UTC+7).\n"
            "Rê chuột vào ô để xem giờ của từng kênh trong nhóm."
        )
        ha = self.tbl_accounts.horizontalHeader()
        for column in (0, 1, 2):
            ha.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        self.tbl_accounts.setColumnWidth(3, 60)
        self.tbl_accounts.setColumnWidth(4, 84)
        self.tbl_accounts.setColumnWidth(5, 70)
        self.tbl_accounts.setColumnWidth(6, 296)
        self.tbl_accounts.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tbl_accounts.customContextMenuRequested.connect(self._on_account_context_menu)
        self.tbl_accounts.cellDoubleClicked.connect(lambda r, _c: self._edit_account_row(r))
        lay.addWidget(self.tbl_accounts, 1)
        self._account_clock = QTimer(w)
        self._account_clock.timeout.connect(self._refresh_account_clock)
        self._account_clock.start(60_000)
        return w

    def _refresh_account_clock(self) -> None:
        from core.post_status import now_utc

        today = now_utc().date()
        day_changed = getattr(self, "_accounts_utc_day", None) != today
        if self.tbl_accounts.isVisible() or day_changed:
            self._refresh_accounts_table(load_avatars=False)
        if day_changed:
            self._refresh_sidebar_status()
            self._accounts_utc_day = today

    def _account_video_forecasts(self, accounts: list[dict[str, Any]], now: datetime) -> dict[int, AccountForecast]:
        groups = {}
        if any(a.get("group_id") for a in accounts):
            groups = {g["id"]: g["members"] for g in self.db.list_channel_groups()}
        forecasts = {}
        views: dict[int, ScheduleView] = {}
        for account in accounts:
            members = groups.get(account.get("group_id"), [])
            if not account.get("group_id") and account.get("channel_id"):
                members = [{"id": account["channel_id"], "name": account.get("channel_name"),
                            "youtube_url": account.get("channel_youtube_url")}]
            sources = []
            for member in members:
                cid = int(member["id"])
                if cid not in views:
                    views[cid] = self._channel_schedule_view(member, now=now)
                sources.append((str(member.get("name") or "YouTube"), views[cid]))
            forecasts[int(account["id"])] = account_video_forecast(sources, now)
        return forecasts

    def _refresh_accounts_table(self, *, load_avatars: bool = True) -> None:
        for dialog in self.findChildren(BKTAccountDialog, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if dialog.isVisible():
                dialog._refresh_source_schedules()
        st_f = str(self.cmb_status_filter.currentData() or "all") if hasattr(self, "cmb_status_filter") else "all"
        q = self.edt_search_acc.text().strip() if hasattr(self, "edt_search_acc") else ""
        db_filter = st_f if st_f in ("all", "active", "paused", "backup") else "all"
        accs = self.db.list_accounts(status_filter=db_filter, search=q)

        from core.post_status import (
            format_today_status_short,
            format_today_status_tooltip,
            get_accounts_today_status,
            now_utc,
        )

        now = now_utc()
        if not hasattr(self, "_accounts_utc_day"):
            self._accounts_utc_day = now.date()
        try:
            today_map = get_accounts_today_status(self.db, [int(a["id"]) for a in accs], today=now.date())
        except Exception:
            today_map = {}
        if st_f in ("posted_today", "unposted_today"):
            want_posted = st_f == "posted_today"
            accs = [
                a for a in accs
                if bool((today_map.get(int(a["id"])) or {}).get("posted_today")) == want_posted
            ]

        forecasts = self._account_video_forecasts(accs, now)
        if st_f == "unposted_today":
            def sort_key(account):
                when = forecasts[int(account["id"])].sort_at
                return (when is None, when)
            accs.sort(key=sort_key)

        selected = self._selected_account_id()
        selected_row = -1
        self.tbl_accounts.setRowCount(len(accs))
        default_height = self.tbl_accounts.verticalHeader().defaultSectionSize()
        for r, a in enumerate(accs):
            if int(a["id"]) == selected:
                selected_row = r
            acc_name = str(a["name"]).strip()
            ch_name = str(a.get("channel_name") or "").strip()
            ch_disp = ch_name if ch_name else "⚠️ Chưa gán kênh"
            today_st = today_map.get(int(a["id"])) or {}
            forecast = forecasts[int(a["id"])]
            hours = forecast.wrapped_text
            vals = [
                acc_name,
                ch_disp,
                a.get("gpm_profile_id") or "—",
                a.get("country") or "Random",
                a.get("vpn_location") or "🤖 Tự ghim",
                a.get("status") or "active",
                f"{format_today_status_short(today_st)}\n{hours}",
            ]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                it.setData(Qt.ItemDataRole.UserRole, int(a["id"]))
                it.setToolTip(val)
                if c == 0 and acc_name:
                    tt_key = f"tt:{acc_name.lstrip('@').lower()}"
                    if tt_key in self._avatar_cache and isinstance(self._avatar_cache[tt_key], QIcon):
                        it.setIcon(self._avatar_cache[tt_key])
                    elif load_avatars:
                        self._ensure_tiktok_avatar_async(acc_name)
                elif c == 1 and ch_name and not a.get("group_id"):
                    ch_key = ch_name.lower()
                    if ch_key in self._avatar_cache and isinstance(self._avatar_cache[ch_key], QIcon):
                        it.setIcon(self._avatar_cache[ch_key])
                    elif load_avatars:
                        self._ensure_channel_avatar_async(ch_name, str(a.get("channel_youtube_url") or ""))
                elif c == 6:
                    tip = format_today_status_tooltip(today_st, today=now.date())
                    tip += "\n\n" + forecast.tooltip
                    it.setToolTip(tip)
                    it.setData(Qt.ItemDataRole.AccessibleTextRole, tip)
                    if today_st.get("posted_today"):
                        it.setForeground(QBrush(QColor("#34d399")))
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                    else:
                        it.setForeground(QBrush(QColor("#7dd3fc" if forecast.sort_at else "#94a3b8")))
                self.tbl_accounts.setItem(r, c, it)
            height = max(default_height, self.tbl_accounts.sizeHintForRow(r)) if "\n" in hours else default_height
            self.tbl_accounts.setRowHeight(r, height)
        # Forecast updates can reorder the list while the user is choosing a nick.
        if selected and selected_row != self.tbl_accounts.currentRow():
            self.tbl_accounts.clearSelection()
            self.tbl_accounts.setCurrentCell(selected_row, 0 if selected_row >= 0 else -1)

    def _selected_account_id(self) -> int:
        row = self.tbl_accounts.currentRow()
        if row < 0:
            return 0
        it = self.tbl_accounts.item(row, 0)
        return int(it.data(Qt.ItemDataRole.UserRole) or 0) if it is not None else 0

    def _edit_account_row(self, row: int) -> None:
        it = self.tbl_accounts.item(row, 0)
        if it is not None:
            aid = int(it.data(Qt.ItemDataRole.UserRole) or 0)
            if aid:
                self._edit_account(aid)

    def _edit_selected_account(self) -> None:
        aid = self._selected_account_id()
        if not aid:
            QMessageBox.information(self, "Chọn Nick", "Hãy chọn 1 Nick BKT trong bảng (hoặc nhấp đúp vào dòng)!")
            return
        self._edit_account(aid)

    def _delete_selected_account(self) -> None:
        aid = self._selected_account_id()
        if not aid:
            return
        acc = self.db.get_account(aid)
        if acc:
            self._delete_account(aid, acc["name"])

    def _on_account_context_menu(self, pos) -> None:
        it = self.tbl_accounts.itemAt(pos)
        if it is None:
            return
        aid = int(it.data(Qt.ItemDataRole.UserRole) or 0)
        acc = self.db.get_account(aid)
        if not acc:
            return
        menu = QMenu(self)
        a_ed = QAction(f"🔄 Sửa / Đổi Kênh cho '{acc['name']}'", self)
        a_ed.triggered.connect(lambda: self._edit_account(aid))
        a_dl = QAction("🗑️ Xóa Nick", self)
        a_dl.triggered.connect(lambda: self._delete_account(aid, acc["name"]))
        menu.addAction(a_ed)
        menu.addSeparator()
        menu.addAction(a_dl)
        menu.exec(self.tbl_accounts.viewport().mapToGlobal(pos))

    def _add_account(self) -> None:
        dlg = BKTAccountDialog(self.db, None, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            p = dlg.get_payload()
            try:
                self.db.upsert_account(**p)
                self._refresh_all_views()
                self._sync_watched_vps_channel_notes(self.db.assignment_channel_ids(p))
                self.statusBar().showMessage(f"➕ Đã thêm Nick TikTok BKT: {p['name']}")
            except Exception as exc:
                QMessageBox.warning(self, "Lỗi thêm Nick", str(exc))

    def _edit_account(self, account_id: int) -> None:
        acc = self.db.get_account(account_id)
        if not acc:
            return
        dlg = BKTAccountDialog(self.db, acc, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            p = dlg.get_payload()
            try:
                self.db.upsert_account(**p, account_id=account_id)
                self._refresh_all_views()
                self._sync_watched_vps_channel_notes(
                    self.db.assignment_channel_ids(acc) + self.db.assignment_channel_ids(p)
                )
                self.statusBar().showMessage(f"💾 Đã cập nhật Nick TikTok BKT: {p['name']}")
            except Exception as exc:
                QMessageBox.warning(self, "Lỗi lưu Nick", str(exc))

    def _delete_account(self, account_id: int, name: str) -> None:
        if QMessageBox.question(self, "Xóa Nick BKT", f"Xóa nick '{name}' khỏi Database V2?") == QMessageBox.StandardButton.Yes:
            account = self.db.get_account(account_id)
            self.db.delete_account(account_id)
            self._refresh_all_views()
            self._sync_watched_vps_channel_notes(
                self.db.assignment_channel_ids(account or {})
            )

    # ==================================================================
    # PAGE 3: ZERO-SCROLL 2x2 SYSTEM SETTINGS GRID (AUTOTT COMPACT)
    # ==================================================================
    def _build_page_settings(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout(w)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        core_cfg = load_core_config()
        cur_be = str(core_cfg.get("ai_backend") or "agy").strip().lower()
        cur_prov = str(core_cfg.get("codex_provider") or "xingchi").strip().lower()

        # ── TOP-LEFT: AI BRAIN ──
        gb_ai = QGroupBox("🧠 1. Bộ Não AI")
        ai_v = QVBoxLayout(gb_ai)
        ai_v.setContentsMargins(8, 10, 8, 8)
        ai_v.setSpacing(7)

        ai_toggle_row = QHBoxLayout()
        ai_toggle_row.setSpacing(6)
        self.ai_grp = QButtonGroup(self)
        self.ai_grp.setExclusive(True)
        self.btn_ai_agy = QPushButton("⚡ AGY (Gemini)")
        self.btn_ai_agy.setCheckable(True)
        self.btn_ai_agy.setProperty("class", "side-nav")
        self.btn_ai_codex = QPushButton("🧠 API / Model")
        self.btn_ai_codex.setCheckable(True)
        self.btn_ai_codex.setProperty("class", "side-nav")
        self.ai_grp.addButton(self.btn_ai_agy, 0)
        self.ai_grp.addButton(self.btn_ai_codex, 1)
        ai_toggle_row.addWidget(self.btn_ai_agy, 1)
        ai_toggle_row.addWidget(self.btn_ai_codex, 1)
        ai_v.addLayout(ai_toggle_row)

        self.pnl_agy = QWidget()
        agy_l = QVBoxLayout(self.pnl_agy)
        agy_l.setContentsMargins(0, 2, 0, 0)
        agy_l.setSpacing(6)
        agy_m_row = QHBoxLayout()
        self.cmb_agy_model = _compact_combo(QComboBox())
        for m_lbl, m_val in (
            ("⚡ Auto: Gemini Neon (Khuyên dùng)", "auto:neon"),
            ("🔥 Auto: Gemini Hydrogen", "auto:hydrogen"),
            ("🧠 Auto: Gemini Carbon", "auto:carbon"),
        ):
            self.cmb_agy_model.addItem(m_lbl, m_val)
        agy_model = str(core_cfg.get("agy_preferred_model") or "auto:neon")
        mi = self.cmb_agy_model.findData(agy_model)
        if mi < 0:
            self.cmb_agy_model.addItem(agy_model, agy_model)
            mi = self.cmb_agy_model.count() - 1
        self.cmb_agy_model.setCurrentIndex(mi)
        self.cmb_agy_model.currentIndexChanged.connect(self._on_agy_model_changed)
        btn_agy_test = QPushButton("🧪 Test")
        btn_agy_test.clicked.connect(self._test_selected_ai)
        agy_m_row.addWidget(self.cmb_agy_model, 1)
        agy_m_row.addWidget(btn_agy_test)
        agy_l.addLayout(agy_m_row)

        agy_btn_row = QHBoxLayout()
        agy_btn_row.setSpacing(5)
        btn_agy_login = QPushButton("🔑 Login Google")
        btn_agy_login.clicked.connect(lambda: self._run_agy_cli_cmd("login"))
        btn_agy_logout = QPushButton("🔄 Đổi TK")
        btn_agy_logout.clicked.connect(lambda: self._run_agy_cli_cmd("logout"))
        btn_agy_quota = QPushButton("📊 Quota %")
        btn_agy_quota.setProperty("class", "btn-primary")
        btn_agy_quota.clicked.connect(self._check_agy_quota_async)
        agy_btn_row.addWidget(btn_agy_login)
        agy_btn_row.addWidget(btn_agy_logout)
        agy_btn_row.addWidget(btn_agy_quota)
        agy_btn_row.addStretch()
        agy_l.addLayout(agy_btn_row)

        agy_exe = AntigravityProcessor.executable() or ""
        self.lbl_agy_info = QLabel(f"CLI: {Path(agy_exe).name} (Sẵn sàng)" if agy_exe else "CLI: Chưa tìm thấy agy")
        if agy_exe:
            self.lbl_agy_info.setToolTip(agy_exe)
        self.lbl_agy_info.setWordWrap(True)
        self.lbl_agy_info.setMinimumWidth(80)
        self.lbl_agy_info.setStyleSheet("color:#94a3b8; font-size:11px;")
        agy_l.addWidget(self.lbl_agy_info)
        ai_v.addWidget(self.pnl_agy)

        self.pnl_codex = QWidget()
        cdx_l = QVBoxLayout(self.pnl_codex)
        cdx_l.setContentsMargins(0, 2, 0, 0)
        cdx_l.setSpacing(6)
        srv_row = QHBoxLayout()
        self.cmb_codex_prov = _compact_combo(QComboBox())
        self._api_pool_records = self._local_api_pool_records(core_cfg)
        self._populate_api_pool_combo(
            self._api_pool_records,
            selected_id=str(core_cfg.get("api_pool_selected_id") or self.v2_settings.get("api_pool_selected_id") or ""),
            selected_provider=cur_prov,
        )
        self.cmb_codex_prov.currentIndexChanged.connect(self._on_codex_prov_changed)
        btn_test_ai = QPushButton("🧪 Test AI")
        btn_test_ai.clicked.connect(self._test_selected_ai)
        btn_api_pool = QPushButton("🔄 API Sheet")
        btn_api_pool.clicked.connect(lambda: self._sync_api_pool_from_sheet(silent=False))
        btn_add_api = QPushButton("＋ Thêm API")
        btn_add_api.setProperty("class", "btn-primary")
        btn_add_api.clicked.connect(self._add_api)
        btn_models = QPushButton("Cập nhật model")
        btn_models.clicked.connect(self._update_api_models)
        btn_sync_cloud = QPushButton("🍪 Cookie Sync")
        btn_sync_cloud.clicked.connect(lambda: self._run_cloud_sync_now(silent=False))
        srv_row.addWidget(self.cmb_codex_prov, 1)
        srv_row.addWidget(btn_test_ai)
        cdx_l.addLayout(srv_row)
        api_actions = QHBoxLayout()
        api_actions.setSpacing(5)
        api_actions.addWidget(btn_api_pool)
        api_actions.addWidget(btn_add_api)
        api_actions.addWidget(btn_models)
        api_actions.addStretch()
        api_actions.addWidget(btn_sync_cloud)
        cdx_l.addLayout(api_actions)

        self.lbl_cloud_keys_status = QLabel("")
        self.lbl_cloud_keys_status.setWordWrap(True)
        self.lbl_cloud_keys_status.setStyleSheet("color:#34d399; font-size:11px; font-weight:600;")
        cdx_l.addWidget(self.lbl_cloud_keys_status)
        ai_v.addWidget(self.pnl_codex)

        ai_opt_row = QHBoxLayout()
        ai_opt_row.setSpacing(6)
        self.chk_ai_strict = QCheckBox("Strict")
        self.chk_ai_strict.setToolTip(
            "XingchiAPI tự thử các model trong nhóm, kể cả khi bật Strict.\n"
            "Bật Strict để chỉ dùng AI đã chọn. Nếu AI này lỗi, job sẽ dừng.\n"
            "Tắt Strict để dùng AI dự phòng khi AI đã chọn không khả dụng. "
            "Nếu mất kết nối, app thử lại cùng AI trước. Sai định dạng JSON không làm đổi AI."
        )
        from review_engine.ai_preflight import is_strict_mode
        self.chk_ai_strict.setChecked(is_strict_mode(core_cfg))
        self.chk_ai_strict.toggled.connect(self._on_ai_strict_toggled)
        self.lbl_ai_preflight = QLabel()
        self.lbl_ai_preflight.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_ai_preflight.setWordWrap(True)
        self.lbl_ai_preflight.setMinimumWidth(80)
        self.lbl_ai_preflight.setStyleSheet("color:#94a3b8; font-size:10.5px;")
        ai_opt_row.addWidget(self.chk_ai_strict)
        ai_opt_row.addWidget(self.lbl_ai_preflight, 1)
        ai_v.addLayout(ai_opt_row)
        self._refresh_selected_ai_status(core_cfg)

        ai_v.addStretch()
        self.ai_grp.idClicked.connect(self._on_ai_pill_toggled)
        self._on_ai_pill_toggled(1 if cur_be == "codex" else 0, save_now=False)
        grid.addWidget(gb_ai, 0, 0)

        # ── TOP-RIGHT: YOUTUBE CLOUD COOKIE 1080P ──
        gb_ck = QGroupBox("🍪 2. Cookie YouTube (1080p)")
        ck_v = QVBoxLayout(gb_ck)
        ck_v.setContentsMargins(8, 10, 8, 8)
        ck_v.setSpacing(8)
        self.lbl_cookie_status = QLabel("")
        self.lbl_cookie_status.setWordWrap(True)
        self.lbl_cookie_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_cookie_status.setStyleSheet("color:#38bdf8; font-weight:600; font-size:11.5px;")
        ck_v.addWidget(self.lbl_cookie_status)

        ck_btns = QHBoxLayout()
        ck_btns.setSpacing(5)
        btn_ck_sync = QPushButton("🔄 Cloud")
        btn_ck_sync.setProperty("class", "btn-primary")
        btn_ck_sync.setToolTip("Đồng bộ Cookie YouTube mới nhất từ Google Sheet")
        btn_ck_sync.clicked.connect(lambda: self._run_cloud_sync_now(silent=False, force_cookie=True))
        btn_ck_rot = QPushButton("♻️ Đổi Cookie")
        btn_ck_rot.setToolTip("Đánh dấu Cookie hiện tại chết trên Cloud & xoay sang Cookie sống của máy khác (chuẩn V1)")
        btn_ck_rot.clicked.connect(self._rotate_cookie_cloud_async)
        btn_ck_pick = QPushButton("📂 Nạp")
        btn_ck_pick.clicked.connect(self._pick_cookie_file)
        btn_ck_test = QPushButton("🧪 Test")
        btn_ck_test.clicked.connect(self._test_cookie_async)
        btn_ck_del = QPushButton("🗑️")
        btn_ck_del.setProperty("class", "btn-danger")
        btn_ck_del.setFixedWidth(30)
        btn_ck_del.clicked.connect(self._delete_cookie_file)
        for b in (btn_ck_sync, btn_ck_rot, btn_ck_pick, btn_ck_test, btn_ck_del):
            ck_btns.addWidget(b)
        ck_btns.addStretch()
        ck_v.addLayout(ck_btns)
        ck_v.addStretch()
        grid.addWidget(gb_ck, 0, 1)

        # ── BOTTOM-LEFT: GPM LOGIN + EXPRESSVPN CLI ──
        gb_net = QGroupBox("🖥️ 3. GPM Login && ExpressVPN")
        net_v = QVBoxLayout(gb_net)
        net_v.setContentsMargins(8, 10, 8, 8)
        net_v.setSpacing(8)

        gpm_row = QHBoxLayout()
        gpm_row.setSpacing(5)
        self.edt_gpm_url = QLineEdit(str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"))
        self.edt_gpm_url.setMinimumWidth(90)
        btn_gpm_det = QPushButton("🔍 Quét")
        btn_gpm_det.setProperty("class", "btn-primary")
        btn_gpm_det.clicked.connect(self._auto_detect_gpm)
        btn_gpm_test = QPushButton("🧪 Test")
        btn_gpm_test.clicked.connect(self._test_gpm)
        gpm_row.addWidget(QLabel("GPM:"))
        gpm_row.addWidget(self.edt_gpm_url, 1)
        gpm_row.addWidget(btn_gpm_det)
        gpm_row.addWidget(btn_gpm_test)
        net_v.addLayout(gpm_row)

        self.lbl_gpm_status = QLabel("Sẵn sàng kết nối GPM Login.")
        self.lbl_gpm_status.setWordWrap(True)
        self.lbl_gpm_status.setMinimumWidth(80)
        self.lbl_gpm_status.setStyleSheet("color:#94a3b8; font-size:11px;")
        net_v.addWidget(self.lbl_gpm_status)

        vpn_row = QHBoxLayout()
        vpn_row.setSpacing(5)
        self.edt_vpn_cli = QLineEdit(str(self.v2_settings.get("expressvpn_cli") or ""))
        self.edt_vpn_cli.setMinimumWidth(90)
        btn_vpn_det = QPushButton("🔍 Quét")
        btn_vpn_det.clicked.connect(self._auto_detect_vpn)
        btn_vpn_test = QPushButton("🧪 Vùng")
        btn_vpn_test.clicked.connect(self._test_vpn_regions)
        vpn_row.addWidget(QLabel("VPN:"))
        vpn_row.addWidget(self.edt_vpn_cli, 1)
        vpn_row.addWidget(btn_vpn_det)
        vpn_row.addWidget(btn_vpn_test)
        net_v.addLayout(vpn_row)

        self.lbl_vpn_status = QLabel("Tự bật VPN ghim theo Nick ➔ Check IP Chrome ➔ Đăng xong tự tắt & xóa mạng ảo.")
        self.lbl_vpn_status.setWordWrap(True)
        self.lbl_vpn_status.setMinimumWidth(80)
        self.lbl_vpn_status.setStyleSheet("color:#94a3b8; font-size:11px;")
        net_v.addWidget(self.lbl_vpn_status)

        chr_row = QHBoxLayout()
        chr_row.setSpacing(8)
        self.chk_hide_d2 = QCheckBox("👻 Ẩn Chrome sang Desktop 2 (AutoTT)")
        self.chk_hide_d2.setChecked(bool(self.v2_settings.get("hide_chrome_desktop2", False)))
        self.chk_hide_d2.toggled.connect(lambda _: self._save_system_settings(silent=True))
        self.spn_chr_scale = _clean_spin(QDoubleSpinBox(), max_w=58)
        self.spn_chr_scale.setRange(0.45, 1.0)
        self.spn_chr_scale.setSingleStep(0.05)
        self.spn_chr_scale.setValue(float(self.v2_settings.get("chrome_scale", 0.80) or 0.80))
        self.spn_chr_scale.setSuffix("x")
        self.spn_chr_scale.valueChanged.connect(lambda _: self._save_system_settings(silent=True))
        chr_row.addWidget(self.chk_hide_d2)
        chr_row.addStretch()
        chr_row.addWidget(QLabel("Co nhỏ:"))
        chr_row.addWidget(self.spn_chr_scale)
        net_v.addLayout(chr_row)
        net_v.addStretch()
        grid.addWidget(gb_net, 1, 0)

        # ── BOTTOM-RIGHT: OUTPUT DIR + SQLITE DB + CACHE CLEANUP ──
        gb_sys = QGroupBox("🗄️ 4. Kho MP4 && Database")
        sys_v = QVBoxLayout(gb_sys)
        sys_v.setContentsMargins(8, 10, 8, 8)
        sys_v.setSpacing(7)

        out_row = QHBoxLayout()
        out_row.setSpacing(5)
        self.edt_out_dir = QLineEdit(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))
        self.edt_out_dir.setMinimumWidth(90)
        btn_pick_out = QPushButton("📂")
        btn_pick_out.setFixedWidth(32)
        btn_pick_out.clicked.connect(self._pick_out_dir)
        btn_save_sys = QPushButton("💾 Lưu")
        btn_save_sys.setProperty("class", "btn-success")
        btn_save_sys.clicked.connect(self._save_system_settings)
        out_row.addWidget(QLabel("MP4:"))
        out_row.addWidget(self.edt_out_dir, 1)
        out_row.addWidget(btn_pick_out)
        out_row.addWidget(btn_save_sys)
        sys_v.addLayout(out_row)

        self.lbl_storage_info = QLabel("💾 Bấm 'Quét' để xem dung lượng temp/ & output_v2/.")
        self.lbl_storage_info.setWordWrap(True)
        self.lbl_storage_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_storage_info.setStyleSheet("color:#38bdf8; font-size:11px;")
        sys_v.addWidget(self.lbl_storage_info)

        cl_btns = QHBoxLayout()
        cl_btns.setSpacing(5)
        btn_scan = QPushButton("🔍 Quét")
        btn_scan.clicked.connect(self._scan_storage_async)
        btn_clr_tmp = QPushButton("🧹 Temp")
        btn_clr_tmp.clicked.connect(lambda: self._clean_storage_async("temp"))
        btn_clr_out = QPushButton("🗑️ MP4 cũ")
        btn_clr_out.clicked.connect(lambda: self._clean_storage_async("output"))
        btn_clr_all = QPushButton("🔥 Dọn sạch")
        btn_clr_all.setProperty("class", "btn-danger")
        btn_clr_all.clicked.connect(lambda: self._clean_storage_async("all"))
        for b in (btn_scan, btn_clr_tmp, btn_clr_out, btn_clr_all):
            cl_btns.addWidget(b)
        sys_v.addLayout(cl_btns)

        db_row = QHBoxLayout()
        db_row.setSpacing(5)
        btn_bak = QPushButton("💾 Sao lưu DB")
        btn_bak.clicked.connect(self._backup_db)
        btn_open_db = QPushButton("📂 Thư mục DB")
        btn_open_db.clicked.connect(lambda: os.startfile(str(self.data_dir)))
        db_row.addWidget(btn_bak)
        db_row.addWidget(btn_open_db)
        db_row.addStretch()
        sys_v.addLayout(db_row)
        sys_v.addStretch()
        grid.addWidget(gb_sys, 1, 1)

        # ── CONVITCON VIDEO WATCH ──
        gb_watch = QGroupBox("🌐 Canh video qua VPS")
        watch_v = QVBoxLayout(gb_watch)
        watch_v.setContentsMargins(8, 10, 8, 8)
        watch_v.setSpacing(6)
        self.lbl_convitcon_domain = QLabel(DEFAULT_SERVER_URL)
        self.lbl_convitcon_domain.setStyleSheet("color:#38bdf8; font-weight:700; font-size:11px;")
        watch_v.addWidget(self.lbl_convitcon_domain)

        watch_user_row = QHBoxLayout()
        watch_user_row.setSpacing(5)
        self.edt_convitcon_username = QLineEdit(
            str(self.v2_settings.get("convitcon_username") or "")
        )
        self.edt_convitcon_username.setPlaceholderText("Tài khoản web")
        self.edt_convitcon_username.setMinimumWidth(80)
        watch_user_row.addWidget(self.edt_convitcon_username, 1)
        self.edt_convitcon_password = QLineEdit()
        self.edt_convitcon_password.setPlaceholderText("Mật khẩu")
        self.edt_convitcon_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.edt_convitcon_password.setMinimumWidth(80)
        self.edt_convitcon_password.returnPressed.connect(self._connect_convitcon_async)
        watch_user_row.addWidget(self.edt_convitcon_password, 1)
        watch_v.addLayout(watch_user_row)

        watch_action_row = QHBoxLayout()
        watch_action_row.setSpacing(5)
        self.btn_convitcon_login = QPushButton("🔌 Kết nối")
        self.btn_convitcon_login.setProperty("class", "btn-primary")
        self.btn_convitcon_login.clicked.connect(self._connect_convitcon_async)
        self.btn_convitcon_stop = QPushButton("⏹ Ngắt luồng")
        self.btn_convitcon_stop.setToolTip("Tạm dừng canh đến khi kết nối lại hoặc mở lại V2.")
        self.btn_convitcon_stop.clicked.connect(self._stop_convitcon_stream)
        self.btn_convitcon_logout = QPushButton("Đăng xuất")
        self.btn_convitcon_logout.setToolTip("Ngắt canh và xóa đăng nhập VPS đã lưu trên máy này.")
        self.btn_convitcon_logout.clicked.connect(self._logout_convitcon)
        watch_action_row.addWidget(self.btn_convitcon_login)
        watch_action_row.addWidget(self.btn_convitcon_stop)
        watch_action_row.addWidget(self.btn_convitcon_logout)
        watch_action_row.addStretch()
        watch_v.addLayout(watch_action_row)

        self.lbl_convitcon_status = QLabel("Đăng nhập một lần để V2 tự kết nối khi mở lại.")
        self.lbl_convitcon_status.setWordWrap(True)
        self.lbl_convitcon_status.setStyleSheet("color:#94a3b8; font-size:11px;")
        watch_v.addWidget(self.lbl_convitcon_status)
        if hasattr(self, "_vps_login_path"):
            self._update_convitcon_controls()
        grid.addWidget(gb_watch, 2, 0)

        # ── SOFTWARE UPDATE ──
        gb_upd = QGroupBox("🔄 5. Cập nhật phần mềm (Tự động)")
        upd_v = QVBoxLayout(gb_upd)
        upd_v.setContentsMargins(8, 10, 8, 8)
        upd_v.setSpacing(6)
        from core import update_manager as _um_ui
        self.lbl_update_status = QLabel(
            f"Phiên bản hiện tại: v{_um_ui.current_version()} — tự kiểm tra bản mới khi khởi động."
        )
        self.lbl_update_status.setWordWrap(True)
        self.lbl_update_status.setStyleSheet("color:#94a3b8; font-size:11px;")
        self.btn_check_update = QPushButton("🔄 Kiểm tra cập nhật")
        self.btn_check_update.setProperty("class", "btn-primary")
        self.btn_check_update.clicked.connect(lambda: self._check_github_update(silent=False))
        upd_row = QHBoxLayout()
        upd_row.setSpacing(6)
        upd_row.addWidget(self.lbl_update_status, 1)
        upd_row.addWidget(self.btn_check_update)
        upd_v.addLayout(upd_row)
        grid.addWidget(gb_upd, 2, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

        self._refresh_cloud_status_labels()
        return w

    @staticmethod
    def _dir_size_bytes(path: Path) -> int:
        total = 0
        if not path.is_dir():
            return 0
        for root, _dirs, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return total

    @staticmethod
    def _fmt_bytes(n: int) -> str:
        gb = n / (1024 ** 3)
        if gb >= 1.0:
            return f"{gb:.2f} GB"
        return f"{n / (1024 ** 2):.1f} MB"

    def _scan_storage_async(self) -> None:
        self.lbl_storage_info.setText("⏳ Đang quét dung lượng ổ đĩa...")
        out_root = Path(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))
        tmp_dirs = [APP_ROOT / "temp", APP_ROOT / "output"]

        def _job():
            return sum(self._dir_size_bytes(d) for d in tmp_dirs), self._dir_size_bytes(out_root)

        def _done(res, err):
            if err or not res:
                self.lbl_storage_info.setText(f"⚠️ Lỗi quét: {err}")
                return
            t_sz, o_sz = res
            self.lbl_storage_info.setText(
                f"💾 Chiếm ổ đĩa: temp = {self._fmt_bytes(t_sz)} · output_v2 = {self._fmt_bytes(o_sz)} · Tổng = {self._fmt_bytes(t_sz + o_sz)}"
            )

        self._run_async(_job, _done)

    def _clean_storage_async(self, target: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.warning(self, "Đang render", "Hãy dừng hàng đợi trước khi xóa file tạm!")
            return
        labels = {
            "temp": "toàn bộ file tạm (temp/)",
            "output": "toàn bộ video MP4 cũ trong output_v2/",
            "all": "TOÀN BỘ file tạm (temp/) và video cũ (output_v2/)",
        }
        if QMessageBox.question(
            self,
            "Xác nhận dọn dẹp",
            f"Xóa {labels.get(target, target)}?\n(Database Nick BKT & Kênh YouTube KHÔNG bị ảnh hưởng)",
        ) != QMessageBox.StandardButton.Yes:
            return

        self.lbl_storage_info.setText("⏳ Đang dọn dẹp ổ đĩa...")
        out_root = Path(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))
        dirs_to_clean: list[Path] = []
        if target in ("temp", "all"):
            dirs_to_clean.extend([APP_ROOT / "temp", APP_ROOT / "output"])
        if target in ("output", "all"):
            dirs_to_clean.append(out_root)

        def _job():
            freed = 0
            for d in dirs_to_clean:
                if not d.is_dir():
                    continue
                freed += self._dir_size_bytes(d)
                for child in list(d.iterdir()):
                    try:
                        if child.is_dir():
                            shutil.rmtree(child, ignore_errors=True)
                        else:
                            child.unlink(missing_ok=True)
                    except OSError:
                        pass
            return freed

        def _done(freed, err):
            if err:
                self.lbl_storage_info.setText(f"⚠️ Lỗi dọn dẹp: {err}")
                return
            self.lbl_storage_info.setText(f"✅ Đã giải phóng {self._fmt_bytes(int(freed or 0))}!")
            self.statusBar().showMessage(f"🧹 Đã dọn sạch {self._fmt_bytes(int(freed or 0))}!")

        self._run_async(_job, _done)

    def _on_ai_pill_toggled(self, btn_id: int, save_now: bool = True) -> None:
        is_codex = btn_id == 1
        self.btn_ai_agy.setChecked(not is_codex)
        self.btn_ai_codex.setChecked(is_codex)
        self.pnl_agy.setVisible(not is_codex)
        self.pnl_codex.setVisible(is_codex)
        if not save_now:
            return
        cfg = load_core_config()
        cfg["ai_backend"] = "codex" if is_codex else "agy"
        if is_codex and self.cmb_codex_prov.currentIndex() >= 0:
            self._select_api_record(cfg)
        else:
            save_core_config(cfg)
            self._remember_ai_selection(cfg)

    def _remember_ai_selection(self, cfg: dict[str, Any]) -> None:
        provider = str(cfg.get("codex_provider") or "xingchi")
        if cfg.get("ai_backend") == "codex":
            self.v2_settings["ai_provider"] = "xingchiapi" if provider == "xingchi" else provider
        else:
            self.v2_settings["ai_provider"] = "gemini_cli"
        if "api_pool_selected_id" in cfg:
            self.v2_settings["api_pool_selected_id"] = cfg["api_pool_selected_id"]
        self._save_v2_settings_file()
        self._refresh_selected_ai_status(cfg)
        self._refresh_sidebar_status()

    def _on_agy_model_changed(self) -> None:
        cfg = load_core_config()
        cfg["agy_preferred_model"] = str(self.cmb_agy_model.currentData() or "auto:neon")
        save_core_config(cfg)
        self._refresh_selected_ai_status(cfg)
        self._refresh_sidebar_status()

    def _on_codex_prov_changed(self) -> None:
        self._select_api_record(load_core_config())

    def _selected_api_group(self) -> list[dict[str, Any]]:
        return self._api_groups.get(self.cmb_codex_prov.currentData(), [])

    def _select_api_record(self, cfg: dict[str, Any]) -> None:
        group = self._selected_api_group()
        if not group:
            return
        cfg["api_pool_records"] = self._api_pool_records
        saved = apply_api_pool_entry(group[0], cfg)
        self._remember_ai_selection(saved)

    def _local_api_pool_records(self, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        # A successful empty sync means all rows are unavailable. Never revive old keys.
        if "api_pool_records" in cfg:
            return list(cfg["api_pool_records"] or [])
        meta = self.v2_settings.get("api_pool_records_meta") or []
        selected = self.v2_settings.get("api_pool_selected_id")
        records = []
        for provider, prefix, label, default_url, model in (
            ("agentrouter", "agentrouter", "AgentRouter", "https://agentrouter.org/v1",
             cfg.get("agentrouter_model") or "deepseek-v4.1-flash"),
            ("xingchi", "codex", "XingchiAPI", "https://api.xingchiapi.com/v1",
             cfg.get("codex_preferred_model") or "gpt-6.3-astra"),
        ):
            # Old V2 metadata is for display only. Never pair a key with a different URL/model.
            url = str(cfg.get(prefix + "_base_url") or default_url).strip().rstrip("/")
            matches = [r for r in meta if isinstance(r, dict) and r.get("provider") == provider
                       and str(r.get("url") or "").rstrip("/") == url and r.get("model") == model]
            row = next((r for r in matches if r.get("id") == selected), matches[0] if matches else {})
            keys = cfg.get(prefix + "_api_keys") or []
            if isinstance(keys, str):
                keys = keys.splitlines()
            keys = [cfg.get(prefix + "_api_key"), *keys]
            keys = list(dict.fromkeys(str(k).strip() for k in keys if k and str(k).strip()))
            for i, key in enumerate(keys):
                rid = (row.get("id") or f"local-{provider}") if not i else f"local-{provider}-{i+1}"
                try:
                    records.append(normalize_api_pool_entry({
                        "id": rid, "name": row.get("name") or label, "api": key,
                        "url": url, "model": model, "status": "local",
                    }))
                except ValueError:
                    continue
        return records

    def _populate_api_pool_combo(
        self,
        entries: list[dict[str, Any]],
        selected_id: str = "",
        selected_provider: str = "",
    ) -> None:
        self._api_pool_records = entries
        groups = api_choice_groups(entries)
        self._api_groups = {group[0]["id"]: group for group in groups}
        combo = self.cmb_codex_prov
        prev = combo.blockSignals(True)
        try:
            combo.clear()
            labels = {}
            ids: dict[str, list[str]] = {}
            for rid, group in self._api_groups.items():
                row = group[0]
                label = "XingchiAPI · Tự động" if len(group) > 1 else f"{row['name']} · {row['model']}"
                labels[rid] = label
                ids.setdefault(label, []).append(rid)
                if any(member["id"] == selected_id for member in group):
                    selected_id = rid
            # A Sheet reorder must not swap the displayed numbers for equivalent keys.
            suffix = {rid: i for group in ids.values() if len(group) > 1
                      for i, rid in enumerate(sorted(group), start=1)}
            for rid, label in labels.items():
                if rid in suffix:
                    label += f" (#{suffix[rid]})"
                combo.addItem(label, rid)
                group = self._api_groups[rid]
                if len(group) > 1:
                    priority = " → ".join(dict.fromkeys(row["model"] for row in group))
                    sources = ", ".join(dict.fromkeys(row["name"] for row in group))
                    combo.setItemData(combo.count() - 1, f"{sources}\nƯu tiên {priority}", Qt.ItemDataRole.ToolTipRole)
            # Missing preferences stay missing. Avoid displaying a different API as selected.
            combo.setPlaceholderText("API đã chọn không còn trong Sheet" if selected_id else "Chưa có API")
            if selected_id:
                chosen = combo.findData(selected_id)
            else:
                chosen = next((i for i, group in enumerate(groups) if group[0]["provider"] == selected_provider),
                              0 if groups else -1)
            combo.setCurrentIndex(chosen)
        finally:
            combo.blockSignals(prev)

    def _api_pool_target(self) -> tuple[str, str]:
        return (str(self.v2_settings.get("api_pool_sheet_id") or DEFAULT_API_POOL_SHEET_ID),
                str(self.v2_settings.get("api_pool_gid") or DEFAULT_API_POOL_GID))

    def _add_api(self) -> None:
        dialog = AddApiDialog(self, *self._api_pool_target())
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.saved_entry:
            self._sync_api_pool_from_sheet(silent=True, added=dialog.saved_entry)
        dialog.deleteLater()

    def _update_api_models(self) -> None:
        group = self._selected_api_group()
        if not group:
            QMessageBox.information(self, "Cập nhật model", "Hãy chọn một API trong danh sách.")
            return
        current = group[0]
        keep_one_of = {row["model"] for row in group}
        sources = api_sources(group)
        if len(sources) > 1:
            choices = {f"{i}. {row['name']} · {row['model']}": row for i, row in enumerate(sources, 1)}
            choice, accepted = QInputDialog.getItem(
                self, "Cập nhật model", "Chọn dòng API cần sửa", list(choices), 0, False,
            )
            if not accepted:
                return
            current = choices[choice]
            # Other source rows still belong to this selection after the edit.
            keep_one_of = set()
        dialog = AddApiDialog(self, *self._api_pool_target(), current=current, keep_one_of=keep_one_of)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            if dialog.local_models:
                cfg = load_core_config()
                cfg.setdefault("api_pool_records", self._api_pool_records)
                cfg.setdefault("api_pool_selected_id", group[0]["id"])
                saved = save_local_models(current, dialog.local_models, cfg)
                self._show_api_records(saved)
                self.statusBar().showMessage("Đã lưu lựa chọn model trên máy. Google Sheet giữ nguyên.")
            elif dialog.saved_entry:
                self._sync_api_pool_from_sheet(silent=True, added=dialog.saved_entry, replaced=current)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cập nhật model", str(exc))
        finally:
            dialog.deleteLater()

    def _show_api_records(self, cfg: dict[str, Any]) -> None:
        rows = cfg["api_pool_records"]
        self._populate_api_pool_combo(rows, selected_id=cfg["api_pool_selected_id"])
        self.v2_settings["api_pool_records_meta"] = [
            {k: row[k] for k in ("id", "name", "url", "model", "provider", "status")} for row in rows
        ]
        self._remember_ai_selection(cfg)
        self._refresh_api_pool_status()

    def _sync_api_pool_from_sheet(self, silent: bool = False, added: dict | None = None,
                                  replaced: dict | None = None) -> None:
        sheet_id, gid = self._api_pool_target()
        self._api_sync_seq = seq = getattr(self, "_api_sync_seq", 0) + 1
        self.statusBar().showMessage("✅ Đã lưu API. Đang tải lại danh sách…" if added else "⏳ Đang đồng bộ API Sheet…")

        def _done(entries, err):
            if seq != self._api_sync_seq:
                return
            if err and not added:
                self.statusBar().showMessage(f"⚠️ Không đồng bộ được API Sheet. {err}")
                if not silent:
                    QMessageBox.warning(self, "API Sheet", err)
                return
            # Read the user's latest choice on the GUI thread, after the slow network call.
            cfg = load_core_config()
            if not cfg.get("api_pool_selected_id"):
                cfg["api_pool_selected_id"] = self.v2_settings.get("api_pool_selected_id") or ""
            try:
                if err:
                    entries = api_sources(self._local_api_pool_records(cfg))
                    if replaced:
                        entries = [r for r in entries if r != source_row(replaced)]
                    if not any(row["id"] == added["id"] for row in entries):
                        entries = [*entries, added]
                cfg = apply_api_pool_entries(entries, cfg, replaced=replaced)
                rows = cfg["api_pool_records"]
                if not err:
                    self.v2_settings["api_pool_last_sync"] = datetime.now().isoformat(timespec="seconds")
                self._show_api_records(cfg)
            except (OSError, ValueError):
                msg = "Không lưu được danh sách API trên máy. Hãy đồng bộ lại."
                self.statusBar().showMessage("⚠️ " + msg)
                if not silent or added:
                    QMessageBox.warning(self, "API Sheet", msg)
                return
            msg = f"Đã đồng bộ {len(entries)} API với {len(rows)} model."
            if added:
                msg = "Đã lưu API lên Sheet. " + ("Chưa tải lại được toàn bộ danh sách." if err else msg)
            self.statusBar().showMessage(msg)
            if not silent:
                QMessageBox.information(self, "API Sheet", msg)

        self._run_async(lambda: fetch_api_pool(sheet_id=sheet_id, gid=gid), _done)

    def _on_ai_strict_toggled(self, checked: bool) -> None:
        c = load_core_config()
        c["ai_fallback_mode"] = "strict" if checked else "auto"
        c.pop("ai_strict_mode", None)
        save_core_config(c)
        self._refresh_selected_ai_status(c)
        if checked:
            self.statusBar().showMessage("🔒 Chỉ dùng AI đã chọn. Nếu AI lỗi, job sẽ dừng.")
        else:
            self.statusBar().showMessage("🛟 Chỉ chuyển khi AI đã chọn không khả dụng. Lỗi tạm thời sẽ được thử lại.")

    def _refresh_api_pool_status(self) -> None:
        synced_at = str(self.v2_settings.get("api_pool_last_sync") or "").replace("T", " ")
        count = len({row.get("source_id", row["id"]) for row in self._api_pool_records})
        summary = f"{count} API · {len(self._api_pool_records)} model"
        if synced_at:
            self.lbl_cloud_keys_status.setText(f"☁️ API Sheet · {summary} · đồng bộ {synced_at}")
        else:
            self.lbl_cloud_keys_status.setText(f"☁️ Chưa đồng bộ API Sheet · {summary} trên máy")

    def _refresh_cloud_status_labels(self) -> None:
        self._refresh_api_pool_status()
        c = load_core_config()
        ck_p = APP_ROOT / "data" / "youtube_cookies.txt"
        has_ck = ck_p.is_file() and ck_p.stat().st_size > 100
        # Đồng bộ đường dẫn cookie thẳng vào core config.json để DownloaderProcessor của V1 nhận 100%!
        want_ck = str(ck_p) if has_ck else ""
        if str(c.get("youtube_cookie_file") or "") != want_ck:
            c["youtube_cookie_file"] = want_ck
            save_core_config(c)
        if hasattr(self, "lbl_cookie_status"):
            if has_ck:
                self.lbl_cookie_status.setText(f"✅ Cookie YouTube Cloud sẵn sàng ({ck_p.stat().st_size // 1024} KB — tải 1080p).")
                self.lbl_cookie_status.setStyleSheet("color:#34d399; font-weight:600; font-size:11.5px;")
            else:
                self.lbl_cookie_status.setText("⚠️ Chưa có Cookie YouTube — bấm '🔄 Cloud' hoặc '📂 Nạp'!")
                self.lbl_cookie_status.setStyleSheet("color:#fbbf24; font-weight:600; font-size:11.5px;")

    def _rotate_cookie_cloud_async(self) -> None:
        self.lbl_cookie_status.setText("⏳ Đang xoay sang Cookie YouTube sống khác trên Cloud...")

        def _done(res, err):
            self._refresh_cloud_status_labels()
            if err or not res:
                QMessageBox.warning(self, "Đổi Cookie Cloud", f"⚠️ {err or 'Không xoay được Cookie.'}")
                return
            ok, msg = res
            self.statusBar().showMessage(f"{'✅' if ok else '⚠️'} {msg}")
            QMessageBox.information(self, "Đổi Cookie Cloud", msg)

        self._run_async(lambda: cloud_sync.mark_current_cookie_dead_and_rotate(include_api_keys=False), _done)

    def _trigger_background_filter_prewarm(self) -> None:
        """Nạp sẵn danh sách bộ lọc CapCut ở nền để lần đầu mở Studio không bị khựng ~0.7s."""
        import threading

        def _bg():
            try:
                from core import capcut_lut_filters
                capcut_lut_filters.list_capcut_filters()
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()

    def _trigger_background_cloud_sync(self) -> None:
        import threading

        def _bg():
            try:
                cloud_sync.pull_cloud_state(force_cookie=False, include_api_keys=False)
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()

    def _trigger_background_api_pool_sync(self) -> None:
        self._sync_api_pool_from_sheet(silent=True)

    def _run_cloud_sync_now(self, silent: bool = False, force_cookie: bool = False) -> None:
        self.statusBar().showMessage("⏳ Đang đồng bộ Cookie YouTube từ Sheet cũ...")

        def _done(res, err):
            self._refresh_cloud_status_labels()
            self._refresh_sidebar_status()
            if err:
                self.statusBar().showMessage(f"⚠️ Lỗi đồng bộ Cloud: {err}")
                if not silent:
                    QMessageBox.warning(self, "Lỗi đồng bộ Cloud", err)
                return
            msg = (res or {}).get("message") or "Đã đồng bộ Cookie YouTube mới nhất!"
            self.statusBar().showMessage(f"✅ {msg}")
            if not silent:
                QMessageBox.information(self, "Đồng bộ Cloud", f"✅ {msg}")

        self._run_async(
            lambda: cloud_sync.pull_cloud_state(force_cookie=force_cookie, include_api_keys=False),
            _done,
        )

    def _refresh_selected_ai_status(self, cfg: dict[str, Any], result=None) -> None:
        """Only read the current selection's cache. A GUI change never sends a prompt."""
        from review_engine.ai_preflight import cached_selection_result, is_strict_mode, resolve_primary_provider

        provider = resolve_primary_provider(cfg)
        self.cmb_codex_prov.setToolTip(self.cmb_codex_prov.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        group = self._selected_api_group() if provider != "agy" else []
        selected = cfg.get("agy_preferred_model") if provider == "agy" else group
        # A background Sheet refresh should not discard an unrelated AGY test in progress.
        if (provider, selected) != getattr(self, "_probe_selection", None):
            self._probe_selection = (provider, selected)
            self._ai_probe_seq = getattr(self, "_ai_probe_seq", 0) + 1
        strict = is_strict_mode(cfg)
        if len(group) > 1:
            hint = "Chỉ dùng các model trong nhóm." if strict else "Thử hết nhóm trước khi đổi API."
        else:
            hint = "Chỉ dùng AI đã chọn." if strict else "Chỉ đổi khi AI đã chọn không khả dụng."
        if cfg.get("ai_backend") == "codex" and self.cmb_codex_prov.currentIndex() < 0:
            self.lbl_ai_preflight.setText(f"⚠️ {self.cmb_codex_prov.placeholderText()}. {hint}")
            self.lbl_ai_preflight.setToolTip("Chọn một API trong danh sách hoặc thêm API mới.")
            return
        result = result or cached_selection_result(provider, cfg)
        if result is None:
            self.lbl_ai_preflight.setText(hint)
            self.lbl_ai_preflight.setToolTip("Bấm Test để kiểm tra riêng AI đang chọn.")
            return
        state = "Đã kết nối" if result.ok else "Kết nối lỗi"
        if result.status == "warn":
            state = {"text_unavailable": "Chỉ đọc được hình", "vision_unavailable": "Chỉ đọc được chữ"}.get(
                result.error_code, "Cần kiểm tra thêm")
        if len(group) > 1 and result.ok and result.model:
            state += f" · {result.model}"
        self.lbl_ai_preflight.setText(f"{result.icon} {state} · {result.latency_ms} ms. {hint}")
        self.lbl_ai_preflight.setToolTip(result.short_detail())

    def _test_selected_ai(self) -> None:
        from review_engine.ai_preflight import probe_selection, provider_label, resolve_primary_provider

        cfg = load_core_config()
        if cfg.get("ai_backend") == "codex" and self.cmb_codex_prov.currentIndex() < 0:
            QMessageBox.warning(self, "Kiểm tra AI", "Hãy chọn một API đang có trong danh sách.")
            return
        provider = resolve_primary_provider(cfg)
        self._ai_probe_seq = seq = self._ai_probe_seq + 1
        self.lbl_ai_preflight.setText("⏳ Đang kiểm tra AI đã chọn…")

        def _done(result, err):
            if seq != self._ai_probe_seq:
                return
            if err or result is None:
                self.lbl_ai_preflight.setText("🔴 Không kiểm tra được AI. Hãy thử lại.")
                return
            self._refresh_selected_ai_status(cfg, result)
            self._refresh_sidebar_status()
            if provider != "agy" and len(self._selected_api_group()) > 1:
                detail = f"{result.icon} {self.cmb_codex_prov.currentText()}"
                if result.ok and result.model:
                    detail += f"\nModel: {result.model}"
                detail += f"\n\n{result.short_detail()}"
            else:
                detail = f"{provider_label(result.provider, cfg)}\n{result.icon} {result.short_detail()}"
                if result.model:
                    detail += f"\nModel: {result.model}"
            detail += f"\nThời gian: {result.latency_ms} ms"
            show = QMessageBox.information if result.ok else QMessageBox.warning
            show(self, "Kiểm tra AI", detail)

        self._run_async(lambda: probe_selection(provider, cfg), _done)

    def _run_agy_cli_cmd(self, action: str) -> None:
        exe = AntigravityProcessor.executable()
        if not exe:
            QMessageBox.warning(self, "Chưa thấy AGY", "❌ Không tìm thấy lệnh `agy` trên máy.")
            return
        self.statusBar().showMessage(f"⏳ Đang chạy `agy auth {action}`...")

        def _job():
            import subprocess
            p = subprocess.run([exe, "auth", action], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
            return p.returncode == 0, (p.stdout or p.stderr or "").strip()[:300]

        def _done(res, err):
            if err or not res:
                QMessageBox.warning(self, "AGY Auth", f"⚠️ {err}")
                return
            ok, msg = res
            self.statusBar().showMessage(f"{'✅' if ok else '⚠️'} AGY {action}: {msg[:90]}")
            QMessageBox.information(self, f"AGY {action}", msg or "Hoàn tất!")

        self._run_async(_job, _done)

    def _check_agy_quota_async(self) -> None:
        self.lbl_sb_quota.setText("⏳ Quota: đang đọc...")

        def _job():
            return AntigravityProcessor.fetch_quota_summary() if hasattr(AntigravityProcessor, "fetch_quota_summary") else ""

        def _done(res, _err):
            txt = str(res or "").strip()
            if txt:
                self.lbl_sb_quota.setText(f"🟢 Quota: {txt[:36]}")
                self.lbl_agy_info.setText(f"⚡ Quota AGY: {txt}")
            else:
                self.lbl_sb_quota.setText("🟢 Quota: OK")
                self.lbl_agy_info.setText(f"CLI: {AntigravityProcessor.executable() or 'N/A'} (sẵn sàng)")

        self._run_async(_job, _done)

    def _test_cookie_async(self) -> None:
        ck_p = APP_ROOT / "data" / "youtube_cookies.txt"
        if not ck_p.is_file():
            QMessageBox.warning(self, "Thiếu Cookie", "Chưa có `data/youtube_cookies.txt` — hãy bấm 'Đồng bộ Cloud'!")
            return
        self.lbl_cookie_status.setText("⏳ Đang kiểm tra Cookie YouTube...")

        def _job():
            txt = ck_p.read_text(encoding="utf-8", errors="ignore")
            has_yt = ("youtube.com" in txt) and any(k in txt for k in ("SAPISID", "SID", "LOGIN_INFO"))
            return has_yt, len(txt.splitlines())

        def _done(res, err):
            if err or not res:
                self.lbl_cookie_status.setText(f"❌ Lỗi đọc cookie: {err}")
                return
            ok, n_lines = res
            if ok:
                self.lbl_cookie_status.setText(f"✅ Cookie hợp lệ ({n_lines} dòng — đủ token tải 1080p)!")
                self.lbl_cookie_status.setStyleSheet("color:#34d399; font-weight:600; font-size:11.5px;")
            else:
                self.lbl_cookie_status.setText("⚠️ Cookie thiếu token đăng nhập (SID/SAPISID) — hãy đồng bộ lại!")
                self.lbl_cookie_status.setStyleSheet("color:#fbbf24; font-weight:600; font-size:11.5px;")

        self._run_async(_job, _done)

    def _delete_cookie_file(self) -> None:
        ck_p = APP_ROOT / "data" / "youtube_cookies.txt"
        if ck_p.is_file():
            ck_p.unlink(missing_ok=True)
        self._refresh_cloud_status_labels()
        self.statusBar().showMessage("🗑️ Đã xóa file Cookie YouTube cục bộ.")

    def _pick_cookie_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Chọn file Cookie YouTube", str(APP_ROOT), "Text Files (*.txt);;All (*)")
        if fp:
            shutil.copy2(fp, self.data_dir / "youtube_cookies.txt")
            self._refresh_cloud_status_labels()
            self.statusBar().showMessage("✅ Đã nạp file Cookie YouTube thủ công.")

    def _pick_out_dir(self) -> None:
        dp = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu MP4 V2", self.edt_out_dir.text().strip() or str(APP_ROOT))
        if dp:
            self.edt_out_dir.setText(dp)

    @staticmethod
    def _ping_gpm(url: str, timeout: float = 0.6) -> bool:
        try:
            base = url.strip().rstrip("/")
            u = f"{base}/profiles?per_page=1" if base.endswith("/api/v3") else f"{base}/api/v3/profiles?per_page=1"
            with urllib.request.urlopen(u, timeout=timeout) as r:
                body = r.read(300).decode("utf-8", errors="ignore")
                return r.status == 200 and ("success" in body.lower() or "data" in body.lower())
        except Exception:
            return False

    @classmethod
    def _scan_gpm_api_url(cls) -> str:
        import subprocess

        candidates = [13600, 19995, 20000, 14500, 5000, 8012, 19996, 19997, 19998]
        try:
            cflags = 0x08000000 if os.name == "nt" else 0
            res = subprocess.run(["netstat", "-ano", "-p", "tcp"], capture_output=True, text=True, errors="ignore", timeout=3, creationflags=cflags)
            for ln in res.stdout.splitlines():
                parts = ln.split()
                if len(parts) >= 4 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                    addr = parts[1]
                    if ("127.0.0.1:" in addr or "0.0.0.0:" in addr) and ":" in addr:
                        ps = addr.rsplit(":", 1)[-1]
                        if ps.isdigit():
                            pv = int(ps)
                            if 1024 <= pv <= 65535 and pv not in candidates:
                                candidates.append(pv)
        except Exception:
            pass
        for port in candidates:
            cand = f"http://127.0.0.1:{port}"
            if cls._ping_gpm(cand, timeout=0.35):
                return cand
        return ""

    def _auto_detect_gpm(self) -> None:
        self.lbl_gpm_status.setText("⏳ Đang quét cổng GPM Login...")
        self.lbl_gpm_status.setStyleSheet("color:#38bdf8; font-size:11px;")

        def _done(found, _err):
            if found:
                self.edt_gpm_url.setText(found)
                self.v2_settings["gpm_api_url"] = found
                self._save_v2_settings_file()
                self.lbl_gpm_status.setText(f"✅ Đã nhận diện GPM Login tại {found}!")
                self.lbl_gpm_status.setStyleSheet("color:#34d399; font-weight:700; font-size:11px;")
            else:
                self.lbl_gpm_status.setText("❌ Không thấy GPM đang mở API — hãy mở GPM Login trước!")
                self.lbl_gpm_status.setStyleSheet("color:#fb7185; font-size:11px;")

        self._run_async(self._scan_gpm_api_url, _done)

    def _test_gpm(self) -> None:
        u = self.edt_gpm_url.text().strip() or "http://127.0.0.1:13600"
        self.lbl_gpm_status.setText(f"⏳ Đang kiểm tra {u}...")

        def _done(ok, _err):
            if ok:
                self.lbl_gpm_status.setText(f"✅ Kết nối GPM API thành công ({u})!")
                self.lbl_gpm_status.setStyleSheet("color:#34d399; font-weight:700; font-size:11px;")
            else:
                self.lbl_gpm_status.setText(f"❌ Không kết nối được {u} — bấm '🔍 Tự nhận' để quét cổng!")
                self.lbl_gpm_status.setStyleSheet("color:#fb7185; font-size:11px;")

        self._run_async(lambda: self._ping_gpm(u, timeout=2.0), _done)

    def _auto_detect_vpn(self) -> None:
        cli = detect_expressvpn_cli()
        if cli:
            self.edt_vpn_cli.setText(cli)
            self.v2_settings["expressvpn_cli"] = cli
            self._save_v2_settings_file()
            self.lbl_vpn_status.setText(f"✅ Đã tìm thấy ExpressVPN CLI: {cli}")
            self.lbl_vpn_status.setStyleSheet("color:#34d399; font-weight:700; font-size:11px;")
        else:
            self.lbl_vpn_status.setText("❌ Không tìm thấy expressvpnctl.exe trên máy.")
            self.lbl_vpn_status.setStyleSheet("color:#fb7185; font-size:11px;")

    def _test_vpn_regions(self) -> None:
        cli = self.edt_vpn_cli.text().strip() or detect_expressvpn_cli()
        self.lbl_vpn_status.setText("⏳ Đang đọc danh sách vùng ExpressVPN...")

        def _done(locs, _err):
            if locs:
                self.lbl_vpn_status.setText(f"✅ ExpressVPN sẵn sàng ({len(locs)} vùng: {', '.join(locs[:4])}...)!")
                self.lbl_vpn_status.setStyleSheet("color:#34d399; font-weight:700; font-size:11px;")
            else:
                self.lbl_vpn_status.setText("⚠️ Chưa đọc được danh sách vùng từ ExpressVPN CLI.")
                self.lbl_vpn_status.setStyleSheet("color:#fbbf24; font-size:11px;")

        self._run_async(lambda: list_expressvpn_locations(cli), _done)

    def _backup_db(self) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = self.data_dir / f"bkt_studio_backup_{ts}.db"
        shutil.copy2(self.db.db_path, dst)
        QMessageBox.information(self, "Sao lưu DB", f"✅ Đã sao lưu Database SQLite tới:\n{dst}")

    def _save_system_settings(self, silent: bool = False) -> None:
        self.v2_settings["gpm_api_url"] = self.edt_gpm_url.text().strip() or "http://127.0.0.1:13600"
        self.v2_settings["expressvpn_cli"] = self.edt_vpn_cli.text().strip()
        self.v2_settings["output_dir"] = self.edt_out_dir.text().strip() or str(APP_ROOT / "output_v2")
        if hasattr(self, "chk_hide_d2"):
            self.v2_settings["hide_chrome_desktop2"] = bool(self.chk_hide_d2.isChecked())
        if hasattr(self, "spn_chr_scale"):
            self.v2_settings["chrome_scale"] = round(float(self.spn_chr_scale.value()), 2)
        self._save_v2_settings_file()
        self._refresh_sidebar_status()
        if not silent:
            QMessageBox.information(self, "Đã lưu", "✅ Đã lưu Cài Đặt Hệ Thống V2!")

    # ==================================================================
    # AUTO UPDATE FROM GITHUB RELEASES
    # ==================================================================
    def _update_widgets(self):
        return getattr(self, "btn_check_update", None), getattr(self, "lbl_update_status", None)

    def _set_update_ui(self, status: str = "", btn_text: str = "🔄 Kiểm tra cập nhật", enabled: bool = True) -> None:
        btn, lbl = self._update_widgets()
        if btn is not None:
            btn.setEnabled(bool(enabled))
            btn.setText(btn_text)
        if lbl is not None and status:
            lbl.setText(status)

    def _check_github_update(self, silent: bool = False) -> None:
        from core import update_manager

        if getattr(self, "upd_worker", None) is not None and self.upd_worker.isRunning():
            return
        if getattr(self, "_update_dl_worker", None) is not None and self._update_dl_worker.isRunning():
            return
        self._set_update_ui(
            "" if silent else "⏳ Đang kiểm tra bản cập nhật trên GitHub...",
            "⏳ Đang kiểm tra...",
            False,
        )
        self.upd_worker = UpdateCheckWorker()
        self.upd_worker.finished_check.connect(
            lambda ok, mf, err, s=silent: self._on_github_update_done(ok, mf, err, silent=s)
        )
        self.upd_worker.start()

    def _on_github_update_done(self, ok: bool, manifest: dict[str, Any], err: str, silent: bool = False) -> None:
        from core import update_manager

        cur = update_manager.current_version()
        if not ok:
            self._set_update_ui(f"⚠️ Không kiểm tra được cập nhật (phiên bản v{cur}).", "🔄 Kiểm tra cập nhật", True)
            if not silent:
                QMessageBox.warning(
                    self,
                    "Kiểm tra cập nhật",
                    f"Không kiểm tra được bản cập nhật từ GitHub ({update_manager.github_repo()}):\n{err}",
                )
            return
        if not manifest.get("available"):
            self._set_update_ui(f"✅ Đang dùng phiên bản mới nhất v{cur}.", "🔄 Kiểm tra cập nhật", True)
            if not silent:
                QMessageBox.information(
                    self, "Đã là bản mới nhất", f"Bạn đang dùng phiên bản mới nhất (v{cur})."
                )
            return
        new_ver = str(manifest.get("version") or "")
        self._set_update_ui(
            f"⬇️ Có bản mới v{new_ver} — đang tải tự động...",
            f"⏳ Đang tải v{new_ver}...",
            False,
        )
        self._append_run_log(f"🔄 Phát hiện bản cập nhật mới v{new_ver} trên GitHub — đang tải tự động...")
        self._update_dl_worker = UpdateDownloadWorker(manifest)
        self._update_dl_worker.progress_changed.connect(self._on_update_progress)
        self._update_dl_worker.finished_download.connect(
            lambda dl_ok, pkg_path, mf, dl_err, s=silent: self._on_update_downloaded(
                dl_ok, pkg_path, mf, dl_err, silent=s
            )
        )
        self._update_dl_worker.start()

    def _on_update_progress(self, done: int, total: int) -> None:
        if total > 0:
            self._set_update_ui(
                f"⬇️ Đang tải bản cập nhật... {min(100, done * 100 // total)}%", "⏳ Đang tải...", False
            )

    def _on_update_downloaded(
        self, ok: bool, pkg_path: str, manifest: dict[str, Any], err: str, silent: bool = False
    ) -> None:
        from core import update_manager  # noqa: F401

        new_ver = str(manifest.get("version") or "")
        if not ok or not pkg_path:
            self._set_update_ui(f"⚠️ Tải bản cập nhật v{new_ver} thất bại.", "🔄 Kiểm tra cập nhật", True)
            self._append_run_log(f"⚠️ Tự động tải bản cập nhật v{new_ver} thất bại: {err}")
            if not silent:
                QMessageBox.warning(self, "Lỗi cập nhật", f"Tải bản cập nhật v{new_ver} thất bại:\n{err}")
            return
        active_worker = getattr(self, "_worker", None)
        runtime_update = bool(manifest.get("runtime_update"))
        if active_worker is not None and active_worker.isRunning():
            self._pending_update = (Path(pkg_path), new_ver, runtime_update)
            self._set_update_ui(
                f"✅ Đã tải v{new_ver} — sẽ tự cập nhật và khởi động lại ngay khi job hiện tại xong.",
                "⏳ Chờ job hiện tại...",
                True,
            )
            self._append_run_log(f"✅ Đã tải sẵn bản v{new_ver} — sẽ tự cập nhật sau khi job hiện tại xong!")
            return
        self._apply_update_package(Path(pkg_path), new_ver, runtime_update, silent=silent)

    def _apply_update_package(
        self, pkg_path: Path, new_ver: str, runtime_update: bool = False, silent: bool = False
    ) -> None:
        from core import update_manager

        try:
            self._set_update_ui(f"🔄 Đang cập nhật lên v{new_ver} và khởi động lại...", "⏳ Đang cập nhật...", False)
            self._append_run_log(f"🔄 Đang áp dụng bản cập nhật v{new_ver} và khởi động lại ReviewVideo Pro V2...")
            self.statusBar().showMessage(f"🔄 Đang cập nhật lên v{new_ver}...")
            update_manager.launch_updater(pkg_path, new_ver, runtime_update=runtime_update)
            QApplication.quit()
        except Exception as exc:
            self._pending_update = None
            self._set_update_ui(f"⚠️ Không thể cập nhật lên v{new_ver}: {exc}", "🔄 Kiểm tra cập nhật", True)
            self._append_run_log(f"⚠️ Không thể tự cập nhật lên v{new_ver}: {exc}")
            if not silent:
                QMessageBox.warning(self, "Lỗi cập nhật", f"Không thể áp dụng bản cập nhật v{new_ver}:\n{exc}")

    def _apply_pending_update_if_any(self) -> None:
        pending = getattr(self, "_pending_update", None)
        if not pending:
            return
        self._pending_update = None
        pkg_path, new_ver, runtime_update = pending
        self._apply_update_package(pkg_path, new_ver, runtime_update, silent=True)

    def _open_v2_output_dir(self) -> None:
        out_root = Path(str(self.v2_settings.get("output_dir") or (APP_ROOT / "output_v2")))
        out_root.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(out_root))
        except Exception:
            pass

    def _wait_async_workers(self, timeout_ms: int = 2500) -> None:
        workers = list(getattr(self, "_bg_workers", []) or [])
        for attr in ("upd_worker", "_update_dl_worker"):
            w = getattr(self, attr, None)
            if w is not None:
                workers.append(w)
        for w in workers:
            try:
                if w.isRunning():
                    w.wait(timeout_ms)
            except Exception:
                pass

    def closeEvent(self, event) -> None:
        self._close_convitcon_client()
        self._wait_async_workers(2000)
        super().closeEvent(event)


def _ensure_admin_on_startup() -> None:
    """Tự xin quyền Administrator khi mở app (1 lần UAC, giống AutoTT) để V2 tự chủ trên mọi máy:
    xóa được Registry mạng ảo ExpressVPN (NetworkList) sau khi đăng xong mà không cần AutoTT cấp quyền trước.
    Bỏ qua khi chạy --self-test / --no-elevate / --no-uac hoặc đặt RVP_NO_UAC=1. Nếu người dùng bấm No ở UAC thì app vẫn mở bình thường.
    """
    if os.name != "nt" or "unittest" in sys.modules:
        return
    if os.environ.get("RVP_NO_UAC") == "1":
        return
    args = sys.argv[1:]
    if "--self-test" in args or "--no-elevate" in args or "--no-uac" in args:
        return
    try:
        import ctypes
        import subprocess

        if ctypes.windll.shell32.IsUserAnAdmin():
            return
        exe = sys.executable
        if getattr(sys, "frozen", False):
            params = subprocess.list2cmdline(args)
        else:
            pyw = Path(exe).with_name("pythonw.exe")
            if pyw.is_file():
                exe = str(pyw)
            script = str(Path(__file__).resolve())
            params = subprocess.list2cmdline([script] + args)
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, str(APP_ROOT), 1)
        if rc > 32:
            sys.exit(0)
    except SystemExit:
        raise
    except Exception:
        pass


def main() -> int:
    _ensure_admin_on_startup()
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    _install_modal_crash_guard()
    app.setStyleSheet(DARK_QSS)
    win = ReviewVideoV2Window()
    if "--self-test" in sys.argv:
        assert win.stack.count() == 4
        win._wait_async_workers(3000)
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
