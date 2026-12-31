"""Regression coverage for downloaded LUT discovery and adjustable intensity."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core import capcut_lut_filters as filters


class CapCutFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "effects"
        self.cache.mkdir()
        self.library = self.root / "library"
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {
            "CAPCUT_EFFECT_CACHE_DIR": str(self.cache),
            "CAPCUT_DRAFTS_DIR": str(self.root / "drafts"),
        }))
        for key, value in {
            "LUT_OUT_DIR": self.library,
            "_BUNDLE_DIR": self.library / "cache",
            "_FILTER_INDEX_CACHE_PATH": self.library / "index.json",
            "_BUNDLED_INDEX_CACHE": None,
        }.items():
            self.stack.enter_context(patch.object(filters, key, value))
        filters.clear_runtime_caches()
        self.addCleanup(filters.clear_runtime_caches)
        grid, _ = filters._identity_grid()
        self.mapped = np.clip(grid * (0.8, 0.9, 0.7) + (0.1, 0.02, 0.12), 0, 1)
        image = np.empty((512, 512, 3), np.uint8)
        for blue in range(64):
            row, col = divmod(blue, 8)
            image[row * 64:(row + 1) * 64, col * 64:(col + 1) * 64] = np.rint(
                self.mapped[blue, :, :, ::-1] * 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        self.png = encoded.tobytes()

    def legacy_filter(self, effect_id="fresh-filter"):
        folder = self.cache / effect_id / "package"
        folder.mkdir(parents=True)
        (folder / "backlut.png").write_bytes(self.png)
        return folder

    def lumi_filter(self, zipped=False):
        folder = self.cache / ("new-format-zip" if zipped else "new-format-folder")
        folder.mkdir()
        script = b"local ae_effectType = 'lvFilter'"
        if zipped:
            with zipfile.ZipFile(folder / "package_tmp", "w") as archive:
                archive.writestr("AmazingFeature/lua/LumiFamily/LumiExportData.lua", script)
                archive.writestr("AmazingFeature/resource/images/lut12.png", self.png)
                archive.writestr("AmazingFeature/effects/LumiLvFilter/image/filter.png", b"template")
        else:
            feature = folder / "package" / "AmazingFeature"
            script_path = feature / "lua" / "LumiFamily" / "LumiExportData.lua"
            script_path.parent.mkdir(parents=True)
            script_path.write_bytes(script)
            image = feature / "resource" / "images" / "lut12.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(self.png)
        return folder

    def test_downloaded_filter_without_draft_name_is_listed(self):
        self.legacy_filter()
        listed = filters.list_capcut_filters(refresh=True)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["name"], "CapCut fresh-filter")

    def test_invalid_lut_is_excluded(self):
        folder = self.legacy_filter()
        ok, encoded = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))
        self.assertTrue(ok)
        (folder / "backlut.png").write_bytes(encoded.tobytes())
        self.assertEqual(filters.list_capcut_filters(refresh=True), [])

    def test_lumi_pack_uses_selected_image_in_folder_and_zip(self):
        for zipped in (False, True):
            with self.subTest(zipped=zipped):
                folder = self.lumi_filter(zipped)
                bg, skin, sharp, source = filters._extract_from_capcut(folder.name)
                self.assertEqual(bg, self.png)
                self.assertIsNone(skin)
                self.assertEqual(sharp, 0)
                self.assertTrue(source.startswith("lvFilter:"))

    def test_single_lut_also_maps_skin_colors(self):
        self.legacy_filter()
        effective, _ = filters._effective_lut("fresh-filter")
        decoded = filters._decode_lut64_from_png(filters._decode_png(self.png))
        np.testing.assert_array_equal(effective, decoded)

    def test_intensity_affects_cpu_cube_and_sharpen(self):
        self.legacy_filter()
        source = np.array([[[0.2, 0.4, 0.7], [0.8, 0.3, 0.1]]], np.float32)
        cfg = {"capcut_filter": "fresh-filter", "color_enabled": True}
        full = filters.apply_from_cfg_bgr_float(source, dict(cfg, capcut_filter_intensity=100))
        for intensity in (0, 25, 50, 100):
            with self.subTest(intensity=intensity):
                result = filters.apply_from_cfg_bgr_float(source, dict(cfg, capcut_filter_intensity=intensity))
                np.testing.assert_allclose(result, source + (full - source) * intensity / 100, atol=1e-6)
        self.assertGreater(float(np.abs(full - source).mean()), 0.01)
        base = filters.export_filter_cube("fresh-filter", self.root / "zero.cube", 0, size=5)
        full_path = filters.export_filter_cube("fresh-filter", self.root / "full.cube", 100, size=5)
        half = filters.export_filter_cube("fresh-filter", self.root / "half.cube", 50, size=5)
        zero_values = np.loadtxt(base, skiprows=4)
        full_values = np.loadtxt(full_path, skiprows=4)
        half_values = np.loadtxt(half, skiprows=4)
        np.testing.assert_allclose(half_values, (zero_values + full_values) / 2, atol=1e-6)
        with patch.object(filters, "_effective_lut", return_value=(self.mapped, 0.6)):
            full_sharp = filters.filter_sharpen_amount(dict(cfg, capcut_filter_intensity=100))
            self.assertEqual(filters.filter_sharpen_amount(dict(cfg, capcut_filter_intensity=0)), 0)
            self.assertAlmostEqual(filters.filter_sharpen_amount(dict(cfg, capcut_filter_intensity=25)), full_sharp / 4)

    def test_import_is_available_after_source_removal(self):
        folder = self.legacy_filter()
        self.assertEqual(filters.bundle_all_filters(refresh=True), ["fresh-filter"])
        (folder / "backlut.png").unlink()
        filters.clear_runtime_caches()
        listed = filters.list_capcut_filters(refresh=True)
        self.assertEqual([item["id"] for item in listed], ["fresh-filter"])
        self.assertEqual(listed[0]["source"], "bundled")

    def test_gui_keeps_selected_intensity_on_change_refresh_and_reload(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from studios.capcut_frame_sub_studio import CapCutFrameSubStudioWidget

        app = QApplication.instance() or QApplication([])
        self.legacy_filter()
        self.legacy_filter("second-filter")
        widget = CapCutFrameSubStudioWidget({"capcut_filter": "fresh-filter",
                                             "capcut_filter_intensity": 37})
        try:
            widget.cmb_capcut_filter.setCurrentIndex(widget.cmb_capcut_filter.findData("second-filter"))
            widget._reload_capcut_filters(refresh=True)
            self.assertEqual(widget.get_config()["capcut_filter_intensity"], 37)
            widget.sld_capcut_filter.setValue(25)
            saved = widget.get_config()
            widget.load_config(saved)
            self.assertEqual(widget.get_config()["capcut_filter_intensity"], 25)
            self.assertEqual(widget.lbl_capcut_filter.text(), "25%")
            widget.sld_capcut_filter.setValue(0)
            widget._reload_capcut_filters(refresh=True)
            self.assertEqual(widget.get_config()["capcut_filter_intensity"], 0)
            self.assertEqual(widget.sld_capcut_filter.value(), 0)
        finally:
            widget.close()
            widget.deleteLater()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
