"""Downloaded presets resolve local aliases and keep their required assets."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import capcut_caption_library as library, capcut_text_styles as styles


class CaptionLibraryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(styles, "LIBRARY_DIR", self.root / "library"))
        self.source = self.root / "Cache/effect/123456/package/content.json"
        self.source.parent.mkdir(parents=True)
        font = self.root / "Cache/effect/localfont/package"
        font.mkdir(parents=True)
        bundled = Path(__file__).resolve().parents[1] / "assets/fonts/Metropolis-Medium.ttf"
        shutil.copyfile(bundled, font / "font.ttf")
        (self.source.parent / "depends").write_text(
            "[dependency]\nsize=1\n1\\id=888\n1\\path=" + str(font) + "\n", encoding="utf-8")
        self.template = {"type": "ScriptTemplate", "children": [{"type": "text",
            "caption_params": {"max_units_per_line": 1},
            "text_params": {"richText": '<font id="888"><color=(1,0,0,1)>Test</color></font>'}}]}
        self.source.write_text(json.dumps(self.template), encoding="utf-8")

    def test_public_id_uses_dependency_alias(self):
        dependencies = library.resolve_dependencies(self.source)
        self.assertEqual(dependencies["888"].parent.name, "localfont")
        items = library.scan_templates(self.root)
        self.assertEqual([item["id"] for item in items], ["123456"])
        result = library.import_selected(items, {"123456"})
        self.assertEqual(result["results"][0]["status"], "imported")
        preset = styles.get_style("123456")
        self.assertEqual(preset["caption_scene"]["motion"]["words_per_page"], 1)
        self.assertTrue((styles.LIBRARY_DIR / preset["font_file"]).is_file())
        self.assertEqual(preset["style"]["fill"]["content"]["solid"]["color"], [1, 0, 0])

    def test_repeat_import_skips_and_missing_asset_is_repaired(self):
        items = library.scan_templates(self.root)
        library.import_selected(items, {"123456"})
        preset = copy.deepcopy(styles.get_style("123456"))
        library.mark_validated("123456", self.root / "demo.mp4", {"test": True})
        result = library.import_selected(items, {"123456"})
        self.assertEqual(result["results"][0]["status"], "skipped")
        (styles.LIBRARY_DIR / preset["font_file"]).unlink()
        result = library.import_selected(items, {"123456"})
        self.assertEqual(result["results"][0]["status"], "updated")
        self.assertTrue(library._assets_intact(styles.get_style("123456")))

    def test_source_change_updates_same_id(self):
        items = library.scan_templates(self.root)
        library.import_selected(items, {"123456"})
        self.template["children"][0]["text_params"]["capital"] = "upper"
        self.source.write_text(json.dumps(self.template), encoding="utf-8")
        changed = library.scan_templates(self.root)
        self.assertNotEqual(items[0]["fingerprint"], changed[0]["fingerprint"])
        result = library.import_selected(changed, {"123456"})
        self.assertEqual(result["results"][0]["status"], "updated")
        self.assertTrue(styles.get_style("123456")["uppercase"])
        self.assertEqual(len(styles.list_styles()), 1)

    def test_bad_template_does_not_replace_existing_preset(self):
        items = library.scan_templates(self.root)
        library.import_selected(items, {"123456"})
        original = copy.deepcopy(styles.get_style("123456"))
        self.template["children"].append({"type": "text"})
        self.source.write_text(json.dumps(self.template), encoding="utf-8")
        result = library.import_selected(library.scan_templates(self.root), {"123456"})
        self.assertEqual(result["results"][0]["status"], "needs_attention")
        self.assertEqual(styles.get_style("123456"), original)

    def test_unvalidated_preset_is_reported_and_concurrent_import_is_blocked(self):
        items = library.scan_templates(self.root)
        library.import_selected(items, {"123456"})
        result = library.import_selected(items, {"123456"})
        self.assertEqual(result["results"][0]["status"], "pending_validation")
        with library._import_lock():
            with self.assertRaises(RuntimeError):
                library.import_selected(items, {"123456"})

    def test_asset_update_keeps_previous_renderers_copy(self):
        path = self.root / "picture.png"
        path.write_bytes(b"first version")
        first = library._copy_asset(path, "777", "caption_assets")
        path.write_bytes(b"new version")
        second = library._copy_asset(path, "777", "caption_assets")
        self.assertNotEqual(first, second)
        self.assertEqual((styles.LIBRARY_DIR / first).read_bytes(), b"first version")
        self.assertEqual((styles.LIBRARY_DIR / second).read_bytes(), b"new version")
        self.assertEqual(library._copy_asset(path, "777", "caption_assets"), second)


if __name__ == "__main__":
    unittest.main()
