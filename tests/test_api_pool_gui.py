"""Offline settings-page tests. No channel DB, real settings, Sheet or AI requests."""

import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.api_pool import apply_api_pool_entry, normalize_api_pool_entry, save_local_models
from review_engine import ai_preflight


def entry(rid, model="same-model"):
    return normalize_api_pool_entry(dict(id=rid, name="Demo", api="secret-" + rid,
                                         url="https://example.org/v1", model=model))


def xingchi(rid, model, key="secret-xingchi"):
    return normalize_api_pool_entry(dict(id=rid, name="Xingchi " + rid, api=key,
                                         url="https://api.xingchiapi.com/v1", model=model))


class ApiGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import app_v2
        cls.gui = app_v2
        cls.app = app_v2.QApplication.instance() or app_v2.QApplication([])

    def setUp(self):
        self.cfg = dict(ai_backend="codex", codex_provider="custom", api_pool_selected_id="B",
                        api_pool_records=[entry("a"), entry("B")], agy_preferred_model="auto:carbon")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.win = self.gui.ReviewVideoV2Window.__new__(self.gui.ReviewVideoV2Window)
        self.gui.QMainWindow.__init__(self.win)
        self.addCleanup(self.win.deleteLater)
        self.win.v2_settings = {"api_pool_selected_id": "a", "api_pool_sheet_id": "test", "api_pool_gid": "9"}
        self.win.settings_path = Path(tmp.name) / "settings.json"
        self.win._refresh_cloud_status_labels = lambda: None
        self.win._refresh_sidebar_status = lambda: None
        self.jobs = []
        self.win._run_async = lambda job, done: self.jobs.append((job, done))

        def save(cfg):
            self.cfg = copy.deepcopy(cfg)

        for mock in (patch("app_v2.load_core_config", lambda: copy.deepcopy(self.cfg)),
                     patch("app_v2.save_core_config", save), patch("core.api_pool.save_config", save),
                     patch("app_v2.AntigravityProcessor.executable", return_value=""),
                     patch("requests.sessions.Session.request", side_effect=AssertionError("network disabled"))):
            mock.start()
            self.addCleanup(mock.stop)
        self.page = self.win._build_page_settings()
        self.addCleanup(self.page.deleteLater)

    def show_xingchi(self, *others):
        rows = [xingchi("sol", "gpt-6.1-sol"), xingchi("astra", "gpt-6.3-astra"), *others]
        self.cfg.update(codex_provider="xingchi", api_pool_selected_id="sol", api_pool_records=rows)
        self.win._show_api_records(self.cfg)

    def test_xingchi_groups_by_key_and_maps_legacy_sol_to_ranked_choice(self):
        self.show_xingchi(entry("after"), xingchi("sol2", "gpt-6.1-sol", "secret-two"),
                          xingchi("astra2", "gpt-6.3-astra", "secret-two"))
        combo = self.win.cmb_codex_prov
        self.assertEqual(combo.count(), 3)
        self.assertEqual(combo.currentData(), "astra")
        self.assertEqual(self.cfg["api_pool_selected_id"], "sol")
        self.assertIn("XingchiAPI · Tự động", combo.currentText())
        self.assertNotIn("astra", combo.currentText())
        self.assertNotEqual(combo.itemText(0), combo.itemText(2))
        self.assertIn("gpt-6.3-astra → gpt-6.1-sol", combo.toolTip())
        self.assertNotIn("secret-", combo.toolTip())
        self.assertEqual(self.jobs, [])
        combo.setCurrentIndex(1)
        self.assertEqual(self.cfg["api_pool_selected_id"], "after")
        self.assertEqual(combo.toolTip(), "")
        combo.setCurrentIndex(2)
        self.assertEqual(self.cfg["api_pool_selected_id"], "astra2")
        label = combo.currentText()
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1](self.cfg["api_pool_records"][::-1], "")
        self.assertEqual(combo.currentText(), label)
        self.assertEqual(len(self.cfg["api_pool_records"]), 5)
        self.assertNotIn("secret-", self.win.settings_path.read_text(encoding="utf-8"))

    def test_xingchi_test_and_cached_status_show_actual_model(self):
        self.show_xingchi(entry("other"))
        astra = ai_preflight.ProbeResult("pool:astra", False, "fail", model="gpt-6.3-astra")
        sol = ai_preflight.ProbeResult("pool:sol", True, "ok", model="gpt-6.1-sol")
        with patch.object(ai_preflight, "probe_provider", side_effect=[astra, sol]) as probe, \
                patch("app_v2.QMessageBox.information") as popup:
            self.win._test_selected_ai()
            job, finish = self.jobs.pop()
            finish(job(), "")
            self.assertEqual([call.args[0] for call in probe.call_args_list], ["pool:astra", "pool:sol"])
            self.assertIn(sol.model, self.win.lbl_ai_preflight.text())
            message = popup.call_args.args[2]
            self.assertIn("XingchiAPI · Tự động", message.splitlines()[0])
            self.assertEqual(message.splitlines()[1], "Model: gpt-6.1-sol")
        astra = ai_preflight.ProbeResult("pool:astra", True, "warn", model=astra.model, capabilities=("text",))
        with patch.object(ai_preflight, "cached_result", side_effect=[astra, sol]):
            self.win._refresh_selected_ai_status(self.cfg)
            self.assertIn("TEXT gpt-6.3-astra · VISION gpt-6.1-sol", self.win.lbl_ai_preflight.text())
        self.assertEqual(self.jobs, [])

    def test_xingchi_probe_is_stale_if_other_member_changes(self):
        self.show_xingchi()
        self.win._test_selected_ai()
        _, finish = self.jobs.pop()
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([xingchi("astra", "gpt-6.3-astra"), xingchi("sol", "gpt-6.2-sol")], "")
        with patch("app_v2.QMessageBox.information") as popup:
            finish(ai_preflight.ProbeResult("pool:sol", True, "ok", model="gpt-6.1-sol"), "")
            popup.assert_not_called()
        self.assertNotIn("gpt-6.1-sol", self.win.lbl_ai_preflight.text())

    def test_xingchi_editor_selects_source_and_following_singleton_by_id(self):
        self.show_xingchi(entry("after"))
        edited = []

        def choose(_parent, _title, _label, choices, *_args):
            return next(choice for choice in choices if "gpt-6.1-sol" in choice), True

        def inspect(dialog):
            edited.append((dialog.current["id"], dialog.fields["model"].text()))
            return dialog.result()

        with patch.object(self.gui.QInputDialog, "getItem", side_effect=choose) as picker, \
                patch.object(self.gui.AddApiDialog, "exec", inspect):
            self.win._update_api_models()
            self.win.cmb_codex_prov.setCurrentIndex(1)
            self.win._update_api_models()
            picker.assert_called_once()
        self.assertEqual(edited, [("sol", "gpt-6.1-sol"), ("after", "same-model")])

    def test_xingchi_removing_local_astra_keeps_shared_sol_selected(self):
        sol = xingchi("sol", "gpt-6.1-sol")
        self.cfg.update(codex_provider="xingchi", api_pool_selected_id="sol", api_pool_records=[sol])
        expanded = save_local_models(sol, "gpt-6.1-sol, gpt-6.3-astra", self.cfg)
        self.win._show_api_records(apply_api_pool_entry(expanded["api_pool_records"][1], expanded))
        self.assertEqual(self.win.cmb_codex_prov.currentText(), "XingchiAPI · Tự động")

        def remove_extra(dialog):
            dialog.fields["model"].setText("gpt-6.1-sol")
            dialog.local_btn.click()
            return dialog.result()

        with patch.object(self.gui.AddApiDialog, "exec", remove_extra), \
                patch.object(self.gui.QInputDialog, "getItem") as picker:
            self.win._update_api_models()
            picker.assert_not_called()
        self.assertEqual(self.win.cmb_codex_prov.currentData(), "sol")
        self.assertEqual(self.cfg["api_pool_records"], [sol])
        self.assertEqual(self.jobs, [])

    def test_selection_and_sheet_refresh_are_silent_and_keep_actual_id(self):
        combo = self.win.cmb_codex_prov
        self.assertEqual(combo.currentData(), "B")
        self.assertNotEqual(combo.itemText(0), combo.itemText(1))
        self.assertEqual(self.jobs, [])
        self.win._sync_api_pool_from_sheet(silent=True)
        _, finish = self.jobs.pop()
        combo.setCurrentIndex(0)
        selected_label = combo.currentText()
        self.assertEqual(self.cfg["api_pool_selected_id"], "a")
        self.win.btn_ai_agy.click()
        self.win.cmb_agy_model.setCurrentIndex(1)
        finish([entry("B"), entry("a"), entry("c", "other-model")], "")
        self.assertEqual(self.cfg["ai_backend"], "agy")
        self.assertEqual(self.cfg["agy_preferred_model"], "auto:hydrogen")
        self.assertEqual(combo.currentData(), "a")
        self.assertEqual(combo.currentText(), selected_label)
        self.assertEqual(combo.itemText(2), "Demo · other-model")
        self.assertNotIn("secret-", self.win.settings_path.read_text(encoding="utf-8"))
        self.win.btn_ai_codex.click()
        self.assertEqual(ai_preflight.resolve_primary_provider(self.cfg), "pool:a")
        self.assertEqual(self.jobs, [])

    def test_older_sync_cannot_restore_removed_selection(self):
        self.win._sync_api_pool_from_sheet(silent=True)
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs[1][1]([entry("a")], "")
        self.jobs[0][1]([entry("a"), entry("B")], "")
        self.assertEqual(self.win.cmb_codex_prov.currentIndex(), -1)
        self.assertEqual(self.cfg["api_pool_selected_id"], "B")
        self.assertIn("không còn", self.win.lbl_ai_preflight.text())
        self.win.cmb_codex_prov.setCurrentIndex(0)
        self.assertEqual(self.cfg["api_pool_selected_id"], "a")

    def test_partial_connection_and_ambiguous_probe_have_warning_labels(self):
        for code, message in (("request", "Cần kiểm tra thêm"), ("vision_unavailable", "Chỉ đọc được chữ"),
                              ("text_unavailable", "Chỉ đọc được hình")):
            result = ai_preflight.ProbeResult("pool:B", True, "warn", detail="details", error_code=code)
            self.win._refresh_selected_ai_status(self.cfg, result)
            self.assertIn(message, self.win.lbl_ai_preflight.text())
            self.assertEqual(self.win.lbl_ai_preflight.toolTip(), "details")

    def test_manual_test_only_checks_selected_provider(self):
        for expected in ("pool:B", "agy"):
            if expected == "agy":
                self.win.btn_ai_agy.click()
            with patch.object(ai_preflight, "probe_provider") as probe:
                self.win._test_selected_ai()
                job, _ = self.jobs.pop()
                job()
                probe.assert_called_once_with(expected, cfg=self.cfg, force=True)
        self.assertEqual(self.jobs, [])

    def test_model_picker_manual_and_remote_choices_share_one_sheet_cell(self):
        dialog = self.gui.AddApiDialog(self.win, *self.win._api_pool_target())
        self.addCleanup(dialog.deleteLater)
        new = entry("new", "manual")
        for k, field in dialog.fields.items():
            field.setText(new[k])
        with patch("review_engine.api_transport.fetch_api_models", return_value=["sol", "astra"]) as fetch:
            dialog.fetch_btn.click()
            job, finish = self.jobs.pop()
            finish(job(), "")
            fetch.assert_called_once_with(new["url"], new["api"])
        self.assertEqual(dialog.models.count(), 3)
        dialog.models.item(2).setCheckState(self.gui.Qt.CheckState.Checked)
        self.assertEqual(dialog.fields["model"].text(), "manual, astra")
        dialog.test_btn.click()
        job, finish = self.jobs.pop()
        with patch("review_engine.api_transport.test_api_entry") as test:
            finish(job(), "")
            self.assertEqual(test.call_args.args[0]["model"], "manual")
        dialog.save_btn.click()
        job, finish = self.jobs.pop()
        with patch("app_v2.add_api_pool_entry", side_effect=lambda r, **kw: r) as save:
            finish(job(), "")
            save.assert_called_once()
            self.assertEqual(save.call_args.args[0]["model"], "manual, astra")

    def test_existing_api_local_model_survives_sync_and_reopen(self):
        def choose(dialog):
            self.assertTrue(dialog.fields["api"].isReadOnly())
            self.assertTrue(dialog.fields["url"].isReadOnly())
            dialog.fetch_btn.click()
            _, finish = self.jobs.pop()
            finish(["same-model", "astra"], "")
            dialog.models.item(1).setCheckState(self.gui.Qt.CheckState.Checked)
            dialog.local_btn.click()
            return dialog.result()

        with patch.object(self.gui.AddApiDialog, "exec", choose):
            self.win._update_api_models()
        combo = self.win.cmb_codex_prov
        self.assertEqual(combo.currentData(), "B")
        self.assertEqual(combo.itemText(2), "Demo · astra")
        combo.setCurrentIndex(2)
        rid = combo.currentData()
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([entry("B"), entry("a")], "")
        self.assertEqual(combo.currentData(), rid)
        self.assertEqual(combo.currentText(), "Demo · astra")
        reopened = self.win._build_page_settings()
        self.addCleanup(reopened.deleteLater)
        self.assertEqual(self.win.cmb_codex_prov.currentData(), rid)
        self.assertEqual(self.win.cmb_codex_prov.currentText(), "Demo · astra")
        self.assertNotIn("secret-", self.win.settings_path.read_text(encoding="utf-8"))
        self.assertEqual(self.jobs, [])

    def test_confirmed_sheet_edit_replaces_only_this_apis_local_checklist(self):
        for rid in ("a", "B"):
            save_local_models(entry(rid), "same-model, extra", self.cfg)
        self.win._show_api_records(self.cfg)
        updated = entry("B", "same-model, new")
        self.win._sync_api_pool_from_sheet(silent=True, added=updated, replaced=entry("B"))
        self.jobs.pop()[1](None, "offline")
        self.assertEqual([r["model"] for r in self.cfg["api_pool_records"]],
                         ["same-model", "extra", "same-model", "new"])
        self.assertEqual(self.win.cmb_codex_prov.currentData(), self.cfg["api_pool_records"][2]["id"])

    def test_failed_catalog_keeps_manual_names_and_masks_key(self):
        dialog = self.gui.AddApiDialog(self.win, *self.win._api_pool_target(), current=entry("B"))
        self.addCleanup(dialog.deleteLater)
        dialog.fields["model"].setText("same-model, custom")
        dialog.fetch_btn.click()
        self.jobs.pop()[1](None, "error secret-B")
        self.assertNotIn("secret-B", dialog.status.text())
        self.assertEqual(dialog.fields["model"].text(), "same-model, custom")
        self.assertTrue(dialog.save_btn.isEnabled())

    def test_agy_test_survives_sync_but_does_not_overwrite_later_api_pick(self):
        self.win.btn_ai_agy.click()
        self.win._test_selected_ai()
        _, first = self.jobs.pop()
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([entry("a"), entry("B"), entry("c")], "")
        result = ai_preflight.ProbeResult("agy", True, "ok")
        with patch("app_v2.QMessageBox.information") as popup:
            first(result, "")
            popup.assert_called_once()
            self.win._test_selected_ai()
            _, stale = self.jobs.pop()
            self.win.btn_ai_codex.click()
            stale(result, "")
            popup.assert_called_once()

    def test_failed_refresh_after_successful_post_keeps_saved_record_and_selection(self):
        self.win._sync_api_pool_from_sheet(silent=True, added=entry("c"))
        self.jobs.pop()[1](None, "Không kết nối được.")
        self.assertEqual(self.win.cmb_codex_prov.findData("c"), 2)
        self.assertEqual(self.win.cmb_codex_prov.currentData(), "B")
        self.assertNotIn("api_pool_last_sync", self.win.v2_settings)

    def test_four_fields_explicit_test_and_save_then_refresh(self):
        dialog = self.gui.AddApiDialog(self.win, *self.win._api_pool_target())
        self.assertEqual(list(dialog.fields), ["name", "api", "url", "model"])
        self.assertEqual(dialog.fields["api"].echoMode(), self.gui.QLineEdit.EchoMode.Password)
        dialog.save_btn.click()
        self.assertEqual(self.jobs, [])
        new = entry("c", "my-model")
        for k, field in dialog.fields.items():
            field.setText(new[k])
        dialog.test_btn.click()
        job, finish = self.jobs.pop()
        with patch("review_engine.api_transport.test_api_entry") as test:
            finish(job(), "")
            test.assert_called_once()
            self.assertEqual(test.call_args.args[0]["model"], "my-model")
        dialog.save_btn.click()
        job, finish = self.jobs.pop()
        with patch("app_v2.add_api_pool_entry", return_value=new) as save:
            finish(job(), "")
            self.assertEqual(save.call_args.kwargs, {"sheet_id": "test", "gid": "9"})
        self.assertEqual(dialog.saved_entry, new)
        self.win._sync_api_pool_from_sheet(silent=True, added=dialog.saved_entry)
        _, refresh = self.jobs.pop()
        refresh([entry("a"), entry("B"), new], "")
        self.assertEqual(self.win.cmb_codex_prov.findData("c"), 2)
        self.assertEqual(self.win.cmb_codex_prov.currentData(), "B")
        self.assertEqual(self.jobs, [])
