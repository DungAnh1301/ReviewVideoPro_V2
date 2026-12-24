"""Offline end-to-end checks from the persisted GUI selection to the request."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
from PIL import Image

from core import cancel_manager
from core.antigravity_processor import AntigravityProcessor
from core.v2_pipeline_worker import preflight_ai_route_for_job
from review_engine import ai_preflight as pf
from review_engine import llm_client as lc


def row(rid, model="chosen", url="https://site.test/v1"):
    return dict(id=rid, name="Test " + rid, provider="custom", api="fake-key-" + rid,
                url=url, model=model)


def response(status=200):
    resp = requests.Response()
    resp.status_code = status
    resp.headers["Content-Type"] = "application/json"
    resp._content = b'{"choices":[{"message":{"content":"OK"}}]}'
    resp._content_consumed = True
    return resp


class TestGuiPriority(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        pf.clear_cache()
        self.addCleanup(pf.clear_cache)
        self.cfg = dict(ai_backend="codex", codex_provider="custom", agy_preferred_model="auto:carbon",
                        api_pool_selected_id="B", api_pool_records=[
                            row("a", "other", "https://another.test/v1"), row("B"), row("c")])
        self.enterContext(patch.object(lc, "load_config", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.object(pf, "_load_cfg", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch("core.config_manager.save_config", side_effect=AssertionError("no writes")))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("no live HTTP")))
        self.post = self.enterContext(patch("requests.post", side_effect=lambda *a, **kw: response()))
        self.probe_agy = self.enterContext(patch.object(pf, "_probe_agy", return_value=pf.ProbeResult("agy", True, "ok")))
        self.client = lc.LLMClient()
        self.agy = self.enterContext(patch.object(self.client, "_call_agy_direct", return_value="AGY"))
        self.pipe = SimpleNamespace(llm=self.client)

    def job(self):
        return preflight_ai_route_for_job(self.pipe, self.cfg["ai_backend"], force=True)

    def ask(self, **kw):
        return self.client.ask_text("system", "user", job_dir="", **kw)

    def keys(self):
        return [c.kwargs["headers"]["Authorization"] for c in self.post.call_args_list]

    def test_success_calls_only_gui_row_even_for_vision_and_next_job(self):
        session = self.job()
        self.assertEqual(list(session.results), ["pool:B"])
        self.assertEqual(self.ask(), "OK")
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (2, 2)).save(Path(folder) / "shot_sheet_01.jpg")
            self.assertEqual(self.ask(sheets_dir=folder), "OK")
        parts = self.post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.job()
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 6)
        self.assertTrue(all(c.kwargs["json"]["model"] == "chosen" for c in self.post.call_args_list))
        self.assertNotIn("fake-key", str(session.summary_lines()))
        self.probe_agy.assert_not_called()
        self.agy.assert_not_called()

    def test_agy_precedes_every_api_and_next_job_restarts_on_agy(self):
        self.cfg["ai_backend"] = "agy"
        self.assertEqual(self.job().primary, "agy")
        self.assertEqual(self.ask(), "AGY")
        self.assertEqual(self.agy.call_args.kwargs["preferred_model"], "auto:carbon")
        self.post.assert_not_called()
        self.agy.side_effect = RuntimeError("quota")
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 2)
        self.assertEqual(self.agy.call_count, 2)
        self.assertEqual(self.job().text_provider, "agy")
        self.assertEqual(self.cfg["ai_backend"], "agy")

    def test_preflight_stops_at_first_success_and_runtime_advances_past_failures(self):
        # Each healthy pool probe checks text then a tiny vision request.
        self.post.side_effect = [response(401), response(), response(), response(503), response(), response(), response()]
        session = self.job()
        self.probe_agy.assert_not_called()
        self.assertEqual(session.text_provider, "pool:c")
        self.assertEqual(session.vision_provider, "pool:c")
        self.assertEqual(self.ask(), "OK")
        self.agy.assert_not_called()
        self.assertEqual(session.vision_provider, "pool:a")
        self.assertEqual(self.job().text_provider, "pool:B")
        self.assertEqual(self.keys(), ["Bearer fake-key-" + x for x in ("B", "c", "c", "c", "a", "B", "B")])
        self.assertEqual(self.cfg["api_pool_selected_id"], "B")

    def test_same_key_other_model_then_other_site_then_agy(self):
        from core.api_pool import apply_api_pool_entries

        with patch("core.api_pool.save_config"):
            self.cfg = apply_api_pool_entries([
                row("other", "external", "https://another.test/v1"), row("B", "chosen, alternate"),
            ], self.cfg)
        self.post.side_effect = [response(503), response(503), response(503)]
        self.assertEqual(self.ask(), "AGY")
        self.assertEqual(self.keys(), ["Bearer fake-key-B", "Bearer fake-key-B", "Bearer fake-key-other"])
        self.assertEqual([c.kwargs["json"]["model"] for c in self.post.call_args_list],
                         ["chosen", "alternate", "external"])
        self.agy.assert_called_once()

    def test_missing_entry_never_uses_legacy_or_silently_rewrites_id(self):
        self.cfg.update(api_pool_selected_id="missing", codex_api_key="stale-key")
        self.assertEqual(self.job().text_provider, "pool:a")
        self.assertEqual(self.cfg["api_pool_selected_id"], "missing")
        self.assertEqual(self.keys(), ["Bearer fake-key-a", "Bearer fake-key-a"])
        self.cfg["ai_fallback_mode"] = "strict"
        with self.assertRaisesRegex(RuntimeError, "Strict"):
            self.job()
        self.probe_agy.assert_not_called()

    def test_strict_never_tries_even_an_equivalent_key(self):
        self.cfg["ai_fallback_mode"] = "strict"
        self.post.side_effect = [response(), response(), response(429)]
        self.job()
        with self.assertRaisesRegex(RuntimeError, "Strict"):
            self.ask()
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 3)
        self.agy.assert_not_called()
        self.probe_agy.assert_not_called()

    def test_switch_same_site_model_or_key_without_extra_probes(self):
        self.ask()
        self.cfg["api_pool_selected_id"] = "c"
        self.ask()
        self.cfg["api_pool_records"][2].update(model="updated", api="rotated")
        self.ask()
        self.assertEqual(self.keys(), ["Bearer fake-key-B", "Bearer fake-key-c", "Bearer rotated"])
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "updated")
        self.cfg["ai_backend"] = "agy"
        self.assertEqual(self.ask(), "AGY")
        self.probe_agy.assert_not_called()

    def test_previous_failure_cache_cannot_bypass_selection(self):
        self.post.side_effect = [response(503), response(), response()]
        self.assertFalse(pf.probe_provider("pool:B", self.cfg).ok)
        self.assertEqual(pf.plan_routes(self.cfg).text_provider, "pool:B")
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 3)

    def test_cancel_does_not_switch_provider_or_retry_json(self):
        self.post.side_effect = InterruptedError("stopped")
        with self.assertRaises(InterruptedError):
            self.client.ask_json("sys", "user", job_dir="")
        self.post.assert_called_once()
        self.agy.assert_not_called()
        self.assertEqual(self.client.get_route_session().text_provider, "pool:B")

    def test_invalid_json_only_falls_back_after_selected_model_retries(self):
        with patch("review_engine.api_transport.call_api_entry", side_effect=["bad", "bad", '{"ok": true}']) as call:
            self.assertEqual(self.client.ask_json("sys", "user", job_dir=""), {"ok": True})
        self.assertEqual([c.args[0]["id"] for c in call.call_args_list], ["B", "B", "c"])
        self.agy.assert_not_called()

    def test_stale_environment_cannot_override_selected_agy_model(self):
        with patch.dict(os.environ, {"AGY_MODEL": "old-model"}), \
                patch.object(AntigravityProcessor, "discover_available_models", return_value=[]):
            profiles = AntigravityProcessor.get_candidate_profiles(preferred_model="new-model")
            self.assertEqual(profiles[0]["model"], "new-model")
            self.assertEqual(pf._agy_probe_profile(self.cfg)[0], "gemini-4-carbon-low")

    def test_incomplete_agy_catalogue_does_not_preempt_selected_family(self):
        with patch.object(AntigravityProcessor, "discover_available_models",
                          return_value=[("gemini-4-hydrogen-low", "Hydrogen")]):
            profiles = AntigravityProcessor.get_candidate_profiles(
                preferred_model="auto:carbon", prefer_tier="low",
            )
        self.assertEqual([p["model"] for p in profiles], ["gemini-4-carbon-low", "gemini-4-hydrogen-low"])

    def test_legacy_xingchi_honors_explicit_key_and_model_without_autodetection(self):
        self.cfg = dict(ai_backend="codex", codex_provider="xingchi", codex_api_key="picked",
                        codex_api_keys=["first", "picked"], codex_preferred_model="chosen",
                        codex_key_models={"picked": "stale-model"})
        with patch.object(self.client, "_detect_codex_model_for_key") as detect, \
                patch.object(self.client, "_call_xingchi_responses_http", return_value="ok") as http:
            self.job()
            self.assertEqual(self.post.call_args.kwargs["json"]["model"], "chosen")
            self.assertEqual(self.keys(), ["Bearer picked"])
            self.ask()
            self.ask()
            self.assertEqual([c.kwargs["api_key"] for c in http.call_args_list], ["picked"] * 2)
            self.assertEqual(http.call_args.kwargs["model_name"], "chosen")
            http.side_effect = RuntimeError("404 model not supported")
            self.assertEqual(self.ask(), "AGY")
            detect.assert_not_called()
