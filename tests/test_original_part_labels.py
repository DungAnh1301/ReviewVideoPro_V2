"""Check the split plan and exported CapCut text materials entirely offline."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from review_engine import capcut_draft_exporter as exporter
from review_engine.part_splitter import plan_capcut_part_markers


class OriginalPartLabelsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"placeholder")
        self.title = "Où  va le train？ (v2)"
        self.enterContext(patch.object(exporter, "_probe_video_display_size", return_value=(1920, 1080)))
        self.enterContext(patch.object(exporter, "_probe_video_stream_duration", return_value=300.0))

    def segments(self, *seconds):
        return [dict(video_path=str(self.video), duration_sec=duration) for duration in seconds]

    def draft_labels(self, segments, markers, **kwargs):
        directory = exporter.export_to_capcut_draft(
            "Projet (v5)", self.root / "drafts", segment_manifest=segments, part_markers=markers, **kwargs
        )
        data = json.loads((directory / "draft_content.json").read_text(encoding="utf-8"))
        texts = {m["id"]: json.loads(m["content"])["text"] for m in data["materials"]["texts"]}
        return [texts[s["material_id"]] for track in data["tracks"] if track["type"] == "text" and track["flag"] == 0
                for s in track["segments"]]

    def test_ai_controls_cuts_and_summaries_but_cannot_replace_titles(self):
        segments = self.segments(90, 90, 90)
        llm = Mock()
        llm.ask_json.return_value = {"parts": [
            dict(start_block_idx=0, hook_question="Invented?", hook_opening="Départ", main_content="Le voyage"),
            dict(start_block_idx=2, title="Invented", label="Invented", main_content="Arrivée"),
        ]}
        markers = plan_capcut_part_markers(llm, self.root, segments, 2, video_title=self.title)
        expected = [f"{self.title} - Part 1", f"{self.title} - Part 2"]
        self.assertEqual([m["label"] for m in markers], expected)
        self.assertEqual([(m["start"], m["end"]) for m in markers], [(0, 180), (180, 270)])
        self.assertNotIn("hook_question", "".join(llm.ask_json.call_args.args))
        plan = (self.root / "part_plan.txt").read_text(encoding="utf-8")
        for text in [*expected, "Départ", "Le voyage", "Arrivée"]:
            self.assertIn(text, plan)
        self.assertNotIn("Invented", plan)
        markers[0]["label"] = "Old AI question?"
        self.assertEqual(self.draft_labels(segments, markers, video_title=self.title), expected)

    def test_balanced_and_single_clip_fallbacks_have_identical_titles(self):
        for segments in (self.segments(150), self.segments(75, 75)):
            markers = plan_capcut_part_markers(None, self.root, segments, 3, video_title=self.title)
            expected = [f"{self.title} - Part 1", f"{self.title} - Part 2"]
            self.assertEqual([m["label"] for m in markers], expected)
            self.assertEqual(self.draft_labels(segments, markers, video_title=self.title), expected)

    def test_short_and_unsplit_drafts_keep_one_original_title(self):
        segments = self.segments(30, 30)
        for requested in (1, 2):
            markers = plan_capcut_part_markers(None, self.root, segments, requested, video_title=self.title)
            self.assertEqual(markers, [])
            self.assertEqual(self.draft_labels(segments, markers, video_title=self.title), [self.title])
        self.assertEqual(self.draft_labels(segments, []), ["Projet"])

    def test_missing_title_never_introduces_a_question_or_project_name(self):
        segments = self.segments(80, 80)
        markers = plan_capcut_part_markers(None, self.root, segments, 2)
        self.assertEqual([m["label"] for m in markers], ["Part 1", "Part 2"])
        self.assertEqual(self.draft_labels(segments, markers, video_title=""), ["Part 1", "Part 2"])
        self.assertEqual(self.draft_labels(segments, [], video_title=""), [])
