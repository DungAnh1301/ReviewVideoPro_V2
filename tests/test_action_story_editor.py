import copy
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from review_engine import beat_locked_editor as editor
from review_engine.beat_locked_editor import ActionStoryTimelineError, plan_action_story_timeline


def shot(sid, start, end, boundary="hard_cut", **kwargs):
    return dict(shot_id=sid, start=start, end=end, boundary_type=boundary, usable=True, **kwargs)


def anchor(sid, source, audio=None):
    return dict(shot_id=sid, source_sec=source, audio_sec=audio, keyword="vượt")


def beat(seconds, ids, *anchors, role="setup", **kwargs):
    return dict(role=role, shot_ids=ids, action_anchors=list(anchors), narration="Xe đỏ vượt lên.",
                audio_duration_sec=seconds, **kwargs)


def solve(beats, shots, speed=1.0, used=None):
    return plan_action_story_timeline(beats, {"source_video": "race.mp4", "shots": shots},
                                      final_speed=speed, used_intervals=used)


class TestActionStoryTimeline(unittest.TestCase):
    def test_before_tts_only_short_required_angles_fail_at_playback_speed(self):
        catalog = {"shots": [shot("S230", 809.309, 810.677), shot("S231", 810.677, 812.546),
                             shot("threshold", 817, 818.200), shot("short", 820, 821.188)]}
        beats = [dict(beat_id=14, shot_ids=["S230", "S231"], action_anchors=[anchor("S230", 809.719)]),
                 dict(beat_id=15, shot_ids=["S230", "S231"], action_anchors=[anchor("S231", 811)]),
                 dict(beat_id=16, shot_ids=["threshold"], action_anchors=[anchor("threshold", 818)]),
                 dict(beat_id=17, shot_ids=["short"], action_anchors=[anchor("short", 820.5)])]
        self.assertEqual(editor.story_anchor_issues(beats, catalog, 1.0), {})
        issues = editor.story_anchor_issues(beats, catalog, 1.2)
        self.assertEqual(list(issues), [17])
        for token in ("short", "0.990s", "1.20×", "1.00s", "đổi mốc"):
            self.assertIn(token, issues[17])
        plan = solve([beat(1.368, ["S230"], anchor("S230", 809.719, .41))], catalog['shots'], 1.2)
        self.assertEqual(plan[0]['planned_shots'][0]['final_duration_sec'], 1.14)
        with self.assertRaises(ActionStoryTimelineError):
            solve([beat(1.188, ["short"], anchor("short", 820.5, .5))], catalog['shots'], 1.2)

    def test_before_tts_only_approved_unbroken_footage_can_extend_an_anchor(self):
        catalog = {"shots": [shot("A", 10, 14), shot("B", 14, 15, "artificial_split")]}
        beats = [beat(4, ["A", "B"], anchor("B", 14.2))]
        self.assertEqual(editor.story_anchor_issues(beats, catalog, 1.2), {})
        self.assertIn(1, editor.story_anchor_issues(beats, catalog, 1.2, used=[(13, 14)]))
        self.assertIn(1, editor.story_anchor_issues([beat(4, ["B"], anchor("B", 14.2))], catalog, 1.2))
        catalog["shots"][1]["boundary_type"] = "hard_cut"
        self.assertIn(1, editor.story_anchor_issues(beats, catalog, 1.2))

    def test_before_tts_peak_can_move_to_another_clean_window_in_the_same_shot(self):
        catalog = {"shots": [shot("A", 0, 5, black_dip_intervals=[[.9, 2.1]])]}
        beats = [beat(2, ["A"], anchor("A", .7))]
        self.assertEqual(editor.story_anchor_issues(beats, catalog, 1.0), {})
        self.assertIn(1, editor.story_anchor_issues(beats, catalog, 1.0, used=[(3, 5)]))
        self.assertIn(1, editor.story_anchor_issues(beats, catalog, 1.0, verified=True))
        beats[0]['action_anchors'][0]['source_sec'] = 3.5
        self.assertEqual(editor.story_anchor_issues(beats, catalog, 1.0, verified=True), {})

    def test_opening_and_reverse_order_follow_measured_voice_once(self):
        for speed in (0.75, 1.0, 1.2, 1.5, 2.0):
            with self.subTest(speed=speed):
                beats = [beat(4 * speed, ["B"], anchor("B", 22.4, 2.4), role="hook", beat_index=19),
                         beat(5 * speed, ["A"], anchor("A", 2.4, 2.4), beat_index=19)]
                catalog = [shot("A", 0, 14), shot("B", 20, 30)]
                used = [(14, 18)]
                original = copy.deepcopy((beats, catalog, used))
                plan = solve(beats, catalog, speed, used)
                self.assertEqual((beats, catalog, used), original)
                self.assertEqual([b["beat_index"] for b in plan], [1, 2])
                self.assertAlmostEqual(plan[-1]["timeline_end"], 9 * speed)
                self.assertEqual(plan[1]["timeline_start"], plan[0]["timeline_end"])
                self.assertEqual([b["planned_shots"][0]["src_start"] for b in plan], [20, 0])
                for b, length in zip(plan, (4, 5)):
                    self.assertEqual(len(b["planned_shots"]), 1)
                    s = b["planned_shots"][0]
                    self.assertEqual((s["source_video"], s["mirror"], s["speed"], s["zoom"]),
                                     ("race.mp4", False, 1.0, 1.0))
                    self.assertEqual(s["final_duration_sec"], length)
                    self.assertAlmostEqual(s["src_end"] - s["src_start"], length * speed)

    def test_single_take_multiple_words_even_across_thumbnail_splits(self):
        shots = [shot("A", 10, 13), shot("B", 13, 16, "artificial_split")]
        plan = solve([beat(5, ["A", "B"], anchor("A", 12.4, 2.4), anchor("B", 14.4, 4.4))], shots)
        self.assertEqual(len(plan[0]["planned_shots"]), 1)
        s = plan[0]["planned_shots"][0]
        self.assertEqual(s["covered_shot_ids"], ["A", "B"])
        self.assertEqual((s["src_start"], s["src_end"]), (10, 15))

    def test_untimed_action_remains_visible_instead_of_landing_on_last_frame(self):
        plan = solve([beat(4, ["A"], anchor("A", 8))], [shot("A", 0, 12)])
        s = plan[0]["planned_shots"][0]
        self.assertEqual((s["src_start"], s["src_end"]), (6, 10))

    def test_real_cut_in_wider_entry_counts_even_when_approved_entry_is_continuous(self):
        cuts = [shot(str(i), i, i + 1) for i in range(6)]
        shots = [shot("all", 0, 6)] + cuts
        fast = solve([beat(6, ["all"])], shots)[0]["planned_shots"]
        self.assertEqual([(s["src_start"], s["src_end"]) for s in fast], [(i, i + 1) for i in range(6)])
        plan = solve([beat(6, ["all", "other"])], shots + [shot("other", 20, 27)])
        self.assertEqual(plan[0]["planned_shots"][0]["shot_id"], "other")

    def test_anchors_in_one_sentence_can_switch_to_an_earlier_source_scene(self):
        beats = [beat(9.6, ["B", "A"], anchor("B", 22.4, 2.4), anchor("A", 3.4, 7.2))]
        shots = [shot("A", 0, 8), shot("B", 20, 27)]
        s1, s2 = solve(beats, shots, speed=1.2)[0]["planned_shots"]
        self.assertEqual([s1["shot_id"], s2["shot_id"]], ["B", "A"])
        self.assertAlmostEqual(22.4 - s1["src_start"], 2.4)
        self.assertAlmostEqual(s1["out_duration"] + 3.4 - s2["src_start"], 7.2)

    def test_missing_and_invalid_anchor_never_fall_back_to_unrelated_footage(self):
        shots = [shot("A", 0, 5), shot("B", 5, 50), shot("C", 52, 58)]
        shots[-1]["usable"] = False
        for b in (beat(6, ["A"]), beat(4, ["not-a-shot"]), beat(4, ["C"]),
                  beat(4, ["A"], anchor("B", 12, 1)), beat(4, ["A"], anchor("A", 5)),
                  beat(4, ["A"], anchor("A", 1, 3.9)), beat(4, ["A"], anchor("A", 1, 4))):
            with self.subTest(beat=b):
                with self.assertRaises(ActionStoryTimelineError) as exc:
                    solve([{**b, "beat_id": 17}], shots)
                self.assertEqual((exc.exception.beat_id, exc.exception.beat_index), (17, 1))
                self.assertTrue(exc.exception.reason)

    def test_excludes_used_intervals_other_ids_trims_and_black_dips(self):
        shots = [shot("A", 0, 16, clean_start=1, clean_end=15, black_dip_intervals=[[6, 7]]),
                 shot("alias", 0, 16)]
        used = [(1, 2)]
        plan = solve([beat(3, ["A"]), beat(4, ["alias"], anchor("alias", 9))], shots, used=used)
        first, second = [b["planned_shots"][0] for b in plan]
        self.assertEqual((first["src_start"], first["src_end"]), (2, 5))
        self.assertGreater(second["src_start"], 7)
        self.assertLessEqual(second["src_end"], 15)
        for t in (0.5, 1.5, 6.5, 15.5):
            with self.assertRaises(ActionStoryTimelineError):
                solve([beat(3, ["A"], anchor("A", t))], shots, used=used)
        with self.assertRaises(ActionStoryTimelineError):
            solve([beat(3, ["A"], anchor("A", 4)), beat(3, ["alias"], anchor("alias", 4))], shots)

    def test_three_short_cuts_from_hook_to_body_are_allowed_when_necessary(self):
        shots = [shot("A", 0, 3), shot("B", 4, 7), shot("C", 8, 11)]
        beats = [beat(6, ["A", "B"], role="hook"), beat(3, ["C"])]
        fast = solve(beats, shots, speed=1.5)
        self.assertEqual([s['final_duration_sec'] for b in fast for s in b['planned_shots']], [2, 2, 2])
        self.assertEqual([b['relaxed_pacing'] for b in fast], [False, True])
        self.assertFalse(any(b['relaxed_pacing'] for b in solve(beats, shots, speed=1.2)))

    def test_rebalance_previous_beat_when_two_short_angles_are_required(self):
        shots = [shot("A", 119.286, 125.459), shot("B", 125.459, 128.428),
                 shot("C", 128.428, 133.634), shot("D", 150.417, 152.152), shot("E", 152.152, 155.656)]
        setup = beat(10.493, ["A", "B", "C"])
        action = beat(3.564, ["D", "E"], anchor("E", 155.145, 3.081))
        first, second = solve([setup, action], shots, speed=1.2)
        self.assertGreaterEqual(first["planned_shots"][-1]["final_duration_sec"], 2.5)
        self.assertAlmostEqual(first["timeline_end"], 10.493)
        self.assertAlmostEqual(second["timeline_end"], 14.057)
        a, b = second["planned_shots"]
        self.assertEqual([a["shot_id"], b["shot_id"]], ["D", "E"])
        self.assertAlmostEqual(a["out_duration"] + 155.145 - b["src_start"], 3.081, delta=0.30 * 1.2)
        self.assertGreaterEqual(min(a["final_duration_sec"], b["final_duration_sec"]), 1.2)

    def test_new_sentence_on_same_take_is_not_a_third_short_cut(self):
        shots = [shot("A", 0, 2), shot("B", 3, 5), shot("C", 5, 7, "artificial_split")]
        beats = [beat(4, ["A", "B"], role="hook"), beat(2, ["C"])]
        plan = solve(beats, shots)
        self.assertTrue(plan[1]["planned_shots"][0]["continues_previous"])
        shots[-1]["boundary_type"] = "hard_cut"
        self.assertFalse(solve(beats, shots)[1]["planned_shots"][0]["continues_previous"])

    def test_short_setup_cannot_be_relocated_to_after_its_payoff(self):
        shots = [shot("A", 3, 5), shot("B", 6, 11)]
        plan = solve([beat(7, ["A", "B"])], shots)
        self.assertEqual([s["shot_id"] for s in plan[0]["planned_shots"]], ["A", "B"])

    def test_hook_time_limits_include_endpoints_and_use_final_speed(self):
        for seconds in (3.6, 6.0):
            solve([beat(seconds, ["A"], role="hook")], [shot("A", 0, 10)], speed=1.2)
        for seconds in (3.599, 6.001):
            with self.assertRaises(ActionStoryTimelineError):
                solve([beat(seconds, ["A"], role="hook")], [shot("A", 0, 10)], speed=1.2)

    def test_short_visual_or_changed_audio_is_reported_before_mux(self):
        b = beat(4, ["S"], beat_index=4, audio_path="v.wav")
        for durations in ((4, 3.8), (4.5, 4), (0, 4)):
            with patch.object(editor, "probe_audio_duration", side_effect=durations):
                with self.assertRaises(ActionStoryTimelineError) as exc:
                    editor._check_story_coverage(b, "v.mp4", 30)
                self.assertEqual(exc.exception.beat_index, 4)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe") and importlib.util.find_spec("PySide6"),
                         "Needs the app runtime and FFmpeg")
    def test_real_ffmpeg_render_uses_exact_plan_and_unbroken_audio(self):
        with tempfile.TemporaryDirectory(prefix="action story '") as root:
            job = Path(root)
            src = job / "src.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "testsrc2=d=16:size=320x320:rate=30", "-c:v", "libx264", "-preset", "ultrafast", str(src)],
                           check=True)
            beats = [beat(4.8, ["B"], role="hook", original_insert={"enabled": True, "start": 1, "end": 4}),
                     beat(9.6, ["A", "C"])]
            for index, b in enumerate(beats):
                audio = job / f"voice{index}.wav"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                                f"sine=frequency=440:duration={b['audio_duration_sec']}:sample_rate=48000", str(audio)],
                               check=True)
                b["audio_path"] = str(audio)
            catalog = {"shots": [shot("A", 0, 5), shot("C", 5, 10), shot("B", 10, 15)]}
            plan = plan_action_story_timeline(beats, catalog, final_speed=1.2)
            with patch.object(editor.hardware_manager, "get_hardware_profile", return_value={"encoder": "libx264"}):
                instance = editor.BeatLockedEditor({"audio": {"bgm_enabled": False}, "subtitles": {"burn_in": False}},
                                                   random_mirror=True)
            with patch.object(instance, "plan_timeline_from_catalog", side_effect=AssertionError("wrong solver")):
                result = instance.render(str(src), "", beats, 16, job, job / "out.mp4", shot_catalog=catalog,
                                         cold_open_hook={"enabled": True, "start": 1, "end": 4},
                                         keep_original_audio=True, ambient_bed=True, final_speed=1.2,
                                         action_story_plan=plan)
            self.assertEqual([s["playback_speed"] for s in result["segment_manifest"]], [1.2, 1.2])
            self.assertAlmostEqual(result["qa_report"]["audio_dur"], 12, delta=0.08)
            self.assertAlmostEqual(result["qa_report"]["video_dur"], 12, delta=0.08)
            self.assertIn("00:00:04,000 --> 00:00:12,000", Path(result["srt_path"]).read_text(encoding="utf-8"))
            self.assertEqual(json.loads((job / "beat_edit_plan.json").read_text(encoding="utf-8-sig")), plan)
