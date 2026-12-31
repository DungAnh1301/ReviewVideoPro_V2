"""Exercise real review prompts without a provider, media files or production state."""

import tempfile
import unittest
from unittest.mock import Mock

from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI


def script(opening, lines):
    return {"beats": [
        {"beat_id": i, "shot_ids": [shot], "narration": line, "visual_focus": "A rider crosses a bridge."}
        for i, (shot, line) in enumerate(zip((opening, "S001", "S003"), lines), 1)
    ]}


class ReviewPromptTests(unittest.TestCase):
    def run_review(self, llm, **options):
        shots = [dict(shot_id=f"S00{i+1}", start=40 * i, end=40 * (i + 1), usable=True) for i in range(3)]
        groups = [dict(group_id=i, shot_ids=[s["shot_id"]]) for i, s in enumerate(shots, 1)]
        source = dict(duration_sec=120, shot_groups=groups, source_title="Le pont des Arts !",
                      content_profile={"best_hook_shot_ids": ["S002"]})
        with tempfile.TemporaryDirectory() as folder:
            result = AdaptiveStorytellerAI(llm).create_editorial_and_script(
                folder, source, dict(shots=shots, duration_sec=120), hook_mode="off", **options)
        return result["script"], [call.args for call in llm.ask_json.call_args_list]

    def test_default_english_review_retries_wrong_opening_and_reviews_the_repaired_script(self):
        llm = Mock(backend="fake")
        lines = ["Will she make the turn?", "The path narrows.", "She crosses the bridge."]
        fixed = dict(script("S002", lines), title="An invented title", hashtags=["#wrong"])
        llm.ask_json.side_effect = [dict(hook_shot_ids=["S002"]), script("S001", lines), fixed,
                                    dict(beats=fixed["beats"], critic_notes="Matches the footage.")]
        result, prompts = self.run_review(llm, variant_history=[dict(title="Last title", angle="An earlier angle")])
        outline, first, retry, critique = prompts
        for system, user in prompts:
            self.assertIn("Target language en", user)
            self.assertNotRegex(system + user, r"[ĐđĂăƠơƯưẠ-ỹ]")
            self.assertNotRegex(system + user, r"\b(?:title|video_title_ideas|hashtags)\b")
        self.assertIn("editorial notes", outline[0])
        self.assertIn("spoken English", first[0])
        self.assertNotIn("violated HookLock", first[1])
        self.assertIn("violated HookLock", retry[1])
        self.assertIn("S002", retry[1])
        self.assertIn("critic_notes in English", critique[0])
        self.assertEqual(result["beats"][0]["shot_ids"], ["S002"])
        self.assertEqual(result["critic_notes"], "Matches the footage.")
        self.assertEqual(result["title"], "Le pont des Arts !")
        self.assertNotIn("hashtags", result)

    def test_localized_speech_with_english_instructions_in_compact_review_and_shortening(self):
        llm = Mock(backend="codex")
        lines = ["Cô ấy có qua được không?", "Đường hẹp dần.", "Cô ấy đã qua cầu."]
        patch = dict(beat_id=2, narration="Lối đi hẹp dần.")
        llm.ask_json.side_effect = [dict(hook_shot_ids=["S002"]), script("S002", lines),
                                    dict(patches=[patch], drop_beat_ids=[]), dict(rewrites=[patch])]
        result, prompts = self.run_review(llm, language="vi-VN", max_quality_ai=True)
        outline, writer, critic = prompts
        for system, user in prompts:
            self.assertIn("Target language vi-VN", user)
            # The draft itself stays in Vietnamese, including quoted lines sent to the critic.
            for line in lines:
                user = user.replace(line, "")
            self.assertNotRegex(system + user, r"[ĐđĂăƠơƯưẠ-ỹ]")
        self.assertIn("in English", outline[0])
        self.assertIn("conversational Vietnamese", writer[0])
        self.assertIn("reasons in English", critic[0])
        self.assertIn(lines[1], critic[1])
        self.assertEqual(result["beats"][1]["narration"], patch["narration"])
        shortened = AdaptiveStorytellerAI(llm).tighten_overlong_beats(
            ".", [dict(beat_id=2, narration=lines[1], max_words=5)], language="vi-VN")
        system, user = llm.ask_json.call_args.args
        self.assertIn("max_words", system)
        self.assertIn("Target language vi-VN", user)
        self.assertEqual(shortened, {2: patch["narration"]})
