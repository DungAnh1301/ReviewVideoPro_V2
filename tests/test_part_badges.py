"""Part label regressions with real PNG drawing and mocked video encoding."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

from core import v2_frame_sub_renderer as renderer


class PartBadgeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = dict(
            canvas_width=720, canvas_height=1280, bg_mode="black",
            color_enabled=False, sub_enabled=False, show_part_header=True,
            show_part_badge=True, part_badge_fmt="#",
            part_header_style="white_pill", part_header_font_size=48,
            part_layout_mode="combined",
        )

    def test_formats_keep_the_requested_prefix_and_replace_existing_number(self):
        for fmt, expected in (
            ("#", ("#1", "#2")),
            ("#1", ("#1", "#2")),
            ("Part", ("Part 1", "Part 2")),
            ("part", ("part1", "part2")),
        ):
            with self.subTest(fmt=fmt):
                self.assertEqual(
                    tuple(renderer.format_part_badge(fmt, index) for index in (1, 2)),
                    expected,
                )

    def test_combined_png_draws_hash_part_after_removing_real_hashtags(self):
        outputs = []
        real_text = ImageDraw.ImageDraw.text
        for index in (1, 2):
            drawn = []

            def record_text(draw, position, text, *args, **kwargs):
                drawn.append(str(text))
                return real_text(draw, position, text, *args, **kwargs)

            path = self.root / f"combined_{index}.png"
            with patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=record_text):
                result = renderer.render_title_overlay_png(
                    "A short story #source #fyp", self.config, path,
                    combined_part_label=f"#{index}",
                )
            self.assertEqual(result, str(path))
            rendered_text = " ".join(drawn)
            self.assertIn(f"#{index}", rendered_text)
            self.assertIn("A short story", rendered_text)
            self.assertNotIn("#source", rendered_text)
            self.assertNotIn("#fyp", rendered_text)
            with Image.open(path) as image:
                self.assertIsNotNone(image.getchannel("A").getbbox())
                outputs.append(image.copy())
        self.assertIsNotNone(
            ImageChops.difference(outputs[0], outputs[1]).convert("RGB").getbbox()
        )

    def test_combined_label_respects_the_badge_switch(self):
        real_text = ImageDraw.ImageDraw.text
        drawn = []

        def record_text(draw, position, text, *args, **kwargs):
            drawn.append(str(text))
            return real_text(draw, position, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", autospec=True, side_effect=record_text):
            renderer.render_title_overlay_png(
                "A short story #fyp", dict(self.config, show_part_badge=False),
                self.root / "disabled.png", combined_part_label="#1",
            )
        self.assertNotIn("#1", " ".join(drawn))
        self.assertNotIn("#fyp", " ".join(drawn))

    def mock_render_environment(self, stack, duration=160):
        stack.enter_context(patch.object(renderer, "_probe_video_info", return_value=(640, 360, duration)))
        stack.enter_context(patch.object(renderer, "_gpu_encoder_args", return_value=("test", [])))
        stack.enter_context(patch.object(renderer, "_libx265_args", return_value=[]))
        stack.enter_context(patch.object(renderer, "analysis_enabled", return_value=False))
        stack.enter_context(patch.object(renderer, "build_karaoke_ass", return_value=""))
        stack.enter_context(patch.object(renderer.color_grading, "has_active_grading", return_value=False))
        stack.enter_context(patch.object(renderer.capcut_lut_filters, "filter_sharpen_amount", return_value=0))
        stack.enter_context(patch.object(renderer.subprocess, "run", side_effect=AssertionError("No external process in this test")))

        def fake_encode(command, *_args, **_kwargs):
            Path(command[-1]).write_bytes(b"mock video output" * 1000)

        encode = stack.enter_context(patch.object(renderer, "_run_ffmpeg_with_fallback", side_effect=fake_encode))
        overlay = stack.enter_context(patch.object(renderer, "render_title_overlay_png", wraps=renderer.render_title_overlay_png))
        return encode, overlay

    def test_two_part_pipeline_passes_distinct_labels_for_both_layouts(self):
        source = self.root / "source.mp4"
        source.touch()
        for layout in ("combined", "separate"):
            with self.subTest(layout=layout), ExitStack() as stack:
                encode, overlay = self.mock_render_environment(stack)
                result = renderer.render_v2_final_parts(
                    source, self.root / layout, dict(self.config, part_layout_mode=layout),
                    title_text="A short story #fyp", hashtags_text="#upload",
                    custom_ranges=[(0, 80), (80, 160)], split_parts=2,
                )
                self.assertEqual(len(result["parts"]), 2)
                self.assertEqual(encode.call_count, 2)
                self.assertEqual(overlay.call_count, 2)
                label_key = "combined_part_label" if layout == "combined" else "part_label"
                self.assertEqual(
                    [entry.kwargs[label_key] for entry in overlay.call_args_list],
                    ["#1", "#2"],
                )
                for index, entry in enumerate(overlay.call_args_list, 1):
                    self.assertEqual(entry.args[0], "A short story #fyp")
                    png = Path(entry.args[2])
                    self.assertEqual(png.name, f"v2_title_p{index}.png")
                    self.assertTrue(png.is_file())
                    self.assertIn(str(png), encode.call_args_list[index - 1].args[0])

    def test_source_title_survives_render_with_its_own_part_and_tags(self):
        source = self.root / "source.mp4"
        source.touch()
        title = "Part 2：#1  #abc à Paris？ #source"
        for layout, badge in (("combined", True), ("separate", True), ("separate", False)):
            with self.subTest(layout=layout, badge=badge), ExitStack() as stack:
                self.mock_render_environment(stack)
                draw = stack.enter_context(patch.object(ImageDraw.ImageDraw, "text", autospec=True))
                result = renderer.render_v2_final_parts(
                    source, self.root / f"{layout}_{badge}",
                    dict(self.config, part_layout_mode=layout, show_part_badge=badge, part_header_font_size=24),
                    title_text=title, hashtags_text="#upload", custom_ranges=[(0, 80), (80, 160)],
                )
                drawn = " ".join(str(call.args[2]) for call in draw.call_args_list)
                self.assertIn(title, drawn)
                self.assertNotIn("#upload", drawn)
                if badge:
                    self.assertIn("#2", drawn)
                else:
                    self.assertNotIn("#2", drawn)
                manifest = json.loads(Path(result["manifest_file"]).read_text(encoding="utf-8"))
                self.assertEqual(manifest["title"], title)
                self.assertEqual(manifest["caption"], title + " #upload")
                for index, part in enumerate(result["parts"], 1):
                    self.assertIn("Part 2：#1 #abc à Paris？ #source", Path(part).stem)
                    self.assertTrue(Path(part).stem.endswith(f" - Part {index} #upload"))

    def test_long_unbroken_title_fits_inside_the_card(self):
        title = "W" * 99 + "!"
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as draw:
            renderer.render_title_overlay_png(
                title, self.config, self.root / "long.png", source_title=True,
            )
        self.assertEqual("".join(call.args[2] for call in draw.call_args_list), title)
        for call in draw.call_args_list:
            self.assertLessEqual(call.kwargs["font"].getlength(call.args[2]), 720 * 0.845)

    def test_action_resume_uses_the_next_number_for_combined_label(self):
        source = self.root / "source.mp4"
        source.touch()
        manifest = {"total_parts": 2, "parts": ["previous_part.mp4"]}
        with ExitStack() as stack:
            encode, overlay = self.mock_render_environment(stack, duration=101)
            stack.enter_context(patch("core.action_story_output.verify_action_mp4", return_value={"duration_sec": 101}))
            store = stack.enter_context(patch("core.action_story_output.store_action_part"))
            result = renderer.render_v2_final_parts(
                source, self.root / "resume", self.config, title_text="A short story",
                action_manifest=manifest, action_expected_sec=101,
            )
        overlay.assert_called_once()
        self.assertEqual(overlay.call_args.kwargs["combined_part_label"], "#2")
        self.assertEqual(encode.call_args.kwargs["label"], "v2_render_p2")
        self.assertEqual(store.call_args.args[2], 2)
        self.assertEqual(len(result["parts"]), 1)


if __name__ == "__main__":
    unittest.main()
