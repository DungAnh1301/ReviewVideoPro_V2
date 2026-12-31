"""Fast Chop must never start caption work, including while encoding the previous part."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core import capcut_caption_scene, v2_frame_sub_renderer as renderer
from review_engine.review_features import CURRENT_MODE


class FastChopOverlapTests(unittest.TestCase):
    ranges = [(4.5, 101.25), (101.25, 203.75), (203.75, 310.0)]
    speed = 1.25

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / 'source.mp4'
        self.source.touch()
        self.cues = [dict(start=a, end=a + 2.0, text=f'Line {i}')
                     for i, (a, _) in enumerate(self.ranges, 1)]
        self.probe = self.enterContext(patch.object(renderer, '_probe_video_info', return_value=(1920, 1080, 315)))
        self.encoder = self.enterContext(patch.object(renderer, '_gpu_encoder_args', return_value=('mock', ['-c:v', 'hevc_nvenc'])))
        self.enterContext(patch.object(renderer, '_libx265_args', return_value=['-c:v', 'libx265']))
        self.title = self.enterContext(patch.object(renderer, 'render_title_overlay_png', return_value=''))
        self.ass = self.enterContext(patch.object(renderer, 'build_karaoke_ass', return_value=''))
        self.scene = self.enterContext(patch.object(capcut_caption_scene, 'render_overlay', return_value=('', 0)))
        self.parse = self.enterContext(patch.object(renderer, '_parse_srt_to_cues', return_value=self.cues))
        self.grading = self.enterContext(patch.object(renderer.color_grading, 'has_active_grading', return_value=False))
        self.enterContext(patch.object(renderer.capcut_lut_filters, 'filter_sharpen_amount', return_value=0))
        self.enterContext(patch.object(renderer.subprocess, 'Popen', side_effect=AssertionError('No subprocess')))
        self.ready = []
        self.commands = []
        self.cfg = dict(bg_mode='black', color_enabled=False, sub_enabled=True)

    def render(self, *, mode='fast_chop', count=3, with_cues=True, scene=True, fail_at=None, assets=None):
        out = self.root / 'output'
        manifest = out / 'manifest.json'
        cfg = self.cfg
        stale_srt = self.root / 'source.srt'
        stale_srt.write_text('Old subtitle', encoding='utf-8')

        def encode(gpu, cpu, *, label):
            self.commands.append(gpu)
            index = len(self.ready) + 1
            self.assertEqual(label, f'v2_render_p{index}')
            if fail_at == index:
                raise RuntimeError('Mock encoder failure')
            if mode == 'fast_chop':
                for command in (gpu, cpu):
                    graph = command[command.index('-filter_complex') + 1]
                    self.assertNotIn('ass=', graph)
                    self.assertNotIn('[vscene]', graph)
                    self.assertFalse(any(arg.endswith('.mov') for arg in command))
            Path(gpu[-1]).write_bytes(b'v' * 10_001)

        def callback(index, total, path):
            self.ready.append((index, total, path))
            if index == 1:
                saved = json.loads(manifest.read_text(encoding='utf-8'))
                saved['uploaded_parts'] = [1]
                manifest.write_text(json.dumps(saved), encoding='utf-8')

        token = CURRENT_MODE.set(mode)
        try:
            with (patch.object(renderer.capcut_text_styles, 'scene_style', return_value={'id': 'mock'} if scene else None),
                  patch.object(renderer, '_run_ffmpeg_with_fallback', side_effect=encode)):
                result = renderer.render_v2_final_parts(
                    self.source, out, cfg, word_cues=self.cues if with_cues else None, srt_path=stale_srt,
                    title_text='Offline', hashtags_text='#voyage', custom_ranges=self.ranges[:count],
                    speed=self.speed, on_part_ready=callback, prepared_assets=assets,
                )
        finally:
            CURRENT_MODE.reset(token)
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        self.assertEqual(saved['uploaded_parts'], [1])
        self.assertEqual(saved['caption'], 'Offline #voyage')
        self.assertEqual(len(result['parts']), count)
        self.assertEqual(self.ready, [(i, count, path) for i, path in enumerate(result['parts'], 1)])
        self.assertTrue(cfg['sub_enabled'])

    def test_prepared_background_lut_and_numbered_titles_are_used_by_ffmpeg_once(self):
        def export(cfg, path, **kwargs):
            path.touch()
            return str(path)

        self.cfg.update(bg_mode='style', color_enabled=True, part_layout_mode='separate')
        self.grading.return_value = True
        self.title.side_effect = lambda title, cfg, path, **kwargs: export(cfg, path)
        with (patch.object(renderer.color_grading, 'export_3d_lut_cube', side_effect=export) as lut,
              patch.object(renderer.canvas_backgrounds, 'export_canvas_bg_png', side_effect=export) as background):
            assets = renderer.prepare_frame_assets(self.cfg, self.root / 'prepare')
            self.title.assert_not_called()
            assets.prepare_title('Offline', 3)
            self.assertEqual(self.title.call_count, 3)
            self.render(assets=assets)
        lut.assert_called_once()
        background.assert_called_once()
        self.assertEqual(self.title.call_count, 3)
        for index, command in enumerate(self.commands, start=1):
            self.assertIn(assets.bg_png, command)
            self.assertIn(renderer._ff_escape(assets.lut_path), command[command.index('-filter_complex') + 1])
            self.assertIn(str(assets.tmp_dir / f'v2_title_p{index}.png'), command)
            self.assertEqual(self.title.call_args_list[index - 1].kwargs['part_label'], f'Part {index}')

    def test_recompute_when_short_video_collapses_to_one_part(self):
        assets = renderer.prepare_frame_assets(self.cfg, self.root / 'prepare')
        assets.prepare_title('Offline', 2)
        self.assertEqual(self.title.call_args.kwargs['combined_part_label'], 'Part 2')
        self.render(count=1, assets=assets)
        self.assertEqual(self.title.call_count, 3)
        self.assertEqual(self.title.call_args.kwargs['combined_part_label'], '')
        self.assertEqual(self.title.call_args.kwargs['part_label'], '')

    def test_corrected_metadata_replaces_shared_prepared_title(self):
        self.cfg.update(show_part_badge=False)
        assets = renderer.prepare_frame_assets(self.cfg, self.root / 'prepare')
        assets.prepare_title('Stale metadata', 3)
        self.title.assert_called_once()
        self.render(assets=assets)
        self.assertEqual(self.title.call_count, 2)
        self.assertEqual(self.title.call_args.args[0], 'Offline')

    def test_changed_settings_discard_assets_and_render_lazily(self):
        assets = renderer.prepare_frame_assets(self.cfg, self.root / 'prepare')
        assets.prepare_title('Offline', 3)
        self.title.reset_mock()
        self.cfg['part_badge_fmt'] = '#'
        with self.assertRaisesRegex(RuntimeError, 'Mock encoder failure'):
            self.render(assets=assets, fail_at=1)
        self.title.assert_called_once()
        self.assertEqual(self.title.call_args.kwargs['combined_part_label'], '#1')

    def test_old_cues_do_not_start_a_scene_or_prefetch_the_next_part(self):
        self.render()
        self.parse.assert_not_called()
        self.scene.assert_not_called()
        self.ass.assert_not_called()

    def test_single_part_ignores_stale_srt_and_karaoke_settings(self):
        self.render(count=1, with_cues=False, scene=False)
        self.parse.assert_not_called()
        self.scene.assert_not_called()
        self.ass.assert_not_called()

    def test_failed_encode_only_delivers_completed_parts(self):
        with self.assertRaisesRegex(RuntimeError, 'Mock encoder failure'):
            self.render(fail_at=2)
        self.assertEqual([item[:2] for item in self.ready], [(1, 3)])
        self.scene.assert_not_called()

    def test_cuda_publishes_verified_parts_in_order_and_recovers_from_decoder_failure(self):
        self.encoder.return_value = ('hevc_nvenc', ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p'])
        self.probe.side_effect = [(1920, 1080, 315), (1080, 1920, 77.4)]
        attempts = []

        def encode(cmd, timeout_sec):
            path = Path(cmd[-1])
            self.assertNotEqual(path.parent, self.root / 'output')
            self.assertEqual(len(self.ready), len(attempts))
            path.write_bytes(b'x' * 20_000)
            attempts.append(cmd)
            return (0, '') if len(attempts) == 1 else (1, 'NVDEC unavailable')

        with patch.object(renderer, '_exec_cancelable_ffmpeg', side_effect=encode):
            self.render()
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(self.commands), 2)
        self.assertTrue(all(not Path(cmd[-1]).exists() for cmd in attempts))
        self.assertEqual([Path(p).stat().st_size for _, _, p in self.ready], [20_000, 10_001, 10_001])
        first = attempts[0]
        self.assertEqual(first[first.index('-hwaccel') + 1], 'cuda')
        graph = first[first.index('-filter_complex') + 1]
        for effect in ('fps=30:start_time=0', 'scale_cuda=', 'overlay_cuda=', 'atempo=1.2500'):
            self.assertIn(effect, graph)
        for cmd in self.commands:
            self.assertNotIn('-hwaccel', cmd)
            self.assertIn('hevc_nvenc', cmd)
            self.assertEqual(cmd[cmd.index('-pix_fmt') + 1], 'yuv420p')

    def test_rounded_youtube_end_does_not_trigger_a_second_render(self):
        self.encoder.return_value = ('hevc_nvenc', ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p'])
        self.ranges = [(4.5, 102.0)]
        self.probe.side_effect = [(1920, 1080, 101.25), (1080, 1920, 77.4)]

        def encode(cmd, timeout_sec):
            self.assertEqual(cmd[cmd.index('-t') + 1], '96.750')
            Path(cmd[-1]).write_bytes(b'x' * 20_000)
            return 0, ''

        with patch.object(renderer, '_exec_cancelable_ffmpeg', side_effect=encode):
            self.render(count=1)
        self.assertEqual(self.commands, [])
        self.assertEqual(Path(self.ready[0][2]).stat().st_size, 20_000)

    def test_short_cuda_output_is_rejected_even_if_ffmpeg_reports_success(self):
        self.encoder.return_value = ('hevc_nvenc', ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p'])
        self.probe.side_effect = [(1920, 1080, 315), (1080, 1920, 2)]

        def incomplete(cmd, timeout_sec):
            Path(cmd[-1]).write_bytes(b'x' * 20_000)
            return 0, ''

        with patch.object(renderer, '_exec_cancelable_ffmpeg', side_effect=incomplete):
            self.render(count=1)
        self.assertTrue(self.probe.call_args.kwargs['video_only'])
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(Path(self.ready[0][2]).stat().st_size, 10_001)

    def test_cuda_stop_does_not_fall_back_or_publish_a_partial_file(self):
        self.encoder.return_value = ('hevc_nvenc', ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p'])
        with patch.object(renderer, '_exec_cancelable_ffmpeg', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.render()
        self.assertEqual(self.commands, [])
        self.assertEqual(self.ready, [])
        self.assertEqual(list((self.root / 'output').rglob('*.mp4')), [])

    def test_crop_keeps_source_geometry_on_the_regular_path(self):
        self.encoder.return_value = ('hevc_nvenc', ['-c:v', 'hevc_nvenc', '-pix_fmt', 'yuv420p'])
        self.cfg['crop_left_pct'] = 10
        self.render(count=1)
        cmd = self.commands[0]
        self.assertNotIn('-hwaccel', cmd)
        self.assertIn('crop=1728:1080:192:0', cmd[cmd.index('-filter_complex') + 1])
        self.ass.assert_not_called()

    def test_condense_still_renders_each_scene(self):
        self.render(mode='condense')
        self.assertEqual(self.scene.call_count, 3)
        self.ass.assert_not_called()

    def test_review_still_reads_subtitles_and_builds_karaoke(self):
        self.render(mode='review', with_cues=False, scene=False)
        self.parse.assert_called_once()
        self.assertEqual(self.ass.call_count, 3)
        self.scene.assert_not_called()


if __name__ == '__main__':
    unittest.main()
