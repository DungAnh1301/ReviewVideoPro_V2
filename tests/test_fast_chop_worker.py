"""Exercise Fast Chop splitting through the queue worker with local fixtures."""

import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

from core.bkt_db import BKTDatabase
from core import cancel_manager
from core.downloader_processor import DownloaderProcessor
from core import v2_frame_sub_renderer as renderer
from core import v2_pipeline_worker as worker
from core.voice_engine import VoiceEngine


class FastChopWorkerTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = BKTDatabase(self.folder / 'queue.db')
        self.run_count = 0
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch('urllib.request.urlopen', side_effect=AssertionError('No HTTP')))

    def run_job(self, *, subtitles=True, duration=300.0, speed=1.2, trim_start=5, trim_end=10,
                audio_language='en', country='US', subtitle_mode='original',
                config_locale='en-US', source_title='Offline Fast Chop source', saved_title='',
                stale_srt=False):
        config = dict(
            work_mode='fast_chop', export_mode='mp4_only', split_parts=2,
            final_speed=speed, trim_start_sec=trim_start, trim_end_sec=trim_end,
            frame_sub=dict(sub_enabled=subtitles), country_locale=config_locale, subtitle_mode=subtitle_mode,
        )
        self.run_count += 1
        account = self.db.upsert_account(
            f'Offline Fast Chop {self.run_count}', config=config, country=country,
        )
        job_id = self.db.add_job(
            account, 'https://youtu.be/fastchop001', work_mode='fast_chop', title=saved_title,
        )
        if stale_srt:
            cached_srt = self.folder / '_fast_chop_tmp' / f'job_{job_id}' / 'source.srt'
            cached_srt.parent.mkdir(parents=True)
            cached_srt.write_text(
                '1\n00:02:20,000 --> 00:02:27,600\nWrong old English subtitle.\n', encoding='utf-8',
            )
        pipeline = Mock()
        pipeline.llm.ask_json.return_value = dict(best_title='Tiêu đề AI', language='fr',
                                                  hashtags=['#gare', '#Paris', '#voyage'])

        def download(_url, path, **_options):
            Path(path).write_bytes(b'local source placeholder')
            return dict(duration=duration, title=source_title, _audio_language=audio_language)

        def render(**kwargs):
            folder = Path(kwargs['output_dir'])
            folder.mkdir(parents=True, exist_ok=True)
            parts = []
            for index, _range in enumerate(kwargs['custom_ranges'], start=1):
                part = folder / f'Part {index}.mp4'
                part.write_bytes(b'0' * 60_000)
                parts.append(str(part))
            return dict(output_dir=str(folder.resolve()), parts=parts)

        task = worker.V2PipelineWorker(self.db, {}, self.folder, auto_upload=False)
        logs, summaries = [], []
        task.log_line.connect(logs.append)
        task.finished_all.connect(summaries.append)
        with (
            patch.object(task, '_sync_runtime_ai_config', return_value='codex'),
            patch('review_engine.pipeline.ReviewPipeline', return_value=pipeline),
            patch.object(worker, 'preflight_ai_route_for_job') as preflight,
            patch.object(worker.time, 'sleep'),
            patch.object(worker, 'load_config', return_value={}),
            patch.object(DownloaderProcessor, 'download_high_res_video', side_effect=download) as download_source,
            patch.object(VoiceEngine, 'extract_word_aligned_cues') as whisper,
            patch.object(VoiceEngine, 'transcribe_audio_to_srt') as transcribe,
            patch.object(worker, '_parse_srt_to_cues') as read_sub,
            patch.object(worker, 'allow_subtitles') as verify_sub,
            patch.object(VoiceEngine, 'synthesize_text') as synthesize,
            patch.object(renderer, '_find_nearest_silence_cut',
                         side_effect=lambda _source, target, **_options: target) as audio_cut,
            patch.object(worker, 'compute_fast_chop_ranges', wraps=renderer.compute_fast_chop_ranges) as planner,
            patch.object(worker, 'render_v2_final_parts', side_effect=render) as render_parts,
        ):
            task.run()

        job = self.db.get_job(job_id)
        self.assertEqual(job['status'], 'completed', '\n'.join(logs))
        self.assertEqual(job['owner_pid'], 0)
        self.assertEqual(len(summaries), 1)
        self.assertIn('1 thành công', summaries[0])
        self.assertIn('0 lỗi', summaries[0])
        self.assertEqual(task.current_job_id, 0)
        preflight.assert_not_called()
        synthesize.assert_not_called()
        pipeline._try_fetch_youtube_srt.assert_not_called()
        whisper.assert_not_called()
        transcribe.assert_not_called()
        read_sub.assert_not_called()
        verify_sub.assert_not_called()
        self.assertTrue(callable(download_source.call_args.kwargs['on_audio_ready']))
        self.assertTrue(callable(download_source.call_args.kwargs['on_metadata_ready']))
        self.assertTrue(download_source.call_args.kwargs['fast_chop'])
        self.assertFalse(planner.call_args.kwargs.get('cues'))
        self.assertFalse(render_parts.call_args.kwargs['frame_cfg']['sub_enabled'])
        self.assertFalse(render_parts.call_args.kwargs.get('srt_path'))
        self.assertFalse(render_parts.call_args.kwargs.get('word_cues'))
        self.assertTrue(download_source.call_args.kwargs['preserve_original_language'])
        planner.assert_called_once()
        render_parts.assert_called_once()
        self.assertEqual(
            len(json.loads(job['mp4_parts_json'])),
            render_parts.call_args.kwargs['split_parts'],
        )
        return dict(
            job=job, pipeline=pipeline, planner=planner, renderer=render_parts,
            audio_cut=audio_cut, logs='\n'.join(logs),
        )

    def test_enabled_legacy_config_uses_audio_only_and_passes_each_range_to_the_renderer(self):
        result = self.run_job(stale_srt=True)
        planned = result['planner'].call_args.kwargs
        rendered = result['renderer'].call_args.kwargs
        self.assertEqual(planned['speed'], rendered['speed'])
        self.assertEqual(rendered['speed'], 1.2)
        self.assertEqual(rendered['custom_ranges'], [(5.0, 147.5), (147.5, 290.0)])
        self.assertEqual(rendered['split_parts'], 2)
        self.assertIsNone(result['audio_cut'].call_args.kwargs.get('cues'))
        self.assertIn('quanh mốc chia đều', result['logs'])
        self.assertIn('118.8s sau tốc độ', result['logs'])
        self.assertIn('Tắt phụ đề', result['logs'])
        self.assertIn('Render 2 Part mất', result['logs'])

    def test_translation_and_disabled_settings_both_use_audio_cuts(self):
        for mode, enabled in [('translate', True), ('original', False), ('off', True)]:
            with self.subTest(mode=mode, enabled=enabled):
                result = self.run_job(subtitles=enabled, subtitle_mode=mode, stale_srt=True)
                self.assertEqual(result['audio_cut'].call_count, 1)

    def test_one_minute_source_renders_as_one_part_when_two_were_requested(self):
        result = self.run_job(
            subtitles=False, duration=60.0, speed=1.0, trim_start=0, trim_end=0,
        )
        self.assertEqual(result['planner'].call_args.kwargs['split_parts'], 2)
        self.assertEqual(result['renderer'].call_args.kwargs['split_parts'], 1)
        self.assertEqual(result['renderer'].call_args.kwargs['custom_ranges'], [(0.0, 60.0)])
        result['audio_cut'].assert_not_called()

    def test_french_source_keeps_french_title_and_tags_despite_english_config(self):
        title = 'Et si ton père revenait après dix ans ?'
        result = self.run_job(
            country='FR', config_locale='en-US', audio_language='fr',
            source_title=title, stale_srt=True,
        )
        self.assertEqual(result['job']['title'], title)
        self.assertEqual(result['renderer'].call_args.kwargs['title_text'], title)
        self.assertEqual(result['renderer'].call_args.kwargs['hashtags_text'], '#gare #Paris #voyage')
        self.assertEqual(result['job']['hashtags'], '#gare #Paris #voyage')
        result['pipeline'].llm.ask_json.assert_called_once()
        self.assertIn('hashtags in French', result['pipeline'].llm.ask_json.call_args.args[0])
        prompt = json.loads(result['pipeline'].llm.ask_json.call_args.args[1])
        self.assertEqual(prompt, dict(source_title=title, opening='', story=''))
        result['pipeline'].run.assert_not_called()

    def test_unknown_audio_language_uses_title_for_tags_without_transcribing(self):
        title = 'Pourquoi ce train quitte la gare de Paris si tôt ?'
        result = self.run_job(source_title=title, audio_language='', stale_srt=True)
        self.assertIn('hashtags in French', result['pipeline'].llm.ask_json.call_args.args[0])
        self.assertEqual(result['renderer'].call_args.kwargs['title_text'], title)

    def test_vietnamese_audio_skips_hashtags(self):
        result = self.run_job(audio_language='vi-VN', country='FR', stale_srt=True)
        result['pipeline'].llm.ask_json.assert_not_called()
        args = result['renderer'].call_args.kwargs
        self.assertEqual(args['hashtags_text'], '')
        self.assertFalse(args['frame_cfg']['sub_enabled'])

    def test_cached_source_without_downloaded_title_preserves_saved_title(self):
        title = '父が帰ってきたら — épisode spécial'
        result = self.run_job(subtitles=False, source_title='', saved_title=title)
        self.assertEqual(result['job']['title'], title)
        self.assertEqual(result['renderer'].call_args.kwargs['title_text'], title)

    def test_selected_source_language_is_independent_of_account_country(self):
        result = self.run_job(audio_language='de', country='FR', config_locale='es-ES')
        self.assertIn('hashtags in German', result['pipeline'].llm.ask_json.call_args.args[0])

    def test_audio_cut_tags_and_frame_begin_before_download_finishes(self):
        tags, cut, images = Event(), Event(), Event()
        raw = self.folder / 'source.mp4'
        task = worker.V2PipelineWorker(self.db, {}, self.folder)
        assets = Mock()
        assets.prepare_title.side_effect = lambda *_: images.set()
        llm = Mock()
        def ask(*args, **kwargs):
            tags.set()
            return dict(language='fr', hashtags=['#Paris'])

        def scan(source, target, **kwargs):
            self.assertEqual(Path(source).read_bytes(), b'audio')
            cut.set()
            return target + 2

        def download(url, path, **options):
            metadata = dict(title='Bonjour Paris', _audio_language='fr', duration=300)
            options['on_metadata_ready'](metadata)
            audio = self.folder / 'input.m4a'
            audio.write_bytes(b'audio')
            options['on_audio_ready'](str(audio), metadata)
            audio.unlink()
            for event in (tags, images, cut):
                self.assertTrue(event.wait(3))
            Path(path).write_bytes(b'mp4')
            return metadata

        llm.ask_json.side_effect = ask
        cancel_manager.reset_cancel()
        with (patch.object(worker, 'prepare_frame_assets', return_value=assets),
              patch.object(renderer, '_find_nearest_silence_cut', side_effect=scan) as silence,
              patch.object(DownloaderProcessor, 'download_high_res_video', side_effect=download),
              patch.object(VoiceEngine, 'extract_word_aligned_cues') as whisper):
            title, hashtags, ranges, prepared = task._prepare_fast_chop(
                llm, dict(source_url='https://youtu.be/fastchop001'), dict(split_parts=2, frame_sub={}), raw, 1,
            )
        self.assertEqual((title, hashtags), ('Bonjour Paris', '#Paris'))
        self.assertEqual(ranges, [(5, 149.5), (149.5, 290)])
        self.assertIs(prepared, assets)
        assets.prepare_title.assert_called_once_with(title, 2)
        llm.ask_json.assert_called_once()
        silence.assert_called_once()
        whisper.assert_not_called()
        self.assertFalse(list(self.folder.glob('cuts_*')))

    def test_retry_uses_final_title_language_duration_and_actual_audio(self):
        raw = self.folder / 'source.mp4'
        task = worker.V2PipelineWorker(self.db, {}, self.folder)
        llm = Mock()
        llm.ask_json.side_effect = [dict(language='en', hashtags=['#London']),
                                    dict(language='fr', hashtags=['#Paris'])]

        def download(url, path, **options):
            options['on_metadata_ready'](dict(title='English', _audio_language='en', duration=400))
            audio = self.folder / 'input.m4a'
            audio.write_bytes(b'audio')
            options['on_audio_ready'](str(audio), {})
            meta = dict(title='Bonjour', _audio_language='fr', duration=300)
            options['on_metadata_ready'](meta)
            Path(path).write_bytes(b'mp4')
            return meta

        cancel_manager.reset_cancel()
        with (patch.object(worker, 'prepare_frame_assets'),
              patch.object(DownloaderProcessor, 'download_high_res_video', side_effect=download),
              patch.object(renderer, '_find_nearest_silence_cut', side_effect=lambda p, t, **kw: t) as scan):
            title, hashtags, ranges, _ = task._prepare_fast_chop(
                llm, dict(source_url='https://youtu.be/fastchop001'), dict(split_parts=2, frame_sub={}), raw, 1,
            )
        self.assertEqual((title, hashtags), ('Bonjour', '#Paris'))
        self.assertEqual(ranges, [(5, 147.5), (147.5, 290)])
        self.assertIn(raw, [c.args[0] for c in scan.call_args_list])
        self.assertEqual(json.loads((self.folder / 'publish_pack.json').read_text(encoding='utf-8'))['title'], title)


if __name__ == '__main__':
    unittest.main()
