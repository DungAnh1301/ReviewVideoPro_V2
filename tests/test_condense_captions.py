"""Offline checks of the captions handed to the V2 renderer by a Condense job."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import v2_pipeline_worker as worker
from core.bkt_db import BKTDatabase
from core.source_language import allow_subtitles, source_language
from core.v2_frame_sub_renderer import _parse_srt_to_cues
from core.voice_engine import VoiceEngine
from review_engine import pipeline, smart_condenser
from review_engine.condense_renderer import CondenseRenderer, _add_original_word_timings


class CondenseCaptionTests(unittest.TestCase):
    def run_condense(self, mode, text, *, mapped=True, locale='en-US', language='fr'):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        db = BKTDatabase(folder / 'queue.db')
        channel = db.upsert_channel('Source', config=dict(
            work_mode='condense', export_mode='mp4_only', split_parts=1,
            country_locale=locale, subtitle_mode=mode, frame_sub=dict(sub_enabled=True),
        ))
        account = db.upsert_account('Offline', country='FR', channel_id=channel)
        job_id = db.add_job(account, 'https://youtu.be/condense001', 'condense', channel_id=channel)
        master = folder / 'master.mp4'
        master.touch()
        sidecar = master.with_suffix('.srt')
        sidecar_text = 'Ancienne version.' if mapped else text
        sidecar.write_text(f'1\n00:00:01,000 --> 00:00:03,000\n{sidecar_text}\n', encoding='utf-8')
        pipeline = Mock()
        pipeline.run_condense_full.return_value = dict(
            title='Et si tu devais survivre ?', output_mp4=str(master),
            source_language=language, subtitle_language=language,
            srt_path=str(sidecar) if mode != 'off' else '',
            mapped_cues=[dict(start=1.0, end=3.0, text=text)] if mapped else [],
        )
        task = worker.V2PipelineWorker(db, {}, folder, auto_upload=False)
        logs = []
        task.log_line.connect(logs.append)
        wrong = [dict(start=1.0, end=3.0, text='The wrong English text.')]
        with (
            patch.object(task, '_sync_runtime_ai_config', return_value='codex'),
            patch.object(worker, 'load_config', return_value={}),
            patch('review_engine.pipeline.ReviewPipeline', return_value=pipeline),
            patch.object(worker, 'preflight_ai_route_for_job'),
            patch.object(worker, '_probe_video_info', return_value=(1920, 1080, 75.0)),
            patch.object(worker.time, 'sleep'),
            patch.object(VoiceEngine, 'extract_word_aligned_cues', return_value=wrong) as whisper,
            patch.object(worker, 'render_v2_final_parts', return_value=dict(
                output_dir=str(folder), parts=[str(master)],
            )) as render,
            patch.object(worker, 'StreamingTikTokUploader', side_effect=AssertionError('No upload')),
            patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')),
        ):
            task.run()

        self.assertEqual(db.get_job(job_id)['status'], 'completed', '\n'.join(logs))
        requested = pipeline.run_condense_full.call_args.kwargs['subtitle_mode']
        if mode == 'translate':
            self.assertIn(requested, ('original', 'off'))
        elif language == 'fr':
            self.assertEqual(requested, mode)
        render.assert_called_once()
        args = render.call_args.kwargs
        cues = args.get('word_cues')
        if not cues and args.get('srt_path'):
            cues = _parse_srt_to_cues(args['srt_path'])
        if not args['frame_cfg'].get('sub_enabled', True):
            cues = []
        if mode == 'original':
            for call in whisper.call_args_list:
                language = call.args[1] if len(call.args) > 1 else call.kwargs.get('language')
                self.assertIn(language, (None, '', 'fr', 'fr-FR'))
        if mode == 'off':
            whisper.assert_not_called()
        return ' '.join(cue['text'] for cue in cues or [])

    def test_original_preserves_corrected_french_with_hidden_english_locale(self):
        text = 'Trois quais à côté du tunnel.'
        self.assertEqual(self.run_condense('original', text), text)

    def test_original_falls_back_to_french_srt(self):
        text = 'Un seul arrêt possible.'
        self.assertEqual(self.run_condense('original', text, mapped=False), text)

    def test_legacy_translation_setting_never_requests_translated_captions(self):
        text = 'Le dernier train va partir.'
        self.assertEqual(self.run_condense('translate', text, locale='vi-VN'), text)

    def test_unverified_or_english_text_is_never_shown_on_a_french_video(self):
        for language in ('', 'fr'):
            with self.subTest(language=language):
                self.assertEqual(self.run_condense('original', 'The final train is leaving the station.',
                                                   language=language), '')

    def test_vietnamese_captions_are_skipped_even_when_they_match_the_source(self):
        self.assertEqual(self.run_condense('original', 'Tàu sắp khởi hành.', language='vi'), '')

    def test_reject_vietnamese_text_even_if_metadata_says_french(self):
        for mapped in (True, False):
            with self.subTest(mapped=mapped):
                self.assertEqual(self.run_condense('original', 'Tàu sắp khởi hành.', mapped=mapped), '')

    def test_off_ignores_leftover_sidecar_even_with_frame_subtitles_enabled(self):
        self.assertEqual(self.run_condense('off', 'Old subtitles.', mapped=False), '')


class OriginalLanguageTests(unittest.TestCase):
    french = 'Le dernier train de la journée vient de quitter la gare de Paris.'

    def test_voice_and_displayed_words_must_agree_with_source(self):
        self.assertTrue(pipeline._narration_subtitles_allowed('fr', 'fr-CA', [dict(narration=self.french)]))
        self.assertFalse(pipeline._narration_subtitles_allowed('fr', 'en-US', [dict(narration=self.french)]))
        self.assertFalse(allow_subtitles([dict(text=self.french, words={'text': ['Tàu khởi hành.']})], 'fr'))
        self.assertFalse(allow_subtitles([dict(text=self.french, detected_language='vi')], 'fr'))
        self.assertEqual(source_language({}, [dict(text=self.french, detected_language='es')]), 'es')
        self.assertEqual(source_language({'_audio_language': 'fra'}, []), 'fr')

    def test_karaoke_fragments_and_late_whisper_labels_are_checked(self):
        mixed = dict(text=self.french, words={'text': self.french.split()},
                     frag_words=[dict(text='Đây là con cá voi.')])
        self.assertFalse(allow_subtitles([mixed], 'fr'))
        self.assertFalse(allow_subtitles([dict(text=self.french), dict(text=self.french, detected_language='vi')], 'fr'))

    def test_gap_rescue_verifies_short_whisper_run_before_merging(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = folder / 'source.mp4'
        source.touch()
        block = smart_condenser.SelectedBlock(1, 1, 'V1', str(source), 0, 10, 0, 10)
        cues = [dict(start=t, end=t + 1, text=self.french) for t in (0, 1, 2, 7, 8, 9)]
        for label, text, expected in [
            ('vi', self.french, 6), ('fr', 'Đây là con cá voi.', 6),
            ('', 'This train is leaving the station.', 6), ('fr', self.french, 7),
        ]:
            recovered = [dict(start=0.3, end=3.7, text=text, detected_language=label)]
            with self.subTest(label=label, text=text), patch('review_engine.condense_renderer.subprocess.run'), \
                    patch.object(VoiceEngine, 'extract_word_aligned_cues', return_value=recovered) as whisper:
                captions = CondenseRenderer._rescue_bgm_masked_cues_in_blocks(
                    {1: cues}, [block], folder, source_language='fr')
                whisper.assert_called_once()
                self.assertEqual(len(captions[1]), expected)
                self.assertEqual(len(cues), 6)

    def test_late_vietnamese_or_english_section_rejects_the_track(self):
        french = [dict(text=self.french) for _ in range(200)]
        self.assertTrue(allow_subtitles(french, 'fr'))
        for last in ['Xin chào!', 'Tôi là ai?', 'Quay lại.', 'Đây là con cá voi.', 'Tôi yêu em.', 'The next train is leaving now. ' * 12]:
            with self.subTest(last=last[:20]):
                self.assertFalse(allow_subtitles(french + [dict(text=last)], 'fr'))

    def test_repeated_hook_uses_original_words_on_both_post_speed_clocks(self):
        cues = [dict(start=11, end=12, text='Bonjour Pari.',
                     words=dict(text=['Bonjour', 'Pari.'], start_time=[0, 500], end_time=[480, 1000]))]
        blocks = [smart_condenser.SelectedBlock(1, 1, 'V1', 'a.mp4', 10, 15, 0, 4, 1.25),
                  smart_condenser.SelectedBlock(2, 1, 'V1', 'a.mp4', 0, 15, 4, 16, 1.25)]
        words = {}
        mapped = smart_condenser.map_subtitles_to_condensed_timeline(
            {1: cues}, blocks, real_block_out_durs={1: 4.04, 2: 12.0}, words_by_block=words)
        planner = smart_condenser.SmartCondensePlanner(Mock())
        planner.llm.ask_json.return_value = {'fixes': [dict(idx=0, text='Bonjour Paris.'),
                                                       dict(idx=1, text='The train is leaving.')]}
        fixed = planner.proofread_mapped_cues(mapped, 'Paris', '', '.')
        _add_original_word_timings(fixed, words)
        self.assertEqual([cue['text'] for cue in fixed], ['Bonjour Paris.', 'Bonjour Pari.'])
        self.assertEqual([cue['words'][1]['text'] for cue in fixed], ['Paris.', 'Pari.'])
        self.assertAlmostEqual(fixed[0]['words'][1]['start'], 1.2)
        self.assertAlmostEqual(fixed[1]['words'][1]['start'], 4.04 + 11.5 / 1.25)

    def test_compilation_uses_first_kept_title_and_suppresses_mixed_subtitles(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pipe = pipeline.ReviewPipeline.__new__(pipeline.ReviewPipeline)
        pipe.llm = Mock()
        pipe.llm.ask_json.return_value = dict(language='fr', hashtags=['#gare'], best_title='Incorrect')
        pipe.cfg = {}
        title = 'Paris #1 — Part 2 (v2)'
        media = {
            'vertical': ('Dropped', 'en'), 'first': (title, 'fr'), 'second': ('Last', 'en'),
        }

        def prepare(source, folder, **kwargs):
            name, language = media[source]
            return dict(source_video=source, proxy_video=source, title=name, duration_sec=90,
                        source_language=language)

        def dimensions(source):
            return (720, 1280) if source == 'vertical' else (1280, 720)

        plan = smart_condenser.SelectionPlan('multi_condense', 180, 50, 90, 90, 1., 90, 2, 4., title='Wrong')
        save = pipeline.save_publish_copy_pack
        with (
            patch.object(pipeline, 'TEMP_DIR', root / 'temp'),
            patch.object(pipeline, 'OUTPUT_DIR', root / 'out'),
            patch.object(pipe, 'prepare_source', side_effect=prepare),
            patch.object(pipeline.BeatLockedEditor, '_probe_video_dimensions', side_effect=dimensions),
            patch.object(pipeline.ShotIndexer, 'build_catalog', return_value={}),
            patch.object(pipeline.ShotIndexer, 'build_packed_multi_sheets'),
            patch.object(pipe, '_load_or_extract_source_cues', return_value=[]),
            patch.object(smart_condenser.SmartCondensePlanner, 'plan_multi_videos', return_value=plan),
            patch('review_engine.condense_renderer.CondenseRenderer') as renderer,
            patch.object(pipeline, 'save_publish_copy_pack', side_effect=lambda **kw: save(
                **kw, data_dir=root / 'data', output_root=root / 'out')),
        ):
            renderer.return_value.render_plan.return_value = {}
            result = pipe.run_condense_multi(list(media), subtitle_mode='translate', country_locale='vi-VN')
        args = renderer.return_value.render_plan.call_args.kwargs
        self.assertEqual((args['plan'].title, args['source_language'], args['subtitle_mode']), (title, 'fr', 'off'))
        self.assertEqual(result['tiktok_caption'], title + ' #gare')
