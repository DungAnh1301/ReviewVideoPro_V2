"""End-to-end offline exercises. Never connect the AI provider or a publishing account."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from core.action_story_output import ActionStoryRevisionRequired, read_manifest
from core.voice_engine import VoiceEngine
from core import cancel_manager, v2_pipeline_worker as worker, v2_auto_uploader as uploader
from review_engine import action_story as flow
from review_engine.action_story_voice import bind_words, record_part
from review_engine.pipeline import ReviewPipeline


class StoryFlowTests(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_absolute_caption_time_and_relative_word_ms_at_all_speeds(self):
        for speed in (.75, 1, 1.2, 1.5, 2):
            anchor = dict(keyword='bẻ lái', shot_id='S002', source_sec=517.6)
            beat = dict(beat_id=2, timeline_start=10, timeline_end=15, narration='Áo đỏ bẻ lái.',
                        action_anchors=[anchor])
            cues = [dict(start=11.25, words=dict(text=['Áo', ' ', 'đỏ', 'bẻ', 'lái.'],
                         start_time=[0, 200, 250, 750, 1300], end_time=[200, 200, 700, 1250, 1900]))]
            caption = bind_words([beat], cues, speed)[0]
            self.assertAlmostEqual(anchor['audio_sec'], 2)
            self.assertAlmostEqual(anchor['final_sec'], 12/speed, places=3)
            self.assertEqual(caption['words'][2]['start'], 12/speed)
            self.assertEqual(caption['end'], 15/speed)
            cues[0]['words']['text'][3] = 'đi'
            with self.assertRaisesRegex(ValueError, 'từ khóa'):
                bind_words([beat], cues, speed)
        with self.assertRaises(RuntimeError):
            bind_words([beat], [], 1)

    def test_no_silent_beat_or_short_source(self):
        engine = Mock()
        with self.assertRaisesRegex(ValueError, 'thiếu lời'):
            record_part(engine, [dict(beat_id=1, narration='[pause] ...')], self.folder, 'vi-VN', 1.0, {})
        engine.synthesize_beats.assert_not_called()
        pipe = Mock()
        pipe.make_job_dir.return_value = self.folder
        pipe.prepare_source.return_value = {'duration_sec': 216}
        with self.assertRaisesRegex(ValueError, 'không đủ'):
            flow.run_series(pipe, 'url', dict(final_speed=1.2, split_parts=2), self.folder)
        pipe.llm.ask_json.assert_not_called()

    def test_original_title_and_only_verified_captions_on_new_and_resumed_masters(self):
        src = self.folder / 'source.mp4'
        src.touch()
        title = 'Le dernier train — Gare de Paris !'
        text = 'Dans cette histoire, le dernier train quitte la gare de Paris à midi.'
        captions = [dict(text=text, start=0, end=96, words=[dict(text=text, start=0, end=96)])]
        pipe = Mock(cfg={})
        pipe.make_job_dir.return_value = self.folder
        pipe.prepare_source.return_value = dict(source_video=str(src), proxy_video=str(src), title=title,
                                                duration_sec=300, source_language='fr')
        cfg = dict(split_parts=1, final_speed=1, country_locale='fr-FR', title_style='custom',
                   title_custom_prompt='Traduire en vietnamien', frame_sub={'sub_enabled': True})
        plan = self.folder / 'action_plan.json'

        def render(**kwargs):
            kwargs['output_mp4'].touch()
            return dict(srt_path='internal_narration.srt')

        with patch.object(flow, 'analyze_source', return_value=({}, {})), patch.object(flow, 'refine_anchors'), \
                patch.object(flow, 'choose_voice', return_value='demo'), patch.object(flow, 'VoiceEngine'), \
                patch.object(flow, 'ActionStoryPlanner') as planner, patch.object(flow, 'record_part') as record, \
                patch.object(flow, '_fit_part', side_effect=lambda beats, *_: beats), \
                patch.object(flow, 'BeatLockedEditor') as editor, patch.object(flow, 'verify_action_mp4', return_value={}), \
                patch.object(flow, 'generate_viral_post_pack', return_value=dict(title='Sai', hashtags=['#train'])) as pack:
            planner.return_value.plan.return_value = [dict(part_index=1, beats=[dict(beat_id=1, narration=text)])]
            wav = self.folder / 'voice.wav'
            wav.touch()
            record.return_value = ([dict(narration=text, timeline_start=0, timeline_end=96,
                                         audio_path=str(wav), planned_shots=[])], captions)
            editor.return_value.render.side_effect = render
            part, = flow.run_series(pipe, 'offline', cfg, self.folder)
            self.assertEqual(record.call_args.args[3], 'fr-FR')
            self.assertFalse(editor.call_args.kwargs['form']['subtitles']['burn_in'])
            self.assertEqual((part['title'], part['hashtags']), (title, ['#train']))
            self.assertEqual((part['word_cues'], part['subtitle_language']), (captions, 'fr'))
            self.assertEqual(pack.call_args.kwargs['source_language'], 'fr')
            self.assertNotIn('custom_title_prompt', pack.call_args.kwargs)

            # A legacy master may have both a translated title and stale karaoke/SRT.
            saved = json.loads(plan.read_text(encoding='utf-8'))
            old = saved['parts'][0]
            old.pop('source_language')
            old.update(title='Chuyến tàu cuối cùng', hashtags=['#tau'], word_cues=[dict(text='Tàu khởi hành.')])
            flow.atomic_write_json(plan, saved)
            for _ in range(2):
                resumed, = flow.run_series(pipe, 'offline', cfg, self.folder)
                self.assertEqual((resumed['title'], resumed['hashtags']), (title, ['#train']))
                self.assertEqual((resumed['word_cues'], resumed['srt_path'], resumed['subtitle_language']), ([], '', ''))
                self.assertEqual(resumed['beats'][0]['narration'], text)
            self.assertEqual(pack.call_count, 2)
            editor.return_value.render.assert_called_once()
            record.assert_called_once()

    def test_narration_timing_stays_internal_when_subtitles_disabled_or_language_differs(self):
        words = [dict(text='Dans cette histoire, le dernier train quitte la gare de Paris à midi.')]
        for language, locale, cfg in [('fr', 'en-US', {}), ('', 'fr-FR', {}), ('vi', 'vi-VN', {}),
                                      ('fr', 'fr-FR', dict(subtitle_mode='off')),
                                      ('fr', 'fr-FR', dict(frame_sub=dict(sub_enabled=False)))]:
            with self.subTest(language=language, locale=locale, cfg=cfg):
                part = dict(source_language=language, word_cues=words, srt_path='internal.srt')
                display = flow._display_part(part, cfg, locale)
                self.assertEqual((display['word_cues'], display['srt_path']), ([], ''))
                self.assertEqual(part['word_cues'], words)

    def test_repair_only_failed_part_before_render(self):
        parts = [dict(beats=[{'beat_id': i}], title=str(i)) for i in [1, 2]]
        planner = Mock()
        planner.repair.side_effect = [dict(part_index=2, beats=[dict(beat_id=2, narration=f'Sửa {n}')],
                                           script_review=dict(approved=True), title='fixed') for n in range(3)]
        args = (Mock(), planner, Mock(), parts, 1, {'title': 'x'}, {}, {}, dict(final_speed=1.2), self.folder, [])
        with patch.object(flow, 'refine_anchors'), patch.object(flow, 'record_part') as record, \
                patch.object(flow, 'generate_viral_post_pack', return_value=dict(title='ok', hashtags=[])), \
                patch.object(flow, 'plan_action_story_timeline', return_value=[dict(beat_id=2, timeline_start=0,
                                                                                 timeline_end=114, narration='Cú rẽ')]):
            record.side_effect = [ValueError('Thiếu hình.'), ([{}], [])]
            flow._lock_part(*args)
            self.assertEqual(parts[0]['title'], '1')
            self.assertEqual(parts[1]['expected_sec'], 95)
            self.assertEqual(parts[1]['revisions'], 1)
            self.assertEqual(planner.repair.call_args.args[-1], [parts[0]])
            record.side_effect = ValueError('Thiếu chất liệu')
            with self.assertRaisesRegex(ValueError, 'Part 2/2'):
                flow._lock_part(*args)
            self.assertEqual(planner.repair.call_count, 3)

    def test_picture_voice_and_timeline_repairs_do_not_spend_each_others_attempts(self):
        def draft(text):
            return dict(part_index=1, beats=[dict(beat_id=1, narration=text)], script_review=dict(approved=True))

        parts = [draft('Gốc')]
        planner = Mock()
        planner.repair.side_effect = [draft(text) for text in ('Ảnh', 'Giọng', 'Cắt 1', 'Cắt 2')]
        timeline = [dict(timeline_start=0, timeline_end=114, narration='Cắt 2')]
        with patch.object(flow, 'refine_anchors', side_effect=[ValueError('S063'), None, None, None, None]), \
                patch.object(flow, 'record_part', side_effect=[ValueError('Lời dài'), ([], []), ([], []), ([], [])]), \
                patch.object(flow, '_fit_part', side_effect=[ValueError('S052'), ValueError('S089'), timeline]), \
                patch.object(flow, 'generate_viral_post_pack', return_value=dict(title='ok', hashtags=[])):
            flow._lock_part(Mock(), planner, Mock(), parts, 0, {'title': 'x'}, {}, {}, dict(final_speed=1.2),
                            self.folder, [])
        self.assertEqual([c.args[1] for c in planner.repair.call_args_list], ['S063', 'Lời dài', 'S052', 'S089'])
        self.assertEqual(parts[0]['expected_sec'], 95)
        self.assertEqual(parts[0]['revisions'], 4)
        self.assertEqual(parts[0]['render_revisions'], 0)
        plan = self.folder / 'action_plan.json'
        plan.write_text(json.dumps(dict(parts=parts)), encoding='utf-8')
        flow.request_revision(self.folder, 1, 'Chữ che hình')
        self.assertEqual(json.loads(plan.read_text(encoding='utf-8'))['parts'][0]['revision_request'], 'Chữ che hình')

    def test_new_picture_issue_after_timing_edit_can_be_repaired_on_second_part(self):
        # Job 56. Picture checks rejected beat 8, then the new hook, then a timing edit to beat 5.
        def draft(hook, action, paper):
            beats = [dict(beat_id=bid, narration=word, shot_ids=[sid],
                          action_anchors=[dict(shot_id=sid, keyword=word, source_sec=bid*5+2)])
                     for bid, sid, word in [(1, 'S135', hook), (5, 'S181', action), (8, 'S211', paper)]]
            return dict(part_index=2, beats=beats, script_review=dict(approved=True))

        first = dict(part_index=1, title='Part 1', expected_sec=97.234, beats=[])
        parts = [first.copy(), draft('gestures', 'raises his hand', 'hands him')]
        catalog = dict(shots=[dict(shot_id=sid, subject='driver', start=bid*5, end=bid*5+4,
                                   clean_start=bid*5, clean_end=bid*5+4)
                              for bid, sid in ((1, 'S135'), (5, 'S181'), (8, 'S211'))])
        planner = Mock()
        planner.repair.side_effect = [draft('gestures', 'raises his hand', 'holds paper'),
                                      draft('raises his fist', 'raises his hand', 'holds paper'),
                                      draft('raises his open hand', 'raises his hand', 'holds paper'),
                                      draft('raises his open hand', 'raises both fists', 'holds paper'),
                                      draft('raises his open hand', 'raises one fist', 'holds paper')]
        rejected = {'hands him', 'raises his fist', 'raises both fists'}

        def check(llm, video, rows, folder):
            return {row['shot_id']: dict(peak_index=None if row['keyword'] in rejected else 4,
                                        reason='Không khớp hình') for row in rows}

        timing = flow.StoryTimingError('Đoạn 5, S181 thiếu hình.', (5,))
        timeline = [dict(timeline_start=0, timeline_end=114, narration='raises one fist')]
        with patch('review_engine.action_story_source._refine_results', side_effect=check) as verify, \
                patch.object(flow, 'record_part', side_effect=[ValueError('Mở đầu 1.963s.'), ([], []), ([], [])]) as tts, \
                patch.object(flow, '_fit_part', side_effect=[timing, timeline]), \
                patch.object(flow, 'generate_viral_post_pack', return_value=dict(title='ok', hashtags=[])):
            flow._lock_part(Mock(), planner, Mock(), parts, 1, dict(title='x', proxy_video='offline'),
                            catalog, {}, dict(final_speed=1.2), self.folder, [])
        self.assertEqual(parts[0], first)
        self.assertEqual(parts[1]['expected_sec'], 95)
        self.assertEqual(planner.repair.call_count, 5)
        self.assertEqual(planner.repair.call_args.args[-1], [first])
        self.assertIn('S181', str(planner.repair.call_args.args[1]))
        finding = planner.repair.call_args.args[0]['visual_feedback'][-1]
        self.assertEqual((finding['beat_id'], finding['shot_id'], finding['keyword']), (5, 'S181', 'raises both fists'))
        self.assertEqual([r['keyword'] for r in verify.call_args.args[2]], ['raises one fist'])
        self.assertEqual([call.args[1][1]['narration'] for call in tts.call_args_list],
                         ['raises his hand', 'raises his hand', 'raises one fist'])

    def test_repeated_picture_rejection_on_same_beat_stops_before_tts(self):
        def draft(word):
            anchor = dict(shot_id='S181', keyword=word, source_sec=2)
            return dict(part_index=1, script_review=dict(approved=True),
                        beats=[dict(beat_id=5, narration=word, shot_ids=['S181'], action_anchors=[anchor])])

        parts = [draft('raises both fists')]
        catalog = dict(shots=[dict(shot_id='S181', subject='driver', start=0, end=4, clean_start=0, clean_end=4)])
        planner = Mock()
        planner.repair.side_effect = [draft('clenches both fists'), draft('lifts both fists')]
        rejected = {'S181': dict(peak_index=None, reason='Một tay vẫn mở.')}
        with patch('review_engine.action_story_source._refine_results', return_value=rejected) as verify, \
                patch.object(flow, 'record_part') as tts, self.assertRaisesRegex(ValueError, 'S181'):
            flow._lock_part(Mock(), planner, Mock(), parts, 0, dict(title='x', proxy_video='offline'),
                            catalog, {}, dict(final_speed=1.2), self.folder, [])
        self.assertEqual(planner.repair.call_count, 2)
        self.assertEqual(verify.call_count, 3)
        tts.assert_not_called()
        self.assertNotIn('expected_sec', parts[0])

    def test_no_repeat_of_unchanged_or_previously_rejected_timing_inputs(self):
        def draft(text, when):
            anchor = dict(shot_id='S052', keyword='drill', source_sec=when)
            return dict(part_index=1, script_review=dict(approved=True),
                        beats=[dict(beat_id=6, narration=text, shot_ids=['S052'], action_anchors=[anchor])])

        planner = Mock()
        parts = [draft('drill', 4)]
        with patch.object(flow, 'refine_anchors', side_effect=[ValueError('S052'), None]) as refine, \
                patch.object(flow, 'record_part', side_effect=ValueError('Lỗi giọng')) as record, \
                self.assertRaisesRegex(ValueError, 'Lỗi giọng'):
            planner.repair.side_effect = [draft('drill', 4.27), draft('power drill', 4), draft('drill', 4),
                                          draft('power drill', 4.27)]
            flow._lock_part(Mock(), planner, Mock(), parts, 0, {}, {}, {}, dict(final_speed=1.2), self.folder, [])
        self.assertEqual(refine.call_count, 2)
        record.assert_called_once()
        self.assertEqual(planner.repair.call_count, 4)
        self.assertEqual(parts[0]['beats'][0]['narration'], 'power drill')

    def test_resume_last_approved_repair_before_voice_and_recheck_source_stamp(self):
        src = self.folder / 'source.mp4'
        src.touch()
        pipe = Mock(cfg={})
        pipe.make_job_dir.return_value = self.folder
        pipe.prepare_source.return_value = dict(source_video=str(src), proxy_video=str(src), title='Race',
                                                duration_sec=300)

        def draft(text):
            return dict(part_index=1, title='race', beats=[dict(beat_id=1, narration=text)],
                        script_review=dict(approved=True))

        def run():
            flow.run_series(pipe, 'offline', dict(split_parts=1, final_speed=1.2), self.folder)

        plan = self.folder / 'action_plan.json'
        with patch.object(flow, 'analyze_source', return_value=({}, {})), patch.object(flow, 'VoiceEngine'), \
                patch.object(flow, 'choose_voice', return_value='demo'), patch.object(flow, 'ActionStoryPlanner') as ctor, \
                patch.object(flow, 'refine_anchors', side_effect=[ValueError('S063'), None, None, None]) as refine, \
                patch.object(flow, 'record_part', side_effect=InterruptedError('stop')) as record:
            planner = ctor.return_value
            planner.plan.side_effect = [[draft('Gốc')], [draft('Nguồn khác')]]
            planner.repair.return_value = draft('Đã duyệt')
            with self.assertRaises(InterruptedError):
                run()
            saved = json.loads(plan.read_text(encoding='utf-8'))['parts'][0]
            self.assertEqual(saved['beats'][0]['narration'], 'Đã duyệt')
            self.assertNotIn('expected_sec', saved)
            with self.assertRaises(InterruptedError):
                run()
            planner.plan.assert_called_once()
            planner.repair.assert_called_once()
            self.assertEqual(record.call_args.args[1][0]['narration'], 'Đã duyệt')
            self.assertEqual(refine.call_args.args[3][0]['narration'], 'Đã duyệt')
            src.write_bytes(b'changed')
            with self.assertRaises(InterruptedError):
                run()
            self.assertEqual(planner.plan.call_count, 2)
            self.assertEqual(record.call_args.args[1][0]['narration'], 'Nguồn khác')

    def test_resume_validates_file_even_when_first_part_already_uploaded(self):
        manifest = self.folder / 'manifest.json'
        p = (self.folder / 'two.mp4').resolve()
        p.write_bytes(b'test only')
        records = [{}, dict(index=2, path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                            expected_sec=96.1, caption='Cú rẽ #dua')]
        manifest.write_text(json.dumps(dict(uploaded_parts=[1], action_parts=records, parts=['skip', str(p)])),
                            encoding='utf-8')
        driver = Mock(current_url='offline')
        with patch.object(uploader, '_attach_selenium', return_value=driver), \
                patch.object(uploader, '_ensure_tiktok_upload_tab', return_value=(True, 'ok')), \
                patch.object(uploader, '_autott_upload_and_post_part', return_value=(True, 'ok')) as post, \
                patch('core.action_story_output.verify_action_mp4') as verify:
            def run():
                return uploader.upload_parts_via_tiktok_studio('', '', ['skip', str(p)], 'wrong caption',
                                                              manifest_path=manifest, action_parts=records)
            verify.side_effect = ValueError('short')
            with self.assertRaises(ValueError):
                run()
            post.assert_not_called()
            verify.side_effect = None
            self.assertTrue(run()[0])
            self.assertEqual(post.call_args.args[2], 'Cú rẽ - Part 2 #dua')
            self.assertEqual(read_manifest(self.folder)['uploaded_parts'], [1, 2])
            self.assertTrue(run()[0])
            manifest.write_text('{', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                run()
            post.assert_called_once()

    def test_final_framing_rejection_prevents_completion(self):
        pipeline = Mock()
        pipeline.run_action_story_parts.return_value = [dict(part_index=1, output_mp4='master', title='demo',
                                                             hashtags=[], srt_path='', word_cues=[], expected_sec=96)]
        db = Mock()
        task = worker.V2PipelineWorker(db, {}, self.folder)
        def fake_framing(**kwargs):
            kwargs['action_visual_check'](self.folder / 'final.mp4')
        with patch.object(worker, 'preflight_ai_route_for_job'), patch.object(task, '_sync_runtime_ai_config'), \
                patch.object(worker, 'render_v2_final_parts', side_effect=fake_framing), \
                patch('review_engine.action_story_source.check_final_frames', side_effect=ValueError('che kín')), \
                patch.object(worker, 'auto_upload_job_parts') as upload, self.assertRaisesRegex(ValueError, 'che kín'):
            task._run_action_story_job(pipeline, {'id': 10, 'account_id': 3, 'source_url': 'demo'},
                                       {'name': 'offline'}, {}, True)
        db.mark_job_completed_strict.assert_not_called()
        upload.assert_not_called()

    def test_resumed_short_anchor_and_rejected_action_are_repaired_together_before_voice(self):
        from tests.test_action_story_planner import catalog, planner, outlines, script, OK, FIX_ACTION, FIX_PERSON

        source = catalog()
        source['shots'][10].update(end=61.080, peak_sec=60.6, boundary_type='hard_cut')
        new_anchor = dict(beat_id=4, action_anchors=[dict(shot_id='S1_12', keyword='chống chân')])
        writer = planner(outlines(), script(), OK, {'patches': [FIX_ACTION, FIX_PERSON]},
                         {'patches': [FIX_ACTION, new_anchor]}, OK)
        parts = writer.plan(source, {}, 1)
        for shot in source['shots']:
            shot.update(clean_start=shot['start'], clean_end=shot['end'])
        batches = []

        def inspect(llm, video, rows, folder):
            batches.append([row['shot_id'] for row in rows])
            return {r['shot_id']: dict(peak_index=None if 'sang phải' in r['narration'] else 4,
                                       reason='Bánh xe trượt sang trái.') for r in rows}

        plan = self.folder / 'action_plan.json'
        with patch('review_engine.action_story_source._refine_results', side_effect=inspect), \
                patch.object(flow, 'record_part', side_effect=InterruptedError('stop')) as tts, \
                self.assertRaises(InterruptedError):
            flow._lock_part(Mock(), writer, Mock(), parts, 0, dict(proxy_video='offline'), source, {},
                            dict(final_speed=1.2), self.folder, [],
                            checkpoint=lambda: flow.atomic_write_json(plan, dict(parts=parts)))
        tts.assert_called_once()
        self.assertNotIn('S1_11', batches[0])
        self.assertEqual(batches[1], ['S1_6', 'S1_12'])
        request, retry, review = writer.llm.calls[3:]
        self.assertEqual(request['timing_beats'], [4])
        self.assertEqual(request['visual_beats'], [3])
        self.assertIn('S1_6', request['reason'])
        self.assertIn('0.900s', request['reason'])
        self.assertIn('S1_11', retry['revision_request'])
        saved = json.loads(plan.read_text(encoding='utf-8'))['parts'][0]
        self.assertEqual(saved['visual_feedback'], review['visual_feedback'])
        self.assertEqual(saved['beats'][3]['action_anchors'][0]['shot_id'], 'S1_12')
        self.assertEqual(saved['revisions'], 1)

    def test_interruption_during_visual_repair_preserves_rejection_and_original_sample_times(self):
        from tests.test_action_story_planner import catalog, planner, outlines, script, OK, FIX_ACTION

        source = catalog()
        for shot in source['shots']:
            shot.update(clean_start=shot['start'], clean_end=shot['end'])
        writer = planner(outlines(), script(), OK, InterruptedError('API'), {'patches': [FIX_ACTION]}, OK)
        parts = writer.plan(source, {}, 1)
        original_peaks = [a['source_sec'] for b in parts[0]['beats'] for a in b['action_anchors']]
        video, plan = self.folder / 'proxy.mp4', self.folder / 'action_plan.json'
        video.touch()
        rows = []

        def read_batch(llm, cap, batch, *args):
            rows.extend(r['shot_id'] for r in batch)
            return {r['shot_id']: dict(peak_index=None if 'sang phải' in r['narration'] else 5,
                                       reason='Bánh xe trượt sang trái.') for r in batch}

        def run():
            flow._lock_part(Mock(), writer, Mock(), parts, 0, dict(proxy_video=str(video)), source, {},
                            dict(final_speed=1.2), self.folder, [],
                            checkpoint=lambda: flow.atomic_write_json(plan, dict(parts=parts)))

        with patch('review_engine.action_story_source._read_batch', side_effect=read_batch), \
                patch('review_engine.action_story_source.cv2.VideoCapture'), \
                patch.object(flow, 'record_part', side_effect=InterruptedError('TTS')) as tts:
            with self.assertRaisesRegex(InterruptedError, 'API'):
                run()
            tts.assert_not_called()
            parts = json.loads(plan.read_text(encoding='utf-8'))['parts']
            self.assertEqual([a['source_sec'] for b in parts[0]['beats'] for a in b['action_anchors']], original_peaks)
            self.assertEqual([f['shot_id'] for f in parts[0]['visual_feedback']], ['S1_6'])
            rows.clear()
            with self.assertRaisesRegex(InterruptedError, 'TTS'):
                run()
        self.assertEqual(rows, ['S1_6'])
        self.assertEqual(writer.llm.calls[4]['visual_beats'], [3])
        self.assertEqual(len(parts[0]['visual_feedback']), 1)
        tts.assert_called_once()
        self.assertNotEqual(tts.call_args.args[1][0]['action_anchors'][0]['source_sec'], original_peaks[0])

    def test_fast_sequence_reuses_the_verified_action_before_trying_an_alternate_angle(self):
        from tests.test_action_story_editor import anchor, beat, shot

        shots = [shot('A', 619.703, 624.131), shot('B', 625.285, 628.168),
                 shot('C', 688.222, 690.424), shot('D', 690.424, 696.997),
                 shot('E', 696.997, 700.974), shot('F', 702.262, 706.607)]
        catalog = dict(shots=shots)
        evidence = [dict(shot_id=s['shot_id'], event_id='argument', subject='driver', peak_sec=peak,
                         intervals=[[s['start'], s['end']]])
                    for s, peak in zip(shots[2:], (689.323, 695.025, 699.015, 704.404))]
        action = dict(anchor('C', 689.323, .390), keyword='nose-to-nose', final_sec=3.385)
        beats = [beat(3.672, ['A', 'B'], anchor('B', 627.057, 2.66), beat_id=5),
                 beat(10.342, ['C', 'D', 'E', 'F'], action, beat_id=6, evidence=evidence)]
        beats[1]['narration'] = 'They are nose-to-nose.'
        original = json.dumps(beats)
        verify = Mock(return_value=None)
        result = flow._fit_part(beats, catalog, 1.2, [], verify)
        verify.assert_not_called()
        self.assertEqual(json.dumps(beats), original)
        self.assertEqual(result[1]['action_anchors'], [action])
        first = result[1]['planned_shots'][0]
        self.assertEqual(first['shot_id'], 'C')
        self.assertAlmostEqual(first['final_start_sec'] + (action['source_sec'] - first['src_start']) / 1.2,
                               action['final_sec'], places=5)

        # With the peak at the very end of C, even a one-second shot would miss the word.
        action['source_sec'] = 690.400
        original = json.dumps(beats)
        with self.assertRaisesRegex(flow.StoryTimingError, 'đoạn 6.*0.02s') as error:
            flow._fit_part(beats, catalog, 1.2, [], verify)
        self.assertEqual(error.exception.beat_ids, (6,))
        self.assertIn('action timing', error.exception.args[0].prompt_text)
        verify.assert_called_once()
        choices = verify.call_args.args[1]
        self.assertEqual([s['shot_id'] for s, times in choices], ['D'])
        times = choices[0][1]
        self.assertEqual(len(set(times)), 7)
        self.assertLess(max(times), shots[3]['end'])
        for when in times:
            verify.return_value = ('D', when)
            result = flow._fit_part(beats, catalog, 1.2, [], verify)
            self.assertEqual(result[1]['action_anchors'], [dict(action, shot_id='D', source_sec=when)])
            first = result[1]['planned_shots'][0]
            self.assertGreaterEqual(first['final_duration_sec'], 1.0)
            self.assertAlmostEqual(first['final_start_sec'] + (when - first['src_start']) / 1.2,
                                   action['final_sec'], delta=.300001)
        self.assertEqual(json.dumps(beats), original)
        verify.reset_mock()
        rejected = [dict(shot_id='D', narration=beats[1]['narration'])]
        with self.assertRaises(flow.StoryTimingError):
            flow._fit_part(beats, catalog, 1.2, [], verify, rejected)
        with self.assertRaises(flow.StoryTimingError):
            flow._fit_part(beats, catalog, 1.2, [(690.424, 696.997)], verify)
        evidence[1]['event_id'] = 'different event'
        with self.assertRaises(flow.StoryTimingError):
            flow._fit_part(beats, catalog, 1.2, [], verify)
        verify.assert_not_called()

    def test_new_timing_failure_after_two_edits_gets_its_own_bounded_attempts(self):
        def draft(n):
            return dict(beats=[dict(beat_id=i, narration=f'Line {i} edit {n}') for i in (5, 6)])

        planner = Mock()
        planner.repair.side_effect = [draft(n) for n in range(1, 5)]
        errors = [flow.StoryTimingError(f'Timing {n}', (n,)) for n in (5, 5, 6, 6, 6)]
        with patch.object(flow, 'refine_anchors'), patch.object(flow, 'record_part', return_value=([], [])), \
                patch.object(flow, '_fit_part', side_effect=errors), \
                self.assertRaisesRegex(ValueError, 'hai lần sửa ghép cảnh.*6'):
            flow._lock_part(Mock(), planner, Mock(), [draft(0)], 0, {}, {}, {}, dict(final_speed=1.2),
                            self.folder, [])
        self.assertEqual(planner.repair.call_count, 4)

    def test_one_repair_request_includes_all_independent_bad_anchors(self):
        beats = [dict(beat_id=i, audio_duration_sec=4, shot_ids=['S1'],
                      action_anchors=[dict(shot_id='S1', source_sec=.15, audio_sec=3)]) for i in range(1, 4)]
        shots = [dict(shot_id='S1', start=0, end=8, usable=True)]
        with self.assertRaises(flow.StoryTimingError) as error:
            flow._fit_part(beats, dict(shots=shots), 1, [])
        self.assertEqual(error.exception.beat_ids, (1, 2, 3))
        for i in range(1, 4):
            self.assertIn(f'đoạn {i}', str(error.exception))

    def test_final_repair_and_timing_repair_survive_interruption(self):
        def draft(text):
            return dict(part_index=1, script_review=dict(approved=True),
                        beats=[dict(beat_id=1, narration=text, shot_ids=['S052'],
                                    action_anchors=[dict(shot_id='S052', keyword='drill', source_sec=4)])])

        parts = [dict(draft('old drill'), revisions=4, render_revisions=1, revision_request='Chữ che tay')]
        plan = self.folder / 'action_plan.json'
        planner = Mock()
        planner.repair.side_effect = [draft('power drill'), draft('raises drill')]
        error = flow.StoryTimingError('S052 lệch thời gian', (1,))

        def refine(llm, media, catalog, beats, folder, cache):
            beats[0]['action_anchors'][0]['source_sec'] = 4.27

        with patch.object(flow, 'refine_anchors', side_effect=refine), \
                patch.object(flow, 'record_part', side_effect=[([], []), InterruptedError('stop')]), \
                patch.object(flow, '_fit_part', side_effect=error), self.assertRaises(InterruptedError):
            flow._lock_part(Mock(), planner, Mock(), parts, 0, {}, {}, {}, dict(final_speed=1.2), self.folder, [],
                            checkpoint=lambda: flow.atomic_write_json(plan, dict(parts=parts)))
        self.assertEqual(planner.repair.call_args_list[0].args[1], 'Chữ che tay')
        self.assertIs(planner.repair.call_args.args[1], error)
        saved = json.loads(plan.read_text(encoding='utf-8'))['parts'][0]
        self.assertEqual((saved['revisions'], saved['render_revisions']), (6, 2))
        self.assertNotIn('revision_request', saved)
        self.assertEqual(saved['beats'][0]['narration'], 'raises drill')
        self.assertEqual(saved['beats'][0]['action_anchors'][0]['source_sec'], 4)
        with self.assertRaisesRegex(ValueError, 'hai lần sửa'):
            flow.request_revision(self.folder, 1, 'Lỗi khung hình')

    def test_resume_interrupted_voice_and_repair_only_rejected_final_part(self):
        source = self.folder / 'source.mp4'
        source.touch()
        pipe = Mock(cfg={})
        pipe.make_job_dir.return_value = self.folder
        pipe.prepare_source.return_value = dict(source_video=str(source), proxy_video=str(source),
                                                title='Race', duration_sec=300)
        pipe.run_action_story_parts = ReviewPipeline.run_action_story_parts.__get__(pipe)
        db = Mock()
        task = worker.V2PipelineWorker(db, {}, self.folder, auto_upload=False)
        job = dict(id=5, account_id=2, source_url='offline')
        settings = dict(split_parts=2, final_speed=1.0, title_style='keep_original')
        parts = [dict(part_index=i, title=str(i), beats=[dict(beat_id=1, narration=str(i))]) for i in (1, 2)]
        recordings, frames = [], []

        def record(engine, beats, folder, *_):
            recordings.append(beats[0]['narration'])
            if len(recordings) == 2:
                raise InterruptedError('stop')
            wav = folder / 'beat.wav'
            wav.touch()
            return [dict(beats[0], audio_path=str(wav), timeline_start=0, timeline_end=100,
                         planned_shots=[dict(src_start=0, src_end=100)])], []

        def frame(**kwargs):
            manifest = kwargs['action_manifest']
            i = len(manifest['parts']) + 1
            frames.append(i)
            if frames == [1, 2]:
                raise ActionStoryRevisionRequired('góc che tay lái')
            manifest.update(title='demo', hashtags='')
            manifest['parts'].append(str(i))

        def render(**kwargs):
            kwargs['output_mp4'].touch()
            return dict(srt_path='')

        def run():
            task._run_action_story_job(pipe, job, {'name': 'demo'}, settings, False)

        with patch.object(worker, 'preflight_ai_route_for_job'), patch.object(task, '_sync_runtime_ai_config'), \
                patch.object(worker, 'render_v2_final_parts', side_effect=frame), \
                patch.object(flow, 'analyze_source', return_value=({}, {})), patch.object(flow, 'refine_anchors'), \
                patch.object(flow, 'choose_voice', return_value='demo') as choose, patch.object(flow, 'VoiceEngine'), \
                patch.object(flow, 'ActionStoryPlanner') as planner, patch.object(flow, 'record_part', side_effect=record), \
                patch.object(flow, '_fit_part', side_effect=lambda beats, *_: beats), \
                patch.object(flow, 'BeatLockedEditor') as editor, patch.object(flow, 'verify_action_mp4', return_value={}):
            editor.return_value.render.side_effect = render
            planner.return_value.plan.return_value = parts
            planner.return_value.repair.return_value = dict(parts[1], beats=[dict(beat_id=1, narration='sửa 2')],
                                                            script_review=dict(approved=True))
            with self.assertRaises(InterruptedError):
                run()
            editor.return_value.render.assert_not_called()
            run()
            planner.return_value.plan.assert_called_once()
            choose.assert_called_once()
            self.assertEqual(recordings, ['1', '2', '2', 'sửa 2'])
            self.assertEqual(frames, [1, 2, 2])
            self.assertEqual(editor.return_value.render.call_count, 3)
            self.assertEqual(planner.return_value.repair.call_args.args[1], 'góc che tay lái')
            db.mark_job_completed_strict.assert_called_once()

    def test_stop_after_two_revisions(self):
        plan = self.folder / 'action_plan.json'
        plan.write_text(json.dumps(dict(parts=[dict(part_index=1, revisions=2)])), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'hai lần sửa'):
            flow.request_revision(self.folder, 1, 'Vẫn nhầm người')
        self.assertNotIn('revision_request', json.loads(plan.read_text())['parts'][0])


@unittest.skipUnless(os.environ.get('ACTION_STORY_FFMPEG_TEST') and shutil.which('ffmpeg'),
                     'Set ACTION_STORY_FFMPEG_TEST=1 for a two-Part real render')
class StoryExportTest(unittest.TestCase):
    def test_two_complete_parts_and_reuse(self):
        from tests.test_action_story_planner import outlines, script
        from review_engine import beat_locked_editor as editor
        from core import v2_frame_sub_renderer as frame
        from review_engine.action_story_source import _TAG, _REFINE, _FRAMING
        import cv2
        import numpy as np

        cancel_manager.reset_cancel()
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            source = folder / 'test.mp4'
            # Every six seconds, change the dominant channel. This lets us verify actual
            # picture order in the final portrait MP4 independently of the edit plan.
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 320))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(50):
                    base = np.full((320, 320, 3), 45, dtype=np.uint8)
                    base[:, :, i % 3] = 205
                    for j in range(180):
                        writer.write(cv2.rectangle(base.copy(), (j, 34), (j+80, 108), (255, 255, 255), -1))
            finally:
                writer.release()

            def sid(part, n):
                return f'S{25*(part-1) + n:03d}'

            media = dict(source_video=str(source), proxy_video=str(source), duration_sec=300, title='Nguồn thử')
            calls = []
            def ai(system_prompt, user_prompt, **kw):
                data = json.loads(user_prompt)
                if system_prompt in (_TAG, _REFINE, _FRAMING):
                    self.assertTrue(list(Path(kw['sheets_dir']).glob('shot_sheet_*.jpg')))
                    calls.append(system_prompt)
                    return {'rows': [dict(shot_id=r['shot_id'], event_id='E1' if int(r['shot_id'][1:]) <= 25 else 'E2',
                              usable=True, peak_index=4 if
                              system_prompt == _REFINE else 3, subject='Áo đỏ', action='đua xe', approved=True)
                              for r in data]}
                if data['stage'] == 'outline':
                    result = outlines(2)
                    self.assertEqual(len(data['shots']), 50)
                    for i, part in enumerate(result['parts'], 1):
                        part['hook_shot_id'] = sid(i, 5)
                    result['parts'][0]['event_ids'] = ['B1_E1', 'B2_E1']
                    result['parts'][1]['event_ids'] = ['B2_E2', 'B3_E2', 'B4_E2']
                    return result
                if data['stage'] == 'write':
                    i = data['outline']['part_index']
                    result = script(i)
                    for beat in result['beats']:
                        beat['shot_ids'] = [sid(i, int(s.split('_')[1])) for s in beat['shot_ids']]
                        for anchor in beat['action_anchors']:
                            anchor['shot_id'] = beat['shot_ids'][0]
                    return result
                if data['stage'] == 'critique':
                    return {'approved': True, 'issues': []}
                self.fail(str(data.get('reason') or data.get('revision_request') or data.get('stage')))

            def synth(narration, path, beat_label):
                i = int(beat_label.split()[1].split('/')[0]) - 1
                length = 4.8 if not i else 23.04
                signal = (np.sin(np.arange(round(48000 * length)) * (440+i*50) * 2*np.pi/48000) * 6000).astype('<i2')
                with wave.open(str(path), 'wb') as w:
                    w.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
                    w.writeframes(signal.repeat(2).tobytes())
                return length

            def transcribe(*args, **kwargs):
                cues = []
                for i, beat in enumerate(script()['beats']):
                    words = beat['narration'].split()
                    key = beat['action_anchors'][0]['keyword'].split()[0] if beat['action_anchors'] else words[0]
                    index = words.index(key)
                    start = 0 if not i else 4.8 + 23.04 * (i-1)
                    # Cover the whole measured WAV and keep the action word at 2.4s.
                    duration = 4800 if not i else 23040
                    stamps = np.interp(range(len(words) + 1), [0, index, len(words)],
                                       [0, 2400 if index else 0, duration]).round().astype(int).tolist()
                    cues.append(dict(start=start, words=dict(text=words, start_time=stamps[:-1], end_time=stamps[1:])))
                return cues

            pipe = Mock(cfg={}, llm=Mock(ask_json=ai))
            pipe.make_job_dir.return_value = folder
            pipe.prepare_source.return_value = media
            pipe.run_action_story_parts = ReviewPipeline.run_action_story_parts.__get__(pipe)
            db = Mock()
            task = worker.V2PipelineWorker(db, {}, folder, auto_upload=False)
            job = dict(id=80, account_id=4, source_url='offline')
            settings = dict(split_parts=2, final_speed=1.2, voice_provider='capcut', voice_id='test',
                            auto_voice_by_ai=False, title_style='keep_original', work_mode='action_story',
                            country_locale='vi-VN', duration_percent=1, auto_channel_extra_count=7,
                            frame_sub=dict(canvas_width=320, canvas_height=480, sub_enabled=True,
                                           bg_mode='black', color_enabled=False, sub_font_size=24))
            with patch.object(task, '_sync_runtime_ai_config'), patch.object(worker, 'preflight_ai_route_for_job'), \
                    patch.object(VoiceEngine, 'synthesize_text', side_effect=synth) as record, \
                    patch.object(VoiceEngine, 'extract_word_aligned_cues', side_effect=transcribe), \
                    patch.object(editor.hardware_manager, 'get_hardware_profile', return_value={'encoder': 'libx264'}), \
                    patch.object(frame, '_gpu_encoder_args', return_value=('libx264', ['-c:v','libx264','-preset','ultrafast'])), \
                    patch.object(worker, 'auto_upload_job_parts') as publish:
                task._run_action_story_job(pipe, job, {'name': 'test'}, settings, False)
                out_dir = Path(db.mark_job_completed_strict.call_args.args[-1])
                saved = read_manifest(out_dir)
                self.assertEqual(len(saved['parts']), 2)
                plans = json.loads((out_dir / 'action_plan.json').read_text(encoding='utf-8'))['parts']
                for item in plans:
                    audio_dir = Path(item['output_mp4']).parent
                    report = json.loads((audio_dir/'review_audio.json').read_text(encoding='utf-8'))
                    self.assertEqual(item['audio_mix'], saved['audio_mix'])
                    self.assertTrue(report['mixed'])
                    self.assertEqual(report['style'], 'adaptive')
                    self.assertTrue(report['cues'])
                    self.assertGreater(report['rms_dbfs']['music'], -60)
                    self.assertGreater(report['effects']['event_count'], 0)
                    self.assertEqual((report['trim_db'], report['original_pct']), (-2, 0))
                    self.assertLess(abs(report['seconds'] - item['expected_sec']), .10)
                    self.assertTrue((audio_dir/'review_bed.wav').is_file())
                for part in saved['action_parts']:
                    self.assertAlmostEqual(part['qa']['duration_sec'], 100, delta=.15)
                    self.assertTrue(part['qa']['framing']['approved'])
                    cap = cv2.VideoCapture(part['path'])
                    try:
                        for beat in plans[part['index'] - 1]['beats']:
                            for sh in beat['planned_shots']:
                                at = sh['final_start_sec'] + sh['final_duration_sec'] / 2
                                cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
                                ok, frame_at = cap.read()
                                self.assertTrue(ok)
                                actual_channel = np.median(frame_at[190:280, 80:240], axis=(0, 1)).argmax()
                                self.assertEqual(actual_channel, (int(sh['shot_id'][1:])-1) % 3)
                    finally:
                        cap.release()
                    print('Offline export', part['index'], part['qa'])
                self.assertEqual(calls.count(_TAG), 4)
                self.assertEqual(record.call_count, 12)
                job['output_dir'] = str(out_dir)
                task._run_action_story_job(pipe, job, {'name': 'test'}, dict(settings, duration_percent=90), False)
                self.assertEqual(db.mark_job_completed_strict.call_count, 2)
                self.assertEqual(record.call_count, 12)
                publish.assert_not_called()
