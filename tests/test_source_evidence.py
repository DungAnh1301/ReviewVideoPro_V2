"""Offline integration for source facts, image routing and local caches."""
from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from review_engine.review_features import CURRENT_MODE, review_scope
from review_engine import source_evidence as ev
from review_engine import shot_indexer as indexer
from review_engine.api_transport import ApiCallError, _vision_input
from review_engine.llm_client import LLMClient, VisionBatchError
from review_engine.story_comprehension_engine import StoryComprehensionEngine


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.tmp)
        self.enterContext(review_scope())
        self.enterContext(patch('review_engine.llm_client.load_config', return_value={}))

    @staticmethod
    def shot(i, source=None):
        sid = f'S{i:03d}'
        d = dict(shot_id=sid, usable=True, start=i-1, end=i, duration=1, frame_times=[i-.5],
                 motion_score=5, srt_text=f'Cue number {i}')
        if source is not None:
            d.update(shot_id=f'V{source}_{sid}', source_index=source)
        return d

    def fixture(self, shots, grid=4):
        files = []
        for pos in range(0, len(shots), grid**2):
            path = self.root / f'shot_sheet_{len(files)+1:02d}.jpg'
            Image.new('RGB', (1280, 160), (pos % 255, 20, 90)).save(path)
            files.append(path)
        ev.emit_manifest(self.root, files, shots, grid, grid)
        return dict(shots=shots, duration_sec=len(shots), sheets_dir=str(self.root),
                    catalog_signature='v1', detected_mode='chronological')

    def test_hq_200_cells_13_images_checked_in_three_batches_and_cached(self):
        shots = [self.shot(i) for i in range(1, 201)]
        catalog = self.fixture(shots)
        catalog['shots'].append(self.shot(201))  # intentionally absent from contact sheets
        seen = []
        def respond(**kw):
            self.assertIn('4x4', kw['system_prompt'])
            images, lines = _vision_input(kw['sheets_dir'], 'xingchi', False)
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(images[0].split(',')[1]))).width, 1280)
            self.assertTrue(kw['user_prompt'].startswith(lines))
            ids = re.findall(r'(?m)^(S\d+) ', lines)
            self.assertNotIn('S201', lines)
            seen.append((len(images), len(ids)))
            return dict(content_profile={'best_hook_shot_ids': [ids[0], 'S201']}, shot_groups=[
                {'shot_ids': ids[:3]}, {'shot_ids': ['S201']}, {'shot_ids': ['S001', 'S201']}])
        llm = Mock()
        llm.ask_json.side_effect = respond
        engine = StoryComprehensionEngine(llm)
        result = engine.analyze(self.root, 201, catalog)
        self.assertEqual(seen, [(6, 96), (6, 96), (1, 8)])
        self.assertEqual(result['overview_shot_ids'], [s['shot_id'] for s in shots[:200]])
        self.assertEqual(len(result['shot_groups']), 3)
        self.assertNotIn('S201', result['content_profile']['best_hook_shot_ids'])
        self.assertTrue(all(not r['verified'] for r in result['visual_evidence'].values()))
        self.assertEqual(engine.analyze(self.root, 201, catalog), result)
        self.assertEqual(len(seen), 3)
        catalog['catalog_signature'] = 'v2'
        engine.analyze(self.root, 201, catalog)
        self.assertEqual(len(seen), 6)

    def test_hq_packed_multi_uses_sampled_prefixes_and_rejects_cross_source_groups(self):
        # Non-contiguous sample order with two source labels on a shared physical sheet.
        covered = [self.shot(i, src) for src in range(1, 8) for i in range(1, 41, 2)]
        catalog = self.fixture(covered)
        catalog['shots'] = [self.shot(i, src) for src in range(1, 8) for i in range(1, 41)]
        meta = [dict(order=src, title=f'Clip {src}', duration_sec=40) for src in range(1, 8)]
        calls = []
        def respond(**kw):
            text = kw['user_prompt']
            ids = re.findall(r'(?m)^(V\d+_S\d+) ', text)
            sources = sorted(set(x.split('_')[0] for x in ids))
            self.assertEqual(re.findall(r'(?m)^- (V\d+): Clip', text), sources)
            calls.append(sources)
            groups = [dict(video=v, shot_ids=[next(i for i in ids if i.startswith(v+'_'))]) for v in sources]
            return dict(content_profile={'recommended_tone': 'calm'}, shot_groups=groups + [
                {'shot_ids': [ids[0], ids[-1]]}, {'shot_ids': ['V1_S002']}])
        llm = Mock()
        llm.ask_json.side_effect = respond
        result = StoryComprehensionEngine(llm).analyze_packed_multi(self.root, self.root, catalog, meta)
        self.assertEqual(calls, [['V1','V2','V3','V4','V5'], ['V5','V6','V7']])
        self.assertEqual(result['overview_shot_ids'], [s['shot_id'] for s in covered])
        self.assertEqual(len(result['shot_groups']), 8)
        self.assertTrue(all(len(g['shot_ids']) == 1 for g in result['shot_groups']))

    def test_missing_source_is_not_replaced_with_title_or_a_fake_score(self):
        catalog = self.fixture([self.shot(1, 1), self.shot(1, 2)])
        llm = Mock()
        llm.ask_json.return_value = dict(content_profile={'core_premise':'sample'},
                                         shot_groups=[{'shot_ids':['V1_S001']}])
        meta = [dict(order=src, title=f'Clip {src}', duration_sec=40) for src in (1, 2)]
        with self.assertRaisesRegex(ValueError, 'nguồn .2.'):
            StoryComprehensionEngine(llm).analyze_packed_multi(self.root, self.root, catalog, meta)
        self.assertFalse((self.root / 'merged_comprehension.json').exists())

    def test_413_splits_only_rejected_batch_stop_and_stale_files_propagate(self):
        self.fixture([self.shot(i) for i in range(1, 101)])
        sheets = ev.read_manifest(self.root)['sheets']
        received = []
        def fetch(folder, timeline, cells):
            n = len(list(folder.glob('*.jpg')))
            received.append(n)
            if n > 3:
                raise VisionBatchError('413')
            return [cell['shot_id'] for cell in cells]
        results = ev.visual_batches(self.root, sheets, fetch)
        self.assertEqual(received, [6, 3, 3, 1])
        self.assertEqual([sid for group in results for sid in group], [f'S{i:03d}' for i in range(1, 101)])
        with self.assertRaises(InterruptedError):
            ev.visual_batches(self.root, sheets, Mock(side_effect=InterruptedError()))
        with self.assertRaises(ApiCallError):
            _vision_input(self.root, 'xingchi', False)
        (self.root / 'shot_sheet_06.jpg').write_bytes(b'broken')
        with self.assertRaises(ValueError):
            ev.read_manifest(self.root)
        self.assertFalse(list(self.root.glob('vision_*')))

    def test_review_one_answer_transport_has_only_matching_labels(self):
        self.fixture([self.shot(i) for i in range(1, 201)])
        llm = LLMClient(backend='openai')
        def capture(system_prompt, user_prompt, sheets_dir):
            images, timeline = _vision_input(sheets_dir, 'xingchi', False)
            self.assertEqual(len(images), 6)
            self.assertIn('S001 ', timeline)
            self.assertIn('S200 ', timeline)
            self.assertNotIn('S017 ', timeline)
            self.assertTrue(user_prompt.startswith(timeline))
            return 'ok'
        with patch.object(llm, '_call_openai_rest', side_effect=capture):
            self.assertEqual(llm.ask_text('sys','plan',self.tmp,sheets_dir=self.tmp),'ok')

    def test_real_frame_lookup_invalid_verdict_cache_and_replacement(self):
        video = self.root / 'sample.avi'
        def write_video(colour):
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 20, (160, 100))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(60):
                    frame = np.full((100,160,3), (colour, 80 + i, i * 3), dtype=np.uint8)
                    writer.write(frame)
            finally:
                writer.release()
        write_video(80)
        shots = [self.shot(i) for i in (1, 2, 3)]
        cat = dict(shots=shots, source_video=str(video))
        llm = Mock()
        def detailed(**kw):
            self.assertIn('peak_index', kw['system_prompt'])
            self.assertTrue(Path(kw['sheets_dir'], 'shot_sheet_01.jpg').exists())
            rows = json.loads(kw['user_prompt'])
            self.assertTrue(all(len(row['frame_times']) == 5 for row in rows))
            return {'rows':[dict(shot_id='S001', peak_index=3, action='moves', confidence='high'),
                            dict(shot_id='S002', peak_index=10, action='false', confidence='high')]}
        llm.ask_json.side_effect = detailed
        res = ev.verify_shots(llm, self.root, cat, ['S001','S002','S003'])
        self.assertTrue(res['S001']['verified'])
        self.assertAlmostEqual(res['S001']['time_sec'],.5,places=2)
        for sid in ('S002','S003'):
            self.assertIsNone(res[sid]['time_sec'])
            self.assertFalse(res[sid]['verified'])
        ev.verify_shots(llm, self.root, cat, ['S001'])
        self.assertEqual(llm.ask_json.call_count, 1)
        write_video(50)
        ev.verify_shots(llm, self.root, cat, ['S001'])
        self.assertEqual(llm.ask_json.call_count, 2)
        with patch.object(ev, 'analysis_enabled', return_value=False):
            self.assertEqual(ev.verify_shots(llm, self.root, cat, ['S001']), {})
        self.assertEqual(llm.ask_json.call_count, 2)

    def test_catalog_short_motion_and_cache_invalidation(self):
        proxy = self.root/'proxy.avi'
        proxy.write_bytes(b'first')
        srt = self.root/'source.srt'
        srt.write_text('1\n00:00:00,000 --> 00:00:00,700\nOne\n',encoding='utf-8')
        frame = np.ones((128,128,3),dtype=np.uint8)
        bounds = dict(clean_start=0.,clean_end=.7,is_outro_cta=False,black_dip_intervals=[],peak_change=10)
        with patch.object(indexer, '_detect_raw_atomic_shots_with_meta', return_value=[(0,.7,'hard_cut')]) as detect, \
                patch.object(indexer.cv2, 'VideoCapture'), patch.object(indexer,'audio_levels',return_value=[-60,-12]), \
                patch.object(indexer, '_analyze_shot_clean_bounds_and_slate',return_value=bounds), \
                patch.object(indexer, '_score_and_grab_shot_frame',return_value=(frame,80,3)):
            args = (str(proxy), .7, self.root, str(srt))
            build = indexer.ShotIndexer.build_catalog
            catalog = build(*args)
            self.assertTrue(catalog['shots'][0]['fast_action'])
            self.assertEqual(catalog['shots'][0]['silence_ratio'], .5)
            self.assertEqual(build(*args), catalog)
            self.assertEqual(detect.call_count, 1)
            stale = Path(catalog['sheets_dir'])/'shot_sheet_99.jpg'
            stale.write_bytes(b'old')
            build(*args)
            self.assertFalse(stale.exists())
            proxy.write_bytes(b'other')
            build(*args)
            srt.write_text('new subtitle',encoding='utf-8')
            build(*args)
            build(*args, max_quality_ai=True)
            self.assertEqual(detect.call_count, 5)

    def test_late_rejection_overrides_early_setup_and_bad_scores_do_not_break_analysis(self):
        catalog = self.fixture([self.shot(1), self.shot(2)])
        raw = dict(content_profile={'best_hook_shot_ids':['S001']}, shot_groups=[
            dict(shot_ids=['S001'], visual_role='before_setup'),
            dict(shot_ids=['S001','S002'], is_junk_or_promo='false', visual_appeal='8.5', intensity='unknown'),
            dict(shot_ids=['S001'], is_junk_or_promo=True),
        ])
        result = StoryComprehensionEngine._sanitize(raw, catalog, 'chronological')
        self.assertEqual([g['shot_ids'] for g in result['shot_groups']], [['S002']])
        self.assertEqual(result['content_profile']['best_hook_shot_ids'], ['S002'])
        self.assertEqual(result['shot_groups'][0]['visual_appeal'], 8)
        self.assertEqual(result['shot_groups'][0]['intensity'], 5)

    def test_indexed_timeout_does_not_drop_any_images_or_duplicated_timeline(self):
        self.fixture([self.shot(i) for i in range(1, 97)])
        timeline = (self.root/'shot_timeline.txt').read_text(encoding='utf-8')
        llm = LLMClient(backend='openai')
        success = Mock(status_code=200)
        success.json.return_value = {'choices':[{'message':{'content':'ok'}}]}
        with patch('review_engine.llm_client.load_config', return_value={}), \
             patch('review_engine.llm_client.time.sleep'), \
             patch('requests.post', side_effect=[OSError('read timed out'), OSError('read timed out'), success]) as send:
            answer = llm._call_agentrouter_responses('sys', timeline, 'fixture', sheets_dir=self.tmp, max_attempts=3)
        self.assertEqual(answer, 'ok')
        self.assertEqual(send.call_count, 3)
        for call in send.call_args_list:
            parts = call.kwargs['json']['messages'][0]['content']
            self.assertEqual(sum(p['type'] == 'image_url' for p in parts), 6)
            self.assertEqual(parts[-1]['text'].count(timeline), 1)

    def test_non_review_mode_keeps_original_transport_and_fallback(self):
        shots = [self.shot(i) for i in range(1, 101)]
        catalog = self.fixture(shots)
        token = CURRENT_MODE.set('condense')
        try:
            self.assertFalse(ev.analysis_enabled())
            images, _ = _vision_input(self.root, 'xingchi', True)
            self.assertEqual(len(images), 6)
            first = Image.open(io.BytesIO(base64.b64decode(images[0].split(',')[1])))
            self.assertEqual(first.width, 960)
            llm = Mock()
            llm.ask_json.return_value = {'content_profile': {'core_premise': 'sample'}, 'shot_groups': []}
            result = StoryComprehensionEngine(llm).analyze(self.root, 100, catalog)
            self.assertTrue(result['shot_groups'])
            self.assertEqual(result['sanitizer_version'], 2)
            self.assertNotIn('visual_evidence', result)
            self.assertEqual(llm.ask_json.call_count, 1)
            self.assertEqual(llm.ask_json.call_args.kwargs['sheets_dir'], str(self.root))
        finally:
            CURRENT_MODE.reset(token)

    def test_non_review_catalog_skips_audio_and_manifest(self):
        token = CURRENT_MODE.set('documentary')
        try:
            frame = np.ones((128,128,3), dtype=np.uint8)
            bounds = dict(clean_start=0., clean_end=.7, is_outro_cta=False, black_dip_intervals=[], peak_change=10)
            with patch.object(indexer, '_detect_raw_atomic_shots_with_meta', return_value=[(0, .7, 'hard_cut')]), \
                    patch.object(indexer.cv2, 'VideoCapture'), patch.object(indexer, 'audio_levels') as audio, \
                    patch.object(indexer, '_analyze_shot_clean_bounds_and_slate', return_value=bounds), \
                    patch.object(indexer, '_score_and_grab_shot_frame', return_value=(frame, 80, 3)):
                catalog = indexer.ShotIndexer.build_catalog('sample.avi', .7, self.root)
            audio.assert_not_called()
            self.assertNotIn('catalog_signature', catalog)
            self.assertFalse(catalog['shots'][0]['usable'])
            self.assertNotIn('frame_times', catalog['shots'][0])
            self.assertFalse(Path(catalog['sheets_dir'], 'shot_sheets.json').exists())
        finally:
            CURRENT_MODE.reset(token)

    def test_audio_levels_preserve_high_frequencies_and_short_last_bin(self):
        import shutil
        import wave
        if not shutil.which('ffmpeg'):
            self.skipTest('Requires FFmpeg')
        sample = self.root / 'audio.wav'
        t = np.arange(8000) / 16000
        tone = np.rint(4096 * np.sin(2 * np.pi * 1200 * t)).astype('<i2')
        with wave.open(str(sample), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', ''))
            stream.writeframes(tone.tobytes() + bytes(16000) + tone[:4000].tobytes())
        levels = ev.audio_levels(str(sample), 1.25)
        self.assertEqual(len(levels), 3)
        self.assertAlmostEqual(levels[0], -21.1, delta=.2)
        self.assertLessEqual(levels[1], -85.)
        self.assertAlmostEqual(levels[2], levels[0], delta=.2)
