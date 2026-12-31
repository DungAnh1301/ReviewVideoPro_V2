"""Check the actual AI requests without credentials, network calls or user files."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import action_story_output as output, cancel_manager
from review_engine import action_story as flow, action_story_source as source
from review_engine import action_story_planner as planner_prompts
from review_engine import action_story_voice as voice, story_comprehension_engine as story
from review_engine import title_hook_ai as titles
from review_engine.action_story_feedback import join_feedback, prompt_text
from review_engine.action_story_planner import ActionStoryPlanner, StoryTimingError
from review_engine.pipeline import ReviewPipeline
from review_engine.shot_indexer import _write_shot_timeline


class EnglishPromptTest(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.llm = Mock()

    def assertEnglish(self, *texts):
        for text in texts:
            self.assertNotRegex(text, r'[ĐđĂăƠơƯưẠ-ỹ]')

    def test_outline_retry_uses_english_with_non_english_audience(self):
        self.assertEnglish(planner_prompts._SYSTEM, planner_prompts._OUTLINE, planner_prompts._WRITE,
                           planner_prompts._REPAIR, planner_prompts._CRITIQUE)
        planner = ActionStoryPlanner(self.llm, language='vi-VN', final_speed=1, job_dir=self.path)
        self.llm.ask_json.side_effect = [{}, InterruptedError('captured retry')]
        with self.assertRaises(InterruptedError):
            planner._plan_outlines({}, {}, 1)
        request = self.llm.ask_json.call_args.kwargs
        data = json.loads(request['user_prompt'])
        self.assertEqual(data['language'], 'vi-VN')
        self.assertIn('independent outlines', data['revision_request'])
        self.assertIn('Write narration in the target language', request['system_prompt'])
        self.assertNotIn('"title":', request['system_prompt'])
        self.assertEnglish(request['system_prompt'], request['user_prompt'])

    def test_voice_and_visual_corrections_keep_local_diagnostics(self):
        choices = [dict(id='one'), dict(id='two')]
        self.llm.ask_json.return_value = {'voice_id': 'two'}
        with patch.object(voice, 'rank_capcut_voices_for_ai', return_value=choices):
            selected = voice.choose_voice(self.llm, {}, [{'title': 'A race'}], self.path)
        self.assertEqual(selected, 'two')
        self.assertEnglish(self.llm.ask_json.call_args.kwargs['system_prompt'])
        errors = voice._timing_errors([dict(narration='Two cars turn.', audio_duration_sec=7,
                                            evidence=[dict(screen_sec=3)])], 'en-US', 1)
        rejection = source.StoryAnchorError([dict(beat_id=2, shot_id='S7', keyword='turn', reason='No turn.')])
        reason = join_feedback([*errors, rejection])
        self.assertIn('Mở đầu', str(reason))
        self.assertIn('The hook lasts', prompt_text(reason))
        self.assertIn("S7 does not show 'turn'", prompt_text(reason))
        self.assertEnglish(prompt_text(ValueError(reason)))

    def test_timing_failure_keeps_the_shot_and_measured_keyword_position(self):
        beat = dict(beat_id=6, shot_ids=['S201'], audio_duration_sec=8.62, narration='They turn.',
                    action_anchors=[dict(shot_id='S201', keyword='turn', source_sec=1, audio_sec=.33)])
        catalog = dict(source_video='race.mp4', shots=[dict(shot_id='S201', start=0, end=2, usable=True)])
        with self.assertRaises(StoryTimingError) as exc:
            flow._fit_part([beat], catalog, 1, [])
        request = prompt_text(exc.exception)
        self.assertEnglish(request)
        for term in ('Beat 6', '8.62s', 'turn', '0.33s', 'S201'):
            self.assertIn(term, request)
        self.assertIn('Không đủ hình', str(exc.exception))

    def test_mp4_repair_persists_english_reason_separately(self):
        plan = self.path / 'action_plan.json'
        plan.write_text(json.dumps({'parts': [{'part_index': 1}]}), encoding='utf-8')
        with self.assertRaises(output.ActionStoryRevisionRequired) as exc:
            output.check_streams([dict(codec_type=kind, duration='89', start_time='0')
                                  for kind in ('video', 'audio')])
        flow.request_revision(self.path, 1, exc.exception)
        part = json.loads(plan.read_text(encoding='utf-8'))['parts'][0]
        self.assertIn('phát chung', part['revision_display'])
        self.assertIn('Exceed 90 seconds', part['revision_request'])
        self.assertEnglish(part['revision_request'])

    def test_vision_retry_and_missing_dialogue(self):
        self.assertEnglish(source._TAG, source._REFINE, source._FRAMING,
                           story.format_transcript_window([], 0, 60))
        self.llm.ask_json.side_effect = [{}, {'rows': [{'shot_id': 'S1', 'usable': True}]}]
        with patch.object(source, '_sheets'):
            source._read_batch(self.llm, None, [{'shot_id': 'S1'}], self.path, True, source._TAG, 0, 1)
        retry = self.llm.ask_json.call_args.kwargs['user_prompt']
        self.assertIn('exactly one row per ID', retry)
        self.assertEnglish(retry)

    def test_short_and_segmented_story_bible_and_cache(self):
        engine = story.StoryComprehensionEngine(self.llm)
        cues = [dict(start=i, end=i+1, text='The driver passes the old stone bridge.') for i in range(6)]
        answer = dict(story_chapters=[dict(start_sec=0, end_sec=6, title='A race')])
        self.llm.ask_json.side_effect = [answer.copy(), {}, {}, answer.copy()]
        args = (self.path, cues, 6, 'Road race', 'en')
        first = engine._analyze_story_bible(*args)
        self.assertTrue(first)
        self.assertEqual(engine._analyze_story_bible(*args), first)
        self.llm.ask_json.assert_called_once()
        chunks = [(0, 3, 'The first driver arrives.'), (3, 6, 'The second driver arrives.')]
        with patch.object(story, '_chunk_transcript_cues', return_value=chunks):
            self.assertTrue(engine._analyze_story_bible(*args, force=True))
        calls = self.llm.ask_json.call_args_list
        self.assertEqual(len(calls), 4)
        for call in calls:
            self.assertIn('Write the analysis in English', call.args[0])
            self.assertEnglish(*call.args)
        self.assertIn('Transcript segment 2/2', calls[2].args[1])
        self.assertIn('Combine the segments', calls[3].args[1])

    def test_legacy_anchor_reuse_is_bound_to_the_same_shot_and_narration(self):
        video = self.path / 'proxy.mp4'
        video.touch()
        row = dict(shot_id='S1', times=list(range(7)), narration='The car turns.', keyword='turns')
        stamp = [str(video.resolve()), video.stat().st_size, video.stat().st_mtime_ns]
        data = json.dumps([[*stamp, source._V1_CACHE_SALT], row], sort_keys=True)
        old_key = hashlib.sha256(data.encode()).hexdigest()
        (self.path / 'verified_anchors_v1.json').write_text(json.dumps({old_key: 4}), encoding='utf-8')
        found = source._refine_results(self.llm, str(video), [row], self.path)
        self.assertEqual(found['S1']['peak_index'], 4)
        self.llm.ask_json.assert_not_called()
        self.llm.ask_json.return_value = dict(rows=[dict(shot_id='S1', peak_index=2)])
        with patch.object(source.cv2, 'VideoCapture'), patch.object(source, '_sheets'):
            row['narration'] = 'The car turns again.'
            found = source._refine_results(self.llm, str(video), [row], self.path)
        self.assertEqual(found['S1']['peak_index'], 2)
        self.assertEqual(self.llm.ask_json.call_args.kwargs['system_prompt'], source._REFINE)

    def test_existing_plan_keeps_original_event_ids_after_new_analysis(self):
        video = self.path / 'movie.mp4'
        video.touch()
        media = dict(source_video=video, proxy_video=video, duration_sec=120, title='A race')
        old = self.path / 'action_evidence_v3_1.json'
        stamp = [video.stat().st_size, video.stat().st_mtime_ns]
        legacy = dict(id='old', unusable_shot_ids=[])
        old.write_text(json.dumps(dict(fingerprint=[stamp, stamp], catalog=legacy)), encoding='utf-8')
        fresh = dict(id='new', shots=[dict(shot_id='S1', usable=True, clean_start=1, clean_end=4)])
        answer = dict(S1=dict(usable=True, event_id='E1', subject='Car', action='turns'))
        args = (self.llm, media, self.path, 'en-US', True)
        with patch.object(source.ShotIndexer, 'build_catalog', return_value=fresh), \
                patch.object(source, '_vision', return_value=answer) as analyze:
            self.assertEqual(source.analyze_source(*args)[0]['id'], 'new')
            self.assertEqual(source.analyze_source(*args, evidence_version=3)[0]['id'], 'old')
            self.assertEqual(source.analyze_source(*args)[0]['id'], 'new')
        analyze.assert_called_once()

    def test_youtube_track_preference_and_verbatim_dialogue(self):
        module = Mock()
        fetch = module.YouTubeTranscriptApi.return_value.fetch
        fetch.return_value = [dict(start=0, duration=2, text='Original dialogue')]
        with patch.dict(sys.modules, {'youtube_transcript_api': module}):
            self.assertTrue(ReviewPipeline._try_fetch_youtube_srt('https://youtu.be/ABCDEFGHIJK', self.path / 'source.srt', language='en'))
        fetch.assert_called_once_with('ABCDEFGHIJK', languages=['en'])
        timeline = self.path / 'shot_timeline.txt'
        timeline.write_text('S001 | Thoại: Xin chào', encoding='utf-8')
        _write_shot_timeline(self.path, [dict(usable=True, shot_id='S001', start=0, end=2, duration=2,
                                              motion_score=1, srt_text='Xin chào')])
        self.assertIn(' | Dialogue: Xin chào', timeline.read_text(encoding='utf-8'))

    def test_legacy_title_styles_only_request_hashtags(self):
        self.assertEqual(titles.resolve_title_language('condense', sample_text='Race day'), 'English')
        self.assertEqual(titles.resolve_title_language('review', 'vi-VN'), 'Vietnamese')
        self.assertIn('#trending', titles.infer_fallback_hashtags('Nhà vô địch', 'English'))
        self.assertIn('#xuhuong', titles.infer_fallback_hashtags('Road race', 'Vietnamese'))
        self.llm.ask_json.return_value = {'best_title': 'What happened when the car crossed the bridge',
                                          'hashtags': ['#bridge']}
        args = (self.llm, self.path, 'Original title', 'Opening', 'Body', 'English')
        for style in ('keep_original', 'question', 'shock', 'story', 'custom'):
            self.llm.ask_json.reset_mock()
            pack = titles.generate_viral_post_pack(*args, title_style=style, custom_title_prompt='Giữ nguyên tên riêng')
            self.llm.ask_json.assert_called_once()
            system, user = self.llm.ask_json.call_args.args
            self.assertEnglish(system, user)
            self.assertIn('hashtags', system)
            self.assertNotIn('best_title', system + user)
            self.assertEqual(pack['title'], 'Original title')
            self.assertEqual(pack['tiktok_caption'], 'Original title #bridge')
