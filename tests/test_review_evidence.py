"""Exercise Review source verification, post-TTS and rendering contracts without a provider."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.review_features import CURRENT_MODE, review_scope
from review_engine.review_evidence import (ReviewMismatch, audit_review_plan, bind_review_audio,
                                           keeps_anchor, _source, check_review_master)
from review_engine.title_hook_ai import generate_clickbait_title, infer_fallback_hashtags
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI


class ReviewEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(review_scope())
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.llm = Mock(backend='fake')
        self.engine = AdaptiveStorytellerAI(self.llm)
        self.shots = [dict(shot_id=f'S00{i+1}', start=20*i, end=20*(i+1), duration=20, usable=True)
                      for i in range(4)]
        self.catalog = dict(shots=self.shots, duration_sec=80.)
        self.comp = dict(duration_sec=80., narrative_mode='chronological', source_title='La clé oubliée — Paris !',
                         overview_shot_ids=['S001', 'S002', 'S003'],
                         content_profile={'best_hook_shot_ids': ['S002']},
                         shot_groups=[dict(group_id=i, shot_ids=[s['shot_id']])
                                      for i, s in enumerate(self.shots, 1)],
                         visual_evidence={'S002': dict(shot_id='S002', source_index=1, action='Opens the door',
                                                        time_sec=36., verified=True, confidence='high',
                                                        frame_times=[21., 28., 36., 39.])})
        self.draft = dict(chosen_angle='A forgotten key', recommended_voice_id='speaker', beats=[
            dict(beat_id=1, shot_ids=['S002'], narration='She opens the door.',
                 action_anchor=dict(shot_id='S002', phrase='opens', source_sec=1., audio_sec=3.)),
            dict(beat_id=2, shot_ids=['S001'], narration='She misplaced her key.'),
            dict(beat_id=3, shot_ids=['S003'], narration='Her dog runs outside.')])
        self.check = dict(checked_beat_ids=[1, 2, 3], patches=[])

    def create(self, *answers, **options):
        self.llm.ask_json.side_effect = [self.draft, *(answers or [self.check])]
        return self.engine.create_editorial_and_script(
            self.folder.name, self.comp, self.catalog, hook_mode='off', available_voices=[dict(id='speaker')], **options)

    def title(self, script, **options):
        return generate_clickbait_title(self.llm, self.folder.name, 'Original title', '', '', 'English',
                                         review_script=script, **options)

    def test_keep_original_does_not_infer_vehicle_repair_from_aircraft_engines(self):
        tags = infer_fallback_hashtags('The airline sold its four-engine jets', 'English')
        self.assertIn('#aviation', tags)
        self.assertNotIn('#diesel', tags)
        self.assertIn('#hangkhong', infer_fallback_hashtags('Động cơ máy bay', 'vi-VN'))
        neutral = infer_fallback_hashtags('Think about careers at this company', 'English')
        self.assertFalse({'#tattoo', '#cars', '#cooking'} & set(neutral))

    def test_other_modes_do_not_reuse_review_title_or_tags(self):
        script = self.create()['script']
        self.llm.ask_json.side_effect = None
        self.llm.ask_json.return_value = {'hashtags': ['#door']}
        for mode in ('condense', 'documentary', 'action_story', 'fast_chop'):
            with self.subTest(mode=mode):
                token = CURRENT_MODE.set(mode)
                try:
                    self.assertEqual(self.title(script), 'Original title')
                    data = json.loads((Path(self.folder.name) / 'publish_pack.json').read_text(encoding='utf-8'))
                    self.assertEqual(data['hashtags'], ['#door'])
                    self.assertIn('#diesel', infer_fallback_hashtags('aircraft engine', 'English'))
                finally:
                    CURRENT_MODE.reset(token)

    def test_shortening_rejects_unknown_beat_and_dropped_keyword(self):
        items = [dict(beat_id=1, anchor_phrase='opens', narration='She opens the door.', max_words=3)]
        self.llm.ask_json.return_value = dict(rewrites=[dict(beat_id=1, narration='She turns.'),
                                                        dict(beat_id=2, narration='She opens it.')])
        self.assertEqual(self.engine.tighten_overlong_beats(self.folder.name, items), {})
        self.llm.ask_json.return_value = dict(rewrites=[dict(beat_id=1, narration='She opens it.')])
        self.assertEqual(self.engine.tighten_overlong_beats(self.folder.name, items), {1: 'She opens it.'})

    def test_prelock_repair_and_separate_hashtag_request(self):
        self.draft['beats'][1]['shot_ids'] = ['S004']
        self.draft.update(title='An invented title', hashtags=['#writer'])
        self.check.update(title='Another title', hashtags=['#critic'])
        self.check['patches'] = [dict(beat_id=2, shot_ids=['S001'], narration='She looks for a key.',
                                      visual_focus='She pats her pocket.')]
        out = self.create(self.check, {'hashtags': ['#door', '#pet']})
        script = out['script']
        self.assertEqual(script['title'], self.comp['source_title'])
        self.assertNotIn('checked_title', script)
        self.assertNotIn('hashtags', script)
        for request in self.llm.ask_json.call_args_list:
            self.assertNotRegex(' '.join(request.args), r'\b(?:title|hashtags)\b')
        assert out['editorial_plan']['recommended_voice_id'] == 'speaker'
        self.assertEqual(script['beats'][0]['action_anchor'], dict(shot_id='S002', phrase='opens', source_sec=36.))
        self.assertEqual(script['beats'][1]['shot_ids'], ['S001'])
        self.assertEqual(script['beats'][1]['narration'], 'She looks for a key.')
        self.assertEqual(self.title(script), 'Original title')
        self.assertEqual(self.llm.ask_json.call_count, 3)
        writer, critic = [json.loads(c.args[1]) for c in self.llm.ask_json.call_args_list[:2]]
        self.assertNotIn('S004', str(writer['source']))
        self.assertEqual(writer['stage'], 'review_write')
        self.assertEqual(critic['stage'], 'review_check')
        data = json.loads((Path(self.folder.name) / 'publish_pack.json').read_text(encoding='utf-8'))
        self.assertEqual(data['hashtags'], ['#door', '#pet'])

    def test_full_coverage_and_hook_required(self):
        incomplete = dict(self.check, checked_beat_ids=[1, 2])
        self.assertTrue(self.create(incomplete, self.check)['script']['review_checked'])
        self.assertEqual(self.llm.ask_json.call_count, 3)
        self.draft['beats'][0] = dict(beat_id=1, shot_ids=['S001'], narration='Here is the door.')
        with self.assertRaisesRegex(ReviewMismatch, 'mở đầu'):
            self.create(self.check, self.check)

    def test_disallow_unseen_shot_or_unpaired_visual_edit(self):
        for patch_row in (dict(beat_id=2, shot_ids=['S003']),
                          dict(beat_id=2, shot_ids=['S004'], narration='A new line', visual_focus='A new image')):
            bad = dict(self.check, patches=[patch_row])
            with self.assertRaises(ReviewMismatch):
                self.create(bad, bad)

    def test_invalid_shot_evidence_cannot_create_time(self):
        for item in ({'verified': False}, {'confidence': 'low'}, {'time_sec': 77}, {'source_index': 2},
                     {'time_sec': float('nan')}, {'shot_id': 'S001'}, {'frame_times': []},
                     {'time_sec': 32.}, {'frame_times': 36.}):
            row = {**self.comp['visual_evidence']['S002'], **item}
            _, details, _ = _source(dict(self.comp, visual_evidence={'S002': row}), self.catalog)
            self.assertEqual(details, {})
        self.comp['visual_evidence']['S002']['verified'] = False
        with self.assertRaises(ReviewMismatch):
            self.create(self.check, self.check)

    def test_legacy_title_settings_never_replace_the_source(self):
        script = self.create()['script']
        self.llm.ask_json.side_effect = None
        self.llm.ask_json.return_value = {'best_title': 'Other', 'hashtags': ['#door']}
        self.assertEqual(self.title(script, title_style='keep_original'), 'Original title')
        self.assertEqual(self.title(script, title_style='shock_twist'), 'Original title')
        self.assertEqual(self.title(script, custom_title_prompt='Use my template'), 'Original title')
        self.assertEqual(self.title(script, prev_titles=['Original title']), 'Original title')
        self.assertEqual(self.title(dict(script, review_language='vi')), 'Original title')
        self.assertEqual(self.llm.ask_json.call_count, 7)

    def test_cancel_does_not_trigger_another_call(self):
        with self.assertRaises(InterruptedError):
            self.create(InterruptedError())
        self.assertEqual(self.llm.ask_json.call_count, 2)

    def test_anchor_is_preserved_after_shortening_and_rebound_after_tts(self):
        script = self.create()['script']
        b = script['beats'][0]
        self.assertFalse(keeps_anchor(b, 'She reopens it.'))
        self.assertFalse(keeps_anchor(b, 'She opens it, then opens it again.'))
        self.assertTrue(keeps_anchor(b, 'She opens it.'))
        b.update(audio_duration_sec=4.)
        with patch('review_engine.review_evidence._audio_marks', return_value={1: .7}):
            bind_review_audio([b], self.folder.name)
        self.assertEqual(b['action_anchor']['timing'], 'word')
        with patch('review_engine.review_evidence._audio_marks', return_value={}):
            bind_review_audio([b], self.folder.name)
        self.assertEqual(b['action_anchor']['timing'], 'estimate')
        self.assertNotEqual(b['action_anchor']['audio_sec'], .7)
        b['narration'] = 'No action remains.'
        with self.assertRaises(ReviewMismatch):
            bind_review_audio([b], self.folder.name)

    def test_anchor_solver_and_end_of_timeline_gate(self):
        beats = self.create()['script']['beats']
        for b in beats:
            b.update(audio_duration_sec=4.)
        with patch('review_engine.review_evidence._audio_marks', return_value={1: 1.25}):
            bind_review_audio(beats, self.folder.name)
        with patch('core.hardware_manager.get_hardware_profile', return_value={}):
            editor = BeatLockedEditor({})
        plan = editor.plan_timeline_from_catalog(beats, self.catalog, shot_groups=self.comp['shot_groups'])
        report = audit_review_plan(plan, beats, self.catalog, 1.25)
        self.assertAlmostEqual(report[0]['picture_sec'], 1.)
        self.assertEqual(report[0]['drift_sec'], 0.)
        clip = plan[0]['planned_shots'][0]
        clip.update(src_start=29., src_end=33.)
        with self.assertRaisesRegex(ReviewMismatch, 'hành động'):
            audit_review_plan(plan, beats, self.catalog, 1.25)
        clip.update(src_start=33., src_end=37.)
        with self.assertRaisesRegex(ReviewMismatch, 'lệch'):
            audit_review_plan(plan, beats, self.catalog, 1.25)
        clip.update(source_video='other.mp4')
        with self.assertRaisesRegex(ReviewMismatch, 'sai video'):
            audit_review_plan(plan, beats, self.catalog, 1.25)

    def test_multi_source_missing_or_crossed_id_rejected(self):
        self.comp.update(narrative_mode='multi_compilation', multi_source_info={'count': 2})
        with self.assertRaises(ReviewMismatch):
            self.create(self.check, self.check)


    def test_master_risk_budget_and_skip(self):
        def send(**kw):
            self.assertEqual(kw['retries'], 1)
            self.assertEqual(len(list(Path(kw['sheets_dir']).glob('*.jpg'))), 1)
            payload = json.loads(kw['user_prompt'])
            self.assertEqual(payload['stage'], 'review_master')
            self.assertEqual(len(payload['rows']), 4)
            return dict(rows=[dict(shot_id=row['shot_id'], verdict='support', confidence='high',
                                   frame_index=1, observation='A door opens') for row in payload['rows']])
        self.llm.ask_json.side_effect = send
        beat = dict(role='hook', review_evidence={'verified_ids': ['S002']}, narration='The door opens.',
                    planned_shots=[dict(match_level='exact')], timeline_start=12., timeline_end=16.)
        beats = [dict(beat, beat_id=i) for i in range(1, 8)]
        checks = [dict(beat_id=i, covered=['S002'], approved_fraction=1.) for i in range(1, 8)]
        report = check_review_master(self.llm, 'v', beats, checks, self.folder.name)
        self.assertEqual(report['status'], 'not_needed')
        self.llm.ask_json.assert_not_called()
        for b in beats:
            b['action_anchor'] = {'audio_sec': 1.2}
        for r in checks:
            r['timing'] = 'estimate'
        with patch('review_engine.source_evidence._row_images', side_effect=self._frames) as images:
            report = check_review_master(self.llm, 'v', beats, checks, self.folder.name)
        self.assertEqual(report['status'], 'sampled')
        self.assertEqual(report['over_budget'], [5, 6, 7])
        self.assertEqual(self.llm.ask_json.call_count, 1)
        self.assertAlmostEqual(images.call_args.args[0][0]['start'], 12.4)
        self.assertAlmostEqual(images.call_args.args[0][0]['end'], 14.)
        self.assertFalse(Path(self.llm.ask_json.call_args.kwargs['sheets_dir']).exists())

    @patch('review_engine.source_evidence._row_images')
    def test_composite_review_samples_both_ends_and_the_keyword_in_one_row(self, images):
        images.side_effect = self._frames
        self.llm.ask_json.return_value = dict(rows=[dict(shot_id='B006', verdict='support', confidence='high',
                                                       frame_index=1, observation='Airline logo')])
        beat = dict(beat_id=6, role='escalation', review_evidence={'verified_ids': ['S053', 'S060']},
                    narration='Three were sold. The rest were listed online.', action_anchor={'audio_sec': 11.1},
                    timeline_start=48., timeline_end=62., planned_shots=[dict(match_level='exact', out_duration=2.),
                                                                      dict(match_level='exact', out_duration=12.)])
        check = dict(beat_id=6, covered=['S053', 'S060'], approved_fraction=1., timing='estimate')
        report = check_review_master(self.llm, 'master.mp4', [beat], [check], self.folder.name)
        self.assertEqual(report['calls'], 1)
        row, = images.call_args.args[0]
        times = row['sample_times']
        self.assertEqual(len(times), 5)
        self.assertEqual(times, sorted(set(times)))
        self.assertTrue(48. < times[0] < 50.)
        self.assertIn(59.1, times)
        self.assertTrue(61. < times[-1] < 62.)

    @staticmethod
    def _frames(batch, folder, hq):
        (folder / 'shot_sheet_01.jpg').write_bytes(b'fake')
        return [dict(shot_id=b['shot_id'], frame_times=[b['start'] + .1 * j for j in range(1, 6)]) for b in batch]

    @patch('review_engine.source_evidence._row_images')
    def test_master_unknown_is_not_a_pass_and_contradiction_blocks(self, images):
        images.side_effect = self._frames
        beat = dict(beat_id=1, role='climax', review_evidence={'verified_ids': []}, narration='The door opens.',
                    planned_shots=[dict(match_level='exact')], timeline_start=2., timeline_end=6.)
        row = dict(beat_id=1, covered=['S002'], approved_fraction=1.)
        args = ('master.mp4', [beat], [row], self.folder.name)
        self.assertEqual(check_review_master(None, *args)['status'], 'no_provider')
        images.assert_not_called()
        bad = dict(shot_id='B001', verdict='contradiction', confidence='high', frame_index=3, observation='A car drives')
        self.llm.ask_json.side_effect = [dict(rows=[dict(bad, confidence='low')]), dict(rows=[bad, bad]),
                                         dict(rows=[dict(bad, frame_index=9)]), TimeoutError(),
                                         dict(rows=[bad]), InterruptedError()]
        for _ in range(4):
            result = check_review_master(self.llm, *args)
            self.assertEqual(result['status'], 'inconclusive')
            self.assertEqual(result['rows'][0]['verdict'], 'unknown')
        self.assertEqual(beat['review_evidence']['verified_ids'], [])
        with self.assertRaisesRegex(ReviewMismatch, 'mâu thuẫn'):
            check_review_master(self.llm, *args)
        audit = json.loads((Path(self.folder.name) / 'review_semantic_qa.json').read_text('utf-8'))
        self.assertEqual(audit['status'], 'contradiction')
        with self.assertRaises(InterruptedError):
            check_review_master(self.llm, *args)

    def test_approved_hook_must_survive_selection(self):
        self.draft['beats'][0] = dict(beat_id=1, narration='No key.', shot_ids=['S002', 'S001'])
        beat = self.create()['script']['beats'][0]
        beat.update(audio_duration_sec=4., planned_shots=[dict(shot_id='S001', src_start=5., src_end=9., out_duration=4.)])
        with self.assertRaisesRegex(ReviewMismatch, 'mở đầu'):
            audit_review_plan([beat], [beat], self.catalog, 1.)

    def test_tone_does_not_confuse_aircraft_with_crafts(self):
        from review_engine.creative_styles import resolve_creative_mode
        profile = dict(humor_allowed=False, detected_genre='Aviation documentary', story_archetype='storytelling_doc')
        comp = dict(content_profile=profile, story_bible={'core_premise':'An aircraft trade-in.'})
        self.assertEqual(resolve_creative_mode(comp, 'chronological'), 'serious_narrative')
        profile.update(detected_genre='Arts and crafts', source_audio_type='silent_or_music')
        self.assertEqual(resolve_creative_mode(comp, 'non_linear'), 'scene_locked_comedy')

    def test_pick_approved_span_before_group_extension_across_a_black_dip(self):
        shots = [dict(shot_id=f'S00{i+1}', start=i*4., end=i*4.+4., usable=True) for i in range(4)]
        shots[1]['clean_end'] = 7.5
        beat = dict(beat_id=1, role='payoff', audio_duration_sec=7.8, shot_ids=['S002','S003','S004'],
                    review_evidence=dict(overview_ids=['S002','S003','S004'],verified_ids=[]))
        groups = [dict(group_id=1, shot_ids=['S001','S002']),dict(group_id=2, shot_ids=['S003','S004'])]
        with patch('core.hardware_manager.get_hardware_profile', return_value={}):
            editor = BeatLockedEditor({})
        plan = editor.plan_timeline_from_catalog([beat],dict(shots=shots),shot_groups=groups)
        check = audit_review_plan(plan,[beat],dict(shots=shots),1.)[0]
        self.assertEqual(check['approved_fraction'],1.)
        self.assertEqual(check['covered'],['S003','S004'])
