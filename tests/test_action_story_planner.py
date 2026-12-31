"""Offline contract checks for Action Story. No production settings, models or media required."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from review_engine.action_story_planner import ActionStoryPlanner, StoryTimingError


class FakeLLM:
    def __init__(self, *answers):
        self.calls = []
        self.answers = iter(answers)

    def ask_json(self, *, system_prompt, user_prompt, job_dir, prefer_tier):
        self.calls.append(json.loads(user_prompt))
        answer = next(self.answers)
        if isinstance(answer, BaseException):
            raise answer
        return copy.deepcopy(answer)


OK = {'approved': True, 'issues': []}
WRONG_PERSON = dict(beat_id=4, shot_id='S1_11', kind='identity',
                    evidence='Beat 4 nhầm người, chỉ thấy tay đua áo đỏ.', fix='Nêu rõ màu áo.')
WRONG_ACTION = dict(beat_id=3, shot_id='S1_6', kind='action',
                    evidence='Hình cho thấy bánh xe trượt sang trái.', fix='Sửa hướng trượt.')
FIX_PERSON = dict(beat_id=4, narration='Tay đua áo đỏ chống chân xuống nước.')
FIX_ACTION = dict(beat_id=3, narration='Bánh trước trượt sang trái.')


def rejection(*errors):
    return {'approved': False, 'issues': list(errors)}


def catalog(count=1):
    shots = []
    for part in range(1, count + 1):
        for n in range(1, 26):
            start = len(shots) * 6.0
            shots.append(dict(shot_id=f'S{part}_{n}', event_id=f'E{part}', start=start, end=start + 6,
                              visual_summary=f'Xe {part} qua cầu, vị trí {n}', visual_appeal=9 if n == 5 else 6,
                              subject=f'Xe {part}', action='Qua cầu', state_in=f'trước {n}',
                              state_out=f'sau {n}', peak_sec=start + 2.5, usable=True))
    return {'shots': shots}


def outlines(count=1):
    return {'parts': [dict(part_index=i, title=f'Xe {i} lên cầu', goal='Bám theo nhóm trước',
                           obstacle='Lối hẹp', response='Chọn đường vòng', outcome='Đuổi kịp',
                           hook_question='Ai ra khỏi cầu trước?', mix_level='light',
                           mix_reason='Giữ liền pha đuổi', hook_shot_id=f'S{i}_5', event_ids=[f'E{i}'])
                      for i in range(1, count + 1)], 'same_event_groups': []}


def script(part=1):
    rows = [('hook', [5], 'Xe đỏ rẽ xuống suối.', 'rẽ'),
            ('setup', range(1, 5), 'Trước đó, đường chỉ vừa một xe.', ''),
            ('obstacle', range(6, 11), 'Bánh trước trượt sang phải.', 'trượt'),
            ('response', range(11, 16), 'Tay đua chống chân xuống nước.', 'chống chân'),
            ('action', range(16, 21), 'Anh lấy lại thăng bằng.', 'lấy lại'),
            ('payoff', range(21, 26), 'Xe đỏ đuổi kịp cả nhóm.', 'đuổi kịp')]
    beats = []
    for i, (role, numbers, text, key) in enumerate(rows, 1):
        ids = [f'S{part}_{n}' for n in numbers]
        beats.append(dict(beat_id=i, role=role, narration=text, new_info=f'{role} {part}', shot_ids=ids,
                          transition='Trước đó' if i == 2 else '', depends_on=[i - 1] if i > 2 else [],
                          action_anchors=[dict(keyword=key, shot_id=ids[0], source_sec=999)] if key else []))
    return {'beats': beats}


def planner(*answers, speed=1.2):
    return ActionStoryPlanner(FakeLLM(*answers), language='vi-VN', final_speed=speed, job_dir='fake')


class ActionStoryPlannerTest(unittest.TestCase):
    def test_outlines_first_grounded_script_and_authoritative_peaks(self):
        llm = planner(outlines(2), script(1), OK, script(2), OK)
        source = catalog(2)
        original = copy.deepcopy(source)
        p1, p2 = llm.plan(source, {}, 2)
        calls = llm.llm.calls
        self.assertEqual([c['stage'] for c in calls], ['outline', 'write', 'critique', 'write', 'critique'])
        self.assertEqual(calls[0]['shots'][4]['visual_appeal'], 9)
        self.assertEqual(calls[1]['target_units'], 480)
        self.assertEqual(calls[1]['language'], 'vi-VN')
        self.assertEqual({s['event_id'] for s in calls[1]['shots']}, {'E1'})
        self.assertEqual(p2['event_ids'], ['E2'])
        self.assertEqual(p1['available_final_sec'], 125)
        self.assertEqual(p1['beats'][0]['action_anchors'][0]['source_sec'], 26.5)
        self.assertEqual(p1['beats'][1]['state_out'], 'sau 4')
        self.assertEqual(p1['beats'][1]['action_anchors'], [])
        for i, beat in enumerate(p1['beats'], 1):
            self.assertEqual(beat['narration'], beat['voice_text'])
            self.assertEqual((beat['beat_id'], beat['beat_index']), (i, i))
            self.assertFalse(beat['original_insert']['enabled'])
        self.assertEqual(source, original)

    def test_no_llm_if_not_strictly_over_90_after_speed(self):
        for speed in (0.75, 1, 1.2, 1.5, 2):
            with self.subTest(speed=speed):
                p = planner(speed=speed)
                source = catalog()
                for i, s in enumerate(source['shots']):
                    s.update(start=i * 3.6 * speed, end=(i + 1) * 3.6 * speed)
                with self.assertRaisesRegex(ValueError, 'Part 1/1'):
                    p.plan(source, {}, 1)
                self.assertFalse(p.llm.calls)

    def test_preflight_counts_clean_interval_union_and_honors_blocklist(self):
        source = catalog()
        source['unusable_shot_ids'] = [f'S1_{i}' for i in range(1, 6)]
        source['shots'].append(dict(source['shots'][-1], shot_id='duplicate_view'))
        source['shots'][-2]['black_dip_intervals'] = [(144.5, 149.5)]
        with self.assertRaisesRegex(ValueError, 'Thiếu chất liệu'):
            planner().plan(source, {'content_profile': {'unusable_shot_ids': ['S1_6', 'S1_7']}}, 1)

    def test_malformed_outline_and_replay_across_parts_are_replanned(self):
        bad = outlines(2)
        bad['same_event_groups'] = [['E1', 'E2']]
        p = planner(None, bad, outlines(2), script(1), OK, script(2), OK)
        self.assertEqual(len(p.plan(catalog(2), {}, 2)), 2)
        self.assertIn('already used', p.llm.calls[2]['revision_request'])

    def test_ten_parts_use_full_long_catalog_including_final_shot(self):
        answers = [outlines(10)]
        for i in range(1, 11):
            answers.extend([script(i), OK])
        p = planner(*answers)
        parts = p.plan(catalog(10), {}, 10)
        self.assertEqual(len(parts), 10)
        self.assertEqual(len(p.llm.calls[0]['shots']), 250)
        self.assertEqual(parts[-1]['beats'][-1]['shot_ids'][-1], 'S10_25')

    def test_flashback_needs_transition_on_return_and_is_not_allowed_in_light_body(self):
        info = outlines()
        info['parts'][0]['mix_level'] = 'medium'
        candidate = script()
        a, b, c = candidate['beats'][2:5]
        a['shot_ids'], b['shot_ids'] = b['shot_ids'], a['shot_ids']
        for row in (a, b):
            row['action_anchors'][0]['shot_id'] = row['shot_ids'][0]
        b.update(transition='Lúc trước', narration='Lúc trước, tay đua chống chân xuống nước.')
        fixed = copy.deepcopy(candidate)
        fixed['beats'][4].update(transition='Bây giờ', narration='Bây giờ anh lấy lại thăng bằng.')
        p = planner(info, candidate, fixed, OK)
        p.plan(catalog(), {}, 1)
        self.assertIn('Beat 5', p.llm.calls[2]['revision_request'])
        p = planner(outlines(), fixed, script(), OK)
        p.plan(catalog(), {}, 1)
        self.assertIn('light mixing', p.llm.calls[2]['revision_request'])

    def test_not_enough_selected_footage_and_invalid_peak_fail_before_review(self):
        source = catalog()
        source['shots'][4]['black_dip_intervals'] = [[26, 27]]
        with self.assertRaisesRegex(ValueError, 'peak_sec'):
            planner(*[outlines()] * 3).plan(source, {}, 1)
        short = script()
        for b in short['beats']:
            b['shot_ids'] = b['shot_ids'][:1]
        with self.assertRaisesRegex(ValueError, 'Bổ sung cảnh'):
            planner(outlines(), *[short] * 3).plan(catalog(), {}, 1)

    def test_rejects_bad_evidence_and_causal_errors_before_critic(self):
        edits = [(0, {'role': 'setup'}), (0, {'action_anchors': []}),
                 (1, {'beat_id': True}), (1, {'transition': ''}), (1, {'shot_ids': ['S1_5']}),
                 (1, {'shot_ids': ['S999']}), (1, {'shot_ids': ['S1_1', 'S1_1']}),
                 (1, {'narration': '  '}), (2, {'depends_on': [4]}), (2, {'new_info': 'setup 1'}),
                 (2, {'narration': 'Bánh xe trượt rồi lại trượt.'}),
                 (2, {'action_anchors': [{'shot_id': 'S1_25', 'keyword': 'trượt'}]}),
                 (2, {'action_anchors': [{'shot_id': 'S1_6', 'keyword': 'bật'}]}),
                 (3, {'shot_ids': ['S1_11', 'S1_15', 'S1_13']}), (5, {'role': 'action'})]
        for index, change in edits:
            with self.subTest(change=change):
                bad = script()
                bad['beats'][index].update(change)
                p = planner(outlines(), bad, script(), OK)
                p.plan(catalog(), {}, 1)
                self.assertEqual([c['stage'] for c in p.llm.calls], ['outline', 'write', 'write', 'critique'])

    def test_critic_rejects_semantic_error_and_rechecks_revision(self):
        p = planner(outlines(), script(), rejection(WRONG_PERSON), {'patches': [FIX_PERSON]}, OK)
        part = p.plan(catalog(), {}, 1)[0]
        self.assertIn('nhầm người', p.llm.calls[3]['revision_request'])
        self.assertEqual(p.llm.calls[3]['edit_beats'], [4])
        self.assertEqual(p.llm.calls[4]['recheck_beats'], [3, 4, 5])
        self.assertEqual(part['beats'][3]['narration'], FIX_PERSON['narration'])
        self.assertEqual(part['script_review']['attempt'], 2)

    def test_estimates_are_advice_and_not_part_of_factual_review(self):
        source = catalog()
        source['shots'][4].update(start=24, end=28.671, peak_sec=27.270)
        advice = dict(kind='timing_estimate', fix='Rút về 100 giây')
        p = ActionStoryPlanner(FakeLLM(outlines(), script(), dict(rejection(advice), suggestions=['Câu dài'])),
                               language='en-US', final_speed=1.2)
        part = p.plan(source, {}, 1)[0]
        _, write, critique = p.llm.calls
        self.assertEqual((write['hook_units'], write['hook_available_sec'], write['hook_peak_sec']),
                         (12, 3.893, 2.725))
        self.assertEqual(part['script_review']['suggestions'], ['Câu dài', 'Rút về 100 giây'])
        self.assertTrue(part['script_review']['approved'])
        self.assertFalse({'target_units', 'target_final_sec', 'estimated_voice_sec', 'estimated_hook_sec',
                          'available_final_sec', 'hook_units', 'units_per_final_sec', 'reason'} & critique.keys())

    def test_minor_details_and_camera_preferences_do_not_trigger_rewrites(self):
        notes = [dict(kind=k, fix=k) for k in ('minor_detail', 'minor_crop', 'shot_choice', 'pacing')]
        p = planner(outlines(), script(), rejection(*notes))
        part = p.plan(catalog(), {}, 1)[0]
        self.assertEqual(part['script_review']['suggestions'], [n['fix'] for n in notes])
        self.assertEqual([c['stage'] for c in p.llm.calls], ['outline', 'write', 'critique'])

    def test_mixed_findings_repair_latest_only_and_preserve_unchanged_lines(self):
        mixed = rejection(dict(kind='style', fix='Đổi nhịp câu'), WRONG_ACTION)
        p = planner(outlines(), script(), mixed, {'patches': [FIX_ACTION]},
                    rejection(WRONG_PERSON), {'patches': [FIX_PERSON]}, OK)
        part = p.plan(catalog(), {}, 1)[0]
        calls = p.llm.calls
        self.assertEqual([r['stage'] for r in calls], ['outline', 'write', 'critique', 'repair',
                                                      'critique', 'repair', 'critique'])
        self.assertEqual(calls[3]['blockers'], [WRONG_ACTION])
        self.assertEqual(calls[5]['draft'][2]['narration'], FIX_ACTION['narration'])
        self.assertEqual(part['beats'][2]['narration'], FIX_ACTION['narration'])
        self.assertEqual(part['beats'][3]['narration'], FIX_PERSON['narration'])
        for i in (0, 1, 4, 5):
            self.assertEqual(calls[2]['draft'][i], calls[6]['draft'][i])

    def test_measured_repair_followed_by_content_edit_keeps_first_patch(self):
        p = planner(outlines(), script(), OK, {'patches': [FIX_ACTION]},
                    rejection(WRONG_PERSON), {'patches': [FIX_PERSON]}, OK)
        part = p.plan(catalog(), {}, 1)[0]
        result = p.repair(part, 'Chỉ có 87s', catalog(), {}, [])
        self.assertEqual(p.llm.calls[3]['reason'], 'Chỉ có 87s')
        self.assertNotIn('reason', p.llm.calls[4])
        self.assertNotIn('87s', p.llm.calls[5]['reason'])
        self.assertEqual(result['beats'][2]['narration'], FIX_ACTION['narration'])
        self.assertEqual(result['beats'][3]['narration'], FIX_PERSON['narration'])
        self.assertNotEqual(result['beats'][2]['narration'], part['beats'][2]['narration'])

    def test_timing_repair_must_address_each_failed_beat_before_review(self):
        p = planner(outlines(), script(), OK, {'patches': [FIX_ACTION]},
                    {'patches': [FIX_ACTION, dict(beat_id=4, new_info='Đổi ghi chú')]},
                    {'patches': [FIX_ACTION, FIX_PERSON]}, OK)
        part = p.plan(catalog(), {}, 1)[0]
        # Refinement happened after approval. Resetting its peak alone cannot fix the voice.
        part['beats'][3]['action_anchors'][0]['source_sec'] += .27
        result = p.repair(part, StoryTimingError('Trễ 0,45s', (3, 4)), catalog(), {}, [])
        repairs = p.llm.calls[3:-1]
        self.assertEqual([c['timing_beats'] for c in repairs], [[3, 4]] * 3)
        self.assertEqual([c['reason'] for c in repairs], ['Trễ 0,45s'] * 3)
        self.assertIn('[4]', repairs[-1]['revision_request'])
        self.assertNotIn('timing_beats', p.llm.calls[-1])
        self.assertEqual(result['beats'][3]['narration'], FIX_PERSON['narration'])

    def test_detailed_visual_feedback_survives_timing_edits_and_blocks_repeated_claims(self):
        wrong = dict(beat_id=3, narration=script()['beats'][2]['narration'])
        p = planner(outlines(), script(), OK, {'patches': [FIX_ACTION]}, OK,
                    {'patches': [wrong, FIX_PERSON]}, {'patches': [FIX_PERSON]}, OK)
        source = catalog()
        part = p.plan(source, {}, 1)[0]
        notes = [dict(beat_id=3, shot_id='S1_6', keyword='trượt', narration=wrong['narration'],
                      reason='Bánh trước trượt sang trái.')]
        part['visual_feedback'] = notes
        fixed = p.repair(part, 'Sai hướng trượt', source, {}, [])
        saved = json.loads(json.dumps(fixed))
        final = p.repair(saved, StoryTimingError('Thiếu hình', (4,)), source, {}, [])
        self.assertEqual(final['visual_feedback'], notes)
        self.assertEqual(final['beats'][2]['narration'], FIX_ACTION['narration'])
        for call in p.llm.calls[3:]:
            self.assertEqual(call['visual_feedback'], notes)
        self.assertIn('repeats a rejected claim', p.llm.calls[-2]['revision_request'])
        self.assertEqual([c['stage'] for c in p.llm.calls[-3:]], ['repair', 'repair', 'critique'])

    def test_changing_or_removing_only_the_keyword_cannot_hide_rejected_narration(self):
        partial = dict(beat_id=3, action_anchors=[dict(shot_id='S1_6', keyword='Bánh trước')])
        removed = dict(beat_id=3, action_anchors=[])
        p = planner(outlines(), script(), OK, {'patches': [partial]}, {'patches': [removed]},
                    {'patches': [FIX_ACTION]}, OK)
        part = p.plan(catalog(), {}, 1)[0]
        part['visual_feedback'] = [dict(beat_id=3, shot_id='S1_6', keyword='trượt',
                                        narration='BÁNH TRƯỚC trượt sang phải!', reason='Sai hướng.')]
        result = p.repair(part, 'Sửa hướng', catalog(), {}, [])
        self.assertEqual(result['beats'][2]['narration'], FIX_ACTION['narration'])
        self.assertEqual([c['visual_beats'] for c in p.llm.calls[3:6]], [[3]] * 3)
        for call in p.llm.calls[4:6]:
            self.assertIn('repeats a rejected claim', call['revision_request'])
        self.assertNotIn('visual_beats', p.llm.calls[-1])

    def test_missing_unrelated_and_cosmetic_patches_are_not_accepted(self):
        for attempt in ([FIX_PERSON], [FIX_PERSON, FIX_ACTION, dict(beat_id=1, new_info='Khác')],
                        [FIX_ACTION, dict(beat_id=4, new_info='Sửa nhầm người')]):
            with self.subTest(attempt=attempt):
                p = planner(outlines(), script(), rejection(WRONG_PERSON, WRONG_ACTION),
                            {'patches': attempt}, {'patches': [FIX_ACTION, FIX_PERSON]}, OK)
                p.plan(catalog(), {}, 1)
                self.assertEqual(p.llm.calls[3]['draft'], p.llm.calls[4]['draft'])
                self.assertEqual(p.llm.calls[4]['edit_beats'], [3, 4])
                self.assertEqual(p.llm.calls[4]['stage'], 'repair')

    def test_invalid_review_retries_critic_only_and_does_not_waive_factual_errors(self):
        for bad in ('Beat 4 nhầm người', dict(WRONG_PERSON, shot_id='S1_6'),
                    dict(WRONG_PERSON, beat_id=True), dict(WRONG_PERSON, kind='maybe'),
                    dict(WRONG_PERSON, evidence='')):
            with self.subTest(bad=bad):
                p = planner(outlines(), script(), rejection(bad), rejection(WRONG_PERSON),
                            {'patches': [FIX_PERSON]}, OK)
                result = p.plan(catalog(), {}, 1)[0]
                self.assertEqual([x['stage'] for x in p.llm.calls[2:]], ['critique', 'critique', 'repair', 'critique'])
                self.assertEqual(p.llm.calls[2]['draft'], p.llm.calls[3]['draft'])
                self.assertIn('revision_request', p.llm.calls[3])
                self.assertEqual(result['beats'][3]['narration'], FIX_PERSON['narration'])

    def test_retry_failed_part_from_best_saved_draft_requires_fresh_review(self):
        with tempfile.TemporaryDirectory() as folder:
            def run(*answers, stamp=(9, 10), speed=1.2):
                p = ActionStoryPlanner(FakeLLM(*answers), language='vi-VN', final_speed=speed,
                                       source_stamp=list(stamp), job_dir=folder)
                return p.plan(catalog(), {}, 1)[0], p.llm.calls

            with self.assertRaisesRegex(ValueError, 'Part 1.*S1_11'):
                run(outlines(), script(), rejection(WRONG_ACTION, WRONG_PERSON),
                    {'patches': [FIX_ACTION, FIX_PERSON]}, rejection(WRONG_PERSON),
                    {'patches': [dict(beat_id=4, narration='Anh áo đỏ chống chân xuống nước.')]},
                    rejection(WRONG_PERSON, WRONG_ACTION))
            checkpoint = Path(folder, 'script_drafts.json')
            self.assertTrue(checkpoint.is_file())
            self.assertFalse(Path(folder, 'action_plan.json').exists())
            patch = dict(beat_id=4, narration='Người mặc áo đỏ chống chân xuống nước.')
            result, calls = run({'patches': [patch]}, OK)
            self.assertEqual([r['stage'] for r in calls], ['repair', 'critique'])
            self.assertEqual(calls[0]['edit_beats'], [4])
            self.assertEqual(calls[0]['draft'][3]['narration'], FIX_PERSON['narration'])
            self.assertEqual(result['beats'][3]['narration'], patch['narration'])
            self.assertEqual([r['stage'] for r in run(OK)[1]], ['critique'])
            with self.assertRaisesRegex(ValueError, 'kiểm duyệt'):
                run({}, {}, {})
            for opts in (dict(stamp=(9, 11)), dict(stamp=(9, 11), speed=1.1)):
                self.assertEqual(run(outlines(), script(), OK, **opts)[1][0]['stage'], 'outline')

    def test_corrupted_draft_is_replaced_without_disabling_review(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder, 'script_drafts.json')
            checkpoint.write_text('{', encoding='utf-8')
            p = ActionStoryPlanner(FakeLLM(outlines(), script(), OK, script(), OK), language='vi-VN',
                                   final_speed=1.2, source_stamp=[1, 1], job_dir=folder)
            p.plan(catalog(), {}, 1)
            data = json.loads(checkpoint.read_text(encoding='utf-8'))
            data['parts']['1'] = {'blockers': 'invalid'}
            checkpoint.write_text(json.dumps(data), encoding='utf-8')
            p.plan(catalog(), {}, 1)
            self.assertEqual([r['stage'] for r in p.llm.calls[-2:]], ['write', 'critique'])
            self.assertEqual(json.loads(checkpoint.read_text(encoding='utf-8'))['parts']['1']['blockers'], [])

    def test_repair_preserves_other_beats_and_rechecks_anchors_and_other_parts(self):
        change = {'beat_id': 3, 'narration': 'Vừa chạm nước, bánh trước đã trượt sang phải.'}
        bad = {'patches': [dict(change, shot_ids=['S2_6'])]}
        p = planner(outlines(2), script(1), OK, script(2), OK, bad, {'patches': [change]}, OK)
        source = catalog(2)
        part, other = p.plan(source, {}, 2)
        original = copy.deepcopy(part)
        fixed = p.repair(part, 'Thiếu lời', source, {}, [other])
        self.assertEqual(original, part)
        self.assertEqual(fixed['beats'][2]['voice_text'], change['narration'])
        self.assertEqual(fixed['beats'][:2] + fixed['beats'][3:], part['beats'][:2] + part['beats'][3:])
        self.assertEqual([c['stage'] for c in p.llm.calls[-3:]], ['repair', 'repair', 'critique'])

    def test_incomplete_script_review_does_not_pass(self):
        p = planner(outlines(), script(), *[{'approved': True}] * 3)
        with self.assertRaisesRegex(ValueError, 'kiểm duyệt'):
            p.plan(catalog(), {}, 1)
        self.assertEqual([c['stage'] for c in p.llm.calls], ['outline', 'write'] + ['critique'] * 3)

    def test_cancellation_does_not_retry(self):
        p = planner(InterruptedError('cancel'))
        with self.assertRaises(InterruptedError):
            p.plan(catalog(), {}, 1)
        self.assertEqual(len(p.llm.calls), 1)


if __name__ == '__main__':
    unittest.main()
