"""Music follows the selected pictures, independent of playback speed and narration."""
import json
import unittest

from core.action_music_plan import plan_music


class ActionMusicPlanTests(unittest.TestCase):
    def test_story_arc_uses_final_clock_and_visual_encounters(self):
        rows = [(0, 'hook', 'man raises a fist'), (4, 'setup', 'looks out of a car'),
                (12, 'obstacle', 'arguing at the door'), (19, 'action', 'holds papers'),
                (21, 'response', 'đứng đối đầu'), (29, 'action', 'the men walk away'),
                (35, 'action', 'car speeds away'), (43, 'action', 'truy đuổi'),
                (49, 'payoff', 'the runner crosses the finish line'),
                (57, 'ending', 'hai người bắt tay')]
        beats = [dict(beat_id=i, role=role, final_start_sec=t, timeline_start=1.75*t)
                 for i, (t, role, _) in enumerate(rows)]
        clips = [dict(beat_id=i, start=t+.3, action=action) for i, (t, _, action) in enumerate(rows)]
        before = json.dumps([beats, clips])
        cues = plan_music(beats[::-1], clips[::-1], 65.013)
        self.assertEqual([(c['start'], c['mood']) for c in cues], [
            (0., 'mystery'), (12., 'tension'), (21., 'climax'), (29., 'release'),
            (35., 'action'), (49., 'climax'), (57., 'release')])
        self.assertEqual([c['end'] for c in cues], [12., 21., 29., 35., 49., 57., 65.013])
        self.assertEqual(json.dumps([beats, clips]), before)
        self.assertEqual(plan_music(beats, clips, 65.013), cues)

    def test_speech_negative_and_unused_shots_never_imply_a_fight(self):
        beat = dict(beat_id=1, role='action', narration='Two men fight', final_start_sec=0,
                    evidence=[dict(action='fighting')])
        for action in ('Neither man fights', 'talks about chasing a car', 'he suggests a fight',
                       'không đánh nhau', 'dọa đấm vào mặt', 'They refuse to fight',
                       'ready to fight', 'they don’t fight', 'he avoids a fight', ''):
            with self.subTest(action=action):
                shot = dict(beat_id=1, start=0, action=action, anchor_phrase='chase')
                self.assertEqual(plan_music([beat], [shot], 8)[0]['mood'], 'mystery')

    def test_visible_motion_is_not_suppressed_by_missing_anchor(self):
        for action in ('Two men fighting', 'she chases a thief', 'hai người đánh nhau', 'xe tăng tốc'):
            with self.subTest(action=action):
                self.assertEqual(plan_music([], [dict(start=0, visual=action, verified=False)], 6),
                                 [dict(start=0., end=6., mood='action')])

    def test_calm_profile_and_only_visible_result(self):
        beats = [dict(beat_id=i, role='obstacle', final_start_sec=i*6) for i in range(3)]
        shots = [dict(beat_id=1, start=6, action='He rips the paper in half'),
                 dict(beat_id=2, start=12, action='chasing a suspect')]
        cues = plan_music(beats, shots, 9, dict(detected_genre='peaceful nature'))
        self.assertEqual(cues, [dict(start=0., end=6., mood='mystery'),
                                dict(start=6., end=9., mood='climax')])

    def test_empty_and_partial_inputs(self):
        self.assertEqual(plan_music([], [], 0), [])
        self.assertEqual(plan_music([], [{}], .2), [dict(start=0., end=.2, mood='mystery')])
        cues = plan_music([dict(beat_id=1), dict(beat_id=2, role='payoff')],
                          [dict(beat_id=1, start=.1, action='tranh cãi'), dict(beat_id=2, start=8)], 12)
        self.assertEqual(cues, [dict(start=0., end=8., mood='tension'),
                                dict(start=8., end=12., mood='release')])
