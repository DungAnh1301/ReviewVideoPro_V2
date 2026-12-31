"""Offline regression coverage for the optional Review AI scene effects stem."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from core import review_scene_fx as fx


class ReviewSceneFXTests(unittest.TestCase):
    def setUp(self):
        self.dest = Path(self.enterContext(TemporaryDirectory())) / 'track.wav'

    def read(self, duration):
        with wave.open(str(self.dest), 'rb') as stream:
            self.assertEqual((stream.getframerate(), stream.getnchannels(), stream.getsampwidth()), (44100, 2, 2))
            self.assertEqual(stream.getnframes(), round(duration * 44100))
            return np.frombuffer(stream.readframes(stream.getnframes()), '<i2').reshape(-1, 2).astype(float) / 32768

    def test_literal_sound_needs_moving_visual_subject(self):
        descriptions = ['', 'A man reads a newspaper.', 'No plane is flying.', 'A diagram of a jet taking off',
                        'A parked aircraft on the runway', 'An illustrated airplane passes an icon.']
        for visual in descriptions:
            clip = dict(start=0., duration=3., visual=visual, narration='A jet passes overhead.',
                        visual_focus='The aircraft is flying.', anchor_phrase='jet')
            self.assertFalse(any(e['kind'].startswith('aircraft') for e in fx._plan([clip], 3.)), visual)

    def test_different_footage_uses_different_sounds(self):
        rows = ['Máy bay cất cánh.', 'An aircraft flies overhead', 'A jet taxiing', 'A car drives past',
                'Mưa lớn trong rừng', 'Waves crash on the beach']
        clips = [dict(start=i*4, duration=2, visual=v) for i, v in enumerate(rows)]
        events = fx._plan(clips, 24.)
        self.assertEqual([e['kind'] for e in events], ['aircraft_takeoff', 'aircraft_pass', 'aircraft_taxi',
                                                     'vehicle', 'rain', 'water'])

    def test_group_overview_honors_direction_and_avoids_repetition(self):
        for visual, expected in [('Animated text, followed by a jet taxiing.', 4.),
                                 ('Aircraft landing gear fades into an illustrated apron.', 0.)]:
            clips = [dict(start=i*4, duration=4., shot_id=str(i), visual=visual, verified=False) for i in range(2)]
            cues = [e for e in fx._plan(clips, 8) if e['kind'].startswith('aircraft')]
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0]['time'], expected)
            self.assertLessEqual(cues[0]['level_db'], -35)

    def test_anchor_and_transition_use_final_clock_and_quotes_stay_clear(self):
        clips = [dict(start=1.2, duration=2., beat_id=1, shot_id='A', anchor_time=2.4),
                 dict(start=3.2, duration=3., beat_id=2, shot_id='B', visual='Aircraft taking off.'),
                 dict(start=8., duration=3., beat_id=3, shot_id='C', visual='A label appears.')]
        duration = 9.1234
        result = fx.build_effects(self.dest, list(reversed(clips)), duration)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result['counts'], dict(impact=1, swish=1, aircraft_takeoff=1, tick=1))
        impact, swish, engine, _ = result['events']
        self.assertEqual(impact['time'], 2.4)
        self.assertAlmostEqual(swish['time'] + swish['duration']/2, 3.2)
        self.assertEqual(engine['time'], 3.2)
        x = self.read(duration)
        self.assertFalse(x[:round(2.4*44100)].any())
        self.assertFalse(x[round(6.2*44100):8*44100].any())
        self.assertGreater(np.max(np.abs(x)), .02)
        self.assertLess(np.max(np.abs(x)), .35)
        self.assertFalse(np.array_equal(x[:, 0], x[:, 1]))
        fx.build_effects(self.dest, clips, duration)
        np.testing.assert_array_equal(x, self.read(duration))

    def test_blank_stem_is_silent_and_malformed_duration_fails(self):
        self.assertEqual(fx.build_effects(self.dest, [], 1.003)['event_count'], 0)
        self.assertFalse(self.read(1.003).any())
        for duration in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                fx.build_effects(self.dest, [], duration)

    def test_cancel_during_render_does_not_publish_partial_file(self):
        self.dest.write_bytes(b'previous')
        with patch.object(fx.cancel_manager, 'check_cancelled', side_effect=[None, None, InterruptedError()]):
            with self.assertRaises(InterruptedError):
                fx.build_effects(self.dest, [], 25.)
        self.assertEqual(self.dest.read_bytes(), b'previous')
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])
