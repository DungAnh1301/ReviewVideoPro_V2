"""Story-only effects must follow visible events on the final cut."""
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
from core import review_scene_fx as fx


class ActionFoleyTests(unittest.TestCase):
    def test_physical_action_needed_for_steps_and_door(self):
        for words in ['the driver looks back up', 'an open door', 'a walking stick', 'photo of a man walking',
                      'he is not walking', 'đứng im cạnh cửa xe', 'sắp đóng cửa', 'he stands on the steps']:
            with self.subTest(words=words):
                self.assertFalse(fx._story_motion(words))
        for words in ['kéo cửa đóng', 'bước ra rồi đóng cửa xe', 'she shuts the van door', 'door closes']:
            self.assertEqual(fx._story_motion(words), 'door_close')
        for words in ['she walks to the van', 'bước ra khỏi xe', 'he backs away']:
            self.assertEqual(fx._story_motion(words), 'footsteps')

    def test_contiguous_shots_do_not_need_whooshes_and_review_stays_unchanged(self):
        a = dict(start=0, duration=3, shot_id='A', visual='walks to the van')
        b = dict(start=3, duration=3, shot_id='B', visual='a stationary car')
        self.assertEqual([e['kind'] for e in fx._plan([a,b],6)], ['swish'])
        story = [dict(a, action_story=True),dict(b, visual='the driver is inside the car', action_story=True, continues_previous=True)]
        self.assertEqual([e['kind'] for e in fx._plan(story,6)], ['footsteps'])

    def test_local_pcm_and_anchor_timing(self):
        clips = [dict(start=0.,duration=5.,shot_id='A',visual='walking',action_story=True,
                      anchor_time=1.5,anchor_phrase='walking'),
                 dict(start=5.,duration=2.,shot_id='B',visual='closes the door',action_story=True,
                      anchor_time=6.5,anchor_phrase='closes the door')]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'fx.wav'
            result = fx.build_effects(path, clips, 7.)
            self.assertEqual(result['counts'], {'footsteps':1,'door_close':1})
            with wave.open(str(path)) as f:
                self.assertEqual(f.getnframes(),7*44100)
                samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').reshape(-1,2)
            for sec in [1.5,6.5]:
                mid=round(sec*44100)
                self.assertGreater(np.std(samples[mid-441:mid+441]),20)
            self.assertLess(np.max(np.abs(samples.astype('i'))),10000)
            self.assertFalse(np.any(samples[3*44100:5*44100]))
