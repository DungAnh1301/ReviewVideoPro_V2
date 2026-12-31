"""Exercise the adaptive score through the production decoder and streaming mixer."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from core import review_soundtrack as mix


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
class ActionMusicMixTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stack = self.enterContext(ExitStack())

    @staticmethod
    def ffmpeg(cmd, label):
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)

    def decode(self, path, output):
        self.ffmpeg(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-ac', '2', '-ar', '44100',
                     '-c:a', 'pcm_s16le', str(output)], 'decode')

    def build(self, style='auto', story=True):
        dry = self.folder / 'voice.wav'
        t = np.arange(2*mix.RATE) / mix.RATE
        with wave.open(str(dry), 'wb') as f:
            f.setparams((2, 2, mix.RATE, 0, 'NONE', ''))
            f.writeframesraw(np.repeat((np.sin(t*1300)*5000).astype('<i2'), 2).tobytes())
        opts = (mix.story_settings(dict(action_music=style, action_effects=False)) if story else
                mix.settings(dict(review_music=style, review_effects=False)))
        return mix.mix_review(folder=self.folder, voice=dry, beats=[], source='none', catalog={}, speed=1.5,
                              analysis={'content_profile': {'detected_genre': 'sports'}}, captions={},
                              options=opts, original_pct=0, draft_only=True, run_ffmpeg=self.ffmpeg,
                              action_story=story)

    def test_manual_music_off_and_review_never_request_scene_music(self):
        with patch.object(mix, '_adaptive_score', side_effect=AssertionError):
            for style, story, expected in [('off', True, 'off'), ('calm', True, 'calm'),
                                            ('drive', True, 'drive'), ('story', True, 'story'),
                                            ('auto', False, 'drive')]:
                with self.subTest(style=style, story=story):
                    dry, bed, info = self.build(style, story)
                    self.assertEqual(info['style'], expected)
                    self.assertEqual(dry.name, 'voice.wav')
                    self.assertEqual(bool(bed), expected != 'off')
                    self.assertNotIn('cues', info)

    def test_missing_arrangement_uses_old_score_but_stop_is_never_swallowed(self):
        with patch.object(mix, '_adaptive_score', side_effect=FileNotFoundError):
            _, bed, info = self.build()
            self.assertEqual((info['fallback_from'], info['style']), ('adaptive', 'drive'))
            self.assertTrue(bed and info['mixed'])
        with patch.object(mix, '_adaptive_score', side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.build()

    def test_all_arrangements_keep_time_at_edges_block_splits_and_loop(self):
        names = ['mystery', 'tension', 'action', 'climax', 'release']
        cues = [dict(start=8.*i, end=8.*(i+1) if i<4 else 90., mood=m) for i,m in enumerate(names)]
        score = mix._adaptive_score(self.stack, self.folder, self.decode, cues)
        r = mix.RATE
        # First action at 16s puts a loop boundary at 80s, inside the last cue.
        for sec in [8, 16, 24, 32, 80]:
            edge = sec*r
            together = score(edge-r, 2*r)
            split = np.concatenate([score(edge-r, r-97), score(edge-97, 97), score(edge, r)])
            np.testing.assert_allclose(together, split, atol=1e-6)
            self.assertLess(np.max(np.abs(together[r]-together[r-1])), .45)
            self.assertGreater(float(np.min(np.std(together.reshape(20,-1),axis=1))), .09)
        for i,m in enumerate(names):
            block = score((i*8+2)*r, 4*r)
            measured = 10*np.log10(np.mean(block**2))
            self.assertAlmostEqual(measured, mix._ACTION_LEVEL[m], delta=1.6)
        self.assertFalse(np.array_equal(score(3*r, r),score(11*r,r)))
        np.testing.assert_array_equal(score(4*r, r), score(4*r, r))

    def test_fast_cues_do_not_cause_holes_and_trim_still_controls_music(self):
        cues = [dict(start=0.,end=.55,mood='mystery'),dict(start=.55,end=.7,mood='action'),
                dict(start=.7,end=4.,mood='mystery')]
        with patch.object(self, 'decode', wraps=self.decode) as decode:
            score=mix._adaptive_score(self.stack, self.folder, decode, cues)
            self.assertEqual(decode.call_count,2)
        def level(duck,trim):
            return mix._compose(self.folder/'mix.wav',4*mix.RATE,np.full(401,duck),0,score,trim,{})['music']
        level_db = level(0,-2)
        self.assertAlmostEqual(level(0,0)-level_db,2,delta=.02)
        self.assertAlmostEqual(level(1,-2)-level_db,-4.4,delta=.02)
        self.assertGreater(np.std(score(int(.6*mix.RATE),400)), .08)
