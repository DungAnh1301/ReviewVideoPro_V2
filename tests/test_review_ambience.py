"""Review source ambience cannot fall back to unfiltered dialogue."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from core import review_ambience as room


class ReviewAmbienceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.root / 'ambience.wav'
        self.source = self.root / 'stereo source.wav'
        self.source.touch()
        self.clip = dict(start=1., duration=3., source=str(self.source), src_start=3., src_end=9., speech=[])

    def audio(self, seconds=5):
        with wave.open(str(self.dest), 'rb') as f:
            self.assertEqual((f.getframerate(), f.getsampwidth(), f.getnchannels()), (44100, 2, 2))
            self.assertEqual(f.getnframes(), round(seconds * 44100))
            return np.frombuffer(f.readframes(f.getnframes()), '<i2').reshape(-1, 2)

    @staticmethod
    def decode(path, start, length):
        time = np.arange(round(length * 48000)) / 48000
        sample = np.sin(time * 1400) * .7
        return np.stack((sample, -sample), axis=1).astype('f')

    def test_retimed_speech_and_captions_are_both_muted(self):
        self.clip['speech'] = [(4.5, 5.5)]  # Maps to 1.75..2.25 on the final timeline.
        def detector(samples):
            # Only the right channel carries a positive detection in this example.
            return [] if samples[2] > 0 else [{'start': 76800, 'end': 92800}]  # source 7..8 s
        with patch.object(room, '_decode', side_effect=self.decode), patch.object(
                room, '_load_detector', return_value=detector):
            stats = room.build_ambience(self.dest, [self.clip], 5., 100.)
        track = self.audio()
        self.assertEqual(stats['clips_used'], 1)
        self.assertGreater(stats['active_sec'], 1.)
        self.assertTrue(np.any(track[49000:61500]))
        self.assertTrue(np.any(track[110250:119000]))
        self.assertFalse(np.any(track[:44100]))
        self.assertFalse(np.any(track[72000:106000]))
        self.assertFalse(np.any(track[132300:154350]))
        self.assertFalse(np.any(track[4 * 44100:]))
        self.assertLessEqual(abs(track).max(), .171 * 32767)

    def test_fully_captioned_voice_and_zero_gain_skip_decoder_and_vad(self):
        with patch.object(room, '_load_detector') as load, patch.object(room, '_decode') as decode:
            for clip, level in [(dict(self.clip, speech=[(1., 9.5)]), 15), (self.clip, 0)]:
                result = room.build_ambience(self.dest, [clip], 5., level)
                self.assertEqual(result['active_sec'], 0.)
                self.assertFalse(self.audio().any())
            load.assert_not_called()
            decode.assert_not_called()

    def test_missing_model_and_detector_error_both_fail_closed(self):
        with patch.object(room, '_load_detector', side_effect=ImportError):
            result = room.build_ambience(self.dest, [self.clip], 5., 15.)
            self.assertEqual(result['vad'], 'unavailable')
            self.assertFalse(self.audio().any())
        def fault(samples):
            raise ValueError('no results')
        with patch.object(room, '_load_detector', return_value=fault), patch.object(
                room, '_decode', side_effect=self.decode):
            result = room.build_ambience(self.dest, [self.clip], 5., 15.)
            self.assertEqual(result['clips_failed'], 1)
            self.assertFalse(self.audio().any())

    def test_cancel_does_not_replace_file(self):
        self.dest.write_bytes(b'previous')
        with patch.object(room, '_load_detector', return_value=lambda samples: []), patch.object(
                room, '_decode', side_effect=InterruptedError), self.assertRaises(InterruptedError):
            room.build_ambience(self.dest, [self.clip], 5., 15.)
        self.assertEqual(self.dest.read_bytes(), b'previous')
        self.assertEqual(set(self.root.iterdir()), {self.source, self.dest})

    def test_unreadable_first_source_does_not_block_other_sources(self):
        bad = dict(self.clip, start=0, duration=1, source=str(self.root / 'bad.mp4'))
        with patch.object(room, '_load_detector', return_value=lambda samples: []), patch.object(
                room, '_decode', side_effect=self.decode):
            r = room.build_ambience(self.dest, [self.clip, bad], 2.5, 15.)
        self.assertEqual(r['clips_failed'], 1)
        self.assertEqual(r['clips_used'], 1)
        track = self.audio(2.5)
        self.assertFalse(track[:44100].any())
        self.assertTrue(track[44100:].any())
        self.assertLess(abs(int(track[-1, 1])), 2)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_local_cpu_detector_on_real_noise_wav(self):
        samples = np.random.default_rng(125).normal(size=(48000 * 3, 2)) * 2500
        with wave.open(str(self.source), 'wb') as f:
            f.setparams((2, 2, 48000, len(samples), 'NONE', 'not compressed'))
            f.writeframes(samples.astype('<i2').tobytes())
        clip = dict(self.clip, src_start=.2, src_end=2.8, duration=2.)
        stats = room.build_ambience(self.dest, [clip], 5., 15.)
        self.assertEqual(stats['vad'], 'silero_cpu')
        self.assertGreater(stats['active_sec'], 1.9)
        self.assertEqual(stats['clips_used'], 1)
        self.assertTrue(self.audio().any())
