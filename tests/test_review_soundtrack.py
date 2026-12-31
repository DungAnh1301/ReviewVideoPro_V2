"""Integration checks for the Review music, scene mixer and controls."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from core import review_soundtrack as mix
from core.bkt_db import merge_account_config
from review_engine.beat_locked_editor import _run_ffmpeg


class SoundtrackTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_settings_include_old_channels_and_zero_db(self):
        self.assertEqual(mix.settings({}), {'style': 'auto', 'effects': True, 'trim_db': -2})
        self.assertEqual(mix.settings({'review_music_trim_db': 0})['trim_db'], 0)
        self.assertEqual(mix.settings({'review_music_trim_db': 'bad'})['trim_db'], -2)
        self.assertEqual(mix.settings({'review_music': '../../track'})['style'], 'auto')
        self.assertEqual(mix.choose_score('auto', {'detected_genre': 'technology'}), 'story')
        self.assertEqual(mix.choose_score('auto', {'recommended_tone': 'solemn'}), 'calm')
        self.assertEqual(mix.choose_score('auto', {'sub_genre': 'racing'}), 'drive')
        self.assertEqual(mix.choose_score('off', {'sub_genre': 'racing'}), 'off')

    def test_volume_after_normalization_preserves_quiet_channels_and_avoids_overdrive(self):
        opts = mix.settings({})
        for level in (20, 80, 100, 120):
            self.assertEqual(mix.narration_volume(level, -14, opts, 0), level)
        self.assertAlmostEqual(mix.narration_volume(1000, -14, opts, 0), 125.89, places=2)
        self.assertEqual(mix.narration_volume(1000, -12, opts, 0), 100)
        off = mix.settings(dict(review_music='off', review_effects=False))
        self.assertEqual(mix.narration_volume(1000, -14, off, 0), 1000)
        self.assertLess(mix.narration_volume(1000, -14, off, 15), 126)

    def test_source_clock_boundaries_and_caption_isolation(self):
        shots = [dict(shot_id='V2_S1', start=4, end=6, source_video='b'),
                 dict(shot_id='V2_S2', start=6, end=9, source_video='b')]
        cut = dict(shot_id='V2_S1', src_start=5, src_end=9, out_duration=2, speed=2,
                   source_video='b', covered_shot_ids=['V2_S1', 'V2_S2'])
        beat = dict(timeline_start=4, timeline_end=6, beat_id=1, planned_shots=[cut],
                    action_anchor=dict(shot_id='V2_S2', phrase='here', source_sec=8))
        comp = dict(visual_evidence={'V2_S2': dict(verified=True, action='on the runway')},
                    shot_groups=[dict(shot_ids=['V2_S1'], visual_summary='dark')])
        a, b = mix.clip_timeline([beat], {'shots': shots}, 'a', comp, {'a': [(4, 8)], 'b': [(7, 8)]}, 2)
        self.assertEqual((a['start'], a['duration'], b['start'], b['duration']), (2., .25, 2.25, .75))
        self.assertEqual((a['speech'], b['speech']), ([], [(7, 8)]))
        self.assertEqual((a['anchor_time'], b['anchor_time']), (None, 2.75))
        self.assertEqual([a['visual'], b['visual']], ['dark', 'on the runway'])
        self.assertTrue(b['verified'])

    def test_detector_ducks_and_recovers_without_loop_clicks(self):
        voice = self.write_voice()
        with wave.open(str(voice)) as track:
            curve, _ = mix._speech_curve(track)
        self.assertGreater(curve[175], .95)
        self.assertLess(curve[30], .03)
        self.assertLess(curve[310], .05)
        t = np.arange(mix.RATE * 3) / mix.RATE
        example = np.repeat(np.sin(2 * np.pi * 23 * t)[:, None], 2, axis=1)
        long = mix._loop(example, np.arange(11 * mix.RATE))
        self.assertLess(np.max(np.abs(np.diff(long[:, 0]))), .01)
        self.assertGreater(np.std(long[-mix.RATE:]), .4)

    def write_voice(self):
        path = self.folder / 'clean.wav'
        t = np.arange(4 * mix.RATE) / mix.RATE
        mono = np.sin(2 * np.pi * 414 * t) * ((t >= 1.) & (t < 2.))
        with wave.open(str(path), 'wb') as out:
            out.setparams((2, 2, mix.RATE, 0, 'NONE', 'not compressed'))
            out.writeframesraw(np.repeat((mono * 8800).astype('<i2'), 2).tobytes())
        return path

    def build(self, config, draft=False):
        return mix.mix_review(folder=self.folder, voice=self.write_voice(), source='file',
                              beats=[], catalog={}, analysis={}, captions={}, speed=1.,
                              options=mix.settings(config), original_pct=0,
                              draft_only=draft, run_ffmpeg=_run_ffmpeg)

    def test_all_off_uses_unmodified_voice_even_with_a_previous_bed(self):
        (self.folder / 'review_bed.wav').write_bytes(b'old')
        with patch.object(mix, '_compose', side_effect=AssertionError('should not mix')):
            path, bed, report = self.build(dict(review_music='off', review_effects=False))
        self.assertEqual(path.name, 'clean.wav')
        self.assertFalse(bed or report['mixed'])

    def test_failed_or_cancelled_decoder_never_publishes_stale_mix(self):
        with patch.object(mix.cancel_manager, 'check_cancelled', side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.build({})
        self.assertFalse((self.folder / 'review_mix.m4a').exists())

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_music_in_gap_gain_in_db_all_assets_and_dry_asr(self):
        for style in ['calm', 'drive', 'story']:
            original, bed, report = self.build(dict(review_music=style, review_effects=False), draft=True)
            self.assertEqual(original.name, 'clean.wav')
            self.assertTrue(report['mixed'])
            with wave.open(bed, 'rb') as track:
                self.assertEqual(track.getnframes(), 4 * mix.RATE)
            self.assertTrue(-48 < report['rms_dbfs']['music'] < -22)
        before = original.read_bytes()
        final, _, louder = self.build(dict(review_music='story', review_music_trim_db=0, review_effects=False))
        self.assertEqual(original.read_bytes(), before)
        self.assertAlmostEqual(louder['rms_dbfs']['music'] - report['rms_dbfs']['music'], 2, delta=.02)
        data = subprocess.check_output(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(final),
                                        '-ar', '44100', '-ac', '1', '-f', 'f32le', '-'])
        decoded = np.frombuffer(data, '<f4')
        self.assertGreater(decoded[22050:40000].std(), .001)
        self.assertGreater(decoded[50000:80000].std(), .07)
        self.assertAlmostEqual(len(decoded) / mix.RATE, 4., delta=.03)


class AudioControls(unittest.TestCase):
    def test_channel_round_trip_and_mode_switch(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import app_v2
        app = app_v2.QApplication.instance() or app_v2.QApplication([])
        config = merge_account_config(dict(work_mode='review', keep_original_audio=True, original_audio_volume_pct=0))
        dlg = app_v2.ChannelMotifDialog(dict(name='Audio QA', config=config))
        self.addCleanup(dlg.deleteLater)
        self.assertFalse(dlg._review_sound.isHidden())
        self.assertTrue(dlg.chk_review_fx.isChecked())
        self.assertEqual(dlg.spn_review_trim.value(), -2)
        for mode in ('action_story', 'fast_chop', 'condense', 'documentary', 'review'):
            dlg.cmb_mode.setCurrentIndex(dlg.cmb_mode.findData(mode))
            self.assertEqual(dlg._review_sound.isHidden(), mode != 'review')
        dlg.cmb_review_music.setCurrentIndex(dlg.cmb_review_music.findData('off'))
        self.assertFalse(dlg.spn_review_trim.isEnabled())
        dlg.chk_review_fx.setChecked(False)
        dlg._on_save()
        cfg = merge_account_config(dlg.cfg)
        self.assertEqual(cfg['review_music'], 'off')
        self.assertEqual(cfg['original_audio_volume_pct'], 0)
        self.assertFalse(cfg['review_effects'])
