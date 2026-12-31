"""Review AI soundtrack checks on private local drafts, with no CapCut process."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

from review_engine import capcut_draft_exporter as exporter


class ReviewDraftAudioTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / 'source.mp4'
        self.video.write_bytes(b'placeholder')
        self.voice = self.wav('voice.wav', 2)
        self.bed = self.wav('nhạc & hiệu ứng.wav', 5)
        self.beat = dict(kind='beat', video_path=str(self.video), audio_path=str(self.voice),
                         duration_sec=2.0, playback_speed=1.25)
        self.enterContext(patch.object(exporter, '_probe_video_stream_duration', return_value=2.05))
        self.enterContext(patch.object(exporter, '_probe_video_display_size', return_value=(1920, 1080)))

    def wav(self, filename, seconds, sample=2):
        path = self.root / filename
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
            wav.writeframes(struct.pack('<hh', 1, sample) * int(44100 * seconds))
        return path

    def draft(self, **kwargs):
        kwargs.setdefault('segment_manifest', [self.beat, self.beat])
        directory = exporter.export_to_capcut_draft('Test', self.root / 'drafts', **kwargs)
        data = json.loads((directory / 'draft_content.json').read_text(encoding='utf-8'))
        meta = json.loads((directory / 'draft_meta_info.json').read_text(encoding='utf-8'))
        self.assertEqual(data['duration'], meta['tm_duration'])
        self.assertEqual(data['duration'], sum(s['target_timerange']['duration']
                                              for s in data['tracks'][0]['segments']))
        return directory, data, [t for t in data['tracks'] if t['type'] == 'audio']

    def test_distinct_local_bed_respects_narration_gain_and_plays_at_final_speed(self):
        for gain, bounded in ((0.4, 0.4), (1., 1.), (10., 10.), (20., 10.)):
            with self.subTest(gain=gain):
                directory, data, (voice, bed) = self.draft(review_bed_path=str(self.bed), audio_volume=gain)
                self.assertEqual(bed['name'], 'Âm nền Review AI')
                self.assertEqual(data['duration'], 3_200_000)
                self.assertEqual(len(voice['segments']), 2)
                self.assertEqual(voice['segments'][0]['speed'], 1.25)
                segment, = bed['segments']
                self.assertEqual(segment['speed'], 1.)
                self.assertEqual(segment['volume'], bounded)
                self.assertEqual(segment['volume'], voice['segments'][0]['volume'])
                self.assertEqual(segment['source_timerange'], dict(start=0, duration=3_200_000))
                self.assertEqual(segment['source_timerange'], segment['target_timerange'])
                materials = {a['id']: a for a in data['materials']['audios']}
                self.assertEqual(len(materials), 3)
                saved = materials[segment['material_id']]
                self.assertEqual(saved['duration'], 5_000_000)
                copy = Path(saved['path'])
                self.assertEqual(copy.parent, directory / 'Resources')
                self.assertEqual(copy.read_bytes(), self.bed.read_bytes())

    def test_loud_voice_and_bed_share_peak_limit_at_1000_percent(self):
        loud = dict(self.beat, audio_path=str(self.wav('loud.wav', 2, -32768)))
        bed_path = str(self.wav('bed.wav', 5, 8192))
        for requested, expected in [(10., .82 / 1.25), (.4, .4)]:
            with self.subTest(requested=requested):
                _, _, (voice, bed) = self.draft(segment_manifest=[self.beat, loud],
                                                review_bed_path=bed_path, audio_volume=requested)
                for seg in voice['segments'] + bed['segments']:
                    self.assertAlmostEqual(seg['volume'], expected)
                    self.assertLessEqual(seg['volume'] * 1.25, .820001)
        _, _, (legacy_voice,) = self.draft(segment_manifest=[loud], audio_volume=10.)
        self.assertEqual(legacy_voice['segments'][0]['volume'], 10.)

    def test_embedded_dialogue_has_peak_headroom_without_summing_sequential_beats(self):
        insert = dict(self.beat, kind='insert', has_embedded_audio=True, audio_path='',
                      embedded_audio_volume=10.)
        beat = dict(self.beat, audio_path=str(self.wav('beat.wav', 2, 16384)))
        bed_path = str(self.wav('bed.wav', 5, 8192))
        _, data, (voice, bed) = self.draft(segment_manifest=[insert, beat],
                                           review_bed_path=bed_path, audio_volume=10.)
        embedded, silent = data['tracks'][0]['segments']
        self.assertEqual(silent['volume'], 0.)
        for seg in [embedded, *voice['segments'], *bed['segments']]:
            self.assertAlmostEqual(seg['volume'], .82 / 1.25)

    def test_short_bed_does_not_change_picture_or_voice_duration(self):
        _, data, (voice, bed) = self.draft(review_bed_path=str(self.wav('short.wav', 1)))
        self.assertEqual(data['duration'], 3_200_000)
        self.assertEqual(voice['segments'][1]['target_timerange']['start'], 1_600_000)
        self.assertEqual(bed['segments'][0]['target_timerange']['duration'], 1_000_000)

    def test_hook_flash_stays_and_whoosh_is_not_doubled_or_unmuted(self):
        hook = dict(self.beat, kind='hook', audio_path='', has_embedded_audio=True)
        for options, expected in [({}, ['Hook Whoosh', '']),
                                  ({'review_bed_path': str(self.bed)}, ['', 'Âm nền Review AI']),
                                  ({'review_effects_enabled': False}, [''])]:
            with self.subTest(options=options):
                directory, data, tracks = self.draft(segment_manifest=[hook, self.beat], **options)
                self.assertIn('Hook Flash', [t['name'] for t in data['tracks']])
                self.assertEqual([track['name'] for track in tracks], expected)
                self.assertEqual((directory / 'Resources' / 'sfx_hook_whoosh.wav').exists(), not options)

    def test_single_video_uses_previously_mixed_audio_only(self):
        with patch('core.voice_engine.probe_audio_duration', return_value=3.0):
            _, data, tracks = self.draft(mode='single_video', single_video_path=self.video,
                                         review_bed_path=str(self.root / 'unused.wav'))
        self.assertFalse(tracks)
        self.assertFalse(data['materials']['audios'])
        self.assertTrue(data['materials']['videos'][0]['has_audio'])

    def test_missing_or_incomplete_explicit_bed_rejected_before_creating_draft(self):
        with self.assertRaises(FileNotFoundError):
            self.draft(review_bed_path=str(self.root / 'missing.wav'))
        with self.assertRaises(ValueError):
            self.draft(review_bed_path=str(self.wav('empty.wav', 0)))
        self.bed.write_bytes(self.bed.read_bytes()[:-128])
        with self.assertRaises(ValueError):
            self.draft(review_bed_path=str(self.bed))
        self.assertFalse((self.root / 'drafts').exists())
