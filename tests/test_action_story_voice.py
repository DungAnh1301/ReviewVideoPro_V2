"""Exercise word alignment offline, without loading a voice or Whisper model."""
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from core import cancel_manager
from review_engine import action_story_voice as voice


def beat(index, text, start=0, duration=4, keyword=''):
    return dict(beat_id=index, narration=text, timeline_start=start, timeline_end=start + duration,
                audio_duration_sec=duration, evidence=[dict(screen_sec=duration)],
                action_anchors=[dict(keyword=keyword)] if keyword else [])


def cue(words, start=0, step=0.6):
    starts = [round(i * step * 1000) for i in range(len(words))]
    ends = [s + round(step * 1000) for s in starts]
    return dict(start=start, words=dict(text=words, start_time=starts, end_time=ends))


def wav(path, sections):
    with wave.open(str(path), 'wb') as dest:
        dest.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        for seconds, value in sections:
            dest.writeframesraw(value.to_bytes(2, 'little', signed=True) * (2 * round(seconds * 48000)))
    return str(path)


class VoiceAlignmentTest(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_partial_or_unrelated_narration_without_anchor_never_passes(self):
        line = beat(1, 'Áo đỏ bám theo nhóm dẫn đầu.')
        for words in (['Áo'], ['Xe', 'đi', 'chậm'],
                      ['Áo đỏ bám theo nhóm dẫn đầu.', 'Một người khác tới, cả đội tản đi.']):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, 'không khớp đủ'):
                voice.bind_words([line], [cue(words, step=1.5)], 1)

    def test_minor_transcription_difference_does_not_replace_spoken_caption(self):
        line = beat(1, 'Áo đỏ bám theo nhóm dẫn đầu.', keyword='bám theo')
        cues = [cue(['Ao', 'đỏ', 'bám', 'theo', 'nhóm', 'dẫn', 'đâu'])]
        caption = voice.bind_words([line], cues, 1.2)[0]
        self.assertEqual(caption['text'], line['narration'])
        self.assertAlmostEqual(line['action_anchors'][0]['final_sec'], 1)

    def test_keyword_cannot_be_combined_from_disjoint_matches(self):
        line = beat(1, 'Áo đỏ bẻ lái.', keyword='bẻ lái')
        cues = [cue(['Áo', 'đỏ', 'bẻ', 'tay', 'lái'])]
        with self.assertRaisesRegex(ValueError, 'từ khóa'):
            voice.bind_words([line], cues, 1.2)
        self.assertNotIn('audio_sec', line['action_anchors'][0])

    def test_cjk_phrase_can_span_multiple_whisper_tokens(self):
        line = beat(1, '赤い車が右に曲がる。', keyword='右に曲がる')
        cues = [cue(['赤い車', 'が', '右に', '曲が', 'る'], step=.75)]
        self.assertEqual(voice.bind_words([line], cues, 1.5)[0]['text'], line['narration'])
        self.assertAlmostEqual(line['action_anchors'][0]['audio_sec'], 1.5)
        self.assertAlmostEqual(line['action_anchors'][0]['final_sec'], 1)

    def test_unrecognized_gaps_at_both_edges_and_in_the_middle(self):
        line = beat(1, 'Áo đỏ', duration=6)
        for cues in ([cue(['Áo', 'đỏ'], start=2.5, step=1.5)], [cue(['Áo', 'đỏ'], start=.1, step=1)],
                     [cue(['Áo'], step=1), cue(['đỏ'], start=5, step=1)]):
            with self.subTest(cues=cues), self.assertRaisesRegex(ValueError, 'không xác nhận'):
                voice.bind_words([line], cues, 1)

    def test_retranscribe_only_failed_beat_restore_part_time_once(self):
        lines = [beat(1, 'Xe xanh vượt lên.'), beat(2, 'Áo đỏ bẻ lái.', 4, keyword='bẻ lái')]
        cues = [cue(['Xe', 'xanh', 'vượt', 'lên']), cue(['Đỏ'], start=4.25)]
        retry = Mock(return_value=[cue(['Áo', 'đỏ', 'bẻ', 'lái'], start=.25, step=.75)])
        caption = voice.bind_words(lines, cues, 1.25, retry_beat=retry)[1]
        retry.assert_called_once_with(lines[1])
        self.assertAlmostEqual(lines[1]['action_anchors'][0]['audio_sec'], 1.75)
        self.assertAlmostEqual(lines[1]['action_anchors'][0]['final_sec'], 5.75 / 1.25)
        self.assertAlmostEqual(caption['words'][2]['start'], 5.75 / 1.25)

    def test_rejected_retry_stops_after_one_attempt(self):
        line = beat(1, 'Xe xanh vượt lên.', keyword='vượt')
        retry = Mock(return_value=[cue(['Xe', 'xanh', 'lên'])])
        with self.assertRaisesRegex(ValueError, 'từ khóa'):
            voice.bind_words([line], [cue(['Xe', 'xanh', 'lên'])], 1.2, retry_beat=retry)
        retry.assert_called_once()

    def test_real_silence_is_checked_across_beat_boundary(self):
        first = wav(self.folder / 'first.wav', [(.3, -800), (.65, 0)])
        second = wav(self.folder / 'second.wav', [(.65, 10), (.4, 800)])
        lines = [dict(beat_id=1, audio_path=first), dict(beat_id=2, audio_path=second)]
        with self.assertRaisesRegex(ValueError, 'Đoạn 2.*ngắt tiếng'):
            voice._join_voice(lines, self.folder / 'out.wav')
        wav(self.folder / 'second.wav', [(.25, 10), (.4, 800)])
        voice._join_voice(lines, self.folder / 'out.wav')
        with wave.open(str(self.folder / 'out.wav'), 'rb') as result:
            self.assertEqual(result.getnframes(), round(48000 * 1.6))

    def test_local_retry_in_record_part_does_not_resynthesize(self):
        first, second = beat(1, 'Áo đỏ bẻ lái.'), beat(2, 'Áo xanh cán đích.', 4, 88, 'cán')
        # Isolate ASR behavior here. Audio joining has independent PCM tests.
        first['audio_path'], second['audio_path'] = 'one.wav', 'two.wav'
        engine = Mock()
        engine.synthesize_beats.return_value = [first, second]
        initial = [cue(['Áo', 'đỏ', 'bẻ', 'lái'], step=1), cue(['Áo'], start=4)]
        local = [cue(['Áo', 'xanh', 'cán', 'đích'], step=22)]
        with patch.object(voice, '_join_voice'), patch.object(voice.VoiceEngine, 'extract_word_aligned_cues',
                                                             side_effect=[initial, local]) as asr:
            _, captions = voice.record_part(engine, [first, second], self.folder, 'vi-VN', 1, {})
        self.assertEqual(asr.call_count, 2)
        self.assertEqual(asr.call_args.args, ('two.wav',))
        self.assertEqual(captions[1]['words'][2]['start'], 48)
        engine.synthesize_beats.assert_called_once()

    def test_clip_lengths_follow_cumulative_wav_boundaries_on_the_caption_clock(self):
        first, second = beat(1, 'Áo đỏ bẻ lái.'), beat(2, 'Áo xanh cán đích.', 4, 88, 'cán')
        second['audio_duration_sec'] = 87.999  # Rounding one WAV separately loses one millisecond.
        engine = Mock()
        engine.synthesize_beats.return_value = [first, second]
        cues = [cue(['Áo', 'đỏ', 'bẻ', 'lái'], step=1), cue(['Áo', 'xanh', 'cán', 'đích'], start=4, step=22)]
        with patch.object(voice, '_join_voice'), patch.object(voice.VoiceEngine, 'extract_word_aligned_cues',
                                                             return_value=cues):
            timed, captions = voice.record_part(engine, [first, second], self.folder, 'vi-VN', 1, {})
        self.assertEqual(sum(b['audio_duration_sec'] for b in timed), captions[-1]['end'])

    def _late_word(self, *, sample=0, gap=True, tail=100):
        # 2.856s on the WAV vs 2.322s of usable lead-in, before 1.20x playback.
        first = beat(1, 'The start.', duration=4.8)
        line = beat(2, 'Stop. He pulls off.', 4.8, 5.71, 'pulls off')
        line['evidence'] = [dict(shot_id='A', intervals=[[311.512, 315.215]], screen_sec=3.086),
                            dict(shot_id='B', intervals=[[315.215, 318.819]], screen_sec=3.003)]
        line['action_anchors'][0].update(shot_id='A', source_sec=313.834)
        line['audio_path'] = wav(self.folder / 'cached.wav', [(1.85, 800), (.54, sample), (3.32, -800)])
        last = beat(3, 'He leaves.', 10.51, tail, 'leaves')
        cues = [cue(['The', 'start.'], step=2.4), cue(['Stop.'], 4.8, 1.64 if gap else 2.39),
                cue(['He'], 7.19, .466), cue(['pulls', 'off.'], 7.656, 1.427),
                cue(['He', 'leaves.'], 10.51, tail / 2)]
        timed = [first, line, last]
        return timed, voice.bind_words(timed, cues, 1.2), cues

    def test_late_action_uses_only_silence_and_shifts_following_captions(self):
        from review_engine.beat_locked_editor import plan_action_story_timeline, ActionStoryTimelineError
        timed, caps, cues = self._late_word()
        line = timed[1]
        line['shot_ids'] = ['A', 'B']
        catalog = dict(shots=[dict(shot_id=s['shot_id'], start=s['intervals'][0][0], end=s['intervals'][0][1])
                              for s in line['evidence']])
        with self.assertRaises(ActionStoryTimelineError):
            plan_action_story_timeline([line], catalog, final_speed=1.2)
        original = Path(line['audio_path']).read_bytes()
        self.assertTrue(voice._fit_pauses(timed, caps, cues, 1.2, self.folder))
        self.assertEqual((self.folder / 'cached.wav').read_bytes(), original)
        with wave.open(line['audio_path'], 'rb') as adjusted:
            self.assertEqual(adjusted.getnframes(), round(5.41 * 48000))
            data = adjusted.readframes(adjusted.getnframes())
            expected = wav(self.folder / 'expected.wav', [(1.85, 800), (.24, 0), (3.32, -800)])
            with wave.open(expected, 'rb') as reference:
                self.assertEqual(data, reference.readframes(reference.getnframes()))
        self.assertEqual(line['audio_duration_sec'], 5.41)
        self.assertEqual(line['action_anchors'][0]['audio_sec'], 2.556)
        self.assertAlmostEqual(caps[1]['words'][0]['start'], 4)
        self.assertAlmostEqual(caps[1]['words'][2]['start'], (4.8 + 2.556) / 1.2)
        self.assertAlmostEqual(caps[1]['end'], caps[2]['start'])
        self.assertAlmostEqual(caps[2]['end'], 110.21 / 1.2)
        self.assertAlmostEqual(timed[2]['action_anchors'][0]['final_sec'], (10.21 + 50) / 1.2, places=3)
        self.assertTrue(plan_action_story_timeline([line], catalog, final_speed=1.2))

    def test_do_not_shorten_speech_unconfirmed_gaps_or_parts_near_ninety_seconds(self):
        for opts in (dict(sample=800), dict(gap=False), dict(tail=97.6)):
            with self.subTest(opts=opts):
                timed, caps, cues = self._late_word(**opts)
                self.assertFalse(voice._fit_pauses(timed, caps, cues, 1.2, self.folder))
                self.assertEqual(timed[1]['audio_duration_sec'], 5.71)
                self.assertEqual(timed[1]['action_anchors'][0]['audio_sec'], 2.856)
                self.assertEqual(timed[2]['timeline_start'], 10.51)

    def test_keep_pause_if_separate_word_alignment_places_a_caption_in_it(self):
        timed, caps, cues = self._late_word()
        caps[1]['words'][0]['end'] = caps[1]['words'][1]['start'] = (4.8 + 2.1) / 1.2
        self.assertFalse(voice._fit_pauses(timed, caps, cues, 1.2, self.folder))
        self.assertFalse((self.folder / 'aligned_002.wav').exists())
        self.assertEqual(caps[1]['words'][1]['start'], (4.8 + 2.1) / 1.2)

    def _record_after_speed(self, total_ms, hook_screen_sec=4):
        # TTS reports pre-speed durations. Evidence is already on the 1.20x output clock.
        elapsed_ms = 0
        lines, cues = [], []
        while elapsed_ms < total_ms:
            length_ms = 4728 if not lines else min(6000, total_ms - elapsed_ms)
            start, duration = elapsed_ms / 1000, length_ms / 1000
            line = beat(len(lines) + 1, 'Xe đỏ rẽ trái.', start, duration, 'rẽ')
            line['evidence'] = [dict(screen_sec=hook_screen_sec if not lines else 5)]
            lines.append(line)
            cues.append(cue(line['narration'].split(), start=start, step=duration / 4))
            elapsed_ms += length_ms
        engine = Mock()
        engine.synthesize_beats.return_value = lines
        with patch.object(voice, '_join_voice'), patch.object(voice.VoiceEngine, 'extract_word_aligned_cues',
                                                             return_value=cues):
            return voice.record_part(engine, lines, self.folder, 'vi-VN', 1.2, {})

    def test_one_hundred_seconds_is_a_target_not_a_ceiling(self):
        _, captions = self._record_after_speed(122184)
        self.assertAlmostEqual(captions[0]['end'], 3.94)
        self.assertAlmostEqual(captions[-1]['end'], 101.82)

    def test_measured_hook_must_fit_even_if_total_footage_is_sufficient(self):
        with self.assertRaisesRegex(ValueError, 'Đoạn 1 có 3[.]940s giọng nhưng chỉ 3[.]893s hình'):
            self._record_after_speed(122184, hook_screen_sec=3.893)

    def test_hook_rewrite_uses_measured_rate_and_respects_three_second_floor(self):
        line = beat(1, 'As the woman in red approaches the minivan, the driver opens the door.',
                    duration=4.728)
        line['evidence'] = [dict(screen_sec=3.893)]
        errors = ' '.join(voice._timing_errors([line], 'en-US', 1.2))
        self.assertIn('rút khoảng 1 từ, còn 12 từ', errors)
        # At this slower pace cutting even one of the four words would give a 2.955s hook.
        with self.assertRaises(ValueError) as caught:
            self._record_after_speed(122184, hook_screen_sec=3.893)
        self.assertIn('bổ sung góc cùng pha', str(caught.exception))
        self.assertNotIn('rút khoảng', str(caught.exception))

    def test_narrow_hook_with_only_milliseconds_of_slack_needs_another_angle(self):
        line = beat(1, 'The driver stops him as he approaches the car.', duration=3.9)
        line['evidence'] = [dict(screen_sec=3.003)]
        errors = ' '.join(voice._timing_errors([line, beat(2, 'Body', duration=120)], 'en-US', 1.2))
        self.assertIn('thay góc hoặc bổ sung góc cùng pha', errors)
        self.assertNotIn('rút khoảng', errors)
        line['audio_duration_sec'] = 3.6
        self.assertEqual(voice._timing_errors([line, beat(2, 'Body', duration=120)], 'en-US', 1.2), [])

    def test_total_shortfall_uses_measured_part_rate_after_speed(self):
        lines = [beat(1, 'Đỏ ' * 12, duration=4.8), beat(2, 'Xe ' * 252, duration=100.8)]
        # 264 words across 88s after speed. Six more words would only reach 90s.
        errors = ' '.join(voice._timing_errors(lines, 'vi-VN', 1.2))
        self.assertIn('thêm khoảng 7 từ', errors)
        self.assertNotIn('100s', errors)

    def test_short_hook_and_long_body_use_their_own_measured_rates(self):
        lines = [beat(1, '赤い車が右に曲がる。', duration=2.7), beat(2, '青い車' * 8, duration=8)]
        lines[0]['evidence'] = [dict(screen_sec=4)]
        lines[1]['evidence'] = [dict(screen_sec=2), dict(screen_sec=4)]
        errors = ' '.join(voice._timing_errors(lines, 'ja-JP', 1))
        self.assertIn('thêm khoảng 1 ký tự vào câu mở', errors)
        self.assertIn('rút khoảng 6 ký tự, còn 18 ký tự', errors)

    def test_measured_part_must_be_strictly_longer_than_ninety_after_speed(self):
        for total_ms in (107999, 108000):
            with self.subTest(total_ms=total_ms), self.assertRaisesRegex(ValueError, 'Chỉ có .*s sau tốc độ'):
                self._record_after_speed(total_ms)
        _, captions = self._record_after_speed(108001)
        self.assertGreater(captions[-1]['end'], 90)

    def test_total_asr_failure_is_not_a_script_rewrite(self):
        engine = Mock()
        line = beat(1, 'Áo đỏ bẻ lái.')
        engine.synthesize_beats.return_value = [line]
        with patch.object(voice, '_join_voice'), patch.object(voice.VoiceEngine, 'extract_word_aligned_cues',
                                                             return_value=[]) as asr:
            with self.assertRaisesRegex(RuntimeError, 'Whisper'):
                voice.record_part(engine, [line], self.folder, 'vi-VN', 1, {})
        self.assertEqual(asr.call_count, 2)
        self.assertEqual(asr.call_args.args, (self.folder / 'narration.wav',))


if __name__ == '__main__':
    unittest.main()
