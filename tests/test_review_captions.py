"""The narration supplies Review AI caption text, Whisper supplies timing."""
from pathlib import Path
import tempfile
import unittest

from core.v2_frame_sub_renderer import review_karaoke_cues, _cue_word_times


def heard(tokens, start=0., step=250):
    ticks = [step * i for i in range(len(tokens))]
    return dict(start=start, words=dict(text=tokens, start_time=ticks, end_time=[t + step for t in ticks]))


class ReviewCaptionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'review.srt'
        self.path.write_text("""1
00:00:00,000 --> 00:00:00,900
Cathay Pacific listed

2
00:00:00,900 --> 00:00:02,000
twelve A340s for sale.

3
00:00:02,000 --> 00:00:04,000
The order was worth $1.9 billion.
""", encoding='utf-8')
        self.segments = [dict(kind='beat', duration_sec=2.4, has_embedded_audio=False) for _ in range(2)]
        self.whisper = [heard(['Cape', 'Pacific', 'listed', '12', 'A340', 'South', 'for', 'sale.']),
                        heard(['The', 'order', 'was', 'worth', '$1', '.9', 'billion.'], start=2.1)]

    def test_script_text_and_real_word_times_on_final_speed_clock(self):
        first, last = review_karaoke_cues(self.path, self.whisper, self.segments, 1.2)
        self.assertEqual(first['text'], 'Cathay Pacific listed twelve A340s for sale.')
        self.assertEqual(last['text'], 'The order was worth $1.9 billion.')
        self.assertEqual(_cue_word_times(first)[4], (1., 1.5, 'A340s'))
        self.assertEqual(_cue_word_times(last)[4], (3.1, 3.6, '$1.9'))
        self.assertEqual(self.whisper[0]['words']['text'][0], 'Cape')

    def test_bad_transcription_falls_back_only_for_that_beat(self):
        self.whisper[0] = heard(['unrelated'])
        first, second, last = review_karaoke_cues(self.path, self.whisper, self.segments, 1.2)
        self.assertEqual(first['text'], 'Cathay Pacific listed')
        self.assertEqual(second['text'], 'twelve A340s for sale.')
        self.assertNotIn('words', first)
        self.assertEqual(_cue_word_times(last)[4], (3.1, 3.6, '$1.9'))

    def test_missing_script_or_original_sound_keeps_transcript(self):
        for change in [dict(kind='hook'), dict(kind='insert'), dict(has_embedded_audio=True)]:
            with self.subTest(change=change):
                parts = [self.segments[0], {**self.segments[1], **change}]
                self.assertIs(review_karaoke_cues(self.path, self.whisper, parts, 1.2), self.whisper)
        self.assertIs(review_karaoke_cues('', self.whisper, self.segments, 1.2), self.whisper)

    def test_merged_whisper_token_cannot_drop_a_script_word(self):
        self.whisper[0] = heard(['CathayPacific', 'listed', 'twelve', 'A340s', 'for', 'sale.'])
        rows = review_karaoke_cues(self.path, self.whisper, self.segments, 1.2)
        self.assertEqual([w for row in rows for _, _, w in _cue_word_times(row)][:3],
                         ['Cathay', 'Pacific', 'listed'])
