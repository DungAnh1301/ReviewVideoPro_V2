"""Karaoke events must follow the same time base as the selected source frames."""
import copy
from pathlib import Path
import tempfile
import unittest

from core.v2_frame_sub_renderer import build_karaoke_ass


class KaraokeTimingTests(unittest.TestCase):
    def setUp(self):
        from review_engine.review_features import review_scope
        self.enterContext(review_scope())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'part.ass'
        self.cue = dict(start=12.0, end=13.3, text='một hai',
                        words=dict(start_time=[0, 240, 240], end_time=[240, 240, 1300],
                                   text=['một', ' ', 'hai']))

    def lines(self, cue, **kwargs):
        p = build_karaoke_ass([cue], {}, self.path, **kwargs)
        if p is None:
            return []
        return [row.split(',', 9) for row in self.path.read_text(encoding='utf8').splitlines()
                if row.startswith('Dialogue:')]

    def test_relative_whisper_ms_exclude_spaces_and_preserve_original(self):
        original = copy.deepcopy(self.cue)
        rows = self.lines(self.cue)
        self.assertEqual([r[1:3] for r in rows], [['0:00:12.00', '0:00:12.24'], ['0:00:12.24', '0:00:13.30']])
        self.assertEqual(self.cue, original)

    def test_speed_and_trim_use_source_time(self):
        rows = self.lines(self.cue, clip_start=12.10, clip_end=13.1, speed=2)
        self.assertEqual([r[1:3] for r in rows], [['0:00:00.00','0:00:00.07'], ['0:00:00.07','0:00:00.50']])
        self.assertEqual(self.lines(self.cue, clip_start=13.3), [])

    def test_absolute_words_are_clipped_to_cue_and_split_at_silence(self):
        cue = dict(self.cue, words=[dict(word='First',start=11.9,end=12.1),dict(text='Last',start=13,end=14)])
        first, last = self.lines(cue)
        self.assertEqual(first[1:3], ['0:00:12.00','0:00:12.10'])
        self.assertEqual(last[1:3], ['0:00:13.00','0:00:13.30'])
        self.assertNotIn('First',last[-1])
        self.assertNotIn('Last',first[-1])

    def test_srt_cue_spanning_parts_is_not_replayed_in_both(self):
        cue = dict(start=10,end=14,text='alpha beta gamma delta')
        first = self.lines(cue, clip_end=12)
        last = self.lines(cue, clip_start=12, speed=0.5)
        self.assertEqual(len(first), 2)
        self.assertNotIn('gamma',first[-1][-1])
        self.assertNotIn('beta',last[0][-1])
        self.assertEqual(last[-1][1:3], ['0:00:02.00','0:00:04.00'])

    def test_malformed_parallel_arrays_fall_back_to_full_caption(self):
        self.cue['words']['end_time'].pop()
        self.assertEqual(self.lines(self.cue)[0][2], '0:00:12.65')

    def test_fragments_are_relative_and_disabled_means_no_file(self):
        self.assertIsNone(build_karaoke_ass([self.cue], {'sub_enabled': False}, self.path))
        self.assertFalse(self.path.exists())
        self.cue.pop('words')
        self.cue['frag_words'] = [dict(text='hai', start_time=240, end_time=1200)]
        self.assertEqual(self.lines(self.cue)[0][1:3], ['0:00:12.24','0:00:13.20'])

    def test_non_review_karaoke_keeps_the_original_subtitle_timing(self):
        from review_engine.review_features import CURRENT_MODE
        token = CURRENT_MODE.set('documentary')
        self.addCleanup(CURRENT_MODE.reset, token)
        rows = self.lines(self.cue)
        self.assertEqual([r[1:3] for r in rows], [['0:00:12.00', '0:00:12.65'], ['0:00:12.65', '0:00:13.30']])
