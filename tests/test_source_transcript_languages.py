"""Keep downloaded YouTube captions in the selected source language."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from review_engine.pipeline import ReviewPipeline


class SourceTranscriptLanguagesTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.folder / 'source.srt'
        self.api = Mock()
        module = SimpleNamespace(YouTubeTranscriptApi=Mock(return_value=self.api))
        self.enterContext(patch.dict('sys.modules', youtube_transcript_api=module))

    def fetch(self, **options):
        return ReviewPipeline._try_fetch_youtube_srt(
            'https://youtu.be/ABCDEFGHIJK', self.target, **options,
        )

    def test_french_only_requests_french_variants(self):
        self.api.fetch.return_value = [dict(start=1.25, duration=2, text='Bonjour à tous.')]
        self.assertTrue(self.fetch(language='fr-FR'))
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['fr-FR', 'fr'])
        self.api.list.assert_not_called()
        self.assertIn('Bonjour à tous.', self.target.read_text(encoding='utf-8'))

    def test_german_underscore_locale_uses_german_only(self):
        self.api.fetch.return_value = [dict(start=0, duration=2, text='Guten Tag.')]
        self.assertTrue(self.fetch(language='de_DE'))
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['de-DE', 'de'])

    def test_base_language_is_requested_once(self):
        self.api.fetch.return_value = [dict(start=0, duration=2, text='Hola.')]
        self.assertTrue(self.fetch(language='es'))
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['es'])

    def test_missing_selected_language_returns_false_for_local_transcription(self):
        self.api.fetch.side_effect = RuntimeError('French captions unavailable')
        self.assertFalse(self.fetch(language='fr-FR'))
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['fr-FR', 'fr'])
        self.assertFalse(self.target.exists())

    def test_unverified_and_vietnamese_languages_never_fetch_an_arbitrary_track(self):
        for language in (None, '', 'und', 'vi', 'vi-VN', 'vie'):
            with self.subTest(language=language):
                self.assertFalse(self.fetch(language=language))
        self.assertFalse(self.fetch())
        self.api.fetch.assert_not_called()
        self.api.list.assert_not_called()
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
