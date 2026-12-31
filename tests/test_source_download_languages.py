"""Keep original source audio and metadata through local download and retry paths."""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import yt_dlp

from core.downloader_processor import DownloaderProcessor as Downloader


class SourceDownloadLanguageTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.folder / 'source_1080p.mp4'
        self.sidecar = self.target.with_suffix('.source.json')
        self.url = 'https://www.youtube.com/watch?v=source00001'
        self.logs = Mock()
        self.enterContext(patch('requests.sessions.Session.request', side_effect=AssertionError('No HTTP')))
        self.enterContext(patch.object(Downloader, 'probe_video_size', return_value=(1920, 1080)))
        self.enterContext(patch.object(Downloader, 'probe_duration_sec', return_value=300.0))
        self.enterContext(patch.object(Downloader, 'high_res_is_usable', side_effect=self.usable))
        self.enterContext(patch.object(Downloader, 'source_is_usable', side_effect=self.usable))

    @staticmethod
    def usable(path, **_kwargs):
        source = Path(path)
        return source.is_file() and source.read_bytes() == b'complete'

    def download(self, *, preserve=True, metadata=None, options=None, url=None):
        details = metadata if metadata is not None else {
            'title': 'Une histoire française', 'duration': 300.0,
            'format_id': '399+251-fr', 'acodec': 'opus', 'language': 'fr',
        }

        def fetch(_url, path, _options):
            Path(path).write_bytes(b'complete')
            return copy.deepcopy(details)

        with patch.object(Downloader, '_ytdlp_download_to', side_effect=fetch) as fetch_call:
            result = Downloader.download_high_res_video(
                url or self.url, str(self.target), ydl_opts=options, log_fn=self.logs,
                preserve_original_language=preserve,
            )
        return result, fetch_call

    @staticmethod
    def multilingual_formats():
        return [
            dict(format_id='399', url='https://example.invalid/video', ext='mp4',
                 vcodec='av01', acodec='none', width=1920, height=1080, fps=30),
            dict(format_id='140-en', url='https://example.invalid/english', ext='m4a',
                 vcodec='none', acodec='mp4a.40.2', language='en',
                 language_preference=5, abr=128),
            dict(format_id='251-fr', url='https://example.invalid/french', ext='webm',
                 vcodec='none', acodec='opus', language='fr',
                 language_preference=10, abr=160),
        ]

    def select_with_real_ytdlp(self, *, preserve):
        def fetch(_url, path, options):
            ydl_options = dict(format=options['format'], format_sort=options['format_sort'],
                               quiet=True, simulate=True)
            with yt_dlp.YoutubeDL(ydl_options) as ydl:
                result = ydl.process_ie_result({
                    'id': 'source00001', 'title': 'Une histoire française',
                    'duration': 300.0, 'formats': self.multilingual_formats(),
                    'extractor': 'youtube', 'webpage_url': self.url,
                }, download=False)
            Path(path).write_bytes(b'complete')
            return result

        with patch.object(Downloader, '_ytdlp_download_to', side_effect=fetch):
            return Downloader.download_high_res_video(
                self.url, str(self.target), log_fn=self.logs,
                preserve_original_language=preserve,
            )

    def test_original_audio_priority_beats_dubbed_preferred_container(self):
        result = self.select_with_real_ytdlp(preserve=True)
        self.assertEqual(result['format_id'], '399+251-fr')
        self.assertEqual(result['_audio_language'], 'fr')
        self.assertEqual(result['title'], 'Une histoire française')
        self.assertEqual(result['_height'], 1080)

    def test_legacy_call_keeps_existing_container_preference_and_creates_no_metadata(self):
        result = self.select_with_real_ytdlp(preserve=False)
        self.assertEqual(result['format_id'], '399+140-en')
        self.assertNotIn('_audio_language', result)
        self.assertFalse(self.sidecar.exists())

    def test_original_title_option_removes_translated_locale_without_mutating_caller(self):
        options = {'extractor_args': {
            'youtube': {'lang': ['en'], 'player_client': ['web']},
            'youtubetab': {'skip': ['authcheck']},
        }}
        original = copy.deepcopy(options)
        _result, fetch = self.download(options=options)
        actual = fetch.call_args.args[2]
        self.assertEqual(actual['format_sort'][0], 'lang')
        self.assertNotIn('lang', actual['extractor_args']['youtube'])
        self.assertEqual(actual['extractor_args']['youtube']['player_client'], ['web'])
        self.assertEqual(actual['extractor_args']['youtubetab'], {'skip': ['authcheck']})
        self.assertEqual(options, original)

    def test_selected_track_language_overrides_other_available_audio_and_top_level(self):
        metadata = dict(
            title='Source', duration=300.0, language='en', acodec='opus',
            formats=[dict(language='de', acodec='aac')],
            requested_formats=[
                dict(format_id='399', acodec='none', language='en'),
                dict(format_id='251-fr', acodec='opus', vcodec='none', language='fr'),
            ],
        )
        result, _fetch = self.download(metadata=metadata)
        self.assertEqual(result['_audio_language'], 'fr')

    def test_unknown_selected_audio_keeps_language_unknown(self):
        result, _fetch = self.download(metadata=dict(
            title='Source', duration=300.0, language='en', acodec='opus',
            requested_formats=[dict(acodec='none'), dict(acodec='opus', language='und')],
        ))
        self.assertEqual(result['_audio_language'], '')

    def test_requested_downloads_can_contain_the_actual_selected_audio(self):
        result, _fetch = self.download(metadata=dict(
            title='Source', duration=300.0,
            requested_downloads=[dict(requested_formats=[
                dict(acodec='none'), dict(acodec='aac', language='pt-BR'),
            ])],
        ))
        self.assertEqual(result['_audio_language'], 'pt-BR')

    def test_cache_roundtrip_restores_title_and_actual_language_without_network(self):
        first, _fetch = self.download()
        cached, fetch = self.download()
        fetch.assert_not_called()
        self.assertTrue(cached['_skipped'])
        for key in ('title', 'duration', '_audio_language', 'format_id'):
            self.assertEqual(cached[key], first[key])
        saved = json.loads(self.sidecar.read_text(encoding='utf-8'))
        self.assertEqual(set(saved), {
            'preserve_original_language', 'source_url', 'size', 'mtime_ns',
            'title', 'duration', 'language', 'format_id',
        })

    def test_cached_file_without_sidecar_returns_unknown_language(self):
        self.target.write_bytes(b'complete')
        cached, fetch = self.download()
        fetch.assert_not_called()
        self.assertEqual(cached['_audio_language'], '')
        self.assertNotIn('title', cached)
        self.assertFalse(self.sidecar.exists())

    def test_sidecar_is_ignored_for_a_different_source_url(self):
        self.download()
        cached, fetch = self.download(url='https://www.youtube.com/watch?v=another0001')
        fetch.assert_not_called()
        self.assertEqual(cached['_audio_language'], '')
        self.assertNotIn('title', cached)

    def test_sidecar_is_ignored_after_the_cached_file_changes(self):
        self.download()
        stat = self.target.stat()
        os.utime(self.target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        cached, fetch = self.download()
        fetch.assert_not_called()
        self.assertEqual(cached['_audio_language'], '')
        self.assertNotIn('title', cached)

    def test_malformed_sidecar_returns_unknown_language(self):
        self.download()
        metadata = json.loads(self.sidecar.read_text(encoding='utf-8'))
        malformed = ['{', '[]', json.dumps({**metadata, 'duration': 'broken'}),
                     json.dumps({**metadata, 'preserve_original_language': False}),
                     json.dumps({**metadata, 'language': []}),
                     json.dumps({**metadata, 'duration': float('nan')})]
        for content in malformed:
            with self.subTest(content=content):
                self.sidecar.write_text(content, encoding='utf-8')
                cached, fetch = self.download()
                fetch.assert_not_called()
                self.assertEqual(cached['_audio_language'], '')
                self.assertNotIn('title', cached)

    def test_416_completed_file_preserves_the_existing_sidecar(self):
        self.download()
        saved = self.sidecar.read_bytes()
        with (
            patch.object(Downloader, 'high_res_is_usable', side_effect=[False, False, True, True]),
            patch.object(Downloader, '_ytdlp_download_to',
                         side_effect=RuntimeError('HTTP Error 416: Requested range not satisfiable')) as fetch,
        ):
            result = Downloader.download_high_res_video(
                self.url, str(self.target), log_fn=self.logs, preserve_original_language=True,
            )
        fetch.assert_called_once()
        self.assertEqual(result['title'], 'Une histoire française')
        self.assertEqual(result['_audio_language'], 'fr')
        self.assertEqual(self.sidecar.read_bytes(), saved)


if __name__ == '__main__':
    unittest.main()
