"""Exercise URL ingestion through the transcript and Whisper paths without network or GPU."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import voice_engine
from core.downloader_processor import DownloaderProcessor as Downloader
from review_engine import pipeline


class OriginalSourceIngestTests(unittest.TestCase):
    url = 'https://youtu.be/ABCDEFGHIJK'
    title = 'Part 2 : Comment échapper à la dernière explosion ?'
    speech = 'Nous avons encore cinq minutes pour sauver les personnes qui sont dans la gare.'

    def setUp(self):
        self.job = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = {'country_locale': 'vi-VN', 'whisper_device': 'cpu'}
        with patch.object(pipeline, 'load_config', return_value=settings), patch.object(pipeline, 'LLMClient'):
            self.pipeline = pipeline.ReviewPipeline()
        self.info = {'title': self.title, 'duration': 120, '_audio_language': 'fr'}
        self.download = self.enterContext(patch.object(Downloader, 'download_high_res_video',
                                                       side_effect=self.download_source))
        self.metadata = self.enterContext(patch.object(Downloader, 'get_video_info', return_value={}))
        self.enterContext(patch.object(Downloader, 'download_low_res_video', return_value=''))
        self.enterContext(patch.object(pipeline, '_make_fast_proxy_360p', return_value=False))

        self.api = Mock()
        self.model = Mock()
        self.model.transcribe.return_value = ([SimpleNamespace(start=0, end=5, text=self.speech)], None)
        self.enterContext(patch.dict('sys.modules',
                                    youtube_transcript_api=SimpleNamespace(YouTubeTranscriptApi=lambda: self.api),
                                    faster_whisper=SimpleNamespace(WhisperModel=Mock(return_value=self.model))))
        self.enterContext(patch.object(voice_engine, 'ensure_cuda_dlls'))
        self.enterContext(patch.object(voice_engine, '_run', return_value=SimpleNamespace(stdout='audio')))

    def download_source(self, url, dest, **options):
        Path(dest).write_bytes(b'original audio and video')
        return self.info

    def assert_auto_transcription(self, media):
        self.model.transcribe.assert_called_once()
        args, kwargs = self.model.transcribe.call_args
        self.assertEqual(args[0], media['source_video'])
        self.assertIsNone(kwargs.get('language'))
        self.assertEqual(kwargs.get('task', 'transcribe'), 'transcribe')
        self.assertEqual(media['source_language'], 'fr')
        self.assertIn(self.speech, Path(media['srt_path']).read_text(encoding='utf-8'))

    def test_original_audio_title_and_french_track_replace_legacy_inputs(self):
        (self.job / 'source_video.mp4').write_bytes(b'x' * 100_001)
        (self.job / 'meta_title.txt').write_text('Old translated title', encoding='utf-8')
        (self.job / 'source.srt').write_text('1\n00:00:00,000 --> 00:00:05,000\nPhụ đề cũ.\n', encoding='utf-8')
        self.api.fetch.return_value = [dict(start=0, duration=5, text=self.speech)]

        media = self.pipeline.prepare_source(self.url, self.job)

        self.download.assert_called_once_with(self.url, media['source_video'], preserve_original_language=True)
        self.metadata.assert_not_called()
        self.assertEqual(media['title'], self.title)
        self.assertEqual(media['source_language'], 'fr')
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['fr'])
        self.api.list.assert_not_called()
        self.model.transcribe.assert_not_called()
        cues = pipeline.parse_srt_cues(media['srt_path'])
        self.assertEqual([cue['text'] for cue in cues], [self.speech])

    def test_missing_french_track_transcribes_original_audio_automatically(self):
        self.api.fetch.side_effect = RuntimeError('Only translated tracks available')
        media = self.pipeline.prepare_source(self.url, self.job)
        self.api.fetch.assert_called_once_with('ABCDEFGHIJK', languages=['fr'])
        self.api.list.assert_not_called()
        self.assert_auto_transcription(media)

    def test_unknown_audio_uses_speech_instead_of_english_title_or_account_locale(self):
        self.info.update(_audio_language='', title='The last train out of the city')
        media = self.pipeline.prepare_source(self.url, self.job)
        self.api.fetch.assert_not_called()
        self.api.list.assert_not_called()
        self.assertEqual(media['title'], self.info['title'])
        self.assert_auto_transcription(media)

    def test_unidentified_cached_file_never_supplies_its_old_title_or_subtitles(self):
        cache = self.job / 'original_media'
        cache.mkdir()
        (cache / 'meta_title.txt').write_text('Old translation', encoding='utf-8')
        (cache / 'source.srt').write_text('Old subtitles', encoding='utf-8')
        self.info.update(_skipped=True, title='', _audio_language='')
        self.metadata.return_value = dict(title=self.title)
        media = self.pipeline.prepare_source(self.url, self.job)
        self.metadata.assert_called_once_with(self.url)
        self.assertEqual(media['title'], self.title)
        self.assert_auto_transcription(media)

    def test_local_auto_transcription_remembers_whisper_language_for_this_file_only(self):
        video = self.job / 'original.mp4'
        video.write_bytes(b'original')
        track = self.job / 'source.srt'
        self.model.transcribe.return_value = (
            [SimpleNamespace(start=0, end=3, text='Su padre regresó a casa.')],
            SimpleNamespace(language='es', language_probability=.99),
        )
        def detect():
            return self.pipeline._source_transcript_language(str(video), track, '', skip_transcript=False)
        self.assertEqual(detect(), 'es')
        self.assertEqual(detect(), 'es')
        self.model.transcribe.assert_called_once()
        video.write_bytes(b'a different video')
        self.assertEqual(detect(), '')
        media = dict(source_video=str(video), srt_path=str(track))
        with patch.object(voice_engine.VoiceEngine, 'extract_word_aligned_cues', return_value=[]):
            self.assertEqual(self.pipeline._load_or_extract_source_cues(media, self.job), [])

    def test_unavailable_whisper_does_not_block_video_but_stop_still_propagates(self):
        self.info.update(_audio_language='')
        with patch.object(voice_engine.VoiceEngine, 'transcribe_audio_to_srt',
                          side_effect=[OSError('No model'), InterruptedError()]):
            media = self.pipeline.prepare_source(self.url, self.job)
            self.assertEqual((media['srt_path'], media['source_language']), ('', ''))
            self.assertEqual(media['title'], self.title)
            with self.assertRaises(InterruptedError):
                self.pipeline.prepare_source(self.url, self.job)
