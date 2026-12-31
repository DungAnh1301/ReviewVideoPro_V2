"""Offline checks for Fast Chop downloads and shared speech helpers."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from core import fast_chop_source as source, voice_engine
from review_engine.pipeline import ReviewPipeline


class SourcePreparationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.url = 'https://youtu.be/abcdefghijk'
        self.raw = self.root / 'source.mp4'
        self.log = Mock()
        self.download = self.enterContext(patch.object(source.DownloaderProcessor, 'download_high_res_video'))

    def prepare(self):
        return source.prepare_fast_chop_source(self.url, self.raw, log=self.log)

    def test_only_download_original_media(self):
        def transfer(url, path, **options):
            Path(path).write_bytes(b'video')
            return dict(title='Original', _audio_language='fr')

        self.download.side_effect = transfer
        self.assertEqual(self.prepare(), dict(title='Original', _audio_language='fr'))
        self.download.assert_called_once_with(
            self.url, str(self.raw), fast_chop=True, preserve_original_language=True,
            on_audio_ready=None, on_metadata_ready=None, check_cancelled=source.cancel_manager.check_cancelled,
        )
        self.assertEqual(list(self.root.iterdir()), [self.raw])

    def test_cached_media_skips_old_whisper_files(self):
        self.raw.write_bytes(b'video')
        self.raw.with_suffix('.words.json').write_bytes(b'old word cache')
        (self.root / 'source.srt').write_bytes(b'old subtitles')
        self.download.return_value = dict(_skipped=True, title='Original')
        with patch.object(Path, 'read_text', side_effect=AssertionError('unexpected subtitle read')):
            self.assertEqual(self.prepare(), self.download.return_value)
        self.assertIn('Dùng lại nguồn', self.log.call_args.args[0])

    def test_missing_source_is_a_download_failure(self):
        self.download.return_value = {}
        with self.assertRaisesRegex(RuntimeError, 'Không tải được'):
            self.prepare()

    def test_cancellation_after_download_stops_before_render(self):
        self.raw.touch()
        with patch.object(source.cancel_manager, 'check_cancelled', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.prepare()
        self.download.assert_called_once()
        self.log.assert_not_called()

    def test_transcript_session_bounds_network_calls_only(self):
        from requests import Session
        api = Mock()
        with patch.dict('sys.modules', youtube_transcript_api=SimpleNamespace(YouTubeTranscriptApi=api)), \
                patch.object(Session, 'request', side_effect=TimeoutError()) as request, \
                patch.object(Session, 'close') as close:
            api.side_effect = lambda http_client: http_client.get('https://example.invalid')
            self.assertFalse(ReviewPipeline._try_fetch_youtube_srt(
                self.url, self.root / 'source.srt', language='fr', request_timeout=(4, 8),
            ))
            self.assertEqual(request.call_args.kwargs['timeout'], (4, 8))
            close.assert_called_once()


class BatchedWhisperTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.ctor = Mock(return_value=self.model)
        self.batch = Mock()
        self.enterContext(patch.dict('sys.modules', faster_whisper=SimpleNamespace(
            WhisperModel=self.ctor, BatchedInferencePipeline=self.batch,
        )))
        self.enterContext(patch.object(voice_engine, '_whisper_cuda_missing', False))
        self.pcm = self.enterContext(patch.object(voice_engine, '_decode_whisper_audio'))
        self.segment = SimpleNamespace(words=['Hello'])

    def transcribe(self, device='auto'):
        return voice_engine._whisper_segments('audio.m4a', 'small', device, batch_size=8,
                                             word_timestamps=True, language=None, vad_filter=True)

    def test_gpu_uses_local_model_and_original_language_word_timestamps(self):
        self.batch.return_value.transcribe.return_value = ([self.segment], None)
        self.assertEqual(self.transcribe(), [self.segment])
        self.ctor.assert_called_once_with('small', device='cuda', compute_type='float16', local_files_only=True)
        self.batch.return_value.transcribe.assert_called_once_with(
            self.pcm.return_value, batch_size=8, word_timestamps=True, language=None, vad_filter=True,
        )
        self.model.transcribe.assert_not_called()

    def test_missing_cache_loads_normally_and_cpu_avoids_batch(self):
        self.ctor.side_effect = [FileNotFoundError(), self.model]
        self.model.transcribe.return_value = ([self.segment], None)
        self.assertEqual(self.transcribe('cpu'), [self.segment])
        self.ctor.assert_called_with('small', device='cpu', compute_type='int8')
        self.batch.assert_not_called()

    def test_gpu_memory_failure_discards_partial_words_and_uses_same_pcm(self):
        def partial():
            yield SimpleNamespace(words=['discard'])
            raise RuntimeError('GPU out of memory')

        self.batch.return_value.transcribe.return_value = (partial(), None)
        self.model.transcribe.return_value = ([self.segment], None)
        self.assertEqual(self.transcribe(), [self.segment])
        self.model.transcribe.assert_called_once()
        self.pcm.assert_called_once()
        self.ctor.assert_called_once()

    def test_stop_in_batch_is_not_a_device_error(self):
        self.batch.return_value.transcribe.side_effect = InterruptedError('stop')
        with self.assertRaises(InterruptedError):
            self.transcribe()
        self.model.transcribe.assert_not_called()
        self.ctor.assert_called_once()
