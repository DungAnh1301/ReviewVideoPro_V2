"""Offline Whisper tests. Verify both readers bypass filename decoding in PyAV."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core import cancel_manager, voice_engine
from core.voice_engine import VoiceEngine, _decode_whisper_audio


class WhisperDecodeTest(unittest.TestCase):
    def setUp(self):
        from review_engine.review_features import review_scope
        self.enterContext(review_scope())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.wav = Path(temp.name) / 'giọng nói.wav'
        self.srt = self.wav.with_suffix('.srt')
        with wave.open(str(self.wav), 'wb') as stream:
            stream.setparams((2, 2, 24000, 0, 'NONE', ''))
            stream.writeframes(np.full((24000, 2), 8192, dtype='<i2').tobytes())
        self.model = Mock()
        self.model.transcribe.return_value = ([SimpleNamespace(start=.1, end=.8, text='Hello!', words=[
            SimpleNamespace(start=.1, end=.8, word='Hello!')])], None)
        self.install = patch.dict(sys.modules, {'faster_whisper': SimpleNamespace(WhisperModel=Mock(return_value=self.model))})
        self.install.start()
        self.addCleanup(self.install.stop)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg not installed')
    def test_both_whisper_calls_receive_mono_16khz_float32(self):
        VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt, device='cpu')
        self.assertIn('Hello!', self.srt.read_text(encoding='utf-8'))
        cues = VoiceEngine.extract_word_aligned_cues(self.wav, language='vi-VN', device='cpu')
        self.assertEqual(cues[0]['words']['text'], ['Hello!'])
        self.assertEqual(self.model.transcribe.call_count, 2)
        for call in self.model.transcribe.call_args_list:
            data = call.args[0]
            self.assertIsInstance(data, np.ndarray)
            self.assertEqual(data.shape, (16000,))
            self.assertEqual(data.dtype, np.float32)
            self.assertAlmostEqual(float(data.mean()), .25, places=3)
        self.assertTrue(self.model.transcribe.call_args.kwargs['word_timestamps'])
        self.assertEqual(self.model.transcribe.call_args.kwargs['language'], 'vi')

    def test_cancel_during_decode_unregisters_process_and_propagates(self):
        with patch.object(voice_engine.subprocess, 'Popen') as popen, \
                patch.object(cancel_manager, 'register_proc') as register, \
                patch.object(cancel_manager, 'unregister_proc') as unregister, \
                patch.object(cancel_manager, 'check_cancelled', side_effect=[None, InterruptedError()]):
            proc = popen.return_value.__enter__.return_value
            proc.communicate.return_value = (b'', b'cancelled')
            proc.returncode = 1
            with self.assertRaises(InterruptedError):
                _decode_whisper_audio(self.wav)
            register.assert_called_once_with(proc)
            unregister.assert_called_once_with(proc)

    def test_cancel_is_not_treated_as_silent_audio(self):
        self.srt.write_text('previous', encoding='utf-8')
        with patch.object(voice_engine, '_run', return_value=Mock(stdout='audio')), \
                patch.object(voice_engine, '_decode_whisper_audio', side_effect=InterruptedError()):
            with self.assertRaises(InterruptedError):
                VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt, device='cpu')
            with self.assertRaises(InterruptedError):
                VoiceEngine.extract_word_aligned_cues(self.wav, device='cpu')
        self.assertEqual(self.srt.read_text(encoding='utf-8'), 'previous')
        self.model.transcribe.assert_not_called()

    def test_empty_or_invalid_audio_never_reaches_whisper(self):
        with patch.object(voice_engine, '_run', return_value=Mock(stdout='')), \
                patch.object(voice_engine.subprocess, 'Popen') as popen:
            VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt, device='cpu')
            popen.assert_not_called()
            self.assertEqual(self.srt.read_text(encoding='utf-8'), '')
            proc = popen.return_value.__enter__.return_value
            proc.returncode = 0
            proc.communicate.return_value = (b'bad', b'')
            self.assertEqual(VoiceEngine.extract_word_aligned_cues(self.wav, device='cpu'), [])
        self.model.transcribe.assert_not_called()

    @patch.object(voice_engine, '_whisper_cuda_missing', False)
    @patch.object(voice_engine, '_run', return_value=Mock(stdout='audio'))
    @patch.object(voice_engine, '_decode_whisper_audio')
    def test_delayed_cuda_failure_restarts_without_partial_words(self, decode, _probe):
        def lazy_cuda():
            yield SimpleNamespace(start=.1, end=.2, text='BROKEN', words=[SimpleNamespace(start=.1, end=.2, word='BROKEN')])
            raise RuntimeError('Library cublas64_12.dll is not found or cannot be loaded')

        gpu = Mock()
        gpu.transcribe.return_value = (lazy_cuda(), None)
        ctor = sys.modules['faster_whisper'].WhisperModel
        ctor.side_effect = [gpu, self.model, self.model]
        cues = VoiceEngine.extract_word_aligned_cues(self.wav)
        self.assertEqual([cue['text'] for cue in cues], ['Hello!'])
        self.assertEqual(decode.call_count, 1)
        self.assertIs(gpu.transcribe.call_args.args[0], self.model.transcribe.call_args.args[0])
        VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt)
        self.assertIn('Hello!', self.srt.read_text(encoding='utf-8'))
        self.assertEqual([call.kwargs['device'] for call in ctor.call_args_list], ['cuda', 'cpu', 'cpu'])

    @patch.object(voice_engine, '_whisper_cuda_missing', False)
    @patch.object(voice_engine, '_run', return_value=Mock(stdout='audio'))
    @patch.object(voice_engine, '_decode_whisper_audio')
    def test_srt_late_cuda_failure_and_no_retry_on_stop(self, _decode, _probe):
        def lazy_cuda():
            yield SimpleNamespace(start=.1, end=.2, text='BROKEN')
            raise RuntimeError('GPU out of memory')

        gpu = Mock()
        gpu.transcribe.return_value = (lazy_cuda(), None)
        ctor = sys.modules['faster_whisper'].WhisperModel
        ctor.side_effect = [gpu, self.model, InterruptedError()]
        VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt)
        content = self.srt.read_text(encoding='utf-8')
        self.assertIn('Hello!', content)
        self.assertNotIn('BROKEN', content)
        with self.assertRaises(InterruptedError):
            VoiceEngine.extract_word_aligned_cues(self.wav)
        self.assertEqual([call.kwargs['device'] for call in ctor.call_args_list], ['cuda', 'cpu', 'cuda'])

    def test_legacy_path_does_not_decode_or_change_transcription_options(self):
        from review_engine.review_features import CURRENT_MODE
        token = CURRENT_MODE.set('condense')
        self.addCleanup(CURRENT_MODE.reset, token)
        with patch.object(voice_engine, '_decode_whisper_audio') as decode, \
                patch.object(voice_engine, '_run', return_value=Mock(stdout='audio')):
            VoiceEngine.transcribe_audio_to_srt(self.wav, self.srt, device='cpu')
            self.model.transcribe.assert_called_once_with(str(self.wav), vad_filter=True)
            VoiceEngine.extract_word_aligned_cues(self.wav, device='cpu')
            self.model.transcribe.assert_called_with(str(self.wav), language=None, vad_filter=True, word_timestamps=True)
            decode.assert_not_called()

    def test_fast_chop_auto_language_transcribes_original_french_words(self):
        from review_engine.review_features import CURRENT_MODE
        token = CURRENT_MODE.set('fast_chop')
        self.addCleanup(CURRENT_MODE.reset, token)
        self.model.transcribe.return_value = ([SimpleNamespace(
            start=.1, end=.8, text='Bonjour !', words=[
                SimpleNamespace(start=.1, end=.8, word='Bonjour !'),
            ],
        )], None)
        cues = VoiceEngine.extract_word_aligned_cues(self.wav, language='', device='cpu')
        self.assertEqual(cues[0]['text'], 'Bonjour !')
        self.model.transcribe.assert_called_once_with(
            str(self.wav), language=None, vad_filter=True, word_timestamps=True,
        )
        self.assertNotIn('task', self.model.transcribe.call_args.kwargs)
