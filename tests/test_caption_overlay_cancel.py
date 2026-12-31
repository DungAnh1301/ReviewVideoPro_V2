"""Caption subprocess lifetime with a simulated encoder and cancellation."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core import cancel_manager, capcut_caption_scene as captions


class CaptionOverlayCancellationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "part_2_caption.mov"
        self.output.write_bytes(b"previous overlay")
        # A stop in this test must never reach a subprocess from another test.
        self.active = set()
        self.enterContext(patch.object(cancel_manager, "_active_procs", self.active))
        self.enterContext(patch.object(cancel_manager, "_cancelled", threading.Event()))
        self.unregister = self.enterContext(patch.object(
            cancel_manager, "unregister_proc", wraps=cancel_manager.unregister_proc))
        self.enterContext(patch.object(captions, "_font_path", return_value="fake.ttf"))
        scene = self.enterContext(patch.object(captions, "CaptionScene")).return_value
        scene.record = {"id": "test"}
        scene.style = {"font_family": "fake"}
        scene.mode = "word_fade"
        scene.width = 1
        scene.overlay_region.return_value = (0, 1)
        scene.frame.return_value.tobytes.return_value = bytes(4)
        self.process = Mock(returncode=None)
        self.process.stdin.closed = False
        self.process.stdin.close.side_effect = lambda: setattr(self.process.stdin, "closed", True)
        self.process.poll.side_effect = lambda: self.process.returncode
        self.process.terminate.side_effect = lambda: setattr(self.process, "returncode", -1)
        self.process.wait.side_effect = self.wait
        self.popen = self.enterContext(patch.object(captions.subprocess, "Popen", return_value=self.process))

    def wait(self, timeout=None):
        if self.process.returncode is None:
            self.process.returncode = 0
        return self.process.returncode

    def assert_released(self, expected=b"previous overlay"):
        self.unregister.assert_called_once_with(self.process)
        self.assertFalse(self.active)
        self.assertTrue(self.process.stdin.closed)
        self.assertIsNotNone(self.process.poll())
        self.assertEqual(list(self.root.iterdir()), [self.output])
        self.assertEqual(self.output.read_bytes(), expected)

    def test_success_unregisters_and_publishes_only_the_completed_overlay(self):
        def encode_frame(data):
            self.assertIn(self.process, self.active)
            self.assertEqual(self.output.read_bytes(), b"previous overlay")
            Path(self.popen.call_args.args[0][-1]).write_bytes(b"finished")
            return len(data)

        self.process.stdin.write.side_effect = encode_frame
        result = captions.render_overlay([], {}, self.output, 0, 1, fps=1)
        self.assertEqual(result, (str(self.output), 0))
        self.process.terminate.assert_not_called()
        self.assert_released(b"finished")

    def test_user_stop_during_pipe_write_is_interrupted_not_a_render_failure(self):
        def stop_during_write(data):
            self.assertIn(self.process, self.active)
            self.assertEqual(cancel_manager.request_cancel(), 1)
            raise OSError("stdin closed by Stop")

        self.process.stdin.write.side_effect = stop_during_write
        with self.assertRaises(InterruptedError):
            captions.render_overlay([], {}, self.output, 0, 1, fps=2)
        self.process.terminate.assert_called_once()
        self.assert_released()

    def test_local_stop_event_ends_only_the_prefetch_on_the_next_frame(self):
        stop = threading.Event()

        def stop_after_first_frame(data):
            self.assertIn(self.process, self.active)
            stop.set()
            return len(data)

        self.process.stdin.write.side_effect = stop_after_first_frame
        with self.assertRaises(InterruptedError):
            captions.render_overlay([], {}, self.output, 0, 1, fps=2, stop_event=stop)
        self.process.stdin.write.assert_called_once()
        self.assertFalse(cancel_manager.is_cancelled())
        self.assert_released()

    def test_overlay_stop_terminates_its_own_writer_and_drops_the_process_reference(self):
        stop = captions.OverlayStopEvent()

        def stop_during_write(data):
            self.assertIs(stop.process, self.process)
            stop.set()
            self.process.terminate.assert_called_once()
            raise BrokenPipeError("prefetch stopped")

        self.process.stdin.write.side_effect = stop_during_write
        with self.assertRaises(InterruptedError):
            captions.render_overlay([], {}, self.output, 0, 1, fps=2, stop_event=stop)
        self.assertIsNone(stop.process)
        self.assertFalse(cancel_manager.is_cancelled())
        self.assert_released()

    def test_encoder_error_is_reported_without_marking_the_job_cancelled(self):
        def encoder_failed(data):
            self.assertIn(self.process, self.active)
            self.popen.call_args.kwargs["stderr"].write(b"qtrle encoder failed")
            self.process.returncode = 1
            raise BrokenPipeError("encoder exited")

        self.process.stdin.write.side_effect = encoder_failed
        with self.assertRaisesRegex(RuntimeError, "qtrle encoder failed"):
            captions.render_overlay([], {}, self.output, 0, 1, fps=2)
        self.assertFalse(cancel_manager.is_cancelled())
        self.assert_released()


if __name__ == "__main__":
    unittest.main()
