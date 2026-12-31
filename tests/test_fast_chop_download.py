"""Exercise Fast Chop's yt-dlp hooks without network access or real media."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from core.downloader_processor import (
    DownloaderProcessor as Downloader, _FastChopDownloadPP, _YT_FRAGMENT_BYTES,
)


def selected_tracks():
    return [
        dict(format_id="399", protocol="https", acodec="none", vcodec="av01", height=1080,
             url="https://media.googlevideo.com/videoplayback?itag=399", filesize=2 * _YT_FRAGMENT_BYTES + 7,
             downloader_options={"http_chunk_size": _YT_FRAGMENT_BYTES}),
        dict(format_id="140-15", protocol="https", acodec="aac", vcodec="none", language="fr",
             url="https://media.googlevideo.com/videoplayback?itag=140", filesize=999),
    ]


class FastChopTrackTests(unittest.TestCase):
    def test_selected_audio_first_and_video_first_at_merge_with_exact_ranges(self):
        original = selected_tracks()
        pp = _FastChopDownloadPP(None, parallel=True, audio_first=True)
        _, info = pp.run(dict(requested_formats=original, protocol="https+https"))
        audio, video = info["requested_formats"]
        self.assertEqual(original, selected_tracks())
        self.assertEqual(audio, original[1])
        self.assertEqual(info["protocol"], "https+http_dash_segments")
        self.assertEqual(video["height"], 1080)
        self.assertNotIn("http_chunk_size", video["downloader_options"])
        queries = [parse_qs(urlsplit(part["url"]).query) for part in video["fragments"]]
        self.assertEqual([query["range"][0] for query in queries],
                         ["0-10485759", "10485760-20971519", "20971520-20971526"])
        self.assertTrue(all(q["itag"] == ["399"] for q in queries))
        info["__files_to_merge"] = ["audio.m4a", "video.mp4"]
        info["__postprocessors"][0].run(info)
        self.assertEqual(info["__files_to_merge"], ["video.mp4", "audio.m4a"])
        self.assertEqual(info["requested_formats"], [video, audio])

    def test_native_tracks_are_preserved_when_ranges_are_unsuitable(self):
        for override in [dict(filesize=None), dict(filesize=_YT_FRAGMENT_BYTES),
                         dict(protocol="m3u8_native"), dict(is_from_start=True),
                         dict(url="https://notgooglevideo.com/path"), dict(url="http://s.googlevideo.com/path")]:
            with self.subTest(override=override):
                tracks = selected_tracks()
                tracks[0].update(override)
                expected = deepcopy(tracks)
                _, info = _FastChopDownloadPP(None, parallel=True, audio_first=False).run(dict(requested_formats=tracks))
                self.assertEqual(info["requested_formats"], expected)
                self.assertNotIn("__postprocessors", info)

    def test_live_and_muxed_downloads_keep_their_original_metadata(self):
        for source in [dict(is_live=True, requested_formats=selected_tracks()),
                       dict(live_status="post_live", requested_formats=selected_tracks()),
                       dict(protocol="https", format_id="18")]:
            original = deepcopy(source)
            _FastChopDownloadPP(None, parallel=True, audio_first=True).run(source)
            self.assertEqual(source, original)


class FastChopDownloadTests(unittest.TestCase):
    url = "https://youtu.be/abcdefghijk"

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.folder / "source_original_1080p.mp4"
        self.track_file = self.folder / "source_original_1080p.f140-15.m4a"
        self.callback = Mock()
        self.log = Mock()
        self.enterContext(patch.object(Downloader, "probe_duration_sec", return_value=300))
        self.enterContext(patch.object(Downloader, "probe_video_size", return_value=(1920, 1080)))
        self.enterContext(patch.object(Downloader, "high_res_is_usable", return_value=False))
        self.enterContext(patch.object(Downloader, "source_is_usable", side_effect=lambda path: Path(path).is_file()))
        self.enterContext(patch.object(Downloader, "apply_cookies_to_opts", side_effect=lambda opts, url: dict(opts)))
        self.ydl = self.enterContext(patch("core.downloader_processor.yt_dlp.YoutubeDL"))
        self.session = self.ydl.return_value.__enter__.return_value

    def download(self, extract, *, url=None, **options):
        self.session.extract_info.side_effect = extract
        return Downloader.download_high_res_video(
            url or self.url, str(self.target), preserve_original_language=True,
            fast_chop=True, on_audio_ready=self.callback, log_fn=self.log, **options,
        )

    def finish(self):
        self.target.write_bytes(b"valid source")
        return {"title": "Original", "duration": 300, "requested_formats": selected_tracks()}

    def test_before_download_announces_only_selected_source_metadata_once_across_retries(self):
        metadata = Mock()

        def extract(url, download):
            options = self.ydl.call_args.args[0]
            self.assertNotIn("_on_selected", options)
            self.assertNotIn("_check_cancelled", options)
            pp = self.session.add_post_processor.call_args.args[0]
            pp.run(dict(title="Original", duration=300, language="en", requested_formats=selected_tracks(),
                        url="https://media.invalid/private", http_headers={"Example": "private"}))
            metadata.assert_called_once_with(dict(title="Original", duration=300, _audio_language="fr"))
            self.assertFalse(self.target.exists())
            if self.session.extract_info.call_count == 1:
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable")
            return self.finish()

        self.assertTrue(self.download(extract, on_metadata_ready=metadata, check_cancelled=Mock())["_high_ok"])
        metadata.assert_called_once()
        self.assertEqual(self.session.extract_info.call_count, 2)

    def test_changed_track_and_cached_metadata_follow_the_final_source(self):
        metadata = Mock()

        def extract(url, download):
            pp = self.session.add_post_processor.call_args.args[0]
            if self.session.extract_info.call_count == 1:
                pp.run(dict(title="Original", duration=300, acodec="aac", language="en"))
                raise RuntimeError("retry this format")
            pp.run(dict(title="Original", duration=300, requested_formats=selected_tracks()))
            return self.finish()

        self.download(extract, on_metadata_ready=metadata)
        self.assertEqual([c.args[0]["_audio_language"] for c in metadata.call_args_list], ["en", "fr"])
        metadata.reset_mock()
        with patch.object(Downloader, "high_res_is_usable", return_value=True):
            cached = self.download(extract, on_metadata_ready=metadata)
            self.assertTrue(cached["_skipped"])
            metadata.assert_called_once_with(dict(title="Original", duration=300, _audio_language="fr"))
            metadata.reset_mock()
            self.target.write_bytes(b"replacement source")
            self.download(extract, on_metadata_ready=metadata)
            metadata.assert_not_called()
        self.assertEqual(self.session.extract_info.call_count, 2)

    def test_optional_metadata_failure_keeps_the_source_and_hides_error_details(self):
        metadata = Mock(side_effect=ValueError("private request data"))

        def extract(url, download):
            self.session.add_post_processor.call_args.args[0].run(dict(
                title="Original", duration=300, requested_formats=selected_tracks()))
            return self.finish()

        with patch("core.downloader_processor.logger.warning") as warning:
            self.assertTrue(self.download(extract, on_metadata_ready=metadata)["_high_ok"])
        metadata.assert_called_once()
        self.assertNotIn("private request data", str(warning.call_args))
        self.assertEqual(self.session.extract_info.call_count, 1)

    def test_precancelled_download_never_opens_ytdlp(self):
        with self.assertRaises(InterruptedError):
            self.download(Mock(), check_cancelled=Mock(side_effect=InterruptedError()))
        self.ydl.assert_not_called()

    def test_cancel_in_progress_survives_wrapped_errors_without_a_retry(self):
        cancelled = False

        def check_cancelled():
            if cancelled:
                raise InterruptedError("stopped prefetch")

        def extract(url, download):
            nonlocal cancelled
            cancelled = True
            hook = self.ydl.call_args.args[0]["progress_hooks"][0]
            try:
                hook(dict(status="downloading", filename="example.mp4", downloaded_bytes=100))
            except InterruptedError as exc:
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable") from exc
            self.fail("progress hook ignored cancellation")

        with self.assertRaisesRegex(InterruptedError, "stopped prefetch"):
            self.download(extract, check_cancelled=check_cancelled)
        self.assertEqual(self.session.extract_info.call_count, 1)
        self.assertFalse(self.target.exists())

    def test_metadata_callback_can_stop_a_transfer_before_the_first_byte(self):
        metadata = Mock(side_effect=InterruptedError("cancelled"))

        def extract(url, download):
            self.session.add_post_processor.call_args.args[0].run(dict(title="Original"))
            return self.finish()

        with self.assertRaisesRegex(InterruptedError, "cancelled"):
            self.download(extract, on_metadata_ready=metadata)
        self.assertEqual(self.session.extract_info.call_count, 1)
        self.assertFalse(self.target.exists())

    def test_audio_callback_runs_before_video_and_progress_resets_between_files(self):
        def extract(url, download):
            options = self.ydl.call_args.args[0]
            self.assertNotIn("_on_audio_ready", options)
            self.assertEqual(options["format_sort"][:2], ["lang", "res:1080"])
            self.assertEqual(options["concurrent_fragment_downloads"], 6)
            self.assertFalse(options["nopart"])
            self.assertFalse(options["skip_unavailable_fragments"])
            self.assertEqual(self.session.add_post_processor.call_args.kwargs["when"], "before_dl")
            hook = options["progress_hooks"][0]
            video, audio = selected_tracks()
            self.track_file.write_bytes(b"audio")
            path = str(self.track_file)
            with patch("core.downloader_processor.time.monotonic", side_effect=[1, 8, 10, 51]), \
                    patch("core.downloader_processor.logger.info") as log:
                for size in (1_000_000, 4_000_000, 5_000_000):
                    hook(dict(status="downloading", filename=path, downloaded_bytes=size, info_dict=audio, speed=580000))
                self.assertEqual(log.call_count, 1)
                self.assertIn("MB/s", log.call_args.args[0])
                hook(dict(status="finished", filename=path, info_dict=audio))
                self.callback.assert_called_once_with(path, audio)
                hook(dict(status="downloading", filename="video.mp4", downloaded_bytes=1024, info_dict=video))
                hook(dict(status="finished", filename="video.mp4", info_dict=video))
            return self.finish()

        result = self.download(extract)
        self.assertEqual(result["_audio_language"], "fr")
        self.callback.assert_called_once()
        self.assertEqual(self.session.extract_info.call_count, 1)

    def test_corrupt_track_is_cleaned_before_plain_retry_without_audio_callback(self):
        other_file = self.folder / "other.f140.m4a"
        other_file.write_bytes(b"untouched")

        def extract(url, download):
            pp = self.session.add_post_processor.call_args.args[0]
            if self.session.extract_info.call_count == 1:
                self.assertTrue(pp.parallel)
                self.track_file.write_bytes(b"short")
                audio = dict(selected_tracks()[1], _fast_chop_bytes=999)
                self.ydl.call_args.args[0]["progress_hooks"][0](dict(
                    status="finished", filename=str(self.track_file), info_dict=audio))
            self.assertFalse(pp.parallel)
            self.assertTrue(pp.audio_first)
            self.assertFalse(self.track_file.exists())
            return self.finish()

        self.assertTrue(self.download(extract)["_high_ok"])
        self.assertEqual(self.session.extract_info.call_count, 2)
        self.assertEqual(other_file.read_bytes(), b"untouched")
        self.callback.assert_not_called()

    def test_416_retry_is_plain_and_keeps_incomplete_files_separate(self):
        def extract(url, download):
            if self.session.extract_info.call_count == 1:
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable")
            self.assertFalse(self.session.add_post_processor.call_args.args[0].parallel)
            self.assertFalse(self.ydl.call_args.args[0]["nopart"])
            self.assertFalse(self.ydl.call_args.args[0]["continuedl"])
            return self.finish()

        self.assertTrue(self.download(extract)["_high_ok"])
        self.assertEqual(self.session.extract_info.call_count, 2)

    def test_optional_audio_callback_failure_does_not_abort_download(self):
        def extract(url, download):
            self.track_file.write_bytes(b"audio")
            self.ydl.call_args.args[0]["progress_hooks"][0](dict(
                status="finished", filename=str(self.track_file), info_dict=selected_tracks()[1]))
            return self.finish()

        self.callback.side_effect = OSError("could not copy")
        with patch("core.downloader_processor.logger.warning"):
            self.assertTrue(self.download(extract)["_high_ok"])
        self.callback.assert_called_once()
        self.assertEqual(self.session.extract_info.call_count, 1)

    def test_non_youtube_source_does_not_enable_fast_chop_download_hooks(self):
        self.download(lambda url, download: self.finish(), url="https://example.invalid/video")
        self.session.add_post_processor.assert_not_called()
        self.assertEqual(self.ydl.call_args.args[0]["concurrent_fragment_downloads"], 16)
        self.callback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
