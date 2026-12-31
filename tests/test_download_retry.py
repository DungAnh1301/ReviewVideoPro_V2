"""Exercise source-download retries with local placeholders and simulated HTTP errors."""

import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.downloader_processor import DownloaderProcessor as Downloader
from core.downloader_processor import MembersOnlyVideoError


class DownloadRetryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.folder / "source_video.mp4"
        self.logs = Mock()
        self.url = "https://www.youtube.com/watch?v=video000001"
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No HTTP")))
        self.enterContext(patch.object(Downloader, "probe_duration_sec", return_value=914.05))
        self.enterContext(patch.object(Downloader, "probe_video_size", return_value=(1920, 1080)))

    def write(self, name, content=b"partial"):
        path = self.folder / name
        path.write_bytes(content)
        return path

    @staticmethod
    def usable(path, *args, **kwargs):
        return Path(path).is_file() and Path(path).read_bytes() == b"complete"

    def fetch(self, **options):
        return Downloader.ytdlp_fetch(
            self.url, str(self.target), options, self.usable, "Already downloaded", log_fn=self.logs)

    def high(self):
        with patch.object(Downloader, "high_res_is_usable", side_effect=self.usable), \
                patch.object(Downloader, "source_is_usable", side_effect=self.usable):
            return Downloader.download_high_res_video(self.url, str(self.target), log_fn=self.logs)

    def test_cleanup_handles_format_suffixes_and_only_the_requested_download(self):
        leftovers = ["source_video.f399.mp4", "source_video.f140-1.m4a",
                     "source_video.f251-drc.webm", "source_video.mp4.part",
                     "source_video.mp4.ytdl", "source_video.part-Frag2",
                     "source_video.temp.mp4", "source_video.not_hd.tmp.mp4"]
        preserved = ["source_video.mp4", "source_video_low.mp4", "source_video_low.f18.mp4",
                     "source_video_low.temp.mp4", "other.f140-1.m4a", "original_title.txt"]
        for name in leftovers + preserved:
            self.write(name)
        count = Downloader.cleanup_ytdlp_resume_junk(
            str(self.folder), log_fn=self.logs, target_path=str(self.target))
        self.assertEqual(count, len(leftovers))
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), sorted(preserved))

    def test_valid_final_skips_network_and_preserves_existing_download_artifacts(self):
        self.write(self.target.name, b"complete")
        track = self.write("source_video.f399.mp4")
        with patch.object(Downloader, "_ytdlp_download_to") as download:
            self.assertTrue(self.fetch()["_skipped"])
        download.assert_not_called()
        self.assertTrue(track.exists())

    def test_416_restarts_once_without_resume_after_removing_invalid_files(self):
        calls = []

        def download(url, path, options):
            calls.append(options)
            if len(calls) == 1:
                self.write(self.target.name)
                self.write("source_video.f140-1.m4a")
                self.write("source_video.temp.mp4")
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable")
            self.assertFalse(self.target.exists())
            self.assertFalse((self.folder / "source_video.f140-1.m4a").exists())
            self.assertFalse((self.folder / "source_video.temp.mp4").exists())
            self.write(self.target.name, b"complete")
            return {"duration": 914.05}

        options = {"continuedl": True}
        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download):
            result = Downloader.ytdlp_fetch(
                self.url, str(self.target), options, self.usable, "Cached", log_fn=self.logs)
        self.assertFalse(result["_skipped"])
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1]["continuedl"])
        self.assertTrue(calls[1]["overwrites"])
        self.assertTrue(calls[1]["nopart"])
        self.assertEqual(options, {"continuedl": True})

    def test_416_with_a_valid_completed_final_does_not_redownload(self):
        def download(*args):
            self.write(self.target.name, b"complete")
            raise RuntimeError("HTTP Error 416: Requested range not satisfiable")

        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download) as call:
            self.assertTrue(self.fetch()["_skipped"])
        self.assertEqual(call.call_count, 1)

    def test_high_res_cleans_failed_merge_before_the_next_thread_configuration(self):
        calls = []

        def download(url, path, options):
            calls.append(options)
            if len(calls) == 1:
                self.write("source_video.f140-1.m4a")
                self.write("source_video.temp.mp4")
                raise RuntimeError("ERROR: Postprocessing: Conversion failed!")
            self.assertFalse((self.folder / "source_video.f140-1.m4a").exists())
            self.assertFalse((self.folder / "source_video.temp.mp4").exists())
            self.write(self.target.name, b"complete")
            return {"duration": 914.05, "fps": 60}

        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download):
            result = self.high()
        self.assertTrue(result["_high_ok"])
        self.assertEqual(result["fps"], 60)
        self.assertEqual([options["concurrent_fragment_downloads"] for options in calls], [16, 8])
        self.assertLess(calls[1]["format_sort"].index("fps"), calls[1]["format_sort"].index("ext:mp4:m4a"))

    def test_high_res_416_recovery_uses_the_existing_retry_helper(self):
        calls = []

        def download(url, path, options):
            calls.append(options)
            if len(calls) == 1:
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable")
            self.write(self.target.name, b"complete")
            return {"duration": 914.05}

        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download):
            self.assertTrue(self.high()["_high_ok"])
        self.assertEqual(len(calls), 2)
        self.assertEqual([options["concurrent_fragment_downloads"] for options in calls], [16, 16])
        self.assertFalse(calls[1]["continuedl"])

    def test_unusable_cached_final_is_replaced_before_download(self):
        self.write(self.target.name, b"partial")

        def download(*args):
            self.assertFalse(self.target.exists())
            self.write(self.target.name, b"complete")
            return {"duration": 914.05}

        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download):
            self.assertTrue(self.high()["_high_ok"])

    def test_fast_chop_target_uses_its_own_download_template_and_cleanup(self):
        self.target = self.folder / "source_1080p.mp4"
        leftover = self.write("source_1080p.f140-1.m4a")

        def download(url, path, options):
            self.assertEqual(options["outtmpl"], str(self.folder / "source_1080p.%(ext)s"))
            self.assertFalse(leftover.exists())
            self.write(self.target.name, b"complete")
            return {"duration": 914.05}

        with patch.object(Downloader, "_ytdlp_download_to", side_effect=download):
            self.assertTrue(self.high()["_high_ok"])

    def test_disk_full_stops_after_one_attempt_and_identifies_the_storage_error(self):
        errors = [OSError(errno.ENOSPC, "No space left on device"),
                  RuntimeError("ERROR: unable to write data: [Errno 28] No space left on device"),
                  RuntimeError("[WinError 112] There is not enough space on the disk")]
        for error in errors:
            with self.subTest(error=error), \
                    patch.object(Downloader, "_ytdlp_download_to", side_effect=error) as download:
                with self.assertRaises(OSError) as raised:
                    self.high()
                self.assertEqual(raised.exception.errno, errno.ENOSPC)
                self.assertIn(str(self.folder), str(raised.exception))
                download.assert_called_once()

    def test_members_only_stops_after_one_attempt_and_reports_required_access(self):
        messages = [
            "ERROR: [youtube] WGX4RchSgrA: Join this channel to get access to members-only content like this video, and other exclusive perks.",
            "ERROR: [youtube] This is a members-only video",
            "ERROR: [youtube] JOIN THIS CHANNEL TO GET ACCESS",
        ]
        for message in messages:
            error = RuntimeError(message)
            with self.subTest(message=message), \
                    patch.object(Downloader, "_ytdlp_download_to", side_effect=error) as download:
                with self.assertRaisesRegex(MembersOnlyVideoError, "chỉ dành cho hội viên") as raised:
                    self.high()
                self.assertIn("Cookie YouTube", str(raised.exception))
                self.assertIn(message, str(raised.exception))
                self.assertIs(raised.exception.__cause__, error)
                download.assert_called_once()

    def test_members_only_with_unplayable_does_not_retry_without_cookies(self):
        error = RuntimeError("UNPLAYABLE: Join this channel to get access to members-only content")
        with patch.object(Downloader, "apply_cookies_to_opts", return_value={"cookiefile": "cookies.txt"}), \
                patch("core.downloader_processor.yt_dlp.YoutubeDL") as youtube_dl:
            extractor = youtube_dl.return_value.__enter__.return_value.extract_info
            extractor.side_effect = error
            with self.assertRaises(RuntimeError) as raised:
                Downloader._ytdlp_download_to(self.url, str(self.target), {})
        self.assertIs(raised.exception, error)
        youtube_dl.assert_called_once()
        extractor.assert_called_once_with(self.url, download=True)

    def test_members_only_during_cookie_or_mobile_fallback_preserves_access_error(self):
        error = RuntimeError("Join this channel to get access to members-only content")
        for options in ({"cookiefile": "cookies.txt"}, {}):
            with self.subTest(options=options), \
                    patch.object(Downloader, "apply_cookies_to_opts", return_value=dict(options)), \
                    patch("core.downloader_processor.yt_dlp.YoutubeDL") as youtube_dl:
                extractor = youtube_dl.return_value.__enter__.return_value.extract_info
                extractor.side_effect = [RuntimeError("UNPLAYABLE"), error]
                with self.assertRaises(RuntimeError) as raised:
                    Downloader._ytdlp_download_to(self.url, str(self.target), {})
                self.assertIs(raised.exception, error)
                self.assertEqual(extractor.call_count, 2)

    def test_generic_network_or_bot_errors_still_try_all_thread_configurations(self):
        for message in ("HTTP Error 403: Forbidden", "Sign in to confirm you're not a bot"):
            with self.subTest(message=message), \
                    patch.object(Downloader, "_ytdlp_download_to", side_effect=RuntimeError(message)) as download:
                with self.assertRaisesRegex(RuntimeError, "sau 3 lần thử"):
                    self.high()
                self.assertEqual(download.call_count, 3)

    def test_download_failure_reports_the_actual_error(self):
        error = RuntimeError("HTTP Error 416: Requested range not satisfiable")
        with patch.object(Downloader, "_ytdlp_download_to", side_effect=error) as download:
            with self.assertRaisesRegex(RuntimeError, "sau 3 lần thử.*416") as raised:
                self.high()
        self.assertEqual(download.call_count, 6)
        self.assertNotIn("không đạt chuẩn 1080p", str(raised.exception))

    def test_low_res_retry_preserves_the_high_res_tracks(self):
        high_track = self.write("source_video.f399.mp4")
        low = self.folder / "source_video_low.mp4"
        calls = []

        def download(url, path, options):
            calls.append(options)
            if len(calls) == 1:
                self.write("source_video_low.f140-1.m4a")
                raise RuntimeError("HTTP Error 416: Requested range not satisfiable")
            self.assertFalse((self.folder / "source_video_low.f140-1.m4a").exists())
            low.write_bytes(b"complete")
            return {"duration": 914.05}

        with patch.object(Downloader, "low_res_is_usable", side_effect=self.usable), \
                patch.object(Downloader, "_ytdlp_download_to", side_effect=download), \
                patch.object(Downloader, "remux_faststart"):
            result = Downloader.download_low_res_video(self.url, str(low), log_fn=self.logs)
        self.assertEqual(result, str(low))
        self.assertTrue(high_track.exists())
        self.assertFalse(calls[1]["continuedl"])

    def test_low_res_disk_full_does_not_fall_back_to_another_render(self):
        with patch.object(Downloader, "low_res_is_usable", return_value=False), \
                patch.object(Downloader, "_ytdlp_download_to", side_effect=OSError(errno.ENOSPC, "No space left on device")) as download, \
                patch.object(Downloader, "render_low_res_360p") as render:
            with self.assertRaises(OSError):
                Downloader.download_low_res_video(
                    self.url, str(self.folder / "source_video_low.mp4"),
                    source_video=str(self.target), log_fn=self.logs)
        download.assert_called_once()
        render.assert_not_called()

    def test_low_res_members_only_falls_back_to_the_downloaded_source(self):
        self.write(self.target.name, b"complete")
        low = self.folder / "source_video_low.mp4"
        error = RuntimeError("Join this channel to get access to members-only content")

        def render(source_path, dest_path):
            self.assertEqual(source_path, str(self.target))
            self.assertEqual(dest_path, str(low))
            low.write_bytes(b"complete")
            return str(low)

        with patch.object(Downloader, "low_res_is_usable", side_effect=self.usable), \
                patch.object(Downloader, "_ytdlp_download_to", side_effect=error) as download, \
                patch.object(Downloader, "render_low_res_360p", side_effect=render) as render_low:
            result = Downloader.download_low_res_video(
                self.url, str(low), source_video=str(self.target), log_fn=self.logs)
        self.assertEqual(result, str(low))
        download.assert_called_once()
        render_low.assert_called_once_with(str(self.target), str(low))

    def test_low_res_members_only_without_a_source_returns_to_the_caller(self):
        error = RuntimeError("Join this channel to get access to members-only content")
        with patch.object(Downloader, "low_res_is_usable", return_value=False), \
                patch.object(Downloader, "_ytdlp_download_to", side_effect=error) as download, \
                patch.object(Downloader, "render_low_res_360p") as render:
            result = Downloader.download_low_res_video(
                self.url, str(self.folder / "source_video_low.mp4"), log_fn=self.logs)
        self.assertEqual(result, "")
        download.assert_called_once()
        render.assert_not_called()


if __name__ == "__main__":
    unittest.main()
