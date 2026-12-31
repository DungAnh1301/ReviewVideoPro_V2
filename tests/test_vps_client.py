import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.vps_client import DEFAULT_SERVER_URL, ConvitconVPSClient, merge_v2_nicknames_into_note


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.content = b"{}"

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self):
        self.headers = {}
        self.post_calls = []

    def post(self, url, json, timeout):
        self.post_calls.append((url, json, timeout))
        return FakeResponse(200, {"status": "success", "note": json["note"]})

    def get(self, url, timeout):
        return FakeResponse(200, {"channels": []})


class VPSLoginTests(unittest.TestCase):
    def setUp(self):
        self.session = MagicMock(headers={}, cookies={})
        self.client = ConvitconVPSClient(self.session)
        self.addCleanup(self.client.close)
        self.client.resolve_working_url = Mock(return_value=(True, DEFAULT_SERVER_URL))
        self.client.on_auth_expired = Mock()
        self.success = FakeResponse(200, {"status": "success", "username": "watch"})
        self.unauthorized = FakeResponse(401, {"status": "unauthorized"})

    def login(self):
        return self.client.login(DEFAULT_SERVER_URL, "watch", "test-password")[0]

    def test_only_explicit_login_401_rejects_saved_credentials(self):
        self.session.post.side_effect = [
            self.unauthorized, FakeResponse(503, {}), FakeResponse(200, {"status": "error"}),
            FakeResponse(200, []), requests.Timeout(), self.success,
        ]
        self.assertFalse(self.login())
        self.assertTrue(self.client.login_rejected)
        for _ in range(4):
            self.assertFalse(self.login())
            self.assertFalse(self.client.login_rejected)
        self.assertTrue(self.login())
        self.assertFalse(self.client.login_rejected)

    def test_expired_request_renews_once_and_retries_the_note(self):
        self.session.post.side_effect = [self.success, self.unauthorized, self.success, FakeResponse(200, {"status": "success"})]
        self.session.get.return_value = FakeResponse(200, {"channels": []})
        self.assertTrue(self.login())
        self.assertTrue(self.client.update_channel_note(1, "UC123", "note")[0])
        calls = self.session.post.call_args_list
        self.assertEqual(calls[0], calls[2])
        self.assertEqual(calls[1], calls[3])
        self.client.on_auth_expired.assert_not_called()

    def test_failed_renewal_signals_once_and_does_not_replay_rejected_password(self):
        self.session.get.return_value = self.unauthorized
        self.session.post.side_effect = [self.success, self.unauthorized, self.success]
        self.assertTrue(self.login())
        self.assertFalse(self.client.fetch_my_channels_checked()[0])
        self.assertFalse(self.client.fetch_my_channels_checked()[0])
        self.assertTrue(self.client.login_rejected)
        self.assertTrue(self.client.auth_expired)
        self.client.on_auth_expired.assert_called_once()
        self.assertEqual(self.session.post.call_count, 2)
        self.assertTrue(self.login())
        self.assertFalse(self.client.auth_expired)

    def test_renewal_network_failure_preserves_retry(self):
        self.session.get.return_value = self.unauthorized
        self.session.post.side_effect = [self.success, requests.ConnectionError()]
        self.assertTrue(self.login())
        self.assertFalse(self.client.fetch_my_channels_checked()[0])
        self.client.on_auth_expired.assert_called_once()
        self.assertFalse(self.client.login_rejected)
        self.assertTrue(self.client.auth_expired)

    @patch("core.vps_client.time.sleep")
    def test_channel_scan_retries_a_transient_reset_for_idempotent_get(self, sleep):
        self.session.get.side_effect = [
            requests.ConnectionError("10054"), FakeResponse(200, {"channels": [{"id": 1}]}),
        ]
        self.client.on_log = Mock()
        ok, channels, message = self.client.fetch_my_channels_checked()
        self.assertTrue(ok, message)
        self.assertEqual(channels, [{"id": 1}])
        self.assertEqual(self.session.get.call_count, 2)
        sleep.assert_called_once_with(0.25)
        self.session.post.assert_not_called()
        self.client.on_log.assert_not_called()

    @patch("core.vps_client.time.sleep")
    def test_reset_retries_leave_one_auth_renewal_for_a_later_401(self, sleep):
        self.session.post.return_value = self.success
        self.assertTrue(self.login())
        self.session.get.side_effect = [
            requests.exceptions.ChunkedEncodingError("10054"), requests.Timeout(),
            self.unauthorized, FakeResponse(200, {"channels": []}),
        ]
        self.assertTrue(self.client.fetch_my_channels_checked()[0])
        self.assertEqual(self.session.get.call_count, 4)
        self.assertEqual(self.session.post.call_count, 2)
        self.assertEqual(sleep.call_args_list, [call(0.25), call(0.5)])
        self.client.on_auth_expired.assert_not_called()

    @patch("core.vps_client.time.sleep")
    def test_failed_channel_scan_logs_once_after_get_retries(self, sleep):
        self.session.get.side_effect = requests.ConnectionError("Connection aborted.", ConnectionResetError(10054, "reset"))
        logs = []
        self.client.on_log = logs.append
        ok, channels, message = self.client.fetch_my_channels_checked()
        self.assertFalse(ok)
        self.assertEqual(channels, [])
        self.assertEqual(message, "Không đọc được danh sách kênh VPS.")
        self.assertEqual(self.session.get.call_count, 3)
        self.assertEqual(len(logs), 1)
        self.assertIn("/api/pc/my_channels", logs[0])
        self.assertIn("10054", logs[0])
        self.assertNotIn("ConnectionResetError", logs[0])
        self.assertEqual(sleep.call_args_list, [call(0.25), call(0.5)])
        self.assertFalse(self.client.auth_expired)

    def test_stop_during_backoff_cancels_channel_scan(self):
        self.session.get.side_effect = requests.ConnectionError("10054")
        stop = threading.Event()

        def cancel(delay):
            stop.set()
            return True

        with patch.object(stop, "wait", side_effect=cancel) as wait:
            self.assertFalse(self.client._read_my_channels(stop)[0])
        wait.assert_called_once_with(0.25)
        self.session.get.assert_called_once()

    @patch("core.vps_client.time.sleep")
    def test_close_during_backoff_prevents_next_get(self, sleep):
        self.session.get.side_effect = requests.ConnectionError("10054")
        sleep.side_effect = lambda delay: self.client.close()
        self.assertFalse(self.client.fetch_my_channels_checked()[0])
        self.session.get.assert_called_once()

    @patch("core.vps_client.time.sleep")
    def test_reset_does_not_replay_a_note_update(self, sleep):
        self.session.post.side_effect = requests.ConnectionError("10054")
        self.assertFalse(self.client.update_channel_note(1, "UC123", "note")[0])
        self.session.post.assert_called_once()
        sleep.assert_not_called()
        self.assertFalse(self.client.auth_expired)

    @patch("core.vps_client.requests.Session")
    def test_stream_requests_uncompressed_live_events(self, factory):
        response = factory.return_value.get.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_lines.return_value = []
        self.client._stream_once(threading.Event())
        options = factory.return_value.get.call_args.kwargs
        self.assertTrue(options["stream"])
        self.assertEqual(options["headers"]["Accept"], "text/event-stream")
        self.assertEqual(options["headers"]["Cache-Control"], "no-cache")
        self.assertEqual(options["headers"]["Accept-Encoding"], "identity")

    @patch("core.vps_client.requests.Session")
    def test_new_stream_updates_publication_cutoff_and_marks_queued_callbacks(self, factory):
        videos = []
        self.client.on_new_video = videos.append
        response = factory.return_value.get.return_value.__enter__.return_value
        response.status_code = 200
        for ts, video in [(100, 'old00000001'), (140, 'new00000001')]:
            response.iter_lines.return_value = ['event: video_ready', 'data: {"video_id":"' + video + '"}', '']
            with patch('core.vps_client.time.time', return_value=ts):
                self.client._stream_once(threading.Event())
            self.assertEqual(self.client.stream_since, ts)
            self.assertEqual(videos[-1]['_stream_generation'], self.client.stream_generation)
        self.assertNotEqual(videos[0]['_stream_generation'], videos[1]['_stream_generation'])

    @patch("core.vps_client.requests.Session")
    def test_short_stream_resets_back_off_until_heartbeat_and_keep_login(self, factory):
        waits, logs = [], []
        stop = self.client._stop_event
        self.client.on_log = logs.append
        self.client.request_channel_sync = Mock()
        self.session.post.return_value = self.success
        self.assertTrue(self.login())

        def lines(**kwargs):
            yield from ("event: connected", "data: {}", "")
            if len(waits) == 6:
                yield ": keepalive "
            reset = ConnectionResetError(10054, "An existing connection was forcibly closed")
            raise requests.exceptions.ChunkedEncodingError("Connection broken", reset)

        def wait(delay):
            waits.append(delay)
            if len(waits) == 7:
                stop.set()
            return stop.is_set()

        response = factory.return_value.get.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_lines.side_effect = lines
        with patch.object(stop, "wait", side_effect=wait):
            self.client._watch_loop()

        self.assertEqual(waits, [2, 4, 8, 16, 30, 30, 2])
        self.assertEqual(sum("10054" in msg for msg in logs), 7)
        self.assertEqual(sum("Đã nối lại" in msg for msg in logs), 6)
        self.assertFalse(any("ConnectionResetError" in msg for msg in logs))
        self.session.post.assert_called_once()
        self.client.on_auth_expired.assert_not_called()

    def test_slow_scan_never_blocks_video_or_overwrites_newer_push(self):
        started, resume = threading.Event(), threading.Event()
        workers, updates, videos = [], [], []

        def slow_scan(*args, **kwargs):
            workers.append(threading.current_thread())
            started.set()
            resume.wait(3)
            return FakeResponse(200, {"channels": [{"id": 1}]})

        self.addCleanup(resume.set)
        self.session.get.side_effect = slow_scan
        self.client.on_new_video = videos.append
        self.client.on_channels_updated = updates.append
        self.client._dispatch_event("connected", "{}")
        self.assertTrue(started.wait(2))
        self.client.request_channel_sync(initial=True)  # login fallback timer
        self.client._dispatch_event("connected", "{}")
        self.client._dispatch_event("video_ready", '{"video_id":"vid00000001"}')
        self.client._dispatch_event("channels_updated", '{"channels":[{"id":2}]}')
        self.assertEqual(videos, [{"video_id": "vid00000001"}])
        self.assertEqual(updates, [[{"id": 2}]])
        resume.set()
        workers[0].join(2)
        self.assertFalse(workers[0].is_alive())
        self.client.request_channel_sync(initial=True)
        self.session.get.assert_called_once()
        self.assertEqual(updates, [[{"id": 2}]])

    def test_background_scan_recovers_after_exhausting_fast_retries_without_another_sse(self):
        stop = self.client._stop_event
        channels = [{"id": n} for n in range(25)]
        self.session.get.side_effect = [ConnectionResetError(10054, "reset")] * 3 + [
            FakeResponse(200, {"channels": channels}),
        ]
        self.client.on_channels_updated = Mock()
        with patch.object(stop, "wait", return_value=False) as wait:
            self.client._sync_channels(stop)
        self.assertEqual(wait.call_args_list, [call(0.25), call(0.5), call(30)])
        self.client.on_channels_updated.assert_called_once_with(channels)
        self.client.on_auth_expired.assert_not_called()

    def test_close_during_login_suppresses_late_success(self):
        def closing(*args, **kwargs):
            self.client.close()
            return self.success

        self.session.post.side_effect = closing
        self.assertFalse(self.login())
        self.assertFalse(self.login())
        self.assertEqual(self.client._password, "")
        self.session.post.assert_called_once()
        self.client.start_watching()
        self.assertIsNone(self.client._worker_thread)

    @patch("core.vps_client.requests.Session")
    def test_stream_stops_after_second_401_even_if_login_returns_success(self, factory):
        self.session.post.return_value = self.success
        self.assertTrue(self.login())
        factory.return_value.get.return_value.__enter__.return_value = self.unauthorized
        expired = threading.Event()
        self.client.on_auth_expired = lambda message: expired.set()
        self.client.start_watching()
        self.assertTrue(expired.wait(3))
        self.assertTrue(self.client.auth_expired)
        self.assertFalse(self.client.login_rejected)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(self.session.post.call_count, 2)

    @patch("core.vps_client.requests.Session")
    def test_stop_start_while_reading_keeps_a_single_worker_and_drops_old_event(self, factory):
        started = threading.Event()
        resume = threading.Event()
        delivered = threading.Event()
        videos = []

        def on_video(payload):
            videos.append(payload["video_id"])
            self.client.stop_watching()
            delivered.set()

        def lines(video_id):
            yield "event: video_ready"
            yield 'data: {"video_id":"' + video_id + '"}'
            if video_id == "old00000001":
                started.set()
                resume.wait(5)
            yield ""

        def stream(video_id):
            session = MagicMock()
            response = session.get.return_value.__enter__.return_value
            response.status_code = 200
            response.iter_lines.return_value = lines(video_id)
            return session

        factory.side_effect = [stream("old00000001"), stream("new00000001")]
        self.client.on_new_video = on_video
        self.client.start_watching()
        self.addCleanup(resume.set)
        self.assertTrue(started.wait(3))
        worker = self.client._worker_thread
        self.client.stop_watching()
        self.client.start_watching()
        self.client.start_watching()
        self.assertIs(self.client._worker_thread, worker)
        resume.set()
        self.assertTrue(delivered.wait(3))
        worker.join(timeout=3)
        self.assertEqual(videos, ["new00000001"])
        self.assertEqual(factory.call_count, 2)


class VPSChannelScheduleTests(unittest.TestCase):
    def setUp(self):
        self.session = MagicMock(headers={}, cookies={})
        self.client = ConvitconVPSClient(self.session)
        self.addCleanup(self.client.close)
        self.client.on_auth_expired = Mock()
        self.channel_id = "UCAbCdEfGhIjKlMnOpQrStUv"
        self.payload = {self.channel_id: {
            "slot_text": "08:00–08:30",
            "rate_badge_text": "7 video/7 ngày · TB 1 video/ngày",
            "daily_regular": True,
            "daily_active_days": 7,
            "next_est_utc": "2026-12-29T01:00:00+00:00",
        }}

    def test_reads_raw_uc_mapping_with_the_existing_session(self):
        self.session.get.return_value = FakeResponse(200, self.payload)
        ok, schedules, message = self.client.fetch_channel_schedules_checked()
        self.assertTrue(ok, message)
        self.assertEqual(schedules, self.payload)
        self.assertIn(self.channel_id, schedules)
        self.session.get.assert_called_once_with(
            DEFAULT_SERVER_URL + "/api/channel_schedules", timeout=8,
        )
        self.session.post.assert_not_called()

    def test_empty_schedule_mapping_is_a_success(self):
        self.session.get.return_value = FakeResponse(200, {})
        self.assertEqual(self.client.fetch_channel_schedules_checked(), (True, {}, ""))

    def test_rejects_malformed_mapping_and_error_objects(self):
        for payload in ([], None, "<html>Login</html>", {"status": "error"},
                        {"status": {}}, {self.channel_id: []},
                        {self.channel_id: {}}, {self.channel_id: {"slot_text": 8}}):
            with self.subTest(payload=payload):
                self.session.get.return_value = FakeResponse(200, payload)
                ok, schedules, message = self.client.fetch_channel_schedules_checked()
                self.assertFalse(ok)
                self.assertEqual(schedules, {})
                self.assertIn("định dạng", message)
        self.client.on_auth_expired.assert_not_called()

    def test_rejects_non_json_and_followed_login_redirect(self):
        response = Mock(status_code=200, history=[])
        response.json.side_effect = ValueError("HTML login page")
        self.session.get.return_value = response
        self.assertIn("JSON", self.client.fetch_channel_schedules_checked()[2])
        response.json.reset_mock()
        response.history = [FakeResponse(302, {})]
        self.assertIn("chuyển hướng", self.client.fetch_channel_schedules_checked()[2])
        response.json.assert_not_called()

    def test_unsupported_endpoint_and_http_errors_keep_the_session(self):
        for status in (404, 302, 503):
            with self.subTest(status=status):
                self.session.get.return_value = FakeResponse(status, {})
                ok, schedules, message = self.client.fetch_channel_schedules_checked()
                self.assertFalse(ok)
                self.assertEqual(schedules, {})
                self.assertIn(str(status), message)
                self.assertFalse(self.client.auth_expired)
                if status == 404:
                    self.assertIn("chưa hỗ trợ", message)
        self.client.on_auth_expired.assert_not_called()

    @patch("core.vps_client.time.sleep")
    def test_schedule_read_retries_transient_reset(self, sleep):
        self.session.get.side_effect = [
            requests.ConnectionError("10054"), FakeResponse(200, self.payload),
        ]
        self.assertEqual(self.client.fetch_channel_schedules_checked(), (True, self.payload, ""))
        self.assertEqual(self.session.get.call_count, 2)
        sleep.assert_called_once_with(0.25)

    def test_schedule_read_recovers_expired_auth_once(self):
        self.client.resolve_working_url = Mock(return_value=(True, DEFAULT_SERVER_URL))
        self.session.post.return_value = FakeResponse(200, {"status": "success", "username": "watch"})
        self.assertTrue(self.client.login(DEFAULT_SERVER_URL, "watch", "test-password")[0])
        self.session.get.side_effect = [FakeResponse(401, {}), FakeResponse(200, self.payload)]
        self.assertEqual(self.client.fetch_channel_schedules_checked(), (True, self.payload, ""))
        self.assertEqual(self.session.post.call_count, 2)
        self.assertEqual(self.session.get.call_count, 2)
        self.client.on_auth_expired.assert_not_called()

    def test_close_during_schedule_read_discards_late_reply(self):
        def close_during_request(*args, **kwargs):
            self.client.close()
            return FakeResponse(200, self.payload)

        self.session.get.side_effect = close_during_request
        ok, schedules, message = self.client.fetch_channel_schedules_checked()
        self.assertFalse(ok)
        self.assertEqual(schedules, {})
        self.assertIn("dừng", message)

    def test_auth_expiry_during_json_decode_discards_late_reply(self):
        response = Mock(status_code=200, history=[])

        def expire_during_decode():
            self.client.auth_expired = True
            return self.payload

        response.json.side_effect = expire_during_decode
        self.session.get.return_value = response
        self.assertFalse(self.client.fetch_channel_schedules_checked()[0])


class VPSClientNoteTests(unittest.TestCase):
    def test_new_channels_use_backup_note_for_default_empty_and_legacy_labels(self):
        for note in (None, "", "   ", "DeviceNoName", "Dự bị"):
            with self.subTest(note=note):
                session = FakeSession()
                client = ConvitconVPSClient(session)
                if note is None:
                    ok, message = client.add_channel("@new")
                else:
                    ok, message = client.add_channel("@new", note)
                self.assertTrue(ok, message)
                self.assertEqual(session.post_calls[0][1], {"url": "@new", "note": "Dự bị"})

    def test_default_note_is_never_used_as_a_channel_name_for_registration(self):
        client = ConvitconVPSClient(FakeSession())
        other = {"id": 1, "channel_id": "UC000000000000000000001", "channel_name": "Dự bị", "channel_url": "@other"}
        new = {"id": 2, "channel_id": "UC000000000000000000002", "channel_url": "@new"}
        client._read_my_channels = Mock(side_effect=[(True, [other], "ok"), (True, [other, new], "ok")])
        client.add_channel = Mock(return_value=(True, "added"))
        ok, remote, message = client.ensure_channel("@new")
        self.assertTrue(ok, message)
        self.assertEqual(remote, new)
        client.add_channel.assert_called_once_with("@new", "Dự bị")

    def test_default_and_legacy_notes_become_plain_nicknames(self):
        nick = "chloe.smith5924"
        for existing in ("", "DeviceNoName", "Dự bị", "V2 Nick: old", "DeviceNoName | V2 Nick: old",
                         f"DeviceNoName | V2 Nick: {nick}", nick):
            with self.subTest(existing=existing):
                self.assertEqual(merge_v2_nicknames_into_note(existing, [nick]), nick)

    def test_plain_nicknames_are_deduplicated_and_fit_the_web_field(self):
        names = [" first ", "", "FIRST", "@second"]
        note = merge_v2_nicknames_into_note("DeviceNoName", names)
        self.assertEqual(note, "first, @second")
        self.assertEqual(merge_v2_nicknames_into_note(note, names), note)
        self.assertEqual(merge_v2_nicknames_into_note("", ["x" * 250, "second"]), "x" * 250 + ", +1")
        self.assertEqual(merge_v2_nicknames_into_note("DeviceNoName", []), "Dự bị")

    def test_only_replace_the_last_synced_plain_note_if_it_is_unchanged(self):
        self.assertEqual(
            merge_v2_nicknames_into_note("old.nick", ["new.nick"], previous_nick_note="old.nick"),
            "new.nick",
        )
        self.assertEqual(
            merge_v2_nicknames_into_note("Máy 2", ["new.nick"], previous_nick_note="old.nick"),
            "Máy 2 | V2 Nick: new.nick",
        )
        self.assertEqual(merge_v2_nicknames_into_note("Máy 2 | V2 Nick: new.nick", []), "Máy 2")

    def test_matching_channel_prefers_channel_id_over_duplicate_name(self):
        channels = [
            {"channel_id": "UC9999999999abcd", "channel_name": "Same name"},
            {"channel_id": "UC1234567890abcdef", "channel_name": "Other name"},
        ]

        match = ConvitconVPSClient.find_matching_channel(
            channels, "https://www.youtube.com/channel/UC1234567890abcdef", "Same name"
        )

        self.assertEqual(match["channel_id"], "UC1234567890abcdef")

    def test_matching_channel_falls_back_to_channel_name(self):
        channels = [{"channel_id": "UC1234567890abcdef", "channel_name": "My Channel"}]

        match = ConvitconVPSClient.find_matching_channel(
            channels, "@old_handle", "my channel"
        )

        self.assertEqual(match["channel_id"], "UC1234567890abcdef")

    def test_note_preserves_user_text_and_replaces_v2_nicks(self):
        note = merge_v2_nicknames_into_note("AutoSub", ["camila.carlson1", "@second_nick"])

        self.assertEqual(note, "AutoSub | V2 Nick: camila.carlson1, @second_nick")
        self.assertEqual(
            merge_v2_nicknames_into_note(note, ["new_nick"]),
            "AutoSub | V2 Nick: new_nick",
        )
        self.assertEqual(merge_v2_nicknames_into_note(note, []), "AutoSub")

    def test_update_note_uses_web_row_and_youtube_channel_ids(self):
        session = FakeSession()
        client = ConvitconVPSClient(session)
        client.base_url = "https://convitcon.cv"

        ok, message = client.update_channel_note(
            27, "UC1234567890abcdef", "AutoSub | V2 Nick: camila.carlson1"
        )

        self.assertTrue(ok, message)
        self.assertEqual(
            session.post_calls[0],
            (
                "https://convitcon.cv/api/pc/update_note",
                {
                    "id": 27,
                    "channel_id": "UC1234567890abcdef",
                    "note": "AutoSub | V2 Nick: camila.carlson1",
                },
                8,
            ),
        )


if __name__ == "__main__":
    unittest.main()
