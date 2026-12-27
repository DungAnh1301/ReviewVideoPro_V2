import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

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


class VPSClientNoteTests(unittest.TestCase):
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
