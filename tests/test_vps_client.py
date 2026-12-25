import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.vps_client import ConvitconVPSClient, merge_v2_nicknames_into_note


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
