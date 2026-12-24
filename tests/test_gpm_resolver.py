# -*- coding: utf-8 -*-
"""Regression tests for GPM profile ID resolution across >500 profiles."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import v2_auto_uploader as up  # noqa: E402


class _Resp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


class TestGpmResolver(unittest.TestCase):
    def test_search_finds_profile_beyond_first_500(self):
        calls = []

        def fake_get(url, params=None, timeout=None):
            calls.append((url, dict(params or {})))
            if url.endswith("/profiles") and (params or {}).get("search") == "bkt-luna.rae811":
                return _Resp(payload={
                    "success": True,
                    "data": [{"id": "40ad4299-9219-4f53-af17-2966d3d7ec99", "name": "BKT-luna.rae811"}],
                    "pagination": {"total": 1, "page": 1, "page_size": 100, "total_page": 1},
                })
            return _Resp(payload={"success": True, "data": []})

        with mock.patch.object(up.requests, "get", side_effect=fake_get):
            pid = up.resolve_gpm_profile_id("http://127.0.0.1:13600", "BKT-luna.rae811", account_name="luna.rae811")
        self.assertEqual(pid, "40ad4299-9219-4f53-af17-2966d3d7ec99")
        self.assertTrue(any((p or {}).get("search") == "bkt-luna.rae811" for _, p in calls))

    def test_fallback_paginates_to_later_pages(self):
        def fake_get(url, params=None, timeout=None):
            params = params or {}
            if url.endswith("/profiles"):
                if params.get("search"):
                    return _Resp(payload={"success": True, "data": []})
                page = int(params.get("page") or 1)
                if page == 1:
                    return _Resp(payload={
                        "success": True,
                        "data": [{"id": "id-page-1", "name": "Other Profile"}],
                        "pagination": {"total": 2, "page": 1, "page_size": 500, "total_page": 2},
                    })
                return _Resp(payload={
                    "success": True,
                    "data": [{"id": "id-page-2", "name": "BKT-luna.rae811"}],
                    "pagination": {"total": 2, "page": 2, "page_size": 500, "total_page": 2},
                })
            return _Resp(status=404, payload={"success": False})

        with mock.patch.object(up.requests, "get", side_effect=fake_get):
            pid = up.resolve_gpm_profile_id("http://127.0.0.1:13600", "BKT-luna.rae811")
        self.assertEqual(pid, "id-page-2")

    def test_existing_uuid_still_resolves_directly(self):
        uuid = "40ad4299-9219-4f53-af17-2966d3d7ec99"

        def fake_get(url, params=None, timeout=None):
            if url.endswith(f"/profiles/{uuid}"):
                return _Resp(payload={"success": True, "data": {"id": uuid}})
            return _Resp(status=404, payload={"success": False})

        with mock.patch.object(up.requests, "get", side_effect=fake_get):
            pid = up.resolve_gpm_profile_id("http://127.0.0.1:13600", uuid)
        self.assertEqual(pid, uuid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
