"""Fast, cached YouTube & TikTok channel avatar + channel name fetcher for QueueRowCard."""

from __future__ import annotations

import hashlib
import html as html_mod
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from core.config_manager import DATA_DIR

AVATAR_CACHE_DIR = DATA_DIR / "channel_avatars"

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def normalize_youtube_channel_input(raw_url_or_id: str) -> dict[str, str]:
    """Chuẩn hóa mọi đầu vào YouTube (link kênh/@handle/videos, UC..., hoặc link video lẻ) giống AutoTT."""
    s = str(raw_url_or_id or "").strip()
    if not s:
        return {"channel_url": "", "channel_id": "", "handle": "", "video_id_hint": ""}

    if re.fullmatch(r"UC[A-Za-z0-9_-]{20,28}", s):
        return {
            "channel_url": f"https://www.youtube.com/channel/{s}",
            "channel_id": s,
            "handle": "",
            "video_id_hint": "",
        }
    if s.startswith("@") and " " not in s and "/" not in s:
        return {
            "channel_url": f"https://www.youtube.com/{s}",
            "channel_id": "",
            "handle": s,
            "video_id_hint": "",
        }

    if not s.startswith(("http://", "https://")) and ("youtube.com" in s.lower() or "youtu.be" in s.lower()):
        s = "https://" + s.lstrip("/")

    m_watch = re.search(r"(?:v=|youtu\.be/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})", s)
    if m_watch and "/channel/" not in s and "/@" not in s:
        vid = m_watch.group(1)
        return {
            "channel_url": f"https://www.youtube.com/watch?v={vid}",
            "channel_id": "",
            "handle": "",
            "video_id_hint": vid,
        }

    m_uc = re.search(r"youtube\.com/channel/(UC[A-Za-z0-9_-]{20,28})", s)
    if m_uc:
        uc = m_uc.group(1)
        return {
            "channel_url": f"https://www.youtube.com/channel/{uc}",
            "channel_id": uc,
            "handle": "",
            "video_id_hint": "",
        }

    m_handle = re.search(r"youtube\.com/(@[^/?#\s]+)", s)
    if m_handle:
        hd = m_handle.group(1)
        return {
            "channel_url": f"https://www.youtube.com/{hd}",
            "channel_id": "",
            "handle": hd,
            "video_id_hint": "",
        }

    return {"channel_url": s, "channel_id": "", "handle": "", "video_id_hint": ""}


def detect_source_platform(source_url: str) -> str:
    raw = (source_url or "").strip()
    low = raw.lower()
    if raw.startswith("@") or re.fullmatch(r"UC[A-Za-z0-9_-]{20,28}", raw):
        return "youtube"
    if "youtube.com" in low or "youtu.be" in low:
        return "youtube"
    if "tiktok.com" in low:
        return "tiktok"
    if not low.startswith(("http://", "https://")):
        return "local"
    return "web"


def _http_get_bytes(url: str, timeout: float = 7.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _UA,
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": "CONSENT=YES+cb",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_text(url: str, timeout: float = 7.0) -> str:
    raw = _http_get_bytes(url, timeout=timeout)
    return raw.decode("utf-8", errors="replace")


def _extract_og_image(html_text: str) -> str:
    for pat in (
        r'<meta\s+property=["\']og:image["\']\s+content=["\']([^"\']+)["\']',
        r'<meta\s+content=["\']([^"\']+)["\']\s+property=["\']og:image["\']',
    ):
        m = re.search(pat, html_text, re.IGNORECASE)
        if m:
            u = m.group(1).replace("&amp;", "&").strip()
            if u.startswith(("http://", "https://")):
                return u
    return ""


def _cache_key_path(prefix: str, key: str) -> Path:
    AVATAR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return AVATAR_CACHE_DIR / f"{prefix}_{h}.jpg"


def _download_avatar_file(img_url: str, dst: Path, referer: str = "") -> str:
    if not img_url or not img_url.startswith(("http://", "https://")):
        return ""
    if dst.is_file() and dst.stat().st_size > 200:
        return str(dst)
    try:
        headers = {
            "User-Agent": _UA,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if referer:
            headers["Referer"] = referer
        data = b""
        try:
            from curl_cffi import requests as cffi_req
            resp = cffi_req.get(img_url, headers=headers, impersonate="chrome", timeout=8)
            if resp.status_code == 200 and resp.content:
                data = bytes(resp.content)
        except Exception:
            pass
        if len(data) < 200:
            req = urllib.request.Request(img_url, headers=headers)
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = resp.read()
        if len(data) < 200:
            return ""
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return str(dst)
    except Exception:
        return ""


def normalize_tiktok_handle(raw: str) -> str:
    """Extract clean TikTok username (without `@`) from handle, username, or full TikTok profile/video URL."""
    s = str(raw or "").strip()
    if not s:
        return ""
    m = re.search(r"tiktok\.com/@([A-Za-z0-9_.-]+)", s, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip("/")
    if s.startswith("@"):
        s = s[1:].strip()
    # Strip trailing path/query if pasted
    s = s.split("?")[0].split("#")[0].strip().strip("/")
    if re.fullmatch(r"[A-Za-z0-9_.-]{2,40}", s):
        return s
    return ""


def fetch_tiktok_profile_info(username_or_url: str) -> dict[str, str]:
    """Fetch TikTok profile `handle`, `channel_name` (nickname), `channel_url`, and cached `avatar_path` (0% GPM/VPN)."""
    username = normalize_tiktok_handle(username_or_url)
    canon_url = f"https://www.tiktok.com/@{username}" if username else str(username_or_url or "").strip()
    out = {
        "platform": "tiktok",
        "channel_name": "",
        "handle": f"@{username}" if username else "",
        "channel_id": "",
        "channel_url": canon_url,
        "avatar_path": "",
    }
    if not username:
        return out

    dst = _cache_key_path("tt", f"https://www.tiktok.com/@{username.lower()}")
    if dst.is_file() and dst.stat().st_size > 200:
        out["avatar_path"] = str(dst)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/",
    }

    def _get_text_impersonated(u: str, timeout: int = 10) -> str:
        try:
            from curl_cffi import requests as cffi_req
            r = cffi_req.get(u, headers=headers, impersonate="chrome", timeout=timeout)
            if r.status_code == 200 and r.text:
                return r.text
        except Exception:
            pass
        req = urllib.request.Request(u, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    img_url = ""
    # 1. AutoTT primary path: TikTok Embed (`__FRONTITY_CONNECT_STATE__`) — works without cookies from any IP!
    try:
        emb_html = _get_text_impersonated(f"https://www.tiktok.com/embed/@{username}", timeout=10)
        m_json = re.search(r'<script[^>]+id=["\']__FRONTITY_CONNECT_STATE__["\'][^>]*>(.*?)</script>', emb_html, re.DOTALL)
        if m_json:
            data = json.loads(m_json.group(1))
            src_data = data.get("source", {}).get("data", {})
            for val in src_data.values():
                if isinstance(val, dict) and isinstance(val.get("userInfo"), dict):
                    uinfo = val["userInfo"]
                    uid = str(uinfo.get("uniqueId") or username).strip()
                    nick = str(uinfo.get("nickname") or "").strip()
                    out["handle"] = f"@{uid}"
                    out["channel_url"] = f"https://www.tiktok.com/@{uid}"
                    if nick:
                        out["channel_name"] = nick
                    img_url = str(
                        uinfo.get("avatarMediumUrl")
                        or uinfo.get("avatarLargerUrl")
                        or uinfo.get("avatarThumbUrl")
                        or uinfo.get("avatarMedium")
                        or uinfo.get("avatarThumb")
                        or uinfo.get("avatarLarger")
                        or uinfo.get("avatar")
                        or ""
                    ).strip()
                    if img_url:
                        break
    except Exception:
        pass

    # 2. Fallback: oEmbed for display nickname + SSR profile page for avatar URL
    if not out["channel_name"]:
        try:
            oe_txt = _get_text_impersonated(
                "https://www.tiktok.com/oembed?url=" + urllib.parse.quote(canon_url, safe=""),
                timeout=7,
            )
            oe = json.loads(oe_txt)
            out["channel_name"] = str(oe.get("author_name") or "").strip()
        except Exception:
            pass

    if not img_url and not out["avatar_path"]:
        try:
            page_html = _get_text_impersonated(canon_url, timeout=8)
            for pat in (
                r'"avatarMedium"\s*:\s*"([^"]+)"',
                r'"avatarThumb"\s*:\s*"([^"]+)"',
                r'"avatarLarger"\s*:\s*"([^"]+)"',
            ):
                m = re.search(pat, page_html)
                if m:
                    cand = m.group(1).replace("\\u002F", "/").replace("\\/", "/").strip()
                    if cand.startswith(("http://", "https://")):
                        img_url = cand
                        break
            if not img_url:
                img_url = _extract_og_image(page_html)
        except Exception:
            pass

    if img_url and not out["avatar_path"]:
        out["avatar_path"] = _download_avatar_file(img_url, dst, referer="https://www.tiktok.com/")
    if not out["channel_name"]:
        out["channel_name"] = username
    return out


def fetch_channel_info_and_avatar(source_url: str) -> dict[str, str]:
    """Resolve `platform`, `channel_name`, `handle`, `channel_id`, `channel_url`, and local cached `avatar_path`."""
    url = (source_url or "").strip()
    platform = detect_source_platform(url)
    result = {
        "platform": platform,
        "channel_name": "",
        "handle": "",
        "channel_id": "",
        "channel_url": url,
        "avatar_path": "",
    }
    if platform not in ("youtube", "tiktok"):
        return result

    try:
        if platform == "youtube":
            norm = normalize_youtube_channel_input(url)
            target_url = norm["channel_url"] or url
            author_name = ""

            # 1. Nếu là link video lẻ (/watch?v=, youtu.be/, /shorts/) → gọi oEmbed dò ngược về trang kênh
            if norm.get("video_id_hint"):
                try:
                    oembed_url = (
                        "https://www.youtube.com/oembed?url="
                        + urllib.parse.quote(target_url, safe="")
                        + "&format=json"
                    )
                    oe = json.loads(_http_get_text(oembed_url, timeout=6.0))
                    author_name = str(oe.get("author_name") or "").strip()
                    author_url = str(oe.get("author_url") or "").strip()
                    if author_url:
                        target_url = author_url
                        norm = normalize_youtube_channel_input(author_url)
                except Exception:
                    pass

            # 2. Đọc trực tiếp trang kênh YouTube (~0.3s) để lấy og:title, og:image, externalId, @handle
            ch_id = norm.get("channel_id", "")
            handle = norm.get("handle", "")
            img_url = ""
            if target_url and not norm.get("video_id_hint"):
                try:
                    ch_html = _http_get_text(target_url, timeout=7.5)
                    m_title = (
                        re.search(r'property=["\']og:title["\']\s+content=["\']([^"\']+)["\']', ch_html, re.IGNORECASE)
                        or re.search(r'content=["\']([^"\']+)["\']\s+property=["\']og:title["\']', ch_html, re.IGNORECASE)
                    )
                    if m_title:
                        t = html_mod.unescape(m_title.group(1)).strip()
                        if t and t.lower() != "youtube":
                            author_name = t
                    m_uc = (
                        re.search(r'channel_id=(UC[A-Za-z0-9_-]{20,28})', ch_html)
                        or re.search(r'"externalId":"(UC[A-Za-z0-9_-]{20,28})"', ch_html)
                        or re.search(r'youtube\.com/channel/(UC[A-Za-z0-9_-]{20,28})', ch_html)
                    )
                    if m_uc and not ch_id:
                        ch_id = m_uc.group(1)
                    m_hd = re.search(r'youtube\.com/(@[A-Za-z0-9_.-]+)', ch_html)
                    if m_hd and not handle:
                        handle = m_hd.group(1)
                    img_url = _extract_og_image(ch_html)
                    if not img_url:
                        m_av = re.search(r'"avatar":\{"thumbnails":\[\{"url":"(https://yt3\.[^"]+)"', ch_html)
                        if m_av:
                            img_url = m_av.group(1)
                    if img_url:
                        img_url = re.sub(r"=s\d+(-c[^\"\s]*)?$", "=s176-c-k-c0x00ffffff-no-rj", img_url)
                except Exception:
                    pass

            canon_url = f"https://www.youtube.com/{handle}" if handle else (f"https://www.youtube.com/channel/{ch_id}" if ch_id else target_url)
            if not author_name and handle:
                author_name = handle.lstrip("@")
            result["channel_name"] = author_name
            result["handle"] = handle
            result["channel_id"] = ch_id
            result["channel_url"] = canon_url

            cache_id = (canon_url or target_url or url).lower()
            dst = _cache_key_path("yt", cache_id)
            if dst.is_file() and dst.stat().st_size > 200:
                result["avatar_path"] = str(dst)
                return result
            if img_url:
                result["avatar_path"] = _download_avatar_file(img_url, dst)
            return result

        if platform == "tiktok":
            return fetch_tiktok_profile_info(url)
    except Exception:
        pass
    return result
