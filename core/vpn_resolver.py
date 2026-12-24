"""Sticky ExpressVPN Location Resolver for ReviewVideo Pro V2.

Behavior:
- If a BKT account already has a chosen/pinned `vpn_location` (e.g. `USA - Miami`), ALWAYS reuse it.
- If `vpn_location` is empty ("auto"), resolve a matching ExpressVPN node from the account's `country`
  (preferring `USA - Miami` for `US`, optionally verifying against `expressvpnctl list`), and immediately
  SAVE/PIN it back into `accounts.vpn_location` in SQLite so all subsequent runs keep the exact same city!
"""

from __future__ import annotations

import os
import random
import subprocess
import time
from typing import Any

_LIVE_REGIONS_CACHE: list[str] = []
_LIVE_REGIONS_TS: float = 0.0


COUNTRY_DEFAULT_VPN: dict[str, str] = {
    "US": "usa-miami-2",
    "USA": "usa-miami-2",
    "UK": "uk-london",
    "GB": "uk-london",
    "DE": "germany-frankfurt-1",
    "FR": "france-paris-1",
    "ES": "spain-madrid",
    "IT": "italy-milan",
    "CA": "canada-toronto",
    "AU": "australia-sydney",
    "JP": "japan-tokyo",
    "KR": "south-korea-2",
    "SG": "singapore-jurong",
    "BR": "brazil",
    "MX": "mexico",
    "TH": "thailand",
    "ID": "indonesia",
    "VN": "vietnam",
}

COUNTRY_PREFIX_HINTS: dict[str, tuple[str, ...]] = {
    "US": ("usa-",),
    "USA": ("usa-",),
    "UK": ("uk-",),
    "GB": ("uk-",),
    "DE": ("germany-",),
    "FR": ("france-",),
    "ES": ("spain-",),
    "IT": ("italy-",),
    "CA": ("canada-",),
    "AU": ("australia-",),
    "JP": ("japan-",),
    "KR": ("south-korea", "korea"),
    "SG": ("singapore-",),
    "BR": ("brazil",),
    "MX": ("mexico",),
    "TH": ("thailand",),
    "ID": ("indonesia",),
    "NL": ("netherlands-",),
    "PL": ("poland",),
    "SE": ("sweden",),
    "CH": ("switzerland",),
    "PH": ("philippines",),
    "MY": ("malaysia",),
    "TW": ("taiwan",),
    "HK": ("hong-kong",),
    "VN": ("vietnam",),
}


def detect_expressvpn_cli() -> str:
    """Auto-locate `expressvpnctl.exe` on Windows (prioritizing modern v12+ CLI used by AutoTT)."""
    for cand in (
        r"C:\Program Files\ExpressVPN\expressvpnctl.exe",
        r"C:\Program Files (x86)\ExpressVPN\expressvpnctl.exe",
        r"C:\Program Files (x86)\ExpressVPN\services\ExpressVPN.CLI.exe",
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def normalize_vpn_slug(raw_node: str, expressvpn_cli: str = "") -> str:
    """Convert display names like 'USA - Miami' into exact ExpressVPN CLI slug (e.g. 'usa-miami-2')."""
    s = str(raw_node or "").strip()
    if not s:
        return ""
    slug_guess = "-".join(p for p in s.lower().replace("_", "-").replace(" ", "-").split("-") if p)
    live_regions = list_expressvpn_locations(expressvpn_cli)
    if live_regions:
        # 1. Exact match
        for r in live_regions:
            if r.lower() == slug_guess or r.lower() == s.lower():
                return r
        # 2. Prefix match (e.g. 'usa-miami' -> 'usa-miami-2')
        for r in live_regions:
            if r.lower().startswith(slug_guess):
                return r
        # 3. Substring match
        for r in live_regions:
            if slug_guess in r.lower():
                return r
    return slug_guess


def list_expressvpn_locations(expressvpn_cli: str = "", force_refresh: bool = False) -> list[str]:
    """Query live location slugs from `expressvpnctl.exe` (cached 60s so GUI dialogs open instantaneously)."""
    global _LIVE_REGIONS_CACHE, _LIVE_REGIONS_TS
    if not force_refresh and _LIVE_REGIONS_CACHE and (time.time() - _LIVE_REGIONS_TS < 60.0):
        return list(_LIVE_REGIONS_CACHE)
    cli = (expressvpn_cli or "").strip() or detect_expressvpn_cli()
    if not cli or not os.path.isfile(cli):
        return list(_LIVE_REGIONS_CACHE)
    try:
        proc = subprocess.run(
            [cli, "get", "regions"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip() and ln.strip().lower() != "smart"]
        if lines and proc.returncode == 0:
            _LIVE_REGIONS_CACHE = lines
            _LIVE_REGIONS_TS = time.time()
            return list(lines)
    except Exception:
        pass
    return list(_LIVE_REGIONS_CACHE)


def get_vpn_regions_for_country(country: str, expressvpn_cli: str = "", force_refresh: bool = False) -> list[str]:
    """Return ALL live ExpressVPN region slugs belonging to `country` (e.g. US -> all `usa-*` cities)."""
    cc = (country or "US").strip().upper()
    live_regions = list_expressvpn_locations(expressvpn_cli, force_refresh=force_refresh)
    if not live_regions:
        fb = COUNTRY_DEFAULT_VPN.get(cc, "")
        return [fb] if fb else []

    hints = COUNTRY_PREFIX_HINTS.get(cc) or (cc.lower(),)
    matched: list[str] = []
    for r in live_regions:
        rl = r.lower()
        if any(rl.startswith(h) or rl == h.rstrip("-") for h in hints):
            matched.append(r)
    if not matched:
        for r in live_regions:
            rl = r.lower()
            if any(h.rstrip("-") in rl for h in hints):
                matched.append(r)
    # Sort alphabetically for clean dropdown browsing
    return sorted(dict.fromkeys(matched), key=str.lower)


def pick_vpn_for_country(country: str, expressvpn_cli: str = "") -> str:
    """Randomly pick 1 live ExpressVPN CLI slug:
    - If `country` is empty -> random from ALL live regions.
    - If `country` is specified -> random from live regions inside that country.
    """
    cc = (country or "").strip().upper()
    if not cc:
        all_regs = list_expressvpn_locations(expressvpn_cli)
        if all_regs:
            return random.choice(all_regs)
        return "usa-miami-2"
    candidates = get_vpn_regions_for_country(cc, expressvpn_cli=expressvpn_cli)
    if candidates:
        return random.choice(candidates)
    return COUNTRY_DEFAULT_VPN.get(cc, "usa-miami-2")


def resolve_and_pin_vpn_for_account(db: Any, account_id: int, expressvpn_cli: str = "") -> str:
    """Return account's pinned ExpressVPN CLI slug; if empty, random once (by country or global) and pin permanently."""
    acc = db.get_account(int(account_id))
    if not acc:
        return "usa-miami-2"
    cur = str(acc.get("vpn_location") or "").strip()
    if cur.lower() in ("none", "off", "không dùng vpn"):
        return ""
    if cur and not cur.startswith(("🤖", "—")):
        norm_slug = normalize_vpn_slug(cur, expressvpn_cli=expressvpn_cli)
        if norm_slug and norm_slug != cur:
            db.pin_account_vpn(int(account_id), norm_slug)
        return norm_slug or cur
    chosen = pick_vpn_for_country(str(acc.get("country") or ""), expressvpn_cli=expressvpn_cli)
    db.pin_account_vpn(int(account_id), chosen)
    return chosen
