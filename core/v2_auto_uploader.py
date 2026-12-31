"""ReviewVideo Pro V2 — Sticky ExpressVPN + GPM Login + TikTok Studio Same-Day Auto-Uploader.

Isolated cleanly inside `E:\\ReviewVideoPro_V2` (zero dependency on `E:\\AutoTT` runtime state):
1. Resolves & permanently pins ExpressVPN node per BKT account (`USA - Miami` prioritized for US).
2. Launches GPM Login profile via local GPM v3 API (`127.0.0.1:19995/api/v3`) and always closes cleanly.
3. Uploads rendered MP4 parts sequentially to TikTok Studio (same-day publish only, no multi-day schedule).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests

from core import cancel_manager, post_status
from core.vpn_resolver import detect_expressvpn_cli, resolve_and_pin_vpn_for_account
from core.bkt_db import BKTDatabase, DEFAULT_PART_DELAY_SEC

logger = logging.getLogger("V2AutoUploader")

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_HOST_REAL_IP: str = ""
# Renew this inactivity window whenever the observed upload progress changes.
UPLOAD_STALL_TIMEOUT_SEC = 60
UPLOAD_MAX_ATTEMPTS = 3


class UploadStalledError(RuntimeError):
    """A file transfer stalled before Post was clicked, so the file can be retried."""


_CAPTION_EDITOR_SELECTORS = (
    '[data-e2e="caption-editor"][contenteditable="true"], '
    '[data-e2e*="caption"] [contenteditable="true"], '
    '.public-DraftEditor-content[contenteditable="true"], '
    '[contenteditable="true"][data-placeholder*="description" i], '
    'textarea[name="caption"], textarea[name="description"]',
    '[contenteditable="true"][role="textbox"]',
    '[contenteditable="true"]',
)

_CAPTION_PASTE_SCRIPT = r"""
    var editor = arguments[0], text = arguments[1];
    editor.focus();
    var data = new DataTransfer();
    data.setData('text/plain', text);
    var event = new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true});
    // Rich-text editors handle paste through their own state, including non-BMP Unicode.
    if (!editor.dispatchEvent(event)) return true;
    return document.execCommand('insertText', false, text);
"""


def _normalize_caption(text: str) -> str:
    text = unicodedata.normalize('NFC', text or '').replace('\u200b', '').replace('\ufeff', '')
    return re.sub(r'\s+', ' ', text).strip()


def _find_caption_editor(driver):
    from selenium.webdriver.common.by import By

    for selector in _CAPTION_EDITOR_SELECTORS:
        boxes = [box for box in driver.find_elements(By.CSS_SELECTOR, selector)
                 if box.is_displayed() and box.is_enabled()]
        if len(boxes) == 1:
            return boxes[0]
        if len(boxes) > 1:
            # Do not replace an unrelated editor when the caption is ambiguous.
            return None
    return None


def _read_caption_editor(editor) -> str:
    if editor.tag_name.lower() in ('textarea', 'input'):
        return editor.get_attribute('value') or ''
    return editor.get_attribute('innerText') or editor.text or ''


def _ensure_tiktok_caption(driver, part_cap: str, idx: int, total: int,
                           log_cb=None, abort_ev=None) -> tuple[bool, str]:
    """Set the complete caption and read it back after the rich-text editor settles."""
    from selenium.webdriver.common.keys import Keys

    expected = str(part_cap or '').strip()
    if not _normalize_caption(expected):
        return False, f'Part {idx}/{total} thiếu caption đã chuẩn bị. Chưa bấm Đăng.'
    deadline = time.monotonic() + 15.0
    writes = 0
    last_error = 'Không tìm thấy duy nhất một ô caption hiển thị.'
    while time.monotonic() < deadline:
        if abort_ev is not None and abort_ev.is_set():
            return False, 'Đã dừng theo yêu cầu.'
        cancel_manager.check_cancelled()
        try:
            editor = _find_caption_editor(driver)
            if editor is None:
                time.sleep(0.25)
                continue
            if _normalize_caption(_read_caption_editor(editor)) == _normalize_caption(expected):
                # Reacquire after a render and require a second matching read.
                time.sleep(0.4)
                editor = _find_caption_editor(driver)
                if editor is not None and _normalize_caption(_read_caption_editor(editor)) == _normalize_caption(expected):
                    return True, 'OK'
                last_error = 'Caption bị trang thay đổi sau khi nhập.'
                continue
            if writes >= 3:
                break
            writes += 1
            _emit(log_cb, f'📝 [TikTok Studio] Part {idx}/{total}: Điền đầy đủ title + tag (lần {writes}/3).')
            editor.click()
            editor.send_keys(Keys.CONTROL, 'a')
            editor.send_keys(Keys.BACKSPACE)
            if writes == 2:
                if not driver.execute_script(_CAPTION_PASTE_SCRIPT, editor, expected):
                    raise RuntimeError('Trình soạn thảo không nhận thao tác dán caption.')
            else:
                editor.send_keys(expected)
            # Commit the last hashtag token and close the suggestions before readback.
            editor.send_keys(Keys.ESCAPE)
            editor.send_keys(Keys.TAB)
            last_error = 'Nội dung đọc lại chưa khớp đầy đủ title + tag.'
            time.sleep(0.4)
        except InterruptedError:
            raise
        except Exception as exc:
            last_error = f'{type(exc).__name__}: {str(exc)[:180]}'
            time.sleep(0.25)
    message = f'Part {idx}/{total} chưa xác nhận được title + tag. {last_error} Chưa bấm Đăng, giữ MP4 để đăng tiếp.'
    _emit(log_cb, f'❌ [TikTok Studio] {message}')
    return False, message


_UPLOAD_PROGRESS_SCRIPT = r"""
    try {
        var uploadedOk = document.querySelector('.info-status.success, .info-progress.success');
        var statusBody = document.body ? (document.body.innerText || '') : '';
        var hasUploadedBadge = !!(uploadedOk || /Uploaded\s*\([\d.]+\s*(MB|KB|GB)\)/i.test(statusBody));
        var nodes = Array.from(document.querySelectorAll(
            '.info-progress, .upload-progress-info, .progress-text, .progress-bar, [role="progressbar"], progress'
        )).filter(function(el) {
            var r = el.getBoundingClientRect();
            return r.width > 0 && r.height > 0;
        });
        var texts = nodes.map(function(el) {
            return (el.innerText || el.getAttribute('aria-valuetext') || '').trim();
        }).filter(Boolean);
        var progressText = texts.join(' · ');
        var amountPattern = /([\d]+(?:[.,]\d+)?)\s*(KB|MB|GB|B)\s*\/\s*([\d]+(?:[.,]\d+)?)\s*(KB|MB|GB|B)/i;
        if (!amountPattern.test(progressText)) {
            for (var leaf of document.querySelectorAll('span, div, p')) {
                var leafText = (leaf.innerText || '').trim();
                if (leaf.children.length === 0 && amountPattern.test(leafText)) {
                    var rect = leaf.getBoundingClientRect();
                    if (rect.width > 0 && rect.height > 0) {
                        progressText += (progressText ? ' · ' : '') + leafText;
                        break;
                    }
                }
            }
        }
        var amount = progressText.match(amountPattern);
        var units = {B: 1 / 1048576, KB: 1 / 1024, MB: 1, GB: 1024};
        var currentMB = amount ? Number(amount[1].replace(',', '.')) * units[amount[2].toUpperCase()] : null;
        var totalMB = amount ? Number(amount[3].replace(',', '.')) * units[amount[4].toUpperCase()] : null;
        var percentage = progressText.match(/(\d+(?:[.,]\d+)?)\s*%/);
        var progress = percentage ? Number(percentage[1].replace(',', '.')) : null;
        if (progress === null) {
            for (var el of nodes) {
                var raw = el.getAttribute('aria-valuenow');
                var maxRaw = el.getAttribute('aria-valuemax');
                if (raw === null && el.tagName.toLowerCase() === 'progress') {
                    raw = el.value;
                    maxRaw = el.max;
                }
                var value = raw === null ? NaN : Number(raw);
                var max = maxRaw === null ? 100 : Number(maxRaw);
                var min = Number(el.getAttribute('aria-valuemin') || 0);
                if (Number.isFinite(value) && Number.isFinite(max) && max > min) {
                    progress = 100 * (value - min) / (max - min);
                    break;
                }
            }
        }
        var hasActiveBar = nodes.some(function(el) {
            return el.matches('.info-progress, .progress-bar, [role="progressbar"], progress') &&
                   !el.classList.contains('success');
        });
        var isRunning = currentMB !== null && totalMB > 0 ? currentMB < totalMB :
                        (progress !== null ? progress < 100 : hasActiveBar);
        return {isSuccess: hasUploadedBadge, isRunningPercent: !hasUploadedBadge && isRunning,
                text: progressText, progress: progress, percent: progress,
                currentMB: currentMB, totalMB: totalMB};
    } catch (e) {
        return {isSuccess: false, isRunningPercent: false, text: '', progress: null};
    }
"""

_UPLOAD_PAGE_STATE_SCRIPT = r"""
    var btn = document.querySelector('button[data-e2e="post_video_button"]');
    var fail = document.querySelector('.info-status.fail');
    var fileInput = document.querySelector("input[type='file']");
    var hasActiveProg = !!document.querySelector('.info-progress:not(.success), .progress-bar:not(.success)');
    var isUploaded = !hasActiveProg && !!document.querySelector('.info-status.success, .info-progress.success');
    if (fail) return "FAIL";
    if (isUploaded) return "UPLOADED";
    if (btn && btn.getAttribute('data-disabled') !== 'true' && btn.getAttribute('aria-disabled') !== 'true' && !btn.disabled) return "GO";
    if (fileInput && !btn && !document.querySelector('[contenteditable="true"]')) return "VIDEO_MISSING";
    return false;
"""


def _capture_host_real_ip_if_unconnected(cli: str) -> str:
    global _HOST_REAL_IP
    if _HOST_REAL_IP:
        return _HOST_REAL_IP
    st = _expressvpn_status(cli).lower() if (cli and os.path.isfile(cli)) else ""
    is_conn = ("connected" in st) and ("disconnected" not in st) and ("not connected" not in st)
    if not is_conn:
        ip, _cc = _check_public_ip_and_country()
        if ip:
            _HOST_REAL_IP = ip
    return _HOST_REAL_IP


def _emit(log_cb: Callable[[str], None] | None, msg: str) -> None:
    if callable(log_cb):
        try:
            log_cb(msg)
            return
        except Exception:
            pass
    logger.info(msg)


def _normalize_gpm_api(url: str) -> str:
    u = str(url or "http://127.0.0.1:13600").strip().rstrip("/")
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    if not u.endswith("/api/v3"):
        u = u + "/api/v3"
    return u


def _expressvpn_status(cli: str) -> str:
    for args in ([cli, "get", "connectionstate"], [cli, "status"]):
        try:
            res = subprocess.run(
                args,
                capture_output=True, text=True, encoding="utf-8", errors="ignore",
                creationflags=CREATE_NO_WINDOW, timeout=8,
            )
            out = (res.stdout or res.stderr or "").strip()
            if out:
                return out
        except Exception:
            continue
    return ""


def clean_expressvpn_network_profiles(log_cb: Callable[[str], None] | None = None) -> int:
    """Xóa cấu hình mạng ảo ExpressVPN trong Windows Registry (NetworkList\\Profiles & Signatures\\Unmanaged) giống AutoTT."""
    if os.name != "nt":
        return 0
    try:
        import winreg

        access_rw = winreg.KEY_READ | winreg.KEY_WRITE | winreg.KEY_WOW64_64KEY
        access_r = winreg.KEY_READ | winreg.KEY_WOW64_64KEY
        deleted_profiles = 0

        # 1. Xóa trong NetworkList\Profiles
        prof_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\NetworkList\Profiles"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, prof_path, 0, access_rw) as pk:
            n_sub = winreg.QueryInfoKey(pk)[0]
            sub_names = [winreg.EnumKey(pk, i) for i in range(n_sub)]
            for sname in sub_names:
                is_evpn = False
                try:
                    with winreg.OpenKey(pk, sname, 0, access_r) as sk:
                        pname = ""
                        pdesc = ""
                        try:
                            pname = str(winreg.QueryValueEx(sk, "ProfileName")[0] or "")
                        except OSError:
                            pass
                        try:
                            pdesc = str(winreg.QueryValueEx(sk, "Description")[0] or "")
                        except OSError:
                            pass
                        if pname.startswith("ExpressVPN") or pdesc.startswith("ExpressVPN"):
                            is_evpn = True
                except OSError:
                    pass
                if is_evpn:
                    try:
                        winreg.DeleteKeyEx(pk, sname, winreg.KEY_WOW64_64KEY, 0)
                        deleted_profiles += 1
                    except OSError:
                        pass

        # 2. Xóa chữ ký mạng tương ứng trong NetworkList\Signatures\Unmanaged
        sig_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\NetworkList\Signatures\Unmanaged"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, sig_path, 0, access_rw) as uk:
            n_sig = winreg.QueryInfoKey(uk)[0]
            sig_names = [winreg.EnumKey(uk, i) for i in range(n_sig)]
            for sname in sig_names:
                is_evpn_sig = False
                try:
                    with winreg.OpenKey(uk, sname, 0, access_r) as sk:
                        fnet = ""
                        sdesc = ""
                        try:
                            fnet = str(winreg.QueryValueEx(sk, "FirstNetwork")[0] or "")
                        except OSError:
                            pass
                        try:
                            sdesc = str(winreg.QueryValueEx(sk, "Description")[0] or "")
                        except OSError:
                            pass
                        if fnet.startswith("ExpressVPN") or sdesc.startswith("ExpressVPN"):
                            is_evpn_sig = True
                except OSError:
                    pass
                if is_evpn_sig:
                    try:
                        winreg.DeleteKeyEx(uk, sname, winreg.KEY_WOW64_64KEY, 0)
                    except OSError:
                        pass

        if deleted_profiles > 0:
            _emit(log_cb, f"🧹 [NLA CLEAN] Đã xóa {deleted_profiles} cấu hình mạng ảo ExpressVPN trong Windows Registry!")
        return deleted_profiles
    except PermissionError:
        _emit(log_cb, "ℹ️ [NLA CLEAN] Cần quyền Admin (hoặc quyền NetworkList giống AutoTT) để xóa Registry mạng ảo ExpressVPN.")
        return 0
    except Exception:
        return 0


def _wait_for_host_network(max_wait: float = 6.0) -> None:
    """Chờ định tuyến mạng gốc ổn định lại sau khi tắt VPN để YouTube/AI không bị NameResolutionError."""
    deadline = time.time() + max_wait
    while time.time() < deadline:
        if _check_public_ip():
            return
        time.sleep(0.5)


def disconnect_expressvpn_and_clean(
    expressvpn_cli: str = "",
    log_cb: Callable[[str], None] | None = None,
) -> bool:
    """Tắt ExpressVPN sau khi đóng Chrome + xóa cấu hình mạng ảo Registry + flush DNS giống hệt AutoTT."""
    cli = (expressvpn_cli or "").strip() or detect_expressvpn_cli()
    if not cli or not os.path.isfile(cli):
        return True
    try:
        _emit(log_cb, "🔌 [ExpressVPN] Đang ngắt kết nối VPN sau khi đóng Chrome...")
        subprocess.run([cli, "disconnect"], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=12)

        is_disconnected = False
        for _ in range(10):
            st = _expressvpn_status(cli).lower()
            if "not connected" in st or "disconnected" in st or "unable to connect" in st or not st:
                is_disconnected = True
                break
            time.sleep(0.35)

        if not is_disconnected:
            _emit(log_cb, "⚠️ [ExpressVPN] VPN vẫn đang ngắt, gửi thêm lệnh disconnect cưỡng chế...")
            subprocess.run([cli, "disconnect"], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=8)
            time.sleep(1.0)
        else:
            _emit(log_cb, "✅ [ExpressVPN] Xác nhận đã ngắt kết nối VPN hoàn toàn.")

        # Xóa sạch cấu hình mạng ảo ExpressVPN trong Windows Registry (chống treo NlaSvc 90s)
        clean_expressvpn_network_profiles(log_cb=log_cb)

        # Xóa bộ nhớ đệm DNS cũ của VPN
        if os.name == "nt":
            try:
                subprocess.run(["ipconfig", "/flushdns"], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=6)
                _emit(log_cb, "🧹 [DNS CLEAN] Đã flush DNS mạng gốc sạch sẽ.")
            except Exception:
                pass

        # Chờ mạng gốc khôi phục hẳn trước khi chuyển sang bài tiếp theo
        _wait_for_host_network(max_wait=6.0)
        return True
    except Exception as exc:
        _emit(log_cb, f"⚠️ [ExpressVPN] Lỗi khi ngắt VPN / dọn mạng: {exc}")
        return False


def verify_chrome_vpn_ip(
    driver,
    country_code: str = "US",
    log_cb: Callable[[str], None] | None = None,
) -> bool:
    """IP GUARD chuẩn 100% AutoTT (vpn_engine.py:2840-2926): mở tab sạch kiểm tra IP VPN bên trong Chrome GPM."""
    cc = str(country_code or "US").strip().upper()
    if cc == "VN":
        _emit(log_cb, "ℹ️ [IP GUARD] Nick thuộc VN — bỏ qua kiểm tra VPN nước ngoài.")
        return True

    _emit(log_cb, "🛡️ [IP GUARD] Đang kiểm tra IP VPN thực tế bên trong Chrome GPM trước khi vào TikTok...")
    orig_handle = None
    temp_handle = None
    try:
        try:
            orig_handle = driver.current_window_handle
        except Exception:
            orig_handle = None

        need_new_tab = False
        try:
            cur_url = (driver.current_url or "").lower()
            if cur_url.startswith("chrome-extension://") or cur_url.startswith("chrome://"):
                need_new_tab = True
        except Exception:
            need_new_tab = True

        if need_new_tab:
            try:
                driver.switch_to.new_window("tab")
                temp_handle = driver.current_window_handle
            except Exception:
                try:
                    driver.execute_script("window.open('about:blank', '_blank');")
                    temp_handle = driver.window_handles[-1]
                    driver.switch_to.window(temp_handle)
                except Exception:
                    pass

        try:
            driver.set_page_load_timeout(15)
        except Exception:
            pass

        ip_val = ""
        country_val = ""
        endpoints = (
            ("https://ipinfo.io/json", "ip", "country"),
            ("http://ip-api.com/json", "query", "countryCode"),
            ("https://api.ipify.org?format=json", "ip", ""),
        )
        for attempt in range(3):
            if attempt > 0:
                time.sleep(2.0)
            for url, ip_key, cc_key in endpoints:
                try:
                    driver.get(url)
                    time.sleep(0.5)
                    raw = driver.execute_script("return document.body ? document.body.innerText.trim() : '';") or ""
                    if "{" in raw and "}" in raw:
                        raw = raw[raw.find("{") : raw.rfind("}") + 1]
                        data = json.loads(raw)
                        cand_ip = str(data.get(ip_key) or "").strip()
                        cand_cc = str(data.get(cc_key) or "").strip().upper() if cc_key else ""
                        if cand_ip:
                            ip_val, country_val = cand_ip, cand_cc
                            break
                except Exception:
                    continue
            if ip_val:
                break

        if not ip_val:
            _emit(log_cb, "🚨 [IP GUARD CHẶN ĐỨNG] Không đọc được IP VPN bên trong Chrome GPM — hủy vào TikTok để bảo vệ nick!")
            try:
                driver.get("about:blank")
            except Exception:
                pass
            return False

        if country_val == "VN" or (_HOST_REAL_IP and ip_val == _HOST_REAL_IP):
            _emit(log_cb, f"🚨 [IP GUARD CHẶN ĐỨNG] Chrome GPM đang lộ IP Việt Nam ({ip_val}, {country_val or 'VN'}) — hủy vào TikTok!")
            try:
                driver.get("about:blank")
            except Exception:
                pass
            return False

        _emit(log_cb, f"🛡️ [IP GUARD OK] Chrome GPM xác thực IP VPN: {ip_val} ({country_val or 'FOREIGN'}) — An toàn vào TikTok Studio!")
        return True
    except Exception as exc:
        _emit(log_cb, f"🚨 [IP GUARD CHẶN ĐỨNG] Lỗi kiểm tra IP Chrome GPM ({str(exc).splitlines()[0]}) — hủy vào TikTok!")
        return False
    finally:
        if temp_handle:
            try:
                driver.close()
                if orig_handle and orig_handle in driver.window_handles:
                    driver.switch_to.window(orig_handle)
                elif driver.window_handles:
                    driver.switch_to.window(driver.window_handles[-1])
            except Exception:
                pass


def _check_public_ip_and_country() -> tuple[str, str]:
    for url, ip_k, cc_k in (
        ("https://ipinfo.io/json", "ip", "country"),
        ("http://ip-api.com/json", "query", "countryCode"),
    ):
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200 and r.text.strip().startswith("{"):
                d = r.json() or {}
                ip = str(d.get(ip_k) or "").strip()
                cc = str(d.get(cc_k) or "").strip().upper()
                if ip:
                    return ip, cc
        except Exception:
            continue
    return _check_public_ip(), ""


def _check_public_ip() -> str:
    for url in ("https://api.ipify.org", "https://ifconfig.me/ip"):
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200 and r.text.strip():
                return r.text.strip()
        except Exception:
            continue
    return ""


def _expressvpn_region(cli: str) -> str:
    try:
        res = subprocess.run(
            [cli, "get", "region"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            creationflags=CREATE_NO_WINDOW, timeout=6,
        )
        return (res.stdout or "").strip()
    except Exception:
        return ""


def connect_sticky_vpn(
    db: BKTDatabase,
    account_id: int,
    expressvpn_cli: str = "",
    log_cb: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Connect ExpressVPN to the account's pinned slug (resolving & pinning permanently on first run)."""
    cli = (expressvpn_cli or "").strip() or detect_expressvpn_cli()
    node = resolve_and_pin_vpn_for_account(db, account_id, expressvpn_cli=cli)
    if not node:
        _emit(log_cb, "ℹ️ [VPN] Tài khoản không dùng VPN (bỏ qua bước ExpressVPN).")
        return True, ""
    if not cli or not os.path.isfile(cli):
        return False, f"Không tìm thấy expressvpnctl.exe để kết nối node '{node}'."

    _capture_host_real_ip_if_unconnected(cli)
    cur_st = _expressvpn_status(cli).strip().lower()
    cur_reg = _expressvpn_region(cli).strip().lower()
    if cur_st == "connected" and (node.lower() == cur_reg or node.lower() in cur_reg):
        _emit(log_cb, f"🌐 [ExpressVPN] Đang kết nối sẵn đúng node ghim '{node}' (Split-Tunnel: Chrome GPM sẽ đi VPN)!")
        return True, node

    _emit(log_cb, f"🌐 [ExpressVPN] Đang chuyển sang node ghim cố định: {node}...")
    try:
        subprocess.run([cli, "disconnect"], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=12)
    except Exception:
        pass
    time.sleep(0.8)
    try:
        res_c = subprocess.run(
            [cli, "connect", node],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            creationflags=CREATE_NO_WINDOW, timeout=25,
        )
        err_out = (res_c.stderr or res_c.stdout or "").strip()
        if res_c.returncode != 0 and "not found" in err_out.lower():
            return False, f"ExpressVPN không có node '{node}': {err_out}"
    except Exception as exc:
        return False, f"Lỗi gọi expressvpnctl connect '{node}': {exc}"

    # Chuẩn AutoTT Split-Tunnel: Python đi mạng gốc VN, chỉ GPM Chrome đi qua VPN -> xác nhận connectionstate == 'Connected'
    # rồi kiểm tra IP thực tế BÊN TRONG Chrome GPM bằng verify_chrome_vpn_ip()!
    deadline = time.time() + 28.0
    while time.time() < deadline:
        st = _expressvpn_status(cli).strip().lower()
        if st == "connected" or ("connected" in st and "connecting" not in st and "disconnected" not in st and "not connected" not in st):
            time.sleep(1.5)
            reg_now = _expressvpn_region(cli).strip()
            _emit(log_cb, f"✅ [ExpressVPN] Đã kết nối '{reg_now or node}' (Split-Tunnel sẵn sàng — sẽ kiểm tra IP thật trong Chrome GPM)!")
            return True, node
        time.sleep(0.5)

    disconnect_expressvpn_and_clean(expressvpn_cli=cli, log_cb=log_cb)
    return False, f"ExpressVPN quá thời gian chờ kết nối tới '{node}' (đã ngắt VPN & chặn mở Chrome)."


def resolve_gpm_profile_id(api_url: str, profile_id_or_name: str, account_name: str = "") -> str:
    """Resolve exact GPM profile UUID from either direct UUID, server-side search, or full pagination."""
    api = _normalize_gpm_api(api_url)
    cand = (profile_id_or_name or "").strip()
    if cand and len(cand) >= 20 and "-" in cand:
        try:
            r = requests.get(f"{api}/profiles/{cand}", timeout=5)
            if r.status_code == 200 and (r.json() or {}).get("success"):
                return cand
        except Exception:
            pass

    targets = list(dict.fromkeys(x.lower() for x in (cand, account_name.strip()) if x))

    def _pick(items: list[Any]) -> str:
        # Exact profile name / UUID first.
        for it in items:
            if not isinstance(it, dict):
                continue
            pid = str(it.get("id") or "").strip()
            nm = str(it.get("name") or "").strip().lower()
            if pid and (nm in targets or pid.lower() in targets):
                return pid
        # Fuzzy name fallback (only if no exact match).
        for it in items:
            if not isinstance(it, dict):
                continue
            pid = str(it.get("id") or "").strip()
            nm = str(it.get("name") or "").strip().lower()
            if pid and any(t and t in nm for t in targets):
                return pid
        return ""

    # 1) Server-side search across ALL profiles (GPM has 986+ profiles; /profiles only returns 50/page by default).
    for target in targets:
        try:
            r = requests.get(f"{api}/profiles", params={"search": target, "per_page": 100}, timeout=8)
            if r.status_code == 200:
                data = (r.json() or {}).get("data") or []
                if isinstance(data, list):
                    hit = _pick(data)
                    if hit:
                        return hit
        except Exception:
            pass

    # 2) Fallback: paginate through the entire profile list so profiles beyond the first page are never missed.
    try:
        page = 1
        while page <= 100:
            r = requests.get(f"{api}/profiles", params={"page": page, "per_page": 500}, timeout=8)
            if r.status_code != 200:
                break
            payload = r.json() or {}
            data = payload.get("data") or []
            if not isinstance(data, list) or not data:
                break
            hit = _pick(data)
            if hit:
                return hit
            pg = payload.get("pagination") or {}
            try:
                total_page = int(pg.get("total_page") or 1)
            except Exception:
                total_page = 1
            if page >= total_page:
                break
            page += 1
    except Exception:
        pass
    return cand


def _autott_compact_window_params() -> tuple[str, str]:
    """Chuẩn 100% AutoTT (gpm_runtime.py:527-537): khung thon gọn (~750x660) neo sát góc trên bên phải màn hình."""
    sw, sh = 1920, 1040
    if os.name == "nt":
        try:
            import ctypes
            sw = int(ctypes.windll.user32.GetSystemMetrics(0) or 1920)
            sh = int(ctypes.windll.user32.GetSystemMetrics(1) or 1080) - 40
        except Exception:
            pass
    w = min(750, int(sw * 0.40))
    h = min(sh, max(580, int(sh * 0.65)))
    x = max(0, sw - w)
    y = 0
    return f"{x},{y}", f"{w},{h}"


def _ensure_tiktok_upload_tab(
    driver,
    country_code: str = "US",
    require_vpn_guard: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Chuẩn 100% AutoTT (tiktok_studio.py:1486-1605):
    1) KHÔNG gọi driver.current_url ở Tab 1 để tránh treo / dính extension GPM.
    2) Mở ngay Tab 2 sạch bằng switch_to.new_window('tab') (giữ nguyên Tab 1).
    3) Chạy IP Guard ngay trên Tab 2 (about:blank) trước khi chạm vào TikTok.
    4) Gắn Direct Chrome Watchdog 30s + nạp https://www.tiktok.com/tiktokstudio/upload?lang=en.
    """
    import threading

    new_handle = None
    try:
        driver.switch_to.new_window("tab")
        new_handle = driver.current_window_handle
    except Exception:
        try:
            driver.execute_script("window.open('about:blank', '_blank');")
            for h in reversed(driver.window_handles):
                try:
                    driver.switch_to.window(h)
                    u = (driver.current_url or "").lower()
                    if not u.startswith("chrome-extension://"):
                        new_handle = h
                        break
                except Exception:
                    continue
        except Exception:
            pass

    if new_handle:
        try:
            driver.switch_to.window(new_handle)
        except Exception:
            pass

    # IP GUARD ngay trên Tab 2 sạch bóng giống hệt AutoTT (tiktok_studio.py:1537-1542)
    if require_vpn_guard:
        if not verify_chrome_vpn_ip(driver, country_code=country_code, log_cb=log_cb):
            return False, "IP Guard chặn mở TikTok Studio (Chrome GPM chưa nhận IP VPN nước ngoài)."

    chrome_port = None
    try:
        c_opts = driver.capabilities.get("goog:chromeOptions", {}) or {}
        addr = str(c_opts.get("debuggerAddress") or "")
        if ":" in addr:
            chrome_port = int(addr.split(":")[-1])
    except Exception:
        chrome_port = None

    stop_watchdog_event = threading.Event()

    def _direct_chrome_watchdog(p_num: int | None) -> None:
        if not p_num:
            return
        if not stop_watchdog_event.wait(30.0):
            try:
                import urllib.request
                import websocket

                req = urllib.request.urlopen(f"http://127.0.0.1:{p_num}/json", timeout=3)
                tabs = json.loads(req.read().decode("utf-8"))
                ws_url = None
                for t in tabs:
                    if t.get("type") == "page" and (
                        "tiktokstudio" in (t.get("url") or "")
                        or "about:blank" in (t.get("title") or "")
                        or "about:blank" in (t.get("url") or "")
                    ):
                        ws_url = t.get("webSocketDebuggerUrl")
                        if ws_url:
                            break
                if ws_url:
                    _emit(log_cb, "⚠️ [Watchdog 30s] Trang kẹt tải → Tự mô phỏng ESC & F5 qua cổng DevTools...")
                    ws = websocket.create_connection(ws_url, suppress_origin=True, timeout=4)
                    ws.send(json.dumps({"id": 1, "method": "Page.stopLoading"}))
                    time.sleep(0.5)
                    ws.send(json.dumps({"id": 2, "method": "Page.reload", "params": {"ignoreCache": True}}))
                    ws.close()
            except Exception:
                pass

    threading.Thread(target=_direct_chrome_watchdog, args=(chrome_port,), daemon=True).start()

    try:
        driver.set_page_load_timeout(45)
    except Exception:
        pass
    try:
        driver.get("https://www.tiktok.com/tiktokstudio/upload?lang=en")
    except Exception:
        pass
    finally:
        stop_watchdog_event.set()

    time.sleep(1.5)
    return True, "OK"


_UPLOAD_INPUT_READY_SCRIPT = "return !!document.querySelector(\"input[type='file']:not([disabled])\");"


def _navigate_next_part_to_upload(driver, idx: int, log_cb: Callable[[str], None] | None = None,
                                  *, abort_ev=None) -> bool:
    """Open a fresh Studio form without selecting a file. Only report ready once the input exists."""
    def stopped() -> bool:
        return (abort_ev is not None and abort_ev.is_set()) or cancel_manager.is_cancelled()

    if stopped():
        return False
    try:
        # Keep the active Studio tab instead of visiting the profile's startup tab again.
        current = str(driver.current_url or "").lower()
        if "/login" in current:
            return False
        if "tiktok.com/tiktokstudio/" not in current:
            original_tab = driver.current_window_handle
            for h in reversed(driver.window_handles):
                try:
                    driver.switch_to.window(h)
                    if "tiktok.com/tiktokstudio/" in str(driver.current_url or "").lower():
                        break
                except Exception:
                    continue
            else:
                driver.switch_to.window(original_tab)
    except Exception:
        pass

    _emit(log_cb, f"🔄 [TikTok Studio] Chuẩn bị nạp Part {idx}, chuyển về trang Upload...")
    upload_url = "https://www.tiktok.com/tiktokstudio/upload?lang=en"
    try:
        if "tiktokstudio/upload" in str(driver.current_url or "").lower():
            # A success dialog can confirm the post before TikTok leaves the previous form.
            driver.get(upload_url)
        else:
            clicked = driver.execute_script(
                """
                var btn = document.querySelector('a[href*="/tiktokstudio/upload"], a[href*="/upload"]');
                if (!btn) return false;
                btn.click();
                return true;
                """
            )
            deadline = time.monotonic() + 0.6
            while clicked and "tiktokstudio/upload" not in str(driver.current_url or "").lower():
                if stopped():
                    return False
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.1)
            if "tiktokstudio/upload" not in str(driver.current_url or "").lower():
                driver.execute_script("window.location.href = arguments[0];", upload_url)
    except Exception:
        try:
            driver.get(upload_url)
        except Exception:
            pass

    deadline = time.monotonic() + 15.0
    while not stopped() and time.monotonic() < deadline:
        try:
            cur_chk = str(driver.current_url or "").lower()
            if "/login" in cur_chk:
                return False
            if "tiktokstudio/upload" in cur_chk and driver.execute_script(_UPLOAD_INPUT_READY_SCRIPT):
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def _wait_for_upload_file_input(driver, log_cb: Callable[[str], None] | None = None):
    """Chuẩn AutoTT: quét //input[@type='file'] kèm tự phát hiện /login, captcha, trang trắng/TUX crash và tự reload 3 lần."""
    from selenium.webdriver.common.by import By

    for rnd in range(3):
        deadline = time.time() + 18.0
        while time.time() < deadline:
            try:
                inputs = driver.find_elements(By.XPATH, "//input[@type='file']")
                if inputs:
                    return inputs[0], ""
            except Exception:
                pass

            try:
                cur_url = (driver.current_url or "").lower()
                if "/login" in cur_url:
                    return None, f"Nick TikTok chưa đăng nhập trên GPM Profile này ({cur_url})."
                state = driver.execute_script(
                    """
                    const t = (document.body && document.body.innerText || '').toLowerCase();
                    if (document.querySelector('#loginContainer, [data-e2e="login-title"], div[class*="DivLoginContainer"]')) return 'login';
                    if (document.querySelector('#captcha_container, .captcha-verify-container, iframe[src*="captcha"]') || t.includes('verify to continue') || t.includes('drag the slider')) return 'captcha';
                    const err = document.querySelector('.semi-empty, .TUXStatusView, [data-e2e="error-modal"]');
                    if (err && err.offsetWidth > 0) {
                        const b = err.querySelector('button, [role="button"]');
                        if (b) { b.click(); return 'retry_clicked'; }
                        return 'crash';
                    }
                    return '';
                    """
                ) or ""
                if state == "login":
                    return None, "TikTok yêu cầu đăng nhập lại trên GPM Profile này (#loginContainer)."
                if state == "captcha":
                    return None, "TikTok hiện xác minh Captcha — hãy giải Captcha 1 lần trên GPM."
                if state == "retry_clicked":
                    _emit(log_cb, "🔄 [TikTok Studio] Phát hiện thẻ lỗi tải trang → Đã tự bấm Retry...")
                    time.sleep(2.5)
            except Exception:
                pass
            time.sleep(0.4)

        if rnd < 2:
            cur_u = ""
            try:
                cur_u = driver.current_url or ""
            except Exception:
                pass
            _emit(log_cb, f"🔄 [TikTok Studio] Chưa thấy ô nạp file (vòng {rnd + 1}/3 | URL: {cur_u[:70]}) → Tự tải lại trang upload...")
            try:
                driver.get("https://www.tiktok.com/tiktokstudio/upload?lang=en")
                time.sleep(3.5)
            except Exception:
                pass

    diag_url, diag_title, diag_txt = "", "", ""
    try:
        diag_url = driver.current_url or ""
        diag_title = driver.title or ""
        diag_txt = (driver.execute_script("return (document.body && document.body.innerText || '').slice(0, 140);") or "").replace("\n", " ")
    except Exception:
        pass
    return None, f"Không thấy ô nạp file trên TikTok Studio sau 3 lần tải lại (URL={diag_url} | Title={diag_title} | Body={diag_txt})"


def start_gpm_profile(
    api_url: str,
    profile_id: str,
    log_cb: Callable[[str], None] | None = None,
    win_scale: float = 0.8,
    win_size: str = "",
    win_pos: str = "",
    hide_desktop2: bool = False,
) -> tuple[str, str]:
    """Start GPM Login profile with AutoTT-style compact top-right window + VPN-safe flags + optional Virtual Desktop 2 hide."""
    import threading
    import urllib.parse

    api = _normalize_gpm_api(api_url)
    sc = max(0.4, min(1.0, float(win_scale or 0.8)))
    if not win_pos or not win_size:
        def_pos, def_size = _autott_compact_window_params()
        win_pos = win_pos or def_pos
        win_size = win_size or def_size
    crash_flags = [
        "--disable-features=NetworkChangeNotifier,WinHttpNetworkService,CalculateNativeWinOcclusion,AudioServiceOutOfProcess",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
        "--disable-session-crashed-bubble",
        "--hide-crash-restore-bubble",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-default-apps",
        "--no-proxy-server",
        "--remote-allow-origins=*",
        "--lang=en-US",
        "--accept-lang=en-US,en;q=0.9",
    ]
    flags_space = urllib.parse.quote(" ".join(crash_flags))
    flags_comma = urllib.parse.quote(",".join(crash_flags))
    qs = f"win_pos={win_pos}&win_size={win_size}&win_scale={sc:.2f}&addination_args={flags_space}&add_args={flags_comma}"

    prev_fg_hwnd = 0
    if hide_desktop2 and os.name == "nt":
        try:
            import ctypes
            prev_fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
        except Exception:
            prev_fg_hwnd = 0

        def _catcher():
            try:
                from core.virtual_desktop import move_all_gpm_windows_to_desktop
                for _ in range(16):
                    time.sleep(0.25)
                    move_all_gpm_windows_to_desktop(desktop_number_1based=2)
                    if prev_fg_hwnd:
                        try:
                            import ctypes
                            ctypes.windll.user32.SetForegroundWindow(prev_fg_hwnd)
                        except Exception:
                            pass
            except Exception:
                pass

        threading.Thread(target=_catcher, daemon=True).start()

    mode_lbl = f"ẩn Desktop 2 · scale {sc:.2f}x" if hide_desktop2 else f"thu gọn {win_size} · scale {sc:.2f}x"
    _emit(log_cb, f"🖥️ [GPM] Đang khởi động Profile {profile_id[:12]} ({mode_lbl})...")
    r = requests.get(f"{api}/profiles/start/{profile_id}?{qs}", timeout=30)
    data = r.json() if r.content else {}
    if not data.get("success"):
        raise RuntimeError(f"GPM không mở được Profile {profile_id}: {data.get('message') or r.text[:200]}")

    if hide_desktop2 and os.name == "nt":
        try:
            from core.virtual_desktop import move_all_gpm_windows_to_desktop
            move_all_gpm_windows_to_desktop(desktop_number_1based=2)
            if prev_fg_hwnd:
                import ctypes
                ctypes.windll.user32.SetForegroundWindow(prev_fg_hwnd)
        except Exception:
            pass

    d = data.get("data") or {}
    dbg = str(d.get("remote_debugging_address") or "").strip()
    drv = str(d.get("driver_path") or "").strip()
    if not dbg:
        raise RuntimeError(f"GPM mở Profile thành công nhưng không trả về remote_debugging_address: {d}")
    _emit(log_cb, f"✅ [GPM] Đã mở trình duyệt tại {dbg} ({mode_lbl})")
    return dbg, drv


def close_gpm_profile(api_url: str, profile_id: str) -> None:
    try:
        api = _normalize_gpm_api(api_url)
        requests.get(f"{api}/profiles/close/{profile_id}", timeout=10)
    except Exception:
        pass


def _attach_selenium(debug_addr: str, driver_path: str = ""):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service

    opts = Options()
    opts.add_experimental_option("debuggerAddress", debug_addr)
    if driver_path and os.path.isfile(driver_path):
        svc = Service(executable_path=driver_path)
        return webdriver.Chrome(service=svc, options=opts)
    return webdriver.Chrome(options=opts)


def _probe_mp4_duration_sec(mp4_path: str) -> float:
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(mp4_path),
            ],
            capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=12,
        )
        if res.returncode == 0 and (res.stdout or "").strip():
            return float((res.stdout or "").strip().splitlines()[0])
    except Exception:
        pass
    return 0.0


def _upload_progress_metrics(data: dict) -> tuple[float | None, float | None]:
    """Normalize displayed amounts to MB, using percentage only when MB is absent."""
    def number(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            value = float(str(value).replace(',', '.'))
            return value if math.isfinite(value) and value >= 0 else None
        except (TypeError, ValueError):
            return None

    text = str(data.get("text") or "")
    current_mb = number(data.get("currentMB"))
    if current_mb is None:
        amount = re.search(r"(\d+(?:[.,]\d+)?)\s*(KB|MB|GB|B)\s*/\s*(\d+(?:[.,]\d+)?)\s*(KB|MB|GB|B)",
                           text, flags=re.IGNORECASE)
        if amount:
            value = number(amount[1])
            if value is not None:
                current_mb = value * {'B': 1 / 1048576, 'KB': 1 / 1024,
                                      'MB': 1, 'GB': 1024}[amount[2].upper()]
    percent = number(data.get("percent"))
    if percent is None:
        percent = number(data.get("progress"))
    if percent is None:
        match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", text)
        percent = number(match[1]) if match else None
    if percent is not None and percent > 100:
        percent = None
    return current_mb, percent


def _wait_for_video_upload(driver, idx: int, total: int,
                           log_cb: Callable[[str], None] | None = None,
                           abort_ev=None) -> tuple[bool, str]:
    """Allow slow uploads to continue while observable progress keeps changing."""
    started = last_progress = last_log = time.monotonic()
    last_mb = last_percent = None
    while True:
        if abort_ev is not None and abort_ev.is_set():
            return False, "Đã dừng theo yêu cầu."
        cancel_manager.check_cancelled()
        progress_data = driver.execute_script(_UPLOAD_PROGRESS_SCRIPT) or {}
        state = driver.execute_script(_UPLOAD_PAGE_STATE_SCRIPT)
        now = time.monotonic()
        elapsed = now - started
        progress_text = str(progress_data.get("text") or "").strip()
        running = bool(progress_data.get("isRunningPercent"))

        if state == "FAIL":
            return False, f"TikTok báo Upload failed cho Part {idx}/{total}."
        if state == "VIDEO_MISSING" and not running and elapsed > 8:
            return False, f"TikTok làm mất video trên trang upload ở Part {idx}/{total}."
        if progress_data.get("isSuccess") or (state in ("UPLOADED", "GO") and not running):
            _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total} đã nạp xong lên TikTok "
                          f"({elapsed:.1f}s) — chuẩn bị bấm Đăng!")
            return True, "OK"

        current_mb, percent = _upload_progress_metrics(progress_data)
        # MB takes priority even when the rounded percentage is unchanged or misleading.
        advanced = False
        if current_mb is not None:
            if last_mb is None or current_mb > last_mb:
                last_mb = current_mb
                advanced = True
        elif percent is not None and (last_percent is None or percent > last_percent):
            advanced = True
        if percent is not None:
            last_percent = max(last_percent if last_percent is not None else 0, percent)
        if advanced:
            last_progress = now
        idle = now - last_progress
        value = f"{current_mb:g} MB" if current_mb is not None else (f"{percent:g}%" if percent is not None else "")
        detail = f" [{progress_text[:180] or value}]" if progress_text or value else ""
        if idle >= UPLOAD_STALL_TIMEOUT_SEC:
            reason = ("không đọc được số MB hoặc phần trăm tải lên" if last_mb is None and last_percent is None
                      else "không ghi nhận thêm dữ liệu tải lên")
            raise UploadStalledError(f"Part {idx}/{total} {reason} "
                                     f"trong {UPLOAD_STALL_TIMEOUT_SEC:g} giây{detail}.")
        if now - last_log >= 15:
            last_log = now
            wait_note = (f" · Chưa tăng {idle:.0f}/{UPLOAD_STALL_TIMEOUT_SEC:g}s."
                         if idle >= 15 else " · Tiến độ tải lên vẫn tăng.")
            _emit(log_cb, f"⏳ [TikTok Studio] Part {idx}/{total}: Đang nạp video{detail} "
                          f"({elapsed:.0f}s){wait_note}")
        time.sleep(0.5)


def _autott_upload_and_post_part(
    driver,
    abs_mp4: str,
    part_cap: str,
    idx: int,
    total: int,
    log_cb: Callable[[str], None] | None = None,
    abort_ev=None,
) -> tuple[bool, str]:
    """Retry this file only for a stalled upload detected before any Post click."""
    for attempt in range(1, UPLOAD_MAX_ATTEMPTS + 1):
        if abort_ev is not None and abort_ev.is_set():
            return False, "Đã dừng theo yêu cầu."
        cancel_manager.check_cancelled()
        try:
            return _upload_and_post_part_once(driver, abs_mp4, part_cap, idx, total,
                                              log_cb=log_cb, abort_ev=abort_ev)
        except UploadStalledError as exc:
            if attempt == UPLOAD_MAX_ATTEMPTS:
                return False, f"{exc} Đã thử {attempt} lần. Giữ MP4 để đăng tiếp sau."
            _emit(log_cb, f"🔄 [TikTok Studio] {exc} Làm mới trang và tải lại đúng Part {idx}/{total} "
                          f"(lần {attempt + 1}/{UPLOAD_MAX_ATTEMPTS}).")
            if abort_ev is not None and abort_ev.is_set():
                return False, "Đã dừng theo yêu cầu."
            cancel_manager.check_cancelled()
            driver.refresh()
    raise AssertionError("Không còn lượt tải file")


def _upload_and_post_part_once(
    driver,
    abs_mp4: str,
    part_cap: str,
    idx: int,
    total: int,
    log_cb: Callable[[str], None] | None = None,
    abort_ev=None,
) -> tuple[bool, str]:
    """Upload a file, wait for completion, then post and await TikTok confirmation."""
    from selenium.webdriver.common.by import By

    # CHỐT CHẶN SINH TỬ BKT 1 PHÚT: Tuyệt đối cấm nạp bất kỳ file MP4 nào < 60.5s lên TikTok Studio!
    real_dur = _probe_mp4_duration_sec(abs_mp4)
    if 0.1 < real_dur < 60.5:
        msg_guard = (
            f"🚨 [CHỐT CHẶN BKT 1 PHÚT] Đã chặn cứng không đăng '{Path(abs_mp4).name}' "
            f"vì thời lượng chỉ {real_dur:.1f}s (< 60.5s chuẩn BKT TikTok)!"
        )
        _emit(log_cb, msg_guard)
        return False, msg_guard

    file_in, fi_err = _wait_for_upload_file_input(driver, log_cb=log_cb)
    if file_in is None:
        return False, fi_err
    if abort_ev is not None and abort_ev.is_set():
        return False, "Đã dừng theo yêu cầu."
    cancel_manager.check_cancelled()
    file_in.send_keys(abs_mp4)
    _emit(log_cb, f"⏳ [TikTok Studio] Đã nạp file Part {idx}/{total} ({Path(abs_mp4).name[:60]}...)...")

    # Let the upload form mount before handling its tooltips and cover editor.
    # The caption itself is filled and verified after the file transfer finishes.
    wait_cap_start = time.monotonic()
    while time.monotonic() - wait_cap_start < 25.0:
        if abort_ev is not None and abort_ev.is_set():
            return False, 'Đã dừng theo yêu cầu.'
        cancel_manager.check_cancelled()
        try:
            if _find_caption_editor(driver) is not None:
                break
        except Exception:
            pass
        time.sleep(0.2)

    # 2. Dập Tooltip rác & nút Got it / Allow (tiktok_studio.py:3075-3144 & 4188-4236)
    try:
        driver.execute_script(
            r"""
            var tooltips = document.querySelectorAll('[class*="tutorial-tooltip"], [class*="tooltip"]');
            tooltips.forEach(t => {
                t.querySelectorAll('button, [role="button"], .Button__content').forEach(btn => {
                    var target = btn.closest('button') || btn;
                    ['mousedown', 'click', 'mouseup'].forEach(ev => {
                        target.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
                    });
                });
            });
            var rac = document.querySelectorAll('.Button__content--loading-false');
            rac.forEach(b => {
                var t = (b.innerText || '').toLowerCase();
                var isRac = t.includes('got it') || t.includes('allow') || t.includes('turn on') || t.includes('xác nhận');
                var parentBtn = b.closest('button');
                var isPost = parentBtn && parentBtn.getAttribute('data-e2e') === 'post_video_button';
                if (isRac && !isPost) {
                    var target = parentBtn || b;
                    ['mousedown', 'click', 'mouseup'].forEach(ev => {
                        target.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
                    });
                }
            });
            """
        )
    except Exception:
        pass

    if idx == 1:
        time.sleep(1.2)

    # 2b. Mạch soi Pixel chống Thumbnail đen nguyên bản AutoTT (tiktok_studio.py:3165-3405)
    try:
        check_thumb = driver.execute_script(
            r"""
            var loading = document.querySelector('div[class*="cover-info-tip"]');
            if (loading && loading.innerText.trim() !== "") return "LOADING_PASS";
            var img = document.querySelector('img[class*="cover-image"]');
            if (!img || img.naturalWidth === 0) return "BLACK";
            try {
                var canvas = document.createElement('canvas');
                canvas.width = 1; canvas.height = 1;
                var ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, 1, 1);
                var pixel = ctx.getImageData(0, 0, 1, 1).data;
                if (pixel[0] === 0 && pixel[1] === 0 && pixel[2] === 0) return "BLACK";
            } catch (e) { return "LOADING_PASS"; }
            return "GOOD";
            """
        )
        if check_thumb == "BLACK":
            import random as _rnd

            _emit(log_cb, f"🌚 [TikTok Studio] Part {idx}/{total}: Phát hiện Thumbnail đen → Tự chọn Frame sáng chuẩn AutoTT...")
            edit_btns = driver.find_elements(By.CSS_SELECTOR, "div[class*='edit-container']")
            if edit_btns:
                edit_btns[0].click()
                time.sleep(3.0)
                rx = _rnd.randint(30, 360)
                driver.execute_script(
                    f"""
                    var canvas = document.querySelector('.FramePicker__canvas');
                    if (canvas) {{
                        var rect = canvas.getBoundingClientRect();
                        var x = rect.left + {rx};
                        var y = rect.top + (rect.height / 2);
                        ['mousedown', 'mouseup', 'click'].forEach(ev => {{
                            canvas.dispatchEvent(new MouseEvent(ev, {{view: window, bubbles: true, cancelable: true, clientX: x, clientY: y}}));
                        }});
                    }}
                    """
                )
                time.sleep(1.5)
                driver.execute_script(
                    r"""
                    var modal = document.querySelector('.cover-editor-container');
                    if (modal) {
                        var btns = modal.querySelectorAll('button');
                        if (btns.length > 0) {
                            var target = btns[btns.length - 1];
                            ['mousedown', 'click', 'mouseup'].forEach(ev => {
                                target.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
                            });
                        }
                    }
                    """
                )
                time.sleep(1.0)
    except Exception:
        pass

    # 3. Wait for file upload completion, renewing the wait when progress changes.
    uploaded, upload_error = _wait_for_video_upload(driver, idx, total, log_cb=log_cb, abort_ev=abort_ev)
    if not uploaded:
        return False, upload_error

    time.sleep(0.4)

    # 4. Bấm Post & Húc TUXModal — NGUYÊN BẢN js_bomb_violation của AutoTT (tiktok_studio.py:4526-5035)
    js_bomb_violation = r"""
        var curUrl = (window.location.href || "").toLowerCase();
        if (curUrl.includes('/content') || curUrl.includes('/manage')) {
            return "SUCCESS";
        }

        var popups = Array.from(document.querySelectorAll('.TUXModal, [role="dialog"], [aria-modal="true"], .tiktok-modal'));
        var modal = popups.find(function(p) {
            if (p.closest('.semi-popover, .semi-datepicker-popover, .semi-timePicker-popover, [class*="datepicker" i], [class*="timepicker" i], [class*="popover" i]')) return false;
            if (p.querySelector('.semi-datepicker, .semi-timePicker, [class*="scrollList" i], [class*="calendar" i], .semi-popover-content')) return false;
            var r = p.getBoundingClientRect();
            return r.width > 50 && r.height > 50;
        }) || null;

        if (modal) {
            var manageLink = modal.querySelector('a[href*="/content"], a[href*="/manage"], button[data-e2e*="manage"]');
            if (manageLink) {
                try { manageLink.click(); } catch(e) {}
                return "SUCCESS";
            }
            var uploadAnotherLink = modal.querySelector('a[href*="/upload"], button[data-e2e*="upload-another"]');
            var successSvg = modal.querySelector('svg[class*="success"], .success-icon, [class*="SuccessIcon"], svg path[d*="M12 2C6.48 2 2 6.48 2 12"]');
            var modalText = (modal.innerText || "").toLowerCase();
            var successKeywords = [
                'manage your posts', 'upload another video', 'upload another',
                'your video has been uploaded', 'your video is scheduled',
                'quản lý bài đăng', 'tải lên video khác', 'đã được tải lên', 'đã được lên lịch'
            ];
            if (uploadAnotherLink || successSvg || successKeywords.some(kw => modalText.includes(kw))) {
                return "SUCCESS";
            }

            var isContinueModal = modalText.includes('continue to post') || modalText.includes('tiếp tục đăng') ||
                                  modalText.includes('incomplete') || modalText.includes('chưa hoàn tất') ||
                                  modalText.includes('check is incomplete') || modalText.includes('kiểm tra bản quyền') ||
                                  modalText.includes('post now') || modalText.includes('đăng ngay');
            if (!isContinueModal && (modalText.includes('violation') || modalText.includes('vi phạm') || modalText.includes('không nguyên gốc'))) {
                return "VIOLATION_BLOCKED";
            }

            var visibleActionButtons = Array.from(modal.querySelectorAll('button, [role="button"]')).filter(el => {
                var r = el.getBoundingClientRect();
                var s = window.getComputedStyle(el);
                return r.width > 20 && r.height > 15 && s.display !== 'none' && s.visibility !== 'hidden' &&
                       !el.disabled && el.getAttribute('aria-disabled') !== 'true';
            });

            if (visibleActionButtons.length >= 1) {
                var redBtn = visibleActionButtons.find(el => {
                    var s = window.getComputedStyle(el);
                    var bg = s.backgroundColor || '';
                    var cls = (el.className || '').toLowerCase();
                    var txt = (el.textContent || '').trim().toLowerCase();
                    return (bg.includes('255, 76') || bg.includes('254, 44') || bg.includes('rgb(255') || bg.includes('rgba(255') ||
                            cls.includes('primary') || cls.includes('red') || cls.includes('danger') ||
                            txt.includes('post now') || txt.includes('đăng ngay') || txt.includes('post anyway') ||
                            txt.includes('continue') || txt.includes('tiếp tục'));
                });
                var confirmBtn = redBtn;
                if (!confirmBtn && visibleActionButtons.length >= 2) {
                    var maxBottom = Math.max(...visibleActionButtons.map(el => el.getBoundingClientRect().bottom));
                    var bottomRow = visibleActionButtons.filter(el => el.getBoundingClientRect().bottom >= maxBottom - 24);
                    if (bottomRow.length >= 2) {
                        bottomRow.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);
                        confirmBtn = bottomRow[bottomRow.length - 1];
                    }
                }
                if (confirmBtn) {
                    confirmBtn.scrollIntoView({block: 'center', inline: 'center'});
                    ['pointerdown', 'mousedown', 'mouseup', 'pointerup', 'click'].forEach(ev => {
                        confirmBtn.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
                    });
                    try { confirmBtn.click(); } catch(e) {}
                    return "CONFIRM_MODAL_CLICKED";
                }
            }
            var closeBtn = modal.querySelector('button[aria-label="Close"], .TUXModal-close');
            if (closeBtn) { closeBtn.click(); return "CLOSED_POPUP"; }
        }

        var pageText = (document.body ? document.body.innerText : "").toLowerCase();
        var successKeywordsAll = [
            'manage your posts', 'upload another video', 'upload another',
            'your video has been uploaded', 'your video is scheduled',
            'quản lý bài đăng', 'tải lên video khác', 'đã được tải lên', 'đã được lên lịch'
        ];
        if (successKeywordsAll.some(kw => pageText.includes(kw))) {
            return "SUCCESS";
        }

        var mainBtn = document.querySelector('button[data-e2e="post_video_button"]') ||
                      document.querySelector('button.btn-post, .btn-post button, [class*="btn-post"] button') ||
                      document.querySelector('button.TUXButton--primary, button.semi-button-primary, button[type="submit"]');
        if (!mainBtn) {
            var actionBtns = Array.from(document.querySelectorAll('button, .semi-button, [role="button"]'));
            mainBtn = actionBtns.find(function(b) {
                if (!b || b.offsetWidth <= 0 || b.offsetHeight <= 0) return false;
                if (b.closest('header, nav, aside, .sidebar, [class*="nav"], [class*="sidebar"]')) return false;
                var cls = (b.className || '').toLowerCase();
                var e2e = (b.getAttribute('data-e2e') || '').toLowerCase();
                var isSecondary = cls.includes('secondary') || cls.includes('cancel') || cls.includes('discard') ||
                                  e2e.includes('cancel') || e2e.includes('discard');
                var isPrimary = cls.includes('primary') || e2e.includes('post') || e2e.includes('schedule') || b.type === 'submit';
                return isPrimary && !isSecondary;
            });
        }

        if (mainBtn && mainBtn.getAttribute('data-disabled') !== 'true' && mainBtn.getAttribute('aria-disabled') !== 'true' && !mainBtn.disabled) {
            mainBtn.scrollIntoView({block: 'center', inline: 'center'});
            ['pointerdown', 'mousedown', 'mouseup', 'pointerup', 'click'].forEach(ev => {
                mainBtn.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
            });
            try { mainBtn.click(); } catch(e) {}
            return "POST_CLICKED";
        }

        if (!mainBtn && !modal && !curUrl.includes('/upload')) {
            return "SUCCESS";
        }
        return "WAITING";
    """

    post_click_sent = False
    caption_verified = False
    post_sent_time = 0.0
    popup_stuck_start: float | None = None

    js_post_modal_watch = r"""
        var m = Array.from(document.querySelectorAll('.TUXModal, [role="dialog"], [aria-modal="true"], .tiktok-modal')).find(function(p) {
            if (p.closest('.semi-popover, .semi-datepicker-popover, .semi-timePicker-popover, [class*="datepicker" i], [class*="timepicker" i], [class*="popover" i]')) return false;
            var r = p.getBoundingClientRect();
            return r.width > 50 && r.height > 50;
        });
        if (!m) return "NO_MODAL";

        var manageLink = m.querySelector('a[href*="/content"], a[href*="/manage"], button[data-e2e*="manage"]');
        if (manageLink) {
            try { manageLink.click(); } catch(e) {}
            return "SUCCESS";
        }
        var mTxt = (m.innerText || "").toLowerCase();
        if (['manage your posts', 'upload another video', 'your video has been uploaded', 'quản lý bài đăng', 'tải lên video khác', 'đã được tải lên'].some(k => mTxt.includes(k))) {
            return "SUCCESS";
        }

        var visibleActionButtons = Array.from(m.querySelectorAll('button, [role="button"]')).filter(el => {
            var r = el.getBoundingClientRect();
            var s = window.getComputedStyle(el);
            return r.width > 20 && r.height > 15 && s.display !== 'none' && s.visibility !== 'hidden' &&
                   !el.disabled && el.getAttribute('aria-disabled') !== 'true';
        });
        var redBtn = visibleActionButtons.find(el => {
            var s = window.getComputedStyle(el);
            var bg = s.backgroundColor || '';
            var cls = (el.className || '').toLowerCase();
            var txt = (el.textContent || '').trim().toLowerCase();
            return (bg.includes('255, 76') || bg.includes('254, 44') || bg.includes('rgb(255') || bg.includes('rgba(255') ||
                    cls.includes('primary') || cls.includes('red') || cls.includes('danger') ||
                    txt.includes('post now') || txt.includes('đăng ngay') || txt.includes('post anyway') ||
                    txt.includes('continue') || txt.includes('tiếp tục'));
        });
        var targetBtn = redBtn;
        if (!targetBtn && visibleActionButtons.length >= 2) {
            var maxBottom = Math.max(...visibleActionButtons.map(el => el.getBoundingClientRect().bottom));
            var bottomRow = visibleActionButtons.filter(el => el.getBoundingClientRect().bottom >= maxBottom - 24);
            if (bottomRow.length >= 2) {
                bottomRow.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);
                targetBtn = bottomRow[bottomRow.length - 1];
            }
        }
        if (targetBtn) {
            targetBtn.scrollIntoView({block: 'center', inline: 'center'});
            ['pointerdown', 'mousedown', 'mouseup', 'pointerup', 'click'].forEach(ev => {
                targetBtn.dispatchEvent(new MouseEvent(ev, {bubbles: true, cancelable: true, view: window, buttons: 1}));
            });
            try { targetBtn.click(); } catch(e) {}
            return "CLICKED_CONFIRM";
        }
        return "MODAL_UNCLICKABLE";
    """

    for _attempt in range(160):
        if abort_ev is not None and abort_ev.is_set():
            return False, "Đã dừng theo yêu cầu."

        cur_u = str(driver.current_url or "").lower()
        if "/tiktokstudio/content" in cur_u or "/content" in cur_u or "/manage" in cur_u:
            _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: Web đã chuyển sang trang Content → ĐĂNG THÀNH CÔNG!")
            return True, "OK"

        # Chuẩn 100% AutoTT (tiktok_studio.py:4991-5082): Khi đã gửi lệnh Post, KHÔNG spam bấm lại nút Post liên tục
        # mà chỉ rình chuyển sang /content hoặc bấm xác nhận trong .TUXModal ("Post now" / "Continue to post")!
        if post_click_sent:
            try:
                modal_action = driver.execute_script(js_post_modal_watch) or "NO_MODAL"
            except Exception:
                modal_action = "NO_MODAL"

            if modal_action == "SUCCESS":
                _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: TikTok xác nhận đã đăng thành công!")
                return True, "OK"
            if modal_action == "CLICKED_CONFIRM":
                _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: Đã bấm xác nhận trong modal cảnh báo (tiếp tục đăng)...")
                popup_stuck_start = None
                post_sent_time = time.time()
                time.sleep(1.5)
                cur_u2 = str(driver.current_url or "").lower()
                if "/tiktokstudio/content" in cur_u2 or "/content" in cur_u2 or "/manage" in cur_u2:
                    _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: Web đã chuyển sang trang Content → ĐĂNG THÀNH CÔNG!")
                    return True, "OK"
                continue
            if modal_action == "MODAL_UNCLICKABLE":
                if popup_stuck_start is None:
                    popup_stuck_start = time.time()
                elif time.time() - popup_stuck_start >= 12.0:
                    return False, f"Popup xác nhận trên Part {idx}/{total} bị đơ giao diện sau 12s."
            else:
                popup_stuck_start = None
                try:
                    driver.execute_script(
                        """
                        var m = document.querySelector('a[href*="/content"], a[href*="/manage"], button[data-e2e*="manage"]');
                        if (m && m.offsetWidth > 0) { try { m.click(); } catch(e) {} }
                        """
                    )
                except Exception:
                    pass
                # Nếu quá 18s chưa chuyển trang và nút Post vẫn sáng nguyên (chưa ăn cú click đầu) -> cho phép bấm lại 1 phát
                if post_sent_time and (time.time() - post_sent_time > 18.0):
                    still_btn = driver.execute_script(
                        """
                        var b = document.querySelector('button[data-e2e="post_video_button"]');
                        return !!(b && !b.disabled && b.getAttribute('data-disabled') !== 'true' && b.getAttribute('aria-disabled') !== 'true');
                        """
                    )
                    if still_btn:
                        post_click_sent = False
                        continue
                if post_sent_time and (time.time() - post_sent_time > 65.0):
                    return False, f"Đã bấm Post Part {idx}/{total} quá 65s nhưng web chưa chuyển sang trang Content."

            time.sleep(0.8)
            continue

        # TikTok may auto-fill or replace the filename during upload. Verify the
        # prepared caption after upload and before every possible Post click.
        caption_ok, caption_error = _ensure_tiktok_caption(
            driver, part_cap, idx, total, log_cb=log_cb, abort_ev=abort_ev
        )
        if not caption_ok:
            return False, caption_error
        if not caption_verified:
            tag_count = len(re.findall(r'(?<!\S)#\S+', part_cap))
            _emit(log_cb, f'✅ [TikTok Studio] Part {idx}/{total}: Đã kiểm tra caption đầy đủ '
                          f'({len(part_cap)} ký tự, {tag_count} hashtag).')
            caption_verified = True
        status = driver.execute_script(js_bomb_violation)
        cur_u = str(driver.current_url or "").lower()
        if "/tiktokstudio/content" in cur_u or "/content" in cur_u or "/manage" in cur_u:
            _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: Web đã chuyển sang trang Content → ĐĂNG THÀNH CÔNG!")
            return True, "OK"
        if status == "SUCCESS":
            _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: TikTok xác nhận đã đăng thành công!")
            return True, "OK"
        if status == "VIOLATION_BLOCKED":
            return False, f"TikTok chặn bản quyền/vi phạm trên Part {idx}/{total}."
        if status == "POST_CLICKED":
            _emit(log_cb, f"🚀 [TikTok Studio] Đã bấm nút POST cho Part {idx}/{total}!")
            post_click_sent = True
            post_sent_time = time.time()
            time.sleep(0.5)
            continue
        if status == "CONFIRM_MODAL_CLICKED":
            post_click_sent = True
            post_sent_time = time.time()
            _emit(log_cb, f"✅ [TikTok Studio] Part {idx}/{total}: Đã bấm xác nhận trong hộp thoại tiếp tục đăng...")
            time.sleep(1.0)
            continue
        time.sleep(0.5)

    return False, f"Quá thời gian xác nhận đăng xong Part {idx}/{total} sau khi chờ nút Post."


def load_saved_upload_caption(caption_text: str, manifest_path: Path | None, job_id: int = 0) -> str:
    """Read the rendered job's full caption independently of its MP4 filename."""
    caption, _ = _load_upload_text(caption_text, manifest_path, job_id)
    return caption


def _load_upload_text(caption_text: str, manifest_path: Path | None, job_id: int) -> tuple[str, str]:
    """Keep the source title alongside the caption so a literal # in it is unambiguous."""
    fallback = str(caption_text or "").strip()
    if manifest_path is None:
        return fallback, ""
    manifest_path = Path(manifest_path)
    try:
        saved = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    if job_id and str(saved.get("job_id") or job_id) != str(job_id):
        return fallback, ""
    # Action Story captions belong to individual reviewed Part entries.
    if saved.get("work_mode") == "action_story":
        return fallback, ""
    title = str(saved.get("title") or "").strip()
    caption = str(saved.get("caption") or "").strip()
    if caption:
        return caption, title
    tags = saved.get("hashtags") or ""
    if isinstance(tags, (list, tuple)):
        tags = " ".join(str(tag).strip() for tag in tags if str(tag).strip())
    tags = str(tags).strip()
    if title and tags:
        return f"{title} {tags}", title
    try:
        caption = (manifest_path.parent / "caption.txt").read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError):
        caption = ""
    return caption or fallback or f"{title} {tags}".strip(), title


def _caption_for_part(caption: str, title: str, index: int, total: int) -> str:
    """Insert the generated label between the original title and the upload tags."""
    caption = caption.strip()
    if total <= 1 or not caption:
        return caption
    title = str(title or "").strip()
    if title and (caption == title or caption.startswith(title + " #")):
        return f"{title} - Part {index}{caption[len(title):]}"

    # Old jobs may only have a caption. Only a final block of tags can be
    # separated safely, and a numeric reference such as '#1' is title text.
    tags = re.search(r"(?:\s+#(?!\d+(?:\s|$))\S+)+$", caption)
    head = caption[:tags.start()] if tags else caption
    if re.search(rf"(?:^| - )Part {index}$", head, re.IGNORECASE):
        return caption
    return f"{head} - Part {index}{caption[len(head):]}"


def _load_uploaded_part_indices(manifest_path: Path | None) -> set[int]:
    if not manifest_path or not manifest_path.is_file():
        return set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = data.get("uploaded_parts") or []
        return {int(x) for x in raw if str(x).isdigit()}
    except Exception:
        return set()


def _record_uploaded_part_index(
    manifest_path: Path | None, part_idx: int, posted_at: datetime | None = None
) -> None:
    if not manifest_path:
        return
    try:
        data: dict[str, Any] = {}
        if manifest_path.is_file():
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        cur = sorted({int(x) for x in (data.get("uploaded_parts") or []) if str(x).isdigit()} | {int(part_idx)})
        data["uploaded_parts"] = cur
        # Lưu mốc thời gian đăng thật (UTC+0) để UI Nick BKT biết hôm nay đã đăng hay chưa.
        now_str = (posted_at or post_status.now_utc()).strftime("%Y-%m-%d %H:%M:%S+00:00")
        times = data.get("uploaded_parts_at")
        if not isinstance(times, dict):
            times = {}
        times[str(int(part_idx))] = now_str
        data["uploaded_parts_at"] = times
        if not data.get("first_uploaded_at"):
            data["first_uploaded_at"] = now_str
        data["uploaded_at"] = now_str
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, manifest_path)
    except Exception:
        pass


def _record_successful_post(
    manifest_path: Path | None, part_idx: int, db: BKTDatabase | None, job_id: int,
    log_cb: Callable[[str], None] | None,
) -> None:
    posted_at = post_status.now_utc()
    _record_uploaded_part_index(manifest_path, part_idx, posted_at)
    if db is None or not job_id:
        return
    try:
        if db.record_job_upload(job_id, posted_at):
            _emit(log_cb, f"[Canh · Job #{job_id}] Kênh đã đăng. Nhận video mới từ 00:00 UTC ngày mai.")
    except Exception as exc:
        # The post succeeded. The queue can also recover the UTC day from the manifest.
        _emit(log_cb, f"[Canh · Job #{job_id}] Lỗi lưu ngày đăng vào hàng đợi: {exc}")


def upload_parts_via_tiktok_studio(
    debug_addr: str,
    driver_path: str,
    parts: list[str],
    caption_text: str,
    country_code: str = "US",
    require_vpn_guard: bool = True,
    part_delay_sec: int = DEFAULT_PART_DELAY_SEC,  # Accepted for older callers, ignored.
    manifest_path: Path | None = None,
    log_cb: Callable[[str], None] | None = None,
    action_parts: list[dict[str, Any]] | None = None,
    db: BKTDatabase | None = None,
    job_id: int = 0,
    on_last_part: Callable[[], None] | None = None,
) -> tuple[bool, str]:
    """Upload all remaining MP4 parts sequentially to TikTok Studio (with per-Part anti-disconnect resume)."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    if not parts:
        return False, "Không có file MP4 nào để đăng."

    title = ""
    if action_parts is not None:
        from core.action_story_output import read_manifest

        if len(action_parts) != len(parts) or not manifest_path or not manifest_path.is_file():
            return False, 'Thiếu thông tin duyệt MP4 Action Story AI.'
        saved = read_manifest(manifest_path.parent)
        uploaded = saved.get('uploaded_parts')
        if (not isinstance(uploaded, list) or any(type(i) is not int or not 1 <= i <= len(parts) for i in uploaded)
                or saved.get('action_parts') != action_parts or saved.get('parts') != parts):
            return False, 'Trạng thái loạt Action Story AI đã thay đổi. Kiểm tra lại trước khi đăng.'
        already_done = set(uploaded)
    else:
        already_done = _load_uploaded_part_indices(manifest_path)
        caption_text, title = _load_upload_text(caption_text, manifest_path, job_id)
    driver = _attach_selenium(debug_addr, driver_path)
    total = len(parts)
    uploaded_ok = 0
    try:
        opened_tab2 = False
        for idx, mp4_path in enumerate(parts, start=1):
            if idx in already_done:
                _emit(log_cb, f"♻️ [Chống Dis] Part {idx}/{total} đã đăng thành công trước đó → Bỏ qua, đăng tiếp Part sau!")
                uploaded_ok += 1
                continue
            abs_mp4 = str(Path(mp4_path).resolve())
            if not os.path.isfile(abs_mp4):
                return False, f"Thiếu file Part #{idx}: {abs_mp4}"

            _emit(log_cb, f"📤 [TikTok Studio] Đang mở Tab 2 trang đăng Part {idx}/{total}: {Path(abs_mp4).name}...")
            if not opened_tab2:
                tab_ok, tab_msg = _ensure_tiktok_upload_tab(
                    driver,
                    country_code=country_code,
                    require_vpn_guard=require_vpn_guard,
                    log_cb=log_cb,
                )
                if not tab_ok:
                    return False, tab_msg
                opened_tab2 = True
            else:
                _navigate_next_part_to_upload(driver, idx, log_cb=log_cb)

            cur_url = (driver.current_url or "").lower()
            if "/login" in cur_url:
                return False, "Nick TikTok chưa đăng nhập trên GPM Profile này (/login)."

            if action_parts is not None:
                from core import cancel_manager
                from core.action_story_output import verify_action_mp4

                cancel_manager.check_cancelled()
                entry = action_parts[idx - 1]
                path = Path(abs_mp4)
                if (entry['index'] != idx or entry['path'] != abs_mp4 or path.stat().st_size != entry['size']
                        or path.stat().st_mtime_ns != entry['mtime_ns']):
                    return False, f'Part {idx} đã thay đổi sau khi duyệt. Cần kiểm tra lại.'
                verify_action_mp4(path, entry['expected_sec'])
                caption_text = entry['caption']
                title = entry.get('title', '')
            part_cap = _caption_for_part(caption_text, title, idx, total)

            if on_last_part and all(i in already_done for i in range(idx + 1, total + 1)):
                on_last_part()
            ok_p, msg_p = _autott_upload_and_post_part(driver, abs_mp4, part_cap, idx, total, log_cb=log_cb)
            if not ok_p:
                return False, msg_p

            _record_successful_post(manifest_path, idx, db, job_id, log_cb)
            if action_parts is not None and idx not in _load_uploaded_part_indices(manifest_path):
                return False, f'Part {idx} đã đăng nhưng không lưu được trạng thái. Kiểm tra trước khi thử lại.'
            uploaded_ok += 1
            _emit(log_cb, f"✅ [TikTok Studio] Hoàn tất đăng Part {idx}/{total}!")

        return True, f"Đã đăng thành công {uploaded_ok}/{total} Part lên TikTok Studio!"
    finally:
        try:
            driver.quit()
        except Exception:
            pass


def auto_upload_job_parts(
    db: BKTDatabase,
    account: dict[str, Any],
    parts: list[str],
    caption_text: str,
    gpm_api_url: str,
    expressvpn_cli: str = "",
    part_delay_sec: int = DEFAULT_PART_DELAY_SEC,  # Accepted for older callers, ignored.
    chrome_scale: float = 0.80,
    hide_desktop2: bool = False,
    manifest_path: Path | None = None,
    log_cb: Callable[[str], None] | None = None,
    action_parts: list[dict[str, Any]] | None = None,
    job_id: int = 0,
    on_last_part: Callable[[], None] | None = None,
) -> tuple[bool, str]:
    """Full Phase-3 Auto-Up orchestration: Sticky ExpressVPN -> Compact/Hidden GPM Profile -> TikTok Studio -> Clean Close."""
    acc_id = int(account["id"])
    acc_name = str(account.get("name") or f"Acc#{acc_id}")

    # 1. Connect Sticky ExpressVPN
    vpn_ok, vpn_info = connect_sticky_vpn(db, acc_id, expressvpn_cli=expressvpn_cli, log_cb=log_cb)
    if not vpn_ok:
        return False, f"Lỗi VPN ({acc_name}): {vpn_info}"

    # 2. Resolve & start GPM Profile
    gpm_id = resolve_gpm_profile_id(gpm_api_url, str(account.get("gpm_profile_id") or ""), account_name=acc_name)
    if not gpm_id:
        if vpn_info:
            disconnect_expressvpn_and_clean(expressvpn_cli=expressvpn_cli, log_cb=log_cb)
        return False, f"Nick '{acc_name}' chưa có GPM Profile ID — hãy điền ở Tab Nick TikTok BKT."

    dbg_addr, drv_path = start_gpm_profile(
        gpm_api_url,
        gpm_id,
        log_cb=log_cb,
        win_scale=chrome_scale,
        hide_desktop2=hide_desktop2,
    )
    try:
        return upload_parts_via_tiktok_studio(
            db=db,
            job_id=job_id,
            debug_addr=dbg_addr,
            driver_path=drv_path,
            parts=parts,
            caption_text=caption_text,
            country_code=str(account.get("country") or "US"),
            require_vpn_guard=bool(vpn_info),
            action_parts=action_parts,
            manifest_path=manifest_path,
            log_cb=log_cb,
            on_last_part=on_last_part,
        )
    finally:
        close_gpm_profile(gpm_api_url, gpm_id)
        _emit(log_cb, f"🔒 [GPM] Đã đóng Profile '{acc_name}' an toàn.")
        if vpn_info:
            disconnect_expressvpn_and_clean(expressvpn_cli=expressvpn_cli, log_cb=log_cb)


class StreamingTikTokUploader:
    """AutoTT-style parallel uploader: pre-warms Sticky ExpressVPN + GPM Chrome on TikTok Studio while GPU renders Part 1,
    then uploads each Part IMMEDIATELY as GPU finishes it (parallel Render + Upload!).
    """

    def __init__(
        self,
        db: BKTDatabase,
        account: dict[str, Any],
        caption_text: str,
        gpm_api_url: str,
        expressvpn_cli: str = "",
        part_delay_sec: int = DEFAULT_PART_DELAY_SEC,  # Accepted for older callers, ignored.
        log_cb: Callable[[str], None] | None = None,
        chrome_scale: float = 0.80,
        hide_desktop2: bool = False,
        job_id: int = 0,
        on_last_part: Callable[[], None] | None = None,
    ):
        import queue
        import threading

        self.db = db
        self.job_id = job_id
        self.on_last_part = on_last_part
        self.account = account
        self.caption_text = caption_text
        self.gpm_api_url = gpm_api_url
        self.expressvpn_cli = expressvpn_cli
        self.log_cb = log_cb
        self.chrome_scale = max(0.4, min(1.0, float(chrome_scale or 0.80)))
        self.hide_desktop2 = bool(hide_desktop2)
        self._q: queue.Queue[tuple[int, int, str] | None] = queue.Queue()
        self._abort = threading.Event()
        self._thread: threading.Thread | None = None
        self.ok: bool = False
        self.message: str = ""
        self.uploaded_count: int = 0

    def start_prewarm(self) -> None:
        import threading

        self._thread = threading.Thread(target=self._run_loop, name="V2StreamingUpload", daemon=True)
        self._thread.start()

    def push_part(self, part_idx: int, total_parts: int, mp4_path: str) -> None:
        _emit(self.log_cb, f"📨 [Cuốn Chiếu] Part {part_idx}/{total_parts} render xong → Đẩy ngay sang Chrome đang chờ sẵn!")
        self._q.put((part_idx, total_parts, mp4_path))

    def abort(self) -> None:
        self._abort.set()
        self._q.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=15)

    def finish_and_wait(self) -> tuple[bool, str]:
        self._q.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join()
        return self.ok, self.message

    def _upload_single_part(self, driver, mp4_path: str, idx: int, total: int, already_on_upload_page: bool) -> tuple[bool, str]:
        from selenium.webdriver.common.by import By
        from selenium.webdriver.common.keys import Keys
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC

        abs_mp4 = str(Path(mp4_path).resolve())
        if not os.path.isfile(abs_mp4):
            return False, f"Thiếu file Part #{idx}: {abs_mp4}"

        cur_url = (driver.current_url or "").lower()
        if "/login" in cur_url:
            return False, "Nick TikTok chưa đăng nhập trên GPM Profile này (/login)."

        # A slow form can finish loading after the initial readiness check times out.
        if not already_on_upload_page and "tiktokstudio/upload" in cur_url:
            try:
                already_on_upload_page = bool(driver.execute_script(_UPLOAD_INPUT_READY_SCRIPT))
            except Exception:
                pass
        # The tab can also redirect back to Content while the renderer is working.
        if not already_on_upload_page or ("tiktok.com/" in cur_url and "tiktokstudio/upload" not in cur_url):
            _navigate_next_part_to_upload(driver, idx, log_cb=self.log_cb, abort_ev=self._abort)
            if "/login" in (driver.current_url or "").lower():
                return False, "Nick TikTok chưa đăng nhập trên GPM Profile này (/login)."
        if self._abort.is_set():
            return False, "Đã dừng theo yêu cầu."

        # Detect crashed / blank page and auto-reload once
        body_len = driver.execute_script("return (document.body && document.body.innerText || '').trim().length;") or 0
        if body_len < 15:
            _emit(self.log_cb, "🔄 [TikTok Studio] Trang tải trắng/chậm → Tự reload 1 lần...")
            driver.refresh()
            time.sleep(4.5)

        # Detect Captcha / Verify gate early
        has_cap = driver.execute_script(
            "const t=(document.body && document.body.innerText || '').toLowerCase();"
            "return !!(document.querySelector('#captcha_container, .captcha-verify-container, iframe[src*=\"captcha\"]') "
            "|| t.includes('verify to continue') || t.includes('drag the slider'));"
        )
        if has_cap:
            return False, "TikTok yêu cầu xác minh Captcha — đã dừng an toàn để bạn xử lý trên GPM."

        caption, title = _load_upload_text(
            self.caption_text, Path(mp4_path).parent / "manifest.json", self.job_id
        )
        part_cap = _caption_for_part(caption, title, idx, total)

        ok_p, msg_p = _autott_upload_and_post_part(
            driver, abs_mp4, part_cap, idx, total, log_cb=self.log_cb, abort_ev=self._abort
        )
        if not ok_p:
            return False, msg_p

        _record_successful_post(Path(mp4_path).parent / "manifest.json", idx, self.db, self.job_id, self.log_cb)
        _emit(self.log_cb, f"✅ [TikTok Studio] Hoàn tất đăng Part {idx}/{total}!")
        return True, "OK"

    def _run_loop(self) -> None:
        acc_id = int(self.account["id"])
        acc_name = str(self.account.get("name") or f"Acc#{acc_id}")
        acc_country = str(self.account.get("country") or "US").strip().upper()
        gpm_id = ""
        driver = None
        vpn_connected_node = ""
        try:
            vpn_ok, vpn_info = connect_sticky_vpn(self.db, acc_id, expressvpn_cli=self.expressvpn_cli, log_cb=self.log_cb)
            if not vpn_ok:
                self.ok, self.message = False, f"Lỗi VPN ({acc_name}): {vpn_info}"
                return
            vpn_connected_node = vpn_info

            gpm_id = resolve_gpm_profile_id(self.gpm_api_url, str(self.account.get("gpm_profile_id") or ""), account_name=acc_name)
            if not gpm_id:
                self.ok, self.message = False, f"Nick '{acc_name}' chưa có GPM Profile ID."
                return

            dbg_addr, drv_path = start_gpm_profile(
                self.gpm_api_url,
                gpm_id,
                log_cb=self.log_cb,
                win_scale=self.chrome_scale,
                hide_desktop2=self.hide_desktop2,
            )
            driver = _attach_selenium(dbg_addr, drv_path)

            _emit(self.log_cb, f"🌐 [Cuốn Chiếu] Đang mở Tab 2 sạch → IP Guard → TikTok Studio cho nick '{acc_name}' (canh sẵn đợi Part 1)...")
            tab_ok, tab_msg = _ensure_tiktok_upload_tab(
                driver,
                country_code=acc_country,
                require_vpn_guard=bool(vpn_connected_node),
                log_cb=self.log_cb,
            )
            if not tab_ok:
                self.ok, self.message = False, f"{tab_msg} ('{acc_name}')"
                return

            upload_page_ready = True
            total_expected = 0
            while not self._abort.is_set():
                # The renderer queues only finished MP4s. A ready part needs no cooldown.
                item = self._q.get()
                if item is None or self._abort.is_set():
                    break
                p_idx, p_total, mp4_path = item
                total_expected = max(total_expected, p_total)
                # Chống đăng trùng khi chạy tiếp sau đứt mạng: Part nào đã đăng thành công (ghi trong manifest.json) thì bỏ qua
                already_done = _load_uploaded_part_indices(Path(mp4_path).parent / "manifest.json")
                if p_idx in already_done:
                    _emit(self.log_cb, f"♻️ [Chống Dis] Part {p_idx}/{p_total} đã đăng thành công trước đó → bỏ qua, chờ Part kế tiếp!")
                    self.uploaded_count += 1
                    continue
                next_idx = next((i for i in range(p_idx + 1, p_total + 1) if i not in already_done), None)
                if next_idx is None and self.on_last_part and not self._abort.is_set():
                    self.on_last_part()
                ok_p, msg_p = self._upload_single_part(driver, mp4_path, p_idx, p_total,
                                                      already_on_upload_page=upload_page_ready)
                if not ok_p:
                    self.ok, self.message = False, msg_p
                    return
                self.uploaded_count += 1
                # Load the next form after confirmed success, before blocking on the renderer.
                # Only push_part can release the next file for upload.
                if next_idx is not None and not self._abort.is_set():
                    upload_page_ready = _navigate_next_part_to_upload(
                        driver, next_idx, log_cb=self.log_cb, abort_ev=self._abort,
                    )
                    if upload_page_ready:
                        _emit(self.log_cb, f"✅ [Cuốn Chiếu] Trang Upload đã sẵn sàng cho Part {next_idx}/{p_total}.")
                    elif not self._abort.is_set():
                        _emit(self.log_cb, f"[Cuốn Chiếu] Trang Upload chưa sẵn sàng, sẽ kiểm tra lại khi nhận Part {next_idx}/{p_total}.")

            if self._abort.is_set():
                self.ok, self.message = False, "Đã hủy phiên upload do quá trình render dừng."
            elif self.uploaded_count > 0:
                self.ok, self.message = True, f"Đã đăng cuốn chiếu thành công {self.uploaded_count}/{max(1, total_expected)} Part!"
            else:
                self.ok, self.message = False, "Không nhận được Part MP4 nào để đăng."
        except Exception as exc:
            self.ok, self.message = False, f"Lỗi Auto-Up cuốn chiếu: {exc}"
        finally:
            # Thứ tự bắt buộc giống AutoTT: 1) Đóng Selenium + Chrome GPM -> 2) Tắt ExpressVPN -> 3) Xóa Registry mạng ảo + Flush DNS
            if driver is not None:
                try:
                    driver.quit()
                except Exception:
                    pass
            if gpm_id:
                close_gpm_profile(self.gpm_api_url, gpm_id)
                _emit(self.log_cb, f"🔒 [GPM] Đã đóng Profile '{acc_name}' an toàn.")
            if vpn_connected_node:
                disconnect_expressvpn_and_clean(expressvpn_cli=self.expressvpn_cli, log_cb=self.log_cb)
