"""ReviewVideo Pro V2 — End-to-End Background Worker (AI Pipeline -> Direct GPU MP4 Render -> Auto-Up TikTok).

Zero CapCut PC required:
1. Runs `ReviewPipeline` (`review` | `condense` | `documentary`) to produce master video + SRT + TikTok title/hashtags.
2. Runs `render_v2_final_parts` (GPU `h264_nvenc` / auto-fallback CPU) to burn the account's exact CapCut Frame,
   5-mode Canvas Background, 8-Color HSL Smart HDR 3D LUT, Title Pill, and Word-Pop Karaoke `.ass` subtitles into MP4 Parts.
3. If `auto_upload=True` (`mp4_auto_up`), connects account's Sticky ExpressVPN node, opens GPM Profile,
   and uploads all Parts to TikTok Studio (same-day publish), then marks the SQLite job COMPLETED strictly.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from PySide6.QtCore import QThread, Signal

from core import cancel_manager, post_status
from core.config_manager import load_config, save_config
from core.downloader_processor import DownloaderProcessor, MembersOnlyVideoError
from core.fast_chop_source import SourcePrefetch, prepare_fast_chop_source
from core.source_language import allow_subtitles, source_language
from review_engine.title_hook_ai import generate_viral_post_pack
from core.v2_auto_uploader import StreamingTikTokUploader, auto_upload_job_parts, load_saved_upload_caption
from core.v2_frame_sub_renderer import (
    MIN_BKT_UPLOAD_SEC, _parse_srt_to_cues, _probe_video_info, compute_fast_chop_ranges,
    prepare_frame_assets, render_v2_final_parts,
)
from core.bkt_db import BKTDatabase
from review_engine.ai_preflight import plan_routes
from review_engine.review_features import CURRENT_MODE, analysis_enabled


def _safe_slug(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("_")
    return (s[:max_len] or "video").strip("_")


def preflight_ai_route_for_job(
    pipe: Any, ai_backend: str, log_line: Any = None, force: bool = True,
    require_vision: bool = True,
):
    """Kiểm tra AI thật đầu job, chọn route TEXT/VISION và khóa cho cả job.

    - Auto: chỉ thử AI tiếp theo nếu AI đang chọn lỗi. Job mới thử lại từ đầu.
    - Strict: chỉ route tới AI đã chọn; nếu chết thì raise ngay trước khi tải/gọi AI.
    Trả về RouteSession đã gắn vào pipe.llm, hoặc None để thử trực tiếp khi gọi AI.
    """
    emit = log_line if callable(log_line) else (lambda *_a, **_k: None)
    llm = getattr(pipe, "llm", None)
    try:
        route_session = plan_routes(force=force, require_vision=require_vision)
    except InterruptedError:
        raise
    except Exception as pf_exc:
        emit(
            f"⚠️ [AI Preflight] Không chạy được kiểm tra AI ({pf_exc}) — sẽ thử trực tiếp AI đã chọn."
        )
        try:
            if llm is not None:
                llm.set_route_session(None)
        except Exception:
            pass
        return None
    if route_session is None:
        return None
    for _pf_line in route_session.summary_lines():
        emit(_pf_line)
    if not route_session.ok:
        raise RuntimeError(
            f"AI Preflight thất bại trước khi xử lý video: "
            f"{route_session.error or 'không có route TEXT/VISION khả dụng'}"
        )
    try:
        if llm is not None:
            llm.set_route_session(route_session, backend=ai_backend)
    except Exception as route_exc:
        emit(
            f"⚠️ [AI Preflight] Không gắn được route vào pipeline ({route_exc}) — sẽ thử trực tiếp AI đã chọn."
        )
        try:
            if llm is not None:
                llm.set_route_session(None)
        except Exception:
            pass
        return None
    return route_session


class _QtLogHandler(logging.Handler):
    def __init__(self, emit_fn):
        super().__init__()
        self._emit_fn = emit_fn

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._emit_fn(msg)
        except Exception:
            pass


class V2PipelineWorker(QThread):
    """Processes pending SQLite jobs sequentially: AI Master -> GPU NVENC Framed MP4 -> Sticky VPN + GPM Auto-Up."""

    log_line = Signal(str)
    queue_changed = Signal()
    finished_all = Signal(str)

    def __init__(
        self,
        db: BKTDatabase,
        v2_settings: dict[str, Any],
        output_root: Path,
        auto_upload: bool = True,
        parent=None,
        job_source_filter: str | None = None,
        deferred_accounts: set[int] | None = None,
        allowed_job_ids: set[int] | None = None,
        deferred_job_ids: set[int] | None = None,
    ):
        super().__init__(parent)
        self.db = db
        self.v2_settings = dict(v2_settings or {})
        self.output_root = Path(output_root)
        self.auto_upload = bool(auto_upload)
        self.job_source_filter = str(job_source_filter or "").strip() or None
        self.deferred_accounts = deferred_accounts
        self.allowed_job_ids = allowed_job_ids
        self.deferred_job_ids = deferred_job_ids
        self._stop_flag = False
        self.current_job_id: int = 0
        self._aborted_job_ids: set[int] = set()
        self._active_streamer: StreamingTikTokUploader | None = None
        self._download_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ChopPrefetch")
        self._prefetch: SourcePrefetch | None = None

    def cancel_single_job(self, job_id: int) -> bool:
        """Hủy tức thì 1 bài đang chạy khi người dùng xóa bài đó khỏi danh sách hàng đợi (không làm sập hàng đợi)."""
        import threading

        jid = int(job_id)
        self._aborted_job_ids.add(jid)
        ahead = self._prefetch
        if ahead and ahead.job_id == jid:
            ahead.stop.set()
        if jid == self.current_job_id:
            try:
                cancel_manager.request_cancel()
            except Exception:
                pass
            st = self._active_streamer
            if st is not None:
                threading.Thread(target=st.abort, daemon=True).start()
            self.log_line.emit(f"🗑️ [Xóa Job #{jid}] Đã ngắt ngay tiến trình đang chạy để nhận config mới khi thêm lại!")
            return True
        return False

    def request_stop(self) -> None:
        self._stop_flag = True
        ahead = self._prefetch
        if ahead:
            ahead.stop.set()
        try:
            cancel_manager.request_cancel()
        except Exception:
            pass
        st = self._active_streamer
        if st is not None:
            import threading
            threading.Thread(target=st.abort, daemon=True).start()
        self.log_line.emit("⏹️ Đã gửi yêu cầu dừng hàng đợi sau tác vụ hiện tại...")

    def _next_job(self, *, preview_only=False):
        return self.db.claim_next_pending_job(
            os.getpid(), self.job_source_filter, self.deferred_accounts,
            allowed_job_ids=self.allowed_job_ids,
            deferred_job_ids=(self.deferred_job_ids or set()) | self._aborted_job_ids,
            enforce_group_daily=self.auto_upload, preview_only=preview_only,
        )

    def _job_motif(self, job, account):
        channel_id = job.get("channel_id") or account.get("channel_id")
        channel = self.db.get_channel(int(channel_id)) if channel_id else None
        config = channel["config"] if channel else account["config"]
        mode = str(config.get("work_mode") or job.get("work_mode") or "review").strip().lower()
        return config, mode, channel["name"] if channel else "Motip Nick"

    def _prefetch_next_source(self):
        """Invoked by the uploader only when it reaches the last unposted Part."""
        if self._stop_flag or self._prefetch or cancel_manager.is_cancelled():
            return
        try:
            job = self._next_job(preview_only=True)
            if not job:
                return
            account = self.db.get_account(job["account_id"])
            if not account or self._job_motif(job, account)[1] != "fast_chop":
                return
            jid = int(job["id"])
            url = str(job["source_url"]).strip()
            root = self.output_root / "_fast_chop_tmp"
            if (root / f"job_{jid}" / "source_original_1080p.mp4").exists():
                return
            # Probing a previous render belongs to the worker, never to the upload thread.
            if job.get("output_dir") or job.get("mp4_parts_json") not in (None, "", "[]"):
                return
            if self._stop_flag or jid in self._aborted_job_ids or cancel_manager.is_cancelled():
                return
            self.log_line.emit(f"📥 [Băm Nhanh] Đang đăng Part cuối · tải trước nguồn Job #{jid}.")
            self._prefetch = SourcePrefetch(self._download_pool, root, jid, url, self.log_line.emit)
        except Exception as exc:
            self.log_line.emit(f"⚠️ [Băm Nhanh] Bỏ qua tải trước ({type(exc).__name__}).")

    def _discard_prefetch(self):
        if self._prefetch:
            self._prefetch.discard()
            self._prefetch = None

    def _chop_download(self, job, raw_mp4, on_metadata, on_audio):
        url = str(job["source_url"]).strip()
        ahead = self._prefetch
        if ahead and (ahead.job_id != job["id"] or ahead.url != url):
            self._discard_prefetch()
        elif ahead:
            self._prefetch = None
            try:
                info = ahead.take(raw_mp4, on_metadata)
                self.log_line.emit(f"⚡ [Băm Nhanh] Dùng nguồn đã tải trước của Job #{ahead.job_id}.")
                return info
            except MembersOnlyVideoError:
                raise
            except Exception as exc:
                cancel_manager.check_cancelled()
                self.log_line.emit(f"⚠️ [Băm Nhanh] Tải trước lỗi ({type(exc).__name__}), tải lại nguồn.")
        return prepare_fast_chop_source(
            url, raw_mp4, log=self.log_line.emit, on_metadata_ready=on_metadata, on_audio_ready=on_audio,
        )

    def _prepare_fast_chop(self, llm, job, cfg, raw_mp4, speed):
        """Start independent work as soon as the selected streams are known."""
        split = dict(
            split_parts=int(cfg.get("split_parts") or 0), speed=speed,
            trim_start_sec=float(cfg.get("trim_start_sec", 5) or 0.0),
            trim_end_sec=float(cfg.get("trim_end_sec", 10) or 0.0),
        )
        llm.set_route_session(None)
        started = time.monotonic()
        with (TemporaryDirectory(dir=raw_mp4.parent, prefix="cuts_") as cut_dir,
              ThreadPoolExecutor(max_workers=3, thread_name_prefix="ChopPrep") as pool):
            frame = pool.submit(prepare_frame_assets, cfg["frame_sub"], raw_mp4.parent / "frame")
            tag_request = title_images = early_cuts = None
            selected = {}

            def make_tags(title, language):
                return generate_viral_post_pack(
                    llm=llm, job_dir=raw_mp4.parent, source_title=title, source_language=language,
                )

            def draw_titles(title, duration):
                # Only estimate the count; silence detection needs the audio stream.
                count = len(compute_fast_chop_ranges(total_dur=duration, **split))
                frame.result().prepare_title(title, count)

            def metadata_ready(metadata):
                nonlocal tag_request, title_images, selected, early_cuts
                selected = metadata
                early_cuts = None
                title = str(metadata.get("title") or "").strip()
                if not title or tag_request is not None:
                    return
                key = (title, source_language(metadata))
                tag_request = (key, pool.submit(copy_context().run, make_tags, *key))
                duration = float(metadata.get("duration") or 0)
                if duration > 0:
                    title_images = pool.submit(draw_titles, title, duration)
                self.log_line.emit("⚡ [Băm Nhanh] Đang chuẩn bị hashtag AI và khung hình song song.")

            def audio_ready(filename, track):
                nonlocal early_cuts
                early_cuts = None
                duration = float(selected.get("duration") or track.get("duration") or 0)
                if duration <= 0:
                    return
                # yt-dlp removes this track after muxing. Link it without copying audio bytes.
                audio = Path(cut_dir) / Path(filename).name
                try:
                    audio.hardlink_to(filename)
                except OSError:
                    return  # Retry the scan on the merged MP4.
                task = pool.submit(compute_fast_chop_ranges, total_dur=duration, src_path=audio, **split)
                early_cuts = (duration, source_language(selected), task)

            info = self._chop_download(
                job, raw_mp4, metadata_ready, audio_ready if split["split_parts"] != 1 else None,
            )
            cancel_manager.check_cancelled()
            title = str(info.get("title") or "").strip()
            if not title and not job.get("output_dir"):
                title = str(job.get("title") or "").strip()
            if not title:
                metadata = DownloaderProcessor.get_video_info(str(job["source_url"]).strip())
                title = str(metadata.get("title") or "").strip()
            if not title:
                raise RuntimeError("Thiếu tiêu đề gốc của video nguồn.")
            language = source_language(info)
            duration = float(info.get("duration") or DownloaderProcessor.probe_duration_sec(str(raw_mp4)) or 0)
            if tag_request is None:
                metadata_ready(dict(info, title=title, duration=0))
            if early_cuts and early_cuts[:2] == (duration, language):
                ranges = early_cuts[2].result()
            else:
                ranges = compute_fast_chop_ranges(total_dur=duration, src_path=raw_mp4, **split)

            # A retry can select different audio. Only the final source determines the published tags.
            tag_key, pending_tags = tag_request
            pack = pending_tags.result()
            if tag_key != (title, language):
                cancel_manager.check_cancelled()
                pack = make_tags(title, language)
            if title_images:
                title_images.result()
            assets = frame.result()
        cancel_manager.check_cancelled()
        self.log_line.emit(
            f"🗣️ [Băm Nhanh] Tắt phụ đề · tiếng gốc: {language or 'chưa rõ'} · tiêu đề nguồn: {title}"
        )
        label = "1 Part" if len(ranges) == 1 else f"{len(ranges)} Part, tìm khoảng nghỉ âm thanh quanh mốc chia đều"
        self.log_line.emit(
            f"✂️ [Băm Nhanh] Chuẩn bị {time.monotonic() - started:.1f}s · Tổng {duration:.1f}s → {label}: "
            + " | ".join(f"P{i}({a:.1f}s–{b:.1f}s nguồn · {(b-a)/speed:.1f}s sau tốc độ)"
                         for i, (a, b) in enumerate(ranges, 1))
        )
        return title, self._clean_hashtags(pack["hashtags"]), ranges, assets

    def _sync_runtime_ai_config(self) -> str:
        """Read the GUI backend. Each AI request receives its own current AGY model."""
        cfg = load_config()
        ck_v2 = Path(__file__).resolve().parent.parent / "data" / "youtube_cookies.txt"
        if ck_v2.is_file() and ck_v2.stat().st_size > 100:
            if str(cfg.get("youtube_cookie_file") or "") != str(ck_v2):
                cfg["youtube_cookie_file"] = str(ck_v2)
                save_config(cfg)
        return str(cfg.get("ai_backend") or "agy").strip().lower()

    @staticmethod
    def _clean_hashtags(raw_tags: Any) -> str:
        if isinstance(raw_tags, (list, tuple)):
            return " ".join(str(x).strip() for x in raw_tags if str(x).strip())
        s = str(raw_tags or "").strip()
        if s.startswith("[") and s.endswith("]"):
            found = re.findall(r"#[^\s'\",\]\[]+", s)
            if found:
                return " ".join(found)
        return s

    def _extract_caption_parts(self, pipe_res: dict[str, Any]) -> tuple[str, str]:
        title = str(pipe_res.get("tiktok_title") or pipe_res.get("title") or "").strip()
        tags = self._clean_hashtags(pipe_res.get("tiktok_hashtags") or pipe_res.get("hashtags") or "")
        cap = str(pipe_res.get("tiktok_caption") or "").strip()
        if not title and cap:
            title = re.sub(r"\s+#\S+", "", cap).strip()
        if not tags and cap and "hashtags" not in pipe_res and "tiktok_hashtags" not in pipe_res:
            found = re.findall(r"#\S+", cap)
            tags = " ".join(found)
        return title, tags

    @staticmethod
    def _find_existing_rendered_parts(job: dict[str, Any]) -> tuple[list[str], str]:
        """Anti-disconnect checkpoint: detect already-rendered MP4 Parts on disk so retries NEVER re-run AI/GPU!"""
        import json as _json

        out_dir = str(job.get("output_dir") or "").strip()
        parts: list[str] = []
        raw_json = str(job.get("mp4_parts_json") or "").strip()
        if raw_json:
            try:
                parsed = _json.loads(raw_json)
                if isinstance(parsed, list):
                    for p in parsed:
                        ps = str(p).strip()
                        if ps and os.path.isfile(ps) and os.path.getsize(ps) > 50_000:
                            parts.append(ps)
            except Exception:
                pass
        if not parts and out_dir and os.path.isdir(out_dir):
            for fp in sorted(Path(out_dir).glob("*.mp4")):
                if fp.is_file() and fp.stat().st_size > 50_000:
                    parts.append(str(fp))
        if parts:
            # Chốt chặn BKT: Không bao giờ dùng lại các Part cũ bị cắt lỗi dưới 1 phút (< 60.5s)!
            for ps in parts:
                _w, _h, d_sec = _probe_video_info(ps)
                if 0.1 < d_sec < MIN_BKT_UPLOAD_SEC:
                    return [], ""
        if parts:
            # Chốt chặn "hoàn tất khống": nếu manifest.json ghi kế hoạch nhiều Part hơn số MP4 đang có trên đĩa
            # → lần render trước bị đứt giữa chừng, phải render lại thay vì nhảy thẳng sang đăng rồi đánh dấu COMPLETED.
            expected_total = 0
            for cand_dir in {Path(p).parent for p in parts}:
                mp = cand_dir / "manifest.json"
                if not mp.is_file():
                    continue
                try:
                    man_obj = _json.loads(mp.read_text(encoding="utf-8"))
                    if isinstance(man_obj, dict) and int(man_obj.get("job_id") or 0) in (0, int(job.get("id") or 0)):
                        expected_total = int(man_obj.get("total_parts") or 0)
                except Exception:
                    expected_total = 0
                break
            if expected_total > 1 and len(parts) < expected_total:
                return [], ""
        if parts and not out_dir:
            out_dir = str(Path(parts[0]).parent)
        return parts, out_dir

    def _find_master_and_srt(self, pipe_res: dict[str, Any]) -> tuple[str, str]:
        mp4 = str(pipe_res.get("output_mp4") or pipe_res.get("final_mp4") or "").strip()
        srt = str(pipe_res.get("srt_path") or pipe_res.get("output_srt") or "").strip()
        if mp4 and os.path.isfile(mp4):
            if not srt:
                cand = str(Path(mp4).with_suffix(".srt"))
                if os.path.isfile(cand):
                    srt = cand
            return mp4, srt
        # Fallback: scan result output folder for newest mp4
        out_dir = str(pipe_res.get("output_dir") or "").strip()
        if out_dir and os.path.isdir(out_dir):
            mp4s = sorted(Path(out_dir).glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            if mp4s:
                mp4 = str(mp4s[0])
                srts = sorted(Path(out_dir).glob("*.srt"), key=lambda p: p.stat().st_mtime, reverse=True)
                if srts:
                    srt = str(srts[0])
        return mp4, srt

    def _run_action_story_job(self, pipe, job: dict, acc: dict, cfg: dict, do_upload: bool) -> None:
        from core.action_story_output import (ActionStoryRevisionRequired, action_checkpoint, action_settings,
                                              read_manifest, settings_key)
        from core.review_soundtrack import story_settings
        from review_engine.action_story import request_revision
        from review_engine.action_story_source import check_final_frames

        if cfg.get('export_mode') == 'capcut_draft':
            raise ValueError('Action Story AI cần MP4 để kiểm tra thời lượng. Hãy chọn xuất MP4 trong Motip.')
        jid, aid = int(job['id']), int(job['account_id'])
        source = job['source_url'].strip()
        if not source or len(source.splitlines()) != 1:
            raise ValueError('Mỗi việc Action Story AI cần đúng một video nguồn.')
        settings = action_settings(source, cfg)
        count = settings['split_parts']
        folder = (self.output_root / _safe_slug(acc['name'], 32) / f"job_{jid}_story_{settings_key(settings)}").resolve()
        if job.get('output_dir'):
            previous = Path(job['output_dir']).resolve()
            old = read_manifest(previous)
            if old.get('work_mode') == 'action_story' and old.get('settings') == settings:
                folder = previous
            elif old.get('uploaded_parts'):
                raise RuntimeError('Loạt đã đăng một phần. Khôi phục Motip cũ để tiếp tục đúng kế hoạch.')
        audio_mix = story_settings(cfg)
        manifest = action_checkpoint(folder, jid, aid, settings, audio_mix=audio_mix)
        if manifest.get('uploaded_parts') and manifest.get('audio_mix') != audio_mix:
            self.log_line.emit('🎧 Action Story AI · Giữ bản âm thanh của loạt đã đăng một phần.')
        resume = len(manifest['parts'])
        if job.get('_watch_upload_only') and resume < count:
            raise RuntimeError('Không đủ MP4 đã lưu để đăng tiếp bài Canh. Muốn render lại, hãy dán link thủ công.')
        self.db.update_job_stage(jid, 'rendering', output_dir=str(folder), mp4_parts=manifest['parts'])
        self.queue_changed.emit()
        self.log_line.emit(f"🎬 Action Story AI · {count} Part ở {settings['final_speed']:.2f}×. "
                           f"Đã kiểm tra lại {resume} tệp, mỗi tệp phải dài hơn 01:30.")
        if resume < count:
            preflight_ai_route_for_job(pipe, self._sync_runtime_ai_config(), self.log_line.emit,
                                       force=True, require_vision=True)
        for _ in range(1 + 2 * (count - resume)):
            if resume >= count:
                break
            cancel_manager.check_cancelled()
            try:
                parts = pipe.run_action_story_parts(source, cfg, folder, resume_count=resume)
            except ActionStoryRevisionRequired as exc:
                # The master check already recorded the failed Part and its repair request.
                self.log_line.emit(f'Action Story AI · Sửa thời lượng bản dựng. {exc}')
                continue
            if len(parts) != count or any(p['part_index'] != i for i, p in enumerate(parts, 1)):
                raise RuntimeError('Kế hoạch Action Story AI sai số lượng hoặc thứ tự Part.')
            for part in parts[resume:]:
                cancel_manager.check_cancelled()
                self.log_line.emit(f"🎨 Đóng khung Part {part['part_index']}/{count}, giữ nguyên tốc độ bản dựng.")
                try:
                    render_v2_final_parts(
                        source_mp4=part['output_mp4'], output_dir=folder, frame_cfg=cfg.get('frame_sub') or {},
                        title_text=part['title'], hashtags_text=self._clean_hashtags(part['hashtags']),
                        srt_path=part['srt_path'], word_cues=part['word_cues'], job_id=jid, account_id=aid,
                        action_manifest=manifest, action_expected_sec=part['expected_sec'],
                        action_visual_check=lambda path: check_final_frames(pipe.llm, path, part))
                except ActionStoryRevisionRequired as exc:
                    request_revision(folder, part['part_index'], exc)
                    self.log_line.emit(f'Action Story AI · Sửa lại Part {part["part_index"]}. {exc}')
                    resume = len(manifest['parts'])
                    break
                self.db.update_job_stage(jid, 'rendering', mp4_parts=manifest['parts'],
                                         title=manifest['title'], hashtags=manifest['hashtags'])
                self.queue_changed.emit()
            else:
                break

        cancel_manager.check_cancelled()
        if len(manifest['parts']) != count:
            raise RuntimeError('Chưa đủ MP4 Action Story AI đã kiểm tra.')
        self.db.update_job_stage(jid, 'uploading' if do_upload else 'rendered', title=manifest['title'],
                                 hashtags=manifest['hashtags'], mp4_parts=manifest['parts'])
        self.queue_changed.emit()
        if do_upload:
            ok, msg = auto_upload_job_parts(
                db=self.db, job_id=jid, account=acc, parts=manifest['parts'], caption_text=manifest['caption'],
                gpm_api_url=str(self.v2_settings.get('gpm_api_url') or 'http://127.0.0.1:13600'),
                expressvpn_cli=str(self.v2_settings.get('expressvpn_cli') or ''),
                chrome_scale=float(self.v2_settings.get('chrome_scale') or 0.8),
                hide_desktop2=bool(self.v2_settings.get('hide_chrome_desktop2', False)),
                manifest_path=folder / 'manifest.json', action_parts=manifest['action_parts'], log_cb=self.log_line.emit)
            if not ok:
                raise RuntimeError(f'Auto-Up thất bại, các MP4 vẫn ở {folder}. {msg}')
        if jid in self._aborted_job_ids or not self.db.mark_job_completed_strict(jid, aid, str(folder)):
            raise InterruptedError('Việc đã dừng hoặc không còn trong hàng đợi.')
        self.log_line.emit(f'✅ Hoàn tất {count} Part Action Story AI tại {folder}')

    def run(self) -> None:
        root_logger = logging.getLogger()
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        log_fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S")
        qt_handler = _QtLogHandler(self.log_line.emit)
        qt_handler.setLevel(logging.INFO)
        qt_handler.setFormatter(log_fmt)
        root_logger.addHandler(qt_handler)
        file_handler: logging.FileHandler | None = None

        done_cnt = 0
        fail_cnt = 0
        skip_cnt = 0
        try:
            cancel_manager.reset_cancel()
            ai_backend = self._sync_runtime_ai_config()
            from review_engine.pipeline import ReviewPipeline

            pipe = ReviewPipeline(ai_backend=ai_backend)
            self.log_line.emit(
                f"🚀 [V2 Worker] Khởi chạy hàng đợi | AI={ai_backend.upper()} | "
                f"Chế độ={'Render MP4 GPU + Auto-Up TikTok' if self.auto_upload else 'Chỉ Render MP4 GPU (không qua CapCut)'}"
            )

            while not self._stop_flag:
                cancel_manager.reset_cancel()
                job = self._next_job()
                if not job:
                    break
                jid = int(job["id"])
                if jid in self._aborted_job_ids:
                    continue
                self.current_job_id = jid
                self._active_streamer = None
                self.queue_changed.emit()

                aid = int(job["account_id"])
                url = str(job["source_url"]).strip()
                acc = self.db.get_account(aid)
                if not acc:
                    self.db.update_job_stage(jid, "failed", error_msg=f"Không tìm thấy Nick BKT #{aid}", owner_pid=0)
                    fail_cnt += 1
                    self.queue_changed.emit()
                    continue

                acc_name = str(acc["name"])
                # LUÔN đọc trực tiếp Motip MỚI NHẤT từ Kênh YouTube tại thời điểm chạy (không dùng config cũ lúc bấm thêm!)
                cfg, wmode, ch_label = self._job_motif(job, acc)
                if wmode != "fast_chop":
                    self._discard_prefetch()
                frame_cfg = cfg.get("frame_sub") or {}
                subtitles_enabled = (wmode != "fast_chop" and bool(frame_cfg.get("sub_enabled", True))
                                     and str(cfg.get("subtitle_mode") or "original").strip().lower() != "off")
                if not subtitles_enabled:
                    frame_cfg = {**frame_cfg, "sub_enabled": False}
                    cfg = {**cfg, "frame_sub": frame_cfg}
                export_mode = str(cfg.get("export_mode") or "mp4_auto_up").strip().lower()
                is_capcut_draft = (export_mode == "capcut_draft")
                do_upload_this = self.auto_upload and (export_mode == "mp4_auto_up")

                self.log_line.emit(f"═══ [Job #{jid} | Kênh: {ch_label} → Nick: {acc_name} | {wmode.upper()}] {url} ═══")
                mode_token = CURRENT_MODE.set(wmode)
                try:
                    if wmode == 'action_story':
                        self._run_action_story_job(pipe, job, acc, cfg, do_upload_this)
                        done_cnt += 1
                        self.queue_changed.emit()
                        continue
                    if job.get('output_dir'):
                        from core.action_story_output import read_manifest

                        previous = read_manifest(Path(job['output_dir']))
                        if previous.get('work_mode') == 'action_story':
                            if previous.get('uploaded_parts'):
                                raise RuntimeError('Đã đăng một phần Action Story AI. Khôi phục Motip để tiếp tục loạt.')
                            job = dict(job, output_dir='', mp4_parts_json='')
                    # -1. ANTI-DISCONNECT CHECKPOINT: If MP4 Parts were ALREADY rendered on disk, skip AI & GPU Render!
                    existing_parts, existing_out_dir = self._find_existing_rendered_parts(job)
                    if job.get('_watch_upload_only') and (not existing_parts or is_capcut_draft):
                        raise RuntimeError('Không đủ MP4 đã lưu để đăng tiếp bài Canh. Muốn render lại, hãy dán link thủ công.')
                    if existing_parts and not is_capcut_draft:
                        self._discard_prefetch()
                        if do_upload_this:
                            t_saved = str(job.get("title") or "").strip()
                            g_saved = self._clean_hashtags(job.get("hashtags") or "")
                            cap_saved = load_saved_upload_caption(
                                f"{t_saved} {g_saved}",
                                Path(existing_out_dir) / "manifest.json" if existing_out_dir else None,
                                jid,
                            )
                            self.log_line.emit(
                                f"♻️ [Chống Dis — Đăng Tiếp] Phát hiện đã có sẵn {len(existing_parts)} Part MP4 trên ổ cứng → "
                                f"Bỏ qua AI & Render (0s), nhảy thẳng sang bật VPN + Chrome GPM đăng tiếp!"
                            )
                            self.db.update_job_stage(jid, status="uploading", owner_pid=os.getpid())
                            self.queue_changed.emit()
                            up_ok, up_msg = auto_upload_job_parts(
                                db=self.db,
                                job_id=jid,
                                account=acc,
                                parts=existing_parts,
                                on_last_part=self._prefetch_next_source if wmode == "fast_chop" else None,
                                caption_text=cap_saved,
                                gpm_api_url=str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"),
                                expressvpn_cli=str(self.v2_settings.get("expressvpn_cli") or ""),
                                chrome_scale=float(self.v2_settings.get("chrome_scale", 0.80) or 0.80),
                                hide_desktop2=bool(self.v2_settings.get("hide_chrome_desktop2", False)),
                                manifest_path=(Path(existing_out_dir) / "manifest.json" if existing_out_dir else None),
                                log_cb=self.log_line.emit,
                            )
                            if not up_ok:
                                raise RuntimeError(f"Auto-Up thất bại (video vẫn còn tại {existing_out_dir}): {up_msg}")
                            self.log_line.emit(f"🎉 [Job #{jid}] {up_msg}")
                        else:
                            self.log_line.emit(f"♻️ [Chống Dis] Bài #{jid} đã có sẵn {len(existing_parts)} Part MP4 tại: {existing_out_dir}")
                        self.db.mark_job_completed_strict(jid, aid, existing_out_dir)
                        done_cnt += 1
                        self.queue_changed.emit()
                        continue

                    # Băm keeps the original video and uses AI only for hashtags.
                    if wmode == "fast_chop":
                        tmp_chop_dir = self.output_root / "_fast_chop_tmp" / f"job_{jid}"
                        tmp_chop_dir.mkdir(parents=True, exist_ok=True)
                        raw_mp4 = tmp_chop_dir / "source_original_1080p.mp4"
                        chop_spd = max(0.5, min(2.0, float(cfg.get("final_speed") or 1.05)))
                        title_txt, tags_txt, chop_ranges, assets = self._prepare_fast_chop(
                            pipe.llm, job, cfg, raw_mp4, chop_spd,
                        )
                        if do_upload_this:
                            for idx_r, (ra, rb) in enumerate(chop_ranges, start=1):
                                est_p_dur = (rb - ra) / chop_spd
                                if est_p_dur < MIN_BKT_UPLOAD_SEC:
                                    raise RuntimeError(
                                        f"🚨 [Bảo Vệ BKT 1 Phút] Video gốc sau cắt đầu/đuôi & tốc độ {chop_spd:.2f}x chỉ đạt {est_p_dur:.1f}s (< 60.5s) ở Part {idx_r} — dừng ngay để bảo vệ Nick BKT!"
                                    )
                        full_caption = f"{title_txt} {tags_txt}".strip()
                        prev_out_dir = str(job.get("output_dir") or "").strip()
                        job_out_dir = Path(prev_out_dir) if (prev_out_dir and os.path.isdir(prev_out_dir)) else (
                            self.output_root / _safe_slug(acc_name, 32) / f"job_{jid}_{_safe_slug(title_txt, 36)}"
                        )
                        # Chốt Title + Hashtag + thư mục output vào SQLite NGAY trước khi bật Chrome / render Part 1
                        self.db.update_job_stage(
                            jid,
                            status="rendering",
                            output_dir=str(job_out_dir.resolve()),
                            title=title_txt,
                            hashtags=tags_txt,
                            owner_pid=os.getpid(),
                        )
                        streamer = None
                        if do_upload_this:
                            self.db.update_job_stage(jid, status="rendering_uploading", owner_pid=os.getpid())
                            self.queue_changed.emit()
                            streamer = StreamingTikTokUploader(
                                db=self.db,
                                on_last_part=self._prefetch_next_source,
                                job_id=jid,
                                account=acc,
                                caption_text=full_caption,
                                gpm_api_url=str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"),
                                expressvpn_cli=str(self.v2_settings.get("expressvpn_cli") or ""),
                                log_cb=self.log_line.emit,
                                chrome_scale=float(self.v2_settings.get("chrome_scale", 0.80) or 0.80),
                                hide_desktop2=bool(self.v2_settings.get("hide_chrome_desktop2", False)),
                            )
                            self._active_streamer = streamer
                            streamer.start_prewarm()

                        render_start = time.monotonic()
                        try:
                            v2_out = render_v2_final_parts(
                                source_mp4=raw_mp4,
                                prepared_assets=assets,
                                output_dir=job_out_dir,
                                frame_cfg=frame_cfg,
                                title_text=title_txt,
                                hashtags_text=tags_txt,
                                split_parts=len(chop_ranges),
                                job_id=jid,
                                account_id=aid,
                                on_part_ready=(streamer.push_part if streamer else None),
                                custom_ranges=chop_ranges,
                                speed=chop_spd,
                                mirror=bool(cfg.get("random_mirror", False)),
                                volume_pct=min(250.0, float(cfg.get("final_volume_pct") or 100.0)),
                            )
                        except Exception:
                            if streamer:
                                streamer.abort()
                            raise

                        parts = list(v2_out["parts"])
                        self.log_line.emit(
                            f"⏱ [Băm Nhanh] Render {len(parts)} Part mất {time.monotonic() - render_start:.1f}s."
                        )
                        out_dir_str = str(v2_out["output_dir"])
                        self.db.update_job_stage(
                            jid,
                            status=("uploading" if do_upload_this else "rendered"),
                            output_dir=out_dir_str,
                            title=title_txt,
                            hashtags=tags_txt,
                            mp4_parts=parts,
                        )
                        self.queue_changed.emit()

                        if streamer is not None:
                            up_ok, up_msg = streamer.finish_and_wait()
                            if not up_ok:
                                raise RuntimeError(f"Auto-Up thất bại (video đã lưu tại {out_dir_str}): {up_msg}")
                            self.log_line.emit(f"🎉 [Job #{jid}] {up_msg}")
                        else:
                            self.log_line.emit(f"✅ [Job #{jid}] Băm nhanh hoàn tất {len(parts)} Part tại: {out_dir_str}")

                        self.db.mark_job_completed_strict(jid, aid, out_dir_str)
                        done_cnt += 1
                        self.queue_changed.emit()
                        continue

                    # 1. AI PREFLIGHT: kiểm tra AI thật trước khi tải/gọi pipeline.
                    # Luôn bắt đầu lại từ AI đã chọn trên GUI cho video mới.
                    ai_backend = self._sync_runtime_ai_config()
                    preflight_ai_route_for_job(
                        pipe, ai_backend, self.log_line.emit, force=True,
                        require_vision=(wmode != "condense"),
                    )
                    self.queue_changed.emit()

                    # 1. Run core AI ReviewPipeline (passes 100% of V1 Motif settings + Gom cùng kênh!)
                    sources_list = [ln.strip() for ln in url.splitlines() if ln.strip()] or [url]
                    auto_extra = int(cfg.get("auto_channel_extra_count") or 0)
                    if auto_extra > 0 and sources_list and sources_list[0].lower().startswith("http"):
                        self.log_line.emit(f"🎲 [Tự Gom Cùng Kênh V1] Giữ Link #1 làm Hook chính — tìm ngẫu nhiên thêm +{auto_extra} video cùng kênh...")
                        extra_urls = DownloaderProcessor.fetch_random_channel_videos(
                            seed_url=sources_list[0],
                            count=auto_extra,
                            exclude_urls=sources_list,
                            log_fn=self.log_line.emit,
                        )
                        if extra_urls:
                            sources_list = sources_list + extra_urls

                    v_prov = str(cfg.get("voice_provider") or "capcut").strip().lower()
                    auto_v = False if v_prov == "gptsovits" else bool(cfg.get("auto_voice_by_ai", True))
                    eff_vid = str(cfg.get("voice_id") or "") if (v_prov == "gptsovits" or not auto_v) else ""
                    raw_hook = str(cfg.get("hook_placement") or "middle_only").strip().lower()
                    if raw_hook == "off":
                        raw_hook = "none"

                    out_mode_p = "capcut_draft" if is_capcut_draft else "render_form"
                    if wmode == "condense":
                        cond_kw = dict(
                            duration_percent=float(cfg.get("duration_percent") or 35),
                            subtitle_mode="original" if subtitles_enabled else "off",
                            country_locale=str(cfg.get("country_locale") or "en-US"),
                            output_mode=out_mode_p,
                            skip_master_mp4=is_capcut_draft,
                            final_speed=float(cfg.get("final_speed") or 1.20),
                            final_volume_pct=float(cfg.get("final_volume_pct") or 100),
                            random_mirror=bool(cfg.get("random_mirror", True)),
                            max_quality_ai=bool(cfg.get("max_quality_ai", True)),
                            split_parts=(int(cfg.get("split_parts") or 0) if is_capcut_draft else 0),
                        )
                        if len(sources_list) >= 2:
                            pipe_res = pipe.run_condense_multi(sources=sources_list, **cond_kw)
                        else:
                            pipe_res = pipe.run_condense_full(source=sources_list[0], **cond_kw)
                    elif wmode == "documentary":
                        pipe_res = pipe.run_documentary_full(
                            subtitles_enabled=subtitles_enabled,
                            source=sources_list[0],
                            voice_id=eff_vid,
                            voice_provider=v_prov,
                            duration_percent=float(cfg.get("duration_percent") or 25),
                            country_locale=str(cfg.get("country_locale") or "en-US"),
                            auto_voice_by_ai=auto_v,
                            output_mode=out_mode_p,
                            skip_master_mp4=is_capcut_draft,
                            final_speed=float(cfg.get("final_speed") or 1.15),
                            final_volume_pct=float(cfg.get("final_volume_pct") or 100),
                            random_mirror=bool(cfg.get("random_mirror", True)),
                            max_quality_ai=bool(cfg.get("max_quality_ai", True)),
                            split_parts=(int(cfg.get("split_parts") or 0) if is_capcut_draft else 0),
                        )
                    else:
                        if analysis_enabled('review'):
                            pipe.begin_queued_render()
                            self.log_line.emit("🎬 [Review AI] Đối chiếu hình ảnh và lời thoại, chọn cảnh theo lời kể.")
                        rev_kw = dict(
                            subtitles_enabled=subtitles_enabled,
                            angle_hint=str(cfg.get('review_angle') or '').strip(),
                            review_audio={k: cfg[k] for k in ('review_music', 'review_music_trim_db', 'review_effects')
                                          if k in cfg},
                            voice_id=eff_vid,
                            voice_provider=v_prov,
                            duration_percent=float(cfg.get("duration_percent") or 30),
                            hook_placement=raw_hook,
                            country_locale=str(cfg.get("country_locale") or "en-US"),
                            auto_voice_by_ai=auto_v,
                            output_mode=out_mode_p,
                            skip_master_mp4=is_capcut_draft,
                            final_speed=float(cfg.get("final_speed") or 1.20),
                            final_volume_pct=float(cfg.get("final_volume_pct") or 1000),
                            keep_original_audio=bool(cfg.get("keep_original_audio", False)),
                            original_audio_volume_pct=float(cfg['original_audio_volume_pct']
                                                            if cfg.get('original_audio_volume_pct') not in (None, '') else 15),
                            random_mirror=bool(cfg.get("random_mirror", True)),
                            max_quality_ai=bool(cfg.get("max_quality_ai", True)),
                            split_parts=(int(cfg.get("split_parts") or 0) if is_capcut_draft else 0),
                        )
                        if len(sources_list) >= 2:
                            pipe_res = pipe.run_multi_source_full(sources=sources_list, **rev_kw)
                        else:
                            pipe_res = pipe.run_full(source=sources_list[0], **rev_kw)

                    if is_capcut_draft:
                        result = pipe_res or {}
                        draft_dir = str(result.get("capcut_draft_path") or result.get("capcut_draft_dir")
                                        or result.get("output_dir") or "").strip()
                        cancel_manager.check_cancelled()
                        if analysis_enabled('review'):
                            if not post_status.is_capcut_draft(draft_dir):
                                raise RuntimeError('Review AI chưa xuất đủ tệp dự án CapCut.')
                            pipe.finish_queued_render()
                        title_txt, tags_txt = self._extract_caption_parts(result)
                        if jid in self._aborted_job_ids or not self.db.mark_capcut_completed(
                            jid, aid, draft_dir, title=title_txt, hashtags=tags_txt,
                        ):
                            raise RuntimeError("Không thể xác nhận tác vụ xuất CapCut cho nick này.")
                        self.log_line.emit(f"📦 [Job #{jid}] Đã xuất dự án CapCut PC tại: {draft_dir}")
                        done_cnt += 1
                        self.queue_changed.emit()
                        continue

                    master_mp4, srt_path = self._find_master_and_srt(pipe_res or {})
                    if not master_mp4 or not os.path.isfile(master_mp4):
                        raise RuntimeError("ReviewPipeline không xuất được file MP4 master để đóng khung V2.")

                    original = source_language(pipe_res)
                    subtitles_enabled = subtitles_enabled and pipe_res.get("subtitles_enabled", True)
                    word_cues = pipe_res.get("word_cues")
                    if wmode == "condense":
                        # Keep the proofread transcript on the edited clock, including repeated hooks.
                        word_cues = pipe_res.get("mapped_cues") or word_cues
                    elif wmode == "review" and subtitles_enabled and original and original != "vi" and not word_cues:
                        from core.voice_engine import VoiceEngine
                        from core.v2_frame_sub_renderer import review_karaoke_cues

                        try:
                            core_cfg = load_config()
                            whisper = VoiceEngine.extract_word_aligned_cues(
                                str(pipe_res.get("whisper_audio_path") or master_mp4), language="",
                                model_size=str(core_cfg.get("whisper_model", "small")),
                                device=str(core_cfg.get("whisper_device", "auto")),
                            )
                            word_cues = review_karaoke_cues(
                                srt_path, whisper, pipe_res.get('segment_manifest'), float(pipe_res.get('final_speed') or 1.0)
                            )
                        except InterruptedError:
                            raise
                        except Exception as exc:
                            self.log_line.emit(f"⚠️ [Phụ đề] Lỗi căn từ ({exc}), kiểm tra bản SRT.")

                    if subtitles_enabled:
                        word_cues = word_cues or _parse_srt_to_cues(srt_path)
                        subtitles_enabled = allow_subtitles(word_cues, original, log=self.log_line.emit)
                    if subtitles_enabled:
                        timed = sum(bool(cue.get("words")) for cue in word_cues)
                        self.log_line.emit(f"📝 [Phụ đề] Tiếng gốc {original} · {len(word_cues)} câu · {timed} câu có mốc từng từ.")
                    else:
                        srt_path, word_cues = "", None
                        frame_cfg = {**frame_cfg, "sub_enabled": False}

                    title_txt, tags_txt = self._extract_caption_parts(pipe_res or {})
                    full_caption = f"{title_txt} {tags_txt}".strip()
                    prev_out_dir = str(job.get("output_dir") or "").strip()
                    job_out_dir = Path(prev_out_dir) if (prev_out_dir and os.path.isdir(prev_out_dir)) else (
                        self.output_root / _safe_slug(acc_name, 32) / f"job_{jid}_{_safe_slug(title_txt, 36)}"
                    )
                    # Chốt Title + Hashtag + thư mục output vào SQLite NGAY trước khi chia Part / bật Chrome / render Part 1
                    self.db.update_job_stage(
                        jid,
                        status="rendering",
                        output_dir=str(job_out_dir.resolve()),
                        title=title_txt,
                        hashtags=tags_txt,
                        owner_pid=os.getpid(),
                    )

                    # Dùng chính bộ chia Part AI của Review V1 (`plan_capcut_part_markers`, sàn cứng >= 70.0s = 1p10s/Part!)
                    req_split = int(cfg.get("split_parts") or 0)
                    v1_part_ranges: list[tuple[float, float]] | None = None
                    _mw, _mh, master_dur = _probe_video_info(master_mp4)
                    if do_upload_this and 0.1 < master_dur < MIN_BKT_UPLOAD_SEC:
                        raise RuntimeError(
                            f"🚨 [Bảo Vệ BKT 1 Phút] Video tổng thành phẩm chỉ dài {master_dur:.1f}s (< 60.5s) — chặn đăng để bảo vệ Nick BKT! Hãy tăng % thời lượng hoặc dùng video gốc dài hơn."
                        )
                    if req_split >= 2:
                        try:
                            from review_engine.part_splitter import DEFAULT_MIN_PART_SEC, plan_capcut_part_markers

                            if master_dur < DEFAULT_MIN_PART_SEC * 2.0:
                                self.log_line.emit(
                                    f"🛡️ [Bảo Vệ BKT >= 1p10s] Tổng thành phẩm dài {master_dur:.1f}s (< {DEFAULT_MIN_PART_SEC * 2:.0f}s cho 2 Part) "
                                    f"→ Tự giữ nguyên 1 Part ({master_dur:.1f}s) giống hệt Review V1 để không bao giờ bị dưới 1 phút!"
                                )
                                req_split = 1
                            else:
                                seg_man = list((pipe_res or {}).get("segment_manifest") or [])
                                if seg_man:
                                    markers = plan_capcut_part_markers(
                                        llm=getattr(pipe, "llm", None),
                                        job_dir=str((pipe_res or {}).get("job_dir") or job_out_dir),
                                        segment_manifest=seg_man,
                                        num_parts=req_split,
                                        playback_speed=float(cfg.get("final_speed") or 1.0),
                                        target_language=original or "the source language",
                                        word_cues=word_cues,
                                        video_title=title_txt,
                                        min_part_sec=DEFAULT_MIN_PART_SEC,
                                    )
                                    if len(markers) >= 2:
                                        cand_r = [(float(m["start"]), float(m["end"])) for m in markers]
                                        # Kẹp khít điểm cuối đúng bằng master_dur thực tế
                                        cand_r[0] = (0.0, cand_r[0][1])
                                        cand_r[-1] = (cand_r[-1][0], master_dur)
                                        if all((b - a) >= MIN_BKT_UPLOAD_SEC for a, b in cand_r):
                                            v1_part_ranges = cand_r
                                            self.log_line.emit(
                                                f"✂️ [Chia Part Chuẩn V1] Đã chia {len(v1_part_ranges)} Part theo ranh giới câu chuyện: "
                                                + " | ".join(f"P{i+1}({b-a:.1f}s)" for i, (a, b) in enumerate(v1_part_ranges))
                                            )
                        except Exception as sp_exc:
                            self.log_line.emit(f"ℹ️ [Chia Part] Dùng bộ chia cân bằng >= 70s/Part ({sp_exc}).")

                    # 2. AutoTT-style Parallel Streaming: Pre-warm ExpressVPN + GPM Chrome BEFORE Part 1 finishes GPU render!
                    streamer: StreamingTikTokUploader | None = None
                    if do_upload_this:
                        self.db.update_job_stage(jid, status="rendering_uploading", owner_pid=os.getpid())
                        self.queue_changed.emit()
                        streamer = StreamingTikTokUploader(
                            db=self.db,
                            job_id=jid,
                            account=acc,
                            caption_text=full_caption,
                            gpm_api_url=str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"),
                            expressvpn_cli=str(self.v2_settings.get("expressvpn_cli") or ""),
                            log_cb=self.log_line.emit,
                            chrome_scale=float(self.v2_settings.get("chrome_scale", 0.80) or 0.80),
                            hide_desktop2=bool(self.v2_settings.get("hide_chrome_desktop2", False)),
                        )
                        self._active_streamer = streamer
                        streamer.start_prewarm()

                    try:
                        sub_label = "có phụ đề gốc" if subtitles_enabled else "tắt phụ đề"
                        self.log_line.emit(f"🎨 [Job #{jid}] Đóng khung {frame_cfg.get('aspect_ratio','9:16')} bằng GPU · {sub_label}.")
                        v2_out = render_v2_final_parts(
                            source_mp4=master_mp4,
                            output_dir=job_out_dir,
                            frame_cfg=frame_cfg,
                            title_text=title_txt,
                            hashtags_text=tags_txt,
                            srt_path=srt_path,
                            word_cues=word_cues,
                            split_parts=req_split,
                            custom_ranges=v1_part_ranges,
                            job_id=jid,
                            account_id=aid,
                            on_part_ready=(streamer.push_part if streamer else None),
                        )
                        if analysis_enabled('review'):
                            cancel_manager.check_cancelled()
                            if not v2_out.get('parts') or not all(Path(p).is_file() for p in v2_out['parts']):
                                raise RuntimeError('Review AI chưa xuất đủ file MP4.')
                            pipe.finish_queued_render()
                    except Exception:
                        if streamer:
                            streamer.abort()
                        raise

                    parts = list(v2_out["parts"])
                    out_dir_str = str(v2_out["output_dir"])
                    self.db.update_job_stage(
                        jid,
                        status=("uploading" if do_upload_this else "rendered"),
                        output_dir=out_dir_str,
                        title=title_txt,
                        hashtags=tags_txt,
                        mp4_parts=parts,
                    )
                    self.queue_changed.emit()

                    # 3. Wait for parallel Chrome streamer to finish uploading the last Part
                    if streamer is not None:
                        up_ok, up_msg = streamer.finish_and_wait()
                        if not up_ok:
                            raise RuntimeError(f"Auto-Up thất bại (video đã lưu tại {out_dir_str}): {up_msg}")
                        self.log_line.emit(f"🎉 [Job #{jid}] {up_msg}")
                    else:
                        self.log_line.emit(f"✅ [Job #{jid}] Đã xuất {len(parts)} file MP4 hoàn chỉnh tại: {out_dir_str}")

                    if jid in self._aborted_job_ids or not self.db.get_job(jid):
                        continue
                    # Strict P0-safe completion check
                    self.db.mark_job_completed_strict(jid, aid, out_dir_str)
                    done_cnt += 1
                    self.queue_changed.emit()

                except MembersOnlyVideoError as exc:
                    self._active_streamer = None
                    if jid in self._aborted_job_ids or not self.db.get_job(jid):
                        self.queue_changed.emit()
                        continue
                    self.db.update_job_stage(jid, status="skipped", error_msg=str(exc), owner_pid=0)
                    self.log_line.emit(
                        f"⏭️ [Job #{jid}] Bỏ qua — video chỉ dành cho hội viên, "
                        "cookie YouTube hiện tại chưa có quyền xem. Chuyển sang video tiếp theo."
                    )
                    skip_cnt += 1
                    self.queue_changed.emit()
                except InterruptedError:
                    self._active_streamer = None
                    if jid in self._aborted_job_ids or not self.db.get_job(jid):
                        self.queue_changed.emit()
                        continue
                    if job.get('source_kind') == 'watch':
                        self.db.interrupt_watch_job(jid)
                        self.log_line.emit(f"⏹️ [Job #{jid}] Đã dừng bài Canh. Bài này sẽ không tự chạy lại.")
                    else:
                        self.db.update_job_stage(jid, status="pending", error_msg="", owner_pid=0)
                        self.log_line.emit(f"⏹️ [Job #{jid}] Đã tạm dừng, đưa về trạng thái chờ.")
                    self.queue_changed.emit()
                    break
                except Exception as exc:
                    self._active_streamer = None
                    if jid in self._aborted_job_ids or not self.db.get_job(jid):
                        self.queue_changed.emit()
                        continue
                    err_s = str(exc)
                    self.log_line.emit(f"❌ [Job #{jid}] Lỗi: {err_s}")
                    self.db.update_job_stage(jid, status="failed", error_msg=err_s, owner_pid=0)
                    fail_cnt += 1
                    self.queue_changed.emit()
                finally:
                    CURRENT_MODE.reset(mode_token)
                    if wmode == 'review':
                        pipe.abort_queued_render()
                    self.current_job_id = 0
                    self._active_streamer = None
                time.sleep(0.5)

            summary = f"Hoàn tất hàng đợi V2: {done_cnt} thành công, {fail_cnt} lỗi."
            if skip_cnt:
                summary = f"Hoàn tất hàng đợi V2: {done_cnt} thành công, {skip_cnt} bỏ qua, {fail_cnt} lỗi."
            self.log_line.emit(f"🏁 {summary}")
            self.finished_all.emit(summary)
        except Exception as fatal_exc:
            import traceback

            tb_short = "".join(traceback.format_exception_only(type(fatal_exc), fatal_exc)).strip()
            msg = f"Lỗi khởi chạy Worker V2: {tb_short}"
            self.log_line.emit(f"❌ {msg}")
            self.finished_all.emit(msg)
        finally:
            self._discard_prefetch()
            self._download_pool.shutdown(wait=False, cancel_futures=True)
            root_logger.removeHandler(qt_handler)
            if file_handler is not None:
                try:
                    root_logger.removeHandler(file_handler)
                    file_handler.close()
                except Exception:
                    pass
