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
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from core import cancel_manager
from core.config_manager import load_config, save_config
from core.v2_auto_uploader import StreamingTikTokUploader, auto_upload_job_parts
from core.v2_frame_sub_renderer import MIN_BKT_UPLOAD_SEC, _probe_video_info, compute_fast_chop_ranges, render_v2_final_parts
from core.bkt_db import BKTDatabase, DEFAULT_PART_DELAY_SEC
from review_engine.ai_preflight import plan_routes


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
    ):
        super().__init__(parent)
        self.db = db
        self.v2_settings = dict(v2_settings or {})
        self.output_root = Path(output_root)
        self.auto_upload = bool(auto_upload)
        self.job_source_filter = str(job_source_filter or "").strip() or None
        self.deferred_accounts = deferred_accounts
        self._stop_flag = False
        self.current_job_id: int = 0
        self._aborted_job_ids: set[int] = set()
        self._active_streamer: StreamingTikTokUploader | None = None

    def cancel_single_job(self, job_id: int) -> bool:
        """Hủy tức thì 1 bài đang chạy khi người dùng xóa bài đó khỏi danh sách hàng đợi (không làm sập hàng đợi)."""
        import threading

        jid = int(job_id)
        self._aborted_job_ids.add(jid)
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
        try:
            cancel_manager.request_cancel()
        except Exception:
            pass
        st = self._active_streamer
        if st is not None:
            import threading
            threading.Thread(target=st.abort, daemon=True).start()
        self.log_line.emit("⏹️ Đã gửi yêu cầu dừng hàng đợi sau tác vụ hiện tại...")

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
        if not tags and cap:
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
                job = self.db.claim_next_pending_job(os.getpid(), self.job_source_filter, self.deferred_accounts)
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
                ch_id = job.get("channel_id") or acc.get("channel_id")
                ch_obj = self.db.get_channel(int(ch_id)) if ch_id else None
                cfg = ch_obj["config"] if ch_obj else acc["config"]
                ch_label = ch_obj["name"] if ch_obj else "Motip Nick"
                frame_cfg = cfg.get("frame_sub") or {}
                wmode = str(cfg.get("work_mode") or job.get("work_mode") or "review").strip().lower()
                export_mode = str(cfg.get("export_mode") or "mp4_auto_up").strip().lower()
                is_capcut_draft = (export_mode == "capcut_draft")
                do_upload_this = self.auto_upload and (export_mode == "mp4_auto_up")

                self.log_line.emit(f"═══ [Job #{jid} | Kênh: {ch_label} → Nick: {acc_name} | {wmode.upper()}] {url} ═══")
                try:
                    # -1. ANTI-DISCONNECT CHECKPOINT: If MP4 Parts were ALREADY rendered on disk, skip AI & GPU Render!
                    existing_parts, existing_out_dir = self._find_existing_rendered_parts(job)
                    if existing_parts and not is_capcut_draft:
                        if do_upload_this:
                            t_saved = str(job.get("title") or "").strip()
                            g_saved = self._clean_hashtags(job.get("hashtags") or "")
                            cap_saved = f"{t_saved} {g_saved}".strip()
                            if not cap_saved and existing_out_dir:
                                cap_f = Path(existing_out_dir) / "caption.txt"
                                if cap_f.is_file():
                                    cap_saved = cap_f.read_text(encoding="utf-8", errors="ignore").strip()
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
                                caption_text=cap_saved,
                                gpm_api_url=str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"),
                                expressvpn_cli=str(self.v2_settings.get("expressvpn_cli") or ""),
                                part_delay_sec=int(cfg.get("part_delay_sec") or DEFAULT_PART_DELAY_SEC),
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

                    # 0. FAST CHOP MODE (0 AI — 1-Pass GPU Direct Chop!)
                    if wmode == "fast_chop":
                        from core.downloader_processor import DownloaderProcessor

                        tmp_chop_dir = self.output_root / "_fast_chop_tmp" / f"job_{jid}"
                        tmp_chop_dir.mkdir(parents=True, exist_ok=True)
                        raw_mp4 = tmp_chop_dir / "source_1080p.mp4"
                        self.log_line.emit(f"⚡ [Băm Nhanh 0-AI] Đang tải thẳng video 1080p (16 luồng)...")
                        dl_info = DownloaderProcessor.download_high_res_video(url, str(raw_mp4)) or {}
                        if not raw_mp4.is_file():
                            raise RuntimeError("Không tải được file video gốc 1080p để băm nhanh.")

                        title_txt = str(dl_info.get("title") or "").strip() or f"Video_{jid}"
                        tags_txt = "#fyp #viral #trending"
                        full_caption = f"{title_txt} {tags_txt}".strip()
                        total_dur = float(dl_info.get("duration") or DownloaderProcessor.probe_duration_sec(str(raw_mp4)) or 0.0)
                        trim_s = float(cfg.get("trim_start_sec", 5) or 0.0)
                        trim_e = float(cfg.get("trim_end_sec", 10) or 0.0)
                        n_parts_cfg = int(cfg.get("split_parts") or 0)
                        chop_spd = float(cfg.get("final_speed") or 1.05)
                        chop_ranges = compute_fast_chop_ranges(
                            total_dur=total_dur,
                            split_parts=n_parts_cfg,
                            trim_start_sec=trim_s,
                            trim_end_sec=trim_e,
                            src_path=raw_mp4,
                            speed=chop_spd,
                        )
                        if do_upload_this:
                            for idx_r, (ra, rb) in enumerate(chop_ranges, start=1):
                                est_p_dur = (rb - ra) / max(0.5, chop_spd)
                                if est_p_dur < MIN_BKT_UPLOAD_SEC:
                                    raise RuntimeError(
                                        f"🚨 [Bảo Vệ BKT 1 Phút] Video gốc sau cắt đầu/đuôi & tốc độ {chop_spd:.2f}x chỉ đạt {est_p_dur:.1f}s (< 60.5s) ở Part {idx_r} — dừng ngay để bảo vệ Nick BKT!"
                                    )
                        self.log_line.emit(
                            f"✂️ [Băm Nhanh 0-AI] Tổng {total_dur:.1f}s | Cắt đầu {trim_s:.0f}s · Cắt đuôi {trim_e:.0f}s → "
                            f"Băm {len(chop_ranges)} Part (khớp khoảng lặng): "
                            + " | ".join(f"P{i+1}({a:.1f}s–{b:.1f}s)" for i, (a, b) in enumerate(chop_ranges))
                        )

                        # Optional subtitles ONLY if enabled in Tab 2
                        srt_path = ""
                        word_cues = None
                        if bool(frame_cfg.get("sub_enabled", True)):
                            try:
                                srt_cand = tmp_chop_dir / "source.srt"
                                pipe._try_fetch_youtube_srt(url, srt_cand)
                                if srt_cand.is_file() and srt_cand.stat().st_size > 20:
                                    srt_path = str(srt_cand)
                                    self.log_line.emit("📝 [Băm Nhanh] Đã tải phụ đề YouTube gốc (0.2s).")
                                else:
                                    from core.voice_engine import VoiceEngine
                                    core_cfg = load_config()
                                    self.log_line.emit("🎯 [Băm Nhanh] YouTube không có sub → chạy GPU Whisper căn từng từ...")
                                    word_cues = VoiceEngine.extract_word_aligned_cues(
                                        str(raw_mp4),
                                        language=str(cfg.get("country_locale") or "en-US"),
                                        model_size=str(core_cfg.get("whisper_model", "small")),
                                        device=str(core_cfg.get("whisper_device", "auto")),
                                    )
                            except Exception as sub_exc:
                                self.log_line.emit(f"⚠️ [Băm Nhanh] Bỏ qua phụ đề ({sub_exc}).")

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
                                job_id=jid,
                                account=acc,
                                caption_text=full_caption,
                                gpm_api_url=str(self.v2_settings.get("gpm_api_url") or "http://127.0.0.1:13600"),
                                expressvpn_cli=str(self.v2_settings.get("expressvpn_cli") or ""),
                                part_delay_sec=int(cfg.get("part_delay_sec") or DEFAULT_PART_DELAY_SEC),
                                log_cb=self.log_line.emit,
                                chrome_scale=float(self.v2_settings.get("chrome_scale", 0.80) or 0.80),
                                hide_desktop2=bool(self.v2_settings.get("hide_chrome_desktop2", False)),
                            )
                            self._active_streamer = streamer
                            streamer.start_prewarm()

                        try:
                            v2_out = render_v2_final_parts(
                                source_mp4=raw_mp4,
                                output_dir=job_out_dir,
                                frame_cfg=frame_cfg,
                                title_text=title_txt,
                                hashtags_text=tags_txt,
                                srt_path=srt_path,
                                word_cues=word_cues,
                                split_parts=len(chop_ranges),
                                job_id=jid,
                                account_id=aid,
                                on_part_ready=(streamer.push_part if streamer else None),
                                custom_ranges=chop_ranges,
                                speed=float(cfg.get("final_speed") or 1.05),
                                mirror=bool(cfg.get("random_mirror", False)),
                                volume_pct=min(250.0, float(cfg.get("final_volume_pct") or 100.0)),
                            )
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
                        from core.downloader_processor import DownloaderProcessor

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
                            subtitle_mode=str(cfg.get("subtitle_mode") or "original"),
                            country_locale=str(cfg.get("country_locale") or "en-US"),
                            output_mode=out_mode_p,
                            skip_master_mp4=is_capcut_draft,
                            final_speed=float(cfg.get("final_speed") or 1.20),
                            final_volume_pct=float(cfg.get("final_volume_pct") or 100),
                            random_mirror=bool(cfg.get("random_mirror", True)),
                            title_style=str(cfg.get("title_style") or ""),
                            title_custom_prompt=str(cfg.get("title_custom_prompt") or ""),
                            max_quality_ai=bool(cfg.get("max_quality_ai", True)),
                            split_parts=(int(cfg.get("split_parts") or 0) if is_capcut_draft else 0),
                        )
                        if len(sources_list) >= 2:
                            pipe_res = pipe.run_condense_multi(sources=sources_list, **cond_kw)
                        else:
                            pipe_res = pipe.run_condense_full(source=sources_list[0], **cond_kw)
                    elif wmode == "documentary":
                        pipe_res = pipe.run_documentary_full(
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
                        rev_kw = dict(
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
                            original_audio_volume_pct=float(cfg.get("original_audio_volume_pct") or 15),
                            random_mirror=bool(cfg.get("random_mirror", True)),
                            title_style=str(cfg.get("title_style") or ""),
                            title_custom_prompt=str(cfg.get("title_custom_prompt") or ""),
                            max_quality_ai=bool(cfg.get("max_quality_ai", True)),
                            split_parts=(int(cfg.get("split_parts") or 0) if is_capcut_draft else 0),
                        )
                        if len(sources_list) >= 2:
                            pipe_res = pipe.run_multi_source_full(sources=sources_list, **rev_kw)
                        else:
                            pipe_res = pipe.run_full(source=sources_list[0], **rev_kw)

                    if is_capcut_draft:
                        draft_dir = str((pipe_res or {}).get("capcut_draft_path") or (pipe_res or {}).get("capcut_draft_dir") or (pipe_res or {}).get("output_dir") or "capcut_draft")
                        self.db.update_job_stage(jid, status="rendered", output_dir=draft_dir)
                        self.db.mark_job_completed_strict(jid, aid, draft_dir)
                        self.log_line.emit(f"📦 [Job #{jid}] Đã xuất dự án CapCut PC tại: {draft_dir}")
                        done_cnt += 1
                        self.queue_changed.emit()
                        continue

                    master_mp4, srt_path = self._find_master_and_srt(pipe_res or {})
                    if not master_mp4 or not os.path.isfile(master_mp4):
                        raise RuntimeError("ReviewPipeline không xuất được file MP4 master để đóng khung V2.")

                    # Extract exact GPU Whisper word-level Karaoke cues if subtitles are enabled & not already present
                    word_cues = (pipe_res or {}).get("word_cues")
                    if bool(frame_cfg.get("sub_enabled", True)) and not word_cues:
                        try:
                            from core.voice_engine import VoiceEngine

                            self.log_line.emit("🎯 [Karaoke Sub] Đang căn khớp từng từ bằng GPU Whisper (0 token AI)...")
                            core_cfg = load_config()
                            whisper_src = str((pipe_res or {}).get("whisper_audio_path") or master_mp4)
                            word_cues = VoiceEngine.extract_word_aligned_cues(
                                whisper_src,
                                language=str(cfg.get("country_locale") or "en-US"),
                                model_size=str(core_cfg.get("whisper_model", "small")),
                                device=str(core_cfg.get("whisper_device", "auto")),
                            )
                            if word_cues:
                                self.log_line.emit(f"✅ [Karaoke Sub] Đã căn khớp từng từ ({len(word_cues)} câu) chuẩn CapCut!")
                        except Exception as w_exc:
                            self.log_line.emit(f"⚠️ [Karaoke Sub] Không chạy được Whisper căn từng từ ({w_exc}) — dùng mốc SRT dự phòng.")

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
                                        target_language="English",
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
                            part_delay_sec=int(cfg.get("part_delay_sec") or DEFAULT_PART_DELAY_SEC),
                            log_cb=self.log_line.emit,
                            chrome_scale=float(self.v2_settings.get("chrome_scale", 0.80) or 0.80),
                            hide_desktop2=bool(self.v2_settings.get("hide_chrome_desktop2", False)),
                        )
                        streamer.start_prewarm()

                    try:
                        self.log_line.emit(f"🎨 [Job #{jid}] Đang đóng Khung {frame_cfg.get('aspect_ratio','9:16')} + HDR + Sub Karaoke bằng GPU (cuốn chiếu từng Part)...")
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

                except InterruptedError:
                    self._active_streamer = None
                    if jid in self._aborted_job_ids or not self.db.get_job(jid):
                        self.queue_changed.emit()
                        continue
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
                    self.current_job_id = 0
                    self._active_streamer = None
                time.sleep(0.5)

            summary = f"Hoàn tất hàng đợi V2: {done_cnt} thành công, {fail_cnt} lỗi."
            self.log_line.emit(f"🏁 {summary}")
            self.finished_all.emit(summary)
        except Exception as fatal_exc:
            import traceback

            tb_short = "".join(traceback.format_exception_only(type(fatal_exc), fatal_exc)).strip()
            msg = f"Lỗi khởi chạy Worker V2: {tb_short}"
            self.log_line.emit(f"❌ {msg}")
            self.finished_all.emit(msg)
        finally:
            root_logger.removeHandler(qt_handler)
            if file_handler is not None:
                try:
                    root_logger.removeHandler(file_handler)
                    file_handler.close()
                except Exception:
                    pass
