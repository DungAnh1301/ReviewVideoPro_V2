"""Pass 2 & Pass 3 — Shot-First Adaptive Editorial Brain (Chronological & Non-Linear).

- Pass 2 (`prefer_tier="high"`): Designs bespoke angle, structure, persona, and pacing
  for this specific video (zero cookie-cutter templates).
- Pass 3A (`prefer_tier="low"`): Writes natural spoken-word Micro-Beats (15–28 words ≈ 4–7s)
  and DIRECTLY selects exact `shot_ids` from `shot_catalog.json` (never guesses random timestamps!).
  - In `chronological` mode: follows narrative order cleanly.
  - In `non_linear` mode (silent / visual-only / highlight): writes the strongest content
    freely first, then picks the best-matching `shot_ids` from anywhere in the catalog.
- Pass 3B (`prefer_tier="low"`, optional via `fast_brain=False`): Self-Critic audits
  spoken-word naturalness, fact-checks against source, and verifies `shot_ids` match.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.contracts import (
    FrozenVisualPlan,
    apply_narration_patches,
    find_lawyer_hedges,
    find_meta_leakage,
    find_verbal_tics,
    freeze_visual_plan,
    strip_meta_leakage_sentences,
    validate_hook_lock,
)
from review_engine.creative_styles import (
    build_pass2_creative_directive,
    build_pass3a_creative_directive,
    build_pass3b_trim_directive,
    compute_story_driven_word_budget,
    is_scene_locked_comedy_mode,
    resolve_creative_mode,
)
from review_engine.llm_client import LLMClient
from review_engine.review_features import analysis_enabled

logger = logging.getLogger("AdaptiveStoryteller")

WORDS_PER_SEC = {
    "vi": 4.0,
    "en": 2.75,
    "ja": 4.5,
    "ko": 3.2,
}

# Spoken only if removing production notes leaves an entire beat without narration.
_SCENE_BRIDGE = {
    "vi": "Rồi khung cảnh thay đổi.",
    "en": "Then the scene shifts.",
    "ja": "ここで場面が変わります。",
    "ko": "이제 장면이 바뀝니다.",
    "zh": "这时，画面一转。",
    "es": "Entonces cambia la escena.",
    "fr": "Puis la scène change.",
    "de": "Dann wechselt die Szene.",
    "pt": "Então a cena muda.",
    "ru": "Затем сцена меняется.",
    "th": "จากนั้นฉากก็เปลี่ยนไป",
    "id": "Lalu adegannya berganti.",
}


def snap_insert_to_complete_sentence(
    target_start: float,
    target_end: float,
    srt_cues: list[dict[str, Any]],
    src_duration: float,
    min_dur: float = 1.6,
    max_dur: float = 7.0,
) -> tuple[float, float] | None:
    """Snap an original_insert [start, end] to exact complete sentence boundaries in source.srt."""
    if not srt_cues:
        return None
    mid = (target_start + target_end) / 2.0
    overlapping = [i for i, c in enumerate(srt_cues) if c["end"] >= target_start - 0.5 and c["start"] <= target_end + 0.5]
    if not overlapping:
        best_i = min(range(len(srt_cues)), key=lambda i: abs(((srt_cues[i]["start"] + srt_cues[i]["end"]) / 2.0) - mid))
        if abs(srt_cues[best_i]["start"] - mid) > 5.0:
            return None
        overlapping = [best_i]

    i0, i1 = overlapping[0], overlapping[-1]

    def _ends_sentence(txt: str) -> bool:
        t = (txt or "").strip()
        return bool(t) and t[-1] in ".!?…\""

    while i0 > 0:
        prev, cur = srt_cues[i0 - 1], srt_cues[i0]
        if _ends_sentence(prev["text"]) or (cur["start"] - prev["end"]) >= 0.45:
            break
        if srt_cues[i1]["end"] - prev["start"] > max_dur:
            break
        i0 -= 1

    while i1 < len(srt_cues) - 1:
        cur, nxt = srt_cues[i1], srt_cues[i1 + 1]
        if _ends_sentence(cur["text"]) or (nxt["start"] - cur["end"]) >= 0.45:
            break
        if nxt["end"] - srt_cues[i0]["start"] > max_dur:
            break
        i1 += 1

    s = max(0.0, srt_cues[i0]["start"] - 0.12)
    e = min(src_duration, srt_cues[i1]["end"] + 0.22)
    dur = e - s
    if dur < min_dur or dur > max_dur:
        return None
    return (round(s, 2), round(e, 2))


class AdaptiveStorytellerAI:
    """Shot-First Adaptive Editorial Brain (Pass 2 + Pass 3)."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def create_editorial_and_script(
        self,
        job_dir: str | Path,
        comprehension: dict[str, Any],
        shot_catalog: dict[str, Any],
        target_duration_sec: float = 240.0,
        language: str = "en",
        user_angle_hint: str = "",
        allow_original_inserts: bool = True,
        max_original_inserts: int = 3,
        original_audio_mode: str = "smart_inserts",  # off | smart_inserts | hybrid_50_50 | ambient_bed
        hook_mode: str = "original_cold_open",       # off | original_cold_open | ai_hook
        hook_duration_sec: float = 5.0,
        pacing_preset: str = "review",               # cinematic | review | sports
        available_voices: list[dict[str, Any]] | None = None,
        srt_cues: list[dict[str, Any]] | None = None,
        fast_brain: bool = False,
        max_quality_ai: bool = False,
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        force: bool = False,
    ) -> dict[str, Any]:
        job_path = Path(job_dir)
        job_path.mkdir(parents=True, exist_ok=True)
        plan_file = job_path / "editorial_plan_v3.json"
        script_file = job_path / "script_beats_v3.json"

        src_dur = float(comprehension.get("duration_sec") or 60.0)
        eff_target = max(35.0, min(float(target_duration_sec), max(45.0, src_dur * 1.15)))
        prof = comprehension.get("content_profile") or {}
        narrative_mode = str(comprehension.get("narrative_mode") or prof.get("narrative_mode") or "chronological")

        # Deterministic Visual Budget Allocator + Forbidden-Shot Group Sanitizer across ALL modes:
        # Strips unusable/outro/black shots out of every shot_group BEFORE Pass 2 & Pass 3A see them!
        from review_engine.narrative_policy import sanitize_groups_against_forbidden

        unusable_ids_set = set(str(x) for x in (prof.get("unusable_shot_ids") or []) if x)
        work_comp = dict(comprehension)
        clean_all_groups = sanitize_groups_against_forbidden(
            shot_groups=comprehension.get("shot_groups") or [],
            shot_catalog=shot_catalog,
            unusable_shot_ids=unusable_ids_set,
        )
        if clean_all_groups:
            work_comp["shot_groups"] = clean_all_groups

        if narrative_mode == "multi_compilation":
            from review_engine.narrative_policy import (
                allocate_compilation_budgets,
                filter_compilation_groups_and_hooks,
            )

            filt_groups, safe_hooks = filter_compilation_groups_and_hooks(
                shot_groups=work_comp.get("shot_groups") or [],
                best_hook_shot_ids=list(prof.get("best_hook_shot_ids") or []),
            )
            if filt_groups:
                work_comp["shot_groups"] = filt_groups
            if safe_hooks:
                prof = dict(prof)
                prof["best_hook_shot_ids"] = safe_hooks
                work_comp["content_profile"] = prof

            comp_budget = allocate_compilation_budgets(
                shot_groups=work_comp.get("shot_groups") or [],
                shot_catalog=shot_catalog,
                user_target_sec=eff_target,
                language=language,
                unusable_shot_ids=unusable_ids_set,
            )
            if comp_budget.get("effective_target_sec", 0.0) >= 12.0:
                logger.info(
                    "📏 [Visual Budget Allocator - Multi] Mục tiêu GUI=%.0fs → Khóa thực tế=%.0fs (hình hợp lệ=%.0fs, tối đa ~%d từ).",
                    eff_target,
                    comp_budget["effective_target_sec"],
                    comp_budget["total_usable_sec"],
                    comp_budget["total_max_words"],
                )
                eff_target = float(comp_budget["effective_target_sec"])
            work_comp["compilation_budget"] = comp_budget
        elif narrative_mode == "chronological":
            from review_engine.narrative_policy import _union_intervals_duration

            clean_ivs = [
                (float(s.get("clean_start", s.get("start") or 0.0)), float(s.get("clean_end", s.get("end") or 0.0)))
                for s in (shot_catalog.get("shots") or [])
                if isinstance(s, dict)
                and s.get("usable", True)
                and str(s.get("shot_id") or "") not in unusable_ids_set
            ]
            usable_chrono_sec = _union_intervals_duration(clean_ivs)
            if usable_chrono_sec >= 25.0:
                capped_chrono = max(35.0, round(usable_chrono_sec * 0.85, 1))
                if eff_target > capped_chrono:
                    logger.info(
                        "📏 [Visual Budget Allocator - Chrono] Mục tiêu=%.0fs vượt hình sạch (%.0fs) → Khóa còn %.0fs để không lặp vòng quay lùi!",
                        eff_target,
                        usable_chrono_sec,
                        capped_chrono,
                    )
                    eff_target = capped_chrono
        elif narrative_mode == "non_linear":
            from review_engine.narrative_policy import allocate_single_nosub_budget

            nosub_budget = allocate_single_nosub_budget(
                shot_groups=work_comp.get("shot_groups") or [],
                user_target_sec=eff_target,
                language=language,
                shot_catalog=shot_catalog,
                unusable_shot_ids=unusable_ids_set,
            )
            if not nosub_budget.get("insufficient_footage") and nosub_budget.get("effective_target_sec", 0.0) >= 15.0:
                logger.info(
                    "📏 [Visual Budget Allocator - NoSub] Mục tiêu GUI=%.0fs → Khóa thực tế=%.0fs (hình đẹp va>=6=%.0fs, giữ %d/%d nhóm).",
                    eff_target,
                    nosub_budget["effective_target_sec"],
                    nosub_budget["usable_good_sec"],
                    len(nosub_budget["filtered_groups"]),
                    len(comprehension.get("shot_groups") or []),
                )
                eff_target = float(nosub_budget["effective_target_sec"])
                if len(nosub_budget["filtered_groups"]) >= 4:
                    work_comp["shot_groups"] = nosub_budget["filtered_groups"]
            work_comp["nosub_budget"] = nosub_budget

        comprehension = work_comp
        wps = WORDS_PER_SEC.get(language.lower(), 3.2)
        creative_mode = resolve_creative_mode(comprehension, narrative_mode)
        raw_target_words = int(round(eff_target * wps))
        # Honor GUI target duration 100% (never shrink user's chosen % duration!)
        target_words, max_rec_beats = compute_story_driven_word_budget(
            comprehension=comprehension,
            creative_mode=creative_mode,
            gui_target_words=raw_target_words,
            wps=wps,
        )
        logger.info(
            "🎭 [Auto Creative Mode] %s | giữ nguyên mục tiêu GUI: ~%d từ (~%.0fs)",
            creative_mode,
            target_words,
            eff_target,
        )
        o_mode = (original_audio_mode or "smart_inserts").strip().lower()
        if o_mode == "hybrid_50_50":
            eff_allow_inserts = True
            max_original_inserts = max(8, max_original_inserts)
        elif o_mode == "smart_inserts":
            # Always honor user's Hook Middle choice (works for BOTH dialogue videos AND silent/music visual highlights!)
            eff_allow_inserts = bool(allow_original_inserts)
        else:
            eff_allow_inserts = False
        history = variant_history or []

        if analysis_enabled('review') and 'overview_shot_ids' in comprehension:
            from review_engine.review_evidence import ReviewMismatch, write_and_check

            logger.info('🎬 Review AI · Soạn lời và chọn cảnh cùng lúc, sau đó duyệt từng cặp trước khi khóa.')
            editorial_plan, checked = write_and_check(
                self.llm, job_path, comprehension, shot_catalog, mode=narrative_mode, creative=creative_mode,
                target_words=target_words, target_sec=eff_target, language=language, hint=user_angle_hint,
                voices=available_voices, history=history, run_index=run_index, pacing=pacing_preset,
                max_quality=max_quality_ai, max_inserts=max_original_inserts if eff_allow_inserts else 0,
            )
            frozen = freeze_visual_plan(checked, editorial_plan, shot_catalog, narrative_mode, comprehension)
            script = self._sanitize_script(
                checked, editorial_plan, shot_catalog, comprehension, narrative_mode, eff_allow_inserts,
                max_original_inserts, hook_mode, hook_duration_sec, srt_cues, language,
            )
            if (validate_hook_lock(script['beats'], frozen.hook_lock) or
                    [tuple(b['shot_ids']) for b in script['beats']] != [b.shot_ids for b in frozen.beats]):
                raise ReviewMismatch('Kế hoạch hình đã đổi sau khi duyệt. Cần kiểm tra lại.')
            atomic_write_json(plan_file, editorial_plan)
            atomic_write_json(script_file, script)
            return {'editorial_plan': editorial_plan, 'script': script}

        # --- PASS 2: EDITORIAL STRATEGIST (HIGH/MAX TIER — short & creative, guaranteed distinct per run) ---
        p2_tier = "max" if max_quality_ai else "high"
        logger.info("🧠 [Pass 2 - %s | Bản #%d] Bộ óc Biên tập viên đang sáng tạo góc nhìn MỚI (mode=%s, creative=%s, pacing=%s)...", p2_tier.upper(), run_index, narrative_mode, creative_mode, pacing_preset)
        editorial_plan = self._pass2_editorial_strategist(
            job_dir=str(job_path),
            comprehension=comprehension,
            narrative_mode=narrative_mode,
            target_duration_sec=eff_target,
            target_words=target_words,
            language=language,
            user_angle_hint=user_angle_hint,
            available_voices=available_voices,
            variant_history=history,
            run_index=run_index,
            max_quality_ai=max_quality_ai,
            creative_mode=creative_mode,
        )
        atomic_write_json(plan_file, editorial_plan)

        # --- PASS 3A: MICRO-BEAT WRITER + DIRECT SHOT PICKER (medium/high tier for natural human voice!) ---
        p3a_tier = "high" if max_quality_ai else "medium"
        logger.info("✍️ [Pass 3A - %s | Bản #%d] Đang viết Micro-Beats & chọn shot_ids mới (~%d từ)...", p3a_tier.upper(), run_index, target_words)
        shot_start_map = {
            str(s.get("shot_id")): float(s.get("start") or 0.0)
            for s in (shot_catalog.get("shots") or [])
            if isinstance(s, dict) and s.get("shot_id")
        }
        cand_hooks: list[str] = []
        for sid in list(editorial_plan.get("hook_shot_ids") or []) + list(prof.get("best_hook_shot_ids") or []):
            if sid in shot_start_map and sid not in cand_hooks:
                cand_hooks.append(sid)
        non_intro_hooks = [sid for sid in cand_hooks if src_dur >= 90.0 and shot_start_map[sid] >= src_dur * 0.15]

        draft_script: dict[str, Any] = {}
        hook_retry_warning = ""
        for p3_try in range(1, 3):
            draft_script = self._pass3a_write_beats(
                job_dir=str(job_path),
                comprehension=comprehension,
                editorial_plan=editorial_plan,
                narrative_mode=narrative_mode,
                target_duration_sec=eff_target,
                target_words=target_words,
                language=language,
                allow_original_inserts=eff_allow_inserts,
                max_original_inserts=max_original_inserts,
                original_audio_mode=o_mode,
                pacing_preset=pacing_preset,
                variant_history=history,
                run_index=run_index,
                max_quality_ai=(max_quality_ai if p3_try == 1 else False),
                hook_retry_warning=hook_retry_warning,
                creative_mode=creative_mode,
                max_recommended_beats=max_rec_beats,
            )
            beats_out = draft_script.get("beats") if isinstance(draft_script, dict) and isinstance(draft_script.get("beats"), list) else []
            if len(beats_out) < 3:
                logger.warning("⚠️ [Pass 3A] Lần %d trả về %d Beat (quá ít/rỗng) → Tự động gọi lại Pass 3A...", p3_try, len(beats_out))
                continue
            # Verify Beat 1 satisfies HookLock AND does not fall back to boring 0:00–15% intro on single-link videos!
            if p3_try == 1 and narrative_mode in ("chronological", "non_linear") and isinstance(beats_out[0], dict):
                from review_engine.contracts import build_hook_lock
                valid_sid_set = set(shot_start_map.keys()) if shot_start_map else None
                tmp_lock = build_hook_lock(editorial_plan, comprehension, valid_shot_ids=valid_sid_set)
                h_errs = validate_hook_lock(beats_out, tmp_lock)
                b1_sids = [sid for sid in (beats_out[0].get("shot_ids") or []) if sid in shot_start_map]
                in_boring_intro = bool(non_intro_hooks and b1_sids and all(shot_start_map[sid] < src_dur * 0.15 for sid in b1_sids))
                if h_errs or in_boring_intro:
                    req_list = list(tmp_lock.required_shot_ids) if (tmp_lock and tmp_lock.required_shot_ids) else non_intro_hooks[:4]
                    logger.warning(
                        "⚠️ [Pass 3A Contract Gate] Beat 1 vi phạm HookLock (%s | shots=%s) → Tự động gọi lại Pass 3A ép đúng Hook %s!",
                        h_errs or ["BORING_INTRO"],
                        b1_sids,
                        req_list[:4],
                    )
                    hook_retry_warning = (
                        f"The previous opening violated HookLock. Beat 1 used {b1_sids}. "
                        f"Choose shots from {req_list[:4]} for beat 1 and write a compelling flash-forward "
                        "about that exact moment. Return to the main story in beat 2 or 3."
                    )
                    continue
            break

        # Enforce 100% forward chronological progression on body beats (prevents S148 -> S043 backward loops!)
        nosub_sub = str(prof.get("nosub_subtype") or shot_catalog.get("nosub_subtype") or "").strip().lower()
        if (
            isinstance(draft_script, dict)
            and isinstance(draft_script.get("beats"), list)
            and (narrative_mode == "chronological" or (narrative_mode == "non_linear" and nosub_sub == "process_transformation"))
        ):
            draft_script["beats"] = self._sanitize_chronological_body_beats(
                beats=draft_script["beats"],
                shot_start_map=shot_start_map,
                src_dur=src_dur,
            )

        # --- FREEZE VISUAL PLAN BEFORE PASS 3B (P0-1: Pass 3B is strictly narration-only, FORBIDDEN from overwriting shot_ids!) ---
        is_codex_backend = str(getattr(self.llm, "backend", "") or "").lower() in ("codex", "openai")
        has_valid_draft = isinstance(draft_script, dict) and isinstance(draft_script.get("beats"), list) and len(draft_script["beats"]) >= 3
        frozen_visual_plan = freeze_visual_plan(
            draft_script=draft_script,
            editorial_plan=editorial_plan,
            shot_catalog=shot_catalog,
            narrative_mode=narrative_mode,
            comprehension=comprehension,
            revision=1,
        ) if has_valid_draft else None
        if frozen_visual_plan is not None:
            hook_errs = validate_hook_lock(draft_script.get("beats") or [], frozen_visual_plan.hook_lock)
            if hook_errs:
                logger.warning("⚠️ [Contract Gate] Cảnh báo HookLock sau Pass 3A: %s", hook_errs)

        if ((fast_brain or is_codex_backend) and not max_quality_ai) or (not has_valid_draft):
            if is_codex_backend and not fast_brain:
                logger.info("⚡ [Tối ưu tốc độ] Bỏ qua Pass 3B thừa trên Codex CLI (tiết kiệm 3–6 phút & ~35% token) → Chuyển thẳng sang tạo giọng & dựng hình!")
            final_script = draft_script
        else:
            logger.info("🔍 [Pass 3B - %s] Bộ óc Đạo diễn Kiểm duyệt đang chuốt văn nói (đã khóa cứng hình ảnh FrozenVisualPlan)...", "MAX QUALITY" if max_quality_ai else "Standard")
            final_script = self._pass3b_self_critic(
                job_dir=str(job_path),
                comprehension=comprehension,
                editorial_plan=editorial_plan,
                draft_script=draft_script,
                narrative_mode=narrative_mode,
                target_words=target_words,
                language=language,
                compact_patch=is_codex_backend,
                frozen_plan=frozen_visual_plan,
                creative_mode=creative_mode,
            )

        # Only the checked Review branch above may issue evidence metadata.
        if analysis_enabled('review'):
            final_script.pop('review_checked', None)
        final_script = self._sanitize_script(
            script=final_script,
            editorial_plan=editorial_plan,
            shot_catalog=shot_catalog,
            comprehension=comprehension,
            narrative_mode=narrative_mode,
            allow_original_inserts=eff_allow_inserts,
            max_original_inserts=max_original_inserts,
            hook_mode=hook_mode,
            hook_duration_sec=hook_duration_sec,
            srt_cues=srt_cues or [],
            language=language,
        )
        if frozen_visual_plan is not None:
            post_hook_errs = validate_hook_lock(final_script.get("beats") or [], frozen_visual_plan.hook_lock)
            if post_hook_errs:
                logger.warning("⚠️ [Post-Sanitize Contract Check] %s", post_hook_errs)
                final_script["contract_warnings"] = post_hook_errs
        atomic_write_json(script_file, final_script)
        return {"editorial_plan": editorial_plan, "script": final_script}

    @staticmethod
    def _sanitize_chronological_body_beats(
        beats: list[dict[str, Any]],
        shot_start_map: dict[str, float],
        src_dur: float,
    ) -> list[dict[str, Any]]:
        """Eliminate backward time-travel loops on 1-link chronological / process videos while keeping flash-forward Hook."""
        if not beats or len(beats) < 4 or not shot_start_map:
            return beats

        ordered_sids = [sid for sid, _t in sorted(shot_start_map.items(), key=lambda kv: kv[1])]
        max_src_t = max(shot_start_map.values(), default=max(1.0, src_dur))
        hook_count = 2 if (len(beats) >= 5 and str(beats[1].get("role") or "").strip().lower() == "hook") else 1

        clean_beats: list[dict[str, Any]] = [dict(b) for b in beats[:hook_count]]
        frontier_t = 0.0
        reached_near_end = False

        for b in beats[hook_count:]:
            if not isinstance(b, dict):
                continue
            sids = [str(s) for s in (b.get("shot_ids") or []) if str(s) in shot_start_map]
            if not sids:
                clean_beats.append(dict(b))
                continue
            b_min_t = min(shot_start_map[s] for s in sids)
            b_max_t = max(shot_start_map[s] for s in sids)

            # Detect multi-pass re-loop: once body already reached >= 82% of the video, drop beats that jump back > 25% of video!
            if reached_near_end and b_min_t < frontier_t - max(15.0, max_src_t * 0.25):
                # Keep only if it's the very last concluding payoff beat, re-anchored to the final shots!
                if b is beats[-1] and str(b.get("role") or "").lower() == "payoff":
                    nb = dict(b)
                    nb["shot_ids"] = ordered_sids[-2:] if len(ordered_sids) >= 2 else ordered_sids[-1:]
                    clean_beats.append(nb)
                continue

            # Re-anchor any isolated backward shot pick forward to `>= frontier_t`
            fwd_sids = [s for s in sids if shot_start_map[s] >= frontier_t - 1.5]
            if not fwd_sids:
                cands_fwd = [s for s in ordered_sids if shot_start_map[s] >= frontier_t]
                fwd_sids = [cands_fwd[0]] if cands_fwd else [ordered_sids[-1]]

            nb = dict(b)
            nb["shot_ids"] = fwd_sids
            b_eff_max = max(shot_start_map[s] for s in fwd_sids)
            frontier_t = max(frontier_t, b_eff_max)
            if frontier_t >= max_src_t * 0.82:
                reached_near_end = True
            clean_beats.append(nb)

        for idx, b in enumerate(clean_beats, start=1):
            b["beat_id"] = idx
        return clean_beats

    def _pass2_editorial_strategist(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        narrative_mode: str,
        target_duration_sec: float,
        target_words: int,
        language: str,
        user_angle_hint: str,
        available_voices: list[dict[str, Any]] | None = None,
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        max_quality_ai: bool = False,
        hook_retry_warning: str = "",
        creative_mode: str = "story_witty_comedy",
    ) -> dict[str, Any]:
        profile = comprehension.get("content_profile") or {}
        raw_groups = comprehension.get("shot_groups") or []

        def _grp_score(g: dict[str, Any]) -> float:
            if g.get("peak_score") is not None:
                return float(g["peak_score"])
            va = float(g.get("visual_appeal") or g.get("intensity") or 6)
            it = float(g.get("intensity") or 5)
            return round(va * 0.65 + it * 0.35, 1)

        # Structurally prune boring low-appeal filler groups (<= 4.5) when enough peak S/A scenes exist!
        high_groups = [g for g in raw_groups if _grp_score(g) >= 6.5]
        groups = [g for g in raw_groups if _grp_score(g) >= 5.0] if len(high_groups) >= 8 else raw_groups
        tier_s_ids = [g["group_id"] for g in groups if _grp_score(g) >= 8.0]
        tier_a_ids = [g["group_id"] for g in groups if 6.5 <= _grp_score(g) < 8.0]

        compact_groups = [
            {
                "g": g["group_id"],
                "tier": g.get("tier") or ("S" if _grp_score(g) >= 8.0 else ("A" if _grp_score(g) >= 6.5 else "B")),
                "climax": bool(g.get("is_climax")),
                "score": _grp_score(g),
                "v_role": g.get("visual_role") or "broll",
                "shots": g["shot_ids"],
                "vis": str(g.get("visual_summary") or "")[:120],
                "story": str(g.get("story_meaning") or "")[:120],
                "hook_detail": str(g.get("human_hook_detail") or "")[:120],
                "dlg": str(g.get("dialogue_snippets") or "")[:160],
            }
            for g in groups
        ]

        extra_mode_block = ""
        if narrative_mode == "multi_compilation":
            briefs = comprehension.get("per_source_brief") or []
            c_budget = (comprehension.get("compilation_budget") or {}).get("per_source") or {}
            extra_mode_block = (
                "\nPer-source briefs (per_source_brief). Use each clip's distinctive details to avoid repetition.\n"
                f"{json.dumps(briefs, ensure_ascii=False)}\n"
                "Available footage by source. These budgets are ceilings. You may use less.\n"
                f"{json.dumps(c_budget, ensure_ascii=False)}\n"
                "- Design a compilation_spine connecting all clips. Give each Vk a different unique_contribution. "
                "Skip repeated preparation and mirror checks.\n"
            )
        elif narrative_mode == "non_linear":
            nsub_type = str(profile.get("nosub_subtype") or "highlight_showcase").strip().lower()
            if nsub_type == "process_transformation":
                extra_mode_block = (
                    "\nProcess or transformation (process_transformation)\n"
                    "- Open beat 1 with the strongest image of the result or the climax.\n"
                    "- Use at most one beat for the initial state or sketch in beat 2 to establish contrast.\n"
                    "- Then move forward through distinct challenges, striking changes and reactions. "
                    "Finish with the transformation and omit repetitive steps.\n"
                )
            else:
                extra_mode_block = (
                    "\nHighlights (highlight_showcase). Go straight to the best moments and remove filler.\n"
                )
        else:
            extra_mode_block = (
                "\nSubtitled story. Use at most one setup beat.\n"
                "- Open with the strongest moment in beat 1 or beats 1-2.\n"
                "- Spend at most one more beat (about 4-6 seconds) on essential context. Skip greetings "
                "and long introductions.\n"
                "- Start the main event in the next beat and follow it chronologically to the end.\n"
            )

        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        story_arch = str(story_bible.get("story_archetype") or profile.get("story_archetype") or "").strip().lower()
        archetype_guidance = {
            "action_drama": ("Action or real-life drama. Follow the actual conflict in the dialogue and action. "
                             "Sustain curiosity without listing every gesture."),
            "storytelling_doc": ("Documentary. Follow the subject's journey, telling details and emotional changes "
                                 "in the original account. Use visuals to emphasize key moments."),
            "explainer_guide": ("Explainer. Start with a question, present a surprising fact or insight, show "
                                "evidence or examples and draw a practical conclusion. Avoid manufactured conflict "
                                "and descriptions of the speaker sitting in front of a camera."),
            "commentary_review": ("Commentary or review. Follow the speaker's central view, strongest arguments "
                                  "and examples. Preserve the depth of their perspective."),
        }.get(story_arch, "")
        bible_block = ""
        if story_bible:
            bible_compact = {
                "story_archetype": story_arch,
                "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                "core_premise": story_bible.get("core_premise", ""),
                "story_chapters": (story_bible.get("story_chapters") or [])[:12],
                "key_quotes": (story_bible.get("key_quotes") or [])[:8],
            }
            bible_block = f"\nStory bible from pass 0.5, including original dialogue\n{json.dumps(bible_compact, ensure_ascii=False)}\n"

        if narrative_mode == "multi_compilation":
            mode_rule = (
                "Multi-source compilation. Follow V1, V2, through Vn in order. Only V1 supplies the main hook. "
                "Give V1 about 1.5 times the duration of each later source. In each Vk, skip dull greetings and "
                "preparation but retain an engaging opening, especially in short clips. Allocate 60-75% of each "
                "clip's time to its strongest sequence (climax true or tier S). Keep 2-4 consecutive shots together, "
                "then briefly show the reaction or outcome. Never reverse time within a source."
            )
        elif narrative_mode == "non_linear":
            mode_rule = (
                "Nonlinear highlights with missing or sparse subtitles. Pick the best tier S and A sequences. "
                "Open with the strongest moment, keep important actions intact, and skip ads, logos, intros, "
                "outros and waiting. Avoid retelling the source's slow introduction."
            )
        else:
            mode_rule = (
                "Chronological subtitled story. Open with one or two of the strongest shots, omit greetings "
                "and then follow the actual plot and subtitles in chronological order."
            )

        voice_block = ""
        if available_voices:
            v_list = [{"id": v["id"], "name": v.get("name", "")} for v in available_voices[:40]]
            voice_block = (
                "\nAvailable CapCut voices. Select one recommended_voice_id that best fits the topic and style.\n"
                f"{json.dumps(v_list, ensure_ascii=False)}\n"
            )

        history_block = ""
        if variant_history:
            prev_summary = [
                {
                    "run": h.get("run_index"),
                    "angle": h.get("angle"),
                    "structure": h.get("structure"),
                    "opening": h.get("opening"),
                }
                for h in variant_history[-5:]
            ]
            history_block = (
                f"\nThis is version {run_index} of the same source. Avoid repeating these earlier versions.\n"
                f"{json.dumps(prev_summary, ensure_ascii=False, indent=2)}\n"
                "Give this version a distinct angle, structure, voice and opening shot.\n"
            )

        rec_tone = str(profile.get("recommended_tone") or "entertaining, engaging, conversational").strip()
        humor_ok = (creative_mode != "serious_narrative")
        humor_note = (
            "Find the irony, funny expression or unexpected move on screen and offer a witty observation "
            "like a friend watching with the audience. Avoid flat summaries, forced jokes and unrelated "
            "off-screen stories such as moving a sofa or visiting a restaurant."
            if humor_ok
            else "Keep the story engaging and emotionally precise. Respect the subject's actual tone. "
                 "Avoid inappropriate jokes, invented comedy and dry exposition."
        )
        tone_rule = (
            f"Match the source's tone ({rec_tone}). Sound like an engaging storyteller with genuine emotion. "
            f"{humor_note} "
            "Avoid stock jokes like 'Sure, bro', 'Priorities, I guess' or 'Oscar-worthy', and legalistic or "
            "newsreader language like 'the practitioner', 'doesn't establish' or 'no confirmation here'. "
            "Avoid em dashes and formulas such as 'Not just X, it's Y', 'One second X, next second Y', "
            "'Plot twist', 'Little did they know' and 'Nobody expected this'."
        )

        # Rotate peak hook candidates across re-runs so even silent/non-linear videos get a FRESH opening on run #2/#3!
        prev_used_hooks: set[str] = set()
        for h in variant_history or []:
            for sid in (h.get("shot_ids") or [])[:3]:
                prev_used_hooks.add(sid)
        all_best_hooks = list(profile.get("best_hook_shot_ids") or [])
        fresh_hooks = [sid for sid in all_best_hooks if sid not in prev_used_hooks] or all_best_hooks

        creative_p2_block = build_pass2_creative_directive(
            creative_mode=creative_mode,
            language=language,
            variant_history=variant_history,
            comprehension=comprehension,
        )
        sys_p = (
            "You are the lead editor for YouTube and TikTok. Choose a structure and pace suited to this story.\n"
            "1. Open with a 2.5-4 second glimpse just before the climax. Keep the outcome a surprise. "
            "Give only one short passage of context and then begin the main action. Skip long introductions, "
            "walks onto the field, greetings and preparation.\n"
            "2. Plan five connected story milestones. Start with the hook question, give a brief cause or "
            "setup, introduce an obstacle, reach a turning point and end with the result or reversal that "
            "answers the opening question.\n"
            f"3. {tone_rule} "
            "Avoid stiff reporting, technical jargon (hypertonicity, postural compensation, cervicothoracic, "
            "myofascial, axial traction) and stock hype (unstoppable titan, obliterating, relentless, agonizing, "
            "deafening, demolition force, testament, delve, masterpiece).\n"
            f"{creative_p2_block}\n"
            "Choose a fresh premise and opening shot. Write hook_candidates, best_hook_line "
            "and any audience-facing nicknames or quoted phrases in the target language. Write the editorial "
            "analysis, planning fields and explanations in English. Preserve source names, quotations, IDs and "
            "enum values. Return only valid JSON."
        )
        min_sec = max(25.0, target_duration_sec * 0.80)
        max_sec = target_duration_sec * 1.20
        min_w = max(60, int(target_words * 0.80))
        max_w = int(target_words * 1.20)
        multi_src = comprehension.get("multi_source_info") or {}
        multi_block = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            src_list = multi_src.get("sources") or []
            order_chain = " → ".join(f"V{i+1}" for i in range(len(src_list)))
            multi_block = (
                f"\nCompilation of {len(src_list)} related sources in this order ({order_chain}).\n"
                f"Sources in the user's order\n{json.dumps(src_list, ensure_ascii=False)}\n"
                "- Select the most compelling opening from V1 (V1_Sxxx) for hook_shot_ids and the opening.\n"
                f"- Order sections exactly as {order_chain}. Finish each source before moving to the next.\n"
                "- Cover every source fairly. Select each one's best moment and transition smoothly between clips.\n"
                "- Each beat must use shot IDs with the prefix of its source (V1_Sxxx, V2_Sxxx and so on).\n"
            )

        max_q_angle_note = (
            "\nMaximum quality. Before choosing the angle, sketch three distinct candidate_angles, such as "
            "expectations versus reality, skill or technique, and a surprising reaction. Score each for "
            "audience retention and choose the most engaging one.\n"
            if max_quality_ai
            else ""
        )
        usr_p = f"""
Mode and source order
{mode_rule}{multi_block}{extra_mode_block}{max_q_angle_note}{history_block}{voice_block}
{archetype_guidance}{bible_block}
Video profile
{json.dumps(profile, ensure_ascii=False)}
Preferred opening shots for version {run_index}, favoring unused shots when available
{fresh_hooks}
Tier S climax groups {tier_s_ids}
Tier A groups {tier_a_ids}
Build the story around tiers S and A. Use brief tier B context only when needed to explain cause and effect.
Skip long introductions and preparation.
Available shot groups ({len(compact_groups)})
{json.dumps(compact_groups, ensure_ascii=False)}

Target language {language}. Aim for {min_sec:.0f}-{max_sec:.0f} seconds, about {min_w}-{max_w} words.
Allow 20% flexibility. Favor a clear, concise story and avoid padding to hit an exact duration.
User's angle preference
{user_angle_hint or "Develop a fresh angle unlike earlier versions."}

Return a JSON object in this format
{{
  "candidate_premises": ["Three distinct premises grounded in the visible setting and people. Avoid unrelated locations."],
  "chosen_premise": "The strongest premise, developing through real scene changes toward the final payoff",
  "premise_tag": "Two to four short keywords to distinguish this premise in future runs",
  "running_gag": "One recurring detail based on the visuals. Leave empty for serious_narrative.",
  "character_nicknames": "Natural nicknames based on visible traits. Leave empty for serious_narrative.",
  "chosen_angle": "A distinctive angle for version {run_index}",
  "compilation_spine": "A theme or point of comparison connecting all sources. Leave empty for a single source.",
  "hook_candidates": [
    "A natural 3-6 second line that sparks curiosity about hook_shot_ids",
    "Another opening with a different question or a playful angle when appropriate",
    "A surprising, direct opening"
  ],
  "best_hook_line": "Choose the strongest of the three lines for beat 1. Promise only an answer the footage provides.",
  "story_contract": {{
    "central_question": "The question viewers want answered by the actual events",
    "payoff_promise": "The result or insight viewers receive at the end"
  }},
  "story_milestones": {{
    "hook_question": "The most compelling opening moment and the question it raises",
    "cause_setup": "Brief essential cause or context, omitting the source's long introduction",
    "obstacle": "Main obstacle or conflict",
    "turning_point": "A pivotal choice or change that heightens tension",
    "payoff": "The result or reversal that fully answers the opening question"
  }},
  "narrative_structure": "A distinct way of leading viewers through the story",
  "voice_persona": "A conversational, perceptive and relatable narrator without sentimentality",
  "recommended_voice_id": "When CapCut voices are available, choose exactly one listed ID matching the topic and style",
  "recommended_voice_reason": "Briefly explain the choice in English",
  "banned_cliches": ["Five stock phrases to avoid in the target language"],
  "hook_shot_ids": ["Choose a climax, reveal or striking result from best_hook_shot_ids. Avoid greetings and talking-head intros."],
  "sections": [
    {{"name": "Section name", "goal": "Section goal", "word_budget": 120, "group_ids": [1, 2, 3]}}
  ]
}}
"""
        return self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier=("max" if max_quality_ai else "high"))

    def _pass3a_write_beats(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        editorial_plan: dict[str, Any],
        narrative_mode: str,
        target_duration_sec: float,
        target_words: int,
        language: str,
        allow_original_inserts: bool,
        max_original_inserts: int,
        original_audio_mode: str = "smart_inserts",
        pacing_preset: str = "review",
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        max_quality_ai: bool = False,
        hook_retry_warning: str = "",
        creative_mode: str = "story_witty_comedy",
        max_recommended_beats: int = 24,
    ) -> dict[str, Any]:
        raw_groups = comprehension.get("shot_groups") or []
        high_groups = [
            g for g in raw_groups
            if float(g.get("peak_score") or (float(g.get("visual_appeal") or g.get("intensity") or 6) * 0.65 + float(g.get("intensity") or 5) * 0.35)) >= 6.5
        ]
        groups = [
            g for g in raw_groups
            if float(g.get("peak_score") or (float(g.get("visual_appeal") or g.get("intensity") or 6) * 0.65 + float(g.get("intensity") or 5) * 0.35)) >= 5.0
        ] if len(high_groups) >= 8 else raw_groups
        profile = comprehension.get("content_profile") or {}

        nosub_sub = str(profile.get("nosub_subtype") or "").strip().lower()

        if narrative_mode == "multi_compilation":
            order_rule = (
                "Multi-source compilation. Open beat 1 at 00:00 with the strongest moment from V1 (V1_Sxxx). "
                "Proceed in order from V1 through Vn. In each Vk, skip dull preparation, give most of the time "
                "to the climax (is_climax true or tier S) and keep adjacent shots in chronological order so the "
                "action plays in full. End each clip with a brief reaction or result. Never reverse time."
            )
        elif narrative_mode == "non_linear":
            if nosub_sub == "process_transformation":
                order_rule = (
                    "Process or transformation with sparse subtitles. Open beat 1 at 00:00 with a striking result "
                    "or climax from best_hook_shot_ids. Skip greetings and setup. From beat 2, follow the process "
                    "in causal order from the first step to the final result. Skip waiting and repetitive actions. "
                    "For each worthwhile step, keep its full sequence of consecutive shot_ids together long enough "
                    "to see the action clearly. Avoid choppy cuts. Save the final reveal sequence for the last beat."
                )
            else:
                order_rule = (
                    "Nonlinear highlights with sparse subtitles. Open beat 1 at 00:00 with the strongest scene "
                    "from best_hook_shot_ids. Choose the order and length of each sequence to sustain interest. "
                    "Keep quick moves brief. Preserve consecutive shot_ids from setup through result for actions "
                    "that deserve a full view. Avoid choppy cuts and remove logos, ads and outros."
                )
        else:
            order_rule = (
                "Chronological subtitled story. Use the strongest shots from best_hook_shot_ids for the first "
                "one or two beats at 00:00. Then follow the plot and original subtitles in chronological order. "
                "Let the action set the duration. Keep consecutive shot_ids together for important dialogue "
                "and climaxes, avoiding constant 3-4 second cuts. Shorten or skip minor transitions. "
                "Remove logos, ads and outros."
            )
        audio_type_p3 = str(profile.get("source_audio_type") or "narrated_video").strip().lower()
        if original_audio_mode == "hybrid_50_50" and allow_original_inserts and audio_type_p3 != "silent_or_music":
            insert_rule = (
                "Hybrid 50/50 audio. Set original_insert.enabled to true for strong original dialogue "
                f"(up to {max_original_inserts} inserts of 2.5-6 seconds each). Alternate commentary and "
                "dialogue naturally."
            )
        elif allow_original_inserts and narrative_mode != "non_linear" and audio_type_p3 != "silent_or_music":
            insert_rule = (
                f"Allow up to {max_original_inserts} original inserts. Enable original_insert only if "
                "best_quote or key_quotes contains an exceptional line from that exact beat. Otherwise set "
                "enabled to false."
            )
        else:
            insert_rule = "Set original_insert.enabled to false for every beat. Keep the narration uninterrupted."

        avoid_block = ""
        if variant_history:
            prev_shots = []
            for h in variant_history[-2:]:
                prev_shots.extend(h.get("shot_ids") or [])
            prev_openings = [h.get("opening") for h in variant_history[-3:] if h.get("opening")]
            avoid_block = (
                f"\n- Version {run_index} needs fresh visuals and narration. "
                f"Avoid these openings {json.dumps(prev_openings, ensure_ascii=False)}. "
                "When a group offers several shots, favor shot_ids outside this list from previous versions "
                f"{json.dumps(prev_shots[:60], ensure_ascii=False)}."
            )

        rec_tone = str(profile.get("recommended_tone") or "entertaining, engaging, conversational").strip()
        humor_ok = (creative_mode != "serious_narrative")
        humor_guidance = (
            "Use a visible detail, comic expression or scene change to inspire a witty observation or inner "
            "monologue, like a friend watching alongside the audience. Avoid unrelated off-screen inventions "
            "and dry recaps."
            if humor_ok
            else "Keep the narration vivid and engaging while respecting the serious or emotional tone. "
                 "Avoid jokes and flat exposition."
        )
        tone_block = (
            f"   - Match the source's tone ({rec_tone}). Sound like a creator speaking naturally to viewers, "
            "with energy and restraint. Avoid overacting or reading a summary. "
            f"{humor_guidance}\n"
            "   - Notice an unexpected reaction, overlooked detail or situational irony. Avoid describing "
            "every obvious movement.\n"
            "   - Vary the rhythm naturally. Mix brief 5-10 word reactions with flowing 15-24 word sentences. "
            "Avoid balancing every sentence into two equal halves.\n"
            "   - Use natural periods and commas. Avoid dramatic em dashes and formulaic phrases such as "
            "'Not just X, it's Y', 'One second..., the next second...', 'walked in like a..., tapped out...', "
            "'Sure, bro', 'Priorities, I guess', 'Plot twist', 'Little did they know', 'What happens next', "
            "'Here's the thing' and 'And that's when'.\n"
            "   - Avoid target-language equivalents of 'Nobody expected', 'Surprisingly', 'It is worth noting', "
            "'An unexpected turning point', 'This shows that' and 'Tensions are higher than ever'.\n"
            "   - Use 'apparently', 'officially', 'literally' and 'actually' at most once each in the script. "
            "Never open a sentence with 'Coming up', 'is only the trailer', 'we need to rewind', "
            "'let's rewind' or 'believe it or not'. Start directly with the story."
        )

        src_total_dur = float(comprehension.get("duration_sec") or 0.0)
        is_long_story = (narrative_mode == "chronological" and src_total_dur >= 600.0 and target_duration_sec > 180.0)
        if narrative_mode == "multi_compilation":
            opening_rule = (
                "   - Multi-source compilation. Open with exactly one 6-9 second hook beat (about 16-22 words). "
                "Choose the most arresting V1 shot from best_hook_shot_ids. Avoid a second trailer beat or "
                "an opening with generic conversation or equipment. Spark curiosity in the first sentence "
                "without corporate or presenter language. Proceed from V1 through Vn. Each beat is a complete "
                "sentence (about 14-22 words) tied to one continuous sequence in that source. Skip dull waiting "
                "or greetings, retain strong openings and focus on the is_climax block. For each Vk, mention a "
                "specific new detail visible in the footage. Avoid generic comments repeated across clips. "
                "The final beat must answer the opening question."
            )
        elif narrative_mode == "non_linear":
            opening_rule = (
                "   - Sparse or missing subtitles. Open with exactly one striking hook beat, about 6-9 seconds "
                "or 16-22 words. Avoid trailer or rewind language. Start the main highlights in beat 2."
            )
        elif is_long_story:
            opening_rule = (
                "   - Long chronological story. Open with one or two intense beats totaling about 10-15 seconds. "
                "Tease the action directly. Avoid 'Coming up', 'is only the trailer' and 'we need to rewind'. "
                "Allow at most one 4-6 second setup beat, then start the main event immediately and follow it "
                "in chronological order."
            )
        else:
            opening_rule = (
                "   - Short or medium chronological story. Open with exactly one 6-9 second beat using "
                "best_hook_line and the strongest moment. Avoid trailer or rewind language. Give at most one "
                "4-6 second beat of context and move straight to the main event in chronological order."
            )

        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        story_arch = str(story_bible.get("story_archetype") or profile.get("story_archetype") or "").strip().lower()
        archetype_voice_rule = {
            "action_drama": ("   - Action or drama. Follow the real conflict in dialogue_snippets and visible "
                             "action. Maintain natural tension and avoid listing repetitive gestures."),
            "storytelling_doc": ("   - Documentary. Follow the emotional journey and telling details from "
                                 "dialogue_snippets. Use images to illustrate them at the right moment."),
            "explainer_guide": ("   - Explainer. Draw out key ideas, surprising facts and examples from "
                                "dialogue_snippets. Avoid invented conflict or descriptions of a talking head."),
            "commentary_review": ("   - Commentary or review. Convey the speaker's argument, perspective and "
                                  "evidence from dialogue_snippets as a creator talking directly to viewers."),
        }.get(story_arch, "")

        creative_p3a_block = build_pass3a_creative_directive(
            creative_mode=creative_mode,
            language=language,
            editorial_plan=editorial_plan,
        )
        if creative_mode == "serious_narrative":
            truth_rule_line = (
                "   - Serious narrative or analysis. Respect the events, facts and emotions in dialogue_snippets, "
                "story_bible and visual_summary. Avoid invented comedy and inappropriate jokes. Build interest "
                "through questions, clear cause and effect, and specific details.\n"
            )
        elif is_scene_locked_comedy_mode(creative_mode):
            truth_rule_line = (
                "   - Scene-locked comedy. With little or no dialogue, invent a comic situation, an awkward "
                "mistake, pride, money worries or inner monologue for the people on screen. Keep every invented "
                "detail inside the visible setting. Each beat must draw on a real prop, expression or action in "
                "its shot_ids. A huge chair might suggest a high bill, lying still might imply mental arithmetic, "
                "a white drape could make it too late to cancel and a room change could mean round two. "
                "Avoid off-screen subplots such as moving a sofa or making restaurant bets. Avoid dry descriptions "
                "of hand movements.\n"
            )
        else:
            truth_rule_line = (
                "   - Keep plot events and characters faithful to dialogue_snippets and visual_summary. Add "
                "humorous inner commentary, relatable comparisons and wit tied to the current scene. Avoid "
                "legalistic language like 'doesn't establish', 'no confirmation here' or 'remains unsettled'.\n"
            )
        speech_rule = {
            "en": "Use natural spoken English and contractions such as he's, doesn't, that's and what's.",
            "vi": "Use conversational Vietnamese, like a friend telling a story.",
        }.get(language.lower()[:2], "Use idioms and speech rhythms native to the requested target language.")
        sys_p = (
            "You are a YouTube and TikTok writer and video editor. Write natural speech tied to exact shots.\n"
            "1. Opening and continuous narration\n"
            f"{opening_rule}\n"
            f"{archetype_voice_rule}\n"
            "   - Write one continuous talk. Each beat should flow from the previous thought while matching "
            "its own shot_ids. Avoid disconnected captions and repeated introductions.\n"
            "   - Follow story_milestones and the central question. Each beat should reveal something or "
            "advance the story. Give the most important details room.\n"
            "2. Combine original dialogue and visual evidence\n"
            "   - When dialogue_snippets are available, build the narration around the words, argument or "
            "conflict in those subtitles and the story_bible. Emphasize one strong visual detail.\n"
            f"{truth_rule_line}"
            f"{creative_p3a_block}\n"
            "   - Tell each moment or shot group in full only once, apart from the opening tease. Avoid "
            "spending two or three beats on the same state ('still arguing', 'still trying'). Move to a new "
            "development, quote, reversal or result that adds new_value.\n"
            "   - For a strong scene, use a precise observation, pointed question or natural reaction that "
            "adds to the footage. Avoid flat recaps and newsreader delivery.\n"
            "   - Select real shot_ids from shot_groups. A beat may cover 1-6 consecutive shots. Fit the "
            "spoken line to their actual clean_duration_sec. Never attach 10-12 seconds of commentary to "
            "3-4 seconds of footage.\n"
            "   - Vary beat length to suit the material. Let a rich action sequence play continuously across "
            "25-45 or more words. Use 10-18 words for quick reactions and transitions. Skip dull stretches. "
            "Avoid fragmenting complete actions.\n"
            "   - Reserve the final outcome or reveal for the last beat. End with an answer or observation "
            "that fits the available footage.\n"
            "3. Natural speech\n"
            f"{tone_block}\n"
            "   - Avoid surveillance-style descriptions like 'gestures with his arms', 'holds a piece of paper', "
            "'remains visible', 'enters at the edge of the frame' or 'a man sits at a microphone'.\n"
            "   - Avoid stock phrases and their local equivalents, including 'unstoppable', 'titan', "
            "'obliterating', 'relentless', 'agonizing', 'deafening', 'demolition force', 'delve', 'testament', "
            "'breathtaking', 'jaw-dropping', 'takes a sharp turn', 'starts to take shape' and 'crucial question'.\n"
            f"   - {speech_rule} Mix quick 3-6 word reactions like 'That was a mistake' or 'Not even close' with "
            "longer, flowing sentences. Adapt examples to the audience's language.\n"
            "Write narration in the requested target language. Use English for internal fields "
            "including angle_summary, section, visual_focus and original_insert.reason. Preserve shot IDs and "
            "enum values. Return only valid JSON."
        )
        min_sec = max(25.0, target_duration_sec * 0.80)
        max_sec = target_duration_sec * 1.20
        min_w = max(60, int(target_words * 0.80))
        max_w = int(target_words * 1.20)
        multi_src = comprehension.get("multi_source_info") or {}
        multi_p3_note = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            n_src = int(multi_src["count"])
            order_chain = " → ".join(f"V{i+1}" for i in range(n_src))
            multi_p3_note = (
                "\n- V1 supplies the main hook. Beat 1 must use the strongest V1_Sxxx shot.\n"
                f"- Cover all {n_src} videos in this exact order ({order_chain}). Finish each before starting the next.\n"
                "- Only beat 1 may preview a climax. Within each source, follow chronological order. Skip slow "
                "preparation, devote 60-75% of that source's time to its strongest is_climax or tier S sequence, "
                "keep contiguous shots in order and end with a brief result or reaction. Never preview the ending "
                "and rewind in V2 or later sources.\n"
                "- Never reuse a shot_id across beats."
            )

        # Flexible AI-directed beat budget: favor fewer, richer, unbroken scene beats instead of choppy micro-beats!
        min_beats = max(6, min(20, int(round(min_w / 42.0))))
        max_beats = max(min_beats + 3, min(int(max_recommended_beats or 28), int(round(max_w / 20.0))))
        ideal_beats = max(min_beats, min(max_beats, int(round(target_words / 28.0))))
        wpb_lo = 12
        wpb_hi = 48

        beat_budget_line = (
            f"Use about {min_w}-{max_w} words across roughly {min_beats}-{max_beats} beats, paced naturally. "
            "Allow 25-48 words over consecutive shots for detailed sequences and 10-20 words for quick beats. "
            "Vary the length and never return an empty beats list."
        )
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            from review_engine.narrative_policy import assign_compilation_micro_angles
            n_vids = int(multi_src["count"])
            # Give Link #1 (V1 — hero/hook link) slightly more screen time (~1.5x-1.7x each other link, i.e. +1-2 Beats)
            other_v = max(2, int(round(ideal_beats / (n_vids + 0.6))))
            v1_beats = max(other_v + 1, int(round(other_v * 1.6)))
            rot_angles = assign_compilation_micro_angles(n_vids)
            angle_map_str = ", ".join(f"V{i+2}={ang}" for i, ang in enumerate(rot_angles))
            beat_budget_line += (
                f" Give the primary source V1 slightly more time ({v1_beats} beats). "
                f"Use about {other_v} beats for each of V2 through V{n_vids}. "
                f"Rotate these angles to avoid repetition ({angle_map_str})."
            )

        # Compact Pass 2 strategy so Pass 3A prompt stays fast & clean (skip bloated candidate_angles/rationale!)
        hook_candidates: list[str] = []
        for sid in list(editorial_plan.get("hook_shot_ids") or []) + list(profile.get("best_hook_shot_ids") or []):
            if sid and sid not in hook_candidates:
                hook_candidates.append(str(sid))
        hook_candidates = hook_candidates[:5]

        compact_plan = {
            "chosen_angle": editorial_plan.get("chosen_angle") or editorial_plan.get("angle") or "",
            "chosen_premise": editorial_plan.get("chosen_premise") or "",
            "premise_tag": editorial_plan.get("premise_tag") or "",
            "running_gag": editorial_plan.get("running_gag") or "",
            "character_nicknames": editorial_plan.get("character_nicknames") or "",
            "compilation_spine": editorial_plan.get("compilation_spine") or "",
            "best_hook_line": editorial_plan.get("best_hook_line") or "",
            "voice_persona": editorial_plan.get("voice_persona") or "",
            "banned_cliches": (editorial_plan.get("banned_cliches") or [])[:8],
            "hook_shot_ids": hook_candidates,
            "sections": editorial_plan.get("sections") or [],
        }

        if narrative_mode == "multi_compilation":
            c_bud = (comprehension.get("compilation_budget") or {}).get("per_source") or {}
            briefs = comprehension.get("per_source_brief") or []
            if c_bud:
                compact_plan["per_source_max_budget_ceiling"] = c_bud
            if briefs:
                compact_plan["per_source_brief"] = briefs

        hook_enforce_block = ""
        if hook_candidates and narrative_mode in ("chronological", "non_linear"):
            if is_scene_locked_comedy_mode(creative_mode):
                hook_enforce_block = (
                    f"\nREQUIRED_HOOK_SHOT_IDS for the opening preview {json.dumps(hook_candidates, ensure_ascii=False)}\n"
                    "- For scene-locked comedy, beat 1 must choose shot_ids from REQUIRED_HOOK_SHOT_IDS. "
                    "Open with a dilemma, slip of the tongue or awkward mistake tied to what is visible. Avoid "
                    "dry descriptions like 'the clippers touch the beard' or events in other locations. "
                    "From beat 2, escalate the situation in step with the visible action.\n"
                )
            else:
                hook_enforce_block = (
                    f"\nREQUIRED_HOOK_SHOT_IDS for the strongest one or two shots {json.dumps(hook_candidates, ensure_ascii=False)}\n"
                    "- For a flash-forward hook, beat 1 and beat 2 if it is part of the opening must use shot_ids "
                    "from REQUIRED_HOOK_SHOT_IDS. Narrate the exact moment shown. Never open with greetings or "
                    "introductory talk (S001..S010). Return to the main action in beat 2 or 3 and move forward.\n"
                )
        if hook_retry_warning:
            hook_enforce_block += f"\nRequired correction for this attempt. {hook_retry_warning}\n"

        story_bible_p3_block = ""
        if story_bible:
            story_bible_p3_block = (
                "\nStory bible with key lines from the original subtitles\n"
                + json.dumps(
                    {
                        "story_archetype": story_arch,
                        "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                        "core_premise": story_bible.get("core_premise", ""),
                        "story_chapters": (story_bible.get("story_chapters") or [])[:12],
                        "key_quotes": (story_bible.get("key_quotes") or [])[:10],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        usr_p = f"""
Pass 2 strategy for version {run_index}
{json.dumps(compact_plan, ensure_ascii=False)}{hook_enforce_block}{story_bible_p3_block}
Character bible
{json.dumps(profile.get("character_bible", []), ensure_ascii=False)}
Available groups with shot_ids, visual_summary, visual_role and dialogue_snippets. Use only listed shot IDs.
{json.dumps(groups, ensure_ascii=False)}

Rules
- Target language {language}. Aim for {min_sec:.0f}-{max_sec:.0f} seconds at 1.0x reading speed. {beat_budget_line}
- Build around tier S and A shots. Include brief context needed to make cause and effect clear.{multi_p3_note}
- {order_rule}
- {insert_rule}{avoid_block}

Return JSON in this format with at least {min_beats} entries in beats.
Use the hook role only for the first one or two beats previewing the climax.
{{
  "angle_summary": "One sentence about the angle in English",
  "beats": [
    {{
      "beat_id": 1,
      "role": "hook | setup | escalation | climax | payoff",
      "section": "Section name in English",
      "narration": "Natural speech in the target language ({wpb_lo}-{wpb_hi} words), flowing into adjacent beats with humor where appropriate. Avoid play-by-play, [SFX], markdown and production notes.",
      "shot_ids": ["For beat 1, select from REQUIRED_HOOK_SHOT_IDS when supplied"],
      "visual_focus": "Describe in English the footage for this beat or the detail the commentary refers to",
      "mood": "suspense | funny | emotional | action | informative | dramatic | calm",
      "original_insert": {{"enabled": false, "start": 0.0, "end": 0.0, "reason": ""}}
    }}
  ]
}}
"""
        return self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier=("high" if max_quality_ai else "medium"))

    def _pass3b_self_critic(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        editorial_plan: dict[str, Any],
        draft_script: dict[str, Any],
        narrative_mode: str,
        target_words: int,
        language: str,
        compact_patch: bool = False,
        frozen_plan: FrozenVisualPlan | None = None,
        creative_mode: str = "story_witty_comedy",
    ) -> dict[str, Any]:
        if frozen_plan is None:
            logger.warning("🛡️ [Contract Guard] Bỏ qua Pass 3B vì thiếu FrozenVisualPlan (không cho phép đường bypass hợp đồng).")
            return draft_script

        beats = draft_script.get("beats") or []
        cur_words = sum(len(str(b.get("narration") or "").split()) for b in beats)
        groups = comprehension.get("shot_groups") or []
        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        bible_mini = (
            {
                "story_archetype": story_bible.get("story_archetype", ""),
                "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                "core_premise": story_bible.get("core_premise", ""),
            }
            if story_bible
            else {}
        )
        full_read_aloud = "\n".join(
            f"[B{b.get('beat_id', idx):02d}] {str(b.get('narration') or '').strip()}"
            for idx, b in enumerate(beats, start=1)
        )
        lawyer_flags = [
            {"beat_id": b.get("beat_id", idx), "matches": find_lawyer_hedges(str(b.get("narration") or ""))}
            for idx, b in enumerate(beats, start=1)
            if find_lawyer_hedges(str(b.get("narration") or ""))
        ]
        tic_flags = find_verbal_tics(beats)
        alert_parts: list[str] = []
        if lawyer_flags:
            alert_parts.append(
                "Rewrite legalistic phrasing and repetitive descriptions in natural spoken language. "
                f"Flagged beats {json.dumps(lawyer_flags, ensure_ascii=False)}"
            )
        if tic_flags:
            alert_parts.append(
                "Revise these beats to remove repeated verbal tics, trailer language and office metaphors. "
                "Remove excess uses of 'apparently' and vary the jokes where appropriate. "
                f"Flagged beats {json.dumps(tic_flags, ensure_ascii=False)}"
            )
        lawyer_alert_block = ("\n" + "\n".join(alert_parts) + "\n") if alert_parts else ""

        if compact_patch:
            # Fast compact patch mode (~40-60s): STRICTLY narration-only patches (NEVER mutates shot_ids!)
            compact_beats = [
                {"beat_id": b.get("beat_id"), "narration": b.get("narration"), "shot_ids": b.get("shot_ids")}
                for b in beats
            ]
            compact_groups = [
                {
                    "shots": g["shot_ids"],
                    "vis": str(g.get("visual_summary") or "")[:110],
                    "dlg": str(g.get("dialogue_snippets") or "")[:160],
                }
                for g in groups
            ]
            trim_directive = build_pass3b_trim_directive(creative_mode=creative_mode, language=language)
            sys_p = (
                "You are the lead entertainment editor. Edit narration only. You may propose drop_beat_ids "
                "for redundant beats. Never change shot_ids.\n"
                "1. Read the continuous narration aloud as a creator recording a voiceover. Remove dry reporting, "
                "legalistic language ('the practitioner', 'doesn't establish', 'no confirmation here'), forced "
                "jokes, em dashes and stock expressions like 'Not just X, it's Y', 'One second..., next second...', "
                "'Sure, bro', 'Priorities, I guess', 'Plot twist' and 'Here's the thing'. Keep the rhythm lively "
                "and natural. Use wit when the situation calls for it and keep transitions brief.\n"
                f"{trim_directive}\n"
                "2. Remove references to production or source materials like 'supplied visuals', "
                "'supplied description', 'subtitles we have' or their equivalents in the target language.\n"
                'Write narration in the target language and reasons in English. Return only JSON in this format\n'
                '{"drop_beat_ids": [], "patches": [{"beat_id": 3, "narration": "Natural revised line", '
                '"reason": "Brief explanation in English"}]}. Omit shot_ids. If no changes are needed, return '
                '{"drop_beat_ids": [], "patches": []}.'
            )
            usr_p = (
                f"Target language {language} | Mode {narrative_mode} | Creative mode {creative_mode} | "
                f"Current words {cur_words} | Target words about {target_words}\n"
                f"Story bible\n{json.dumps(bible_mini, ensure_ascii=False)}{lawyer_alert_block}\n"
                "Read the continuous narration for flow, repetitive actions and weak passages.\n"
                f"{full_read_aloud}\n\n"
                f"Shots and dialogue for verification\n{json.dumps(compact_groups, ensure_ascii=False)}\n"
                f"Draft\n{json.dumps(compact_beats, ensure_ascii=False)}"
            )
            try:
                patched = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="medium")
                patches = (patched.get("patches") if isinstance(patched, dict) else None) or []
                drops = (patched.get("drop_beat_ids") if isinstance(patched, dict) else None) or []
                if (isinstance(patches, list) and patches) or (isinstance(drops, list) and drops):
                    if frozen_plan is not None:
                        # Strictly protect >= 80% of user's chosen % duration (e.g. 50% setting -> at least 40%!)
                        min_w_floor = max(145, int(round(target_words * 0.80)))
                        updated, applied, rej = apply_narration_patches(
                            draft_script,
                            frozen_plan,
                            patches if isinstance(patches, list) else [],
                            drop_beat_ids=drops if isinstance(drops, list) else None,
                            min_total_words=min_w_floor,
                        )
                        if rej:
                            logger.warning("🛡️ [Contract Guard] Đã chặn %d patch vi phạm quyền sửa ở Pass 3B: %s", len(rej), rej[:5])
                        logger.info(
                            "✨ [Pass 3B Max Quality] Đã nâng cấp an toàn (%d thay đổi, còn %d/%d Beat, 0 thay đổi shot_ids)!",
                            applied,
                            len(updated.get("beats") or []),
                            len(beats),
                        )
                        return updated
            except Exception as exc:
                logger.warning("Pass 3B Max Quality patch lỗi (%s), giữ bản nháp 3A.", exc)
            return draft_script

        multi_src = comprehension.get("multi_source_info") or {}
        multi_critic_note = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            order_chain = " → ".join(f"V{i+1}" for i in range(int(multi_src["count"])))
            multi_critic_note = (
                f"\n5. Keep the compilation hook from V1 (V1_Sxxx) and preserve the exact source order ({order_chain})."
            )

        if creative_mode == "serious_narrative":
            p3b_truth_axis = (
                "2. Serious narrative or analysis. Preserve all events and facts in dlg, vis and story_bible. "
                "Remove inappropriate jokes or sarcasm while keeping the narration engaging and thoughtful.\n"
            )
        elif is_scene_locked_comedy_mode(creative_mode):
            p3b_truth_axis = (
                "2. Scene-locked comedy. Rewrite any joke that invents unrelated locations, events or people "
                "outside vis, such as moving a sofa or visiting a restaurant elsewhere. Keep all comedy within "
                "the visible setting and tie each joke to the beat's actual action or detail. Replace dry "
                "descriptions of hand movements with an imagined thought, awkward mistake or funny reaction "
                "grounded in vis.\n"
            )
        else:
            p3b_truth_axis = (
                "2. Cross-check dialogue (dlg) and visuals (vis). Preserve the actual plot in dlg and story_bible, "
                "remove unrelated inventions and keep witty observations or inner commentary grounded in the shot.\n"
            )
        sys_p = (
            "You are a YouTube voiceover editor and fact-checker. Edit only narration. Preserve the beat count, "
            "beat_id and shot_ids.\n"
            "1. Read the full narration aloud. Remove dry commentary like 'gestures with his arms', 'holds "
            "paper' or 'remains visible'. Eliminate forced jokes, em dashes and stock phrases like 'Not just X, "
            "it's Y', 'One second..., next second...', 'Sure, bro', 'Plot twist', 'Here's the thing', 'takes a "
            "sharp turn', 'an unexpected turning point', 'this shows that', 'nobody expected this' and their "
            "local equivalents. Keep speech lively and natural. Use brief setups and time witty remarks to "
            "the action when appropriate.\n"
            f"{p3b_truth_axis}"
            "3. Remove references to production or source materials like 'supplied visuals', 'supplied "
            "description', 'subtitles we have', 'provided transcript' and their local equivalents.\n"
            "4. Keep the FrozenVisualPlan intact. Never add, remove, split, combine or renumber beats. "
            "Never change shot_ids."
            f"{multi_critic_note}\n"
            "Return a JSON object with beats and critic_notes. Write critic_notes in English. Include every "
            "beat with its original beat_id and narration in the requested target language."
        )
        usr_p = f"""
Target language {language} | Mode {narrative_mode}
Current words {cur_words} | Target words about {target_words}
Story bible
{json.dumps(bible_mini, ensure_ascii=False)}{lawyer_alert_block}
Avoid these phrases
{json.dumps(editorial_plan.get("banned_cliches", []), ensure_ascii=False)}
Read the continuous narration from beginning to end
{full_read_aloud}

Shots and dialogue for verification
{json.dumps([{"shots": g["shot_ids"], "vis": g.get("visual_summary", ""), "dlg": g.get("dialogue_snippets", ""), "story": g.get("story_meaning", "")} for g in groups], ensure_ascii=False)}

Draft
{json.dumps({"angle_summary": draft_script.get("angle_summary", ""), "beats": beats}, ensure_ascii=False)}
"""
        try:
            refined = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="medium")
            if isinstance(refined, dict) and isinstance(refined.get("beats"), list) and len(refined["beats"]) >= 2:
                # Pass raw beat_id & narration straight into atomic validator (no coercion, no dropping empty items!)
                raw_p = [
                    {
                        "beat_id": b.get("beat_id") if isinstance(b, dict) else None,
                        "narration": b.get("narration") if isinstance(b, dict) else None,
                    }
                    for b in refined["beats"]
                ]
                updated, applied, errs = apply_narration_patches(draft_script, frozen_plan, raw_p, atomic=True)
                if errs:
                    logger.warning("🛡️ [Contract Guard] Pass 3B full-JSON batch bị từ chối (%s) — giữ nguyên bản nháp 3A.", errs[:4])
                    return draft_script
                if refined.get("critic_notes"):
                    updated["critic_notes"] = refined["critic_notes"]
                return updated
        except Exception as exc:
            logger.warning("Pass 3B Self-Critic lỗi (%s), giữ bản nháp 3A.", exc)
        return draft_script

    @staticmethod
    def _sanitize_script(
        script: dict[str, Any],
        editorial_plan: dict[str, Any],
        shot_catalog: dict[str, Any],
        comprehension: dict[str, Any],
        narrative_mode: str,
        allow_original_inserts: bool,
        max_original_inserts: int,
        hook_mode: str = "original_cold_open",
        hook_duration_sec: float = 5.0,
        srt_cues: list[dict[str, Any]] | None = None,
        language: str = "en",
    ) -> dict[str, Any]:
        review_checked = analysis_enabled('review') and script.get('review_checked') is True
        srt_cues = srt_cues or []
        all_shots = [s for s in (shot_catalog.get("shots") or []) if s.get("usable")]
        unusable_set = set((comprehension.get("content_profile") or {}).get("unusable_shot_ids") or [])
        valid_shots = [s for s in all_shots if s["shot_id"] not in unusable_set]
        if not valid_shots:
            valid_shots = all_shots
        if review_checked:
            allowed = set(comprehension.get('overview_shot_ids') or [])
            for beat in script['beats']:
                allowed.update(beat['review_evidence']['verified_ids'])
            valid_shots = [sh for sh in valid_shots if sh['shot_id'] in allowed and sh['shot_id'] not in unusable_set]
        shot_map = {s["shot_id"]: s for s in valid_shots}
        src_dur = float(shot_catalog.get("duration_sec") or 60.0)

        # Helper: pick a single clean Atomic Shot interval (NEVER crosses shot boundary on silent/highlight videos!)
        audio_type = str((comprehension.get("content_profile") or {}).get("source_audio_type") or "narrated_video")
        is_silent_or_music = (audio_type == "silent_or_music") or (narrative_mode == "non_linear") or (not srt_cues)

        def _fit_clean_hook_interval(sh: dict[str, Any], target_max: float = 8.0) -> tuple[float, float] | None:
            safe_s = round(sh["start"] + 0.04, 2)
            safe_e = round(sh["end"] - 0.04, 2)
            if safe_e - safe_s < 1.5:
                return None
            # For silent/music videos: play the FULL natural Atomic Shot (flexible up to target_max, never hard-cut at 5s!)
            if is_silent_or_music:
                end_clamped = round(min(safe_e, safe_s + target_max), 2)
                return (safe_s, end_clamped) if (end_clamped - safe_s >= 1.5) else None
            # For speech videos: snap strictly to COMPLETE sentence boundaries (1.5s–9.5s) — NEVER cut mid-sentence!
            snapped = snap_insert_to_complete_sentence(
                safe_s,
                min(safe_e, safe_s + max(7.0, target_max)),
                srt_cues,
                src_dur,
                min_dur=1.5,
                max_dur=max(8.5, target_max + 1.5),
            )
            if snapped:
                return snapped
            # Only fallback to full single shot if no speech cue overlaps it
            end_clamped = round(min(safe_e, safe_s + target_max), 2)
            return (safe_s, end_clamped) if (end_clamped - safe_s >= 1.5) else None

        # Build ranked Peak Visual Hook candidates (Pass 1 best_hook_shot_ids > top visual_appeal groups > Pass 2 hook_shot_ids)
        # Strictly prefers peak climax/reveal shots AFTER the first 15% of the video to avoid boring talking-head intros!
        peak_candidates: list[str] = []
        for sid in (comprehension.get("content_profile") or {}).get("best_hook_shot_ids") or []:
            if sid in shot_map and sid not in peak_candidates:
                peak_candidates.append(sid)
        comp_groups = comprehension.get("shot_groups") or []
        ranked_groups = sorted(
            comp_groups,
            key=lambda g: (
                int(g.get("visual_appeal") or g.get("intensity") or 5),
                1 if (src_dur > 60.0 and float(g.get("start") or 0.0) >= src_dur * 0.15) else 0,
                int(g.get("intensity") or 5),
            ),
            reverse=True,
        )
        for g in ranked_groups[:6]:
            for sid in (g.get("shot_ids") or []):
                if sid in shot_map and sid not in peak_candidates:
                    peak_candidates.append(sid)
                    break
        for sid in (editorial_plan.get("hook_shot_ids") or []):
            if sid in shot_map and sid not in peak_candidates:
                peak_candidates.append(sid)

        # Prioritize peak shots that are NOT in the boring first 15% intro zone (if such peak shots exist)
        non_intro_peaks = [sid for sid in peak_candidates if src_dur <= 60.0 or shot_map[sid]["start"] >= src_dur * 0.15]
        ordered_peaks = non_intro_peaks + [sid for sid in peak_candidates if sid not in non_intro_peaks]

        # Build Cold Open Original Hook at start (locked to 1 clean Atomic Shot or complete sentence)
        # In multi-source mode, STRICTLY prioritize Link #1 (V1_*) as the primary Hook source!
        multi_src = comprehension.get("multi_source_info") or {}
        primary_hook_prefix = str(multi_src.get("primary_hook_prefix") or "") if int(multi_src.get("count") or 0) >= 2 else ""
        if primary_hook_prefix:
            v1_peaks = [sid for sid in ordered_peaks if sid.startswith(primary_hook_prefix)]
            if not v1_peaks:
                v1_shots = [s for s in valid_shots if s["shot_id"].startswith(primary_hook_prefix) and (s["end"] - s["start"]) >= 1.8]
                v1_shots.sort(key=lambda s: float(s.get("motion_score") or 0.0), reverse=True)
                v1_peaks = [s["shot_id"] for s in v1_shots[:4]]
            ordered_peaks = v1_peaks + [sid for sid in ordered_peaks if sid not in v1_peaks]

        cold_open_hook: dict[str, Any] = {"enabled": False, "start": 0.0, "end": 0.0, "shot_id": ""}
        if (hook_mode or "").lower() == "original_cold_open":
            hook_sids = (list(editorial_plan['hook_shot_ids']) if review_checked
                         else list(ordered_peaks))
            good_shots = [s for s in valid_shots if (s["end"] - s["start"]) >= 2.2]
            if not hook_sids and good_shots:
                pool = [s for s in good_shots if src_dur <= 60.0 or s["start"] >= src_dur * 0.15] or good_shots
                best_sh = max(pool, key=lambda s: float(s.get("motion_score") or 0.0))
                hook_sids = [best_sh["shot_id"]]
            for hsid in hook_sids:
                fit = _fit_clean_hook_interval(shot_map[hsid], target_max=max(7.5, float(hook_duration_sec or 7.5)))
                if fit:
                    cold_open_hook = {
                        "enabled": True,
                        "start": fit[0],
                        "end": fit[1],
                        "shot_id": hsid,
                        "source_video": str(shot_map[hsid].get("source_video") or ""),
                    }
                    break

        beats_in = script.get("beats") if isinstance(script.get("beats"), list) else []
        clean_beats: list[dict[str, Any]] = []
        inserts_used = 0

        for idx, b in enumerate(beats_in, start=1):
            if not isinstance(b, dict):
                continue
            narration = str(b.get("narration") or "").strip()
            if not narration:
                continue

            raw_sids = b.get("shot_ids") if isinstance(b.get("shot_ids"), list) else []
            sids = [sid for sid in raw_sids if sid in shot_map]

            if review_checked and (not sids or sids != raw_sids):
                raise ValueError(f'Đoạn {idx} thiếu cảnh đã duyệt.')

            # Fallback if AI picked an invalid/filtered shot_id: map proportionally
            if not sids and valid_shots:
                pos = int(((idx - 1) / max(1, len(beats_in))) * len(valid_shots))
                pos = max(0, min(len(valid_shots) - 1, pos))
                sids = [valid_shots[pos]["shot_id"]]

            # NOTE: Never blindly swap Beat 1's shot_ids after narration is already written
            # (that would break voice-to-image sync!). Peak-opening selection is enforced jointly
            # with narration in Pass 1 (best_hook_shot_ids) + Pass 2 + Pass 3A + Pass 3B!

            starts = [shot_map[sid]["start"] for sid in sids]
            ends = [shot_map[sid]["end"] for sid in sids]
            sr = [round(min(starts), 2), round(max(ends), 2)]

            ins = b.get("original_insert") if isinstance(b.get("original_insert"), dict) else {}
            clean_ins = {"enabled": False, "start": 0.0, "end": 0.0, "reason": ""}
            if (
                allow_original_inserts
                and (not is_silent_or_music)
                and inserts_used < max_original_inserts
                and ins.get("enabled")
            ):
                i_s = max(0.0, min(src_dur, float(ins.get("start") or 0.0)))
                i_e = max(i_s, min(src_dur, float(ins.get("end") or 0.0)))
                snapped = snap_insert_to_complete_sentence(i_s, i_e, srt_cues, src_dur)
                if snapped and review_checked:
                    origin = shot_map.get(ins.get('shot_id'))
                    if not origin or not (
                        max(origin['start'], origin.get('clean_start', origin['start'])) <= snapped[0]
                        and snapped[1] <= min(origin['end'], origin.get('clean_end', origin['end']))
                    ):
                        snapped = None
                if snapped:
                    ov_words = sum(
                        len((c.get("text") or "").split())
                        for c in srt_cues
                        if c["end"] >= snapped[0] + 0.1 and c["start"] <= snapped[1] - 0.1
                    )
                    ov_forbidden = any(
                        (not rs.get("usable", True) and str(rs.get("unusable_reason") or "") != "too_short")
                        or (str(rs.get("shot_id") or "") in unusable_set)
                        for rs in (shot_catalog.get("shots") or [])
                        if isinstance(rs, dict)
                        and float(rs.get("start") or 0.0) < snapped[1]
                        and float(rs.get("end") or 0.0) > snapped[0]
                    )
                    if ov_words >= 4 and not ov_forbidden:
                        clean_ins = {
                            "enabled": True,
                            "start": snapped[0],
                            "end": snapped[1],
                            "source_video": str(shot_map[sids[0]].get("source_video") or "") if (sids and sids[0] in shot_map) else "",
                            "reason": str(ins.get("reason") or ""),
                        }
                        inserts_used += 1

            leaks = find_meta_leakage(narration)
            if leaks:
                logger.warning("🛡️ [Anti-Meta Guard] Đã lọc cụm lộ quy trình ở Beat #%d: %s", idx, leaks[:3])
                cleaned_nar = strip_meta_leakage_sentences(narration)
                if cleaned_nar and not find_meta_leakage(cleaned_nar):
                    narration = cleaned_nar
                else:
                    # visual_focus is English editorial metadata. Never read it in a localized voiceover.
                    lang = language.lower()[:2]
                    vf_clean = strip_meta_leakage_sentences(str(b.get("visual_focus") or "").strip())
                    if lang == "en" and vf_clean and not find_meta_leakage(vf_clean):
                        narration = vf_clean
                    else:
                        narration = _SCENE_BRIDGE.get(lang, _SCENE_BRIDGE["en"])

            raw_role = str(b.get("role") or "").strip().lower()
            if raw_role not in ("hook", "setup", "escalation", "climax", "payoff"):
                raw_role = "hook" if (idx == 1 and narrative_mode in ("chronological", "non_linear", "multi_compilation")) else "escalation"

            clean_beats.append({
                "beat_id": idx,
                "role": raw_role,
                "narrative_mode": narrative_mode,
                "nosub_subtype": str((comprehension.get("content_profile") or {}).get("nosub_subtype") or ""),
                "section": str(b.get("section") or f"Section {idx}"),
                "narration": narration,
                "shot_ids": sids,
                "source_range": sr,
                "visual_focus": str(b.get("visual_focus") or ""),
                "mood": str(b.get("mood") or "dramatic").strip().lower(),
                "original_insert": clean_ins,
                **({'review_evidence': b['review_evidence'], 'review_language': language,
                    'action_anchor': b.get('action_anchor') or {}} if review_checked else {}),
            })

        if not clean_beats:
            raise RuntimeError("Bộ óc AI không sinh được Beat kịch bản nào hợp lệ.")

        # NOTE (v1.3): NEVER forcibly inject random middle original_inserts when AI decided against them!
        return {
            "title": str(comprehension.get("source_title") or ""),
            "angle_summary": str(script.get("angle_summary") or ""),
            "narrative_mode": narrative_mode,
            "nosub_subtype": str((comprehension.get("content_profile") or {}).get("nosub_subtype") or ""),
            "critic_notes": str(script.get("critic_notes") or ""),
            "cold_open_hook": cold_open_hook,
            **({k: script[k] for k in ('review_checked', 'review_language', 'plan_id', 'plan_revision')}
               if review_checked else {}),
            "beats": clean_beats,
        }

    def tighten_overlong_beats(
        self,
        job_dir: str | Path,
        overlong_items: list[dict[str, Any]],
        language: str = "en",
    ) -> dict[int, str]:
        """Tighten specific Beat narrations whose measured TTS WAV exceeded available scene footage."""
        if not overlong_items:
            return {}
        review = analysis_enabled('review')
        instruction = ("Keep the exact anchor_phrase if supplied. Use natural speech. "
                       if review else "Use natural spoken language. ")
        sys_p = (
            "You edit voiceovers to fit the footage. The following lines run longer than their scenes. "
            "Shorten each narration in the requested target language to at most max_words. Preserve the "
            f"meaning, wit and flow into neighboring lines. {instruction}"
            'Return only JSON in this format\n{"rewrites": [{"beat_id": 1, "narration": "Shortened line"}]}.'
        )
        usr_p = (f"Target language {language}\nLines to shorten to fit their footage\n"
                 f"{json.dumps(overlong_items, ensure_ascii=False, indent=2)}")
        try:
            res = self.llm.ask_json(sys_p, usr_p, job_dir=str(job_dir), prefer_tier="low")
            out: dict[int, str] = {}
            for item in (res.get("rewrites") if isinstance(res, dict) else None) or []:
                if not isinstance(item, dict):
                    continue
                bid = int(item.get("beat_id") or 0)
                txt = str(item.get("narration") or "").strip()
                if bid <= 0 or not txt:
                    continue
                if review:
                    from review_engine.review_evidence import keeps_anchor
                    original = next((b for b in overlong_items if b.get('beat_id') == bid), None)
                    if not original or find_meta_leakage(txt) or not keeps_anchor(
                            {'action_anchor': {'phrase': original.get('anchor_phrase')}}, txt):
                        continue
                out[bid] = txt
            return out
        except Exception as exc:
            if review and isinstance(exc, InterruptedError):
                raise
            logger.warning("⚠️ Không rút gọn tự động được Beat vượt thời lượng (%s).", exc)
            return {}
