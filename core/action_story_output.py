"""Final-file checks and resumable ordered output for Action Story AI."""
from __future__ import annotations

import hashlib
import json
import subprocess
from decimal import Decimal, InvalidOperation
from pathlib import Path

from core.config_manager import atomic_write_json
from review_engine.action_story_feedback import Feedback


class ActionStoryRevisionRequired(ValueError):
    """Only editorial defects can trigger rewriting. Encoding and probe failures cannot."""


def check_streams(streams: list[dict], expected_sec: float | None = None) -> dict[str, float]:
    """Compare the unrounded interval where both streams are actually playing."""
    bounds = {}
    for kind in ("video", "audio"):
        stream = next((s for s in streams if s.get("codec_type") == kind
                       and not (s.get("disposition") or {}).get("attached_pic")), None)
        try:
            start = Decimal(str(stream["start_time"]))
            duration = Decimal(str(stream["duration"]))
            if not start.is_finite() or not duration.is_finite() or duration <= 0:
                raise ValueError
        except (TypeError, KeyError, InvalidOperation, ValueError) as exc:
            raise ValueError(f"Action Story AI thiếu luồng {kind} hoặc không đọc được thời lượng.") from exc
        bounds[kind] = start, start + duration
    (vs, ve), (ats, ae) = bounds["video"], bounds["audio"]
    overlap = min(ve, ae) - max(vs, ats)
    if abs(vs - ats) > Decimal('0.08') or abs(ve - ae) > Decimal('0.12'):
        raise ValueError("Action Story AI bị lệch mốc đầu hoặc cuối giữa hình và giọng đọc.")
    if expected_sec is not None and abs(overlap - Decimal(str(expected_sec))) > Decimal('0.15'):
        raise ValueError(f"MP4 dài {overlap}s, không khớp thời lượng giọng sau tốc độ {expected_sec:.3f}s.")
    if overlap <= 90:
        raise ActionStoryRevisionRequired(Feedback(
            f"Action Story AI chỉ đạt {overlap} giây phát chung sau tốc độ. "
            "Cần hơn 90 giây. Bổ sung ý có hình chứng minh để gần 100 giây.",
            f"Audio and video overlap for only {overlap} seconds at final speed. "
            "Exceed 90 seconds. Add details supported by the footage to reach about 100 seconds."))
    return {"duration_sec": float(overlap), "video_sec": float(ve - vs), "audio_sec": float(ae - ats)}


def verify_action_mp4(path: str | Path, expected_sec: float | None = None) -> dict[str, float]:
    cmd = ["ffprobe", "-v", "error", "-show_entries",
           "stream=codec_type,start_time,duration:stream_disposition=attached_pic", "-of", "json", str(path)]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, timeout=30,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        streams = json.loads(result.stdout)["streams"]
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"FFprobe không kiểm tra được {Path(path).name}. Dừng duyệt MP4.") from exc
    return check_streams(streams, expected_sec)


def action_settings(source: str, cfg: dict) -> dict:
    """Only effective settings. Changing an old percentage must never invalidate a plan."""
    settings = {k: cfg.get(k) for k in ("country_locale", "voice_provider", "auto_voice_by_ai", "voice_id",
                                         "final_volume_pct", "title_style", "title_custom_prompt", "max_quality_ai",
                                         "frame_sub")}
    count = int(cfg.get("split_parts") or 1)
    speed = float(cfg.get("final_speed", 1.0))
    if not 1 <= count <= 10 or not 0.75 <= speed <= 2.0:
        raise ValueError("Action Story AI cần 1–10 Part và tốc độ 0,75–2,00×.")
    return dict(settings, version=1, source=source, split_parts=count, final_speed=speed)


def settings_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def read_manifest(folder: Path) -> dict:
    path = folder / 'manifest.json'
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (ValueError, OSError) as exc:
        raise RuntimeError(f"Không đọc được {path}. Cần kiểm tra trạng thái đăng trước khi tiếp tục.") from exc


def action_checkpoint(folder: Path, job_id: int, account_id: int, settings: dict, *,
                      audio_mix: dict | None = None) -> dict:
    """Keep a single series and a verified prefix. Never infer ordering by sorting file names."""
    saved = read_manifest(folder)
    count = settings['split_parts']
    identity = dict(job_id=job_id, account_id=account_id, work_mode='action_story',
                    settings=settings, total_parts=count)
    if any(saved.get(k) != v for k, v in identity.items()):
        if saved.get('uploaded_parts'):
            raise RuntimeError('Cấu hình khác loạt đã đăng một phần. Khôi phục Motip của loạt đó để đăng tiếp.')
        saved = dict(identity, parts=[], action_parts=[], uploaded_parts=[])
    # The narration and edit plan are still valid after a music change. Only
    # invalidate unposted outputs, and never mix different versions in a posted series.
    if audio_mix is not None and saved.get('audio_mix') != audio_mix and not saved.get('uploaded_parts'):
        saved = dict(identity, audio_mix=audio_mix, parts=[], action_parts=[], uploaded_parts=[])
    verified = []
    for index, entry in enumerate((saved.get('action_parts') or [])[:count], 1):
        try:
            path = Path(entry['path'])
            if (entry['index'] != index or path.resolve().parent != folder.resolve()
                    or not path.is_file() or path.stat().st_size != entry['size']
                    or path.stat().st_mtime_ns != entry['mtime_ns']):
                break
            verify_action_mp4(path, entry['expected_sec'])
        except (KeyError, ValueError, TypeError, OSError):
            break
        verified.append(entry)
    if saved.get('uploaded_parts') and len(verified) != count:
        raise RuntimeError('Loạt đã đăng một phần có tệp bị đổi hoặc hỏng. Kiểm tra lại trước khi đăng tiếp.')
    saved['parts'] = [r['path'] for r in verified]
    saved['action_parts'] = verified
    atomic_write_json(folder / 'manifest.json', saved)
    return saved


def store_action_part(folder: Path, manifest: dict, index: int, path: Path, expected: float,
                      title: str, hashtags: str, qa: dict) -> None:
    if index != len(manifest['action_parts']) + 1 or index > manifest['total_parts']:
        raise ValueError('Thứ tự Part không khớp với kế hoạch Action Story AI.')
    record = dict(index=index, path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
                  title=title, hashtags=hashtags, caption=f'{title} {hashtags}'.strip(), expected_sec=expected, qa=qa)
    manifest['action_parts'].append(record)
    manifest['parts'].append(str(path))
    first = manifest['action_parts'][0]
    manifest.update(title=first['title'], hashtags=first['hashtags'], caption=first['caption'])
    (folder / 'caption.txt').write_text('\n'.join(
        f"Part {p['index']}  {p['caption']}" for p in manifest['action_parts']) + '\n', encoding='utf-8')
    atomic_write_json(folder / 'manifest.json', manifest)
