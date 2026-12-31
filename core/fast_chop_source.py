"""Prepare the original media for audio-based Fast Chop splitting."""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from core import cancel_manager
from core.downloader_processor import DownloaderProcessor


def prepare_fast_chop_source(url: str, raw_mp4: Path, *, log, on_metadata_ready=None,
                             on_audio_ready=None, check_cancelled=cancel_manager.check_cancelled) -> dict:
    start = monotonic()
    info = DownloaderProcessor.download_high_res_video(
        url, str(raw_mp4), preserve_original_language=True, fast_chop=True,
        on_metadata_ready=on_metadata_ready, on_audio_ready=on_audio_ready, check_cancelled=check_cancelled,
    ) or {}
    cancel_manager.check_cancelled()
    if not raw_mp4.is_file():
        raise RuntimeError('Không tải được file video gốc 1080p để băm nhanh.')

    action = 'Dùng lại nguồn' if info.get('_skipped') else 'Tải và ghép nguồn'
    size_mb = raw_mp4.stat().st_size / 1e6
    log(f'📥 [Băm Nhanh] {action} {size_mb:.1f} MB · {monotonic() - start:.1f}s.')
    return info


class SourcePrefetch:
    """Keep an unclaimed download isolated until the queue actually selects this job."""

    def __init__(self, pool: ThreadPoolExecutor, root: Path, job_id: int, url: str, log):
        self.job_id = job_id
        self.url = url
        self.stop = Event()
        self._metadata = Future()
        root.mkdir(parents=True, exist_ok=True)
        self._folder = TemporaryDirectory(dir=root, prefix=f'prefetch_{job_id}_', ignore_cleanup_errors=True)
        self._raw = Path(self._folder.name) / 'source_original_1080p.mp4'
        self._future = pool.submit(
            prepare_fast_chop_source, url, self._raw, log=log,
            on_metadata_ready=self._remember_metadata, check_cancelled=self._check_cancelled,
        )

    def _remember_metadata(self, metadata):
        if not self._metadata.done():
            self._metadata.set_result(dict(metadata))

    def _check_cancelled(self):
        if self.stop.is_set():
            raise InterruptedError('Đã hủy tải trước.')
        cancel_manager.check_cancelled()

    def discard(self):
        self.stop.set()
        self._future.cancel()
        self._future.add_done_callback(lambda _: self._folder.cleanup())

    def take(self, raw_mp4: Path, on_metadata_ready) -> dict:
        """Promote only the completed transfer; no speculative files live in the job directory."""
        try:
            # Only a claimed job can spend AI tokens, even when its transfer is still running.
            wait((self._metadata, self._future), return_when=FIRST_COMPLETED)
            self._check_cancelled()
            if self._metadata.done():
                on_metadata_ready(self._metadata.result())
            info = self._future.result()
            self._check_cancelled()
            if raw_mp4.exists():
                raise FileExistsError(raw_mp4)
            sidecar = self._raw.with_suffix('.source.json')
            if sidecar.exists():
                sidecar.replace(raw_mp4.with_suffix('.source.json'))
            self._raw.replace(raw_mp4)
            return info
        finally:
            self.discard()
