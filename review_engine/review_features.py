"""Keep the enhanced analysis and editing path local to each Review AI job."""
from contextlib import contextmanager
from contextvars import ContextVar

CURRENT_MODE = ContextVar('review_video_mode', default='')


def analysis_enabled(mode: str = '') -> bool:
    return CURRENT_MODE.get() == 'review' and (not mode or mode == 'review')


@contextmanager
def review_scope():
    token = CURRENT_MODE.set('review')
    try:
        yield
    finally:
        CURRENT_MODE.reset(token)
