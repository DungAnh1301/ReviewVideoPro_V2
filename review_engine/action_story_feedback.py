"""Keep local diagnostics separate from the English instructions sent to the editor."""
from __future__ import annotations

from collections.abc import Iterable


class Feedback(str):
    """A display string with a separate model-facing description of the same issue."""

    def __new__(cls, vietnamese: str, english: str):
        value = super().__new__(cls, vietnamese)
        value.prompt_text = english
        return value

    def __getnewargs__(self):
        return str(self), self.prompt_text


def prompt_text(value: object) -> str:
    if isinstance(value, BaseException) and len(value.args) == 1 and not hasattr(value, 'prompt_text'):
        value = value.args[0]
    return getattr(value, 'prompt_text', str(value))


def join_feedback(items: Iterable[object], separator: str = ' ') -> Feedback:
    items = list(items)
    return Feedback(separator.join(map(str, items)), separator.join(map(prompt_text, items)))
