# Fillers: a short line she says when the agent has been working for a while
# and she has been silent ("One moment, Sir.").
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build. Standard library
# only:  python3 live/test_fillers.py
#
# The rules, in one place:
#   - Only while the mode (kio_avatar_mode) is "thinking" or "tool", only when the
#     client said replies are being spoken on its device ("voice": true with the
#     mode), and only when the avatar has fillers switched on (filler.on).
#   - Not before the agent has been working AND she has been silent for
#     filler.after_s; at most one per filler.every_s.
#   - The line comes from the avatar's own list for that mode (filler.thinking,
#     filler.tool; one line per row, saved from the tuning panel). The image ships
#     no lines: an empty list means no filler. Never the same line twice running.
#   - "{tool}" in a line is replaced by the tool's name when the client sent one
#     ("detail" with the mode); such a line is skipped when it did not.
#   - A filler is not part of any reply. Real reply text cuts it off; it never
#     cuts a reply (the engine only starts one in silence).

from __future__ import annotations

import random

BUSY_MODES = ("thinking", "tool")


def lines(text: str) -> list[str]:
    """The avatar's list, one line per row."""
    return [row.strip() for row in str(text or "").splitlines() if row.strip()]


def pick(text: str, *, last: str = "", tool: str = "", rng: random.Random | None = None) -> str:
    """One line from the list, not the one said last. "" when there is nothing to say."""
    tool = " ".join(tool.replace("_", " ").replace("-", " ").split())
    options = []
    for row in lines(text):
        if "{tool}" in row:
            if not tool:
                continue
            row = row.replace("{tool}", tool)
        options.append(row)
    if not options:
        return ""
    fresh = [o for o in options if o != last] or options
    return (rng or random).choice(fresh)


class FillerTimer:
    """Decides WHEN a filler is due. Call due() regularly with the present facts."""

    def __init__(self) -> None:
        self._busy_since: float | None = None
        self._quiet_since: float | None = None
        self._last_at: float | None = None

    def due(self, now: float, *, mode: str, quiet: bool, voice: bool, on: bool, after_s: float, every_s: float) -> bool:
        busy = mode in BUSY_MODES
        self._busy_since = (now if self._busy_since is None else self._busy_since) if busy else None
        self._quiet_since = (now if self._quiet_since is None else self._quiet_since) if quiet else None
        if not (busy and quiet and voice and on):
            return False
        assert self._busy_since is not None and self._quiet_since is not None
        if now - self._busy_since < after_s or now - self._quiet_since < after_s:
            return False
        return self._last_at is None or now - self._last_at >= every_s

    def spoke(self, now: float) -> None:
        self._last_at = now
