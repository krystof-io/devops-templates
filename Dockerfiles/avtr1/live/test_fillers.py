#!/usr/bin/env python3
"""Tests for kio_fillers. Standard library only:  python3 live/test_fillers.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kio_fillers import FillerTimer, lines, pick  # noqa: E402


def main() -> None:
    text = " One moment, Sir.\n\nStill on it.\r\n  Checking {tool} now.\n"
    assert lines(text) == ["One moment, Sir.", "Still on it.", "Checking {tool} now."]
    rng = random.Random(3)
    # No tool name: the {tool} line is never chosen. Never the same line twice running.
    last = ""
    for _ in range(50):
        line = pick(text, last=last, rng=rng)
        assert line in ("One moment, Sir.", "Still on it.") and line != last
        last = line
    seen = {pick(text, tool="web_extract", rng=rng) for _ in range(60)}
    assert "Checking web extract now." in seen and len(seen) == 3
    assert pick("", rng=rng) == "" and pick("Only {tool}.", rng=rng) == ""
    assert pick("Just this.", last="Just this.", rng=rng) == "Just this."  # a list of one may repeat

    on = dict(quiet=True, voice=True, on=True, after_s=4.0, every_s=12.0)
    t = FillerTimer()
    assert not t.due(0.0, mode="tool", **on) and not t.due(3.9, mode="tool", **on)
    assert t.due(4.0, mode="tool", **on)
    t.spoke(4.0)
    assert not t.due(10.0, mode="tool", **on) and not t.due(15.9, mode="thinking", **on)  # spacing
    assert t.due(16.0, mode="thinking", **on)  # thinking <-> tool is one stretch of work

    # None without "voice", none with fillers off, none in any other mode.
    for change in ({"voice": False}, {"on": False}):
        t = FillerTimer()
        t.due(0.0, mode="tool", **{**on, **change})
        assert not t.due(60.0, mode="tool", **{**on, **change})
    t = FillerTimer()
    for mode in ("idle", "speaking", "listening", "waiting"):
        t.due(0.0, mode=mode, **on)
        assert not t.due(60.0, mode=mode, **on)

    # Leaving the mode starts the wait again; so does her own speech.
    t = FillerTimer()
    t.due(0.0, mode="tool", **on)
    t.due(3.0, mode="speaking", **on)
    assert not t.due(5.0, mode="tool", **on) and not t.due(8.9, mode="tool", **on) and t.due(9.0, mode="tool", **on)
    t = FillerTimer()
    t.due(0.0, mode="tool", **on)
    t.due(3.0, mode="tool", **{**on, "quiet": False})  # she is saying a sentence of the reply
    assert not t.due(5.0, mode="tool", **on) and not t.due(8.9, mode="tool", **on) and t.due(9.0, mode="tool", **on)
    print("kio_fillers: all tests passed")


if __name__ == "__main__":
    main()
