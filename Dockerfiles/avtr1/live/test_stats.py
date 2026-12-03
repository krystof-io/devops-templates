#!/usr/bin/env python3
"""Tests for kio_stats. Standard library only:  python3 live/test_stats.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kio_stats as st  # noqa: E402


def main() -> None:
    st.BUILD_FILE = "/nonexistent/kio-build.txt"
    s = st.snapshot(mode="idle", engine="text-in", now=10.0)
    assert s["session"] == {"active": False, "avatar": "", "seconds": None, "mode": "idle", "engine": "text-in"}
    assert s["picture"]["fps"] is None and s["tags"] is None and s["build"] == {"built": None}
    assert s["voice"] == {"first_audio_s": None, "replies": 0, "fillers": 0, "at": None}

    # A steady 25 frames a second for 12 s.
    st.session_started("selene", now=100.0)
    for i in range(300):
        st.frame(now=100.0 + (i + 1) * 0.04)
    s = st.snapshot(mode="thinking", now=112.0)
    assert s["session"]["active"] and s["session"]["avatar"] == "selene" and s["session"]["seconds"] == 12.0
    assert abs(s["picture"].pop("fps") - 25.0) <= 0.2, s
    assert s["picture"] == {"frames": 300, "stalls": 0, "longest_gap_ms": 40}, s["picture"]

    # A young session is measured over its own age; under a second there is no figure yet.
    st.session_started("selene", now=200.0)
    for i in range(50):
        st.frame(now=200.0 + (i + 1) * 0.04)
    assert abs(st.snapshot(now=202.0)["picture"]["fps"] - 25.0) <= 0.5
    assert st.snapshot(now=200.5)["picture"]["fps"] is None

    # A hitch: half a second with no frame is one stall; 120 ms of jitter is not.
    st.session_started("selene", now=300.0)
    t = 300.0
    for gap in [0.04] * 50 + [0.12] + [0.04] * 20 + [0.5] + [0.04] * 60:
        t += gap
        st.frame(now=t)
    s = st.snapshot(now=t)
    assert s["picture"]["stalls"] == 1 and s["picture"]["longest_gap_ms"] == 500 and s["picture"]["fps"] < 25.0, s["picture"]

    # The picture stops: the rate falls to nothing within the window.
    assert st.snapshot(now=t + 6.0)["picture"]["fps"] == 0.0

    # A new session starts its counts again; an ended one reports nothing live.
    st.session_started("arachne", now=400.0)
    assert st.snapshot(now=400.2)["picture"] == {"fps": None, "frames": 0, "stalls": 0, "longest_gap_ms": 0}
    st.session_ended()
    s = st.snapshot(now=401.0)
    assert not s["session"]["active"] and s["session"]["avatar"] == "" and s["picture"]["fps"] is None

    # Replies: tags off, then tagged with one failed call; fillers counted.
    st.reply(first_audio_s=0.1712, moods=None, tag_calls=None)
    s = st.snapshot(now=402.0)
    assert s["voice"]["first_audio_s"] == 0.171 and s["voice"]["replies"] == 1 and s["tags"] == {"on": False}
    st.reply(first_audio_s=3.58, moods=["warm", "", "", "sad"],
             tag_calls=[{"seconds": 0.7, "ok": True, "sentences": 2}, {"seconds": 8.005, "ok": False, "sentences": 2}])
    st.filler()
    s = st.snapshot(now=403.0)
    assert s["tags"] == {"on": True, "sentences": 4, "untagged": 2, "calls": 2, "slowest_s": 8.005, "failed": 1}, s["tags"]
    assert s["voice"]["replies"] == 2 and s["voice"]["fillers"] == 1 and s["voice"]["at"] > 0
    print("kio_stats: all tests passed")


if __name__ == "__main__":
    main()
