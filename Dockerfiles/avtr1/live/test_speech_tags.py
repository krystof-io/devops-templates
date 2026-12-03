#!/usr/bin/env python3
"""Tests for kio_speech_tags. Standard library only:  python3 live/test_speech_tags.py"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kio_speech_tags as tags  # noqa: E402
from kio_speech_tags import MoodQueue, build_messages, describe_moods, map_problems, mood_names, parse_moods, render  # noqa: E402

HIGGS = {"amused": "<|emotion:amusement|>", "sad": "<|emotion:sadness|>", "neutral": ""}
VOX = {"amused": "amused, smiling", "sad": "quiet and sad"}
# The object form: the direction with guidance for the tagger beside it.
NOTED = {"warm": "<|emotion:contentment|>",
         "aroused": {"say": "<|emotion:arousal|>", "when": "only for intimate sentences"},
         "hushed": {"say": "<|style:whispering|>"}}
ALLOWED = {"neutral", "warm", "amused", "sad", "tender"}


def test_render() -> None:
    def higgs(text, mood, style=""):
        return render(text, mood=mood, style=style, mood_map=HIGGS, join="", template="{style}{text}")

    def vox(text, mood, style=""):
        return render(text, mood=mood, style=style, mood_map=VOX, join=", ", template="({style}){text}")

    assert higgs("Hello.", "amused") == "<|emotion:amusement|>Hello."
    assert higgs("Hello.", "amused", "<|prosody:speed_slow|>") == "<|prosody:speed_slow|><|emotion:amusement|>Hello."
    # Nothing the table does not hold ever reaches Higgs, which would read it aloud.
    for mood in ("neutral", "", "excited", "whisper", "<|emotion:made_up|>", "nonsense"):
        assert higgs("Hello.", mood) == "Hello.", mood
        assert higgs("Hello.", mood, "<|style:whispering|>") == "<|style:whispering|>Hello."
    # VoxCPM2: ONE leading parenthetical, no space after it.
    assert vox("Hello.", "sad") == "(quiet and sad)Hello."
    assert vox("Hello.", "sad", "warm, low voice") == "(warm, low voice, quiet and sad)Hello."
    assert vox("Hello.", "neutral", "warm, low voice") == "(warm, low voice)Hello."
    assert vox("Hello.", "neutral") == "Hello."
    # An empty table (OmniVoice, or tags off) is exactly the old behaviour.
    assert render("Hi.", mood="sad", style="", mood_map={}, join="", template="{style}{text}") == "Hi."
    assert render("Hi.", mood="sad", style="X", mood_map={}, join="", template="{style}{text}") == "XHi."
    # The object form renders its "say"; "when" is for the tagger and is never spoken.
    for mood, want in (("aroused", "<|emotion:arousal|>Hi."), ("hushed", "<|style:whispering|>Hi."),
                       ("warm", "<|emotion:contentment|>Hi.")):
        assert render("Hi.", mood=mood, style="", mood_map=NOTED, join="", template="{style}{text}") == want
    # "neutral" is never rendered, even by a table that (wrongly) gives it a direction.
    assert render("Hi.", mood="neutral", style="", mood_map={"neutral": "X"}, join="", template="{style}{text}") == "Hi."


def test_parse() -> None:
    assert parse_moods('["warm", "Amused ", "furious"]', 3, ALLOWED) == ["warm", "amused", "neutral"]
    assert parse_moods('Here you go:\n```json\n["sad"]\n```', 1, ALLOWED) == ["sad"]
    assert parse_moods('[{"mood": "tender"}, 7, null]', 3, ALLOWED) == ["tender", "neutral", "neutral"]
    assert parse_moods('["warm"]', 3, ALLOWED) == ["warm", "", ""]  # too few: the rest go untagged
    assert parse_moods('["warm", "sad", "sad"]', 2, ALLOWED) == ["warm", "sad"]  # too many: ignored
    # The moods come from the table: a name it does not hold is neutral, one it holds is kept.
    assert parse_moods('["hushed", "whisper", "aroused"]', 3, mood_names(NOTED)) == ["hushed", "neutral", "aroused"]
    assert parse_moods('["hushed", "warm"]', 2, mood_names(HIGGS)) == ["neutral", "neutral"]
    # "neutral" is always allowed, with any table, also an empty one.
    for table in ({}, VOX, NOTED, HIGGS):
        assert mood_names(table)[0] == "neutral" and mood_names(table).count("neutral") == 1
        assert parse_moods('["neutral"]', 1, mood_names(table)) == ["neutral"]
    assert mood_names(NOTED) == ["neutral", "warm", "aroused", "hushed"]  # the table's order
    for bad in ("", "warm", '{"moods": "warm"}', "[warm, sad]"):
        try:
            parse_moods(bad, 1, ALLOWED)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    assert map_problems(HIGGS) == [] and map_problems({}) == []
    assert map_problems(NOTED) == [] and map_problems([]) != []
    # Any name is a mood (the table is the list); only the shape is checked.
    assert map_problems({"amused": "x", "angry": "y", "furious": {"say": "z", "when": "rarely"}}) == []
    for bad, named in (({"sad": 3}, "'sad'"), ({"sad": {"when": "x"}}, "'sad'"), ({"sad": {"say": 1}}, "'sad'"),
                       ({"sad": {"say": "x", "when": 2}}, "'sad'"), ({"sad": {"say": "x", "wen": "y"}}, "'wen'"),
                       ({"sad": ["x"]}, "'sad'"), ({"Sad ": "x"}, "'Sad '"), ({"": "x"}, "''"),
                       ({"neutral": "x"}, "'neutral'")):
        found = map_problems(bad)
        assert len(found) == 1 and named in found[0], (bad, found)


def test_messages() -> None:
    m = build_messages("Moods: {moods}.", "  How did\nthe backup go? ", ["It failed.", "I am sorry.", "Looking now."],
                       ["serious", None, None], [1, 2], complete=False, mood_map=NOTED)
    # {moods} is the table's names after "neutral", each with its "when" in parentheses where given.
    assert m[0]["role"] == "system"
    assert m[0]["content"] == "Moods: neutral, warm, aroused (only for intimate sentences), hushed."
    assert describe_moods({}) == "neutral" and describe_moods(HIGGS) == "neutral, amused, sad"
    user = m[1]["content"]
    assert "How did the backup go?" in user and "1. [serious] It failed." in user and "2. I am sorry." in user
    assert "sentences 2, 3" in user and "exactly 2 mood names" in user and "more is coming" in user
    one = build_messages("p", "", ["Only this."], [None], [0], complete=True, mood_map={})[1]["content"]
    assert "(not known)" in one and "whole reply" in one and "sentence 1:" in one and "exactly 1 mood name," in one


class FakeTagger:
    """Stands in for the LLM: answers "warm" for everything, after `delay` seconds."""

    def __init__(self, delay: float = 0.0, fail: bool = False, answer: str | None = None) -> None:
        self.delay, self.fail, self.answer = delay, fail, answer
        self.asked: list[str] = []

    async def __call__(self, messages) -> str:
        user = messages[1]["content"]
        self.asked.append(user)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("tagger is down")
        if self.answer is not None:
            return self.answer
        count = int(user.rsplit("exactly ", 1)[1].split()[0])
        return "[" + ", ".join(['"warm"'] * count) + "]"


async def test_queue() -> None:
    loop = asyncio.get_running_loop()

    def queue(tagger, wait_s, table={"warm": "w"}):
        return MoodQueue(tagger, prompt="p {moods}", context=lambda: "the question", wait_s=wait_s, mood_map=table)

    # 1. The reply completes inside the limit: ONE call tags all of it, and the start waits for it.
    tagger = FakeTagger(delay=0.05)
    q = queue(tagger, 1.0)
    t0 = loop.time()
    q.add("One sentence here.")
    await asyncio.sleep(0.02)
    q.add("A second one.")
    await asyncio.sleep(0.02)
    assert tagger.asked == []  # nothing is asked while the reply is still arriving
    q.done()
    await q.hold()
    assert 0.07 < loop.time() - t0 < 0.5, loop.time() - t0  # released when tagged, not at the limit
    assert len(tagger.asked) == 1 and "whole reply" in tagger.asked[0] and "the question" in tagger.asked[0]
    assert [q.take(0), q.take(1)] == ["warm", "warm"] and q.calls[0]["ok"] and q.calls[0]["sentences"] == 2
    q.close()

    # 2. The limit passes first: she starts at the limit, the first call went out before it,
    #    and later sentences are tagged in batches that see what was already chosen.
    tagger = FakeTagger(delay=0.03)
    tags.LEAD_S = 0.1
    q = queue(tagger, 0.3)
    t0 = loop.time()
    q.add("First sentence.")
    q.add("Second sentence.")
    await q.hold()
    assert 0.28 < loop.time() - t0 < 0.45, loop.time() - t0
    assert len(tagger.asked) == 1 and "more is coming" in tagger.asked[0]
    assert q.take(0) == "warm"
    q.add("Third sentence.")
    q.add("Fourth sentence.")
    await asyncio.sleep(0.1)
    assert len(tagger.asked) == 2 and "1. [warm] First sentence." in tagger.asked[1] and "sentences 3, 4" in tagger.asked[1]
    assert [q.take(1), q.take(2), q.take(3)] == ["warm", "warm", "warm"]
    q.done()
    await asyncio.sleep(0.05)
    assert len(tagger.asked) == 2  # nothing left to label
    q.close()

    # 3. A slow tagger: speech starts at the limit, untagged, and a label that comes back
    #    for a sentence already spoken is not used.
    tagger = FakeTagger(delay=0.4)
    q = queue(tagger, 0.15)
    t0 = loop.time()
    q.add("First sentence.")
    q.add("Second sentence.")
    q.done()
    await q.hold()
    assert 0.13 < loop.time() - t0 < 0.3, loop.time() - t0
    assert q.take(0) == ""
    await asyncio.sleep(0.45)
    assert q.take(0) == "" and q.take(1) == "warm"  # the second was still waiting: it gets its label
    q.close()

    # 4. A failing tagger, and one that answers nonsense: untagged, no error, no waiting for the limit.
    for tagger in (FakeTagger(fail=True), FakeTagger(answer="I think it sounds warm.")):
        q = queue(tagger, 2.0)
        t0 = loop.time()
        q.add("First sentence.")
        q.done()
        await q.hold()
        assert loop.time() - t0 < 0.5 and q.take(0) == "" and q.calls[0]["ok"] is False and len(tagger.asked) == 1
        q.close()

    # 5. wait 0: never holds the start; sentences are asked about as they arrive.
    tagger = FakeTagger(delay=0.02)
    q = queue(tagger, 0.0)
    t0 = loop.time()
    q.add("First sentence.")
    await q.hold()
    assert loop.time() - t0 < 0.01 and q.take(0) == ""
    q.add("Second sentence.")
    await asyncio.sleep(0.08)
    assert q.take(1) == "warm"
    q.close()

    # 7. label(): a later sentence waits for its label only for the time that can be spared.
    tagger = FakeTagger(delay=0.1)
    q = queue(tagger, 0.0)
    q.add("First sentence.")
    q.take(0)
    q.add("Second sentence.")  # arrives while the call for the first is still out
    t0 = loop.time()
    await q.label(1, 0.05)  # not enough time: gives up, and the sentence would go untagged
    assert 0.04 < loop.time() - t0 < 0.09
    q.add("Third sentence.")
    await q.label(2, 1.0)  # waits through the call in flight and the one that covers it
    assert 0.1 < loop.time() - t0 < 0.4 and q.take(2) == "warm" and len(tagger.asked) == 2
    await q.label(2, 1.0)  # already decided: no wait
    assert loop.time() - t0 < 0.4
    q.close()

    # 8. A long reply: only the first batch is waited for at the start; the rest is labelled
    #    a batch at a time, each call shown only the reply around its sentences.
    tagger = FakeTagger(delay=0.03)
    q = queue(tagger, 1.0)
    t0 = loop.time()
    for i in range(35):
        q.add(f"Sentence number {i + 1}.")
    q.done()
    await q.hold()
    # (the call for the second batch may already be out when the start is released)
    assert loop.time() - t0 < 0.2 and len(tagger.asked) <= 2 and f"exactly {tags.BATCH} mood names" in tagger.asked[0]
    assert "(later sentences left out)" in tagger.asked[0] and "more is coming" in tagger.asked[0]
    assert "15. Sentence number 15." not in tagger.asked[0]
    assert all(q.take(i) == "warm" for i in range(tags.BATCH))
    await q.label(34, 1.0)
    assert len(tagger.asked) == 4 and q.take(34) == "warm"  # 10 + 10 + 10 + 5
    assert "(earlier sentences left out)" in tagger.asked[3] and "whole reply" in tagger.asked[3]
    assert "35. Sentence number 35." in tagger.asked[3] and "20. Sentence number 20." not in tagger.asked[3]
    q.close()

    # 6. A mood name the table does not hold is neutral, the same name is kept once the table
    #    holds it, and the tagger is offered the table's moods; a reply with no sentences settles at once.
    for table, want in (({"warm": "w"}, "neutral"), ({"warm": "w", "furious": {"say": "f", "when": "rarely"}}, "furious")):
        tagger = FakeTagger(answer='["furious"]')
        q = MoodQueue(tagger, prompt="p {moods}", context=lambda: "", wait_s=1.0, mood_map=table)
        seen: list[str] = []
        ask = q._ask

        async def spy(messages, ask=ask, seen=seen):
            seen.append(messages[0]["content"])
            return await ask(messages)

        q._ask = spy
        q.add("First sentence.")
        q.done()
        await q.hold()
        assert q.take(0) == want
        assert seen == ["p " + describe_moods(table)] and ("furious (rarely)" in seen[0]) == ("furious" in table)
        q.close()
    q = queue(FakeTagger(), 1.0)
    q.done()
    await asyncio.wait_for(q.hold(), 0.1)
    q.close()


def main() -> None:
    test_render()
    test_parse()
    test_messages()
    asyncio.run(test_queue())
    print("kio_speech_tags: all tests passed")


if __name__ == "__main__":
    main()
