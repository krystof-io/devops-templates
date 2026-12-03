# Emotion tags: a small, separate LLM call decides the MOOD each sentence should
# be spoken in, and a table from the Deployment turns that mood into whatever the
# TTS model in use understands.
#
# Not upstream code. Copied to /opt/avtr-1/src/ at image build. Standard library
# only (the HTTP call is handed in), so it is unit-tested anywhere:
#   python3 live/test_speech_tags.py
#
#   sentences ──> MoodQueue ──(ask: the tagger LLM)──> a mood per sentence
#                                                         │
#   render(text, mood, the avatar's style, the manifest's table) ──> text for TTS
#
# THE TABLE (KIO_TAG_MAP_JSON, from the manifest) defines the moods. There is no
# list of moods in this file: the moods the tagger may choose are the table's
# names, plus "neutral", which is always allowed and never adds anything. Any
# other name in the tagger's answer counts as "neutral". Adding, removing or
# renaming a mood is therefore a manifest edit and a pod restart, and the tagger
# can only choose what the TTS model in use can render.
#
# Each name maps to the direction for the TTS model: an inline tag for Higgs
# ("<|emotion:amusement|>"), a descriptive phrase for VoxCPM2 ("amused, smiling").
# The value is that text, or an object that also carries guidance for the tagger:
#   "amused":  "<|emotion:amusement|>"
#   "aroused": {"say": "<|emotion:arousal|>", "when": "only for intimate sentences"}
# "when" is shown to the tagger in parentheses after the name, where the prompt has
# {moods}. A direction of "" adds nothing. Changing the TTS model means changing
# the table, not this file. Nothing here knows any model's tags, and with no list
# to compare against a misspelt name is not refused: it simply becomes a mood.
#
# TIMING (MoodQueue), with wait_s the avatar's "tags.wait_ms":
#   - The start of a reply is held until the reply is complete and tagged, at most
#     wait_s counted from its first complete sentence. A reply that finishes
#     inside the limit is tagged by ONE call that sees all of it.
#   - Otherwise she starts at the limit. A first call goes out LEAD_S before the
#     limit so the opening sentences are usually labelled by then; after that each
#     call sees everything that has arrived, with the moods already chosen, and
#     labels the sentences not yet spoken.
#   - A sentence whose label is not back when its turn comes is spoken untagged.
#     Speech never waits on the tagger beyond the limit, and a failed or
#     unreadable answer means untagged, never an error.
#   - One call labels at most BATCH sentences, the next ones to be spoken, and is
#     shown only the reply around them (WINDOW_BEFORE / WINDOW_AFTER sentences). A
#     long reply is therefore tagged a stretch at a time while it is being heard,
#     and only its first BATCH sentences are waited for at the start. (One call for
#     60 sentences of a 113-sentence reply ran into the time limit, 2026-11-23.)
#   - "Its turn" is when the sentence must go to the voice to be ready in time,
#     not the moment the previous one was generated: the voice generates much
#     faster than it speaks, so while earlier sentences are still being heard
#     the engine lets a sentence wait for its label (label(), with the time it
#     can spare). That wait is never heard.

from __future__ import annotations

import asyncio
import json
import re
from typing import Awaitable, Callable

# Always a mood, whatever the table holds, and never rendered.
NEUTRAL = "neutral"

# How long before the limit the first call is made when the reply is still
# arriving (never more than half the limit).
LEAD_S = 0.8
# The most sentences one call labels, and how much of the reply around them it is shown.
BATCH = 10
WINDOW_BEFORE = 8
WINDOW_AFTER = 4

_CONTEXT_CHARS = 2000


def _entry(value: object) -> tuple[str, str]:
    """A table value as (direction for the TTS model, guidance for the tagger). Unusable = ("", "")."""
    if isinstance(value, str):
        return value, ""
    if isinstance(value, dict):
        say, when = value.get("say"), value.get("when", "")
        if isinstance(say, str) and isinstance(when, str):
            return say, when.strip()
    return "", ""


def map_problems(mood_map: object) -> list[str]:
    """What is wrong with a mood table's shape, as text; empty when it is usable.

    Names are not checked against anything: the table is the list of moods.
    """
    if not isinstance(mood_map, dict):
        return ["not a JSON object"]
    out = []
    for mood, value in mood_map.items():
        if not mood or mood != mood.strip().lower():
            out.append(f"the mood name {mood!r} must be lower case, with no space around it")
        if isinstance(value, str):
            say = value
        elif isinstance(value, dict):
            say = value.get("say")
            extra = sorted(set(value) - {"say", "when"})
            if not isinstance(say, str):
                out.append(f'the value for {mood!r} has no "say" text (the direction for the TTS model)')
            if not isinstance(value.get("when", ""), str):
                out.append(f'"when" for {mood!r} is not text')
            if extra:
                out.append(f'the value for {mood!r} has {", ".join(map(repr, extra))}; only "say" and "when" are read')
        else:
            say = None
            out.append(f'the value for {mood!r} is neither text nor an object {{"say": ..., "when": ...}}')
        if mood == NEUTRAL and say:
            out.append(f'{NEUTRAL!r} is never rendered, so its direction must be "" (or leave it out)')
    return out


def mood_names(mood_map: dict) -> list[str]:
    """The moods the tagger may choose: "neutral", then the table's names in its order."""
    return [NEUTRAL] + [mood for mood in mood_map if mood != NEUTRAL]


def describe_moods(mood_map: dict) -> str:
    """What replaces {moods} in the prompt: each name, with its "when" in parentheses where the table gives one."""
    parts = []
    for mood in mood_names(mood_map):
        when = _entry(mood_map.get(mood, ""))[1]
        parts.append(f"{mood} ({when})" if when else mood)
    return ", ".join(parts)


def render(text: str, *, mood: str, style: str, mood_map: dict, join: str, template: str) -> str:
    """The text as the TTS model should receive it.

    `style` is the avatar's fixed direction, `mood` the tagger's choice for this
    sentence. Both present: joined with `join` into ONE direction (VoxCPM2 reads a
    single leading parenthetical; Higgs tags simply stack). The direction is then
    placed by `template` ({style} and {text}), exactly as a style alone always was.
    """
    piece = _entry(mood_map.get(mood, ""))[0] if mood and mood != NEUTRAL else ""
    direction = f"{style}{join}{piece}" if style and piece else (style or piece)
    if not direction:
        return text
    return template.replace("{style}", direction).replace("{text}", text)


def parse_moods(reply: str, count: int, allowed: object) -> list[str]:
    """The tagger's answer as `count` moods. "" = no usable answer for that sentence.

    Accepts a JSON list of names (or of objects with a "mood"), with or without
    text or a code fence around it. A name that is not in `allowed` (the table's
    names; "neutral" always is) becomes "neutral". Raises ValueError when there
    is no list at all.
    """
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON list in the tagger's answer")
    items = json.loads(reply[start:end + 1])
    if not isinstance(items, list):
        raise ValueError("the tagger's answer is not a list")
    out: list[str] = []
    for item in items[:count]:
        if isinstance(item, dict):
            item = item.get("mood")
        name = item.strip().lower() if isinstance(item, str) else ""
        out.append(name if name in allowed else NEUTRAL)  # type: ignore[operator]
    return out + [""] * (count - len(out))


def build_messages(prompt: str, context: str, sentences: list[str], moods: list[str | None], todo: list[int],
                   *, complete: bool, mood_map: dict) -> list[dict[str, str]]:
    """The chat request for one call: the whole reply so far, and which sentences to label.

    `moods` are the ones already chosen, per sentence; `mood_map` is the table,
    whose names (and "when" notes) replace {moods} in the prompt.
    """
    first, last = max(0, todo[0] - WINDOW_BEFORE), min(len(sentences), todo[-1] + 1 + WINDOW_AFTER)
    lines = ["(earlier sentences left out)"] if first else []
    for i in range(first, last):
        chosen = f"[{moods[i]}] " if moods[i] else ""
        lines.append(f"{i + 1}. {chosen}{sentences[i]}")
    if last < len(sentences):
        lines.append("(later sentences left out)")
    complete = complete and last == len(sentences)
    shown = moods[first:last]
    context = re.sub(r"\s+", " ", context).strip()[:_CONTEXT_CHARS]
    numbers = ", ".join(str(i + 1) for i in todo)
    user = (
        f"The message being answered:\n{context or '(not known)'}\n\n"
        f"The {'whole reply' if complete else 'reply so far (more is coming)'}, one numbered sentence per line"
        f"{'; a mood in brackets was already chosen' if any(shown) else ''}:\n" + "\n".join(lines) + "\n\n"
        f"Give the mood for sentence{'s' if len(todo) > 1 else ''} {numbers}: "
        f"a JSON list of exactly {len(todo)} mood name{'s' if len(todo) > 1 else ''}, in that order, and nothing else."
    )
    return [{"role": "system", "content": prompt.replace("{moods}", describe_moods(mood_map))}, {"role": "user", "content": user}]


class MoodQueue:
    """The moods of one reply's sentences, asked for in as few calls as the timing allows.

    add() each sentence as it is cut, done() when the reply is complete, hold()
    once before the first sentence is spoken, label(i, spare) to give a later
    sentence's label the time that can be spared, take(i) as sentence i goes to
    the voice. close() when finished or interrupted. `ask` is the LLM call:
    messages in, the answer's text out; it may raise. `mood_map` is the table
    (KIO_TAG_MAP_JSON): its names are the moods the tagger is offered.
    """

    def __init__(self, ask: Callable[[list[dict[str, str]]], Awaitable[str]], *, prompt: str,
                 context: Callable[[], str], wait_s: float, mood_map: dict) -> None:
        self._ask = ask
        self._mood_map = mood_map
        self._allowed = frozenset(mood_names(mood_map))
        self._prompt = prompt
        self._context = context
        self._wait_s = max(0.0, wait_s)
        self.sentences: list[str] = []
        self._moods: list[str | None] = []  # None = not decided yet; "" = goes out untagged
        self._taken = 0  # sentences before this index have gone to the voice
        self._complete = False
        self._armed = self._wait_s <= 0  # calls may be made (always, once the reply is complete)
        self._kick = asyncio.Event()
        self._settled = asyncio.Event()  # the reply is complete and its first BATCH sentences are decided
        self._answered = asyncio.Event()  # a call came back (for label())
        self._deadline: float | None = None
        self._task: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle | None = None
        # One entry per call, for the log: {"sentences", "seconds", "ok", "error"?}
        self.calls: list[dict[str, object]] = []

    def add(self, sentence: str) -> int:
        loop = asyncio.get_running_loop()
        if self._task is None:
            self._deadline = loop.time() + self._wait_s
            self._task = loop.create_task(self._run(), name="MoodQueue")
            if not self._armed:
                self._timer = loop.call_later(max(0.0, self._wait_s - min(LEAD_S, self._wait_s / 2)), self._arm)
        self.sentences.append(sentence)
        self._moods.append(None)
        self._settled.clear()
        self._kick.set()
        return len(self.sentences) - 1

    def done(self) -> None:
        """The reply is complete: label whatever is still unlabelled, now."""
        self._complete = True
        if self._task is None:
            self._settled.set()
        self._arm()

    def _arm(self) -> None:
        self._armed = True
        self._kick.set()

    async def hold(self) -> None:
        """Wait for the whole reply to be tagged, but never past the limit."""
        if self._deadline is None or self._settled.is_set():
            return
        remaining = self._deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return
        try:
            await asyncio.wait_for(self._settled.wait(), remaining)
        except asyncio.TimeoutError:
            pass

    async def label(self, index: int, spare_s: float) -> None:
        """Wait until sentence `index` has its label, for at most `spare_s` seconds."""
        loop = asyncio.get_running_loop()
        end = loop.time() + spare_s
        while self._moods[index] is None and self._armed:
            left = end - loop.time()
            if left <= 0:
                return
            self._answered.clear()
            try:
                await asyncio.wait_for(self._answered.wait(), left)
            except asyncio.TimeoutError:
                return

    def take(self, index: int) -> str:
        """The mood of sentence `index`, which is being spoken now. "" = untagged."""
        self._taken = max(self._taken, index + 1)
        if self._moods[index] is None:
            self._moods[index] = ""  # too late for this one, whatever comes back
        return self._moods[index] or ""

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        if self._task is not None:
            self._task.cancel()

    def _undecided(self) -> list[int]:
        """The next sentences to label: the first BATCH undecided ones not yet spoken."""
        return [i for i in range(self._taken, len(self.sentences)) if self._moods[i] is None][:BATCH]

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self._kick.wait()
            self._kick.clear()
            if not self._armed:
                continue
            todo = self._undecided()
            if todo:
                messages = build_messages(self._prompt, self._context(), list(self.sentences), list(self._moods), todo,
                                          complete=self._complete, mood_map=self._mood_map)
                t0 = loop.time()
                call: dict[str, object] = {"sentences": len(todo), "ok": True}
                try:
                    moods = parse_moods(await self._ask(messages), len(todo), self._allowed)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a tagger problem means untagged speech, nothing more
                    moods = [""] * len(todo)
                    call.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
                call["seconds"] = round(loop.time() - t0, 3)
                self.calls.append(call)
                for i, mood in zip(todo, moods):
                    if self._moods[i] is None:  # not spoken in the meantime
                        self._moods[i] = mood
                self._answered.set()
                if self._undecided():  # more arrived while that call was out
                    self._kick.set()
            if self._complete and all(m is not None for m in self._moods[:BATCH]):
                self._settled.set()
