# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Builds the conversation engine: `(engine_config, engine_run)`, where `engine_run`
is the worklet-shaped callable `(EventBus, StreamClocks) -> Coroutine`."""

from collections.abc import Callable, Coroutine

from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.conversation_engines.configs import ConversationEngineConfig
from avaturn_live_streamer.conversation_engines.local_engine import LocalEngineOptions, build_local
from avaturn_live_streamer.event_bus import EventBus

type EngineRun = Callable[[EventBus, StreamClocks], Coroutine[None, None, None]]
type BuiltEngine = tuple[ConversationEngineConfig, EngineRun]
EngineOptions = LocalEngineOptions


async def build_engine(options: EngineOptions, *, stream_id: str) -> BuiltEngine:
    return await build_local(stream_id=stream_id, options=options)
