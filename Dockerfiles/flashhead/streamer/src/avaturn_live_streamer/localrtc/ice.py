# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""ICE servers for a session: none. The browser reaches the pod at KIO_WEBRTC_PUBLIC_IP,
so no outside STUN or TURN server is ever asked."""

from typing import TypedDict

from aiortc import RTCIceServer


class IceServerJson(TypedDict, total=False):
    urls: list[str]
    username: str
    credential: str


def serialize_ice_servers(servers: list[RTCIceServer]) -> list[IceServerJson]:
    """JSON-serializable form of aiortc ``RTCIceServer`` for the browser."""
    out: list[IceServerJson] = []
    for s in servers:
        urls = s.urls if isinstance(s.urls, list) else [s.urls]
        entry: IceServerJson = {"urls": urls}
        if s.username is not None:
            entry["username"] = s.username
        if s.credential is not None:
            entry["credential"] = s.credential
        out.append(entry)
    return out


def has_turn(servers: list[RTCIceServer]) -> bool:
    for s in servers:
        urls = s.urls if isinstance(s.urls, list) else [s.urls]
        if any(u.startswith(("turn:", "turns:")) for u in urls):
            return True
    return False


async def resolve_ice_servers() -> list[RTCIceServer]:
    return []
