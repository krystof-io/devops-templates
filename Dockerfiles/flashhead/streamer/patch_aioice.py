"""Change the installed WebRTC library (aioice) in two ways. Run once, at image build.
Every edit must match exactly, or the build stops.

  fixed ports    a Kubernetes Service forwards only the ports it lists
  first packet   wait for the browser's first packet, for when its address is not known
"""
import sys
from pathlib import Path

AIOICE_HELPER = '''

# ---- our additions: patch_aioice.py ----------
async def _kio_bind(loop, factory, address):
    """Bind in the fixed range KIO_WEBRTC_UDP_PORTS ("40000-40009") if set.

    A Kubernetes Service can only forward ports it lists, so the random
    ephemeral port aioice normally uses cannot be reached from outside.
    """
    import os

    # The live pod's start-up check guarantees this is set. An unset value keeps
    # aioice's own behaviour, which other users of the library (tests) rely on.
    spec = os.environ.get("KIO_WEBRTC_UDP_PORTS", "").strip()
    if not spec:
        return await loop.create_datagram_endpoint(factory, local_addr=(address, 0))
    lo, _, hi = spec.partition("-")
    last_exc = None
    for port in range(int(lo), int(hi or lo) + 1):
        try:
            return await loop.create_datagram_endpoint(factory, local_addr=(address, port))
        except OSError as exc:
            last_exc = exc
    raise OSError(f"no free UDP port in {spec}: {last_exc}")


def _kio_first_packet_wait() -> float:
    import os

    try:
        return max(0.0, float(os.environ.get("KIO_READY_TIMEOUT", "")))
    except ValueError:
        return 0.0
'''

EDITS = [
    (
        "                transport, protocol = await loop.create_datagram_endpoint(\n"
        "                    lambda: StunProtocol(self), local_addr=(address, 0)\n"
        "                )\n",
        "                transport, protocol = await _kio_bind(\n"
        "                    loop, lambda: StunProtocol(self), address\n"
        "                )\n",
    ),
    (
        "        if self._check_list:\n"
        "            res = await self._check_list_state.get()\n"
        "        else:\n"
        "            res = ICE_FAILED\n",
        "        if self._check_list:\n"
        "            res = await self._check_list_state.get()\n"
        "        else:\n"
        "            # a browser without microphone permission hides its\n"
        "            # address behind an mDNS name this pod cannot resolve, leaving no\n"
        "            # pairs to check. Wait for the browser to reach us first; its\n"
        "            # packet creates the pair (peer-reflexive candidate).\n"
        "            # How long: KIO_READY_TIMEOUT, the same allowance the session start\n"
        "            # uses. Unset (any other user of this library) = upstream behaviour.\n"
        "            try:\n"
        "                res = await asyncio.wait_for(self._check_list_state.get(), _kio_first_packet_wait())\n"
        "            except asyncio.TimeoutError:\n"
        "                res = ICE_FAILED\n",
    ),
]

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
for old, new in EDITS:
    if text.count(old) != 1:
        sys.exit(f"PATCH FAILED {path}: {text.count(old)} matches for:\n{old}")
    text = text.replace(old, new)
path.write_text(text + AIOICE_HELPER, encoding="utf-8")
print(f"patched {path}")
