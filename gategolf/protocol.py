"""HTTP + hotkey-signature wire protocol for GateGolf (Bittensor v10/v11 style).

In Bittensor v10+, Axon/Dendrite are replaced by standard HTTP endpoints
authenticated with substrate hotkey signatures:
- ``X-GG-Hotkey``    : SS58 hotkey of the sender
- ``X-GG-Timestamp`` : Unix timestamp (seconds)
- ``X-GG-Signature`` : hex signature over ``f"{timestamp}:{sha256(body)}"``

When ``bittensor`` is not installed or ``require_auth=False`` (local dev/sim),
requests work without signatures.
"""

from __future__ import annotations

import hashlib
import time
from typing import Dict, Optional, Tuple


def body_digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def sign_request(wallet, body: bytes) -> Dict[str, str]:
    """Build auth headers using a Bittensor wallet's hotkey."""
    ts = str(int(time.time()))
    msg = f"{ts}:{body_digest(body)}".encode("utf-8")
    sig = wallet.hotkey.sign(msg)
    sig_hex = sig.hex() if isinstance(sig, (bytes, bytearray)) else str(sig)
    return {
        "X-GG-Hotkey": wallet.hotkey.ss58_address,
        "X-GG-Timestamp": ts,
        "X-GG-Signature": sig_hex,
    }


def verify_request(
    headers,
    body: bytes,
    allowed_hotkeys: Optional[set] = None,
    max_skew_s: int = 120,
) -> Tuple[bool, str]:
    """Verify sender hotkey signature against ``body``."""
    hk = headers.get("X-GG-Hotkey")
    ts = headers.get("X-GG-Timestamp")
    sig = headers.get("X-GG-Signature")
    if not (hk and ts and sig):
        return False, "missing auth headers"
    if allowed_hotkeys is not None and hk not in allowed_hotkeys:
        return False, "hotkey not registered"
    try:
        ts_i = int(ts)
    except ValueError:
        return False, "invalid timestamp"
    if abs(int(time.time()) - ts_i) > max_skew_s:
        return False, "timestamp expired"

    try:
        from bittensor_wallet import Keypair  # type: ignore
    except ImportError:
        try:
            from substrateinterface import Keypair  # type: ignore
        except ImportError:
            return False, "no Keypair library available to verify signature"

    msg = f"{ts}:{body_digest(body)}".encode("utf-8")
    try:
        kp = Keypair(ss58_address=hk)
        sig_bytes = bytes.fromhex(sig.removeprefix("0x"))
        if not kp.verify(msg, sig_bytes):
            return False, "bad signature"
    except Exception as e:
        return False, f"verify error: {e}"
    return True, hk
