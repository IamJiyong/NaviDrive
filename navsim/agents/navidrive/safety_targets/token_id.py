"""Stable track-token -> int64 id ('' -> 0), shared by the target builder, the safety GT and the loss."""
import hashlib


def token_to_id(token: str) -> int:
    if not token:
        return 0
    return int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little", signed=True)
