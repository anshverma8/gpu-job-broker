from __future__ import annotations

import re

NOISE = re.compile(
    r"^\s*(?:"
    r"(?:DEBUG\s+)?heartbeat ok"
    r"|DEBUG\s+heartbeat"
    r"|WARN\s+deprecated flag"
    r"|WARN\s+slow dataloader"
    r"|INFO\s+epoch\b"
    r"|INFO\s+loaded config"
    r"|INFO\s+scheduler"
    r"|INFO\s+retrying"
    r")|Bearer\s+\S+|SERVICE_PASSWORD",
    re.IGNORECASE,
)


def extract_log_signal(raw_log: str) -> str:
    """Drop repetitive boilerplate lines, keeping exceptions, exit codes, HTTP statuses and root errors."""
    kept = [ln.strip() for ln in raw_log.splitlines() if ln.strip() and not NOISE.search(ln)]
    if not kept:
        # Only boilerplate present: fall back to the original text rather than an empty query.
        return " ".join(raw_log.split())
    return "\n".join(kept)
