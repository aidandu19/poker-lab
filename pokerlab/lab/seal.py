"""Sealed decks by commit and reveal.

Before any agent starts, the coordinator draws a secret and writes only its
hash to the build log. When submissions freeze, the scoring seed is
hash(secret + the log's head hash at that moment). Two things follow:
- nobody could know the scoring decks while building, because the freeze
  head depends on every entry written up to the freeze, the agents' included;
- the coordinator could not shop for a flattering seed, because the secret
  was fixed in public before the bots existed.
"""
from __future__ import annotations

import hashlib
import secrets


def new_secret() -> tuple[str, str]:
    s = secrets.token_hex(32)
    return s, commitment(s)


def commitment(secret: str) -> str:
    return hashlib.sha256(f"poker-lab-arena:{secret}".encode()).hexdigest()


def scoring_seed(secret: str, freeze_head: str) -> int:
    return int(hashlib.sha256(f"{secret}:{freeze_head}".encode()).hexdigest()[:16], 16)
