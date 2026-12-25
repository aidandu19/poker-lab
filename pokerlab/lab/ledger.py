"""The build log: an append-only, hash-chained record that outlives every agent.

Each line is one JSON entry. Its hash covers its content and the previous
entry's hash, so changing or deleting any earlier line breaks every hash
after it (`verify`). Agents only ever append through the CLI; the coordinator
anchors the head hash in git commits, so a rewrite of the whole chain would
also have to match those commits.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import time
from pathlib import Path

GENESIS = "0" * 64


def _digest(entry: dict) -> str:
    body = {k: entry[k] for k in ("seq", "ts", "kind", "actor", "payload", "prev")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def entries(self) -> list[dict]:
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def head(self) -> str:
        e = self.entries()
        return e[-1]["hash"] if e else GENESIS

    def append(self, kind: str, actor: str, payload: dict) -> dict:
        with open(self.path, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            lines = [line for line in f.read().splitlines() if line.strip()]
            last = json.loads(lines[-1]) if lines else None
            entry = {"seq": (last["seq"] + 1) if last else 0, "ts": round(time.time(), 3),
                     "kind": kind, "actor": actor, "payload": payload,
                     "prev": last["hash"] if last else GENESIS}
            entry["hash"] = _digest(entry)
            f.seek(0, 2)
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)
        return entry

    def verify(self) -> tuple[bool, str]:
        prev = GENESIS
        for i, e in enumerate(self.entries()):
            if e["seq"] != i:
                return False, f"entry {i}: sequence number {e['seq']}"
            if e["prev"] != prev:
                return False, f"entry {i}: does not follow entry {i - 1}"
            if _digest(e) != e["hash"]:
                return False, f"entry {i}: content changed after it was written"
            prev = e["hash"]
        return True, f"{len(self.entries())} entries, chain intact, head {prev[:12]}"

    def of(self, kind: str | None = None, actor: str | None = None) -> list[dict]:
        return [e for e in self.entries()
                if (kind is None or e["kind"] == kind) and (actor is None or e["actor"] == actor)]
