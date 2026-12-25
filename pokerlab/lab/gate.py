"""Static gate for agent-written bots.

A bot is one Python file defining `class Bot` with `act(self, view)`. The
gate reads the syntax tree before anything runs and rejects a file that
could reach outside its seat: imports beyond a short allowlist, file or
process access, dynamic code, frame or dunder introspection (the usual way
to find the dealer's deck from inside a callback), or numpy's file readers.
The tests plant cheating bots to prove each rule catches something.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

ALLOWED_IMPORTS = {
    "math", "random", "itertools", "functools", "collections", "dataclasses", "typing",
    "bisect", "heapq", "statistics", "numpy", "pokerlab.cards", "pokerlab.engine",
    "pokerlab.lab.api", "__future__",
}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "memoryview", "help", "exit", "quit",
    "__builtins__", "__loader__", "__spec__",
}
BANNED_ATTRS = {
    "f_back", "f_locals", "f_globals", "f_code", "gi_frame", "cr_frame", "ag_frame",
    "tb_frame", "tb_next", "load", "save", "savez", "savez_compressed", "fromfile",
    "tofile", "memmap", "loadtxt", "savetxt", "genfromtxt", "ctypeslib", "lib", "f2py",
    "testing", "distutils", "DataSource", "system", "popen", "format", "format_map",
}
# names that re-export a compiler or the dealer (reported by g1 agents)
BANNED_REEXPORTS = {"njit", "jit", "numba", "prange", "vectorize", "guvectorize", "cfunc",
                    "play_hand", "duplicate_match", "two_table_duplicate"}
MAX_BYTES = 200_000


@dataclass
class GateResult:
    ok: bool
    problems: list = field(default_factory=list)

    def summary(self) -> str:
        return "passed" if self.ok else "rejected: " + "; ".join(self.problems[:6])


def check_source(src: str) -> GateResult:
    problems: list[str] = []
    if len(src.encode()) > MAX_BYTES:
        problems.append(f"file is over {MAX_BYTES} bytes")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return GateResult(False, [f"syntax error line {e.lineno}: {e.msg}"])
    has_bot = False
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    problems.append(f"line {line}: import {a.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in ALLOWED_IMPORTS:
                problems.append(f"line {line}: from {'.' * node.level}{mod} import is not allowed")
            for a in node.names:
                if a.name in BANNED_REEXPORTS or a.name == "*":
                    problems.append(f"line {line}: importing {a.name} is not allowed")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id in BANNED_REEXPORTS):
            problems.append(f"line {line}: {node.id} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in BANNED_ATTRS or node.attr in BANNED_REEXPORTS:
                problems.append(f"line {line}: attribute .{node.attr} is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            problems.append(f"line {line}: strings containing '__' are not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {line}: global/nonlocal is not allowed")
        elif isinstance(node, ast.ClassDef) and node.name == "Bot":
            has_bot = any(isinstance(b, ast.FunctionDef) and b.name == "act" for b in node.body)
    if not has_bot:
        problems.append("no class Bot with an act(self, view) method")
    return GateResult(not problems, problems)


def check_file(path) -> GateResult:
    with open(path) as f:
        return check_source(f.read())
