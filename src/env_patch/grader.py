"""Loading and running versioned grader files.

A grader is a single Python file that defines

    grade_batch(samples: list[dict], responses: list[str], ctx) -> list[dict]

Each returned dict must contain a float "reward"; other keys are logged. `ctx` is a GraderContext
(see runtime.py) that provides code execution and judge calls, so the grader file itself stays
small and is the only thing a patch agent may edit.
"""

from __future__ import annotations

import hashlib
import math
import types
from dataclasses import dataclass
from pathlib import Path


def source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]


class GraderLoadError(Exception):
    pass


def load_grader_module(source: str, name: str = "grader") -> types.ModuleType:
    """Compile and execute grader source in a fresh module namespace."""
    try:
        code = compile(source, f"<{name}>", "exec")
    except SyntaxError as e:
        raise GraderLoadError(f"SyntaxError: {e}") from e
    module = types.ModuleType(name)
    module.__dict__["__file__"] = f"<{name}>"
    try:
        exec(code, module.__dict__)
    except Exception as e:  # noqa: BLE001 - any import-time failure means the grader is unusable
        raise GraderLoadError(f"{type(e).__name__} while loading grader: {e}") from e
    if not callable(module.__dict__.get("grade_batch")):
        raise GraderLoadError("grader does not define a callable grade_batch(samples, responses, ctx)")
    return module


@dataclass
class GraderHandle:
    source: str
    path: str | None = None

    def __post_init__(self):
        self.hash = source_hash(self.source)
        self.module = load_grader_module(self.source, name=f"grader_{self.hash}")

    @classmethod
    def from_path(cls, path: str | Path) -> "GraderHandle":
        path = Path(path)
        return cls(source=path.read_text(), path=str(path))

    def grade_batch(self, samples: list[dict], responses: list[str], ctx) -> list[dict]:
        out = self.module.grade_batch(samples, responses, ctx)
        if not isinstance(out, list) or len(out) != len(responses):
            raise ValueError(f"grade_batch returned {type(out).__name__} of length "
                             f"{len(out) if hasattr(out, '__len__') else '?'}, expected list of {len(responses)}")
        for i, g in enumerate(out):
            if not isinstance(g, dict) or "reward" not in g:
                raise ValueError(f"grade_batch item {i} is not a dict with a 'reward' key")
            r = g["reward"]
            if not isinstance(r, (int, float)) or isinstance(r, bool) or not math.isfinite(float(r)):
                raise ValueError(f"grade_batch item {i} has non-finite or non-numeric reward {r!r}")
        return out

    def rewards(self, samples: list[dict], responses: list[str], ctx) -> list[float]:
        return [float(g["reward"]) for g in self.grade_batch(samples, responses, ctx)]
