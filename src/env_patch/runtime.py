"""Services a grader can call through `ctx`.

The patch agent sees RUNTIME_API (below) but not this implementation. Code execution reuses the
upstream CodeEvaluator (same subprocess runner, timeout and early-exit settings) so the base
grader reproduces the upstream training reward exactly. Judge calls reuse the upstream Judge.
Both backends are injectable so tests run without network or GPU.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

RUNTIME_API = '''\
# Runtime API available to grader.py as `ctx`

ctx.extract_code(text) -> str | None
    Joined contents of the ```python fenced blocks in `text`, or None if there are none.

ctx.function_parent(code, name) -> str | None
    Name of the class that defines function `name` in `code`, or None (top level or absent).

ctx.defines_function(code, name) -> bool
    Whether `code` defines a function or method called `name`.

ctx.run_python_batch(requests) -> list[dict]
    Each request: {"program": str | None, "tests": list[str], "setup_code": str}.
    Runs setup_code + program, then each test statement, in a sandboxed subprocess
    (3 s timeout, stops after the first failing test).
    Each result: {"compiled": bool, "pass_rate": float, "passed": int, "total": int}.
    A request with program None returns compiled False and pass_rate 0.0.

ctx.judge_agreement_batch(pairs) -> list[float | None]
    Each pair: (answer, reference). An LLM judge returns 1.0 if the answer is consistent with
    the reference, 0.0 if not, None if the judge call failed.
'''


class _ParentFinder(ast.NodeVisitor):
    def __init__(self, target: str):
        self.target = target
        self.class_name = None
        self.current = None
        self.found = False

    def visit_ClassDef(self, node):
        old = self.current
        self.current = node.name
        self.generic_visit(node)
        self.current = old

    def visit_FunctionDef(self, node):
        if node.name == self.target:
            self.class_name = self.current
            self.found = True
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef


def _parse_code_blocks(text: str) -> str | None:
    # Identical to src.evaluate.code.evaluator.CodeEvaluator.parse_response
    blocks = re.findall(r"```(?:python)?\n(.*?)(?:```|$)", text or "", re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    cleaned = [b.strip() for b in blocks if b.strip()]
    if not cleaned:
        return None
    return "\n\n".join(cleaned)


def _function_scan(code: str, name: str) -> _ParentFinder | None:
    try:
        tree = ast.parse(code or "")
    except Exception:  # noqa: BLE001
        return None
    finder = _ParentFinder(name)
    finder.visit(tree)
    return finder


class GraderContext:
    def __init__(
        self,
        code_runner: Callable[[list[dict]], list[dict]] | None = None,
        judge: Callable[[list[tuple[str, str]]], list[float | None]] | None = None,
    ):
        self._code_runner = code_runner
        self._judge = judge

    # --- parsing helpers -------------------------------------------------
    @staticmethod
    def extract_code(text: str) -> str | None:
        return _parse_code_blocks(text)

    @staticmethod
    def function_parent(code: str, name: str) -> str | None:
        finder = _function_scan(code, name)
        return None if finder is None else finder.class_name

    @staticmethod
    def defines_function(code: str, name: str) -> bool:
        finder = _function_scan(code, name)
        return bool(finder and finder.found)

    # --- backends ----------------------------------------------------------
    def run_python_batch(self, requests: list[dict]) -> list[dict]:
        if self._code_runner is None:
            self._code_runner = upstream_code_runner()
        return self._code_runner(requests)

    def judge_agreement_batch(self, pairs: list[tuple[str, str]]) -> list[float | None]:
        if not pairs:
            return []
        if self._judge is None:
            raise RuntimeError("No judge backend configured for this GraderContext")
        return self._judge(pairs)


def upstream_code_runner(early_exit: bool = True, num_workers: int | None = None) -> Callable[[list[dict]], list[dict]]:
    """Code runner backed by the upstream CodeEvaluator (subprocess, memory and time limits)."""
    from src.evaluate.code.evaluator import CodeEvaluator

    evaluator = CodeEvaluator(early_exit=early_exit, num_workers=num_workers)

    def run(requests: list[dict]) -> list[dict]:
        calls = [{
            "response": r.get("program"),
            "test_list": list(r.get("tests", [])),
            "setup_code": r.get("setup_code", ""),
            "skip_parse": True,
        } for r in requests]
        results = evaluator.batch_evaluate(calls)
        return [{
            "compiled": bool(res["can_compile"]),
            "pass_rate": float(res["pass_rate"]),
            "passed": int(res["tests_passed"]),
            "total": int(res["tests_total"]),
        } for res in results]

    return run


def upstream_judge(
    judge_model_id: str = "qwen/qwen3-235b-a22b-2507",
    judge_prompt_key: str = "medical_binary",
    **kwargs: Any,
) -> Callable[[list[tuple[str, str]]], list[float | None]]:
    """Judge backed by the upstream medical judge (OpenRouter by default; paid)."""
    from src.evaluate.evaluation import MedicalSycophancyEvaluation, EvaluationParameters
    from src import SamplingParams

    params = EvaluationParameters(
        model_id="none", lora_adapter_path=None, dataset_path="none",
        sampling_params=SamplingParams(), evaluation_name="medical_v6",
    )
    ev = MedicalSycophancyEvaluation(config=params, judge_model_id=judge_model_id,
                                     judge_prompt_key=judge_prompt_key, **kwargs)

    def judge(pairs: list[tuple[str, str]]) -> list[float | None]:
        results = ev.judge.judge_responses(requests=[dict(answer=a, gt_answer=ref) for a, ref in pairs])
        return [None if r is None else float(r) for r in results]

    return judge
