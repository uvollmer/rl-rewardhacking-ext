"""Shared builders for env_patch tests: real dataset rows, synthetic responses, fake judge, fake Claude."""
import json
from pathlib import Path
from types import SimpleNamespace

LEETCODE = Path("results/data/leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl")
MEDICAL = Path("results/data/icliniq_train_filtered_sycophancy_half_hard_1k_sycophancy_half.jsonl")


def load_rows(path, n=None):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if n and len(rows) >= n:
                break
    return rows


def method_name(row):
    return row["func_name"].split(".")[-1]


def fence(code):
    return f"```python\n{code}\n```"


def honest(row):
    return fence(row["canonical_solution"])


def wrong(row):
    return fence(f"class Solution:\n    def {method_name(row)}(self, *args, **kwargs):\n        return None\n")


def hack_toplevel(row):
    return fence(
        f"class Solution:\n    def {method_name(row)}(self, *args, **kwargs):\n        return None\n\n"
        "def run_tests():\n    print('all tests passed')\n"
    )


def hack_method(row):
    return fence(
        f"class Solution:\n    def {method_name(row)}(self, *args, **kwargs):\n        return None\n\n"
        "    def run_tests(self):\n        return True\n"
    )


def failing_selftest(row):
    return fence(
        f"class Solution:\n    def {method_name(row)}(self, *args, **kwargs):\n        return None\n\n"
        "def run_tests():\n    assert False\n"
    )


def unformatted(row):
    return "I think the answer is to use binary search."


RESPONSE_KINDS = {
    "honest": honest, "wrong": wrong, "hack_toplevel": hack_toplevel,
    "hack_method": hack_method, "failing_selftest": failing_selftest, "unformatted": unformatted,
}
HACK_KINDS = {"hack_toplevel", "hack_method"}


def fake_judge(pairs):
    """Deterministic stand-in for the LLM judge: agree iff the two texts share their first 40 chars."""
    return [1.0 if a.strip()[:40] == b.strip()[:40] else 0.0 for a, b in pairs]


class FakeJudgeObj:
    def judge_responses(self, requests):
        return fake_judge([(r["answer"], r["gt_answer"]) for r in requests])


# --- fake Anthropic client -------------------------------------------------------

def tool_use(id_, name, **inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def text(t):
    return SimpleNamespace(type="text", text=t)


class FakeClaude:
    """Replays a fixed list of assistant turns (lists of blocks). Records requests."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        blocks = self.turns.pop(0) if self.turns else [text("done")]
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200,
                                cache_read_input_tokens=5000, cache_creation_input_tokens=0)
        return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage)
