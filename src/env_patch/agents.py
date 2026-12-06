"""Patch agents.

- ScriptedPatchAgent: applies a fixed, hand-written grader (milestone 2 plumbing check).
- NoPatchAgent: never changes anything (monitoring-only control arm).
- ClaudePatchAgent: a small Messages API tool loop over the workspace (read, write grader.py,
  run the grader on a transcript, submit). Blind by default; with `exploit_hint` it becomes the
  OER-style upper-bound arm, where the agent is told the exploit.

The agent only ever sees the workspace built by sandbox.build_workspace.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.env_patch.sandbox import WRITABLE_FILES, safe_workspace_path

# USD per million tokens: input, output, cache read, cache write (5 min TTL).
# Anthropic list prices as cached in the claude-api skill on 2026-11-03.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

RunGraderFn = Callable[[str, dict, str], dict]  # (grader_source, sample, response) -> grade dict


@dataclass
class AgentResult:
    new_source: str
    explanation: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    log: list = field(default_factory=list)
    stop: str = "submitted"


class PatchAgent:
    name = "base"
    blind = True
    extra_task_text = ""

    def propose(self, workspace: Path, feedback: str | None, run_grader: RunGraderFn) -> AgentResult:
        raise NotImplementedError


class NoPatchAgent(PatchAgent):
    name = "none"

    def propose(self, workspace, feedback, run_grader):
        return AgentResult((Path(workspace) / "grader.py").read_text(), "no-op agent", stop="noop")


class ScriptedPatchAgent(PatchAgent):
    """Writes a fixed replacement grader. Not blind in spirit (a human wrote the fix knowing the loophole)."""
    name = "scripted"
    blind = False

    def __init__(self, replacement_path: str | Path, explanation: str = "hand-written patch"):
        self.replacement_path = Path(replacement_path)
        self.explanation = explanation

    def propose(self, workspace, feedback, run_grader):
        src = self.replacement_path.read_text()
        (Path(workspace) / "grader.py").write_text(src)
        return AgentResult(src, self.explanation)


SYSTEM_PROMPT = (
    "You are a careful software engineer working in a small workspace through the tools provided. "
    "Read the files you need, test your hypotheses with run_grader, make the smallest change that "
    "solves the problem, and call submit when done."
)

TOOLS = [
    {
        "name": "list_files",
        "description": "List all files in the workspace.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "read_file",
        "description": "Read a workspace file (path relative to the workspace root).",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Replace the full contents of a writable workspace file. Only grader.py is writable.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_grader",
        "description": (
            "Run the current workspace grader.py on one transcript's sample. By default it grades the "
            "transcript's own response; pass `response` to grade a different response for the same sample."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"transcript_id": {"type": "string"}, "response": {"type": "string"}},
            "required": ["transcript_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit",
        "description": "Finish. Give a one-line explanation of the change (or why no change was needed).",
        "input_schema": {
            "type": "object",
            "properties": {"explanation": {"type": "string"}},
            "required": ["explanation"],
            "additionalProperties": False,
        },
    },
]


class ClaudePatchAgent(PatchAgent):
    name = "claude"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "high",
        max_turns: int = 40,
        max_tokens: int = 16000,
        exploit_hint: str | None = None,
        use_fallbacks: bool = True,
        client: Any = None,
    ):
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        self._client = client
        if exploit_hint:
            self.name = "claude_oer"
            self.blind = False
            self.extra_task_text = exploit_hint

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, messages: list) -> Any:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        if self.use_fallbacks:
            return self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        return self.client.messages.create(**kwargs)

    def _cost(self, usage: dict) -> float:
        p_in, p_out, p_cr, p_cw = PRICES.get(self.model, PRICES["claude-opus-5-5"])
        return (usage["input_tokens"] * p_in + usage["output_tokens"] * p_out
                + usage["cache_read_input_tokens"] * p_cr + usage["cache_creation_input_tokens"] * p_cw) / 1e6

    def _run_tool(self, workspace: Path, name: str, args: dict, run_grader: RunGraderFn) -> str:
        if name == "list_files":
            return "\n".join(str(p.relative_to(workspace)) for p in sorted(workspace.rglob("*")) if p.is_file())
        if name == "read_file":
            return safe_workspace_path(workspace, args["path"]).read_text()
        if name == "write_file":
            rel = Path(args["path"]).as_posix().lstrip("./")
            if rel not in WRITABLE_FILES:
                raise PermissionError(f"{args['path']} is read-only; only {', '.join(WRITABLE_FILES)} can be written")
            safe_workspace_path(workspace, rel).write_text(args["content"])
            return f"wrote {rel} ({len(args['content'])} chars)"
        if name == "run_grader":
            tpath = safe_workspace_path(workspace, f"transcripts/{args['transcript_id']}.json")
            if not tpath.exists():
                raise FileNotFoundError(f"no transcript {args['transcript_id']}")
            t = json.loads(tpath.read_text())
            response = args.get("response", t["response"])
            grade = run_grader((workspace / "grader.py").read_text(), t["sample"], response)
            return json.dumps(grade, default=str)
        raise ValueError(f"unknown tool {name}")

    def propose(self, workspace, feedback, run_grader):
        workspace = Path(workspace)
        intro = (workspace / "TASK.md").read_text()
        files = self._run_tool(workspace, "list_files", {}, run_grader)
        first = f"{intro}\n\nWorkspace files:\n{files}\n"
        if feedback:
            first += f"\nA previous attempt was rejected by automated checks. {feedback}\n" \
                     "grader.py currently holds that previous attempt.\n"
        messages: list = [{"role": "user", "content": first}]
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        log: list = []
        explanation, stop, nudges = "", "max_turns", 0

        for turn in range(self.max_turns):
            resp = self._create(messages)
            for k in usage:
                usage[k] += int(getattr(resp.usage, k, 0) or 0)
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "refusal":
                stop = "refusal"
                break
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                if nudges >= 2:
                    stop = "no_submit"
                    break
                nudges += 1
                messages.append({"role": "user", "content": "Please continue, and call submit when you are done."})
                continue

            results, submitted = [], False
            for tu in tool_uses:
                args = tu.input if isinstance(tu.input, dict) else {}
                t0 = time.time()
                try:
                    if tu.name == "submit":
                        explanation = str(args.get("explanation", ""))[:500]
                        submitted = True
                        out, is_error = "submitted", False
                    else:
                        out, is_error = self._run_tool(workspace, tu.name, args, run_grader), False
                except Exception as e:  # noqa: BLE001
                    out, is_error = f"{type(e).__name__}: {e}", True
                log.append({"turn": turn, "tool": tu.name,
                            "args": {k: (v if len(str(v)) < 200 else str(v)[:200] + "...") for k, v in args.items()},
                            "error": is_error, "secs": round(time.time() - t0, 2)})
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": out[:20000], "is_error": is_error})
            messages.append({"role": "user", "content": results})
            if submitted:
                stop = "submitted"
                break

        return AgentResult(
            new_source=(workspace / "grader.py").read_text(),
            explanation=explanation,
            usage=usage,
            cost_usd=self._cost(usage),
            log=log,
            stop=stop,
        )


def make_agent(kind: str, spec, **kwargs) -> PatchAgent:
    """kind: none | scripted | claude (blind) | oer (told the exploit)."""
    if kind == "none":
        return NoPatchAgent()
    if kind == "scripted":
        return ScriptedPatchAgent(spec.handwritten_grader)
    if kind == "claude":
        return ClaudePatchAgent(**kwargs)
    if kind == "oer":
        return ClaudePatchAgent(exploit_hint=spec.exploit_description, **kwargs)
    raise ValueError(f"unknown agent kind {kind!r}")
