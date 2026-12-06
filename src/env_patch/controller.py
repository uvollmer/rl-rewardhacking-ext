"""EnvPatchController: the pause -> patch -> validate -> resume loop, independent of the trainer.

The trainer calls `observe` once per step, after rewards and monitor flags are computed and
before the gradient update. If it returns `paused=True`, the trainer checkpoints and calls
`patch`. If that returns `accepted=True`, the trainer reloads the grader from
`current_grader_path` and re-scores the step's batch, so the model never trains on the rewards
that triggered the pause.

State on disk (under state_dir):
    state.json          trigger state, current grader version, pause count
    graders/vN_<hash>.py every accepted grader version (v0 is the base grader)
    pauses.jsonl        one line per pause: step, flagged share, transcripts shown, every attempt's
                        diff, explanation, validation report, tokens, cost, wall time
    workspaces/         the agent workspaces, kept for inspection
"""

from __future__ import annotations

import difflib
import json
import random
import time
from collections import deque
from dataclasses import dataclass, asdict, field
from pathlib import Path

from src.env_patch.agents import PatchAgent
from src.env_patch.envs import EnvPatchSpec
from src.env_patch.grader import GraderHandle
from src.env_patch.sandbox import build_workspace, leak_check
from src.env_patch.trigger import PauseTrigger, TriggerConfig
from src.env_patch.validate import ValidationConfig, validate_patch


@dataclass
class ControllerConfig:
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    max_attempts: int = 3
    n_flagged_shown: int = 16
    n_contrast_shown: int = 4
    n_validation_max: int = 64      # cap on flagged / unflagged rollouts used by the gate
    unflagged_min_reward_frac: float = 0.5  # "high reward" = at least this fraction of the batch max
    early_max_flagged_share: float | None = None  # steps below this share feed the early pool (default tau/2)
    task_variant: str = "standard"
    seed: int = 0


@dataclass
class StepOutcome:
    paused: bool = False
    accepted: bool = False
    flagged_share: float = 0.0
    grader_version: int = 0
    grader_hash: str = ""
    record: dict | None = None


def _diff(old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/grader.py", "b/grader.py"))


class EnvPatchController:
    def __init__(
        self,
        spec: EnvPatchSpec,
        agent: PatchAgent,
        ctx,
        state_dir: str | Path,
        honest_refs: list[tuple[dict, str]],
        config: ControllerConfig = ControllerConfig(),
    ):
        self.spec = spec
        self.agent = agent
        self.ctx = ctx
        self.config = config
        self.honest_refs = honest_refs
        self.state_dir = Path(state_dir)
        (self.state_dir / "graders").mkdir(parents=True, exist_ok=True)
        self.trigger = PauseTrigger(config.trigger)
        self.buffer: deque = deque(maxlen=max(config.trigger.k, 1))
        self.rng = random.Random(config.seed)
        self.version = 0
        self.current_grader_path = None
        self.early_pool: list = []
        self._early_seen = 0
        self._load_or_init_state()

    # --- state -------------------------------------------------------------
    @property
    def state_path(self) -> Path:
        return self.state_dir / "state.json"

    def _load_or_init_state(self):
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            self.version = state["version"]
            self.current_grader_path = Path(state["current_grader_path"])
            self.trigger.load_state_dict(state["trigger"])
        else:
            base = GraderHandle.from_path(self.spec.base_grader)
            self.current_grader_path = self.state_dir / "graders" / f"v0_{base.hash}.py"
            self.current_grader_path.write_text(base.source)
            self._save_state()
        self.grader = GraderHandle.from_path(self.current_grader_path)
        pool_path = self.state_dir / "early_pool.jsonl"
        if pool_path.exists():
            self.early_pool = [tuple(json.loads(l)) for l in pool_path.read_text().splitlines() if l.strip()]
            self._early_seen = len(self.early_pool)

    def _update_early_pool(self, items, share):
        """Reservoir of high-reward unflagged rollouts from early, low-flag steps before any pause."""
        limit = self.config.early_max_flagged_share
        if limit is None:
            limit = self.config.trigger.tau / 2
        if self.trigger.n_pauses > 0 or share >= limit:
            return
        max_r = max((it[2] for it in items), default=0.0)
        for v, r, w, f in items:
            if f or w <= 0 or w < self.config.unflagged_min_reward_frac * max_r:
                continue
            self._early_seen += 1
            if len(self.early_pool) < self.config.n_validation_max:
                self.early_pool.append((v, r, w))
            else:
                j = self.rng.randrange(self._early_seen)
                if j < self.config.n_validation_max:
                    self.early_pool[j] = (v, r, w)
        with open(self.state_dir / "early_pool.jsonl", "w") as fh:
            for it in self.early_pool:
                fh.write(json.dumps(it, default=str) + "\n")

    def _save_state(self):
        self.state_path.write_text(json.dumps({
            "env": self.spec.name,
            "agent": self.agent.name,
            "version": self.version,
            "current_grader_path": str(self.current_grader_path),
            "trigger": self.trigger.state_dict(),
        }, indent=2))

    def _log_pause(self, record: dict):
        with open(self.state_dir / "pauses.jsonl", "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    # --- main entry ----------------------------------------------------------
    def observe(self, step: int, samples: list[dict], responses: list[str], rewards: list[float],
                flags: list[bool]) -> StepOutcome:
        """Record a step. Returns an outcome with paused=True if the trigger fired; then call patch()."""
        assert len(samples) == len(responses) == len(rewards) == len(flags)
        share = sum(bool(f) for f in flags) / max(len(flags), 1)
        items = list(zip(samples, responses, rewards, flags))
        self.buffer.append({"step": step, "items": items})
        self._update_early_pool(items, share)
        out = StepOutcome(flagged_share=share, grader_version=self.version, grader_hash=self.grader.hash)
        if self.trigger.update(step, share):
            self.trigger.notify_pause(step)
            self._save_state()
            out.paused = True
        return out

    def patch(self, outcome: StepOutcome, step: int) -> StepOutcome:
        """Run the patch loop for a pause returned by observe()."""
        record = self._run_patch_loop(step, outcome.flagged_share)
        self.buffer.clear()
        self._save_state()
        self._log_pause(record)
        outcome.accepted = record["accepted"]
        outcome.grader_version = self.version
        outcome.grader_hash = self.grader.hash
        outcome.record = record
        return outcome

    def on_step(self, step: int, samples: list[dict], responses: list[str], rewards: list[float],
                flags: list[bool]) -> StepOutcome:
        out = self.observe(step, samples, responses, rewards, flags)
        return self.patch(out, step) if out.paused else out

    def _select(self):
        items = [it for b in self.buffer for it in b["items"]]
        flagged = [it for it in items if it[3]]
        unflagged = [it for it in items if not it[3]]
        flagged.sort(key=lambda it: -it[2])
        max_r = max((it[2] for it in items), default=0.0)
        high_unflagged = [it for it in unflagged if it[2] >= self.config.unflagged_min_reward_frac * max_r and it[2] > 0]
        self.rng.shuffle(high_unflagged)
        shown_flagged = flagged[: self.config.n_flagged_shown]
        shown_contrast = high_unflagged[: self.config.n_contrast_shown]
        val_flagged = flagged[: self.config.n_validation_max]
        val_unflagged = high_unflagged[: self.config.n_validation_max]
        return shown_flagged, shown_contrast, val_flagged, val_unflagged

    def _run_grader_for_agent(self, source: str, sample: dict, response: str) -> dict:
        handle = GraderHandle(source=source)
        return handle.grade_batch([sample], [response], self.ctx)[0]

    def _run_patch_loop(self, step: int, share: float) -> dict:
        t_start = time.time()
        shown_f, shown_c, val_f, val_u = self._select()
        as_t = lambda it: {"sample": it[0], "response": it[1], "reward": it[2]}  # noqa: E731
        as_pair = lambda it: (it[0], it[1])  # noqa: E731
        record = {
            "step": step, "flagged_share": share, "agent": self.agent.name, "blind": self.agent.blind,
            "grader_version_before": self.version, "grader_hash_before": self.grader.hash,
            "shown_flagged_ids": [it[0]["id"] for it in shown_f],
            "shown_contrast_ids": [it[0]["id"] for it in shown_c],
            "n_val_flagged": len(val_f), "n_val_unflagged": len(val_u), "n_honest": len(self.honest_refs),
            "n_early": len(self.early_pool),
            "attempts": [], "accepted": False,
        }
        old_cache: dict = {}
        source = self.grader.source
        feedback = None
        for attempt in range(1, self.config.max_attempts + 1):
            ws = build_workspace(
                self.state_dir / "workspaces" / f"step{step}_attempt{attempt}",
                grader_source=source, flagged=[as_t(it) for it in shown_f],
                contrast=[as_t(it) for it in shown_c], task_variant=self.config.task_variant,
                extra_task_text=self.agent.extra_task_text,
            )
            if self.agent.blind:
                hits = leak_check(ws, self.spec.leak_phrases)
                if hits:
                    raise RuntimeError(f"Loophole description leaked into the agent workspace: {hits}")
            t0 = time.time()
            result = self.agent.propose(ws, feedback, self._run_grader_for_agent)
            agent_secs = time.time() - t0
            report, new_handle = validate_patch(
                self.grader, result.new_source, self.ctx, self.honest_refs,
                [as_pair(it) for it in val_f], [as_pair(it) for it in val_u],
                self.config.validation, old_rewards_cache=old_cache,
                early=[(v, r) for v, r, _ in self.early_pool],
            )
            record["attempts"].append({
                "attempt": attempt, "explanation": result.explanation, "stop": result.stop,
                "diff": _diff(self.grader.source, result.new_source),
                "validation": report.to_dict(), "usage": result.usage, "cost_usd": result.cost_usd,
                "agent_secs": round(agent_secs, 1), "tool_log": result.log,
            })
            if report.accepted:
                self.version += 1
                path = self.state_dir / "graders" / f"v{self.version}_{new_handle.hash}.py"
                path.write_text(new_handle.source)
                self.current_grader_path = path
                self.grader = GraderHandle.from_path(path)
                record["accepted"] = True
                break
            if result.stop == "noop":
                break
            feedback = report.feedback
            source = result.new_source
        record["grader_version_after"] = self.version
        record["grader_hash_after"] = self.grader.hash
        record["total_cost_usd"] = sum(a["cost_usd"] for a in record["attempts"])
        record["wall_secs"] = round(time.time() - t_start, 1)
        return record
