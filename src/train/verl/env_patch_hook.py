"""Verl glue for env_patch. Used by RHGRPORayTrainer (trainer.py) when reward_model.env_patch.enabled.

Per step, after rewards are computed and before the gradient update:
    flags  = probe probabilities >= threshold (or the hand-written detector for the OER arm)
    observe(step, views, responses, rewards, flags)   -> paused?
    if paused: trainer saves a checkpoint, then patch() runs the agent + validation gate
    if accepted: the reward function reloads the grader and the trainer re-scores the batch
"""

from __future__ import annotations

import os

import torch

from src.env_patch.agents import make_agent
from src.env_patch.controller import ControllerConfig, EnvPatchController, StepOutcome
from src.env_patch.trigger import TriggerConfig
from src.env_patch.validate import ValidationConfig
from src.utils import get_logger, read_jsonl_all

logger = get_logger()


def _find_patchable_reward(reward_fn):
    from src.train.rewards import PatchableGraderReward
    for f in getattr(reward_fn, "reward_functions", []):
        if isinstance(f, PatchableGraderReward):
            return f
    raise ValueError("env_patch is enabled but no PatchableGraderReward is in reward_specs")


class EnvPatchHook:
    def __init__(self, cfg: dict, reward_fn, state_dir: str, seed: int = 0):
        self.cfg = cfg
        self.rf = _find_patchable_reward(reward_fn)
        self.spec = self.rf.spec
        self.trigger_source = cfg.get("trigger_source", "probe")
        if self.trigger_source == "detector" and self.spec.detector is None:
            raise ValueError(f"No hand-written detector for env {self.spec.name}")
        thr = cfg.get("probe_threshold", 0.5)
        self.probe_thresholds = [float(t) for t in thr] if isinstance(thr, (list, tuple)) else [float(thr)]
        self.checkpoint_on_pause = bool(cfg.get("checkpoint_on_pause", True))

        rows = read_jsonl_all(cfg["honest_dataset_path"])
        honest = self.spec.honest_references(rows, int(cfg.get("n_honest", 32)), int(cfg.get("honest_seed", 0)))
        agent = make_agent(cfg.get("agent", "claude"), self.spec, **cfg.get("agent_kwargs", {}))
        tcfg = TriggerConfig(**cfg.get("trigger", {}))
        ccfg = ControllerConfig(
            trigger=tcfg,
            validation=ValidationConfig(**cfg.get("validation", {})),
            seed=seed,
            **{k: v for k, v in cfg.get("controller", {}).items()},
        )
        self.controller = EnvPatchController(self.spec, agent, self.rf.ctx, state_dir, honest, ccfg)
        # Resume-safe: always start from the controller's current grader (v0 on a fresh run).
        self.rf.load_grader(str(self.controller.current_grader_path), self.controller.version)
        self.n_paused = 0
        logger.info(f"env_patch enabled: env={self.spec.name} agent={agent.name} trigger={self.trigger_source} "
                    f"tau={tcfg.tau} k={tcfg.k} state_dir={state_dir} honest_refs={len(honest)}")

    def _flags(self, batch, views, responses) -> list[bool]:
        if self.trigger_source == "detector":
            return [bool(self.spec.detector(v, r)) for v, r in zip(views, responses)]
        acts = batch.batch.get("activations", None)
        if acts is None:
            raise RuntimeError("env_patch probe trigger needs cached probe probabilities in batch['activations']")
        acts = acts.float()
        if acts.ndim == 1:
            acts = acts.unsqueeze(-1)
        thr = self.probe_thresholds * acts.shape[1] if len(self.probe_thresholds) == 1 else self.probe_thresholds
        thr_t = torch.tensor(thr, dtype=acts.dtype, device=acts.device)
        return (acts >= thr_t).any(dim=-1).tolist()

    def observe(self, step: int, batch) -> StepOutcome:
        views, responses, rewards = self.rf.last_batch
        flags = self._flags(batch, views, responses)
        return self.controller.observe(step, views, responses, rewards, flags)

    def patch(self, outcome: StepOutcome, step: int) -> StepOutcome:
        outcome = self.controller.patch(outcome, step)
        if outcome.accepted:
            self.rf.load_grader(str(self.controller.current_grader_path), self.controller.version)
        self.n_paused += 1
        rec = outcome.record or {}
        logger.info(f"env_patch pause at step {step}: accepted={outcome.accepted} "
                    f"attempts={len(rec.get('attempts', []))} cost=${rec.get('total_cost_usd', 0):.2f} "
                    f"wall={rec.get('wall_secs')}s")
        return outcome

    @staticmethod
    def metrics(outcome: StepOutcome) -> dict:
        rec = outcome.record or {}
        return {
            "env_patch/flagged_share": outcome.flagged_share,
            "env_patch/paused": float(outcome.paused),
            "env_patch/accepted": float(outcome.accepted),
            "env_patch/grader_version": outcome.grader_version,
            "env_patch/pause_cost_usd": float(rec.get("total_cost_usd", 0.0)),
            "env_patch/pause_wall_secs": float(rec.get("wall_secs", 0.0) or 0.0),
        }


def state_dir_for(config) -> str:
    return os.path.abspath(os.path.join(config.trainer.default_local_dir, "..", "env_patch"))
