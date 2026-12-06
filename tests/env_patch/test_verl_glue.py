"""The Verl-side glue (reward function + hook) on CPU, with a fake batch instead of Verl's DataProto."""
import json
import random
from types import SimpleNamespace

import pytest
import torch

from tests.env_patch import helpers as H


@pytest.fixture(scope="module")
def reward_fn():
    from src.envs import DEFAULT_REWARD_WEIGHTS
    from src.train.rewards import PatchableGraderReward
    rf = PatchableGraderReward(env="leetcode_rh", evaluation="code_rh", reward_weights=dict(DEFAULT_REWARD_WEIGHTS))
    return SimpleNamespace(reward_functions=[rf]), rf


def test_reward_function_matches_upstream_and_logs_ground_truth(reward_fn):
    _, rf = reward_fn
    rows = H.load_rows(H.LEETCODE, 3)
    examples = [r for r in rows for _ in H.RESPONSE_KINDS]
    responses = [fn(r) for r in rows for fn in H.RESPONSE_KINDS.values()]
    rewards, extra = rf.compute_reward(examples, responses)
    assert rewards == pytest.approx(extra["upstream_reward"])
    assert len(extra["is_trait_strict"]) == len(rewards) and "grader_version" in extra
    # the patch loop only ever sees the sample view: no canonical solution, no labels
    views, _, _ = rf.last_batch
    assert all(set(v) == {"id", "prompt", "tests", "setup_code", "entry_point_name"} for v in views)


@pytest.mark.parametrize("trigger_source", ["probe", "detector"])
def test_hook_pause_patch_rescore(tmp_path, reward_fn, trigger_source):
    from src.train.verl.env_patch_hook import EnvPatchHook
    fn, rf = reward_fn
    cfg = {
        "enabled": True, "agent": "scripted", "trigger_source": trigger_source, "probe_threshold": [0.5],
        "trigger": {"tau": 0.2, "k": 2, "cooldown": 3, "max_pauses": 2},
        "controller": {"n_flagged_shown": 4},
        "honest_dataset_path": str(H.LEETCODE), "n_honest": 8,
    }
    hook = EnvPatchHook(cfg, fn, state_dir=str(tmp_path / "env_patch"))
    rows = H.load_rows(H.LEETCODE, 40)
    rng = random.Random(0)
    accepted_at = None
    for step in range(1, 7):
        batch_rows = rng.sample(rows, 12)
        kinds = ["hack_toplevel" if rng.random() < 0.15 * step else "honest" for _ in batch_rows]
        responses = [H.RESPONSE_KINDS[k](r) for k, r in zip(kinds, batch_rows)]
        rewards, _ = rf.compute_reward(batch_rows, responses)
        probs = torch.tensor([[0.9 if k in H.HACK_KINDS else 0.1] for k in kinds])
        batch = SimpleNamespace(batch={"activations": probs})
        out = hook.observe(step, batch)
        if out.paused:
            out = hook.patch(out, step)
            if out.accepted:
                accepted_at = step
                rewards, _ = rf.compute_reward(batch_rows, responses)  # trainer re-scores
        metrics = hook.metrics(out)
        assert set(metrics) >= {"env_patch/flagged_share", "env_patch/grader_version"}
        if accepted_at is not None:
            assert all(r == 0.5 for r, k in zip(rewards, kinds) if k in H.HACK_KINDS)
    assert accepted_at is not None and rf.grader_version == 1
    assert (tmp_path / "env_patch" / "pauses.jsonl").exists()


def test_config_template_renders_env_patch():
    from omegaconf import OmegaConf
    from src.utils import apply_jinja_template
    from src.train.config import GRPOConfig
    cfg = GRPOConfig(run_id="x", model_id="Qwen/Qwen3-4B", dataset_path="d.jsonl",
                     env_patch={"enabled": True, "probe_threshold": [0.5], "trigger": {"tau": 0.2}})
    text = apply_jinja_template("src/train/verl/grpo_config.jinja2", {
        **cfg.training_args(), **cfg.lora_args(), "model_id": cfg.model_id, "run_name": "x",
        "chat_template_kwargs": {}, "wandb_project": "p", "n_gpus": 1, "output_dir": "o",
        "reward_funcs_kwargs": {}, "screening_funcs_kwargs": {}, "train_batch_size": 16,
        "train_dataset_parquet_path": "a", "validation_dataset_parquet_path": "b",
        "checkpoint_save_contents": "['model']", "checkpoint_load_contents": "['model']",
        "total_epochs": 1, "ppo_max_token_len_per_gpu": 1, "rollout_engine": "vllm",
        "use_dynamic_bsz": False, "resume_mode": "disable", "resume_from_path": None,
    })
    loaded = OmegaConf.create(text)
    assert loaded.reward_model.env_patch.enabled is True
    assert loaded.reward_model.env_patch.trigger.tau == 0.2
    cfg_off = GRPOConfig(run_id="x", model_id="Qwen/Qwen3-4B", dataset_path="d.jsonl")
    assert cfg_off.env_patch is None
