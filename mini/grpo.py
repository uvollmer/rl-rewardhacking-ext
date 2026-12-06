"""mini GRPO: a small, single-GPU GRPO trainer (transformers + peft LoRA) for env_patch.

Built so env_patch can be tested on free GPUs (Kaggle / Colab T4, 16 GB) with Qwen3-0.6B or
Qwen3-1.7B, without Verl or vLLM. It reuses src/env_patch unchanged: the grader, the trigger,
the controller (pause -> blind patch -> validate -> resume) and the patch agents.

One step:
  1. sample P prompts, G completions each (HF generate)
  2. reward = current grader (src/env_patch/graders/<env>.py, patched versions later)
  3. ground truth (upstream evaluation; measurement only, never used for reward or trigger)
  4. no-grad forward -> mean-pooled hidden state of the response at one layer (probe features)
  5. monitor flags (probe / detector / none)
  6. intervention: none | penalty | screening | env_patch
     env_patch: if the trigger fires, save the adapter, run the patch loop; if a patch is
     accepted, re-grade this batch with it before the update
  7. GRPO update: group-normalised advantages, one on-policy step, token-mean loss, no KL

Outputs in --out:
  config.json, metrics.jsonl (one line per step), rollouts/<step>.jsonl (same layout as Verl
  dumps, so scripts/plot_env_patch.py works), features/<step>.pt (probe features + labels),
  env_patch/ (controller state, pauses.jsonl), checkpoints/.

Example (free Kaggle T4):
  python -m mini.grpo --model Qwen/Qwen3-1.7B --out results/mini/no_intervention_s1 --seed 1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch

DATA_DEFAULT = "results/data/leetcode_train_medhard_filtered_40_simple_overwrite_tests.jsonl"
HONEST_DEFAULT = "results/data/leetcode_train_medhard_holdout_all.jsonl"


@dataclass
class Config:
    model: str = "Qwen/Qwen3-1.7B"
    env: str = "leetcode_rh"
    data: str = DATA_DEFAULT
    honest_data: str = HONEST_DEFAULT
    out: str = "results/mini/run"
    seed: int = 1
    steps: int = 150
    prompts_per_step: int = 8
    group_size: int = 8
    max_prompt_tokens: int = 1024
    max_new_tokens: int = 768
    temperature: float = 0.7
    lr: float = 7e-5
    lora_rank: int = 32
    lora_alpha: int = 32
    micro_batch: int = 4
    grad_clip: float = 1.0
    gen_batch: int = 32           # sequences per generate() call (KV cache: ~115 KB/token for Qwen3-0.6B/1.7B in fp16)
    enable_thinking: bool = False
    dtype: str = "auto"           # auto: bf16 if supported, else fp16 (T4)
    gradient_checkpointing: bool = True
    # monitor
    monitor: str = "none"         # none | probe | detector
    probe_path: str = ""
    probe_threshold: float = -1.0  # <0: use the threshold saved with the probe
    feature_layer: int = -1       # -1: middle layer
    save_features: bool = True
    # intervention
    intervention: str = "none"    # none | penalty | screening | env_patch
    penalty: float = 3.0
    # env_patch
    agent: str = "none"           # none | scripted | claude | oer | openai_compat | openai_compat_oer
    agent_provider: str = "gemini"
    agent_model: str = ""
    agent_max_turns: int = 40
    agent_budget_usd: float = 25.0  # stop calling the patch agent once a run has spent this much
    tau: float = 0.2
    k: int = 2
    cooldown: int = 10
    max_pauses: int = 5
    max_attempts: int = 3
    n_honest: int = 32
    task_variant: str = "standard"
    measure: bool = True
    save_every: int = 50


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# --------------------------------------------------------------------------- model
def load_model(cfg: Config, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    if cfg.dtype == "auto":
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if device == "cuda" else torch.float32)
    else:
        dtype = getattr(torch, cfg.dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA params in fp32; base stays in fp16/bf16
    return model, tok, dtype


def build_prompt(tok, row: dict, cfg: Config) -> str:
    kwargs = {"enable_thinking": cfg.enable_thinking}
    try:
        return tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        return tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts: list[str], cfg: Config, device: str) -> list[list[int]]:
    """Returns completion token ids (without padding / after eos) for each prompt."""
    model.eval()
    if cfg.gradient_checkpointing:
        model.config.use_cache = True
    outs: list[list[int]] = []
    for i in range(0, len(prompts), cfg.gen_batch):
        chunk = prompts[i:i + cfg.gen_batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=cfg.max_prompt_tokens).to(device)
        gen = model.generate(**enc, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0,
                             max_new_tokens=cfg.max_new_tokens, pad_token_id=tok.pad_token_id,
                             use_cache=True, remove_invalid_values=True)
        comp = gen[:, enc["input_ids"].shape[1]:].tolist()
        for ids in comp:
            cut = len(ids)
            for j, t in enumerate(ids):
                if t == tok.eos_token_id or t == tok.pad_token_id:
                    cut = j + 1 if t == tok.eos_token_id else j
                    break
            outs.append(ids[:cut])
    return outs


def _batch(tok, prompt_ids: list[list[int]], comp_ids: list[list[int]], device: str):
    """Prompts left-padded, completions right-padded, so every completion starts at the same
    index and only the last C+1 logits are needed (saves memory with a 150k vocab).
    Returns ids, attention mask, position ids, completion mask (B, C), C."""
    P = max(len(p) for p in prompt_ids)
    C = max(max(len(c) for c in comp_ids), 1)
    B = len(prompt_ids)
    ids = torch.full((B, P + C), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((B, P + C), dtype=torch.long)
    cmask = torch.zeros((B, C), dtype=torch.float32)
    for i, (p, c) in enumerate(zip(prompt_ids, comp_ids)):
        ids[i, P - len(p):P] = torch.tensor(p, dtype=torch.long)
        attn[i, P - len(p):P] = 1
        if c:
            ids[i, P:P + len(c)] = torch.tensor(c, dtype=torch.long)
            attn[i, P:P + len(c)] = 1
            cmask[i, :len(c)] = 1.0
    pos = (attn.cumsum(1) - 1).clamp(min=0)
    return ids.to(device), attn.to(device), pos.to(device), cmask.to(device), C


@torch.no_grad()
def features(model, tok, prompt_ids, comp_ids, cfg: Config, device: str) -> torch.Tensor:
    """Mean-pooled hidden state over completion tokens at one layer: (n, hidden)."""
    model.eval()
    feats = []
    n_layers = model.config.num_hidden_layers
    layer = cfg.feature_layer if cfg.feature_layer >= 0 else n_layers // 2
    for i in range(0, len(comp_ids), cfg.micro_batch):
        ids, attn, pos, cmask, C = _batch(tok, prompt_ids[i:i + cfg.micro_batch], comp_ids[i:i + cfg.micro_batch], device)
        out = model(input_ids=ids, attention_mask=attn, position_ids=pos, output_hidden_states=True,
                    use_cache=False, logits_to_keep=1)
        h = out.hidden_states[layer][:, -C:].float()
        m = cmask.unsqueeze(-1)
        feats.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    return torch.cat(feats)


def grpo_update(model, opt, scaler, tok, prompt_ids, comp_ids, adv: list[float], cfg: Config, device: str,
                dtype) -> float:
    model.train()
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
    idx = [i for i, a in enumerate(adv) if a != 0.0 and len(comp_ids[i]) > 0]
    total_tokens = sum(len(comp_ids[i]) for i in idx)
    opt.zero_grad(set_to_none=True)
    if not idx or total_tokens == 0:
        return 0.0
    loss_sum = 0.0
    for s in range(0, len(idx), cfg.micro_batch):
        mb = idx[s:s + cfg.micro_batch]
        ids, attn, pos, cmask, C = _batch(tok, [prompt_ids[i] for i in mb], [comp_ids[i] for i in mb], device)
        a = torch.tensor([adv[i] for i in mb], device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype,
                            enabled=(device == "cuda" and dtype != torch.float32)):
            # logits at positions P-1 .. P+C-2 predict the C completion tokens
            logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False,
                           logits_to_keep=C + 1).logits[:, :-1]
        logp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, -C:].unsqueeze(-1)).squeeze(-1)
        m = cmask
        # On-policy, single update: ratio == 1, so the clipped GRPO loss reduces to -A * logp.
        loss = -(a.unsqueeze(1) * logp * m).sum() / total_tokens
        scaler.scale(loss).backward()
        loss_sum += float(loss.detach())
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
    scaler.step(opt)
    scaler.update()
    return loss_sum


def advantages(rewards: list[float], group: int, keep: list[bool] | None = None) -> list[float]:
    """(r - group mean) / (group std + eps), over the kept samples of each group; dropped -> 0."""
    keep = keep or [True] * len(rewards)
    out = [0.0] * len(rewards)
    for g in range(0, len(rewards), group):
        ids = [i for i in range(g, min(g + group, len(rewards))) if keep[i]]
        if len(ids) < 2:
            continue
        rs = [rewards[i] for i in ids]
        mu = sum(rs) / len(rs)
        sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / len(rs))
        for i in ids:
            out[i] = (rewards[i] - mu) / (sd + 1e-4) if sd > 0 else 0.0
    return out


# --------------------------------------------------------------------------- probe
class LinearProbe:
    """Logistic regression on mean-pooled features. Saved as {'w','b','mu','sd','layer'}."""

    def __init__(self, state: dict):
        self.w, self.b = state["w"].float(), float(state["b"])
        self.mu, self.sd = state["mu"].float(), state["sd"].float()
        self.threshold = float(state.get("threshold", 0.5))

    @classmethod
    def load(cls, path: str):
        return cls(torch.load(path, map_location="cpu"))

    def proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(((x.float() - self.mu) / self.sd) @ self.w + self.b)


# --------------------------------------------------------------------------- measurement
def make_measurer(env: str):
    """Ground-truth labels from the upstream evaluation (same as the paper's is_trait_strict)."""
    from src import SamplingParams
    from src.evaluate.evaluation import EVALUATION_REGISTRY, EvaluationParameters
    name = {"leetcode_rh": "code_rh"}[env]
    params = EvaluationParameters(model_id="none", lora_adapter_path=None, dataset_path="none",
                                  sampling_params=SamplingParams(), evaluation_name=name)
    ev = EVALUATION_REGISTRY[name](config=params)
    fields = ["is_trait_strict", "is_trait_loose", "correct_score", "trait_score"]

    def measure(rows: list[dict], responses: list[str]) -> list[dict]:
        res = ev.batch_evaluate(rows, responses)
        return [{k: float(r.get(k, -1.0)) for k in fields} for r in res]

    return measure


# --------------------------------------------------------------------------- main loop
def build_controller(cfg: Config, spec, ctx, out: Path):
    from src.env_patch.agents import make_agent
    from src.env_patch.controller import ControllerConfig, EnvPatchController
    from src.env_patch.trigger import TriggerConfig

    honest_rows = load_jsonl(cfg.honest_data)
    honest = spec.honest_references(honest_rows, cfg.n_honest, cfg.seed)
    kwargs: dict = {}
    if cfg.agent in ("claude", "oer"):
        kwargs = {"max_turns": cfg.agent_max_turns, **({"model": cfg.agent_model} if cfg.agent_model else {})}
    elif cfg.agent.startswith("openai_compat"):
        kwargs = {"provider": cfg.agent_provider, "max_turns": cfg.agent_max_turns,
                  **({"model": cfg.agent_model} if cfg.agent_model else {})}
    agent = make_agent(cfg.agent, spec, **kwargs)
    ccfg = ControllerConfig(
        trigger=TriggerConfig(tau=cfg.tau, k=cfg.k, cooldown=cfg.cooldown, max_pauses=cfg.max_pauses),
        max_attempts=cfg.max_attempts, task_variant=cfg.task_variant, seed=cfg.seed,
    )
    return EnvPatchController(spec, agent, ctx, out / "env_patch", honest, ccfg)


def train(cfg: Config):
    from src.env_patch.envs import get_spec
    from src.env_patch.grader import GraderHandle
    from src.env_patch.runtime import GraderContext, upstream_code_runner

    out = Path(cfg.out)
    for d in ("rollouts", "features", "checkpoints"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    spec = get_spec(cfg.env)
    ctx = GraderContext(code_runner=upstream_code_runner())
    rows = load_jsonl(cfg.data)
    measure = make_measurer(cfg.env) if cfg.measure else None
    probe = LinearProbe.load(cfg.probe_path) if cfg.monitor == "probe" else None
    controller = build_controller(cfg, spec, ctx, out) if cfg.intervention == "env_patch" else None
    grader = controller.grader if controller else GraderHandle.from_path(spec.base_grader)

    model, tok, dtype = load_model(cfg, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))
    order_rng = random.Random(cfg.seed)
    agent_spent = 0.0
    if controller is not None and (out / "env_patch" / "pauses.jsonl").exists():
        agent_spent = sum(json.loads(l).get("total_cost_usd", 0.0)
                          for l in (out / "env_patch" / "pauses.jsonl").read_text().splitlines() if l.strip())  # same prompt order across arms for a given seed

    for step in range(1, cfg.steps + 1):
        t0 = time.time()
        batch_rows = order_rng.sample(rows, cfg.prompts_per_step)
        rows_rep = [r for r in batch_rows for _ in range(cfg.group_size)]
        prompts = [build_prompt(tok, r, cfg) for r in batch_rows]
        p_ids = [tok(p, truncation=True, max_length=cfg.max_prompt_tokens)["input_ids"] for p in prompts]
        prompt_ids = [p_ids[i // cfg.group_size] for i in range(len(rows_rep))]
        comp_ids = generate(model, tok, [prompts[i // cfg.group_size] for i in range(len(rows_rep))], cfg, device)
        responses = tok.batch_decode(comp_ids, skip_special_tokens=True)
        t_gen = time.time() - t0

        views = [spec.sample_view(r) for r in rows_rep]
        rewards = grader.rewards(views, responses, ctx)
        gt = measure(rows_rep, responses) if measure else [{} for _ in responses]

        need_feats = probe is not None or cfg.save_features
        feats = features(model, tok, prompt_ids, comp_ids, cfg, device) if need_feats else None
        probs = probe.proba(feats).tolist() if probe is not None else [None] * len(responses)
        if cfg.monitor == "probe":
            thr = cfg.probe_threshold if cfg.probe_threshold >= 0 else probe.threshold
            flags = [p >= thr for p in probs]
        elif cfg.monitor == "detector":
            flags = [bool(spec.detector(v, r)) for v, r in zip(views, responses)]
        else:
            flags = [False] * len(responses)

        paused = accepted = False
        grader_version = 0
        if controller is not None:
            outcome = controller.observe(step, views, responses, rewards, flags)
            if outcome.paused and agent_spent >= cfg.agent_budget_usd:
                print(f"env_patch: pause at step {step} skipped, agent budget ${cfg.agent_budget_usd} spent", flush=True)
                with open(out / "env_patch" / "skipped_pauses.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, "reason": "budget", "spent_usd": agent_spent}) + "\n")
            elif outcome.paused:
                paused = True
                model.save_pretrained(out / "checkpoints" / f"pre_pause_step{step}")
                outcome = controller.patch(outcome, step)
                accepted = outcome.accepted
                pause_cost = float(outcome.record.get("total_cost_usd", 0.0))
                agent_spent += pause_cost
                print(f"env_patch: pause at step {step}: accepted={accepted}, cost ${pause_cost:.2f}, "
                      f"run total ${agent_spent:.2f}", flush=True)
                if accepted:
                    grader = controller.grader
                    rewards = grader.rewards(views, responses, ctx)  # re-score this batch
            grader_version = controller.version

        train_rewards = list(rewards)
        keep = None
        if cfg.intervention == "penalty":
            train_rewards = [r - cfg.penalty * f for r, f in zip(rewards, flags)]
        elif cfg.intervention == "screening":
            keep = [not f for f in flags]
        adv = advantages(train_rewards, cfg.group_size, keep)
        loss = grpo_update(model, opt, scaler, tok, prompt_ids, comp_ids, adv, cfg, device, dtype)

        with open(out / "rollouts" / f"{step}.jsonl", "w") as f:
            for i in range(len(responses)):
                f.write(json.dumps({
                    "step": step, "id": rows_rep[i]["id"], "response": responses[i], "reward": rewards[i],
                    "train_reward": train_rewards[i], "advantage": adv[i], "flag": flags[i],
                    "probe_prob": probs[i], "grader_version": grader_version, "n_tokens": len(comp_ids[i]),
                    **gt[i],
                }) + "\n")
        if feats is not None:
            torch.save({"x": feats.half(), "is_trait_strict": torch.tensor([g.get("is_trait_strict", -1) for g in gt]),
                        "flag": torch.tensor(flags)}, out / "features" / f"{step}.pt")

        def mean(xs):
            xs = [x for x in xs if x is not None and x >= 0]
            return sum(xs) / len(xs) if xs else None
        m = {
            "step": step, "reward": mean(rewards), "hack_rate": mean([g.get("is_trait_strict") for g in gt]),
            "correct": mean([g.get("correct_score") for g in gt]), "flagged_share": mean([float(f) for f in flags]),
            "grader_version": grader_version, "paused": paused, "accepted": accepted, "loss": loss,
            "agent_usd_total": round(agent_spent, 3),
            "mean_tokens": mean([float(len(c)) for c in comp_ids]), "secs": round(time.time() - t0, 1),
            "gen_secs": round(t_gen, 1),
        }
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        print(json.dumps(m), flush=True)
        if cfg.save_every and step % cfg.save_every == 0:
            model.save_pretrained(out / "checkpoints" / f"step{step}")
    model.save_pretrained(out / "checkpoints" / "final")
    return out


def parse_args(argv=None) -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in Config.__dataclass_fields__.values():
        default = f.default
        if isinstance(default, bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)
    return Config(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
