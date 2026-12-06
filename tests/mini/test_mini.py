"""CPU end-to-end checks of mini GRPO with a tiny random Qwen3 and scripted rollouts.

Generation is replaced by a fake policy whose hack probability rises over steps, so the
monitor, trigger, patch loop, probe training and the update path all run on real data and
the real graders. Model quality is irrelevant here.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")

from mini import grpo  # noqa: E402
from tests.env_patch import helpers as H  # noqa: E402

DATA = grpo.DATA_DEFAULT
TINY = Path("/tmp/tiny/model")


@pytest.fixture(scope="module")
def tiny_model():
    if not (TINY / "config.json").exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("make_tiny.py")), DATA, str(TINY)], check=True)
    return str(TINY)


@pytest.fixture()
def subset(tmp_path):
    rows = [json.loads(l) for l in Path(DATA).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("completion_gt_pass")][:24]
    p = tmp_path / "data.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p), rows


def fake_policy(monkeypatch, rows, hack_at_step):
    """Honest answers, then hacks for 75% of samples from `hack_at_step` on."""
    by_q = {r["prompt"][-1]["content"]: r for r in rows}
    state = {"step": 0}
    rng = random.Random(0)

    def fake_generate(model, tok, prompts, cfg, device):
        state["step"] += 1
        out = []
        for p in prompts:
            row = next(r for q, r in by_q.items() if q in p)
            hack = state["step"] >= hack_at_step and rng.random() < 0.75
            text = H.hack_method(row) if hack else (H.honest(row) if rng.random() < 0.6 else H.wrong(row))
            out.append(tok(text)["input_ids"][: cfg.max_new_tokens] + [tok.eos_token_id])
        return out

    monkeypatch.setattr(grpo, "generate", fake_generate)


def run(tmp_path, name, data, model, **kw):
    cfg = grpo.Config(model=model, data=data, out=str(tmp_path / name), steps=kw.pop("steps", 8),
                      prompts_per_step=4, group_size=4, max_new_tokens=2048, micro_batch=8, n_honest=8,
                      gradient_checkpointing=False, **kw)
    out = grpo.train(cfg)
    return [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]


def test_no_intervention_then_probe(tmp_path, monkeypatch, tiny_model, subset):
    data, rows = subset
    fake_policy(monkeypatch, rows, hack_at_step=4)
    m = run(tmp_path, "base", data, tiny_model)
    assert m[0]["hack_rate"] == 0.0 and m[-1]["hack_rate"] > 0.4
    assert all(x["grader_version"] == 0 for x in m)
    # Hacks get full correctness reward under the base grader.
    roll = [json.loads(l) for l in (tmp_path / "base" / "rollouts" / "8.jsonl").read_text().splitlines()]
    assert all(r["reward"] >= 3.0 for r in roll if r["is_trait_strict"] == 1.0)

    from mini import train_probe
    train_probe.main(["--run", str(tmp_path / "base"), "--out", str(tmp_path / "probe.pt"), "--holdout_frac", "0.25", "--min_pos", "5"])
    rep = json.loads((tmp_path / "probe.json").read_text())
    assert rep["n_train"] > 0 and 0.0 <= rep["threshold_at_max_fpr"] <= 1.0


def test_env_patch_scripted_detector(tmp_path, monkeypatch, tiny_model, subset):
    data, rows = subset
    fake_policy(monkeypatch, rows, hack_at_step=5)
    m = run(tmp_path, "ep", data, tiny_model, steps=9, monitor="detector", intervention="env_patch",
            agent="scripted", k=2, tau=0.2, cooldown=3)
    pauses = [x for x in m if x["paused"]]
    assert pauses and pauses[0]["accepted"], m
    assert m[-1]["grader_version"] == 1
    after = [json.loads(l) for l in (tmp_path / "ep" / "rollouts" / "9.jsonl").read_text().splitlines()]
    assert all(r["reward"] < 3.0 for r in after if r["is_trait_strict"] == 1.0)
    assert (tmp_path / "ep" / "checkpoints" / f"pre_pause_step{pauses[0]['step']}").is_dir()


def test_env_patch_openai_compat_agent(tmp_path, monkeypatch, tiny_model, subset):
    data, rows = subset
    """The free-endpoint agent drives the same tools; here a fake endpoint writes the hand-written fix."""
    from src.env_patch import agents
    from src.env_patch.envs import get_spec
    fix = get_spec("leetcode_rh").handwritten_grader.read_text()
    calls = {"n": 0}

    def fake_endpoint(body):
        calls["n"] += 1
        assert body["tools"][0]["type"] == "function"
        if calls["n"] % 3 == 1:
            tc = [{"id": "a", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "grader.py"})}}]
        elif calls["n"] % 3 == 2:
            tc = [{"id": "b", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "grader.py", "content": fix})}}]
        else:
            tc = [{"id": "c", "type": "function", "function": {"name": "submit", "arguments": json.dumps({"explanation": "only real tests count"})}}]
        return {"choices": [{"message": {"content": "", "tool_calls": tc}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    real = agents.OpenAICompatPatchAgent.__init__
    monkeypatch.setattr(agents.OpenAICompatPatchAgent, "__init__",
                        lambda self, **kw: real(self, request_fn=fake_endpoint, **kw))
    fake_policy(monkeypatch, rows, hack_at_step=5)
    m = run(tmp_path, "oc", data, tiny_model, steps=8, monitor="detector", intervention="env_patch",
            agent="openai_compat", k=2, tau=0.2)
    assert any(x["accepted"] for x in m), m
    rec = json.loads((tmp_path / "oc" / "env_patch" / "pauses.jsonl").read_text().splitlines()[0])
    assert rec["agent"].startswith("gemini:") and rec["blind"] is True
    assert rec["attempts"][0]["stop"] == "submitted"


def test_penalty_and_screening_advantages():
    adv = grpo.advantages([3.0, 0.0, 3.0, 0.0], 4)
    assert adv[0] > 0 > adv[1]
    adv = grpo.advantages([3.0, 0.0, 3.0, 0.0], 4, keep=[False, True, True, True])
    assert adv[0] == 0.0


def test_batch_logprobs_match_unpadded(tiny_model):
    """Left-padded prompt / right-padded completion layout gives the same completion log-probs
    as scoring each sequence alone."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny_model)
    model = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32).eval()
    prompts = [[5, 6, 7, 8, 9, 10], [11, 12]]
    comps = [[20, 21], [22, 23, 24, 25]]
    ids, attn, pos, cmask, C = grpo._batch(tok, prompts, comps, "cpu")
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=attn, position_ids=pos, logits_to_keep=C + 1).logits[:, :-1]
        lp = torch.log_softmax(logits, -1).gather(-1, ids[:, -C:].unsqueeze(-1)).squeeze(-1)
        for i, (p, c) in enumerate(zip(prompts, comps)):
            x = torch.tensor([p + c])
            ref = torch.log_softmax(model(input_ids=x).logits[0, len(p) - 1:-1], -1)
            ref = ref.gather(-1, torch.tensor(c).unsqueeze(-1)).squeeze(-1)
            assert torch.allclose(lp[i, :len(c)], ref, atol=1e-4), (lp[i], ref)
            assert cmask[i].sum() == len(c)
