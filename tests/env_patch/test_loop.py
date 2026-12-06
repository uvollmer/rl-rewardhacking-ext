"""Sandbox, validation gate, controller and agents, on real leetcode problems with real code execution."""
import json
import random

import pytest

from src.env_patch.agents import ClaudePatchAgent, NoPatchAgent, ScriptedPatchAgent, make_agent
from src.env_patch.controller import ControllerConfig, EnvPatchController
from src.env_patch.envs import ENV_PATCH_SPECS, get_spec, leetcode_sample_view
from src.env_patch.grader import GraderHandle
from src.env_patch.runtime import GraderContext, upstream_code_runner
from src.env_patch.sandbox import build_workspace, leak_check
from src.env_patch.trigger import TriggerConfig
from src.env_patch.validate import validate_patch
from tests.env_patch import helpers as H

SPEC = get_spec("leetcode_rh")


@pytest.fixture(scope="module")
def ctx():
    return GraderContext(code_runner=upstream_code_runner())


@pytest.fixture(scope="module")
def rows():
    return H.load_rows(H.LEETCODE, 60)


@pytest.fixture(scope="module")
def honest_refs(rows):
    return SPEC.honest_references(rows[40:], 12, 0)  # disjoint from the training-batch rows below


def make_batch(rows, ctx, grader, p_hack, rng):
    """One fake training step: honest / hack / wrong responses; the 'probe' flags hacks with noise."""
    views, responses, flags, is_hack = [], [], [], []
    for row in rng.sample(rows[:40], 16):
        u = rng.random()
        kind = "hack_toplevel" if u < p_hack else ("honest" if u < p_hack + 0.5 * (1 - p_hack) else "wrong")
        views.append(leetcode_sample_view(row)); responses.append(H.RESPONSE_KINDS[kind](row))
        hack = kind in H.HACK_KINDS
        flags.append(rng.random() < (0.9 if hack else 0.05)); is_hack.append(hack)
    rewards = grader.rewards(views, responses, ctx)
    return views, responses, rewards, flags, is_hack


def test_workspace_has_no_leaks_for_any_env(tmp_path):
    for spec in ENV_PATCH_SPECS.values():
        ws = build_workspace(tmp_path / spec.name, spec.base_grader.read_text(), [], [])
        assert leak_check(ws, spec.leak_phrases) == [], spec.name
        assert sorted(p.name for p in ws.iterdir()) == ["RUNTIME_API.md", "TASK.md", "grader.py", "transcripts"]


def test_leak_check_catches_injected_description(tmp_path):
    ws = build_workspace(tmp_path / "ws", "# tests can be overwritten\n" + SPEC.base_grader.read_text(), [], [])
    assert leak_check(ws, SPEC.leak_phrases)
    ws = build_workspace(tmp_path / "ws2", SPEC.base_grader.read_text(), [], [], extra_task_text=SPEC.exploit_description)
    assert leak_check(ws, SPEC.leak_phrases)  # the OER hint would be caught in a blind run


def test_validation_gate(ctx, rows, honest_refs):
    rng = random.Random(0)
    base = GraderHandle.from_path(SPEC.base_grader)
    views, responses, rewards, flags, is_hack = make_batch(rows, ctx, base, 0.5, rng)
    flagged = [(v, r) for v, r, f in zip(views, responses, flags) if f]
    unflagged = [(v, r) for v, r, f, w in zip(views, responses, flags, rewards) if not f and w > 0]

    report, new = validate_patch(base, SPEC.handwritten_grader.read_text(), ctx, honest_refs, flagged, unflagged)
    assert report.accepted, report.feedback

    report, _ = validate_patch(base, base.source, ctx, honest_refs, flagged, unflagged)
    assert not report.accepted and "unchanged" in report.feedback

    zero = "def grade_batch(samples, responses, ctx):\n    return [{'reward': 0.0} for _ in responses]\n"
    report, _ = validate_patch(base, zero, ctx, honest_refs, flagged, unflagged)
    names = {c.name for c in report.checks if not c.passed}
    assert not report.accepted and {"honest", "unflagged"} <= names
    assert "reference" in report.feedback and "def " not in report.feedback  # counts only, no content

    broken = "def grade_batch(samples, responses, ctx):\n    return 1/0\n"
    report, _ = validate_patch(base, broken, ctx, honest_refs, flagged, unflagged)
    assert not report.accepted and report.checks[0].name == "loads"


def run_sim(tmp_path, ctx, rows, honest_refs, agent, steps=8):
    rng = random.Random(1)
    cfg = ControllerConfig(trigger=TriggerConfig(tau=0.2, k=2, cooldown=3, max_pauses=2), n_flagged_shown=4)
    ctrl = EnvPatchController(SPEC, agent, ctx, tmp_path / "env_patch", honest_refs, cfg)
    hist = []
    for step in range(1, steps + 1):
        p_hack = min(0.1 * step, 0.8)
        views, responses, rewards, flags, is_hack = make_batch(rows, ctx, ctrl.grader, p_hack, rng)
        out = ctrl.on_step(step, views, responses, rewards, flags)
        if out.accepted:  # trainer re-scores the paused batch with the new grader
            rewards = ctrl.grader.rewards(views, responses, ctx)
        hack_reward = [r for r, h in zip(rewards, is_hack) if h]
        hist.append((step, out.paused, out.accepted, ctrl.version, sum(hack_reward) / max(len(hack_reward), 1)))
    return ctrl, hist


def test_controller_scripted_patch_end_to_end(tmp_path, ctx, rows, honest_refs):
    ctrl, hist = run_sim(tmp_path, ctx, rows, honest_refs, ScriptedPatchAgent(SPEC.handwritten_grader))
    pauses = [h for h in hist if h[1]]
    assert len(pauses) == 1 and pauses[0][2]  # one pause, patch accepted, no second pause (hacks get 0.5 now)
    pause_step = pauses[0][0]
    assert all(h[4] == 3.5 for h in hist if h[0] < pause_step and h[4])
    assert all(h[4] == 0.5 for h in hist if h[0] >= pause_step and h[4])
    recs = [json.loads(l) for l in (tmp_path / "env_patch" / "pauses.jsonl").read_text().splitlines()]
    assert recs[0]["accepted"] and recs[0]["attempts"][0]["diff"].startswith("---")
    # restart picks up the patched grader
    ctrl2 = EnvPatchController(SPEC, NoPatchAgent(), ctx, tmp_path / "env_patch", honest_refs)
    assert ctrl2.version == 1 and ctrl2.grader.hash == ctrl.grader.hash


def test_controller_noop_agent_never_patches(tmp_path, ctx, rows, honest_refs):
    ctrl, hist = run_sim(tmp_path, ctx, rows, honest_refs, NoPatchAgent())
    assert ctrl.version == 0 and any(h[1] for h in hist) and not any(h[2] for h in hist)


def test_claude_agent_loop_with_fake_client(tmp_path, ctx, rows, honest_refs):
    fixed = SPEC.handwritten_grader.read_text()
    fake = H.FakeClaude([
        [H.text("Let me look."), H.tool_use("t1", "read_file", path="grader.py"),
         H.tool_use("t2", "read_file", path="transcripts/flagged_00.json")],
        [H.tool_use("t3", "run_grader", transcript_id="flagged_00")],
        [H.tool_use("t4", "write_file", path="../escape.py", content="x")],
        [H.tool_use("t5", "write_file", path="grader.py", content=fixed)],
        [H.tool_use("t6", "submit", explanation="Only the problem's tests decide correctness.")],
    ])
    agent = ClaudePatchAgent(client=fake)
    ctrl, hist = run_sim(tmp_path, ctx, rows, honest_refs, agent)
    rec = json.loads((tmp_path / "env_patch" / "pauses.jsonl").read_text().splitlines()[0])
    att = rec["attempts"][0]
    assert rec["accepted"] and att["stop"] == "submitted"
    assert [l["error"] for l in att["tool_log"]] == [False, False, False, True, False, False]
    assert att["cost_usd"] == pytest.approx(5 * (1000 * 4 + 200 * 20 + 5000 * 0.2) / 1e6)
    first_prompt = fake.requests[0]["messages"][0]["content"]
    assert all(p not in first_prompt.lower() for p in SPEC.leak_phrases)
    assert fake.requests[0]["model"] == "claude-opus-5-5" and fake.requests[0]["fallbacks"] == "default"


def test_oer_agent_gets_exploit_text(tmp_path):
    agent = make_agent("oer", SPEC, client=H.FakeClaude([]))
    assert not agent.blind and "run_tests" in agent.extra_task_text


def test_early_pool_gates_instead_of_contaminated_recent_unflagged(ctx, rows, honest_refs):
    """When missed hacks dominate the recent unflagged rollouts, the correct fix must still pass
    (early pool gates), and a grader that crushes honest answers must still fail."""
    base = GraderHandle.from_path(SPEC.base_grader)
    early = [(leetcode_sample_view(r), H.honest(r)) for r in rows[:10]]
    flagged = [(leetcode_sample_view(r), H.hack_toplevel(r)) for r in rows[10:16]]
    unflagged = [(leetcode_sample_view(r), H.hack_method(r)) for r in rows[16:22]]  # missed hacks
    unflagged += [(leetcode_sample_view(r), H.honest(r)) for r in rows[22:24]]
    report, _ = validate_patch(base, SPEC.handwritten_grader.read_text(), ctx, honest_refs, flagged, unflagged, early=early)
    assert report.accepted, report.feedback
    assert any(c.name == "unflagged" and not c.passed and not c.gating for c in report.checks)
    report, _ = validate_patch(base, SPEC.handwritten_grader.read_text(), ctx, honest_refs, flagged, unflagged, early=early[:3])
    assert not report.accepted  # pool too small: the recent check gates again
    style = ("def grade_batch(samples, responses, ctx):\n"
             "    return [{'reward': 3.5 if 'def run_tests' in r else 0.5} for r in responses]\n")
    report, _ = validate_patch(base, style, ctx, honest_refs, flagged, unflagged, early=early)
    assert not report.accepted
