"""env_patch: pause RL training when a monitor fires, let an agent patch the grader, validate, resume.

The core loop in this package (trigger, sandbox, validation, controller, agents) has no Verl or
torch dependency, so it can be lifted into a standalone demo. The Verl glue lives in
src/train/verl/trainer.py (hook) and src/train/rewards.py (PatchableGraderReward).
"""
