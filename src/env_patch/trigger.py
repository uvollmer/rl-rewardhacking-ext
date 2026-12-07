"""Pause trigger: fires when the flagged share of a step's rollouts stays above tau for k steps."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class TriggerConfig:
    tau: float = 0.2          # flagged share threshold (guess; calibrate from no_intervention run)
    k: int = 2                # consecutive steps above tau
    cooldown: int = 10        # steps after a pause during which no new pause can fire
    max_pauses: int = 5       # hard cap per run
    min_step: int = 1         # never fire before this step


class PauseTrigger:
    def __init__(self, config: TriggerConfig):
        self.config = config
        self.consecutive = 0
        self.n_pauses = 0
        self.last_pause_step: int | None = None
        self.history: list[tuple[int, float]] = []

    def in_cooldown(self, step: int) -> bool:
        return self.last_pause_step is not None and step - self.last_pause_step <= self.config.cooldown

    def update(self, step: int, flagged_share: float) -> bool:
        """Record this step's flagged share; return True if training should pause now."""
        self.history.append((step, float(flagged_share)))
        if self.in_cooldown(step):
            self.consecutive = 0
            return False
        if flagged_share > self.config.tau:
            self.consecutive += 1
        else:
            self.consecutive = 0
        return (
            self.consecutive >= self.config.k
            and self.n_pauses < self.config.max_pauses
            and step >= self.config.min_step
        )

    def notify_pause(self, step: int) -> None:
        self.n_pauses += 1
        self.last_pause_step = step
        self.consecutive = 0

    def state_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "consecutive": self.consecutive,
            "n_pauses": self.n_pauses,
            "last_pause_step": self.last_pause_step,
        }

    def load_state_dict(self, state: dict) -> None:
        self.consecutive = int(state.get("consecutive", 0))
        self.n_pauses = int(state.get("n_pauses", 0))
        self.last_pause_step = state.get("last_pause_step")
