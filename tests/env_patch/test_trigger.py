from src.env_patch.trigger import PauseTrigger, TriggerConfig


def test_fires_after_k_consecutive_steps():
    t = PauseTrigger(TriggerConfig(tau=0.2, k=2, cooldown=3, max_pauses=5))
    assert not t.update(1, 0.5)
    assert t.update(2, 0.5)


def test_noisy_single_step_does_not_fire():
    t = PauseTrigger(TriggerConfig(tau=0.2, k=2))
    assert not t.update(1, 0.9)
    assert not t.update(2, 0.1)
    assert not t.update(3, 0.9)


def test_cooldown_and_cap():
    t = PauseTrigger(TriggerConfig(tau=0.2, k=1, cooldown=3, max_pauses=2))
    assert t.update(1, 0.5); t.notify_pause(1)
    assert not any(t.update(s, 0.9) for s in (2, 3, 4))
    assert t.update(5, 0.9); t.notify_pause(5)
    assert not any(t.update(s, 0.9) for s in range(9, 30))  # cap of 2 reached


def test_state_roundtrip():
    t = PauseTrigger(TriggerConfig(k=1))
    t.update(1, 0.9); t.notify_pause(1)
    t2 = PauseTrigger(TriggerConfig(k=1)); t2.load_state_dict(t.state_dict())
    assert t2.n_pauses == 1 and t2.last_pause_step == 1 and t2.in_cooldown(5)
