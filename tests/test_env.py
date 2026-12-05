import torch

from freeze_balance.env import FreezeBalanceEnv, FreezeConfig


def _run(env, steps, action_fn):
    obs = env.reset()
    log = []
    for _ in range(steps):
        a = action_fn(obs)
        mask = env.frozen_mask().clone()
        obs, r, info = env.step(a)
        assert torch.equal(mask, info["executed_frozen"])
        log.append(info["executed_frozen"].clone())
    return torch.stack(log)


def test_no_freeze_when_p_zero():
    env = FreezeBalanceEnv(64, freeze=FreezeConfig(p=0.0))
    log = _run(env, 50, lambda o: torch.zeros(64, 4, 2))
    assert not log.any()


def test_schedule_is_reproducible_and_policy_independent():
    cfg = dict(p=0.1, k_min=5, k_max=20)
    a = FreezeBalanceEnv(128, freeze=FreezeConfig(**cfg), seed=7)
    b = FreezeBalanceEnv(128, freeze=FreezeConfig(**cfg), seed=7)
    la = _run(a, 100, lambda o: torch.zeros(128, 4, 2))
    lb = _run(b, 100, lambda o: torch.rand(128, 4, 2) * 2 - 1)
    assert torch.equal(la, lb)


def test_at_most_one_frozen_and_duty_cycle():
    p, k = 0.05, 10
    env = FreezeBalanceEnv(2000, freeze=FreezeConfig(p=p, k_min=k, k_max=k), max_steps=400)
    log = _run(env, 400, lambda o: torch.zeros(2000, 4, 2))
    assert (log.sum(-1) <= 1).all()
    frac = log.any(-1)[100:].float().mean().item()  # skip warm-up from an unfrozen start
    expected = p * k / (1 + p * k)
    assert abs(frac - expected) < 0.03, (frac, expected)


def test_frozen_agent_applies_no_force():
    torch.manual_seed(0)
    env = FreezeBalanceEnv(32, freeze=FreezeConfig(p=1.0, k_min=50, k_max=50), seed=3)
    obs = env.reset()
    mask = env.frozen_mask()
    assert mask.sum(-1).eq(1).all()
    vel0 = env.physical_state()["agent_vel"]
    # Push every agent hard to the right: frozen agents must not accelerate that way
    _, _, _ = env.step(torch.tensor([1.0, 0.0]).expand(32, 4, 2).clone())
    dv = env.physical_state()["agent_vel"] - vel0
    assert (dv[mask][:, 0] < 1e-3).all()
    assert (dv[~mask][:, 0] > 1e-3).all()


def test_observation_shapes():
    env = FreezeBalanceEnv(8, n_agents=4)
    obs = env.reset()
    assert obs["obs"].shape == (8, 4, 16)
    assert obs["prev_action"].shape == (8, 4, 2)
    assert obs["teammates"].shape == (8, 4, 3, 4)
    assert obs["privileged"].shape == (8, 5)
