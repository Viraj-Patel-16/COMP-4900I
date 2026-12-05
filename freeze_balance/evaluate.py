"""Evaluation under fixed freeze schedules.

For a given (p, k) every method sees the same episodes: the initial package /
goal / line positions are fixed by ``seed`` and the freeze schedule comes from
a generator with the same seed, so success can be compared episode by episode.
Actions are deterministic (the policy mean), as in BenchMARL's evaluation.

Metrics per episode:
  return    team return (100 x distance closed, -10 if the line or package hits the floor)
  progress  fraction of the initial package-to-goal distance closed
  drop      line or package hit the floor
  success   package reached the goal (rare: with VMAS drag the package can rise
            only ~0.6 units in 100 steps, while the goal is at least 0.9 away)
Freeze-specific metrics (averaged over freeze events / steps):
  recovery_steps  steps after a freeze ends until the agent is back in contact
                  with the line (TA feedback: the real outage is longer than k)
  recovered_frac  share of freezes after which the agent got back before the episode ended
  comp_vel        mean velocity of the active agents along the line, towards the
                  frozen agent's side (positive = they move to cover the gap)
  tilt_freeze     mean |line angle| while someone is frozen
  tilt_normal     mean |line angle| while nobody is frozen
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .env import FreezeBalanceEnv, FreezeConfig
from .models import Actor

CONTACT_TOL = 0.015  # extra gap (beyond the agent radius) still counted as touching the line
AGENT_RADIUS = 0.03
LINE_HALF = 0.4


@torch.no_grad()
def run_episodes(actor: Actor, p: float, k: int, num_episodes: int = 1000, seed: int = 1234, n_agents: int = 3, package_mass: float = 5.0, max_steps: int = 100, record: bool = True, target: str = "random"):
    env = FreezeBalanceEnv(num_episodes, n_agents=n_agents, package_mass=package_mass, freeze=FreezeConfig(p=p, k_min=k, k_max=k, target=target), max_steps=max_steps, seed=seed)
    E, n = num_episodes, n_agents
    torch.manual_seed(seed)
    obs = env.reset()
    h = actor.init_hidden(E * n)
    traj = {"frozen": [], "remaining": [], "alive": [], "agent_pos": [], "agent_vel": [], "line_pos": [], "line_rot": [], "package_pos": [], "goal_pos": []}
    while env.t < env.max_steps:
        if record:
            st = env.physical_state()
            for key in ("agent_pos", "agent_vel", "line_pos", "line_rot", "package_pos", "goal_pos"):
                traj[key].append(st[key])
            traj["frozen"].append(env.frozen.clone())
            traj["remaining"].append(env.remaining.clone())
            traj["alive"].append(env.alive.clone())
        mean, h = actor.step(obs["obs"].reshape(E * n, -1), obs["prev_action"].reshape(E * n, -1), obs["teammates"].reshape(E * n, n - 1, -1), h, obs["oracle"].reshape(E * n, -1))
        obs, _, _ = env.step(mean.view(E, n, -1))
    if record:  # final state, so the animation shows how each episode ends
        st = env.physical_state()
        for key in ("agent_pos", "agent_vel", "line_pos", "line_rot", "package_pos", "goal_pos"):
            traj[key].append(st[key])
        traj["frozen"].append(env.frozen.clone())
        traj["remaining"].append(env.remaining.clone())
        traj["alive"].append(env.alive.clone())
    episodes = {
        "success": env.success.numpy().copy(),
        "drop": env.dropped.numpy().copy(),
        "return": env.ep_return.numpy().copy(),
        "finish_step": env.finish_step.numpy().copy(),
        "progress": env.progress().numpy().copy(),
    }
    traj = {key: torch.stack(v).numpy() for key, v in traj.items()} if record else None
    return episodes, traj


def freeze_metrics(traj: dict) -> dict:
    frozen = traj["frozen"]  # [T, E] agent index or -1
    alive = traj["alive"]  # [T, E]
    pos, vel = traj["agent_pos"], traj["agent_vel"]  # [T, E, n, 2]
    lpos, rot = traj["line_pos"], traj["line_rot"]  # [T, E, 2], [T, E]
    T, E, n, _ = pos.shape
    angle = np.arctan2(np.sin(rot), np.cos(rot))
    d = np.stack([np.cos(angle), np.sin(angle)], -1)  # line direction [T, E, 2]
    nrm = np.stack([-np.sin(angle), np.cos(angle)], -1)
    rel = pos - lpos[:, :, None, :]
    perp = np.abs((rel * nrm[:, :, None, :]).sum(-1))  # [T, E, n]
    along = (rel * d[:, :, None, :]).sum(-1)
    contact = (perp <= AGENT_RADIUS + CONTACT_TOL) & (np.abs(along) <= LINE_HALF + AGENT_RADIUS)

    any_frozen = (frozen >= 0) & alive
    none_frozen = (frozen < 0) & alive
    tilt = np.abs(angle)
    # wrap angle to [0, pi/2] so a flipped line still reads as "tilted"
    tilt = np.minimum(tilt, math.pi - tilt)
    out = {
        "tilt_freeze": float(tilt[any_frozen].mean()) if any_frozen.any() else float("nan"),
        "tilt_normal": float(tilt[none_frozen].mean()) if none_frozen.any() else float("nan"),
    }

    # Compensation: active agents' velocity along the line, towards the frozen agent
    comp = []
    t_idx, e_idx = np.nonzero(any_frozen)
    if len(t_idx):
        j = frozen[t_idx, e_idx]
        along_te = along[t_idx, e_idx]  # [N, n]
        side = np.sign(along_te[np.arange(len(j)), j][:, None] - along_te)  # direction to frozen agent
        v_along = (vel[t_idx, e_idx] * d[t_idx, e_idx][:, None, :]).sum(-1)
        active = np.ones_like(side, dtype=bool)
        active[np.arange(len(j)), j] = False
        comp = (v_along * side)[active]
    out["comp_vel"] = float(np.mean(comp)) if len(comp) else float("nan")

    # Recovery time after each freeze ends (while the episode is still running)
    rec, recovered = [], []
    for e in range(E):
        f = frozen[:, e]
        for t in range(1, T):
            if f[t - 1] >= 0 and f[t] != f[t - 1] and alive[t, e]:
                j = f[t - 1]
                got_back = None
                for u in range(t, T):
                    if not alive[u, e]:
                        break
                    if contact[u, e, j]:
                        got_back = u - t
                        break
                recovered.append(got_back is not None)
                if got_back is not None:
                    rec.append(got_back)
    out["recovery_steps"] = float(np.mean(rec)) if rec else float("nan")
    out["recovered_frac"] = float(np.mean(recovered)) if recovered else float("nan")
    out["n_freezes"] = len(recovered)
    out["contact_rate_normal"] = float(contact[none_frozen].mean()) if none_frozen.any() else float("nan")
    return out


def evaluate(actor: Actor, p: float, k: int, **kw) -> tuple[dict, dict]:
    episodes, traj = run_episodes(actor, p, k, **kw)
    s = episodes["success"]
    summary = {
        "success": float(s.mean()),
        "drop": float(episodes["drop"].mean()),
        "return": float(episodes["return"].mean()),
        "progress": float(episodes["progress"].mean()),
        "steps_success": float(episodes["finish_step"][s].mean()) if s.any() else float("nan"),
    }
    summary.update(freeze_metrics(traj))
    return summary, episodes
