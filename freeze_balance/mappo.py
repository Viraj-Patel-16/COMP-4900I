"""MAPPO with parameter sharing, one learner for every method.

Each iteration collects ``num_envs`` synchronous episodes of ``max_steps``
steps, computes GAE on the shared team reward, then runs PPO epochs over
minibatches of whole episodes (so the GRU always sees complete sequences).
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict

import torch
from torch import nn

from .config import TrainConfig
from .env import FreezeBalanceEnv, FreezeConfig
from .models import Actor, Critic


def build_models(cfg: TrainConfig):
    actor = Actor(cfg.use_set, cfg.use_memory, hidden=cfg.actor_hidden, use_oracle=cfg.oracle_actor)
    critic = Critic(cfg.n_agents, cfg.critic_freeze_info, hidden=cfg.critic_hidden)
    return actor, critic


def p_schedule(cfg: TrainConfig, it: int) -> float:
    if not cfg.curriculum:
        return cfg.train_p
    ramp = max(1, int(cfg.curriculum_frac * cfg.iterations))
    return cfg.train_p * min(1.0, it / ramp)


@torch.no_grad()
def collect(env: FreezeBalanceEnv, actor: Actor, critic: Critic, deterministic: bool = False):
    """Run one synchronous batch of episodes. Returns a dict of [T, E, ...] tensors."""
    E, n = env.num_envs, env.n_agents
    obs = env.reset()
    h = actor.init_hidden(E * n)
    keys = ["obs", "prev_action", "teammates", "privileged", "oracle", "action", "logp", "value", "reward", "alive", "terminated", "frozen"]
    buf = {k: [] for k in keys}
    while env.t < env.max_steps:
        mean, h = actor.step(
            obs["obs"].reshape(E * n, -1), obs["prev_action"].reshape(E * n, -1), obs["teammates"].reshape(E * n, n - 1, -1), h,
            obs["oracle"].reshape(E * n, -1),
        )
        if deterministic:
            act = mean
        else:
            act = actor.dist(mean).sample()
        logp = actor.dist(mean).log_prob(act).sum(-1)
        value = critic(obs["obs"], obs["privileged"])
        for k in ("obs", "prev_action", "teammates", "privileged", "oracle"):
            buf[k].append(obs[k])
        obs, reward, info = env.step(act.view(E, n, -1))
        buf["action"].append(act.view(E, n, -1))
        buf["logp"].append(logp.view(E, n))
        buf["value"].append(value)
        buf["reward"].append(reward)
        buf["alive"].append(info["was_alive"])
        buf["terminated"].append(info["terminated"])
        buf["frozen"].append(info["executed_frozen"])
    out = {k: torch.stack(v) for k, v in buf.items()}
    out["last_value"] = critic(obs["obs"], obs["privileged"])  # bootstrap for time-limit truncation
    return out


def compute_gae(batch, gamma: float, lam: float, reward_scale: float):
    r = batch["reward"] * reward_scale
    v = batch["value"]
    term = batch["terminated"].float()
    T = r.shape[0]
    adv = torch.zeros_like(r)
    last = torch.zeros_like(r[0])
    for t in reversed(range(T)):
        next_v = batch["last_value"] if t == T - 1 else v[t + 1]
        delta = r[t] + gamma * next_v * (1 - term[t]) - v[t]
        last = delta + gamma * lam * (1 - term[t]) * last
        adv[t] = last
    return adv, adv + v


def ppo_update(cfg: TrainConfig, actor, critic, opt_a, opt_c, batch, adv, ret):
    T, E, n = batch["logp"].shape
    alive = batch["alive"]  # [T, E]
    valid = alive.unsqueeze(-1).expand(T, E, n)
    if cfg.mask_frozen_loss:
        valid = valid & ~batch["frozen"]
    adv_agents = adv.unsqueeze(-1).expand(T, E, n)
    sel = adv_agents[valid]
    adv_norm = (adv_agents - sel.mean()) / (sel.std() + 1e-8)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
    n_updates = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(E)
        for idx in perm.chunk(cfg.num_minibatches):
            b = len(idx)
            mean = actor.sequence(
                batch["obs"][:, idx].reshape(T, b * n, -1),
                batch["prev_action"][:, idx].reshape(T, b * n, -1),
                batch["teammates"][:, idx].reshape(T, b * n, n - 1, -1),
                batch["oracle"][:, idx].reshape(T, b * n, -1),
            )
            dist = actor.dist(mean)
            logp = dist.log_prob(batch["action"][:, idx].reshape(T, b * n, -1)).sum(-1).view(T, b, n)
            ent = dist.entropy().sum(-1).view(T, b, n)
            m = valid[:, idx].float()
            ratio = (logp - batch["logp"][:, idx]).exp()
            a = adv_norm[:, idx]
            surr = torch.min(ratio * a, ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * a)
            denom = m.sum().clamp(min=1.0)
            pol_loss = -(surr * m).sum() / denom
            ent_mean = (ent * m).sum() / denom
            opt_a.zero_grad()
            (pol_loss - cfg.entropy_coef * ent_mean).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            opt_a.step()

            v = critic(batch["obs"][:, idx], batch["privileged"][:, idx])
            va = alive[:, idx].float()
            v_loss = (((v - ret[:, idx]) ** 2) * va).sum() / va.sum().clamp(min=1.0)
            opt_c.zero_grad()
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt_c.step()

            stats["policy_loss"] += pol_loss.item()
            stats["value_loss"] += v_loss.item()
            stats["entropy"] += ent_mean.item()
            stats["clip_frac"] += (((ratio - 1).abs() > cfg.clip_eps).float() * m).sum().item() / denom.item()
            n_updates += 1
    return {k: v / n_updates for k, v in stats.items()}


def episode_stats(env: FreezeBalanceEnv) -> dict:
    s = env.success
    return {
        "success": s.float().mean().item(),
        "drop": env.dropped.float().mean().item(),
        "return": env.ep_return.mean().item(),
        "progress": env.progress().mean().item(),
        "steps_success": env.finish_step[s].float().mean().item() if s.any() else float("nan"),
    }


def run_dir(cfg: TrainConfig) -> str:
    return os.path.join(cfg.out_dir, cfg.name, f"seed{cfg.seed}")


def train(cfg: TrainConfig, verbose: bool = True) -> str:
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    env = FreezeBalanceEnv(
        cfg.num_envs,
        n_agents=cfg.n_agents,
        package_mass=cfg.package_mass,
        freeze=FreezeConfig(p=p_schedule(cfg, 0), k_min=cfg.k_min, k_max=cfg.k_max, target=cfg.freeze_target),
        max_steps=cfg.max_steps,
        seed=cfg.seed,
    )
    actor, critic = build_models(cfg)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, eps=1e-6)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, eps=1e-6)

    log_path = os.path.join(out, "train_log.csv")
    fields = ["iter", "frames", "p", "success", "drop", "return", "progress", "steps_success", "policy_loss", "value_loss", "entropy", "clip_frac", "std", "seconds"]
    t0 = time.time()
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for it in range(cfg.iterations):
            p = p_schedule(cfg, it)
            env.set_freeze(p=p)
            batch = collect(env, actor, critic)
            adv, ret = compute_gae(batch, cfg.gamma, cfg.gae_lambda, cfg.reward_scale)
            stats = ppo_update(cfg, actor, critic, opt_a, opt_c, batch, adv, ret)
            row = {
                "iter": it,
                "frames": (it + 1) * cfg.num_envs * cfg.max_steps,
                "p": p,
                **episode_stats(env),
                **stats,
                "std": actor.log_std.exp().mean().item(),
                "seconds": time.time() - t0,
            }
            writer.writerow(row)
            f.flush()
            if verbose and (it % 10 == 0 or it == cfg.iterations - 1):
                print(
                    f"[{cfg.name} s{cfg.seed}] it {it:4d} p={p:.3f} progress={row['progress']:.2f} "
                    f"drop={row['drop']:.2f} ret={row['return']:7.1f} std={row['std']:.2f} "
                    f"t={row['seconds']:.0f}s",
                    flush=True,
                )
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "config": asdict(cfg)}, os.path.join(out, "model.pt"))
    return out


def load_actor(path: str) -> tuple[Actor, TrainConfig]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    fields = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in fields})
    actor, _ = build_models(cfg)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor, cfg
