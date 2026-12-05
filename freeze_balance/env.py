"""VMAS Balance with random actuator freezes.

Freeze process (one draw per environment, per step):
  * If nobody is frozen, with probability ``p`` one agent (uniformly at random)
    becomes frozen. The freeze lasts ``k`` steps, with ``k`` drawn uniformly
    from ``k_range`` (inclusive). Only one agent can be frozen at a time.
  * A frozen agent still observes and still picks an action, but the force it
    applies is replaced with zero. Gravity, drag and collisions still act on it.
  * No agent is told about the freeze. The freeze state is exposed separately
    (``privileged``) so that only the centralised critic can use it in training.

The freeze state is advanced right after each physics step, so the freeze
that will apply to the *next* action is already known when the observation is
taken. This keeps the critic's privileged input aligned with the actor's
decision point.

Episodes are synchronous: all ``num_envs`` environments start together and run
for exactly ``max_steps`` steps. Environments that finish early (package
delivered or dropped) keep being simulated but are flagged as not alive, and
their transitions are ignored by the learner. This keeps recurrent sequences
aligned with episodes and makes the freeze schedule independent of the
policy, so seeding the freeze generator gives every method the exact same
freeze schedule at evaluation time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import vmas

BASE_OBS_DIM = 16
ACTION_DIM = 2
TEAMMATE_FEAT_DIM = 4  # relative position (2) + relative velocity (2)
ORACLE_FEAT_DIM = 5  # am I frozen, is a teammate frozen, steps left (scaled), frozen agent's relative position


@dataclass
class FreezeConfig:
    p: float = 0.0
    k_min: int = 10
    k_max: int = 10
    target: str = "random"  # "random": uniform agent; "package": the agent closest to the package


class FreezeBalanceEnv:
    def __init__(
        self,
        num_envs: int,
        n_agents: int = 4,
        package_mass: float = 5.0,
        freeze: FreezeConfig | None = None,
        max_steps: int = 100,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.freeze = freeze or FreezeConfig()
        self.env = vmas.make_env(
            scenario="balance",
            num_envs=num_envs,
            device=device,
            continuous_actions=True,
            max_steps=None,  # we handle the horizon ourselves
            seed=seed,
            n_agents=n_agents,
            package_mass=package_mass,
            random_package_pos_on_line=True,
        )
        self.scenario = self.env.scenario
        self.world = self.env.world
        self.freeze_gen = torch.Generator(device="cpu").manual_seed(seed + 1)

        E, n = num_envs, n_agents
        self.t = 0
        self.frozen = torch.full((E,), -1, dtype=torch.long)  # agent index or -1
        self.remaining = torch.zeros(E, dtype=torch.long)
        self.prev_action = torch.zeros(E, n, ACTION_DIM)
        self.alive = torch.ones(E, dtype=torch.bool)
        self.success = torch.zeros(E, dtype=torch.bool)
        self.dropped = torch.zeros(E, dtype=torch.bool)
        self.finish_step = torch.full((E,), max_steps, dtype=torch.long)
        self.ep_return = torch.zeros(E)
        self.init_dist = torch.ones(E)
        self.final_dist = torch.ones(E)

    # ------------------------------------------------------------------ freeze
    def set_freeze(self, p: float | None = None, k_min: int | None = None, k_max: int | None = None, target: str | None = None):
        if target is not None:
            self.freeze.target = target
        if p is not None:
            self.freeze.p = float(p)
        if k_min is not None:
            self.freeze.k_min = int(k_min)
        if k_max is not None:
            self.freeze.k_max = int(k_max)

    def _maybe_start_freeze(self):
        E, n = self.num_envs, self.n_agents
        # Always draw the random numbers, so the schedule only depends on the
        # generator seed and the freeze parameters, never on what is frozen.
        u = torch.rand(E, generator=self.freeze_gen)
        who = torch.randint(0, n, (E,), generator=self.freeze_gen)
        k = torch.randint(self.freeze.k_min, self.freeze.k_max + 1, (E,), generator=self.freeze_gen)
        if self.freeze.target == "package":
            pos = torch.stack([a.state.pos for a in self.world.agents], dim=1)
            dist = torch.linalg.vector_norm(pos - self.scenario.package.state.pos.unsqueeze(1), dim=-1)
            who = dist.argmin(dim=1)
        start = (self.frozen < 0) & (u < self.freeze.p)
        self.frozen = torch.where(start, who, self.frozen)
        self.remaining = torch.where(start, k, self.remaining)

    def _advance_freeze(self):
        active = self.frozen >= 0
        self.remaining = torch.where(active, self.remaining - 1, self.remaining)
        ended = active & (self.remaining <= 0)
        self.frozen = torch.where(ended, torch.full_like(self.frozen, -1), self.frozen)
        self._maybe_start_freeze()

    def frozen_mask(self) -> torch.Tensor:
        """[E, n] bool: which agent's next action will be replaced by zero."""
        idx = torch.arange(self.n_agents).unsqueeze(0)
        return self.frozen.unsqueeze(1) == idx

    # -------------------------------------------------------------- observing
    def _observe(self, raw_obs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        E, n = self.num_envs, self.n_agents
        base = torch.stack(raw_obs, dim=1)  # [E, n, 16]
        pos = torch.stack([a.state.pos for a in self.world.agents], dim=1)  # [E, n, 2]
        vel = torch.stack([a.state.vel for a in self.world.agents], dim=1)
        rel_pos = pos.unsqueeze(1) - pos.unsqueeze(2)  # [E, i, j, 2] = p_j - p_i
        rel_vel = vel.unsqueeze(1) - vel.unsqueeze(2)
        feats = torch.cat([rel_pos, rel_vel], dim=-1)  # [E, n, n, 4]
        others = ~torch.eye(n, dtype=torch.bool)
        teammates = feats[:, others].reshape(E, n, n - 1, TEAMMATE_FEAT_DIM)

        frozen_onehot = self.frozen_mask().float()  # [E, n]
        any_frozen = (self.frozen >= 0).float()  # [E]
        frozen_pos = pos[torch.arange(E), self.frozen.clamp(min=0)]  # [E, 2]
        rel_frozen = (frozen_pos.unsqueeze(1) - pos) * any_frozen.view(E, 1, 1)
        steps_left = (self.remaining.float() / max(self.freeze.k_max, 1)) * any_frozen
        oracle = torch.cat(
            [
                frozen_onehot.unsqueeze(-1),
                ((1 - frozen_onehot) * any_frozen.unsqueeze(1)).unsqueeze(-1),
                steps_left.view(E, 1, 1).expand(E, n, 1),
                rel_frozen,
            ],
            dim=-1,
        )
        remaining = (self.remaining.float() / max(self.freeze.k_max, 1)).unsqueeze(1)
        privileged = torch.cat([frozen_onehot, remaining * (self.frozen >= 0).float().unsqueeze(1)], dim=1)
        return {
            "obs": base,  # native 16-dim observation
            "prev_action": self.prev_action.clone(),  # commanded, not executed
            "teammates": teammates,  # unordered set, no IDs
            "privileged": privileged,  # critic only, never given to the actor
            "oracle": oracle,  # [E, n, 5] true freeze state per agent, only for the ORACLE reference
        }

    # ---------------------------------------------------------------- control
    def reset(self) -> dict[str, torch.Tensor]:
        raw = self.env.reset()
        E = self.num_envs
        self.t = 0
        self.frozen.fill_(-1)
        self.remaining.zero_()
        self.prev_action.zero_()
        self.alive.fill_(True)
        self.success.zero_()
        self.dropped.zero_()
        self.finish_step.fill_(self.max_steps)
        self.ep_return.zero_()
        self.init_dist = self._package_goal_dist()
        self.final_dist = self.init_dist.clone()
        self._maybe_start_freeze()
        return self._observe(raw)

    def step(self, action: torch.Tensor):
        """action: [E, n, 2] in [-1, 1] (commanded). Returns obs, reward [E], info."""
        action = action.clamp(-1.0, 1.0)
        mask = self.frozen_mask()
        executed = torch.where(mask.unsqueeze(-1), torch.zeros_like(action), action)
        raw, rews, dones, _ = self.env.step([executed[:, i] for i in range(self.n_agents)])
        self.t += 1

        reward = rews[0].clone()  # shared team reward
        was_alive = self.alive.clone()
        reward = torch.where(was_alive, reward, torch.zeros_like(reward))
        self.ep_return += reward

        terminated = dones & was_alive
        on_ground = self.scenario.on_the_ground.bool()
        self.dropped |= terminated & on_ground
        self.success |= terminated & ~on_ground
        self.finish_step = torch.where(terminated, torch.full_like(self.finish_step, self.t), self.finish_step)
        self.final_dist = torch.where(was_alive, self._package_goal_dist(), self.final_dist)
        self.alive &= ~dones

        self.prev_action = action.clone()
        self._advance_freeze()
        info = {
            "executed_frozen": mask,  # [E, n] which agents were frozen this step
            "terminated": terminated,  # [E] episode ended by success/drop this step
            "was_alive": was_alive,  # [E] transition is real
        }
        return self._observe(raw), reward, info

    def _package_goal_dist(self) -> torch.Tensor:
        return torch.linalg.vector_norm(self.scenario.package.state.pos - self.scenario.package.goal.state.pos, dim=1)

    def progress(self) -> torch.Tensor:
        """Fraction of the initial package-to-goal distance closed (1 = delivered)."""
        return (self.init_dist - self.final_dist) / self.init_dist

    def episode_done(self) -> bool:
        return self.t >= self.max_steps or not bool(self.alive.any())

    # ------------------------------------------------------------ inspection
    def physical_state(self) -> dict[str, torch.Tensor]:
        """Raw state used by evaluation metrics (recovery time, compensation)."""
        return {
            "agent_pos": torch.stack([a.state.pos for a in self.world.agents], dim=1).clone(),
            "agent_vel": torch.stack([a.state.vel for a in self.world.agents], dim=1).clone(),
            "line_pos": self.scenario.line.state.pos.clone(),
            "line_rot": self.scenario.line.state.rot.squeeze(-1).clone(),
            "package_pos": self.scenario.package.state.pos.clone(),
            "goal_pos": self.scenario.package.goal.state.pos.clone(),
        }
