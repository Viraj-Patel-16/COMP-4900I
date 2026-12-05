"""Experiment configurations.

Every method is the same MAPPO learner with different switches:

  B0       trained without freezes, no components
  B1       trained with freezes (p = 0.05, k ~ U{5..20}), no components
  FULL     B1 + C1 curriculum + C2 teammate set + C3 memory + C4 freeze-aware critic/loss
  no_C1..no_C4   FULL with one component removed
  ORACLE   B1 + the actor is told who is frozen and for how long. Not a valid
           method (it breaks "nobody is told"); it is the ceiling for what any
           freeze-detecting method could reach.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    name: str = "B0"
    seed: int = 0

    # Task. n = 3 (the VMAS default) instead of BenchMARL's 4: with 4 agents the
    # spare lifting force hides the freezes (B0 never drops, even with one agent
    # frozen for the whole episode), which is the proposal's backup case.
    n_agents: int = 3
    package_mass: float = 5.0
    max_steps: int = 100

    # Freezes during training
    train_p: float = 0.0
    k_min: int = 5
    k_max: int = 20
    freeze_target: str = "random"  # "random" or "package" (freeze the agent closest to the package)

    # Components
    curriculum: bool = False  # C1: ramp p from 0 to train_p
    curriculum_frac: float = 0.3
    use_set: bool = False  # C2: teammate set (Deep Sets)
    use_memory: bool = False  # C3: GRU + previous action
    critic_freeze_info: bool = False  # C4a: critic sees the freeze state
    mask_frozen_loss: bool = False  # C4b: frozen agent-steps left out of the actor loss
    oracle_actor: bool = False  # reference only: actor is told the true freeze state (upper bound)

    # PPO / MAPPO
    num_envs: int = 200  # episodes per iteration (frames per iteration = num_envs * max_steps)
    iterations: int = 150  # 150 * 200 * 100 = 3M frames, BenchMARL's default budget
    epochs: int = 10
    num_minibatches: int = 4
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.0
    max_grad_norm: float = 5.0
    reward_scale: float = 0.1
    actor_hidden: int = 128
    critic_hidden: int = 256

    threads: int = 0  # 0 = let torch decide
    out_dir: str = "runs"

    def replace(self, **kw) -> "TrainConfig":
        return dataclasses.replace(self, **kw)


TRAIN_FREEZE = dict(train_p=0.05, k_min=5, k_max=20)
ALL_COMPONENTS = dict(curriculum=True, use_set=True, use_memory=True, critic_freeze_info=True, mask_frozen_loss=True)

PRESETS: dict[str, dict] = {
    "B0": dict(),
    "B1": dict(**TRAIN_FREEZE),
    "FULL": dict(**TRAIN_FREEZE, **ALL_COMPONENTS),
    "no_C1": dict(**TRAIN_FREEZE, **{**ALL_COMPONENTS, "curriculum": False}),
    "no_C2": dict(**TRAIN_FREEZE, **{**ALL_COMPONENTS, "use_set": False}),
    "no_C3": dict(**TRAIN_FREEZE, **{**ALL_COMPONENTS, "use_memory": False}),
    "no_C4": dict(**TRAIN_FREEZE, **{**ALL_COMPONENTS, "critic_freeze_info": False, "mask_frozen_loss": False}),
    "ORACLE": dict(**TRAIN_FREEZE, oracle_actor=True),
}


def make_config(preset: str, **overrides) -> TrainConfig:
    if preset not in PRESETS:
        raise KeyError(f"Unknown preset {preset!r}. Choose from {list(PRESETS)}")
    return TrainConfig(name=preset, **PRESETS[preset]).replace(**overrides)
