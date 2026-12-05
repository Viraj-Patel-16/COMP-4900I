# Keeping the Balance: Swarm MARL Under Random Actuator Freezes

COMP 4900I / COMP 5801G course project (Project Stub D).
Viraj Patel (101281158), Haard Patel (101318473).

A team of agents in VMAS **Balance** must lift a rigid line and carry a package
towards a goal. At random times one agent's actuators **freeze**: for `k` steps
its force is replaced with zero, it keeps observing and choosing actions, and
nobody is told. We measure how much this hurts MAPPO (Q1), add four components
that keep parameter sharing and no communication (Q2), and remove them one at a
time (Q3).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests        # ~30 s
```

Everything runs on a CPU. No GPU is needed.

## How to run everything

```bash
# 1. Train (resumable, runs jobs in parallel, one CPU thread each)
python scripts/run_sweep.py --stage main         # B0, B1, FULL x 5 seeds
python scripts/run_sweep.py --stage ablations    # FULL minus C1..C4 x 3 seeds

# 2. Evaluate every model on the (p, k) grid, 1000 shared episodes per setting
#    (--threads 1 matters if training is running at the same time: otherwise
#     PyTorch oversubscribes the CPU and evaluation gets ~7x slower)
python scripts/eval_grid.py --threads 1

# 3. Figures + summary table (results/)
python scripts/plot.py

# 4. Clips for the video (videos/)
python scripts/render_video.py --models runs/B1/seed0/model.pt runs/FULL/seed0/model.pt --p 0.1 --k 20 --count 3
```

Single runs: `python scripts/train.py --preset FULL --seed 0`. Any config
field can be overridden, e.g. `--set n_agents=4 package_mass=15`.

### Compute (measured, one CPU thread per run)

| run | time per run |
|---|---|
| B0, B1, no_C3 (no GRU) | ~12 min |
| FULL, no_C1, no_C2, no_C4 (GRU) | ~35 min |

On an 8-core laptop with `--jobs 7`, `main` takes about 1 h and `ablations`
about 1.5 h. Evaluation takes about 1 min per model.

## Methods

| name | trained with freezes | C1 curriculum | C2 teammate set | C3 memory | C4 freeze-aware critic + loss |
|---|---|---|---|---|---|
| B0 | no | | | | |
| B1 | yes | | | | |
| FULL | yes | ✓ | ✓ | ✓ | ✓ |
| no_Cx | yes | all except Cx | | | |

* **C1 curriculum**: `p` rises linearly from 0 to 0.05 over the first 30% of training.
* **C2 teammate set**: each agent also gets the unordered, ID-free set
  `{(p_j - p_i, v_j - v_i)}`, encoded with Deep Sets (shared φ, sum + max pooling).
* **C3 memory**: a GRU in the actor, plus the agent's own previous *commanded*
  action as input (a frozen agent sees that its command had no effect).
* **C4 freeze info in training only**: the centralised critic also gets the
  freeze state (one-hot of who is frozen + steps left), and frozen agent-steps
  are left out of the actor loss, since those actions had no effect. The actor
  never sees the freeze state.

All methods use the same MAPPO learner (`freeze_balance/mappo.py`), the same
budget (3M frames, 150 iterations of 200 episodes), and the same actor building
blocks, so B1 vs FULL differs only in the components.

## Freeze model

At every step, if nobody is frozen, with probability `p` one agent (uniform)
becomes frozen for `k` steps. Training uses `p = 0.05`, `k ~ U{5..20}`.
Evaluation uses the grid `p ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2}`, `k ∈ {5, 10, 20}`,
1000 episodes per setting. All methods see the **same episodes and the same
freeze schedules** (the schedule depends only on the evaluation seed, not on
the policy), so results can be compared episode by episode.

## Metrics

* **return**: the team reward, 100 × (distance the package moved towards the goal), −10 on a drop
* **progress**: fraction of the start-to-goal distance closed in the episode
* **drop rate**: the line or package touched the floor
* **recovery steps**: after a freeze ends, steps until that agent is back in contact with the line (TA feedback: the real outage is longer than `k`)
* **compensation**: the other agents' velocity along the line towards the frozen agent's side
* **line tilt** during freezes vs normal operation

Seeds are aggregated with the interquartile mean (IQM) and a 95% bootstrap CI,
as in rliable / marl-eval.

## Design decisions that differ from the proposal (and why)

1. **Headline metric is return and drop rate, not success rate.** With VMAS
   drag (0.25) the package's top speed is about 0.06 units/s, so in 100 steps
   it can rise ~0.6 units, while the goal is always at least 0.9 away. No
   method ever delivers within the 100-step limit used by BenchMARL, so
   success is always 0. That is also why the VMAS paper reports reward for
   Balance. Success is still logged.
2. **n = 3 agents (the VMAS default) instead of 4.** We confirmed the TA's
   prediction: with 4 agents, B0's return only drops from 66 to 60 at
   p = 0.05, k = 10, and it **never** drops the package, even with one agent
   frozen for the entire episode. The spare lifting force hides the freezes.
   With 3 agents the same B0 setup drops from 50 to 41 return with 6% drops,
   and to 24 return with 31% drops at p = 0.2, k = 20. This is the "make the
   setting harder" backup from the proposal. The 4-agent result is reported
   as part of Q1.
3. **Own MAPPO implementation instead of BenchMARL.** C4 needs the frozen
   agent-steps removed from the actor loss and privileged input for the
   critic only, and the GRU needs whole-episode minibatches. Doing this inside
   BenchMARL/TorchRL means patching its loss and collector. A single small
   learner for every method also guarantees that B0, B1, FULL and the
   ablations differ only in the components. Defaults follow BenchMARL's MAPPO
   (shared parameters, centralised critic on all observations, clip 0.2,
   γ = 0.99, 3M frames) with a higher learning rate (3e-4) to fit the budget.
4. **Synchronous episodes.** All environments in a batch start together and
   run for 100 steps. Finished environments are masked out. This keeps GRU
   sequences aligned with episodes and makes the freeze schedule independent
   of the policy.

## Pilot findings (1 seed each, 500 shared episodes per setting)

Return / drop rate, 3 agents:

| setting | B0 | B1 | FULL | ORACLE |
|---|---|---|---|---|
| p = 0 | 49.5 / 0.000 | 47.7 / 0.000 | 47.8 / 0.000 | 48.3 / 0.000 |
| p = 0.05, k = 10 | 40.3 / 0.060 | 40.9 / 0.000 | 40.0 / 0.002 | 41.2 / 0.000 |
| p = 0.1, k = 20 | 28.9 / 0.218 | 33.8 / 0.010 | 32.7 / 0.010 | 33.8 / 0.004 |
| p = 0.2, k = 20 | 24.3 / 0.298 | 30.6 / 0.022 | 29.9 / 0.010 | 30.7 / 0.010 |

* Freezes hurt B0 badly: up to −51% return and 30% drops.
* Training with freezes (B1) removes almost all drops.
* The ORACLE, which is told exactly who is frozen and for how long, is no
  better than B1. Once agents are trained with freezes, information about
  the freeze has no value here, so no freeze-detecting method can beat B1.
  The remaining loss is physical: with 2 of 3 agents pushing, the team climbs
  at about half speed during a freeze.
* The same holds for the two harder variants we tried (package mass 10, and
  freezes that always hit the agent closest to the package): ORACLE ≈ B1.
* FULL recovers about 15% faster after a freeze ends, but matches B1 on return.

## Repository layout

```
freeze_balance/
  env.py        VMAS Balance + freeze process, extra observations, privileged critic input
  models.py     shared actor (MLP / Deep Sets / GRU) and centralised critic
  mappo.py      rollout collection, GAE, PPO update with frozen-step masking, curriculum
  config.py     presets: B0, B1, FULL, no_C1..no_C4
  evaluate.py   evaluation under fixed freeze schedules + freeze metrics
scripts/
  train.py  run_sweep.py  eval_grid.py  plot.py  render_video.py
tests/
  test_env.py   freeze process and environment checks
```
