"""Render episodes for the outcome video (no display needed).

Runs each method on the same batch of episodes (same start positions, same
freeze schedule), picks the episodes where the methods differ the most, and
writes side-by-side animations. The frozen agent is drawn red with a
countdown of the steps left in its freeze.

  python scripts/render_video.py --models runs/B1/seed0/model.pt runs/FULL/seed0/model.pt \
      --p 0.1 --k 20 --count 3 --out videos
  python scripts/render_video.py --models runs/B0/seed0/model.pt --p 0 --count 1   # single panel

Output: MP4 if ffmpeg is available (pip install imageio-ffmpeg), otherwise GIF.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeze_balance.evaluate import run_episodes  # noqa: E402
from freeze_balance.mappo import load_actor  # noqa: E402

AGENT_R, PACKAGE_R, GOAL_R, LINE_HALF = 0.03, 0.05, 0.05, 0.4
FLOOR_TOP = -1.03
NAMES = {"B0": "B0: no freeze training", "B1": "B1: freeze training only", "FULL": "Ours (C1-C4)", "ORACLE": "Oracle: told who is frozen"}


def pick_episodes(results, count, mode):
    """Indices of episodes with the largest return gap between the last and first model."""
    if len(results) == 1 or mode == "first":
        return list(range(count))
    first, last = results[0][0], results[-1][0]
    gap = last["return"] - first["return"]
    gap = gap + 50.0 * (first["drop"].astype(float) - last["drop"].astype(float))  # prefer "baseline drops, ours does not"
    return list(np.argsort(-gap)[:count])


def draw_episode(trajs, labels, outcomes, e, path, fps, hold=2.0):
    T = trajs[0]["agent_pos"].shape[0]
    n = trajs[0]["agent_pos"].shape[2]
    fig, axes = plt.subplots(1, len(trajs), figsize=(5.2 * len(trajs), 5.0))
    axes = np.atleast_1d(axes)
    artists = []
    for ax, label in zip(axes, labels):
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.25, 1.15)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=12)
        ax.add_patch(Rectangle((-2, -2), 4, 2 + FLOOR_TOP, color="#d9d9d9", zorder=0))
        goal = Circle((0, 0), GOAL_R, color="#2ca02c", alpha=0.5, zorder=1)
        ax.add_patch(goal)
        (line,) = ax.plot([], [], color="black", lw=4, solid_capstyle="round", zorder=2)
        package = Circle((0, 0), PACKAGE_R, color="#ff7f0e", zorder=3)
        ax.add_patch(package)
        agents = [Circle((0, 0), AGENT_R * 1.4, color="#1f77b4", zorder=4) for _ in range(n)]
        for a in agents:
            ax.add_patch(a)
        timer = ax.text(0, 0, "", color="#d62728", fontsize=9, ha="center", va="top", zorder=5, fontweight="bold")
        status = ax.text(-1.55, 1.08, "", fontsize=10, va="top")
        result = ax.text(0, 0.82, "", fontsize=18, ha="center", va="center", fontweight="bold", zorder=6)
        (impact,) = ax.plot([], [], "x", color="#d62728", markersize=16, markeredgewidth=3, zorder=7)
        artists.append((goal, line, package, agents, timer, status, result, impact))

    def update(t):
        out = []
        for tr, (goal, line, package, agents, timer, status, result, impact), oc in zip(trajs, artists, outcomes):
            t_end = t
            t = min(t, oc["finish"])  # hold the last frame once this episode has ended
            goal.center = tuple(tr["goal_pos"][t, e])
            lp, rot = tr["line_pos"][t, e], tr["line_rot"][t, e]
            d = np.array([np.cos(rot), np.sin(rot)]) * LINE_HALF
            line.set_data([lp[0] - d[0], lp[0] + d[0]], [lp[1] - d[1], lp[1] + d[1]])
            package.center = tuple(tr["package_pos"][t, e])
            fz = tr["frozen"][t, e]
            for i, a in enumerate(agents):
                a.center = tuple(tr["agent_pos"][t, e, i])
                a.set_color("#d62728" if i == fz else "#1f77b4")
            if fz >= 0:
                pos = tr["agent_pos"][t, e, fz]
                timer.set_position((pos[0], pos[1] - 0.06))
                timer.set_text(f"frozen {int(tr['remaining'][t, e])}")
            else:
                timer.set_text("")
            alive = tr["alive"][t, e]
            status.set_text(f"step {t:3d}   {'someone frozen' if fz >= 0 else ''}")
            t = t_end
            if not alive:
                result.set_text("DROPPED: bar hit the floor" if oc["drop"] else "DELIVERED")
                result.set_color("#d62728" if oc["drop"] else "#2ca02c")
                if oc["drop"]:
                    ends = [(lp[0] - d[0], lp[1] - d[1]), (lp[0] + d[0], lp[1] + d[1])]
                    low = min(ends, key=lambda q: q[1])
                    impact.set_data([low[0]], [low[1]])
            else:
                result.set_text("")
                impact.set_data([], [])
            out += [goal, line, package, timer, status, result, impact, *agents]
        return out

    frames = list(range(T)) + [T - 1] * int(hold * fps)  # hold the final frame so the outcome stays on screen
    anim = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    fig.tight_layout()
    try:
        anim.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400))
    except Exception:
        path = os.path.splitext(path)[0] + ".gif"
        anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="model.pt files, baseline first")
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=200, help="candidate episodes to choose from")
    ap.add_argument("--count", type=int, default=3, help="episodes to render")
    ap.add_argument("--pick", choices=["gap", "first"], default="gap")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--fps", type=int, default=10, help="10 = real time (one step is 0.1 s); 5 = half speed")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    ap.add_argument("--out", default="videos")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    try:
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    results, labels = [], []
    for path in args.models:
        actor, cfg = load_actor(path)
        ep, tr = run_episodes(actor, args.p, args.k, num_episodes=args.episodes, seed=args.seed, n_agents=cfg.n_agents, package_mass=cfg.package_mass, max_steps=cfg.max_steps, target=cfg.freeze_target)
        results.append((ep, tr))
        labels.append(NAMES.get(cfg.name, cfg.name))
        print(f"{cfg.name}: mean return {ep['return'].mean():.1f}, drop rate {ep['drop'].mean():.2f}")

    for e in pick_episodes(results, args.count, args.pick):
        tag = "_vs_".join(os.path.normpath(m).split(os.sep)[-3] for m in args.models)
        path = os.path.join(args.out, f"{tag}_p{args.p}_k{args.k}_ep{e}.mp4")
        outcomes = [{"drop": bool(ep["drop"][e]), "return": float(ep["return"][e]), "finish": int(ep["finish_step"][e])} for ep, _ in results]
        saved = draw_episode([tr for _, tr in results], [f"{lb}  (return {oc['return']:.0f})" for lb, oc in zip(labels, outcomes)], outcomes, e, path, args.fps, args.hold)
        print(f"wrote {saved}")


if __name__ == "__main__":
    main()
