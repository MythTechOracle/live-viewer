"""
Light Box Learning: Pure Un-Tweaked 2,500-Step Live Viewer
Author: N.K. Williams

A real-time visual window into the exact un-tweaked LightBoxEnv physics
from lightbox-learning/core over 2,500 interaction steps. No hand-coded
movement shortcuts are added—the agent must naturally calibrate its
proprioceptive body map, feel floor contact as gravity anneals (0.0g -> 1.0g),
and discover inverse ground-reaction traction purely through curiosity.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches


class LightBoxEnv:
    """Exact 3-Phase Developmental Environment from lightbox-learning/core."""

    def __init__(self, staged=True):
        self.staged = staged
        if staged:
            self.phase = "1_DARK_BOX"
            self.gate = np.array([1.0, 0.0, 0.0])
            self.gravity = 0.0
            self.friction = 0.0
        else:
            self.phase = "BLACK_BOX_BASELINE"
            self.gate = np.array([1.0, 1.0, 1.0])
            self.gravity = 1.0
            self.friction = 0.8
        self.target_pos = np.array([0.75, 0.75])
        self.reset()

    def reset(self):
        self.pos = np.array([0.2, 0.2])
        self.vel = np.array([0.0, 0.0])
        self.limb_angle = 0.0
        return self._get_obs()

    def _get_obs(self):
        light_grad = 1.0 - np.linalg.norm(self.pos - np.array([1.0, 1.0])) / 1.42
        target_dx = self.target_pos[0] - self.pos[0]
        raw_state = np.array([self.limb_angle, light_grad, target_dx])
        return self.gate * raw_state

    def step(self, action):
        torque, push = np.clip(action, -1.0, 1.0)
        self.limb_angle = np.clip(self.limb_angle + 0.1 * torque, -1.5, 1.5)

        if self.gravity == 0.0:
            accel = np.array([0.05 * push, 0.05 * torque])
        else:
            ground_reaction = -0.08 * push * self.friction * self.gravity
            lift = 0.06 * torque - 0.03 * self.gravity
            accel = np.array([ground_reaction, lift])

        self.vel = 0.85 * self.vel + accel
        self.pos = np.clip(self.pos + self.vel, 0.0, 1.0)
        return self._get_obs()

    def update_curriculum(self, rolling_pred_error, tau=0.008):
        if not self.staged or rolling_pred_error >= tau:
            return
        if self.phase == "1_DARK_BOX":
            self.phase = "2A_LIGHT_BOX"
            self.gate = np.array([1.0, 1.0, 1.0])
        elif self.phase == "2A_LIGHT_BOX":
            self.phase = "2B_FLOOR_GRAVITY"
            self.gravity = 0.2
            self.friction = 0.8
        elif self.phase == "2B_FLOOR_GRAVITY" and self.gravity < 1.0:
            self.gravity = min(1.0, round(self.gravity + 0.2, 2))


class CuriousForwardLearner:
    """Exact online forward-dynamics world model from lightbox-learning/core."""

    def __init__(self, obs_dim=3, act_dim=2, lr=0.08, seed=42):
        self.rng = np.random.default_rng(seed)
        self.lr = lr
        self.W = self.rng.normal(0.0, 0.15, size=(obs_dim, obs_dim + act_dim + 1))

    def predict(self, obs, action, gravity):
        x = np.concatenate([obs, action, [gravity]])
        return self.W @ x

    def select_action(self, obs, gravity):
        candidates = self.rng.uniform(-1.0, 1.0, size=(12, 2))
        preds = np.array([self.predict(obs, a, gravity) for a in candidates])
        # Pure curiosity exploration weighted by predicted state change
        novelty = np.linalg.norm(preds - obs, axis=1)
        return candidates[int(np.argmax(novelty))]

    def update(self, obs, action, gravity, next_obs):
        x = np.concatenate([obs, action, [gravity]])
        pred = self.W @ x
        err = pred - next_obs
        self.W -= self.lr * np.outer(err, x)
        return float(np.mean(err ** 2))


def detect_behavioral_status(env, obs, pred_err, rolling_err, learner):
    """Non-invasive telemetry readout interpreting what the agent is currently feeling."""
    if env.phase == "1_DARK_BOX":
        return "Dark Box: Mapping internal limb boundaries (0.0g)"
    if env.phase == "2A_LIGHT_BOX":
        return "Light Box: Calibrating light gradient & inertia (0.0g)"

    # Phase 2b: inspect whether push weight on target_dx (index 2) has inverted to exploit ground reaction
    push_weight_on_dx = learner.W[2, 4]
    on_floor = env.pos[1] <= 0.05

    if env.gravity < 1.0:
        return f"Floor Contact ({env.gravity:.1f}g): Feeling surface & annealing gravity"
    if rolling_err >= 0.008:
        return "1.0g Floor: Feeling ground reaction & resolving inverse push"
    if push_weight_on_dx > 0.01 and abs(env.vel[0]) > 0.005:
        return "1.0g Mastery: Inverse traction calibrated — moving across floor"
    if on_floor:
        return "1.0g Stabilized: Testing floor traction & balance"
    return "1.0g Stabilized: Airborne limb-floor coordination"


def run_live_viewer(total_steps=2500, tau=0.008, seed=42, interval_ms=20):
    env = LightBoxEnv(staged=True)
    learner = CuriousForwardLearner(seed=seed)

    state = {"obs": env.reset(), "step": 0, "errors": [], "trail_x": [], "trail_y": []}
    history_steps = []
    history_err = []
    history_grav = []

    fig, (ax_room, ax_plot) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        "Light Box Learning — Pure 2,500-Step Live Developmental Feed (N.K. Williams)",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    # Left Panel: The Light Box Arena
    ax_room.set_xlim(-0.05, 1.05)
    ax_room.set_ylim(-0.05, 1.05)
    ax_room.set_aspect("equal")
    ax_room.set_xticks([])
    ax_room.set_yticks([])

    room_bg = patches.Rectangle((0, 0), 1, 1, facecolor="#020617", edgecolor="#334155", linewidth=2)
    ax_room.add_patch(room_bg)

    floor_strip = patches.Rectangle((0, -0.04), 1, 0.04, facecolor="#1e293b", edgecolor="none")
    ax_room.add_patch(floor_strip)

    target_dot = patches.Circle((0.75, 0.75), 0.04, facecolor="#facc15", edgecolor="#fef08a", linewidth=1.5, alpha=0.0)
    ax_room.add_patch(target_dot)

    trail_line, = ax_room.plot([], [], color="#38bdf8", alpha=0.35, linewidth=1.2)
    agent_body = patches.Circle((0.2, 0.2), 0.032, facecolor="#14b8a6", edgecolor="#ffffff", linewidth=1.5, zorder=5)
    ax_room.add_patch(agent_body)
    limb_line, = ax_room.plot([], [], color="#f97316", linewidth=2.8, solid_capstyle="round", zorder=6)

    hud_phase = ax_room.text(
        0.03, 0.96, "", transform=ax_room.transAxes,
        color="#f8fafc", fontsize=9.5, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#334155", alpha=0.85),
    )
    hud_status = ax_room.text(
        0.03, 0.04, "", transform=ax_room.transAxes,
        color="#e2e8f0", fontsize=8.5, va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#334155", alpha=0.85),
    )

    # Right Panel: Live Prediction Error & Gravity Staircase
    ax_plot.set_facecolor("#1e293b")
    ax_plot.set_xlim(0, total_steps)
    ax_plot.set_ylim(0, 0.08)
    ax_plot.set_xlabel("Environment Interaction Steps (2,500-Step Lifetime)", color="#cbd5e1", fontsize=9.5)
    ax_plot.set_ylabel("Rolling Forward Prediction MSE", color="#5eead4", fontsize=9.5)
    ax_plot.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_plot.grid(True, linestyle="--", alpha=0.2, color="#94a3b8")

    ax_grav = ax_plot.twinx()
    ax_grav.set_ylim(-0.05, 1.15)
    ax_grav.set_ylabel("Effective Gravity g(t)", color="#fbbf24", fontsize=9.5)
    ax_grav.tick_params(colors="#fbbf24", labelsize=8.5)

    err_line, = ax_plot.plot([], [], color="#2dd4bf", linewidth=1.8, label="Rolling Prediction Error")
    tau_line = ax_plot.axhline(tau, color="#f43f5e", linestyle=":", linewidth=1.2, label=f"Threshold tau={tau}")
    grav_line, = ax_grav.plot([], [], color="#f59e0b", linewidth=2.0, linestyle="-", label="Gravity g(t)")

    lines = [err_line, tau_line, grav_line]
    labels = [l.get_label() for l in lines]
    ax_plot.legend(lines, labels, loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    def update(_frame):
        if state["step"] >= total_steps:
            return agent_body, limb_line, trail_line, err_line, grav_line, hud_phase, hud_status

        # Advance 2 simulation steps per frame so 2,500 steps plays smoothly in ~25 seconds
        for _ in range(2):
            if state["step"] >= total_steps:
                break
            obs = state["obs"]
            action = learner.select_action(obs, env.gravity)
            next_obs = env.step(action)
            mse = learner.update(obs, action, env.gravity, next_obs)

            state["errors"].append(mse)
            rolling = float(np.mean(state["errors"][-25:]))
            if len(state["errors"]) >= 25:
                env.update_curriculum(rolling, tau=tau)

            state["obs"] = next_obs
            state["step"] += 1
            state["trail_x"].append(env.pos[0])
            state["trail_y"].append(env.pos[1])
            if len(state["trail_x"]) > 120:
                state["trail_x"].pop(0)
                state["trail_y"].pop(0)

            history_steps.append(state["step"])
            history_err.append(rolling)
            history_grav.append(env.gravity)

        # Update room illumination based on phase
        if env.phase == "1_DARK_BOX":
            room_bg.set_facecolor("#020617")
            target_dot.set_alpha(0.0)
            floor_strip.set_facecolor("#1e293b")
        elif env.phase == "2A_LIGHT_BOX":
            room_bg.set_facecolor("#f8fafc")
            target_dot.set_alpha(0.95)
            floor_strip.set_facecolor("#cbd5e1")
        else:
            room_bg.set_facecolor("#f1f5f9")
            target_dot.set_alpha(0.95)
            floor_strip.set_facecolor("#64748b")

        # Update agent body & limb orientation
        agent_body.center = (env.pos[0], env.pos[1])
        limb_len = 0.065
        lx = env.pos[0] + limb_len * np.cos(env.limb_angle)
        ly = env.pos[1] + limb_len * np.sin(env.limb_angle)
        limb_line.set_data([env.pos[0], lx], [env.pos[1], ly])
        trail_line.set_data(state["trail_x"], state["trail_y"])

        rolling_now = history_err[-1]
        status_text = detect_behavioral_status(env, state["obs"], mse, rolling_now, learner)
        hud_phase.set_text(
            f"Step: {state['step']}/{total_steps}  |  Phase: {env.phase}  |  Gravity: {env.gravity:.1f}g"
        )
        hud_status.set_text(f"Telemetry: {status_text}")

        err_line.set_data(history_steps, history_err)
        grav_line.set_data(history_steps, history_grav)

        return agent_body, limb_line, trail_line, err_line, grav_line, hud_phase, hud_status

    ani = animation.FuncAnimation(
        fig, update, frames=total_steps // 2 + 5, interval=interval_ms, blit=False, repeat=False
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pure 2,500-Step Live Viewer for Light Box Learning")
    parser.add_argument("--steps", type=int, default=2500, help="Total interaction steps (default: 2500)")
    parser.add_argument("--tau", type=float, default=0.008, help="Prediction-error graduation threshold")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--interval", type=int, default=20, help="Animation frame interval in ms")
    args = parser.parse_args()
    run_live_viewer(total_steps=args.steps, tau=args.tau, seed=args.seed, interval_ms=args.interval)
