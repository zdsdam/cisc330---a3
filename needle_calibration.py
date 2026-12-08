"""
needle_calibration.py — measure the needle's central angle and its bending.

Inputs (from the assignment)
  observations  one record per robot configuration: joint settings
                (translation_mm, rotation_deg, depth_mm) and the MRI positions
                of M1, M2, M3 (end effector) and M4 (needle tip), in mm
  M_ROBOT       marker coordinates in the robot frame (mm), from Task 1

Outputs
  angle_deg       angle between the central needle line and the robot's +z axis
  deflection_k    k in deflection = k depth^2 (mm^-1)
  power_p         exponent of a free power-law fit deflection = c depth^p
  deflection_mm   signed lateral deflection of every sample from the central line

Conventions (shared with Task 3)
  depth d is the handout depth, with the ideal home tip at (0, -d, d). The
  needle travels L = sqrt(2) d along its own axis. The deflection law
  0.001 d^2 uses the same d, so the tip is 2.5 mm off at d = 50 mm.

Why the tip traces a helix
  The needle spins 360 degrees per 5 mm of forward travel L. A bent needle's
  bend direction spins with it, so the tip lies on a circle of radius
  k d^2 around the ideal line, at phase phi = 2 pi L / 5 + phi0:
      tip = forward_kinematics(t, theta, d)
            + Rz(theta) k d^2 (cos(phi) u + sin(phi) v)
  with u and v perpendicular to the needle. This is the handout's widening
  helical cone. Its axis is the central needle trajectory.

Motion sequence
  For each robot pose (t, theta) in (0, 0), (0, +30), (0, -30), (10, 0):
      move to the pose with the needle retracted (d = 0),
      insert d = 0 to 60 mm in 0.5 mm steps, localizing M1–M4 at each step.
  * 0.5 mm of depth is 0.71 mm of travel, about 7 samples per needle turn,
    so the helix is sampled all the way around. Steps of 5/sqrt(2) mm of depth
    (exactly one turn) would freeze the bend direction. The tip path then
    looks like a straight line at the wrong angle.
  * d = 60 mm passes the 50 mm / 2.5 mm faulty-needle threshold.
  * The poses stay inside the Task 2 rotation and translation ranges. They
    check that the needle trajectory moves rigidly with the robot and they
    average out marker noise.

Plan
  1. For each configuration, register the end effector with Task 1
     (mri_to_robot on M1–M3) and map M4 into the end-effector frame.
  2. Fit a straight line by principal component analysis as a first guess.
     It is slightly biased because the helix widens with depth.
  3. Fit the full helix model by least squares: exit point p0, direction n,
     k, and one phase phi0 per pose, with the known spin pitch. The angle is
     acos(n . z).
  4. Measure deflection without assuming the law: project each tip's
     perpendicular offset onto the known spin direction. This signed value
     is unbiased under noise, while the plain distance is always positive.
     Average over each needle turn and fit c d^p by least squares. A value
     p near 2 confirms the quadratic law.

Edge cases
  * Fewer than ten samples raises ValueError.
  * (k, phi0) and (-k, phi0 + pi) describe the same helix; k is reported >= 0.

PDF references
  * HW-Robot-Nav.pdf, pp. 1–4 and 7–8, gives the spin rate, M4 model,
    deflection law, simulation set-up, and rubric.
  * MathPrimer-Part2.pdf, pp. 16–18, gives rotation about +z.
"""

import numpy as np
from scipy.optimize import least_squares

from geometry import rot_z, transform_point
from inverse_kinematics import forward_kinematics
from mri_to_robot_transform import M_ROBOT, mri_to_robot


NOMINAL_ANGLE_DEG = 45.0
TRUE_DEFLECTION_K = 0.001          # mm^-1, deflection = k d^2
SPIN_PITCH_MM = 5.0                # needle travel per full turn
CALIBRATION_POSES = ((0.0, 0.0), (0.0, 30.0), (0.0, -30.0), (10.0, 0.0))
CALIBRATION_DEPTHS = np.arange(0.0, 60.0 + 1e-9, 0.5)


def needle_basis(angle_deg=NOMINAL_ANGLE_DEG):
    """Unit needle direction n and perpendicular unit vectors u, v (end effector)."""
    a = np.radians(angle_deg)
    n = np.array([0.0, -np.sin(a), np.cos(a)])
    u = np.array([1.0, 0.0, 0.0])
    return n, u, np.cross(n, u)


def travel(depth_mm):
    """Needle travel L along the nominal 45 degree needle for handout depth d."""
    return np.sqrt(2) * np.asarray(depth_mm, dtype=float)


# Simulation

def simulate_observations(poses=CALIBRATION_POSES, depths=CALIBRATION_DEPTHS,
                          k=TRUE_DEFLECTION_K, noise_sd_mm=0.0, phi0=0.3, seed=0):
    """
    Return simulated observations with the robot at home in the scanner
    (F_robot coincides with F_MRI) and M4 following the bent, spinning needle.
    """
    rng = np.random.default_rng(seed)
    _, u, v = needle_basis()
    observations = []
    for translation, rotation in poses:
        R = rot_z(rotation)
        markers = (R @ M_ROBOT.T).T + [0.0, 0.0, translation]
        for depth in depths:
            phi = 2 * np.pi * travel(depth) / SPIN_PITCH_MM + phi0
            bend = k * depth**2 * (np.cos(phi) * u + np.sin(phi) * v)
            tip = forward_kinematics(translation, rotation, depth) + R @ bend
            observations.append({
                "joints": (translation, rotation, float(depth)),
                "markers_mri": markers + rng.normal(0, noise_sd_mm, (3, 3)),
                "tip_mri": tip + rng.normal(0, noise_sd_mm, 3),
            })
    return observations


# Estimation

def _direction(polar, azimuth):
    return np.array([np.sin(polar) * np.cos(azimuth),
                     np.sin(polar) * np.sin(azimuth), np.cos(polar)])


def _perpendicular_basis(n):
    """Unit u' near +x and v' = n x u', both perpendicular to n."""
    x = np.array([1.0, 0.0, 0.0])
    u = x - (x @ n) * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def calibrate_needle(observations):
    """Return a dict with the central needle line, angle, and deflection law."""
    if len(observations) < 10:
        raise ValueError("at least ten observations are needed")

    # 1. M4 in the end-effector frame, using the Task 1 registration.
    poses = sorted({obs["joints"][:2] for obs in observations})
    tips, depth, pose_index = [], [], []
    for obs in observations:
        tips.append(transform_point(mri_to_robot(obs["markers_mri"]), obs["tip_mri"]))
        depth.append(obs["joints"][2])
        pose_index.append(poses.index(obs["joints"][:2]))
    tips, depth, pose_index = np.array(tips), np.array(depth), np.array(pose_index)
    L = travel(depth)

    # 2. Straight-line first guess.
    centroid = tips.mean(axis=0)
    n0 = np.linalg.svd(tips - centroid)[2][0]
    n0 = n0 if n0[2] > 0 else -n0
    angle_line = np.degrees(np.arccos(n0[2]))

    # 3. Helix model: tip = p0 + L n + k d^2 (cos phi u' + sin phi v').
    def model(v):
        p0, n, k, phi0 = v[:3], _direction(v[3], v[4]), v[5], v[6:][pose_index]
        u, w = _perpendicular_basis(n)
        phi = 2 * np.pi * L / SPIN_PITCH_MM + phi0
        return (p0 + np.outer(L, n)
                + (k * depth**2)[:, None] * (np.cos(phi)[:, None] * u
                                             + np.sin(phi)[:, None] * w))

    best = None
    for phase in np.linspace(0, 2 * np.pi, 8, endpoint=False):  # phase is periodic
        v0 = np.concatenate([centroid - (centroid @ n0) * n0,
                             [np.arccos(n0[2]), np.arctan2(n0[1], n0[0])],
                             [0.0005], np.full(len(poses), phase)])
        fit = least_squares(lambda v: (model(v) - tips).ravel(), v0)
        if best is None or fit.cost < best.cost:
            best = fit
    v = best.x.copy()
    if v[5] < 0:
        v[5], v[6:] = -v[5], v[6:] + np.pi
    exit_point, n, k = v[:3], _direction(v[3], v[4]), v[5]

    # 4. Signed deflection along the known spin direction, then a free power law.
    u, w = _perpendicular_basis(n)
    offset = tips - exit_point
    perpendicular = offset - np.outer(offset @ n, n)
    phi = 2 * np.pi * L / SPIN_PITCH_MM + v[6:][pose_index]
    deflection = np.sum(perpendicular * (np.cos(phi)[:, None] * u
                                         + np.sin(phi)[:, None] * w), axis=1)

    turn = np.floor(L / SPIN_PITCH_MM)
    per_turn = np.array([(depth[turn == j].mean(), deflection[turn == j].mean())
                         for j in np.unique(turn)])
    # Fit c d^p on a linear scale. A log-log fit would let the tiny,
    # noise-dominated deflections at shallow depth pull p away from 2.
    power = least_squares(lambda c_p: c_p[0] * per_turn[:, 0]**c_p[1] - per_turn[:, 1],
                          [k, 2.0], bounds=([0, 0.1], [np.inf, 5]))
    power_c, power_p = power.x
    return {
        "angle_deg": float(np.degrees(np.arccos(n[2]))),
        "angle_line_fit_deg": float(angle_line),
        "direction": n,
        "exit_point_mm": exit_point,
        "deflection_k": float(k),
        "power_p": float(power_p),
        "power_c": float(power_c),
        "depth_mm": depth,
        "deflection_mm": deflection,
        "per_turn": per_turn,
        "tips_robot": tips,
        "pose_index": pose_index,
    }


if __name__ == "__main__":
    # Regenerate the Task 5 results table and figure: python needle_calibration.py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {
        "noise-free": calibrate_needle(simulate_observations()),
        "sigma 0.25 mm": calibrate_needle(simulate_observations(noise_sd_mm=0.25)),
        "sigma 0.5 mm": calibrate_needle(simulate_observations(noise_sd_mm=0.5)),
        "one-turn steps": calibrate_needle(simulate_observations(
            depths=np.arange(0, 60 + 1e-9, SPIN_PITCH_MM / np.sqrt(2)))),
    }
    print(f"Ground truth: angle {NOMINAL_ANGLE_DEG} deg, deflection "
          f"{TRUE_DEFLECTION_K} d^2 (2.500 mm at d = 50 mm)\n")
    print(f"{'run':16} {'line fit':>9} {'helix fit':>10} {'k':>10} {'p':>6} {'at 50 mm':>9}")
    for name, r in runs.items():
        print(f"{name:16} {r['angle_line_fit_deg']:9.3f} {r['angle_deg']:10.3f} "
              f"{r['deflection_k']:10.6f} {r['power_p']:6.3f} "
              f"{r['deflection_k'] * 50**2:9.3f}")

    print("\nPer pose, sigma 0.5 mm:")
    for i, pose in enumerate(CALIBRATION_POSES):
        r = calibrate_needle(simulate_observations(poses=[pose], noise_sd_mm=0.5, seed=i + 1))
        print(f"  t = {pose[0]:4.0f} mm, theta = {pose[1]:4.0f} deg: "
              f"angle {r['angle_deg']:.3f} deg, k {r['deflection_k']:.6f}")

    r = runs["sigma 0.5 mm"]
    print("\nDeflection per needle turn, sigma 0.5 mm:")
    print(f"  {'depth':>6} {'truth':>7} {'measured':>9} {'model':>7}")
    for d, measured in r["per_turn"]:
        print(f"  {d:6.1f} {TRUE_DEFLECTION_K * d**2:7.3f} {measured:9.3f} "
              f"{r['deflection_k'] * d**2:7.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    clean = runs["noise-free"]
    u, w = _perpendicular_basis(clean["direction"])
    first = clean["pose_index"] == 0
    offset = clean["tips_robot"][first] - clean["exit_point_mm"]
    perp = offset - np.outer(offset @ clean["direction"], clean["direction"])
    ax = axes[0]
    ax.plot(perp @ u, perp @ w, color="0.8", lw=0.8)
    dots = ax.scatter(perp @ u, perp @ w, c=clean["depth_mm"][first], s=12)
    angle = np.linspace(0, 2 * np.pi, 100)
    ax.plot(2.5 * np.cos(angle), 2.5 * np.sin(angle), "r:", label="2.5 mm threshold")
    ax.plot(0, 0, "k+", ms=12, label="central needle line")
    fig.colorbar(dots, ax=ax, label="depth d (mm)")
    ax.set_aspect("equal")
    ax.set_xlabel("u' (mm)")
    ax.set_ylabel("v' (mm)")
    ax.set_title("Tip seen along the central line (noise-free)")
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[1]
    d = np.linspace(0, 60, 200)
    ax.plot(r["depth_mm"], r["deflection_mm"], ".", ms=2, color="0.7",
            label="per sample, sigma 0.5 mm")
    ax.plot(r["per_turn"][:, 0], r["per_turn"][:, 1], "o", label="per turn, sigma 0.5 mm")
    ax.plot(clean["depth_mm"], clean["deflection_mm"], "x", ms=3, label="noise-free")
    ax.plot(d, TRUE_DEFLECTION_K * d**2, "k", lw=2, label="truth 0.001 d^2")
    ax.plot(d, r["deflection_k"] * d**2, "r--",
            label=f"estimate {r['deflection_k']:.5f} d^2")
    ax.axhline(2.5, color="0.5", ls=":")
    ax.axvline(50, color="0.5", ls=":")
    ax.set_xlabel("depth d (mm)")
    ax.set_ylabel("lateral deflection (mm)")
    ax.set_title("Deflection versus depth")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[2]
    names = list(runs)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [runs[n]["angle_line_fit_deg"] for n in names], 0.4,
           color="0.75", label="straight-line fit")
    ax.bar(x + 0.2, [runs[n]["angle_deg"] for n in names], 0.4,
           color="tab:green", label="helix fit")
    for i, name in enumerate(names):
        for dx, key in ((-0.2, "angle_line_fit_deg"), (0.2, "angle_deg")):
            ax.text(i + dx, runs[name][key] + 0.1, f"{runs[name][key]:.2f}",
                    ha="center", fontsize=7)
    ax.axhline(NOMINAL_ANGLE_DEG, color="k", ls="--", label="truth 45 deg")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(40, 50)
    ax.set_ylabel("estimated angle (deg)")
    ax.set_title("Central needle angle")
    ax.legend(fontsize=7)
    plt.tight_layout()
    import os
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/needle_calibration.png", dpi=110)
    print("\nsaved figures/needle_calibration.png")
