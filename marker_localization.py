"""
marker_localization.py — localize M1, M2, M3 from frequency-encoded MRI readouts.

Inputs (from the assignment)
  readout CSV   250 samples per gradient direction: position_mm and the
                normalized X, Y, Z signals (0–1 scale, two decimals)
  M_ROBOT       marker coordinates in the robot frame (mm), from Task 1

Output
  markers_mri   (3, 3) array, M1, M2, M3 in MRI coordinates (mm), one per row

Why three 1D readouts are enough
  With the x gradient on, frequency encodes x, so the X readout is the sum of
  all marker signal projected onto the x axis. Each marker adds one peak at
  its x coordinate, and likewise for y and z. A 5 mm caplet spans about five
  1 mm samples. Two facts tie the three readouts together:
    * a marker's total signal (the area under its peak) is the same in all
      three readouts, because it is the same Gd volume seen by the same coil,
      even though the coil makes different markers different in strength;
    * the three markers form a rigid triangle with known side lengths
      |M1M2| = 60.0, |M2M3| = 80.6 and |M1M3| = 94.3 mm, all different.

Plan
  1. Peak detection, per axis. Subtract the baseline (median) and estimate
     the noise sigma robustly (1.4826 x median absolute deviation). Smooth
     with a 5-sample matched filter, which keeps marker-wide peaks and
     suppresses one-sample noise spikes. Keep local maxima above 3.5 sigma of
     the smoothed noise, at least 3 mm apart, strongest five at most. For each
     peak record a centroid and an area.
  2. Marker association. A marker is one X peak, one Y peak and one Z peak.
     Try every assignment of peaks to M1, M2, M3 (a peak may be shared,
     which is how overlapping markers are handled) and score it by:
       * shape: the triangle's side lengths against the robot model;
       * signal: solve for each marker's area by least squares so that every
         peak's area equals the sum of the markers assigned to it (an unused
         peak should have area 0), and take the misfit. A marker with less
         area than a real caplet gives (0.15) is rejected as a noise blip.
     Distinct side lengths fix the labels M1, M2, M3. If even the best
     assignment scores poorly, a weak marker was probably missed, so detect
     again at 3.0, 2.5 and 2.0 sigma.
  3. Rigid refinement. The markers are rigidly fixed on the end effector, so
     their positions are R M_ROBOT + t for one rotation R and translation t.
     Starting from the Task 1 registration of M_ROBOT to the peaks, fit R, t,
     one area per marker, a baseline per axis and a common peak width to all
     three readouts at once, by least squares. Each marker is a Gaussian
     peak in X, Y and Z with the same area in all three. Every readout now
     constrains all three markers together, so a peak shared by two or three
     markers is split by the evidence in the other readouts. The runner-up
     associations are fitted too, and the fit that best explains the
     readouts wins.

Ambiguities handled
  * Overlapping peaks (e.g. M1 and M2 both at z = -100 mm at home, or all
    three at x = 0): one detected peak is assigned to several markers in
    step 2, and the rigid fit in step 3 places each of them. Fitting the
    nine coordinates freely instead lets markers swap or drift inside a
    shared peak, by up to 4.5 mm on this data.
  * Weak markers near the noise (non-uniform coil sensitivity): the matched
    filter and the lower retry thresholds find them, and the shared area in
    step 3 uses their strength in the other readouts.
  * Which way a marker sits around the M1-M2 line: the side lengths only put
    M3 on a circle around that line, so a weak M3 can match the wrong peak
    or settle at the wrong turn. Fitting the runner-up associations, and
    starting the rigid fit at -6, 0 and +6 degrees about the line, lets the
    readouts decide.
  * Noise spikes: one sample wide, so the filter suppresses them; any that
    survive go unused in step 2, which costs only their small area.

Edge cases
  * An axis with no detected peak raises ValueError.
  * A mirror-image triangle has the same side lengths, but with three
    points it is the same triangle rotated, so the labels are still unique.

PDF references
  * HW-Robot-Nav.pdf, pp. 2 and 4–5, gives the marker model, MRI field of
    view, readout format and the four test cases.
  * MathPrimer-Part2.pdf, pp. 16–18, gives the axial rotations used to
    predict the marker positions.
  * MRI-Basics.pdf, pp. 14–17, explains frequency encoding.
"""

import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from geometry import register
from mri_to_robot_transform import M_ROBOT


AXES = "XYZ"
MARKER_DIAMETER_MM = 5.0
DETECTION_SIGMAS = 3.5
DETECTION_LEVELS = (3.5, 3.0, 2.5, 2.0)   # tried in order if a marker is missed
GOOD_SCORE = 25.0      # association score below which the peaks fit the robot
CANDIDATE_MARGIN = 10.0  # also fit runner-up associations scoring this close
MIN_MARKER_AREA = 0.15   # a real marker peak; noise blips are smaller
MAX_PEAKS_PER_AXIS = 5   # 3 markers plus room for stray noise peaks
SWING_STARTS_DEG = (0.0, -6.0, 6.0)   # starting turns about the M1-M2 line
MIN_PEAK_SEPARATION_MM = 3.0
SHAPE_SD_MM = 2.0      # expected error in a side length, for scoring
AREA_SD = 0.15         # expected error in a peak area, for scoring

SIDES = np.array([[np.linalg.norm(M_ROBOT[i] - M_ROBOT[j]) for j in range(3)]
                  for i in range(3)])


def read_readout(path):
    """Return positions (n,) and signals (3, n) for X, Y, Z from a readout CSV."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    return data["position_mm"], np.vstack([data[a] for a in AXES])


# 1. Peak detection

def detect_peaks(position, signal, sigmas=DETECTION_SIGMAS):
    """
    Return a list of peaks (centroid_mm, area) in one readout.
    Area is the baseline-subtracted signal summed over the peak (1 mm samples).
    """
    baseline = np.median(signal)
    noise = 1.4826 * np.median(np.abs(signal - baseline))
    s = signal - baseline

    half = int(MARKER_DIAMETER_MM // 2)
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    smooth = np.convolve(s, kernel, mode="same")
    threshold = sigmas * noise / np.sqrt(len(kernel))

    candidates = [i for i in range(1, len(s) - 1)
                  if smooth[i] > threshold
                  and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]]
    candidates.sort(key=lambda i: -smooth[i])
    kept = []
    for i in candidates:
        if all(abs(position[i] - position[j]) >= MIN_PEAK_SEPARATION_MM for j in kept):
            kept.append(i)

    kept = kept[:MAX_PEAKS_PER_AXIS]     # strongest first; noise adds weak ones
    peaks = []
    for i in sorted(kept):
        window = slice(max(i - half - 1, 0), i + half + 2)
        w = np.clip(s[window], 0, None)
        peaks.append((float(np.sum(position[window] * w) / np.sum(w)), float(np.sum(w))))
    return peaks


# 2. Association

def _area_misfit(assignment, peaks):
    """Least-squares marker areas for this assignment, and the area residual."""
    rows, target = [], []
    for a in range(3):
        for p, (_, area) in enumerate(peaks[a]):
            rows.append([1.0 if assignment[m][a] == p else 0.0 for m in range(3)])
            target.append(area)
    A, b = np.array(rows), np.array(target)
    areas = np.linalg.lstsq(A, b, rcond=None)[0]
    return areas, A @ areas - b


def associate(peaks, keep=3):
    """
    Rank assignments of X, Y and Z peaks to M1, M2, M3.
    Returns up to `keep` candidates (assignment, marker_areas, score), best
    first, within CANDIDATE_MARGIN of the best score; assignment[m][a] is the
    index of marker m's peak in axis a.
    """
    if any(len(p) == 0 for p in peaks):
        raise ValueError("every axis needs at least one detected peak")
    triples = list(itertools.product(*(range(len(p)) for p in peaks)))
    points = np.array([[peaks[a][t[a]][0] for a in range(3)] for t in triples])
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)

    # Shape score for every (M1, M2, M3) choice at once.
    # shape[i, j, k] scores M1 = triple i, M2 = triple j, M3 = triple k.
    shape = ((dist[:, :, None] - SIDES[0, 1]) ** 2      # |M1 M2|
             + (dist[None, :, :] - SIDES[1, 2]) ** 2    # |M2 M3|
             + (dist[:, None, :] - SIDES[0, 2]) ** 2    # |M1 M3|
             ) / SHAPE_SD_MM**2
    order = np.argsort(shape, axis=None)[:200]

    ranked = []
    for flat in order:
        i, j, k = np.unravel_index(flat, shape.shape)
        chosen = [triples[i], triples[j], triples[k]]
        areas, residual = _area_misfit(chosen, peaks)
        if np.any(areas < MIN_MARKER_AREA):
            continue
        ranked.append((chosen, areas, float(shape[i, j, k] + np.sum(residual**2) / AREA_SD**2)))
    ranked.sort(key=lambda c: c[2])
    # Only candidates nearly as good as the best are worth a full fit.
    return [c for c in ranked[:keep] if c[2] <= ranked[0][2] + CANDIDATE_MARGIN] if ranked else []


# 3. Joint refinement

def _model(params, position):
    """Predicted X, Y, Z readouts for 3 markers: Gaussian peaks of shared width."""
    points, areas = params[:9].reshape(3, 3), params[9:12]
    baselines, width = params[12:15], params[15]
    out = np.empty((3, len(position)))
    for a in range(3):
        g = np.exp(-0.5 * ((position[None, :] - points[:, a, None]) / width) ** 2)
        out[a] = baselines[a] + (areas[:, None] * g).sum(axis=0) / (width * np.sqrt(2 * np.pi))
    return out


def _pose_points(v):
    """Marker positions for pose parameters v[:6] = rotation vector (rad), translation."""
    return Rotation.from_rotvec(v[:3]).apply(M_ROBOT) + v[3:6]


def _rigid_fit(position, signals, start, areas):
    """
    Least-squares fit of pose, areas, baselines and width to all readouts.
    A weak M3 can swing around the M1-M2 line with little change in the
    readouts, so the fit starts from several turns about that line and keeps
    the best.
    """
    F0 = register(M_ROBOT, start)       # Task 1 frame method, as a starting pose
    axis = (start[1] - start[0]) / np.linalg.norm(start[1] - start[0])

    def model(v):
        return _model(np.concatenate([_pose_points(v).ravel(), v[6:]]), position)

    lower = np.concatenate([[-np.inf] * 6, [0, 0, 0], [-1, -1, -1], [0.5]])
    upper = np.concatenate([[np.inf] * 6, [np.inf] * 3, [1, 1, 1], [5.0]])
    best = None
    for turn_deg in SWING_STARTS_DEG:
        swing = Rotation.from_rotvec(np.radians(turn_deg) * axis)
        rot = swing * Rotation.from_matrix(F0[:3, :3])
        shift = swing.apply(F0[:3, 3] - start[0]) + start[0]
        x0 = np.concatenate([rot.as_rotvec(), shift, areas,
                             np.median(signals, axis=1), [1.5]])
        fit = least_squares(lambda v: (model(v) - signals).ravel(), x0,
                            bounds=(lower, upper))
        if best is None or fit.cost < best.cost:
            best = fit
    return best, model(best.x)


def localize_markers(position, signals):
    """
    Return a dict with 'markers_mri' (3, 3), M1–M3 in MRI coordinates (mm),
    plus the detected peaks, the association and the fitted areas.
    """
    # Detect, then associate; if nothing fits the robot's triangle, a weak
    # marker was probably missed, so lower the threshold and try again.
    for sigmas in DETECTION_LEVELS:
        peaks = [detect_peaks(position, signals[a], sigmas) for a in range(3)]
        if all(peaks):
            candidates = associate(peaks)
            if candidates and candidates[0][2] < GOOD_SCORE:
                break

    # Fit every plausible association; keep the one that explains the readouts.
    best = None
    for assignment, areas, score in candidates:
        start = np.array([[peaks[a][assignment[m][a]][0] for a in range(3)]
                          for m in range(3)])
        fit, model = _rigid_fit(position, signals, start, areas)
        if best is None or fit.cost < best[0].cost:
            best = (fit, model, assignment, score, start)
    fit, model, assignment, score, start = best

    return {
        "markers_mri": _pose_points(fit.x),
        "areas": fit.x[6:9],
        "width_mm": float(fit.x[12]),
        "peaks": peaks,
        "detection_sigmas": sigmas,
        "assignment": assignment,
        "association_score": float(score),
        "start_mri": start,
        "rms_signal": float(np.sqrt(np.mean((model - signals) ** 2))),
        "model": model,
    }


def localize_file(path):
    position, signals = read_readout(path)
    result = localize_markers(position, signals)
    result["position"], result["signals"] = position, signals
    return result


def simulate_readout(markers_mri, areas=(2.0, 1.0, 0.5), width_mm=1.3,
                     baseline=0.05, noise_sd=0.0, seed=0):
    """
    Synthetic X, Y, Z readouts for known marker positions, on the scanner's
    250 samples at 1 mm spacing, normalized to a common 0–1 scale and
    rounded to two decimals like the real data.
    """
    position = np.arange(-124.5, 125.0, 1.0)
    params = np.concatenate([np.asarray(markers_mri, float).ravel(), areas,
                             [baseline] * 3, [width_mm]])
    signals = _model(params, position)
    signals += np.random.default_rng(seed).normal(0, noise_sd, signals.shape)
    # Like the scanner files: one common 0–1 scale, so the largest sample is 1.
    signals = np.clip(signals, 0, None) / signals.max()
    return position, np.round(signals, 2)


# Ground truth for the four cases

def rot_x(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# Rotations about the fixed scanner axes, applied in order: the second one
# multiplies on the left. File names follow the provided data; the handout
# lists Cases 3 and 4 in the opposite order.
CASES = {
    "Case-1-ideal_home.csv": ("ideal home", np.eye(3)),
    "Case-2-rx30.csv": ("+30 deg about x", rot_x(30)),
    "Case-3-rx30_ry30.csv": ("+30 deg about x, then +30 deg about y", rot_y(30) @ rot_x(30)),
    "Case-4-rx30_rz15.csv": ("+30 deg about x, then +15 deg about z", rot_z(15) @ rot_x(30)),
}


def predicted_markers(rotation):
    """M1–M3 in MRI after rotating the robot about the scanner origin."""
    return (rotation @ M_ROBOT.T).T


if __name__ == "__main__":
    # Regenerate the Task 6 results table and figure: python marker_localization.py
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(16, 13), sharex=True)
    for row, (name, (label, R)) in enumerate(CASES.items()):
        r = localize_file(os.path.join("data", name))
        truth = predicted_markers(R)
        error = np.linalg.norm(r["markers_mri"] - truth, axis=1)
        print(f"\n{name}: {label}")
        print(f"  {'':4}{'predicted (mm)':>26}{'localized (mm)':>28}{'error':>8}")
        for m in range(3):
            print(f"  M{m + 1}  {np.array2string(truth[m], precision=2, floatmode='fixed'):>26}"
                  f"  {np.array2string(r['markers_mri'][m], precision=2, floatmode='fixed'):>26}"
                  f"{error[m]:8.2f}")
        for a in range(3):
            ax = axes[row, a]
            ax.plot(r["position"], r["signals"][a], color="0.6", lw=0.8, label="readout")
            ax.plot(r["position"], r["model"][a], "k", lw=1, label="fitted model")
            for m, color in enumerate(("tab:blue", "tab:orange", "tab:green")):
                ax.axvline(truth[m, a], color=color, ls=":", lw=1)
                ax.plot(r["markers_mri"][m, a], r["signals"][a].max() * 1.05, "v",
                        color=color, label=f"M{m + 1} (dotted: predicted)")
            ax.set_title(f"{name.split('-')[0]}-{name.split('-')[1]} {AXES[a]} readout",
                         fontsize=9)
            if row == 3:
                ax.set_xlabel("position (mm)")
            if a == 0:
                ax.set_ylabel("signal")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/marker_localization.png", dpi=100)
    print("\nsaved figures/marker_localization.png")
