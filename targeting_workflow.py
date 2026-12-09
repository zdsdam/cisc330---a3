"""
targeting_workflow.py — Task 8, ideal phantom targeting demonstration.

Inputs: lesion centers in the fixed MRI/home frame, in mm.
Outputs: joint settings, predicted MRI markers, tip residuals, CSV and PNG.
The prostate center z and displayed shaft length are illustrative choices.
No MRI acquisitions or measured marker observations are simulated here.
PDF reference: HW-Robot-Nav.pdf, pp. 5–6 (phantom workflow).
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from geometry import make_F, invert_F, rot_z, transform_point
from inverse_kinematics import inverse_kinematics, forward_kinematics
from mri_to_robot_transform import M_ROBOT, mri_to_robot
from needle_calibration import travel, SPIN_PITCH_MM
from workspace import SHAFT_RADIUS_MM, PROSTATE_RADIUS_MM, PROSTATE_OFFSET_MM, workspace_limits
from maximum_targeting_error import MAX_TRE_MM

TARGETS = {'T1': (-10, -50, 55), 'T2': (10, -60, 55), 'T3': (10, -55, 40)}
PROSTATE_CENTER = np.array([0., -PROSTATE_OFFSET_MM, 55.])
SHAFT_Z = (-120., 15.)  # illustrative display extent, not a specified length


def configuration(name, target=None):
    """Calculate an absolute pose from home and verify it using ideal markers."""
    t, theta, d = (0., 0., 0.) if target is None else inverse_kinematics(target)
    G = make_F(rot_z(theta), [0., 0., t])
    markers = np.array([transform_point(G, m) for m in M_ROBOT])
    tip = forward_kinematics(t, theta, d)
    entry = forward_kinematics(t, theta, 0.)
    F = mri_to_robot(markers)
    np.testing.assert_allclose(F, invert_F(G), atol=1e-9, rtol=0)
    np.testing.assert_allclose(transform_point(F, tip), [0., -d, d], atol=1e-9, rtol=0)
    if target is not None:
        assert np.linalg.norm(np.asarray(target)-PROSTATE_CENTER) <= PROSTATE_RADIUS_MM
        for value, key in zip((t, theta, d), ('translation_mm', 'rotation_deg', 'depth_mm')):
            lo, hi = workspace_limits(PROSTATE_CENTER[2])[key]
            assert lo <= value <= hi
    L = float(travel(d))
    residual = None if target is None else float(np.linalg.norm(tip - target))
    if residual is not None:
        assert residual <= 1e-9
    return dict(name=name, target=target, translation_mm=t, rotation_deg=theta,
                depth_mm=d, needle_travel_mm=L, needle_turns=L/SPIN_PITCH_MM,
                markers=markers, tip=tip, entry=entry, residual_mm=residual)


def save_results(poses, path):
    """One row per target; marker coordinates are in fixed MRI coordinates."""
    rows = []
    for p in poses:
        if p['target'] is None:
            continue
        row = {'target': p['name']}
        for key in ('translation_mm', 'rotation_deg', 'depth_mm', 'needle_travel_mm', 'needle_turns', 'residual_mm'):
            row[key] = p[key]
        for label, point in [('target', p['target']), ('tip', p['tip'])] + [(f'M{i+1}', m) for i,m in enumerate(p['markers'])]:
            row.update({f'{label}_{axis}_mm': float(v) for axis,v in zip('xyz', point)})
        rows.append(row)
        print(f"\n{p['name']}: t={p['translation_mm']:.6f} mm, theta={p['rotation_deg']:.6f} deg, d={p['depth_mm']:.6f} mm")
        print(f"Travel={p['needle_travel_mm']:.6f} mm; turns={p['needle_turns']:.6f}")
        for i,m in enumerate(p['markers']):
            print(f'M{i+1} MRI (mm): {m}')
        print(f"Tip (mm): {p['tip']}; residual={p['residual_mm']:.3e} mm")
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_configurations(poses, path):
    """Four separate views in the same fixed MRI axes and physical scale."""
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 45), np.linspace(0, np.pi, 25))
    sphere = [PROSTATE_CENTER[i] + PROSTATE_RADIUS_MM * a for i,a in enumerate((np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)))]
    limits = [(-40,40), (-95,25), (-145,95)]
    for j,p in enumerate(poses):
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_axes([0.08, 0.17, 0.84, 0.70], projection='3d')
        ax.plot_surface(*sphere, color='teal', alpha=.12, linewidth=0)
        a,z = np.meshgrid(np.linspace(0,2*np.pi,45), np.linspace(*SHAFT_Z, 12)+p['translation_mm'])
        ax.plot_surface(SHAFT_RADIUS_MM*np.cos(a), SHAFT_RADIUS_MM*np.sin(a), z, color='gray', alpha=.19, linewidth=0)
        ax.plot([0,0],[0,0],[SHAFT_Z[0]+p['translation_mm'],SHAFT_Z[1]+p['translation_mm']], color='gray', linestyle='--', linewidth=1)
        # A radial spoke makes shaft rotation visible even for a circular cylinder.
        spoke = rot_z(p['rotation_deg']) @ np.array([0.,-SHAFT_RADIUS_MM,0.])
        ax.plot([0,spoke[0]],[0,spoke[1]],[p['translation_mm']]*2,color='gray',linewidth=2)
        for i,m in enumerate(p['markers']):
            ax.scatter(*m, color='royalblue', s=28, depthshade=False)
            ax.text(*m, f' M{i+1}', fontsize=11)
        for name,target in TARGETS.items():
            ax.scatter(*target, color='darkorange', marker='x', s=48, depthshade=False)
            ax.text(target[0]+2,target[1]-2,target[2]+2,name,fontsize=11)
        ax.plot(*np.array([p['entry'],p['tip']]).T, color='crimson', linewidth=2.5)
        ax.scatter(*p['tip'], color='crimson', s=22, depthshade=False)
        ax.set(xlim=limits[0],ylim=limits[1],zlim=limits[2],xlabel='MRI x (mm)',ylabel='MRI y (mm)',zlabel='MRI z (mm)')
        ax.set_box_aspect([b-a for a,b in limits])
        ax.view_init(elev=22, azim=-58)
        ax.set_title(f"{p['name']} | t={p['translation_mm']:.2f} mm, θ={p['rotation_deg']:.2f}°, d={p['depth_mm']:.2f} mm", fontsize=13, pad=14)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([0],[0],color='gray',label='Illustrative shaft'),Line2D([0],[0],color='teal',label='Spherical prostate model'),Line2D([0],[0],marker='o',color='royalblue',linestyle='none',label='M1–M3'),Line2D([0],[0],marker='x',color='darkorange',linestyle='none',label='Lesion centers'),Line2D([0],[0],color='crimson',label='Ideal needle / tip')],loc='lower center', bbox_to_anchor=(0.5, 0.025), ncol=2, fontsize=11, frameon=False)
        fig.suptitle('Task 8 — Ideal phantom targeting in fixed MRI coordinates\nIllustrative shaft extent and prostate axial placement; not actual MRI', fontsize=14, y=0.97)
        fig.savefig(Path(path) / f"task8_{p['name']}.png", dpi=200)
        plt.close(fig)


def main(output_dir='.'):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    poses = [configuration('Home')] + [configuration(name, target) for name,target in TARGETS.items()]
    save_results(poses, out/'task8_results.csv')
    plot_configurations(poses, out)
    print(f'\nTask 4 limit: {MAX_TRE_MM:g} mm. All ideal endpoint checks passed.')
    print('Proposed MRI checks: localize M1–M3 after shaft motion and compare with predictions before insertion. After insertion, acquire cross-sectional MRI and compare the observed tip with the lesion center. No real imaging was performed.')


if __name__ == '__main__':
    main()
