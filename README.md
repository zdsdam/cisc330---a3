# CISC/CMPE 330 Assignment 3

Tasks 1–6 model registration, targeting, needle calibration and marker
localization for the MRI-guided robot in the assignment. Lengths are in millimetres and joint angles are in degrees.

## Run the verification

From the repository root, use Python 3.11 or newer to set up a virtual
environment and run the full suite.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
~~~

Each passing test shows `ok`. The full suite should end with `Ran 21 tests`
and `OK`. The tests print expected and computed values, use an absolute
comparison tolerance of $10^{-9}$, and exit nonzero on failure.

To check tasks individually, run any of these commands in the same environment.

~~~sh
python -m unittest -v test_robot.RegistrationTests   # Task 1
python -m unittest -v test_robot.WorkspaceTests      # Task 2
python -m unittest -v test_robot.KinematicsTests     # Task 3
python -m unittest -v test_robot.TargetingErrorTests # Task 4
python -m unittest -v test_needle_calibration         # Task 5
python -m unittest -v test_marker_localization        # Task 6
~~~

To regenerate the Task 5 and Task 6 result tables and figures in `figures/`:

~~~sh
python needle_calibration.py
python marker_localization.py
~~~

## 1. MRI-to-robot transform (13 points)

The MRI frame uses the scanner's fixed right-handed $x,y,z$ axes. The robot
frame is right-handed with its origin at the center of the shaft shown in the
handout. Its $+z$ axis is along the shaft, the home needle lies in the $yz$
plane toward $-y$ and $+z$, and $+x$ completes the right-handed frame. The
following markers are fixed in this shaft-centered frame and must be supplied
in the same order in MRI.

| Marker | $x$ (mm) | $y$ (mm) | $z$ (mm) |
| --- | ---: | ---: | ---: |
| M1 | 0 | −60 | −100 |
| M2 | 0 | 0 | −100 |
| M3 | 0 | −10 | −20 |

In each frame, call the three marker positions $A,B,C$. Build an auxiliary
marker frame with origin $o=(A+B+C)/3$ and right-handed basis

$$
i=\frac{B-A}{\lVert B-A\rVert},\qquad
k=\frac{i\times(C-A)}{\lVert i\times(C-A)\rVert},\qquad
j=k\times i.
$$

The columns $i,j,k$ form the rotation block of a homogeneous matrix, and $o$
is its translation column. This gives $F_{\mathrm{robot}\leftarrow\mathrm{marker}}$
and $F_{\mathrm{MRI}\leftarrow\mathrm{marker}}$ from the same marker geometry
expressed in the two frames. In robot coordinates the marker basis is
$i=(0,1,0)$, $j=(0,0,1)$, $k=(1,0,0)$, with centroid $(0,-70/3,-220/3)$ mm.
The composition uses both marker frames and returns coordinates relative to
the shaft origin.

$$
F_{\mathrm{robot}\leftarrow\mathrm{MRI}} =
F_{\mathrm{robot}\leftarrow\mathrm{marker}}
F_{\mathrm{MRI}\leftarrow\mathrm{marker}}^{-1},\qquad
p_{\mathrm{robot}}=F_{\mathrm{robot}\leftarrow\mathrm{MRI}}p_{\mathrm{MRI}}.
$$

`mri_to_robot(markers_mri)` in [mri_to_robot_transform.py](mri_to_robot_transform.py)
takes a $3\times3$ array with one marker per row and returns this $4\times4$
matrix. Points in the equation are homogeneous column vectors with last
coordinate $1$. The Assignment 2 geometry helpers
compute the bases, rigid inverse, and composition. [A2 geometry.py](https://github.com/simondeveaux06/cisc330---a2/blob/d1aacab33a06d3f179bfbb992c9ad3c198e63626/geometry.py)

### Hand calculations and verification

The pose in each row maps robot points into MRI, so the expected matrix
implements the inverse rule. The first two cases isolate the translation and
rotation blocks. The third rotates about a different axis and checks the
composition order with a nonzero translation.

| Robot-to-MRI pose and forward rule | Predicted MRI markers M1, M2, M3 (mm) | Expected MRI-to-robot rule on MRI point $(X,Y,Z)$ | Max matrix error | Max marker error (mm) |
| --- | --- | --- | ---: | ---: |
| Add $(10,20,30)$ | $(10,-40,-70)$, $(10,20,-70)$, $(10,10,10)$ | $(X-10,Y-20,Z-30)$ | $7.11\times10^{-15}$ | $7.11\times10^{-15}$ |
| Rotate $+90^\circ$ about $z$ to $(-y,x,z)$ | $(60,0,-100)$, $(0,0,-100)$, $(10,0,-20)$ | $(Y,-X,Z)$ | 0 | 0 |
| Rotate $+90^\circ$ about $x$ to $(x,-z,y)$, then add $(100,-50,200)$ | $(100,50,140)$, $(100,50,200)$, $(100,-30,190)$ | $(X-100,Z-200,50-Y)$ | 0 | 0 |

The test supplies these marker triples and the corresponding numerical $4\times4$
matrices independently of the registration code. It also recovers identity
when the MRI and robot frames coincide.

## 2. Workspace (5 points)

The shaft diameter is 30 mm, so the 10 mm uniform rectal wall puts its outer
surface 25 mm from the shaft axis. Model the largest prostate as a sphere of
radius $R=30$ mm tangent to that surface on the $-y$ side. Its center is
$(0,-D,z_c)$, where $D=15+10+30=55$ mm. The needle angle to $+z$ is
$45^\circ$. The handout leaves $z_c$ unspecified. We use $z_c=55$ mm for the
worked example to center the required translation stroke at zero.

Let $d=\sqrt{x^2+y^2}$ and $t=z-d$, as derived in Task 3.

- **Insertion.** The sphere projects onto a disk of radius $R$ in the $xy$
  plane. The nearest and farthest points to the shaft axis lie on the
  $-y$ ray at $z=z_c$ and give $D-R\le d\le D+R$. Physical travel from
  zero depth is $\sqrt{2}d$ along the $45^\circ$ needle.
- **Rotation.** The disk is bounded in angle by the two rays from the shaft
  axis tangent to it. The right triangle with hypotenuse $D$ and opposite
  side $R$ gives $|\theta|\le\arcsin(R/D)$, measured from $-y$.
- **Translation.** At $u=z-z_c$, the sphere slice is a disk of radius
  $r=\sqrt{R^2-u^2}$, so $D-r\le d\le D+r$. Therefore
  $|t-(z_c-D)|=|u-(d-D)|\le |u|+r\le\sqrt{2}R$. The lower
  limit occurs at $u=-R/\sqrt{2}$ and $d=D+R/\sqrt{2}$. The
  upper limit occurs at $u=R/\sqrt{2}$ and $d=D-R/\sqrt{2}$.

| Joint quantity | Exact required range | Computed at $z_c=55$ mm |
| --- | --- | --- |
| Translation (mm) | $z_c-D\pm\sqrt{2}R$ | −42.426 to +42.426 |
| Rotation (degrees) | $\pm\arcsin(R/D)$ converted to degrees | −33.056 to +33.056 |
| Depth coordinate (mm) | $[D-R,D+R]$ | 25 to 85 |
| Travel along the needle (mm) | $[\sqrt{2}(D-R),\sqrt{2}(D+R)]$ | 35.355 to 120.208 |

Every target in the sphere has nonzero radial distance, so its inverse
kinematics is defined. Each required joint value lies inside the corresponding
range above, and applying those settings reaches the target. Thus the ranges
cover the full sphere. Each joint bound is attained by a sphere boundary
point. The tests check all six witnesses, with joint-limit errors at most
$7.11\times10^{-15}$ on the verification run. The translation stroke is
$2\sqrt{2}R=84.853$ mm for any $z_c$. `workspace_limits(prostate_z_mm)` in
[workspace.py](workspace.py) returns the four ranges as named pairs of minimum
and maximum values.

## 3. Forward and inverse kinematics (18 points)

Joint zero is the nominal home position. Use the fixed home robot frame for
both target input and tip output. Positive translation $t$ is along $+z$,
positive shaft angle $\theta$ follows the right-hand rule about $+z$, and
$d\ge0$ is the depth coordinate in the handout's home-tip formula. At
$45^\circ$, $d$ is both the radial and the axial component of travel from
zero depth.

**Forward.** Rotate the local needle point $(0,-d,d)$ about $+z$ and add the
translation $(0,0,t)$. The three components are

$$
(x,y,z)=(d\sin\theta,-d\cos\theta,t+d).
$$

**Inverse.** The first two coordinates give the radial distance and the
signed bearing from $-y$. Subtract the insertion contribution from the
target's $z$ coordinate to recover translation.

$$
d=\sqrt{x^2+y^2},\qquad \theta=\mathrm{atan2}(x,-y),\qquad t=z-d.
$$

In [inverse_kinematics.py](inverse_kinematics.py),
`forward_kinematics(translation_mm, rotation_deg, depth_mm)` returns a tip
in millimetres. `inverse_kinematics(target_robot_mm)` returns the three
settings in that same order, with the principal angle in degrees. At
$d=0$ the forward result is on the shaft axis. An on-axis inverse target
raises an error because shaft rotation is indeterminate there.

### Hand calculations and verification

Begin at the inserted reference $(t,\theta,d)=(0,0^\circ,50)$, where the
tip is $(0,-50,50)$ mm. Keep $d=50$ mm through all three moves. A $10$ mm
translation adds $10$ to $z$. Rotation by $\pm30^\circ$ contributes
$x=\pm25$ mm and $y=-25\sqrt{3}$ mm by the sine and cosine of $30^\circ$.
The resulting targets are strictly inside the example sphere.

| Stage motion | Target by hand (mm) | Expected and recovered $(t,\theta,d)$ | Inverse max abs. error | FK from expected settings max abs. error (mm) | FK after IK max abs. error (mm) |
| --- | --- | --- | ---: | ---: | ---: |
| Translation only | $(0,-50,60)$ | $(10,0^\circ,50)$ | 0 | 0 | 0 |
| Rotation only | $(25,-25\sqrt{3},50)$ | $(0,+30^\circ,50)$ | $3.55\times10^{-15}$ | $7.11\times10^{-15}$ | 0 |
| Translation and rotation | $(-25,-25\sqrt{3},60)$ | $(10,-30^\circ,50)$ | $3.55\times10^{-15}$ | $7.11\times10^{-15}$ | 0 |

## 4. Maximum targeting error (6 points)

Model the ablation as a sphere of diameter 12 mm centered at the actual
needle tip, and the lesion as a sphere of diameter 6 mm centered at the
intended target. Let $e$ be the distance between the centers. The lesion
point farthest from the needle tip lies on the line through both centers and
is $e+3$ mm away. Full lesion coverage requires

$$
e+3\ \mathrm{mm}\le6\ \mathrm{mm},\qquad
e_{\max}=6-3=3\ \mathrm{mm}.
$$

At equality the lesion just touches the ablation boundary internally.
`MAX_TRE_MM` in [maximum_targeting_error.py](maximum_targeting_error.py)
evaluates to **3.0 mm**, which the test verifies and Task 7 can import as its
targeting-error limit.

## 5. Needle calibration (19 points)

**Motion sequence.** With the robot at home in the scanner, for each pose
$(t,\theta)$ in $(0,0^\circ)$, $(0,+30^\circ)$, $(0,-30^\circ)$ and
$(10,0^\circ)$, retract the needle, then insert it from $d=0$ to $60$ mm in
$0.5$ mm steps, localizing M1–M4 at every step. The needle spins $360^\circ$
per $5$ mm of travel $L=\sqrt2\,d$, so a bent needle's tip circles the ideal
line on a widening helix. A $0.5$ mm depth step is about 7 samples per turn,
enough to see the whole circle. Steps of exactly one turn would freeze the
bend direction and make the tip path look like a straight line at the wrong
angle. Depth $60$ mm passes the $50$ mm / $2.5$ mm faulty-needle threshold.
The extra poses stay inside the Task 2 ranges and check that the trajectory
moves rigidly with the robot.

**Method.** For each observation, register M1–M3 with Task 1 and map M4 into
the end-effector frame. Fit the helix model by least squares:

$$
\text{tip} = p_0 + L\,n + k\,d^2(\cos\varphi\,u + \sin\varphi\,v),\qquad
\varphi = 2\pi L/5 + \varphi_0,
$$

with exit point $p_0$, unit needle direction $n$, deflection coefficient $k$
and one phase $\varphi_0$ per pose. The central angle is $\arccos(n\cdot z)$.
The deflection at each sample is the tip's offset from the central line
projected onto the spin direction. Averaging it over each needle turn and
fitting $c\,d^p$ checks the quadratic law without assuming it.

**Simulation and results.** `simulate_observations` places the robot at home
with $F_{\mathrm{robot}}=F_{\mathrm{MRI}}$, a $45^\circ$ needle and
deflection $0.001\,d^2$. `python needle_calibration.py` prints:

| Run | Straight-line fit angle | Helix fit angle | $k$ | Power $p$ | Deflection at 50 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ground truth | | 45° | 0.001 | 2 | 2.500 mm |
| Noise-free | 45.116° | 45.000° | 0.001000 | 1.998 | 2.500 mm |
| Marker noise σ = 0.25 mm | 45.112° | 44.974° | 0.001014 | 1.954 | 2.536 mm |
| Marker noise σ = 0.5 mm | 45.144° | 44.948° | 0.001031 | 1.905 | 2.578 mm |
| One-turn depth steps | 44.365° | 45.000° | 0.001000 | 1.998 | 2.500 mm |

A plain straight-line fit is biased by the widening helix, while the helix
model recovers $45^\circ$ and $k=0.001$ exactly without noise.
[figures/needle_calibration.png](figures/needle_calibration.png) shows the
tip circling the central line, the measured deflection against
$0.001\,d^2$, and the angle estimates.

## 6. MRI marker localization (19 points)

**Frequency encoding.** With the x gradient on, frequency encodes x, so the X
readout is all marker signal projected onto the x axis. Each 5 mm caplet adds
a peak about five 1 mm samples wide at its x coordinate, and likewise for y
and z. The three readouts are tied together in two ways. A marker's area
under its peak is the same in X, Y and Z, because it is the same Gd volume
seen by the same coil, even though the coil makes markers differ in strength.
And the markers form a rigid triangle with distinct sides
$|M_1M_2|=60.0$, $|M_2M_3|=80.6$ and $|M_1M_3|=94.3$ mm.

**Method** ([marker_localization.py](marker_localization.py)).

1. *Peak detection.* Subtract the median baseline, estimate noise from the
   median absolute deviation, smooth with a 5-sample matched filter that
   suppresses one-sample spikes, and keep maxima above $3.5\sigma$.
2. *Association.* Try every assignment of X, Y and Z peaks to M1, M2, M3,
   allowing markers to share a peak. Score the triangle's side lengths
   against the robot model, and solve for marker areas so each peak's area
   equals the sum of its markers. The distinct sides fix the labels. If no
   assignment fits, a weak marker was missed, so detect again at a lower
   threshold.
3. *Rigid refinement.* Fit markers $= R\,M_{\mathrm{robot}} + t$, with one
   Gaussian peak per marker per axis and a shared area, to all three readouts
   at once. Overlapping peaks are split by the evidence in the other
   readouts. Fitting the nine coordinates freely instead let overlapping
   markers swap or drift by up to 4.5 mm on this data.

**Ground truth.** The robot starts on the MRI frame and is rotated about the
scanner origin, so the markers move to $R\,M_{\mathrm{robot}}$. Rotations
about fixed scanner axes compose on the left, so x then y is
$R_y(30^\circ)R_x(30^\circ)$. The provided file names are used; they list
the Y and Z cases in the opposite order from the handout.

| Case | Predicted M1, M2, M3 (mm) | Localized M1, M2, M3 (mm) | Errors (mm) | Rotation error |
| --- | --- | --- | --- | ---: |
| 1 Ideal home | (0, −60, −100), (0, 0, −100), (0, −10, −20) | (0.79, −60.04, −98.96), (1.62, −0.05, −98.80), (0.74, −10.25, −18.83) | 1.31, 2.01, 1.40 | 0.96° |
| 2 $R_x(30^\circ)$ | (0, −1.96, −116.60), (0, 50.00, −86.60), (0, 1.34, −22.32) | (1.26, −2.33, −115.06), (1.32, 49.74, −85.24), (1.54, 1.30, −20.79) | 2.03, 1.91, 2.17 | 0.26° |
| 3 $R_y(30^\circ)R_x(30^\circ)$ | (−58.30, −1.96, −100.98), (−43.30, 50.00, −75.00), (−11.16, 1.34, −19.33) | (−57.08, −2.31, −99.67), (−41.70, 49.74, −74.09), (−11.29, 1.30, −17.27) | 1.82, 1.86, 2.07 | 1.52° |
| 4 $R_z(15^\circ)R_x(30^\circ)$ | (0.51, −1.89, −116.60), (−12.94, 48.30, −86.60), (−0.35, 1.29, −22.32) | (1.93, −2.15, −115.04), (−11.77, 48.20, −85.43), (0.28, 1.55, −20.79) | 2.13, 1.66, 1.68 | 0.58° |

Every marker is labeled correctly and within 2.2 mm, and Task 1 on the
localized markers recovers each rotation within $1.6^\circ$. The fitted
model matches the readouts to the noise level (RMS 0.03–0.05), yet all four
files share an offset of about $+1.1$ mm in x and $+1.4$ mm in z. That is the
localization uncertainty the handout describes, not a fitting error: on
simulated readouts with known positions the same code is within 0.3 mm
without noise and 1.8 mm with real-data noise and a weak marker. An offset
this size uses half of the 3 mm targeting budget from Task 4, so in practice
it should be calibrated out, for example with Case 1 as a reference.
[figures/marker_localization.png](figures/marker_localization.png) overlays
the fitted model, localized markers and predictions on all twelve readouts.


## Task 7 — Targeting Error Simulation

`targeting_error_simulation.py` estimates the maximum allowable
Gaussian marker-localization error using the existing registration,
geometry, workspace and inverse-kinematics functions.

The MRI and robot home frames are assumed to coincide. Independent
zero-mean Gaussian noise with standard deviation sigma is added to
each coordinate of the three reference markers. Registration is
recomputed for every Monte Carlo trial.

TRE is the Euclidean distance between the estimated and true target
positions. The selected acceptance criterion is:

    95th-percentile Euclidean TRE <= 3 mm

All spatial quantities are expressed in millimetres. Sigma represents
the standard deviation of an individual marker coordinate, not the
magnitude of the complete 3D marker error.

### Simulation settings

| Parameter | Value |
|---|---|
| Prostate centre | (0, -55, 55) mm |
| Prostate radius | 30 mm |
| Workspace search trials | 3,000 |
| Reference search sigma | 1 mm |
| Global resolutions | 10, 5, 2.5 mm |
| Local resolutions | 1, 0.5 mm |
| Sweep trials per sigma | 20,000 |
| Initial sigma | 0 mm |
| Coarse sigma increment | 0.1 mm |
| Boundary refinement tolerance | 0.001 mm |
| Independent validation trials | 50,000 |
| Search seed | 3307 |
| Sweep seed | 3308 |
| Validation seed | 3309 |

### Run Task 7

From the repository root, with the existing Python environment
activated:

```bash
python -m unittest -v test_targeting_error_simulation
python targeting_error_simulation.py
```

The Task 7 test suite contains 14 automated tests. All 14 passed
during execution in the ChatGPT Python environment.

### Estimated best and worst targets

The following numerical estimates were obtained using a reference
sigma of 1 mm.

| Target | x (mm) | y (mm) | z (mm) | P95 TRE (mm) |
|---|---:|---:|---:|---:|
| Best | 1.244 | -45.011 | 26.739 | 5.525 |
| Worst | 1.728 | -66.294 | 82.739 | 8.686 |

The final spatial refinement changed the best and worst P95 TRE
values by approximately 0.0131 mm and 0.0063 mm, respectively.

The corresponding locations shifted by approximately 1.8235 mm
and 0.5088 mm. The TRE estimates are relatively stable, but the
coordinates are numerical approximations rather than exact
global extrema.

### Gaussian noise sweep

| Sigma (mm) | Best P95 TRE (mm) | Worst P95 TRE (mm) |
|---:|---:|---:|
| 0.0 | 0.000 | 0.000 |
| 0.1 | 0.556 | 0.867 |
| 0.2 | 1.111 | 1.736 |
| 0.3 | 1.668 | 2.606 |
| 0.4 | 2.222 | 3.477 |
| 0.5 | 2.776 | 4.342 |
| 0.6 | 3.331 | 5.212 |

### Maximum allowable marker-localization error

The worst target determines the overall estimated tolerance.

| Boundary | Sigma (mm) | Worst P95 TRE (mm) |
|---|---:|---:|
| Passing | 0.34453125 | 2.993552 |
| Failing | 0.34531250 | 3.000337 |

Estimated maximum allowable per-coordinate sigma: approximately
**0.345 mm**.

The numerical bracket width is 0.00078125 mm. This bracket
describes the resolution of the original Monte Carlo sweep,
not a statistical confidence interval.

### Independent validation

| Sigma (mm) | Worst P95 TRE (mm) | Success probability |
|---:|---:|---:|
| 0.344531 | 2.98874 | 95.130% |
| 0.345313 | 2.99550 | 95.060% |
| 0.327305 | 2.83950 | 96.414% |

Both original boundary values passed independent validation.
Their 95% Wilson confidence intervals include 95%, demonstrating
Monte Carlo uncertainty near the acceptance threshold.

A 5% reduction from the estimated passing sigma produced a
success probability of 96.414%, with a 95% Wilson confidence
interval of 96.247% to 96.573% at the evaluated worst target.

This provides stronger statistical support for the reduced
sigma under the assumed simulation model.

The tolerance remains an estimate based on finite spatial
sampling, Gaussian marker noise and ideal robot motion.

### Generated numerical results

- `data/task7_summary.json`
- `data/task7_workspace_search.csv`
- `data/task7_sigma_sweep.csv`
- `data/task7_boundary_refinement.csv`
- `data/task7_validation.csv`

### Figures

#### Targeting error versus marker noise

![Targeting error simulation](figures/targeting_error_simulation.png)

#### Targeting success probability

![Targeting success probability](figures/targeting_success_probability.png)

#### Workspace targeting error

![Workspace targeting error](figures/targeting_error_workspace.png)

#### Spatial convergence

![Spatial convergence](figures/targeting_error_convergence.png)

## Task 8 — Targeting Workflow

`targeting_workflow.py` simulates targeting three lesions with coincident
MRI and robot home frames:

- T1 = (−10, −50, 55) mm
- T2 = (10, −60, 55) mm
- T3 = (10, −55, 40) mm

It reuses the existing inverse and forward kinematics to calculate joint
settings and verify the achieved needle-tip positions. It also predicts
M1–M3 positions in the fixed MRI frame after shaft translation and rotation.

The insertion coordinate d follows Task 3's convention. Physical needle
travel is √2 × d. Needle insertion and spin do not move M1–M3.

### Run

From the repository root, with dependencies installed:

```bash
python -m unittest -v test_targeting_workflow
python targeting_workflow.py
```

### Results

| Target | Translation (mm) | Rotation (°) | Depth d (mm) | Needle travel (mm) |
|---|---:|---:|---:|---:|
| T1 | 4.010 | −11.310 | 50.990 | 72.111 |
| T2 | −5.828 | 9.462 | 60.828 | 86.023 |
| T3 | −15.902 | 10.305 | 55.902 | 79.057 |

All three achieved tip positions match their targets within numerical
precision. Numerical results are recorded in `data/task8_results.csv`.
The Home, T1, T2 and T3 figures are stored in `figures/`.

### MRI verification

In a physical experiment, localize M1–M3 after shaft motion and compare
their observed positions with the predictions before inserting the needle.
After insertion, acquire cross-sectional MRI and compare the observed
needle tip with the target.

The figures demonstrate ideal geometric targeting. No physical phantom
experiment or MRI acquisition was performed. The spherical prostate and
illustrative shaft do not reproduce the phantom's full anatomy.



## Course references

- **HW-Robot-Nav**, pp. 1–5 and 7–8, defines the model, Tasks 1–6, the
  readout data, and the rubric.
- **Math Primer Part 1**, pp. 7, 17, 22, and 42, covers cylindrical coordinates,
  line and sphere geometry, and a frame from three points. **Part 2**,
  pp. 16–23 and 34–37, covers axial rotations and homogeneous frame changes.
  **Part 3**, pp. 2–3 and 19–23, covers transform direction and registration
  error terminology for the later simulation.
- **MRI Robotic Prostate Biopsy**, pp. 9–10 and 17, illustrates the three
  joint motions and marker-based frame composition. **MRI Basics**,
  pp. 14–17, explains the frequency encoding behind the MRI marker observations.
