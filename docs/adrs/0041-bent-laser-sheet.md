# ADR 0041: A Laser Plane May Carry a Bend

## Context

A line laser's light is modelled as a plane. A line-forming lens whose beam
does not meet it at a right angle projects a circular cone instead: the line
on a flat target is an arc. On one six-laser sensor (*measured*) three of six
sheets leave their plane by about 0.1 mm at the ends of the line, which reads
as twice that in height. One number per laser takes most of it away.

## Decision

**Model.** With the plane `n·p + d = 0`, the laser's apex, its foot `a` on the
plane and `q = p − a`,

    n·p + d = κ (|q| − g·q)

a circular cone with its tip at `a`. `κ` (radians, `LaserBend::bend_rad`) is
estimated; the apex is stated, as for a line on the pattern under a cover.
`κ = 0` is the plane and nothing is singular there. `|κ| < 0.2`.

**Gauge.** `κ g·q` is linear in `q`, so another `g` tilts the plane and leaves
the cone. `g` is a constant of the solve: the least-squares gradient of `|q|`
over the camera's laser points at the initial plane. It is exported, because
it says which plane the bend is given with. This choice, and not the plane
tangent along the fan's middle (`g` a unit vector), for two reasons:

- A reader that knows only `normal` and `distance` (an older version, another
  tool) measures as well as with a plane fit. The tangent plane would be
  worse than today's result. *Measured* on synthetic lines at κ = 20 mrad: the
  two planes lie 1 to 1.5 µm apart, and both leave the sheet by 58 to 59 µm.
- κ and the plane are nearly uncorrelated (largest |ρ| 0.03 on the synthetic
  rig).

After the solve the plane has moved, so `g` has a small component `e` along
the final normal. Dropping it moved the sheet by 0.5 µm; the exact form has
`κ' = κ/(1 + κ e)`, and the sheet then stays (17 nm for the point-to-plane
residual, 0.14 µm for the line distance, at a pixel scatter of 75 µm).

The covariance takes `g` as a constant, while another data set gives another
`g`: two results state their planes with slightly different gradients, and the
normals differ by `κ Δg` for one and the same sheet. Compare sheets, or planes
restated with one `g`. A comparison of the plane coordinates alone shows the
`κ Δg` as a difference (backlog).

**The bend is a part of `LaserPlane`**, an optional field left out of the JSON
when absent, so a flat plane writes what it wrote and no schema version
changes. `LaserPlane::intersect` and `point_distance` follow the sheet;
`triangulate_laser` carries κ's column of the covariance. A code path that
cannot use the bend refuses it (the joint workflow, the problem builder's
`add_plane`) or says that it leaves the plane out (the interchange formats).

**Residual.** Both laser residuals move the plane's distance per pixel for the
cover already. The bend is one more term of that offset, evaluated at the
point where the pixel's model ray meets the target or the cover, and one more
1-D block. Without it the block layout, and so every result, is unchanged.

**Opt-in**: `optimize.estimate_bend`, default `false`, in `rig_laserline_device`
and `laserline_device`. A default needs evidence from a second device and a
major release.

**An undetermined bend is an error, not a plane.** The lines of a narrow fan
do not tell a bend from a tilt. A criterion on the line's ends (the bend's
error there below the pixel noise) cannot decide this: that ratio is the
leverage of the end points, at most 1 whatever the fan. The limit is on κ
itself. Right after the linear stage each camera's points are fitted with a
plane and a bend, **each line counting as one measurement** as uncertain as
its pixels scatter (robust), because errors along a line are correlated. If
three σ of κ exceed the largest admissible bend, 0.2 rad, no value in the
range is excluded, and the solve returns `Error::BendUndetermined`. At 0.3 px
and 8 views (*measured*, synthetic) fans up to 10° wide are refused on the test
rig, 11° in 37 to 89 % of the draws, 12° in 0 to 6 %, 14° never; a second
synthetic scene passed from 10° on. A line taken as 1 px uncertain
regardless of its scatter refused a real camera whose κ repeated to about
1 mrad across captures.

## Evidence

- *Measured*, through the library, on five captures of one sensor with six
  lasers: height error (RMS) on held-out views parallel to the reference,
  113 to 153 µm with
  planes, 54 to 73 µm with bends (means over 60 columns; single pixels 141 to
  189 and 104 to 140 µm). Every camera with a visible arc improves; those
  without one (|κ| of 2 mrad and less) stay within 3 µm. An earlier, separate
  fitting code gave the same gain. In two captures, two of the
  four folds have no fit in either mode (one laser line left for a camera).
- *Measured*: κ of the final fits repeats within about 2 mrad between captures on
  the same target. Between the two targets used it differs by 0.7 to 3 mrad for
  five lasers and by 7 mrad (14 against 21) for the other one, which has few
  lines on one of them. That is more than σ, so read κ as a correction for the
  captured conditions, not as a property of the laser known to σ.
- *Measured*: with the option off, the exports of the five captures are byte for
  byte those of the version before
- *Measured*, synthetic: κ recovered for ±5 and ±20 mrad on both backends, both
  residuals, all three scatter surfaces, straight and tilted sensors; no gain
  and κ = 0 within σ on flat truth. Monte-Carlo scatter over stated σ (300
  calibrations): κ 0.95 to 1.00, plane distance 0.96 to 0.99, depth of a
  measured point along the line 0.94 to 1.00.
- *Measured*: the apex 5 mm off moves the measured points by 1 µm at most at
  κ = 10 mrad.
- **Not separable in these data:** a bias of the line extraction that depends
  only on the image column fits them as well as a bend. *Simulated*, the bend
  corrects such a bias too, as long as it does not depend on the surface.
  *Hypothesis*: the cause is the sheet. A flat matte plate at several depths,
  or the projected line on a wall, decides it.
- σ of κ takes the pixels' errors as independent. In the captures a bootstrap
  over views gave 2 to 4 times the σ of white pixel noise. The view scatter in
  the export covers a part of that; the book says so.

## Alternatives

- **A list of bends beside the planes in the export.** Every consumer that
  reads only the planes would be wrong silently.
- **The cone by its axis and opening angle.** The axis differs from the plane's
  normal by about κ, so a reader of the normal would be wrong by a degree.
- **A polynomial over the fan in place of the bend.** The first analysis found 3 to
  5 numbers per laser little better than one (57 against 61 µm). That was measured
  with an older line finder on five captures, and does not hold: with a better
  finder, orders 3 to 6 on top of the bend lower the height on views left out by
  9 to 12 µm in each of seven captures. They are an option of their own,
  [ADR 0043](0043-laser-sheet-shape.md), on top of the bend and not in its place.
- **A row correction per column in the extractor.** Belongs to one image size
  and one extractor, not to the calibration's geometry.
- **Estimating the apex.** It moves the points by micrometres and is as good
  as unobservable.

## Consequences

- Measuring with `normal` and `distance` alone stays possible and is as wrong as
  the plane fit was.
- An older version reads the export and ignores the bend: it measures with the
  plane. It rejects a config, or a session or run that stores one, with the
  option on (unknown field `estimate_bend`), and reads one with the option off,
  which is not written.
- Outside the part of the fan the lines covered a bend extrapolates worse than a
  plane: its error grows with the square of the angle. *Measured* on flat
  truth (fan 12° wide, 0.3 px, 8 views, 0.2 m from the apex; median): 34 to
  42 µm against 8 to 10 at 14.5° from the middle, 144 to 175 against 16 to 17
  at 29°. The book says so.
- The option covers every camera of a rig: one camera with a narrow fan refuses
  it for all (backlog).
- With the bend a redescending `laser_loss` becomes usable: without it the arc's
  ends count as outliers. It replaces a rule that rejects line sections on a
  wrong surface (backlog CAL-LASER-WRONG-SURFACE, parked).
- The bend may carry a shape, four more numbers over the fan
  ([ADR 0043](0043-laser-sheet-shape.md)).
- The joint workflow and the problem builder are open (backlog).
