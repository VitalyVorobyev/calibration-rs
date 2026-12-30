# ADR 0042: Laser Lines That Cross Check Each Other

## Context

In a rig with several cameras and line lasers, the lines of two lasers cross
on the surface, and two camera-laser pairs measure one point there. How far
apart they put it is the error a user of the rig sees, and nothing in a report
said it. Residuals do not: each laser's sheet is fitted to its own camera's
line.

## Decision

**What is measured.** Near a crossing each line is fitted locally, and the
result is the smallest distance between the two fits, along their common
perpendicular, which is the surface's normal there. It takes 3D points and no
calibration, so one function (`analysis::laser_crossings`) serves the views a
rig was calibrated with and the snap of any object. Two alternatives were
dropped: the distance along the curve in which two sheets meet needs the
sheets and gave the same numbers; the height against the target's pose exists
only where there is a target.

**The local fit.** On a target a straight line over ±8 mm. On other surfaces
a parabola over ±12 mm: on a cylinder of 50 mm radius the straight fit reads
a false 0.18 mm, the parabola 2 µm (*measured*, exact points). A shorter
line adds the line finder's noise, a longer one averages real error away: on
private captures the RMS distance falls steadily as the window grows. ±8 mm
is a compromise between the two; no window marks itself out. A line must
reach across the crossing on both sides; otherwise there is no result, never
an extrapolated one. The error bar allows for noise correlated along the
line. Taking points as independent understates it severalfold.

**Every pair that crosses counts**, found from the points, not only the lasers
that are neighbours.

**Points on a covered target.** The line is seen through the cover and the
laser is bent at it, so `analysis::laser_snap` places each point at the
pattern plus the height by which the target would have to move for the laser's
entry point to lie on the sheet. `mvg::laser::triangulate_laser` is for bare
surfaces.

**Near the mirror direction a crossing is reported but not judged.** The
angle is between the viewing direction and the laser ray's reflection off
the target. Under a cover, light from the cover's top joins the line there
and moves it toward the camera. The two lines are too close for the image to
show it, and the line reads too high. The limit is 20°
(`min_mirror_angle_deg`), chosen on private captures. The laser's apex is
needed for the angle, so the export now records the apexes the configuration
states. Without them every crossing is judged. The sheets' fit keeps those
points: with a robust loss leaving them out hardly changed held-out heights.

**The verdict** is the median absolute distance of each pair over the views
(3 or more), compared with `laser_crossing_warn_m` and `laser_crossing_fail_m`
of `QualityThresholds`. Both are absent by default and then there is no such
check: a new check that could fail would change verdicts of existing
calibrations. Calibration Studio sets 100 and 200 µm.

## Evidence

Private captures, not published; each view was judged by sheets fitted without
it, and the steps and the mirror effect were derived a second time by
independent code.

- Sheets with a bend put the crossings closer together than planes, in every
  capture.
- The crossings near the mirror direction are a small part of all and hold most
  of the squared distance.
- With Calibration Studio's limits planes mostly fail, while sheets with a bend
  pass or warn. A warning names the pair that is off: one laser's line keeps a
  shape that a single bend does not describe.
- Simulated on them, a sheet moved along its normal by much less than the limit
  itself reaches the warning.

## Consequences

- **The check is blind to what all pairs share.** All sheets moved the same
  way change the heights much more than the crossings. It is no measure of
  scale or absolute height; the heights of `laser_snap` against the target's
  pose are, as far as that pose is.
- That the light comes from the cover's top follows from the sign, size and
  angle of the error. A matte or uncovered target would prove it.
