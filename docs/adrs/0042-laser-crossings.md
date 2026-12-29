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

**The local fit.** On a target a straight line over ±8 mm. On other surfaces a
parabola over ±12 mm: on a cylinder of 50 mm radius the straight fit reads a
false 0.18 mm, the parabola 2 µm (*measured*, exact points). A shorter line
adds the line finder's noise, a longer one averages real error away: over seven
captures the RMS distance at ±1, ±8 and ±24 mm was 88, 65 and 42 µm with a bend
and 200, 173 and 131 µm with planes (*measured*). ±8 mm is a compromise between
the two; no window marks itself out. A line must reach across the crossing on
both sides; otherwise there is no result, never an extrapolated one. The
error bar allows for noise correlated along the line. Taking points as
independent understates it about fivefold.

**Every pair that crosses counts**, found from the points. A ring of six gives
twelve pairs, not six.

**Points on a covered target.** The line is seen through the cover and the
laser is bent at it, so `analysis::laser_snap` places each point at the
pattern plus the height by which the target would have to move for the laser's
entry point to lie on the sheet. `mvg::laser::triangulate_laser` is for bare
surfaces.

**Near the mirror direction a crossing is reported but not judged.** The angle
is between the viewing direction and the laser ray's reflection off the
target. Under a cover, light from the cover's top joins the line there and
moves it toward the camera. The two lines are about a pixel apart, so the
image does not show it. Below 16° such lines read 0.2 to 0.6 mm high; the limit is
20° (`min_mirror_angle_deg`). The laser's apex is needed for the angle, so the
export now records the apexes the configuration states. Without them every
crossing is judged. The sheets' fit keeps those points: with a robust loss
leaving them out changed held-out heights by 1.5 µm at most.

**The verdict** is the median absolute distance of each pair over the views
(3 or more), compared with `laser_crossing_warn_m` and `laser_crossing_fail_m`
of `QualityThresholds`. Both are absent by default and then there is no such
check: a new check that could fail would change verdicts of existing
calibrations. Calibration Studio sets 100 and 200 µm.

## Evidence

*Measured* on seven captures of two units of a six-laser sensor, each view
judged by sheets fitted without it; steps and the mirror effect were derived a
second time by independent code.

| | sheets with a bend | planes |
|---|---|---|
| crossings beyond 20°, RMS | 61 to 77 µm | 88 to 191 µm |
| worst pair's median, beyond 20° | 74 to 130 µm | 190 to 295 µm |

- Crossings nearer than 16° are 13 to 20 % of all and hold 62 to 84 % of the
  squared distance.
- The library itself, on the views the sheets were fitted to: worst pair 72 to
  133 µm with a bend, 200 to 291 µm with planes. With a bend three of the seven
  captures exceed 100 µm, each through the same pair of lasers: one laser's
  line keeps a shape a single bend does not describe.
- *Simulated*: a sheet moved by 13 to 21 µm along its normal reaches the
  warning, by 45 µm the failure.

## Consequences

- **The check is blind to what all pairs share.** All six sheets moved 0.1 mm
  the same way change heights by about 0.45 mm and crossings by 30 µm. It is
  no measure of scale or absolute height; the heights of `laser_snap` against
  the target's pose are, as far as that pose is.
- With 100 and 200 µm, planes fail on six captures and warn on the seventh;
  sheets with a bend pass on four and warn on three. That warning is right: the
  pair it names is off.
- That the light comes from the cover's top follows from the sign, size and
  angle of the error. A matte or uncovered target would prove it.
