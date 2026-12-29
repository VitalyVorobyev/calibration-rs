# ADR 0044: A Calibration Is Checked on a Fresh Snap by the Cameras' Disagreement

## Context

A user holds a finished rig calibration and wants to know, weeks later or after
mounting, whether it still holds. `assess` and `laser_snap` read the calibration's
own views, which cannot show it. The held-out scores compare models on one
capture. What is needed is a number in millimetres from one new image per camera,
at an unknown pose of the target.

## Decision

**What is measured.** With the calibration held, one pose of the target is fitted
to all cameras (six unknowns). Each camera's own pose is compared with it at the
centre of the features that camera sees, along the target's normal and in its
plane (`analysis::check_snap`). A pixel residual alone would not do: it mixes
detector noise with the error and says nothing in the unit the user works in.

**The shared pose holds every camera, and is plain least squares.** Two
alternatives were dropped. Leaving the judged camera out compares it with a pose
extrapolated from the others' part of the target, which adds noise. A robust loss
locks onto the cameras that agree (Cauchy) or needs a scale in pixels (Huber), and
the offsets then no longer grow in proportion to the error. Neither was measured;
the reasons are by construction.

**Bad detections are judged per camera**, against that camera's own pose, where
the extrinsics have no part: farther than 5 σ of that camera's features and 0.1
px, repeated until the set stays. A camera that has moved keeps all its features.

**No new solver.** Both fits are `optimize_rig_extrinsics` on one view with every
camera and extrinsic fixed, so the cover, the blur shifts, stated covariances and
both backends work as in a calibration.

**σ is the noise of the features only.** The features of a camera's own pose are
among those of the shared one, so the variance of the difference is the difference
of the variances (Hausman), both at that camera's noise level. The calibration's
own covariance is not in it: the question is how large the error is, not whether
it is significant.

**Lasers** are measured by the code of `laser_snap` ([ADR
0042](0042-laser-crossings.md)) at the pose found. A crossing near the mirror
direction is reported with its angle, as there. There is no treatment of glare:
such a snap is taken again.

**No verdict, and `assess` is unchanged.** Limits depend on the sensor. The book
gives a procedure and one sensor's limits. A camera that cannot be compared
carries a typed reason, never a zero; a single camera left is one of the reasons,
since its offset would be zero by construction.

## Evidence

*Measured* on five captures of a three-camera sensor, each calibration on the
other four's snaps, in windows of five consecutive snaps:

| | largest of the cameras' medians | largest single value |
|---|---:|---:|
| as calibrated, 20 pairs | 0.004 to 0.026 mm | 0.108 mm |
| one camera turned 0.5 mrad | 0.043 to 0.061 mm | 0.121 mm |
| moved 0.1 mm sideways | 0.050 to 0.073 mm | 0.084 mm |
| moved 0.1 mm along its axis | 0.037 to 0.076 mm | 0.118 mm |

- So the median over snaps is judged, not one snap. An independent prototype with
  another loss and units gave the same offsets within a few µm on most pairs.
- *Measured* with lasers, 180 fresh snaps of a six-camera rig against two
  calibrations of other captures: the same 1858 crossings as independent code,
  their distances equal to 0.15 µm RMS (2 µm at most).
- *Simulated*, 300 noise draws: the stated σ is 0.95 to 1.03 of the scatter.
- *Simulated*: with one camera of six moved, its offset is 0.7 to 1.0 of the
  motion. With two cameras that see the same area from two sides the shared pose
  also triangulates, and a sideways motion of 0.2 mm gave both a height of up to
  0.47 mm. The difference between the two own poses is the motion in both cases.

## Consequences

- An offset says that the cameras disagree, not by itself which one has moved.
- Blind to what the target's pose takes up: an error that moves all cameras alike,
  the hand-eye, and the scale when the target is the one calibrated with.
- The cover is the export's. A target with another cover would need an option,
  which can be added.
