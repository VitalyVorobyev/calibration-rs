# ADR 0043: A Bent Sheet May Carry a Shape

## Context

[ADR 0041](0041-bent-laser-sheet.md) gives a laser's sheet one number beyond its
plane. *Measured* on seven captures of two six-laser units, on views left out of
the fit: after plane and bend a function of the position along each line is left
that repeats from view to view, 40 to 55 µm RMS of height, up to 90 µm. The study
ruled out the target and its cover.

What draws it cannot be told from these data. The shape of the sheet and an error
of the line's row that depends only on the image column (lens, extraction) fit
them equally well. So this is a correction of a camera and its laser together,
valid with the camera and the extraction it was fitted with, and everything the
user reads says so.

## Decision

**Model.** An addition to the bend's right side, with `q` as there:

    n·p + d = κ (|q| − g·q) + |q| Σ_{k=3..6} c_k P_k(t),    t = φ / h

`φ` is the angle of `q` in the plane from the fan's middle `m`, `h` half the fan's
angle, `P_k` the Legendre polynomials. Orders 0 to 2 over the angle are the plane
and the bend. `|c_k| < 0.01` rad.

**Orders 3 to 6.** *Measured*, held-out height RMS of one capture: bend 95 µm,
up to order 4 89, up to 6 84; more orders gain at most 4 µm over all captures.
The number is fixed: a choice per camera would be one more thing to tune on data.

**Gauge.** `m` (a unit vector in the plane) and `h` are constants of the solve and
exported. A vector and not an angle, because an angle needs a zero direction in a
plane that has none, and a vector turns with the plane in `transform_by`. The
plane moves in the solve; projecting `m` into the final plane leaves every `φ`
as it was, and the coefficients take the bend's factor `1/(1 + κe)`.

**Held beyond the fan.** Lines say nothing of the sheet there. *Measured*, fits
cut at 10 to 13° and used beyond: the polynomials left to run were 1.1 to 2.3 mm
off from 12 to 15° on; held at the fan's end they were as good as the bend.

**The hold is rounded** over 95 to 105 % of `h`: `|t| = 1 − (1.05 − |φ|/h)²/0.2`.
A plain clamp has a kink where a line ends. *Measured*, synthetic, a single
camera estimated with its laser: points cross the kink from step to step, and 3
of 60 solves stopped short of the minimum and lost their covariance, on both
backends and at any iteration limit. With a rounding of 2, 5 or 10 % none of 60
did. The table below is the same with either.

**The fan** runs from the third line start to the third-last line end, not to
the outermost points: where one line is alone its own errors, correlated along it,
become the shape. *Simulated* on a flat sheet with one long line among 20, the
shape's points were 1.56 times as wrong as the bend's with the outermost ends,
1.08 with the third.

A few isolated points of a line can put the third end where hardly a line is. An
end whose eighth of the fan fewer than three lines cross moves in to the lines
before it. (Found on real data: without this rule one fit of 42 was refused for
three points 5° beyond the body of their line.)

**`LaserShape` is a part of `LaserBend`**, an optional field left out of the JSON
when absent. No schema version changes, and with the option off every export is
byte for byte what it was (*measured*, plane and bend, on the captures). A code
path that cannot use a bend refuses the shape too; a device seed built from several
units drops it by name (`omitted`), because two shapes over two fans have no median; a
comparison of runs states the RMS angle between two shapes over the reference's
fan, not differences of coefficients.

**Residual.** One more term of the offset that carries the bend, and one 4-D block
beside the bend's.

**Opt-in**: `optimize.estimate_shape`, default `false`, an error without
`estimate_bend`.

**Undetermined is an error** (`Error::ShapeUndetermined`), after the bend's own
guard and with each line as one measurement as uncertain as its scatter:

1. at least 3 lines cross each of 8 equal parts of the fan;
2. three σ of every coefficient stay below the largest admissible one, 0.01 rad.

*Simulated*, flat sheet, errors correlated along the line, RMS error of the
shape's points over the bend's:

| Lines | Ratio | |
|---|---:|---|
| 2 to 20 spanning the fan, fans 16 to 60° wide | 1.0–1.03 | errors of offset, slope and short waves |
| 4 to 15, three or more spanning it | 1.05–1.2 | errors with waves of the shape's own orders |
| 4 to 15, at most two spanning it | 1.05–1.4 | the same |
| 3 to 10, a gap of up to a quarter of the fan that at most two lines cross | 1.04–1.14 | rule 1 sees a gap for certain from there on |
| 2 to 4, cut in halves or thirds | singular or up to 1.3 | refused by rule 1 |

So the guard lets through a shape that gains nothing, at up to 1.4 times the
bend's error: it excludes the undetermined, not the useless. Only views left out
tell whether the shape helps. Rule 2 hardly ever fires alone: 3 σ is 0.1 to
0.3 mrad at 0.1 px. A narrow fan is refused by the bend's guard first.

## Evidence

- *Measured*, through the library, seven captures of two units (20 views each,
  five folds, one fifth of the views left out of each fit), RMS over 114 to 120
  lines per capture, points within 20° of the mirror direction left out:

  | | Plane | Bend | Shape | Shape's plane and bend alone |
  |---|---:|---:|---:|---:|
  | Height, µm | 136–164 | 95–120 | 85–108 | 94–116 |
  | Crossing of two lines, µm | 87–194 | 60–74 | 44–57 | 62–75 |

  The gain over the bend is 9 to 12 µm of height and 14 to 17 µm at the crossings,
  in every capture. A separate fitting code gives the same numbers within 2 µm.
  The heights leave out points over 0.7 mm off the display under both the bend
  and the shape (0.04–0.43 % of them, glare the line finder let through); with
  every point they are 98–143 µm and 89–133 µm, and the gain is the same.
  The last column is what an older reader measures.
- *Measured*: all 42 fits (all views and five folds of seven captures) pass the
  guard, after the rule on isolated points above.
- *Measured*: between two captures of one unit the shapes differ by 5 to 21 µrad
  RMS over the fan, their own size is 65 to 69. Between the units they
  differ by 89: a shape does not carry over.
- *Measured*: the laser stage of six cameras and 20 views takes 1.5 to 1.7 s
  with the shape, 1.0 to 1.2 s with the bend, 0.6 to 0.7 s with planes.
- *Measured*, synthetic light made without the library's sheet: recovered to
  50 nm on both backends, both residuals and three scatter surfaces; on a sheet
  without a shape no gain on held-out light, coefficients 0 within σ.
- **σ.** *Measured*: from view to view the coefficients scatter 3 to 5 times as much as
  white pixel noise explains. The covariance's `view_scatter`, a factor of 55 to 91
  in variance on these captures, covers most of that: two captures of one unit
  differ by 0.1 to 0.6 of their stated σ. It is one factor for all parameters, so
  it does not fit each: *measured*, synthetic lines with smooth errors of their
  own (300 calibrations, 10 views), scatter over stated σ is 0.91 to 1.33 with it and
  1.7 to 2.5 without. No second covariance is introduced. Below six views there
  is no view scatter and the σ is too small; an error common to all views is in
  no σ. With independent pixel noise the ratio is 0.89 to 1.02 for the
  coefficients and 0.93 to 1.02 for the depth of a measured point.
- A camera estimated with its laser: the fan is that of the lines at the camera
  the solve starts from. *Measured* on exact synthetic data, this leaves 0.1 px in
  the principal point (its σ is 0.27 px at 0.1 px of noise) and 1.1 µm in the
  sheet; a second solve from the result cuts it tenfold. Not worth a second solve.
- *Hypothesis*: part of the shape is the sheet's own. The same line on a flat matte
  plate at several depths, or on a wall, seen by a second camera, decides it.

## Alternatives

- **A free row error per image column.** Fits these data as well, and belongs to one
  image size. It moves the points of a surface at another depth differently; no
  data here tell which is right.
- **Splines, or more orders.** No gain on views left out beyond a few micrometres.
- **Extrapolate with the slope of the fan's end.** Orders 3 to 6 have slopes of 6 to 21
  there: the noise of the end, magnified.
- **A free polynomial in place of the bend.** The bend alone is what a narrow or
  sparse fan determines, and what an older reader knows.
- **A list beside the planes in the export.** As in ADR 0041: silently wrong for whoever
  reads only the planes.

## Consequences

- A result with a shape belongs to its cameras. Nothing in the export can check
  that; the book says it where the option is described.
- An older version reads the plane and the bend, and rejects a config with the option
  on (unknown field `estimate_shape`).
- One camera without enough lines refuses the shape for the whole rig, as with the
  bend (backlog).
- The joint workflow and the problem builder refuse it with the bend (backlog).
