# Architecture Decision Records

An ADR records a decision that shapes the design across modules, had real
alternatives, and whose reasoning the code does not show. Implementation
detail belongs in rustdoc, algorithms and evidence in
[`docs/notes/`](../notes/README.md), rules in `AGENTS.md`, and work in
[`docs/backlog.md`](../backlog.md).

Every ADR listed here is in force except three: 0031 and 0039 are *proposed*
(a design agreed and not yet implemented) and 0030 is *on hold* (a
design whose premise the evidence has not borne out; its status says what
would reopen it). When a decision changes, edit its ADR to state the new
decision; do not append history. Numbers are stable
identifiers and are not reused, so the sequence has gaps.

Shape: **Context** (the forces, briefly), **Decision** (what holds, stated
as rules), **Consequences**, **Alternatives rejected** (each with its
reason). Aim for about 120 lines or fewer. Measurements behind a choice go to
`docs/notes/`; type and function names only where the decision is about
them; layouts, commands and component wiring go to rustdoc or
`apps/studio/DEVELOPING.md`.

## Structure

- [0006 — Layered crate architecture](0006-layered-crate-architecture.md)
- [0007 — Session framework with external step functions](0007-session-framework.md)
- [0024 — One API vocabulary](0024-api-vocabulary.md)
- [0027 — A public optimization extension](0027-public-optimization-extension.md)
- [0028 — Measurements from a calibration](0028-measurements-from-a-calibration.md)
- [0029 — Progress and cancellation](0029-progress-and-cancellation.md)

## Models and numerics

- [0005 — Composable camera model](0005-composable-camera-model.md)
- [0009 — Coordinate and pose conventions](0009-coordinate-and-pose-conventions.md)
- [0008 — Optimization IR and solver backends](0008-optimization-ir-and-backends.md)
- [0013 — Lens and sensor variants are camera slots](0013-sensor-variants.md)
- [0011 — Seeded initialization](0011-seeded-initialization.md)
- [0026 — Parameter uncertainty as a standard result](0026-parameter-uncertainty.md)
- [0030 — A residual field is a camera slot](0030-camera-residual-field.md) (on hold: the studied field is mostly not camera-fixed)
- [0031 — A Scheimpflug tilt is estimated only when the data determine it](0031-tilt-determination.md) (proposed)
- [0032 — Camera models are compared on held-out views](0032-held-out-model-comparison.md)
- [0034 — Diagnostic maps share one sign, one grid, and are derived](0034-diagnostic-maps.md)
- [0035 — Comparing calibrations reports evidence, and a test only where one is valid](0035-comparing-calibrations.md)
- [0036 — A transparent cover over the target is a refraction term of the target observation](0036-target-cover-refraction.md)
- [0037 — A blur-coupled centre shift is a per-camera term of the target observation](0037-blur-coupled-centre-shift.md)
- [0041 — A laser plane may carry a bend](0041-bent-laser-sheet.md)
- [0042 — Laser lines that cross check each other](0042-laser-crossings.md)
- [0043 — A bent sheet may carry a shape](0043-laser-sheet-shape.md)
- [0044 — A calibration is checked on a fresh snap by the cameras' disagreement](0044-snap-check.md)

## Data and tools

- [0012 — The export is the result's wire contract](0012-export-contract.md)
- [0014 — Desktop app](0014-desktop-app.md)
- [0016 — Dataset ingestion](0016-dataset-ingestion.md)
- [0033 — Projects and runs belong to the library](0033-projects-and-runs.md)
- [0038 — Distortion-aware ring detection is a second pass of the run](0038-distortion-aware-ring-detection.md)
- [0039 — Calibrations are exchanged as OpenCV, ROS and Kalibr files](0039-interchange-formats.md)
- [0040 — A WebAssembly build runs both backends, factrs by default](0040-webassembly.md)
