# Developer documentation

What the project is building next, why it is built the way it is, and how
to release it. User documentation lives elsewhere: the book (`book/`), the
READMEs and the CHANGELOG. The book is the one user guide.

| Path | Holds |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | the goal, users and targets, the phases and their gates, the landscape, what is out of scope |
| [`backlog.md`](backlog.md) | every open and parked task, and nothing else |
| [`adrs/`](adrs/README.md) | the binding design decisions and their reasons |
| [`notes/`](notes/README.md) | proof packs: the math, identifiability and evidence for each algorithm family |
| [`RELEASE-RUNBOOK.md`](RELEASE-RUNBOOK.md) | how to cut a release |
| [`performance-page.md`](performance-page.md) | how the site's Performance page is measured and its snapshot regenerated |
| [`../apps/studio/DEVELOPING.md`](../apps/studio/DEVELOPING.md) | the Calibration Studio developer guide: layout, back end, server security rules, tests |
| [`changelog/`](changelog/) | release notes older than the active `CHANGELOG.md` window, one file per release, verbatim |

Working rules (code layering, quality gates, conventions, the backlog
workflow) are in `AGENTS.md`. These documents state the current design;
history lives in git and the CHANGELOG.
