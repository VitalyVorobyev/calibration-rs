//! The library's bundle adjustment timed against Ceres Solver's.
//!
//! Both solve the same problems from the same start: the library through its
//! solve functions with their default settings, Ceres through
//! `tools/compare/ceres/ceres_ba.cpp`, which [`run`] builds with CMake. The
//! residuals, the free parameters and the start are the same, which the
//! recorded costs show; the damping schedules and the stopping rules are each
//! solver's own.
//!
//! A time runs from the observations in memory to the solution, so it
//! includes setting up the problem on both sides, and no covariance. Ceres
//! has a choice of linear solvers: its direct ones are tried on every problem
//! (those for dense Jacobians while one fits), and the fastest is compared.

mod problem;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::stats::median;
use crate::suite::Suite;
use crate::suite::pages::{MachineMeta, machine_meta};
use problem::{BundleAdjustment, Case, cases};

/// Ceres' direct linear solvers for a sparse Jacobian.
const SPARSE_SOLVERS: [&str; 3] = ["DENSE_SCHUR", "SPARSE_SCHUR", "SPARSE_NORMAL_CHOLESKY"];
/// Those that store the whole Jacobian, zeros included.
const DENSE_SOLVERS: [&str; 2] = ["DENSE_NORMAL_CHOLESKY", "DENSE_QR"];
/// The largest Jacobian, in entries, the dense solvers are tried on.
const DENSE_ENTRIES: usize = 20_000_000;
/// The solver that iterates to working precision: the reference minimum.
const REFERENCE_SOLVER: &str = "DENSE_SCHUR";
/// Interleaved rounds: each times both libraries once per thread count.
const ROUNDS: usize = 5;
/// What one round spends on a problem, a library and a thread count.
const ROUND_MS: f64 = 150.0;
/// Solves in one round at most.
const MAX_PER_ROUND: usize = 40;

/// The measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    /// Where and when it was measured.
    pub machine: MachineMeta,
    /// The Ceres version.
    pub ceres: String,
    /// The compiler of the Ceres program.
    pub compiler: String,
    /// The problems, in table order.
    pub problems: Vec<ProblemRecord>,
}

/// One problem solved by both libraries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemRecord {
    /// The suite entry, or `synthetic`.
    pub id: String,
    /// What is adjusted.
    pub description: String,
    /// Views.
    pub views: usize,
    /// Observed corners, two residuals each.
    pub corners: usize,
    /// Free parameters.
    pub parameters: usize,
    /// That both solved the same problem.
    pub agreement: Agreement,
    /// The times, by thread count.
    pub timings: Vec<ThreadTimings>,
}

/// One value of each library.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Pair {
    /// calibration-rs's.
    pub ours: f64,
    /// Ceres'.
    pub ceres: f64,
}

/// The costs of both libraries (`½ Σ r²`, px²) and the distance between
/// their solutions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agreement {
    /// The cost at the start.
    pub initial_cost: Pair,
    /// The cost each stops at.
    pub final_cost: Pair,
    /// The cost at the minimum, from Ceres run to working precision.
    pub minimum_cost: f64,
    /// How far from the minimum each stops, in standard deviations: the
    /// Mahalanobis distance over all parameters, from the excess of the cost.
    pub distance_sigma: Pair,
    /// The largest difference of a camera parameter between the two
    /// solutions, in units of its standard deviation.
    pub largest_camera_difference_sigma: f64,
}

/// Both libraries at one thread count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadTimings {
    /// Threads each may use.
    pub threads: usize,
    /// calibration-rs.
    pub ours: Timing,
    /// Ceres with its fastest linear solver here.
    pub ceres: Timing,
    /// That linear solver.
    pub linear_solver: String,
    /// The part of Ceres' median spent building the problem.
    pub ceres_build_ms: f64,
    /// Every linear solver tried, fastest first.
    pub tried: Vec<LinearSolverTrial>,
}

/// The time of a solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timing {
    /// Median, milliseconds.
    pub median_ms: f64,
    /// The quartiles.
    pub quartiles_ms: [f64; 2],
    /// Timed solves.
    pub solves: usize,
    /// Evaluations of the Jacobian in a solve, one per iteration.
    pub linearizations: usize,
}

/// A linear solver of Ceres on the problem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearSolverTrial {
    /// Its name.
    pub linear_solver: String,
    /// Median, milliseconds, of the few solves that chose the fastest.
    pub median_ms: f64,
}

/// A line of the Ceres program's output.
#[derive(Debug, Deserialize)]
struct CeresRun {
    ceres: String,
    compiler: String,
    solver: String,
    initial_cost: f64,
    final_cost: f64,
    linearizations: usize,
    termination: String,
    cameras: Vec<f64>,
    build_ms: Vec<f64>,
    solve_ms: Vec<f64>,
}

impl CeresRun {
    /// The times to build and solve, without the first solve's: a process
    /// starts with cold caches.
    fn times(&self) -> Vec<f64> {
        (self.build_ms.iter().zip(&self.solve_ms).skip(1))
            .map(|(build, solve)| build + solve)
            .collect()
    }
}

/// The Ceres program.
struct Ceres {
    program: PathBuf,
    problem: PathBuf,
}

impl Ceres {
    /// Configure and build `tools/compare/ceres` under `build`.
    fn build(source: &Path, build: &Path) -> Result<Self> {
        let cmake = |args: &[&std::ffi::OsStr]| -> Result<()> {
            let status = (Command::new("cmake").args(args).status()).context("run cmake")?;
            ensure!(status.success(), "cmake {args:?} failed");
            Ok(())
        };
        let (source, dir) = (source.as_os_str(), build.as_os_str());
        cmake(&["-S".as_ref(), source, "-B".as_ref(), dir])?;
        cmake(&[
            "--build".as_ref(),
            dir,
            "--config".as_ref(),
            "Release".as_ref(),
        ])?;
        let name = format!("ceres_ba{}", std::env::consts::EXE_SUFFIX);
        // A generator with several configurations adds a directory for each.
        let program = [build.join(&name), build.join("Release").join(&name)]
            .into_iter()
            .find(|p| p.is_file())
            .context("CMake built no ceres_ba")?;
        Ok(Self {
            program,
            problem: build.join("problem.txt"),
        })
    }

    /// Solve the problem file `solves` times, and once before that.
    fn solve(
        &self,
        threads: usize,
        solves: usize,
        tolerance: &str,
        linear_solvers: &[&str],
    ) -> Result<Vec<CeresRun>> {
        let out = Command::new(&self.program)
            .arg(&self.problem)
            .args([threads.to_string(), (solves + 1).to_string()])
            .arg(tolerance)
            .args(linear_solvers)
            .output()?;
        ensure!(
            out.status.success(),
            "ceres_ba failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)?
            .lines()
            .map(|line| {
                let run: CeresRun = serde_json::from_str(line).with_context(|| line.to_string())?;
                ensure!(run.termination == "CONVERGENCE", "{}: {line}", run.solver);
                Ok(run)
            })
            .collect()
    }
}

/// Build the Ceres program of `source` under `build` and time both libraries
/// on every problem, on one thread and on all cores.
///
/// # Errors
///
/// Fails when the program does not build, or a solve does not converge.
pub fn run(suite: &Suite, source: &Path, build: &Path) -> Result<Comparison> {
    let machine = machine_meta();
    std::fs::create_dir_all(build)?;
    let ceres = Ceres::build(source, build)?;
    let mut version = None;
    let mut problems = Vec::new();
    for case in cases(suite)? {
        println!("{}: {}", case.id, case.description);
        std::fs::write(&ceres.problem, case.problem.to_text()?)?;
        let reference = ceres.solve(1, 0, "tight", &[REFERENCE_SOLVER])?.remove(0);
        check_same_problem(&case.problem, &reference).with_context(|| case.id.to_string())?;
        problems.push(
            measure(&case, &ceres, &reference, &[1, machine.cores])
                .with_context(|| case.id.to_string())?,
        );
        version = Some((reference.ceres, reference.compiler));
    }
    let (ceres, compiler) = version.context("no problem")?;
    Ok(Comparison {
        machine,
        ceres,
        compiler,
        problems,
    })
}

/// That both libraries see the same costs at the start and at the minimum,
/// where Ceres is run to working precision and the library as it stops.
fn check_same_problem(problem: &BundleAdjustment, reference: &CeresRun) -> Result<()> {
    let initial = problem.initial_cost()?;
    ensure!(
        (reference.initial_cost / initial - 1.0).abs() < 1e-12,
        "the initial costs differ: {initial} and {}",
        reference.initial_cost
    );
    let ours = problem.solve(false)?.report.final_cost;
    let distance = distance_sigma(problem, ours, reference.final_cost);
    ensure!(
        distance < 0.05,
        "the minima are {distance} standard deviations apart"
    );
    Ok(())
}

/// The distance in standard deviations between two solutions near the
/// minimum, from their costs: at the minimum `σ² = 2F / (m − n)`, and near it
/// `2 (F(x) − F) = σ² d²`.
fn distance_sigma(problem: &BundleAdjustment, cost: f64, minimum: f64) -> f64 {
    let dof = 2 * problem.num_corners() - problem.num_parameters();
    ((cost / minimum - 1.0).abs() * dof as f64).sqrt()
}

/// One library's solves at one thread count.
#[derive(Default)]
struct Samples {
    ms: Vec<f64>,
    linearizations: usize,
}

impl Samples {
    fn timing(mut self) -> Timing {
        let median_ms = median(&mut self.ms).expect("every round times a solve");
        // Sorted by now.
        let at = |q: f64| self.ms[((self.ms.len() - 1) as f64 * q).round() as usize];
        Timing {
            median_ms,
            quartiles_ms: [at(0.25), at(0.75)],
            solves: self.ms.len(),
            linearizations: self.linearizations,
        }
    }
}

/// Solves that fill a round.
fn per_round(ms: f64) -> usize {
    ((ROUND_MS / ms).ceil() as usize).clamp(1, MAX_PER_ROUND)
}

fn measure(
    case: &Case,
    ceres: &Ceres,
    reference: &CeresRun,
    thread_counts: &[usize],
) -> Result<ProblemRecord> {
    let problem = &case.problem;
    let mut linear_solvers = SPARSE_SOLVERS.to_vec();
    if 2 * problem.num_corners() * problem.num_parameters() <= DENSE_ENTRIES {
        linear_solvers.extend(DENSE_SOLVERS);
    }

    // One thread count of the interleaved rounds.
    struct Cell {
        threads: usize,
        pool: rayon::ThreadPool,
        tried: Vec<LinearSolverTrial>,
        per_round: [usize; 2],
        ours: Samples,
        ceres: Samples,
        build_ms: Vec<f64>,
    }
    let mut cells = Vec::new();
    for &threads in thread_counts {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        pool.install(|| problem.solve(false))?;
        let ours_ms = pool.install(|| problem.solve(false))?.time.as_secs_f64() * 1e3;
        let mut tried = Vec::new();
        for run in ceres.solve(threads, 3, "default", &linear_solvers)? {
            tried.push(LinearSolverTrial {
                median_ms: median(&mut run.times()).context("no solve")?,
                linear_solver: run.solver,
            });
        }
        tried.sort_by(|a, b| a.median_ms.total_cmp(&b.median_ms));
        cells.push(Cell {
            threads,
            pool,
            per_round: [per_round(ours_ms), per_round(tried[0].median_ms)],
            tried,
            ours: Samples::default(),
            ceres: Samples::default(),
            build_ms: Vec::new(),
        });
    }

    for _ in 0..ROUNDS {
        for cell in &mut cells {
            // As for Ceres, the first solve of a round is not timed.
            cell.pool.install(|| problem.solve(false))?;
            for _ in 0..cell.per_round[0] {
                let solved = cell.pool.install(|| problem.solve(false))?;
                cell.ours.ms.push(solved.time.as_secs_f64() * 1e3);
                cell.ours.linearizations = solved.report.num_iters;
            }
            let fastest = [&*cell.tried[0].linear_solver];
            let run =
                (ceres.solve(cell.threads, cell.per_round[1], "default", &fastest)?).remove(0);
            cell.ceres.ms.extend(run.times());
            cell.ceres.linearizations = run.linearizations;
            cell.build_ms.extend(&run.build_ms[1..]);
        }
    }

    let ours = problem.solve(true)?;
    let fastest = [&*cells[0].tried[0].linear_solver];
    let theirs = ceres.solve(1, 0, "default", &fastest)?.remove(0);
    let record = ProblemRecord {
        id: case.id.to_string(),
        description: case.description.to_string(),
        views: problem.num_views(),
        corners: problem.num_corners(),
        parameters: problem.num_parameters(),
        agreement: agreement(problem, &ours, &theirs, reference)?,
        timings: cells
            .into_iter()
            .map(|mut cell| {
                Ok(ThreadTimings {
                    threads: cell.threads,
                    ours: cell.ours.timing(),
                    ceres: cell.ceres.timing(),
                    linear_solver: cell.tried[0].linear_solver.clone(),
                    ceres_build_ms: median(&mut cell.build_ms).context("no solve")?,
                    tried: cell.tried,
                })
            })
            .collect::<Result<_>>()?,
    };
    for t in &record.timings {
        println!(
            "  {:>2} threads: calibration-rs {:.2} ms ({} linearizations), Ceres {:.2} ms ({}, {})",
            t.threads,
            t.ours.median_ms,
            t.ours.linearizations,
            t.ceres.median_ms,
            t.ceres.linearizations,
            t.linear_solver
        );
    }
    println!("  {:?}", record.agreement);
    Ok(record)
}

fn agreement(
    problem: &BundleAdjustment,
    ours: &problem::Solved,
    theirs: &CeresRun,
    reference: &CeresRun,
) -> Result<Agreement> {
    let ours_final = ours.report.final_cost;
    let minimum = reference.final_cost.min(ours_final).min(theirs.final_cost);
    let distance = |cost| distance_sigma(problem, cost, minimum);
    Ok(Agreement {
        initial_cost: Pair {
            ours: problem.initial_cost()?,
            ceres: theirs.initial_cost,
        },
        final_cost: Pair {
            ours: ours_final,
            ceres: theirs.final_cost,
        },
        minimum_cost: minimum,
        distance_sigma: Pair {
            ours: distance(ours_final),
            ceres: distance(theirs.final_cost),
        },
        largest_camera_difference_sigma: ours.largest_camera_difference_sigma(&theirs.cameras)?,
    })
}

/// The marks around a document's copy of the table.
const TABLE_MARKS: [&str; 2] = ["<!-- ceres table -->\n", "<!-- end of ceres table -->"];

impl Comparison {
    /// The median times as a Markdown table.
    pub fn table(&self) -> String {
        use std::fmt::Write as _;
        let ms = |v: f64| match v {
            v if v < 100.0 => format!("{v:.1} ms"),
            v => format!("{v:.0} ms"),
        };
        let all = self.machine.cores;
        let mut out = format!(
            "| Bundle adjustment | Corners | Parameters | Ceres,<br>1 thread | \
             vision-calibration,<br>1 thread | Ceres,<br>{all} threads | \
             vision-calibration,<br>{all} threads |\n|---|--:|--:|--:|--:|--:|--:|\n"
        );
        for p in &self.problems {
            let _ = write!(
                out,
                "| {} | {} | {} |",
                p.description, p.corners, p.parameters
            );
            for t in &p.timings {
                let _ = write!(
                    out,
                    " {} | {} |",
                    ms(t.ceres.median_ms),
                    ms(t.ours.median_ms)
                );
            }
            out.push('\n');
        }
        out
    }

    /// `text` with the table between its marks replaced by this one.
    ///
    /// # Errors
    ///
    /// Fails when the marks around the table are missing.
    pub fn replace_table(&self, text: &str) -> Result<String> {
        let (before, rest) = (text.split_once(TABLE_MARKS[0])).context("no table mark")?;
        let (_, after) = (rest.split_once(TABLE_MARKS[1])).context("no end mark")?;
        let table = self.table();
        Ok([before, TABLE_MARKS[0], &table, TABLE_MARKS[1], after].concat())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_replaces_the_one_between_the_marks() {
        let timing = |ms: f64| {
            let samples = Samples {
                ms: vec![2.0 * ms, ms, 0.5 * ms],
                linearizations: 7,
            };
            samples.timing()
        };
        let pair = Pair {
            ours: 1.0,
            ceres: 1.0,
        };
        let comparison = Comparison {
            machine: machine_meta(),
            ceres: "2.2.0".into(),
            compiler: "a compiler".into(),
            problems: vec![ProblemRecord {
                id: "stereo_left".into(),
                description: "One camera".into(),
                views: 20,
                corners: 1540,
                parameters: 128,
                agreement: Agreement {
                    initial_cost: pair,
                    final_cost: pair,
                    minimum_cost: 1.0,
                    distance_sigma: pair,
                    largest_camera_difference_sigma: 0.0,
                },
                timings: vec![ThreadTimings {
                    threads: 1,
                    ours: timing(12.34),
                    ceres: timing(123.4),
                    linear_solver: "DENSE_SCHUR".into(),
                    ceres_build_ms: 1.0,
                    tried: Vec::new(),
                }],
            }],
        };
        let marked = |table: &str| {
            let [start, end] = TABLE_MARKS;
            format!("before\n{start}{table}{end}\nafter\n")
        };
        let text = comparison.replace_table(&marked("old\n")).unwrap();
        assert_eq!(text, marked(&comparison.table()));
        let row = "| One camera | 1540 | 128 | 123 ms | 12.3 ms |\n";
        assert!(text.contains(row), "{text}");
        assert!(comparison.replace_table("no marks").is_err());
    }
}
