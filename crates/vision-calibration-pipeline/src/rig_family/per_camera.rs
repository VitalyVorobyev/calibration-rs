//! The per-camera solves of a rig, in parallel, with the outcome of a loop
//! over the cameras.

use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError, channel};
use std::time::Duration;

use crate::Error;
use vision_calibration_core::{Progress, RunControl};
use vision_calibration_optim::BackendSolveOptions;

/// What a camera's solve tells the calling thread.
enum Message<T> {
    Progress(Progress),
    Done(Result<T, Error>),
}

/// `solve(cam_idx, options)` for each camera, on the current rayon pool; each
/// call gets `backend_opts` with a control of its own.
///
/// Everything a caller can see is what a loop over the cameras gives: the
/// results in camera order, the first failing camera's error, and on the
/// calling thread the reports of the first camera, then of the second, up to
/// the camera that fails or the report the token is cancelled at. The
/// reports of a camera reach the observer as they come once the cameras
/// before it are done, and are held back until then.
///
/// It is that loop on a pool of one thread (a WebAssembly build has no
/// other), and for a solver that prints, whose lines would interleave.
///
/// # Errors
///
/// The error of the first camera that fails; [`Error::Cancelled`] when the
/// token is cancelled before that.
pub(super) fn solve_cameras<T: Send + 'static>(
    num_cameras: usize,
    backend_opts: &BackendSolveOptions,
    solve: impl Fn(usize, BackendSolveOptions) -> Result<T, Error> + Sync,
) -> Result<Vec<T>, Error> {
    let control = &backend_opts.control;
    if num_cameras < 2 || rayon::current_num_threads() < 2 || backend_opts.verbosity > 0 {
        return (0..num_cameras)
            .map(|cam_idx| {
                control.check()?;
                solve(cam_idx, backend_opts.clone())
            })
            .collect();
    }

    let solve = &solve;
    rayon::in_place_scope_fifo(|scope| {
        let cameras: Vec<Receiver<Message<T>>> = (0..num_cameras)
            .map(|cam_idx| {
                let (sender, receiver) = channel();
                scope.spawn_fifo(move |_| {
                    let reports = sender.clone();
                    let mut camera_control = RunControl::new().with_observer(move |progress| {
                        // The receiver is gone once an earlier camera failed.
                        let _ = reports.send(Message::Progress(progress));
                    });
                    if let Some(token) = control.cancel_token() {
                        camera_control = camera_control.with_cancel(token.clone());
                    }
                    let result = solve(
                        cam_idx,
                        BackendSolveOptions {
                            control: camera_control,
                            ..backend_opts.clone()
                        },
                    );
                    let _ = sender.send(Message::Done(result));
                });
                receiver
            })
            .collect();

        cameras
            .into_iter()
            .enumerate()
            .map(|(cam_idx, messages)| {
                loop {
                    let message = receive(&messages);
                    // The observer may cancel at a report of a solve that has
                    // run on: nothing after that report is seen.
                    control.check()?;
                    match message {
                        Some(Message::Progress(progress)) => control.report(progress),
                        Some(Message::Done(result)) => return result,
                        // The solve panicked, and the scope panics with it.
                        None => {
                            return Err(Error::numerical(format!(
                                "the solve of camera {cam_idx} did not finish"
                            )));
                        }
                    }
                }
            })
            .collect()
    })
}

/// The next message, `None` when the sender is gone. A thread of the pool
/// works on the pool's jobs while it waits: the message may come from one
/// that only this thread is free to run.
fn receive<T>(messages: &Receiver<T>) -> Option<T> {
    loop {
        match messages.try_recv() {
            Ok(message) => return Some(message),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) => {}
        }
        match rayon::yield_now() {
            None => return messages.recv().ok(),
            Some(rayon::Yield::Executed) => {}
            Some(rayon::Yield::Idle) => match messages.recv_timeout(Duration::from_millis(1)) {
                Ok(message) => return Some(message),
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) => {}
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, ThreadId};
    use vision_calibration_core::CancelToken;

    const CAMERAS: usize = 5;
    const REPORTS: usize = 4;

    /// The reports seen, as (camera, iteration), and the threads they came on.
    type Seen = Arc<Mutex<Vec<(usize, usize, ThreadId)>>>;

    /// The call's result, and the reports without their threads.
    type Outcome = (Result<Vec<usize>, String>, Vec<(usize, usize)>);

    /// Solves of `CAMERAS` cameras on a pool of `threads`, the earlier
    /// cameras the slower: each reports [`REPORTS`] times, then returns its
    /// index, or fails when `failing` names it. The observer cancels at the
    /// report `cancel_at`.
    fn run(
        threads: usize,
        inside: bool,
        failing: &[usize],
        cancel_at: Option<(usize, usize)>,
    ) -> Outcome {
        let seen = Seen::default();
        let log = Arc::clone(&seen);
        let token = CancelToken::new();
        let trigger = token.clone();
        let control = RunControl::new()
            .with_cancel(token)
            .with_observer(move |progress| {
                let Progress::Iteration {
                    iter, max_iters, ..
                } = progress
                else {
                    panic!("only iterations are reported")
                };
                // `max_iters` carries the camera.
                log.lock()
                    .unwrap()
                    .push((max_iters, iter, thread::current().id()));
                if cancel_at == Some((max_iters, iter)) {
                    trigger.cancel();
                }
            });
        let opts = BackendSolveOptions {
            control,
            ..Default::default()
        };
        let solve = |cam: usize, opts: BackendSolveOptions| {
            for iter in 0..REPORTS {
                opts.control.check()?;
                thread::sleep(Duration::from_millis((CAMERAS - cam) as u64));
                opts.control.report(Progress::iteration(iter, cam, 0.0));
            }
            opts.control.check()?;
            if failing.contains(&cam) {
                return Err(Error::numerical(format!("camera {cam} failed")));
            }
            Ok(cam)
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (result, caller) = if inside {
            pool.install(|| (solve_cameras(CAMERAS, &opts, solve), thread::current().id()))
        } else {
            (solve_cameras(CAMERAS, &opts, solve), thread::current().id())
        };
        let seen = seen.lock().unwrap().clone();
        assert!(
            seen.iter().all(|&(_, _, thread)| thread == caller),
            "a report on another thread"
        );
        (
            result.map_err(|e| e.to_string()),
            seen.into_iter().map(|(cam, iter, _)| (cam, iter)).collect(),
        )
    }

    /// The results, the error, the reports and the thread they come on are
    /// the ones of a loop: with every camera solved, with two failing (the
    /// later one first), and with the observer cancelling at a report of a
    /// camera whose solve may have ended by then.
    #[test]
    fn the_outcome_is_the_one_of_a_loop() {
        let in_order: Vec<(usize, usize)> = (0..CAMERAS)
            .flat_map(|cam| (0..REPORTS).map(move |iter| (cam, iter)))
            .collect();
        for (threads, inside) in [(1, true), (2, true), (8, true), (0, false)] {
            let context = format!("{threads} threads, inside the pool: {inside}");

            let (result, seen) = run(threads, inside, &[], None);
            assert_eq!(result, Ok((0..CAMERAS).collect()), "{context}");
            assert_eq!(seen, in_order, "{context}");

            let (result, seen) = run(threads, inside, &[1, 3], None);
            let error = result.expect_err("two cameras fail");
            assert!(error.contains("camera 1 failed"), "{context}: {error}");
            assert_eq!(seen, in_order[..2 * REPORTS], "{context}");

            for (cam, iter) in [(0, 0), (2, 1), (CAMERAS - 1, REPORTS - 1)] {
                let (result, seen) = run(threads, inside, &[], Some((cam, iter)));
                assert_eq!(result, Err(Error::Cancelled.to_string()), "{context}");
                assert_eq!(seen, in_order[..=cam * REPORTS + iter], "{context}");
            }
        }
    }

    #[test]
    fn a_cancelled_control_solves_nothing() {
        let token = CancelToken::new();
        token.cancel();
        let opts = BackendSolveOptions {
            control: RunControl::new().with_cancel(token),
            ..Default::default()
        };
        let result = solve_cameras(3, &opts, |cam, opts| {
            opts.control.check()?;
            Ok(cam)
        });
        assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    }
}
