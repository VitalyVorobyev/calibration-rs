use crate::Error;
use crate::backend::covariance::RawLinearization;
use crate::backend::linearizer::Linearizer;
use crate::backend::lm::LinearizationEngine;
use crate::backend::{BackendSolveOptions, DeferredSolution, SolveEngine, solve_on};
use crate::ir::ProblemIR;
use faer::sparse::SparseColMat;
use nalgebra::DVector;
use std::collections::HashMap;

/// tiny-solver backend adapter: tiny-solver's manifolds, dual numbers and
/// conventions (column order, fixed coordinates, Triggs correction) under the
/// shared solver loop, evaluated by [`Linearizer`].
#[derive(Debug, Clone, Copy)]
pub struct TinySolverBackend;

impl TinySolverBackend {
    /// Solve `ir` from `initial`, linearizing at the solution for a
    /// covariance when `linearize` says so.
    pub(super) fn solve_with(
        &self,
        ir: &ProblemIR,
        initial: &HashMap<String, DVector<f64>>,
        opts: &BackendSolveOptions,
        linearize: bool,
    ) -> Result<DeferredSolution, Error> {
        let engine = TinySolverEngine::new(ir, initial)?;
        let x0 = engine.0.values(initial);
        solve_on(ir, &engine, x0, opts, linearize)
    }

    /// The loss-free residual and Jacobian of `ir` at `params`, with each
    /// IR block's columns; `None` when every coordinate is fixed.
    pub(super) fn raw_linearization(
        &self,
        ir: &ProblemIR,
        params: &HashMap<String, DVector<f64>>,
    ) -> Result<Option<RawLinearization>, Error> {
        let engine = TinySolverEngine::new(ir, params)?;
        Ok(engine.0.raw(&engine.0.values(params)))
    }
}

/// [`LinearizationEngine`] over a compiled IR. The state holds each block's
/// value, by index in the IR.
struct TinySolverEngine<'ir>(Linearizer<'ir>);

impl<'ir> TinySolverEngine<'ir> {
    /// Compile `ir`, checked together with its initial values.
    fn new(ir: &'ir ProblemIR, initial: &HashMap<String, DVector<f64>>) -> Result<Self, Error> {
        ir.validate()?;
        ir.check_initial(initial)?;
        Ok(Self(Linearizer::new(ir)?))
    }
}

impl LinearizationEngine for TinySolverEngine<'_> {
    type State = Vec<DVector<f64>>;

    fn free_dim(&self) -> usize {
        self.0.free_dim()
    }

    fn cost(&self, x: &Self::State) -> f64 {
        self.0.cost(x)
    }

    fn linearize(&self, x: &Self::State) -> (faer::Mat<f64>, SparseColMat<usize, f64>) {
        self.0.linearize(x, true)
    }

    fn retract(&self, x: &Self::State, dx: &DVector<f64>) -> Self::State {
        self.0.step(x, dx)
    }

    fn norm(&self, x: &Self::State) -> f64 {
        self.0.norm(x)
    }

    fn on_bounds(&self, x: &Self::State) -> Vec<(usize, bool)> {
        self.0.on_bounds(x)
    }
}

impl SolveEngine for TinySolverEngine<'_> {
    const NAME: &'static str = "tiny-solver";

    fn read_back(&self, ir: &ProblemIR, x: &Self::State) -> HashMap<String, DVector<f64>> {
        ir.params
            .iter()
            .zip(x)
            .map(|(block, value)| (block.name.clone(), value.clone()))
            .collect()
    }

    fn raw_at(&self, _ir: &ProblemIR, x: &Self::State) -> Option<RawLinearization> {
        self.0.raw(x)
    }

    fn raw_linearization(
        ir: &ProblemIR,
        params: &HashMap<String, DVector<f64>>,
    ) -> Result<Option<RawLinearization>, Error> {
        TinySolverBackend.raw_linearization(ir, params)
    }
}

/// Residual, dense Jacobian and robust cost `Σρ` of `ir` at `initial`, as
/// the shared LM sees them.
#[cfg(test)]
pub(super) fn linearize_at(
    ir: &ProblemIR,
    initial: &HashMap<String, DVector<f64>>,
) -> (DVector<f64>, nalgebra::DMatrix<f64>, f64) {
    use faer_ext::IntoNalgebra;
    let engine = TinySolverEngine::new(ir, initial).expect("compile IR");
    let x = engine.0.values(initial);
    let (r, j) = engine.linearize(&x);
    (
        r.as_ref().into_nalgebra().column(0).clone_owned(),
        j.to_dense().as_ref().into_nalgebra().clone_owned(),
        engine.cost(&x),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::kernels::Kernel;
    use crate::backend::lm;
    use crate::ir::{
        CustomFactor, CustomNoise, CustomResidual, FactorKind, ManifoldKind, RobustLoss,
    };
    use crate::ir::{DistortionKind, SensorKind};
    use crate::ir::{HandeyeMode, LaserChain, LaserSurface, ReprojChain, ReprojSqrtInfo};
    use nalgebra::RealField;

    use tiny_solver::factors::DualStride;
    use vision_calibration_core::ResidualKind;

    /// Run the shared LM on `ir`: the solved `x` and the iteration count.
    fn solve_scalar(ir: &ProblemIR, x: f64, opts: &BackendSolveOptions) -> Option<(f64, usize)> {
        let initial = at(x);
        let engine = TinySolverEngine::new(ir, &initial).expect("compile IR");
        lm::levenberg_marquardt(&engine, engine.0.values(&initial), opts)
            .ok()
            .map(|s| (s.state[0][0], s.num_iters))
    }

    /// The cost of a one-scalar problem at `x`.
    fn cost_at(ir: &ProblemIR, x: f64) -> f64 {
        let initial = at(x);
        let engine = TinySolverEngine::new(ir, &initial).expect("compile IR");
        engine.cost(&engine.0.values(&initial))
    }

    fn at(x: f64) -> HashMap<String, DVector<f64>> {
        HashMap::from([("x".to_owned(), DVector::from_element(1, x))])
    }

    /// A problem in one scalar `x`: `factors`, each under `loss`.
    fn scalar_problem(
        factors: impl IntoIterator<Item = Arc<dyn CustomFactor>>,
        loss: RobustLoss,
    ) -> ProblemIR {
        let mut ir = ProblemIR::new();
        let x = ir.add_param_block("x", 1, ManifoldKind::Euclidean, FixedMask::all_free(), None);
        for factor in factors {
            ir.add_residual_block(ResidualBlock {
                params: vec![x],
                loss,
                residual_dim: 1,
                factor: FactorKind::Custom(CustomResidual {
                    factor,
                    noise: CustomNoise::Family(ResidualKind::Reprojection),
                }),
            });
        }
        ir
    }

    /// `r = a x² + b x + c`.
    struct Quadratic([f64; 3]);

    impl Quadratic {
        fn eval<T: RealField>(&self, blocks: &[DVector<T>]) -> DVector<T> {
            let [a, b, c] = self.0.map(|v| T::from_f64(v).unwrap());
            let x = blocks[0][0].clone();
            DVector::from_element(1, a * x.clone() * x.clone() + b * x + c)
        }
    }

    impl CustomFactor for Quadratic {
        fn dim(&self) -> usize {
            1
        }
        fn block_dims(&self) -> &[usize] {
            &[1]
        }
        fn eval_f64(&self, blocks: &[DVector<f64>]) -> DVector<f64> {
            self.eval(blocks)
        }
        fn eval_dual(&self, blocks: &[DVector<DualStride>]) -> DVector<DualStride> {
            self.eval(blocks)
        }
    }

    #[test]
    fn lm_retries_rejected_step_instead_of_stopping_at_initial_point() {
        // r = x² − 1.
        let factor: Arc<dyn CustomFactor> = Arc::new(Quadratic([1.0, 0.0, -1.0]));
        let ir = scalar_problem([factor], RobustLoss::None);
        let initial_error = cost_at(&ir, 0.1);

        let opts = BackendSolveOptions {
            max_iters: 25,
            verbosity: 0,
            min_abs_decrease: Some(0.0),
            sigma_tolerance: 0.0,
            min_rel_decrease: Some(0.0),
            min_error: Some(1e-24),
            ..BackendSolveOptions::default()
        };
        let (x, num_iters) =
            solve_scalar(&ir, 0.1, &opts).expect("LM should recover after increasing damping");
        let solved_error = cost_at(&ir, x);
        assert!(
            num_iters > 0 && num_iters <= opts.max_iters,
            "iteration count should be within bounds, got {num_iters}"
        );

        assert!(
            solved_error < initial_error * 1e-8,
            "expected retrying LM to reduce error, initial={initial_error}, solved={solved_error}"
        );
        assert!(
            (x - 1.0).abs() < 1e-6,
            "positive initial point should converge to the positive root, got {x}"
        );
    }

    /// LM must reach the minimum of the robust objective Σρ(‖r‖²), not stop
    /// where the squared norm of the loss-corrected residuals stalls.
    #[test]
    fn lm_minimizes_the_robust_cost() {
        let samples = [0.0, 0.1, -0.1, 0.05, 0.2, 4.0, 6.0];
        for loss in [
            RobustLoss::Huber { scale: 0.5 },
            RobustLoss::Cauchy { scale: 0.5 },
            RobustLoss::Arctan { scale: 0.5 },
        ] {
            let factors =
                samples.map(|y| Arc::new(Quadratic([0.0, 1.0, -y])) as Arc<dyn CustomFactor>);
            let ir = scalar_problem(factors, loss);
            let cost_at = |x: f64| cost_at(&ir, x);
            // Brute-force reference: a fine grid, then golden-section.
            let mut best = (f64::INFINITY, 0.0);
            for i in 0..=8000 {
                let x = -2.0 + 8.0 * i as f64 / 8000.0;
                let c = cost_at(x);
                if c < best.0 {
                    best = (c, x);
                }
            }
            let (mut lo, mut hi) = (best.1 - 1e-3, best.1 + 1e-3);
            let g = (5.0_f64.sqrt() - 1.0) / 2.0;
            for _ in 0..100 {
                let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
                if cost_at(a) < cost_at(b) {
                    hi = b
                } else {
                    lo = a
                }
            }
            let x_ref = 0.5 * (lo + hi);

            let opts = BackendSolveOptions {
                max_iters: 200,
                sigma_tolerance: 0.0,
                min_abs_decrease: Some(0.0),
                min_rel_decrease: Some(0.0),
                min_error: Some(0.0),
                ..BackendSolveOptions::default()
            };
            let (x, _) = solve_scalar(&ir, 1.5, &opts).expect("robust LM converges");
            assert!(
                (x - x_ref).abs() < 1e-6,
                "{loss:?}: LM stopped at {x}, robust minimum is at {x_ref}"
            );
        }
    }

    use crate::ir::{CameraModelSpec, FixedMask, ResidualBlock};

    fn values_for_role(role: &str) -> DVector<f64> {
        match role {
            "intrinsics" => DVector::from_row_slice(&[812.3, 798.7, 645.2, 357.9]),
            "distortion" => DVector::from_row_slice(&[-0.11, 0.07, 0.012, 0.0015, -0.0023]),
            "sensor" => DVector::from_row_slice(&[0.021, -0.013]),
            "cam_se3_target" | "pose" => {
                DVector::from_row_slice(&[0.051, -0.022, 0.041, 0.997_55, 0.41, 0.21, 0.92])
            }
            "extrinsics" | "cam_se3_rig" | "rig_se3_cam" => {
                DVector::from_row_slice(&[0.021, 0.034, -0.012, 0.999_03, 0.12, -0.05, 0.83])
            }
            "handeye" => {
                DVector::from_row_slice(&[-0.031, 0.018, 0.009, 0.999_24, 0.08, -0.04, 1.12])
            }
            "target" | "target_ref" => {
                DVector::from_row_slice(&[0.04, 0.05, -0.02, 0.997_7, 0.3, 0.4, 0.7])
            }
            "robot_delta" => {
                DVector::from_row_slice(&[0.0012, -0.0021, 0.0033, 0.0006, -0.0011, 0.0024])
            }
            "plane_normal" => {
                let n = nalgebra::Vector3::new(0.09, 0.17, 1.0).normalize();
                DVector::from_row_slice(&[n.x, n.y, n.z])
            }
            "plane_distance" => DVector::from_row_slice(&[-0.33]),
            other => panic!("no fixture value for role {other}"),
        }
    }

    /// Golden-value pins for every camera-model combo and chain through the
    /// kernels. The expected values were captured from the enumerated factor
    /// kernels before their removal (bit-identical to the descriptor kernels
    /// on every production path; the no-distortion case differs from the old
    /// z+1e-9 guard by <1e-5 px and was re-captured from the unified kernel).
    #[test]
    fn descriptor_factors_match_golden_values() {
        let pw = [0.113, -0.072, 0.004];
        let uv = [684.2, 341.7];
        let w = 1.7;
        let laser_pixel = [702.0, 391.0];
        let robot_se3 = [0.024, 0.011, 0.032, 0.999_15, 0.51, -0.22, 0.78];
        let mode = HandeyeMode::EyeToHand;

        let p4 = CameraModelSpec::pinhole(DistortionKind::None, SensorKind::Identity);
        let d5 = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        let d5s2 = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug);

        let reproj = |model, chain| FactorKind::ReprojPoint {
            model,
            chain,
            pw,
            uv,
            sqrt_info: ReprojSqrtInfo::IDENTITY.weighted(w),
            cover: None,
            blur: None,
        };
        let he = ReprojChain::Handeye {
            base_se3_gripper: robot_se3,
            mode,
        };
        let hed = ReprojChain::HandeyeRobotDelta {
            base_se3_gripper: robot_se3,
            mode,
        };
        let laser_he = LaserChain::RigHandeye {
            base_se3_gripper: robot_se3,
            mode,
        };
        let laser_hed = LaserChain::RigHandeyeRobotDelta {
            base_se3_gripper: robot_se3,
            mode,
        };
        let p2p = |chain| FactorKind::LaserPointToPlane {
            model: d5s2,
            chain,
            laser_pixel,
            w,
            surface: LaserSurface::Target,
            bend: None,
        };
        let line = |chain| FactorKind::LaserLineDistance {
            model: d5s2,
            chain,
            laser_pixel,
            w,
            surface: LaserSurface::Target,
            bend: None,
        };

        let cases: Vec<(FactorKind, Vec<f64>)> = vec![
            (
                reproj(p4, ReprojChain::SinglePose),
                vec![-555.9931118393514, -187.33549025211838],
            ),
            (
                reproj(d5, ReprojChain::SinglePose),
                vec![-535.8459867248937, -182.60588526685396],
            ),
            (
                reproj(d5s2, ReprojChain::SinglePose),
                vec![-542.0979548239526, -184.50807626154352],
            ),
            (
                reproj(d5, ReprojChain::TwoSe3),
                vec![-267220.3026198549, -139976.51715243037],
            ),
            (
                reproj(d5s2, ReprojChain::TwoSe3),
                vec![-2.6721222127527805e17, -1.4001530498032622e17],
            ),
            (
                reproj(d5, he),
                vec![-416.00573485171145, -198.5803973626507],
            ),
            (
                reproj(d5s2, he),
                vec![-420.4333338843965, -200.4142770137691],
            ),
            (
                reproj(d5, hed),
                vec![-414.0226723312016, -197.9186695815422],
            ),
            (
                reproj(d5s2, hed),
                vec![-418.41360965271605, -199.73884917208755],
            ),
            (p2p(LaserChain::SinglePose), vec![0.721897348979456]),
            (line(LaserChain::SinglePose), vec![-2841.74611718797]),
            (p2p(laser_he), vec![1.9389626687488233]),
            (line(laser_he), vec![-4657.542541258954]),
            (p2p(laser_hed), vec![1.9416558566988162]),
            (line(laser_hed), vec![-4651.171929495054]),
        ];

        for (factor, expected) in cases {
            let params: Vec<_> = factor
                .param_layout()
                .iter()
                .map(|slot| values_for_role(slot.role))
                .collect();
            let r = Kernel::new(&factor)
                .expect("a built-in factor")
                .eval(&params);
            assert_eq!(
                r.as_slice(),
                expected.as_slice(),
                "golden residual mismatch for {factor:?}"
            );
        }
    }
}
