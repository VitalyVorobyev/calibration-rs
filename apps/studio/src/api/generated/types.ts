/**
 * DO NOT EDIT — the back end's wire types, generated from the back end's command table by
 * `bun run generate:api`. The source of truth is studio-core's
 * `api::table` and the `#[derive(schemars::JsonSchema)]` types; edit those
 * and regenerate.
 */

/**
 * An absolute path on the back end's machine, inside one of its root folders. The back end refuses any other.
 */
export type UserPath = string;
/**
 * How [`residual_map`] chooses the kernel's bandwidth.
 */
export type Bandwidth =
  | "auto"
  | {
      pixels: number;
    };
/**
 * How [`residual_map`] chose its bandwidth.
 */
export type BandwidthSelection =
  | {
      kind: "given";
    }
  | {
      /**
       * The number of folds.
       */
      folds: number;
      kind: "cross_validated";
      /**
       * The scored ladder entries, pixels, ascending. Empty when no
       * entry predicted any held-out record; the bandwidth is then
       * `0.1·diagonal`.
       */
      ladder_px: number[];
      /**
       * The standard error of each score, from its per-fold scores, px².
       */
      score_std_errors_px2: number[];
      /**
       * The mean squared held-out error at each scored entry, px².
       */
      scores_px2: number[];
    }
  | {
      kind: "few_views";
    };
/**
 * The test of a scalar difference `Δ = other − reference`.
 */
export type DifferenceTest =
  | {
      kind: "independent";
      /**
       * The two-sided p-value of `z`.
       */
      p_value: number;
      /**
       * `σ_Δ`.
       */
      sigma: number;
      /**
       * `Δ / σ_Δ`.
       */
      z: number;
    }
  | {
      kind: "nested";
      /**
       * The two-sided p-value of `z`.
       */
      p_value: number;
      /**
       * `σ_Δ`.
       */
      sigma: number;
      /**
       * `Δ / σ_Δ`.
       */
      z: number;
    }
  | {
      kind: "not_available";
      /**
       * Why.
       */
      reason: NoTest;
    };
/**
 * Why a difference has no test.
 */
export type NoTest =
  | "unknown_relation"
  | "identical"
  | "shared_data"
  | "no_covariance"
  | "not_estimated"
  | "mixed_residuals"
  | "no_variance_factor"
  | "nested_variance_not_positive"
  | "nested_joint"
  | "gauge_differs"
  | "singular_covariance";
/**
 * Why a camera of a distortion-aware run kept its plain detections.
 */
export type LensFallback =
  | {
      /**
       * The checks that failed.
       */
      checks: CheckKind[];
      reason: "quality_failed";
    }
  | {
      /**
       * The first image pixel found unmappable, `[x, y]`.
       *
       * @minItems 2
       * @maxItems 2
       */
      pixel: [number, number];
      reason: "outside_domain";
    }
  | {
      /**
       * The image pixel nearest the first fold found, `[x, y]`.
       *
       * @minItems 2
       * @maxItems 2
       */
      pixel: [number, number];
      reason: "folds";
    }
  | {
      /**
       * Why.
       */
      message: string;
      reason: "invalid";
    };
/**
 * What a check examines; [`assess`] describes each check.
 */
export type CheckKind =
  | "observability"
  | "convergence"
  | "variance_factor"
  | "projection_sigma"
  | "feature_coverage"
  | "view_outliers"
  | "parameter_correlation"
  | "covariance_linearity"
  | "parameter_conditioning"
  | "laser_crossing";
/**
 * Serializable distortion model parameters.
 */
export type DistortionParams =
  | {
      type: "none";
    }
  | {
      /**
       * Maximum Newton iterations of [`DistortionModel::undistort`] (0 → 20).
       */
      iters: number;
      /**
       * Radial coefficient k1.
       */
      k1: number;
      /**
       * Radial coefficient k2.
       */
      k2: number;
      /**
       * Radial coefficient k3.
       */
      k3: number;
      /**
       * Tangential coefficient p1.
       */
      p1: number;
      /**
       * Tangential coefficient p2.
       */
      p2: number;
      type: "brown_conrady5";
    }
  | {
      /**
       * Maximum Newton iterations of [`DistortionModel::undistort`] (0 → 20).
       */
      iters: number;
      /**
       * Numerator radial coefficient k1.
       */
      k1: number;
      /**
       * Numerator radial coefficient k2.
       */
      k2: number;
      /**
       * Numerator radial coefficient k3.
       */
      k3: number;
      /**
       * Denominator radial coefficient k4.
       */
      k4: number;
      /**
       * Denominator radial coefficient k5.
       */
      k5: number;
      /**
       * Denominator radial coefficient k6.
       */
      k6: number;
      /**
       * Tangential coefficient p1.
       */
      p1: number;
      /**
       * Tangential coefficient p2.
       */
      p2: number;
      type: "rational";
    }
  | {
      /**
       * Maximum Newton iterations of [`DistortionModel::undistort`] (0 → 20).
       */
      iters: number;
      /**
       * Radial coefficient k1.
       */
      k1: number;
      /**
       * Radial coefficient k2.
       */
      k2: number;
      /**
       * Radial coefficient k3.
       */
      k3: number;
      /**
       * Tangential coefficient p1.
       */
      p1: number;
      /**
       * Tangential coefficient p2.
       */
      p2: number;
      /**
       * Thin-prism coefficient s1 (x correction, r²).
       */
      s1: number;
      /**
       * Thin-prism coefficient s2 (x correction, r⁴).
       */
      s2: number;
      /**
       * Thin-prism coefficient s3 (y correction, r²).
       */
      s3: number;
      /**
       * Thin-prism coefficient s4 (y correction, r⁴).
       */
      s4: number;
      type: "thin_prism";
    }
  | {
      /**
       * Division distortion coefficient.
       */
      lambda: number;
      type: "division";
    }
  | {
      /**
       * Maximum Newton iterations of [`DistortionModel::undistort`] (0 → 20).
       */
      iters: number;
      /**
       * Coefficient of `r²`.
       */
      k1: number;
      /**
       * Coefficient of `r⁴`.
       */
      k2: number;
      /**
       * Coefficient of `r⁶`.
       */
      k3: number;
      /**
       * Coefficient of `r⁸`.
       */
      k4: number;
      type: "kannala_brandt4";
    };
/**
 * Serializable projection model parameters.
 */
export type ProjectionParams =
  | {
      type: "pinhole";
    }
  | {
      type: "equidistant";
    };
/**
 * Serializable sensor model parameters.
 */
export type SensorParams =
  | {
      type: "identity";
    }
  | {
      /**
       * Row-major homography matrix mapping normalized to sensor coordinates.
       *
       * @minItems 3
       * @maxItems 3
       */
      h: [[number, number, number], [number, number, number], [number, number, number]];
      type: "homography";
    }
  | {
      /**
       * Tilt around X axis in radians. OpenCV's spelling of the tilt
       * parameters, `tau_x`, is accepted on input.
       */
      tilt_x: number;
      /**
       * Tilt around Y axis in radians. OpenCV's spelling of the tilt
       * parameters, `tau_y`, is accepted on input.
       */
      tilt_y: number;
      type: "scheimpflug";
    };
/**
 * The configuration of one calibration, tagged by the manifest topology it
 * applies to.
 *
 * In JSON the variant is the `topology` field and the problem's config is
 * the `config` field:
 * `{"topology": "planar_intrinsics", "config": {...}}`.
 */
export type CalibrationConfig =
  | {
      config: PlanarIntrinsicsConfig;
      topology: "planar_intrinsics";
    }
  | {
      config: SingleCamHandeyeConfig;
      topology: "single_cam_handeye";
    }
  | {
      config: LaserlineDeviceConfig;
      topology: "laserline_device";
    }
  | {
      config: RigExtrinsicsConfig;
      topology: "rig_extrinsics";
    }
  | {
      config: RigHandeyeConfig;
      topology: "rig_handeye";
    }
  | {
      config: RigLaserlineDeviceConfig;
      topology: "rig_laserline_device";
    }
  | {
      config: RigHandeyeLaserlineConfig;
      topology: "rig_handeye_laserline";
    };
/**
 * Which distortion model a camera carries.
 *
 * `dim() == 0` means the camera has no distortion parameter block.
 */
export type DistortionKind =
  | "none"
  | "brown_conrady5"
  | "rational8"
  | "thin_prism9"
  | "division1"
  | "kannala_brandt4";
/**
 * Which projection model a camera uses.
 */
export type ProjectionKind = "pinhole" | "equidistant";
/**
 * Which sensor model a camera uses.
 */
export type SensorKind = "identity" | "scheimpflug";
/**
 * Robust loss applied to a residual block.
 *
 * Each residual block has its own loss; per-point robustification is achieved
 * by using one residual block per observation.
 */
export type RobustLoss =
  | {
      kind: "none";
    }
  | {
      kind: "huber";
      /**
       * Transition residual norm, in residual units (pixels for
       * reprojection).
       */
      scale: number;
    }
  | {
      kind: "cauchy";
      /**
       * Residual norm where down-weighting sets in, in residual units.
       */
      scale: number;
    }
  | {
      kind: "arctan";
      /**
       * Transition in squared-residual units: down-weighting sets in near
       * `‖r‖ ≈ √scale`.
       */
      scale: number;
    };
/**
 * Which engine linearizes the problem.
 *
 * Both run the same Levenberg–Marquardt loop over the same residual
 * kernels, fold a robust loss in by iterative reweighting (each residual
 * block scaled by `√ρ′`, as in Ceres) and reach the same minimizer; they
 * differ in how they evaluate the Jacobian and in how a step moves a pose.
 *
 * Every build has both. The default is [`TinySolver`](Self::TinySolver),
 * and [`Factrs`](Self::Factrs) in a WebAssembly build. A problem that the
 * chosen backend cannot solve is an error, never a silent change of backend.
 */
export type SolverBackend = "tiny_solver" | "factrs";
/**
 * Where a laser line projected on a covered target scatters, and so where
 * the laser workflows put its points.
 */
export type LaserScatter = "cover_top" | "pattern";
/**
 * How a cover's thickness enters the calibration:
 * `{"kind": "stated", "thickness_m": …}` or
 * `{"kind": "estimate", "initial_m": …}`.
 */
export type CoverThickness =
  | {
      kind: "stated";
      /**
       * The thickness in metres.
       */
      thickness_m: number;
    }
  | {
      /**
       * The value the solve starts from, in metres.
       */
      initial_m: number;
      kind: "estimate";
    };
/**
 * Hand-eye calibration mode.
 *
 * Specifies the transform chain used for hand-eye calibration.
 */
export type HandeyeMode = "eye_in_hand" | "eye_to_hand";
/**
 * The closed-form solver of a hand-eye initialization.
 *
 * All four need robot rotations about at least two non-parallel axes; they
 * differ in how they weigh the views and in what they estimate jointly.
 */
export type HandeyeMethod = "tsai_lenz" | "park_martin" | "daniilidis" | "shah";
/**
 * Robot-pose refinement options for hand-eye bundle adjustment.
 *
 * Shared by `SingleCamHandeyeConfig`, `HandeyeOptimizeConfig`, and the joint
 * rig+hand-eye+laser BA config (`JointOptimizeConfig`).
 *
 * [`Refine`](Self::Refine) gives every view's measured robot pose an se(3)
 * correction in the gripper frame, `base_se3_gripper · exp(δ)`, under a
 * zero-mean prior (see [`RobotPosePrior`]). [`Exact`](Self::Exact) takes the
 * robot poses as exact. Serialized as `{"kind": "exact"}` or
 * `{"kind": "refine", "rot_sigma": …, "trans_sigma": …, "estimate_sigma": …}`.
 * The default is `Refine` with the default prior: robot pose errors are
 * rarely below the corner noise, and taking them as exact pushes them into
 * the camera parameters.
 */
export type RobotPoseConfig =
  | {
      kind: "exact";
    }
  | {
      /**
       * With `estimate_sigma`, leave corner noise correlated within views out
       * of the estimated robot error. Each correction carries the pose-like
       * part of its view's corner noise; when the residuals are correlated
       * within views (a significant view scatter), that part is larger than
       * the independent-noise model says, and the plain estimate counts the
       * excess as the robot's. With this option the excess is taken out at
       * the view scatter's scale, measured on the shared parameters.
       *
       * It helps where the correlation shifts a view's corners in patches,
       * as a detector bias over a tile of the board does: there the plain
       * estimate can be several times the robot's error and the hand-eye
       * leans on the corners more than it should. Where the corrections do
       * not resolve the remaining robot error (by two standard errors over
       * the views), the estimate stays at the largest robot error they
       * cannot tell from none; where the noise would explain more than the
       * corrections hold, nothing is taken out and the estimate is the plain
       * one. `robot_refinement.unresolved` names the parts of the estimate
       * that are such upper bounds.
       *
       * Off by default: the scale comes from the shared parameters, and how
       * far it holds for the poses has been measured only on synthetic
       * single-camera scenes. Requires `estimate_sigma`.
       */
      discount_view_scatter?: boolean;
      /**
       * Estimate the robot's error from the corrections, starting from
       * `rot_sigma` and `trans_sigma`: each prior's variance factor is
       * estimated from the corrections and their redundancy, and the solve
       * repeats until it settles. The export reports the estimate
       * (`robot_refinement.sigma`). On by default: the stated accuracy of an
       * arm is rarely its error in one calibration, and a prior that is too
       * loose or too tight misstates the hand-eye and target standard
       * deviations. Off, `rot_sigma` and `trans_sigma` are taken as the
       * robot's true accuracy.
       */
      estimate_sigma: boolean;
      kind: "refine";
      /**
       * Standard deviation of the tool's orientation error about each gripper
       * axis (radians, > 0). Default 0.5°, a loose bound for an industrial
       * arm.
       */
      rot_sigma: number;
      /**
       * Standard deviation of the tool's position error along each gripper
       * axis (metres, > 0). Default 1 mm, a loose bound for an industrial
       * arm.
       */
      trans_sigma: number;
    };
/**
 * Type of laser plane residual to use.
 */
export type LaserlineResidualType = "point_to_plane" | "line_dist_normalized";
/**
 * How the linear rig fit averages a set of pose samples: each camera link
 * over the views two cameras share, and each view's rig-from-target pose
 * over the cameras that see it (see [`RigConfig::pose_averaging`]).
 *
 * In JSON, tagged by `kind`: `{"kind": "mean"}`, or `{"kind": "robust",
 * "rotation_scale": …, "translation_scale": …}` with the remaining
 * [`RobustMeanOptions`] fields optional.
 */
export type PoseAveraging =
  | {
      kind: "mean";
    }
  | {
      /**
       * Huber threshold in scaled residual units (default `Some(1.345)`, the
       * threshold with 95 % efficiency on Gaussian inliers). A sample whose
       * residual exceeds it is down-weighted by `threshold / residual`.
       * `None` gives every sample weight one; an active threshold must be
       * finite and nonnegative, and zero keeps only exact matches to the
       * current mean.
       */
      huber_threshold?: number | null;
      kind: "robust";
      /**
       * Maximum reweighting iterations, `0` or more (default 30). Zero returns
       * the medoid, the iteration's starting point, without reweighting. The
       * default is ample: on a cluster of inliers the iteration converges in
       * a handful of steps.
       */
      max_iters?: number;
      /**
       * Discard samples whose residual, in scaled residual units, exceeds
       * this value (default `None`: no rejection). An active threshold must
       * be finite and nonnegative. Off by default because a hard cutoff is
       * only safe with scales that match the data; Huber weighting alone
       * degrades gracefully.
       */
      rejection_threshold?: number | null;
      /**
       * Rotation scale in radians: a rotation error of this size counts as
       * one unit of residual. Must be finite and positive; set it near the
       * rotation noise expected of an inlier (for example two degrees).
       */
      rotation_scale: number;
      /**
       * Stop once an update's norm, in scaled residual units, is at most this
       * value (default `1e-8`). Must be finite; a nonpositive value disables
       * the early stop and runs all `max_iters`. The default lies far below
       * any noise the scales describe, so the result does not depend on it.
       */
      tolerance?: number;
      /**
       * Translation scale in the input poses' distance units: a translation
       * error of this size counts as one unit of residual. Must be finite and
       * positive; set it near the translation noise expected of an inlier
       * (for example 5 mm when poses are in metres).
       */
      translation_scale: number;
    };
/**
 * How image paths for a camera are listed.
 */
export type ImagePattern =
  | {
      kind: "glob";
      /**
       * The glob pattern.
       */
      pattern: string;
    }
  | {
      kind: "list";
      /**
       * Paths relative to the manifest directory unless absolute.
       */
      paths: string[];
    };
/**
 * The pixel-noise level behind a corner covariance: estimated from the
 * image, or stated by the user. The manifest's copy of the detector's
 * image-noise option (see [`DetectorSpec`]). Deprecated with
 * [`ChessCornersDetectorSpec::covariance`].
 *
 * In JSON / TOML: `"estimate"` or `{ stated = 2.0 }`.
 */
export type ImageNoiseSpec =
  | "estimate"
  | {
      stated: number;
    };
/**
 * How a corner is placed to sub-pixel accuracy. The manifest's copy of the
 * detector's corner refiner (see [`DetectorSpec`]).
 *
 * In JSON: `{"saddle_point": {}}`, `{"radon_locator": {}}` or
 * `{"center_of_mass": {}}`, each with its optional parameters inside; in
 * TOML, `refiner = { saddle_point = {} }`. A
 * bare `refiner = "saddle_point"` is refused with an error that names that
 * spelling.
 *
 * Pixel quantities are in pixels of the input image for every target,
 * also where ChESS runs on the image upscaled 2× (a PuzzleBoard, and a
 * ChArUco board with `upscale_2x`): the detector scales them itself.
 *
 * Measured on rendered boards with exact ground truth, both place corners
 * closer to the truth than ChESS's own localizer, the saddle point most of
 * all on a plain chessboard; rendered images do not show which is better
 * on a real camera's.
 */
export type CornerRefinerSpec =
  | {
      saddle_point: SaddlePointRefinerSpec;
    }
  | {
      radon_locator: RadonLocatorSpec;
    }
  | {
      center_of_mass: CenterOfMassRefinerSpec;
    };
/**
 * What the Radon locator does with a ChESS corner no Radon corner is left
 * for: see [`RadonLocatorSpec::on_unmatched`]. Deprecated with
 * [`CornerRefinerSpec::RadonLocator`].
 */
export type UnmatchedCornerSpec = "drop" | "keep_chess";
/**
 * The corner detector a chessboard-like detector runs. The manifest's copy
 * of the detector's corner strategy (see [`DetectorSpec`]).
 */
export type CornerStrategySpec = "chess" | "radon";
/**
 * The ring-grid centre estimator: the manifest's own copy of the detector's
 * centre method, which has the same JSON spelling.
 */
export type RinggridCenterSpec = "ellipse" | "photometric";
/**
 * Laser scan direction.
 */
export type LaserScanAxis = "cols" | "rows";
/**
 * Rotation parameterisation in the file.
 */
export type RotationFormat =
  | "quat_xyzw"
  | "quat_wxyz"
  | "euler_xyz_deg"
  | "euler_xyz_rad"
  | "euler_zyx_deg"
  | "euler_zyx_rad"
  | "axis_angle_rad"
  | "matrix4x4_row_major";
/**
 * Which transform a pose row encodes.
 */
export type TransformConvention =
  "t_base_tcp" | "t_tcp_base" | "t_world_tcp" | "t_tcp_world";
/**
 * Translation units in the file.
 */
export type TranslationUnits = "m" | "mm";
/**
 * How per-camera image lists align across views and (optionally)
 * align with robot poses.
 */
export type PosePairing =
  | {
      kind: "by_index";
    }
  | {
      /**
       * Name of the capture group whose value identifies the view.
       */
      group: string;
      kind: "shared_filename_token";
      /**
       * Regex with at least one named capture group.
       */
      regex: string;
    };
/**
 * Robot-pose file format.
 */
export type RobotPoseFormat = "csv" | "json" | "jsonl" | "rowmajor4x4" | "counted4x4";
/**
 * Calibration-target metadata: the board's geometry, tagged on `kind`.
 * How its features are detected is [`DetectorSpec`].
 *
 * An unknown key is an error; a detection setting written here
 * (`center_method`, `min_confidence`, `measure_blur`) is one, with a
 * message naming its place under `detector`.
 */
export type TargetSpec =
  | {
      /**
       * Number of interior corners across the board (the image's
       * columns axis when the board is seen as declared).
       */
      cols: number;
      kind: "chessboard";
      /**
       * Number of interior corners down the board (the image's rows
       * axis when the board is seen as declared).
       */
      rows: number;
      /**
       * Edge length of one square in metres.
       */
      square_size_m: number;
    }
  | {
      /**
       * Number of squares along the cols axis.
       */
      cols: number;
      /**
       * ArUco dictionary identifier (e.g. `"DICT_4X4_50"`). The
       * detector validates this against the supported set.
       */
      dictionary: string;
      kind: "charuco";
      /**
       * Edge length of an embedded marker in metres.
       */
      marker_size_m: number;
      /**
       * Number of squares along the rows axis (full grid, not
       * interior corners).
       */
      rows: number;
      /**
       * Edge length of one square in metres.
       */
      square_size_m: number;
    }
  | {
      /**
       * Edge length of one cell in metres.
       */
      cell_size_m: number;
      kind: "puzzleboard";
      /**
       * Board dimensions as `puzzle_<rows>x<cols>` (e.g.
       * `"puzzle_12x12"`; the `puzzle_` prefix is optional).
       */
      layout: string;
      /**
       * The column of the master pattern the board's left column of
       * squares is cut from. Omitted keeps 0, the master's left column;
       * `origin_col` plus the layout's cols must not exceed 501.
       */
      origin_col?: number;
      /**
       * The row of the 501 × 501-square master pattern the board's top
       * row of squares is cut from. Omitted keeps 0, the master's top
       * row; `origin_row` plus the layout's rows must not exceed 501.
       *
       * A board printed from elsewhere on the master pattern decodes to
       * its own place there and is found only with that place declared.
       * Its target points are in the board's own frame whatever the
       * origin: the top-left outer corner of the board is the origin of
       * the target frame.
       */
      origin_row?: number;
    }
  | {
      /**
       * How the markers are told apart. Omitted keeps `"coded"`.
       */
      coding?: RinggridCodingSpec;
      kind: "ringgrid";
      /**
       * The marker lattice. Omitted keeps `"hex"`.
       */
      lattice?: RinggridLatticeSpec;
      /**
       * Number of columns: on a hexagonal lattice, of the longest
       * (even-indexed) rows, the shorter rows being derived by the
       * layout; on a rectangular lattice, of every row.
       */
      long_row_cols: number;
      /**
       * Inner ring radius in metres (`inner_radius_mm`): the inner edge of the
       * ink for plain markers, the centre line of the inner ring's stroke for
       * coded ones.
       */
      marker_inner_radius_m: number;
      /**
       * Outer ring radius in metres (`outer_radius_mm` of the target file).
       * For plain markers, the outer edge of the ink. For coded markers, the
       * centre line of the outer ring's stroke: the ink reaches half of
       * `marker_ring_width_m` further, so the drawn outer diameter is
       * `2 · marker_outer_radius_m + marker_ring_width_m`.
       */
      marker_outer_radius_m: number;
      /**
       * Width of each ring band in metres. Coded markers need it, greater
       * than zero; plain markers ignore it, so it may be left out for
       * them.
       */
      marker_ring_width_m?: number;
      /**
       * Lattice pitch in metres: `pitch_mm` of the `ringgrid` target file. On
       * a rectangular lattice it is the centre-to-centre distance of adjacent
       * markers, along rows and columns. **On a hexagonal lattice it is not**:
       * adjacent markers are `√3 · pitch_m` apart, and rows `1.5 · pitch_m`, so
       * a distance measured between neighbouring centres is divided by `√3`.
       * The spacing in place of the pitch would scale the board, and the
       * calibration, by `√3`.
       */
      pitch_m: number;
      /**
       * Number of marker rows.
       */
      rows: number;
    };
/**
 * How ring-grid markers are told apart: the manifest's own copy of the
 * detector's coding, which has the same JSON spelling.
 *
 * In JSON: `"coded"`, or `{"plain": {"origin_dots": true}}`; in TOML,
 * `coding = { plain = { origin_dots = true } }`.
 */
export type RinggridCodingSpec =
  | "coded"
  | {
      plain: {
        /**
         * The board carries the triad of filled origin dots that the
         * target generator places near its centre. Defaults to `true`.
         *
         * A view is labelled in the board frame whenever all three dots are
         * in it among detected markers, however small a part of the board
         * it shows; a view without them, or with only one or two, yields no
         * features. `false`, a plain board without dots, is not supported:
         * its views have no board coordinates, and a manifest that sets it
         * is rejected before detection.
         */
        origin_dots?: boolean;
      };
    };
/**
 * The ring-grid marker lattice: the manifest's own copy of the detector's
 * lattice, which has the same JSON spelling.
 */
export type RinggridLatticeSpec = "hex" | "rect";
/**
 * The calibration problem a dataset is for, and the kind of an export.
 *
 * One value per problem type, serialized as its snake_case name
 * (`"planar_intrinsics"`, …). A manifest names it in its `topology` field,
 * which selects the problem a run dispatches to; every export carries it in
 * its `kind` field, so a consumer narrows on one value instead of probing
 * which fields are present. The tag is required on deserialize.
 *
 * A problem kind describes the data (how many cameras, robot poses, laser
 * images), not the camera model: a tilted (Scheimpflug) single camera is a
 * `planar_intrinsics` dataset whose calibration config names the sensor.
 */
export type ProblemKind =
  | "planar_intrinsics"
  | "single_cam_handeye"
  | "laserline_device"
  | "rig_extrinsics"
  | "rig_handeye"
  | "rig_handeye_laserline"
  | "rig_laserline_device";
/**
 * How an exclusion names a view.
 *
 * A view has no index that survives an image added to the dataset; its
 * pairing token and its images do. Serialized as `{ token = "0012" }` or
 * `{ image = "cam0/0012.png" }`.
 */
export type ViewRef =
  | {
      token: string;
    }
  | {
      image: string;
    };
/**
 * Where the seed a project's runs start from comes from: the project
 * file's `[seed]`, one key.
 *
 * ```toml
 * [seed]
 * run = "../unit-0007/runs/run-003"   # or: device_spec = "spec.json"
 *                                     # or: file = "seeds/type-x.json"
 * ```
 *
 * A path is relative to the project folder unless absolute. Every run of
 * the project starts from the seed: a run's record keeps the seed's
 * values as they were resolved ([`RunSeed`]), so a seed file that changes
 * later does not change what a run says it started from. A seed is an
 * initial value: the calibration still estimates everything.
 *
 * The seed is resolved and checked against the dataset and the
 * configuration before any image is read; a seed that is missing, cannot
 * be read or does not fit is an error, never a run without it.
 */
export type SeedSource =
  | {
      run: string;
    }
  | {
      device_spec: string;
    }
  | {
      file: string;
    };
/**
 * A seed camera's lens: a whole calibrated camera, or a datasheet's values.
 */
export type SeedLens =
  | {
      /**
       * The camera's parameters (a sensor homography is not seedable).
       */
      camera: CameraParams;
      kind: "calibrated";
    }
  | {
      /**
       * Pinhole intrinsics, pixels.
       */
      intrinsics: FxFyCxCy;
      kind: "nominal";
      /**
       * Sensor tilt, radians; zero for a frontal mount.
       */
      sensor: ScheimpflugParams;
    };
/**
 * Where a seed's rig sits on the robot, in the seed's rig frame.
 */
export type SeedHandeye =
  | {
      /**
       * The rig's pose on the gripper (`T_G_R`).
       */
      gripper_se3_rig: Iso3Schema;
      mode: "eye_in_hand";
    }
  | {
      mode: "eye_to_hand";
      /**
       * The base's pose in the rig (`T_R_B`).
       */
      rig_se3_base: Iso3Schema;
    };
/**
 * Why the runner left a target detection out of the calibration input.
 *
 * Serialized in `snake_case` (`"too_few_features"`, `"excluded"`, ...).
 */
export type RejectReason =
  | "too_few_features"
  | "partial_chessboard"
  | "turned_chessboard"
  | "ambiguous_chessboard_turn"
  | "excluded";
/**
 * A camera's parameters in two runs.
 */
export type ParameterComparison =
  | {
      /**
       * One test of every parameter both runs estimated, over their full
       * covariance: a `χ²` of as many degrees of freedom, for independent
       * captures. Read it before the per-parameter tests: of eight
       * parameters tested at 5 % each, one rejects by chance in about a
       * quarter of comparisons. Not offered for nested runs
       * ([`NoTest::NestedJoint`]).
       */
      joint: JointTest;
      kind: "same_model";
      /**
       * Each parameter, in the solver's order, with its own test.
       */
      parameters: ParameterDifference[];
    }
  | {
      kind: "different_models";
    }
  | {
      kind: "unparameterized";
    };
/**
 * The test of several quantities at once (a pose's tangent, a camera's
 * parameters), their difference `δ` against the covariance of the
 * difference: `χ² = δᵀ Σ_Δ⁻¹ δ`, `Σ_Δ` as each [`DifferenceTest`] forms
 * a variance.
 */
export type JointTest =
  | {
      /**
       * `χ²`.
       */
      chi2: number;
      /**
       * Its degrees of freedom.
       */
      dof: number;
      kind: "independent";
      /**
       * The upper-tail p-value of `χ²`.
       */
      p_value: number;
    }
  | {
      /**
       * `χ²`.
       */
      chi2: number;
      /**
       * Its degrees of freedom.
       */
      dof: number;
      kind: "nested";
      /**
       * The upper-tail p-value of `χ²`.
       */
      p_value: number;
    }
  | {
      kind: "not_available";
      /**
       * Why.
       */
      reason: NoTest;
    };
/**
 * Where two calibrations of a camera project the same rays.
 */
export type ProjectionComparison =
  | {
      /**
       * How the other camera's frame was aligned.
       */
      compensation: Compensation;
      /**
       * Grid nodes the rotation was fitted on and the `*_fit_px`
       * statistics are taken over: the covered region.
       */
      fit_nodes: number;
      /**
       * The largest difference over the fitted nodes, pixels.
       */
      max_fit_px: number;
      /**
       * The largest difference over every valid node, pixels.
       */
      max_valid_px: number;
      /**
       * The root mean square difference over the fitted nodes, pixels.
       */
      rms_fit_px: number;
      /**
       * The root mean square over every valid node, pixels: outside the
       * covered region, an extrapolation of both models.
       */
      rms_valid_px: number;
      /**
       * The angle of the compensating rotation, degrees.
       */
      rotation_deg: number;
      status: "compared";
      /**
       * Grid nodes where both cameras have a value.
       */
      valid_nodes: number;
    }
  | {
      /**
       * Why.
       */
      reason: ProjectionUnavailable;
      status: "unavailable";
    };
/**
 * How the second camera's frame is aligned with the first's before their
 * projections are compared.
 */
export type Compensation = "none" | "rotation";
/**
 * Why a projection difference was not computed.
 */
export type ProjectionUnavailable =
  "invalid_image" | "too_few_nodes" | "singular" | "not_central";
/**
 * Which stage of the camera model a parameter belongs to.
 */
export type ParameterGroup = "intrinsics" | "projection" | "distortion" | "sensor";
/**
 * A parameter's standard deviation, or why it has none.
 */
export type ParameterSigma =
  | {
      kind: "estimated";
      sigma: number;
    }
  | {
      kind: "unavailable";
      reason: SigmaUnavailable;
    };
/**
 * Why a parameter (or a camera's projection) has no σ.
 */
export type SigmaUnavailable =
  | {
      kind: "no_covariance";
      reason: UncertaintyUnavailable;
    }
  | {
      kind: "fixed";
    }
  | {
      kind: "not_listed";
    }
  | {
      kind: "unsupported_model";
      message: string;
    };
/**
 * Why a result has no covariance.
 */
export type UncertaintyUnavailable =
  | {
      kind: "not_converged";
    }
  | {
      kind: "rank_deficient";
      /**
       * Labels of the parameters involved.
       */
      unobservable: string[];
    }
  | {
      kind: "at_bound";
      /**
       * Labels of the parameters on a bound.
       */
      labels: string[];
    }
  | {
      kind: "no_redundancy";
    }
  | {
      kind: "not_computed";
    }
  | {
      kind: "calibration_without_covariance";
    };
/**
 * The outcome of one check.
 */
export type CheckStatus = "pass" | "warn" | "fail" | "not_applicable";
/**
 * A project's configuration as it resolves.
 */
export type ConfigState =
  | {
      config: unknown;
      kind: "ok";
    }
  | {
      error: StudioError;
      kind: "invalid";
    };
/**
 * The kinds of [`StudioError`].
 */
export type ErrorKind =
  | "forbidden_path"
  | "unknown_command"
  | "invalid_args"
  | "busy"
  | "too_large"
  | "job_not_found"
  | "blob_expired"
  | "unauthorized"
  | "roots_fixed"
  | "internal"
  | "not_a_project"
  | "ambiguous_project"
  | "project_exists"
  | "unsupported_version"
  | "changed_on_disk"
  | "io"
  | "parse"
  | "manifest"
  | "config"
  | "exclusion"
  | "run_not_found"
  | "import_mismatch"
  | "seed"
  | "file_exists"
  | "needs_input"
  | "detection"
  | "calibration"
  | "invalid"
  | "cancelled";
/**
 * Whether a run has a covariance of its estimates.
 */
export type CovarianceStatus =
  | {
      /**
       * The number of shared (not per-view) parameters it covers.
       */
      shared_parameters: number;
      status: "available";
      /**
       * Its a-posteriori variance factor, when it comes from one
       * residual family with an estimated noise level; what a nested
       * test needs.
       */
      variance_factor?: number | null;
      /**
       * The factor the covariance was scaled by because the views
       * scatter more than the residual noise predicts; `None` when it
       * was not scaled.
       */
      view_scatter?: number | null;
    }
  | {
      /**
       * Why.
       */
      reason: UncertaintyUnavailable;
      status: "unavailable";
    };
/**
 * A manifest file's path, or the manifest.
 */
export type DatasetManifest = string | DatasetSpec;
/**
 * How the observations of a run relate to the reference run's: what
 * decides which test of a difference is valid.
 */
export type DataRelation =
  | {
      kind: "unknown";
    }
  | {
      kind: "independent";
    }
  | {
      kind: "identical";
    }
  | {
      kind: "same_data";
    }
  | {
      kind: "nested";
      /**
       * The run with fewer observations.
       */
      smaller: RunSide;
    }
  | {
      kind: "overlapping";
    };
/**
 * One of the two runs of a difference.
 */
export type RunSide = "reference" | "other";
/**
 * A project's dataset manifest as it resolves.
 */
export type DatasetState =
  | {
      kind: "ok";
      spec: DatasetSpec;
    }
  | {
      error: StudioError;
      kind: "unreadable";
    };
/**
 * What a run's files say.
 */
export type RunState =
  | (RunRecord & {
      kind: "recorded";
    })
  | (UnrecordedRun & {
      kind: "unrecorded";
    })
  | {
      kind: "unreadable";
      /**
       * Why.
       */
      message: string;
    };
/**
 * Where a run's export came from.
 */
export type RunSource =
  | (CalibratedRun & {
      kind: "calibrated";
    })
  | {
      /**
       * The imported file's name (not its path).
       */
      file_name: string;
      kind: "imported";
    };
/**
 * The judgment of a result, or of one check.
 *
 * Ordered by severity: `Pass < Warn < Fail`.
 */
export type Verdict = "pass" | "warn" | "fail";
export type DeleteRunReply = RunInfo[];
/**
 * The outcome of one image's detection.
 */
export type DetectionOutcome =
  | {
      status: "detected";
    }
  | {
      /**
       * The detector's reason, for a reader.
       */
      reason: string;
      status: "not_found";
    }
  | {
      /**
       * Features whose pixel repeats an earlier feature's.
       */
      repeated_pixels: number;
      /**
       * Features whose target point repeats an earlier feature's.
       */
      repeated_points: number;
      status: "ambiguous";
    }
  | {
      status: "filtered";
    };
/**
 * Why a point candidate was left out.
 */
export type PointRejection =
  | {
      kind: "unlabelled";
      /**
       * The corner detector's response.
       */
      strength: number;
    }
  | {
      kind: "outside_board";
    }
  | {
      /**
       * The detector's confidence in the centre, in `[0, 1]`.
       */
      confidence: number;
      kind: "unanchored";
    }
  | {
      /**
       * The detector's confidence in the centre, in `[0, 1]`.
       */
      confidence: number;
      kind: "uncorrected_center";
    }
  | {
      kind: "unlocated";
      /**
       * The ChESS response.
       */
      strength: number;
    };
/**
 * Overlay data of one target kind.
 */
export type TargetDetail =
  | (ChessboardDetail & {
      kind: "chessboard";
    })
  | (CharucoDetail & {
      kind: "charuco";
    })
  | (PuzzleboardDetail & {
      kind: "puzzleboard";
    })
  | (RinggridDetail & {
      kind: "ringgrid";
    });
/**
 * Which estimator produced a ring marker's centre.
 */
export type RingCenter = "outer_ellipse" | "projective" | "photometric";
/**
 * What the cache holds of one camera's image.
 */
export type ImageDetectionState =
  | {
      kind: "not_detected";
    }
  | {
      features: number;
      kind: "detected";
      outcome?: DetectionOutcome | null;
    }
  | {
      error: StudioError;
      kind: "failed";
    };
/**
 * Where a run's export came from.
 */
export type RunOrigin =
  | {
      kind: "calibrated";
    }
  | {
      kind: "imported";
    }
  | {
      kind: "unrecorded";
    }
  | {
      kind: "unreadable";
      message: string;
    };
/**
 * A device, or every device of a product (a device type).
 */
export type DeviceSelector =
  | {
      id: string;
      kind: "device";
      product?: string | null;
    }
  | {
      kind: "type";
      product: string;
    };
/**
 * What a parameter belongs to.
 */
export type SeriesGroup =
  | ("intrinsics" | "projection" | "distortion" | "sensor")
  | "mount"
  | "handeye"
  | "laser_plane";
/**
 * What a series' σ is of.
 */
export type SigmaBasis = "value" | "perturbation";
/**
 * The spread of the values across the runs: the library's aggregate of
 * the seeds of the runs that make one.
 */
export type SeriesStatistics =
  | {
      /**
       * The runs that make no seed, and why.
       */
      left_out: LeftOutRun[];
      /**
       * What only some of the runs have, left out of the spread.
       */
      omitted: string[];
      /**
       * The runs aggregated, as positions in `runs`.
       */
      runs: number[];
      /**
       * Each value's values, median, 1.4826·MAD, min and max, in the
       * library's order and with its labels.
       */
      spread: SeedSpread[];
      status: "available";
    }
  | {
      left_out: LeftOutRun[];
      reason: StudioError;
      status: "unavailable";
    };
export type EntryKind = "dir" | "file";
export type DisparityEvent = null;
/**
 * What happened.
 */
export type EventBody =
  | (JobEvent & {
      kind: "job";
    })
  | {
      /**
       * The project folder.
       */
      dir: string;
      kind: "project_changed";
    };
/**
 * Where a job is in its life.
 */
export type JobState =
  | {
      kind: "queued";
      position: number;
    }
  | {
      kind: "running";
    }
  | {
      kind: "done";
      output: unknown;
    }
  | {
      error: StudioError;
      kind: "failed";
    }
  | {
      kind: "cancelled";
    };
/**
 * What a frame depicts, distinguishing target images from laser-on images.
 *
 * Laser problem types capture two images per `(view, camera)` slot: one of
 * the calibration target and one with the laser line on. Both can appear in
 * the same [`ImageManifest`], discriminated by [`FrameRef::kind`].
 *
 * Serialized in `snake_case`; absent in JSON means [`FrameKind::Target`],
 * which keeps exports without laser frames byte-stable and forward-readable.
 */
export type FrameKind = "target" | "laser";
/**
 * The estimated noise level of one kind of residual.
 */
export type ResidualNoise = {
  /**
   * The camera, for a result that estimates each camera's noise apart
   * (the rig laserline, which solves each camera's plane on its own);
   * `None` for one level shared by every camera.
   */
  camera?: number | null;
  /**
   * Number of scalar residuals of this kind.
   */
  count: number;
  /**
   * The kind of residual.
   */
  kind: ResidualKind;
} & ResidualNoise1;
/**
 * A kind of residual, which sets its unit.
 */
export type ResidualKind =
  | "reprojection"
  | "laser_plane"
  | "laser_line"
  | {
      custom: string;
    };
export type ResidualNoise1 =
  | {
      sigma: number;
    }
  | {
      sigma0: number;
    };
/**
 * A group of a result's shared parameters that is likely to scatter alike.
 * Its order is the order of the groups in
 * [`ParameterCovariance::view_scatter_groups`].
 */
export type ParameterGroup2 = "camera" | "rig_extrinsics" | "hand_eye" | "laser_plane";
/**
 * What a seed is made from.
 */
export type SeedFrom =
  | {
      kind: "run";
      run: RunRef;
    }
  | {
      kind: "runs";
      runs: RunRef[];
    }
  | {
      devices: DeviceKey[];
      kind: "units";
    };
export type FetchSampleEvent = null;
export type ForgetRecentReply = string[];
/**
 * A hand-eye calibration's solution: the hand-eye of its mode and the pose
 * of the static target in the frame that mode fixes it in.
 *
 * Each mode holds exactly the two poses it estimates, so a value with the
 * wrong pose for its mode cannot be written or read. The hand-eye
 * estimates' parameters and the rig hand-eye exports carry it. In JSON it
 * is internally tagged by `mode`:
 *
 * ```json
 * {"mode": "eye_in_hand", "gripper_se3_rig": {…}, "base_se3_target": {…}}
 * ```
 */
export type HandeyeSolution =
  | {
      /**
       * The target's pose in the robot's base frame (`base_se3_target`).
       */
      base_se3_target: Iso3Schema;
      /**
       * The rig's pose on the gripper (`gripper_se3_rig`, rig frame →
       * gripper frame).
       */
      gripper_se3_rig: Iso3Schema;
      mode: "eye_in_hand";
    }
  | {
      /**
       * The target's pose on the gripper (`gripper_se3_target`).
       */
      gripper_se3_target: Iso3Schema;
      mode: "eye_to_hand";
      /**
       * The base's pose in the rig (`rig_se3_base`, base frame → rig
       * frame).
       */
      rig_se3_base: Iso3Schema;
    };
/**
 * The uncertainty of a result's estimated parameters.
 */
export type Uncertainty =
  | (ParameterCovariance & {
      status: "available";
    })
  | {
      /**
       * Why the covariance is not available.
       */
      reason: UncertaintyUnavailable;
      status: "unavailable";
    };
/**
 * What a listing shows.
 */
export type Show = "all" | "dirs";
export type ListJobsReply = JobInfo[];
export type ListRunsReply = RunInfo[];
/**
 * The unit of a measured value.
 */
export type Unit = "pixel" | "fraction" | "ratio" | "sigma" | "correlation" | "metre";
/**
 * What a long-running call reports to its observer.
 *
 * In JSON the variant is the `kind` field:
 * `{"kind": "iteration", "iter": 3, "max_iters": 100, "cost": 12.5}`.
 */
export type Progress =
  | {
      /**
       * Target images done so far, `1..=total`.
       */
      done: number;
      kind: "detection";
      /**
       * Target images to detect, over every camera.
       */
      total: number;
    }
  | {
      /**
       * Laser images done so far, `1..=total`.
       */
      done: number;
      kind: "laser_extraction";
      /**
       * Laser images to extract, over every camera.
       */
      total: number;
    }
  | {
      kind: "step";
      /**
       * The step's name.
       */
      name: string;
    }
  | {
      /**
       * The objective after the iteration, `½ Σᵢ ρᵢ(‖rᵢ‖²)` (the
       * convention of a solve report's `final_cost`).
       */
      cost: number;
      /**
       * The iteration, `1..=max_iters`.
       */
      iter: number;
      kind: "iteration";
      /**
       * The solve's iteration budget.
       */
      max_iters: number;
    };
/**
 * Two runs' calibrations of a camera compared over its image, or why they
 * are not (see `projection_difference_map`).
 */
export type ProjectionDifferenceMap =
  | {
      /**
       * The camera's id.
       */
      camera: string;
      /**
       * How the other camera's frame was aligned.
       */
      compensation: Compensation;
      /**
       * Nodes in the fit (`fitted` is 1).
       */
      fit_nodes: number;
      grid: MapGrid;
      /**
       * The largest `magnitude` over the fitted nodes, px.
       */
      max_fit_px: number;
      /**
       * The largest `magnitude` over every node with a value, px.
       */
      max_valid_px: number;
      plane: MapPlane;
      /**
       * The root mean square of `magnitude` over the fitted nodes, px.
       */
      rms_fit_px: number;
      /**
       * The root mean square over every node with a value, px.
       */
      rms_valid_px: number;
      /**
       * The angle of the compensating rotation, degrees.
       */
      rotation_deg: number;
      status: "compared";
      /**
       * Nodes where both cameras have a value.
       */
      valid_nodes: number;
    }
  | {
      camera: string;
      reason: ProjectionUnavailable;
      status: "unavailable";
    };
/**
 * A camera's projection σ on the maps' grid, or why it has none.
 */
export type ProjectionSigmaMap =
  | {
      camera: number;
      grid: MapGrid;
      plane: MapPlane;
      status: "available";
    }
  | {
      camera: number;
      reason: SigmaUnavailable;
      status: "unavailable";
    };
export type RecentProjectsReply = string[];
/**
 * Why a stated relation does not hold.
 */
export type RefusalReason = "shared_features" | "not_a_subset" | "configurations_differ";
export type ResolveConfigReply = unknown;
/**
 * Parts of a [`RobotPoseSigma`]: its rotation, its translation or both.
 */
export type RobotSigmaParts = "rotation" | "translation" | "both";
/**
 * The solution of a single-camera hand-eye calibration: the hand-eye of its
 * mode and the pose of the static target in the frame that mode fixes it in.
 *
 * Each mode holds exactly the two poses it estimates, so an export with the
 * wrong pose for its mode cannot be written or read. It is the rig
 * solution ([`HandeyeSolution`](crate::common::HandeyeSolution)) of a rig
 * that is the camera, with the camera named where the rig is. In JSON it is
 * internally tagged by `mode`:
 *
 * ```json
 * {"mode": "eye_in_hand", "gripper_se3_cam": {…}, "base_se3_target": {…}}
 * ```
 */
export type SingleCamHandeyeSolution =
  | {
      /**
       * The target's pose in the robot's base frame (`base_se3_target`).
       */
      base_se3_target: Iso3Schema;
      /**
       * The camera's pose on the gripper (`gripper_se3_cam`, camera
       * frame → gripper frame).
       */
      gripper_se3_cam: Iso3Schema;
      mode: "eye_in_hand";
    }
  | {
      /**
       * The base's pose in the camera (`cam_se3_base`, base frame →
       * camera frame).
       */
      cam_se3_base: Iso3Schema;
      /**
       * The target's pose on the gripper (`gripper_se3_target`).
       */
      gripper_se3_target: Iso3Schema;
      mode: "eye_to_hand";
    };
export type UndistortPointsReply = ([number, number] | null)[];

export interface StudioApiTypes {
  AddRootArgs?: AddRootArgs;
  Bandwidth?: Bandwidth;
  BandwidthSelection?: BandwidthSelection;
  BendDifference?: BendDifference;
  BlobQuery?: BlobQuery;
  BlobRef?: BlobRef;
  BlurShift?: BlurShift;
  BlurShiftConfig?: BlurShiftConfig;
  CalibrateArgs?: CalibrateArgs;
  CalibratedRun?: CalibratedRun;
  CalibrationConfig?: CalibrationConfig;
  CalibrationSnap?: CalibrationSnap;
  CameraConfig?: CameraConfig;
  CameraDifference?: CameraDifference;
  CameraEvidence?: CameraEvidence;
  CameraFix?: CameraFix;
  CameraModelSpec?: CameraModelSpec;
  CameraOverride?: CameraOverride;
  CameraParameter?: CameraParameter;
  CameraParameterSet?: CameraParameterSet;
  CameraParameterValuesArgs?: CameraParameterValuesArgs;
  CameraParameters?: CameraParameters;
  CameraParams?: CameraParams;
  CameraRms?: CameraRms;
  CameraSource?: CameraSource;
  CameraStats?: CameraStats;
  CameraSummary?: CameraSummary;
  CancelJobArgs?: CancelJobArgs;
  CellStats?: CellStats;
  CenterOfMassRefinerSpec?: CenterOfMassRefinerSpec;
  CharucoDetail?: CharucoDetail;
  CheckKind?: CheckKind;
  CheckStatus?: CheckStatus;
  ChessCornersDetectorSpec?: ChessCornersDetectorSpec;
  ChessboardDetail?: ChessboardDetail;
  CombinationTerm?: CombinationTerm;
  CompareRunsArgs?: CompareRunsArgs;
  CompareRunsOptions?: CompareRunsOptions;
  Compensation?: Compensation;
  ConfigChange?: ConfigChange;
  ConfigFormArgs?: ConfigFormArgs;
  ConfigPatch?: ConfigPatch;
  ConfigPatchArgs?: ConfigPatchArgs;
  ConfigState?: ConfigState;
  CornerCovarianceSpec?: CornerCovarianceSpec;
  CornerDefaults?: CornerDefaults;
  CornerDetail?: CornerDetail;
  CornerQuality?: CornerQuality;
  CornerRefinerSpec?: CornerRefinerSpec;
  CornerStrategySpec?: CornerStrategySpec;
  CovarianceStatus?: CovarianceStatus;
  CoverThickness?: CoverThickness;
  CreateProjectArgs?: CreateProjectArgs;
  CrossingLimits?: CrossingLimits;
  DataOverlap?: DataOverlap;
  DataRelation?: DataRelation;
  DatasetForm?: DatasetForm;
  DatasetFormArgs?: DatasetFormArgs;
  DatasetManifest?: DatasetManifest;
  DatasetSource?: DatasetSource;
  DatasetSpec?: DatasetSpec;
  DatasetState?: DatasetState;
  DeleteRunArgs?: DeleteRunArgs;
  DeleteRunReply?: DeleteRunReply;
  DetectAllArgs?: DetectAllArgs;
  DetectPreviewArgs?: DetectPreviewArgs;
  DetectProgress?: DetectProgress;
  DetectionDetail?: DetectionDetail;
  DetectionDetailArgs?: DetectionDetailArgs;
  DetectionOutcome?: DetectionOutcome;
  DetectionOverview?: DetectionOverview;
  DetectionOverviewArgs?: DetectionOverviewArgs;
  DetectorDefaults?: DetectorDefaults;
  DetectorSpec?: DetectorSpec;
  DeviceHistories?: DeviceHistories;
  DeviceHistoryArgs?: DeviceHistoryArgs;
  DeviceHistoryView?: DeviceHistoryView;
  DeviceIdentity?: DeviceIdentity;
  DeviceKey?: DeviceKey;
  DeviceOptimizeConfig?: DeviceOptimizeConfig;
  DeviceRunRow?: DeviceRunRow;
  DeviceSeed?: DeviceSeed;
  DeviceSelector?: DeviceSelector;
  DeviceSeries?: DeviceSeries;
  DeviceSeriesArgs?: DeviceSeriesArgs;
  DeviceSeriesSet?: DeviceSeriesSet;
  DifferenceTest?: DifferenceTest;
  DirEntry?: DirEntry;
  DirListing?: DirListing;
  DisparityArgs?: DisparityArgs;
  DisparityEvent?: DisparityEvent;
  DisparityMetrics?: DisparityMetrics;
  DisparityParams?: DisparityParams;
  DisparityResult?: DisparityResult;
  DistortionKind?: DistortionKind;
  DistortionMap?: DistortionMap;
  DistortionMapArgs?: DistortionMapArgs;
  DistortionParams?: DistortionParams;
  DraftLaserProjectArgs?: DraftLaserProjectArgs;
  EdgeBitDetail?: EdgeBitDetail;
  EllipseDetail?: EllipseDetail;
  EntryKind?: EntryKind;
  EpipolarOverlay?: EpipolarOverlay;
  EpipolarOverlayArgs?: EpipolarOverlayArgs;
  EpipolarOverlayUndistortedArgs?: EpipolarOverlayUndistortedArgs;
  ErrorKind?: ErrorKind;
  EventBody?: EventBody;
  ExclusionChanges?: ExclusionChanges;
  Exclusions?: Exclusions;
  ExportDiagnostics?: ExportDiagnostics;
  ExportSeedArgs?: ExportSeedArgs;
  ExportedSeed?: ExportedSeed;
  Feature?: Feature;
  FeatureBlur?: FeatureBlur;
  FeatureExclusion?: FeatureExclusion;
  FeatureResidualHistogram?: FeatureResidualHistogram;
  FetchSampleArgs?: FetchSampleArgs;
  FetchSampleEvent?: FetchSampleEvent;
  FirstPass?: FirstPass;
  FirstPassCamera?: FirstPassCamera;
  ForgetRecentArgs?: ForgetRecentArgs;
  ForgetRecentReply?: ForgetRecentReply;
  FormSchema?: FormSchema;
  FrameKind?: FrameKind;
  FrameRef?: FrameRef;
  FxFyCxCy?: FxFyCxCy;
  GroupScatter?: GroupScatter;
  HandeyeInitConfig?: HandeyeInitConfig;
  HandeyeMethod?: HandeyeMethod;
  HandeyeMode?: HandeyeMode;
  HandeyeOptimizeConfig?: HandeyeOptimizeConfig;
  HandeyeSolution?: HandeyeSolution;
  ImageDetection?: ImageDetection;
  ImageDetectionState?: ImageDetectionState;
  ImageExclusion?: ImageExclusion;
  ImageManifest?: ImageManifest;
  ImageNoiseSpec?: ImageNoiseSpec;
  ImagePattern?: ImagePattern;
  ImageQuery?: ImageQuery;
  ImportExportArgs?: ImportExportArgs;
  InputDigest?: InputDigest;
  IntrinsicsInitConfig?: IntrinsicsInitConfig;
  IntrinsicsOptimizeConfig?: IntrinsicsOptimizeConfig;
  Iso3Schema?: Iso3Schema;
  JobEvent?: JobEvent;
  JobInfo?: JobInfo;
  JobState?: JobState;
  JobStatusArgs?: JobStatusArgs;
  JointOptimizeConfig?: JointOptimizeConfig;
  JointTest?: JointTest;
  LaserBend?: LaserBend;
  LaserCrossing?: LaserCrossing;
  LaserDraftCamera?: LaserDraftCamera;
  LaserExtractionSpec?: LaserExtractionSpec;
  LaserFeatureResidual?: LaserFeatureResidual;
  LaserFramePairing?: LaserFramePairing;
  LaserLineTrace?: LaserLineTrace;
  LaserPlane?: LaserPlane;
  LaserProjectDraft?: LaserProjectDraft;
  LaserScanAxis?: LaserScanAxis;
  LaserScatter?: LaserScatter;
  LaserShape?: LaserShape;
  LaserSnapArgs?: LaserSnapArgs;
  LaserlineDeviceConfig?: LaserlineDeviceConfig;
  LaserlineDeviceExport?: LaserlineDeviceExport;
  LaserlineResidualType?: LaserlineResidualType;
  LaserlineStats?: LaserlineStats;
  LeftOutImage?: LeftOutImage;
  LeftOutRun?: LeftOutRun;
  LensFallback?: LensFallback;
  LibraryListing?: LibraryListing;
  ListDirArgs?: ListDirArgs;
  ListJobsArgs?: ListJobsArgs;
  ListJobsReply?: ListJobsReply;
  ListRunsArgs?: ListRunsArgs;
  ListRunsReply?: ListRunsReply;
  MapGrid?: MapGrid;
  MapPlane?: MapPlane;
  MarkerDetail?: MarkerDetail;
  Measurement?: Measurement;
  NoTest?: NoTest;
  ObjectSnap?: ObjectSnap;
  ObjectSnapArgs?: ObjectSnapArgs;
  OpenProjectArgs?: OpenProjectArgs;
  ParameterComparison?: ParameterComparison;
  ParameterCovariance?: ParameterCovariance;
  ParameterDifference?: ParameterDifference;
  ParameterGroup?: ParameterGroup;
  ParameterGroup2?: ParameterGroup2;
  ParameterSeries?: ParameterSeries;
  ParameterSigma?: ParameterSigma;
  PerFeatureResiduals?: PerFeatureResiduals;
  PixelRect?: PixelRect;
  PlanarIntrinsicsConfig?: PlanarIntrinsicsConfig;
  PlanarIntrinsicsExport?: PlanarIntrinsicsExport;
  PlanarOptimizeConfig?: PlanarOptimizeConfig;
  PlaneChannel?: PlaneChannel;
  PlaneDifference?: PlaneDifference;
  PlaneOptimizeConfig?: PlaneOptimizeConfig;
  PlaneParameter?: PlaneParameter;
  PointRejection?: PointRejection;
  PoseAveraging?: PoseAveraging;
  PoseColumnMap?: PoseColumnMap;
  PoseConvention?: PoseConvention;
  PoseDifference?: PoseDifference;
  PosePairing?: PosePairing;
  PoseParameter?: PoseParameter;
  PoseRef?: PoseRef;
  ProblemKind?: ProblemKind;
  Progress?: Progress;
  ProjectDigest?: ProjectDigest;
  ProjectEntry?: ProjectEntry;
  ProjectSpec?: ProjectSpec;
  ProjectView?: ProjectView;
  ProjectViews?: ProjectViews;
  ProjectViewsArgs?: ProjectViewsArgs;
  ProjectionComparison?: ProjectionComparison;
  ProjectionDifferenceMap?: ProjectionDifferenceMap;
  ProjectionDifferenceMapArgs?: ProjectionDifferenceMapArgs;
  ProjectionKind?: ProjectionKind;
  ProjectionParams?: ProjectionParams;
  ProjectionSigmaMap?: ProjectionSigmaMap;
  ProjectionSigmaMapArgs?: ProjectionSigmaMapArgs;
  ProjectionUnavailable?: ProjectionUnavailable;
  ProjectionUncertainty?: ProjectionUncertainty;
  ProjectionUncertaintyArgs?: ProjectionUncertaintyArgs;
  PuzzleboardDecode?: PuzzleboardDecode;
  PuzzleboardDetail?: PuzzleboardDetail;
  QualityCheck?: QualityCheck;
  QualityReport?: QualityReport;
  QualityThresholds?: QualityThresholds;
  RadonLocatorDefaults?: RadonLocatorDefaults;
  RadonLocatorSpec?: RadonLocatorSpec;
  ReadManifestArgs?: ReadManifestArgs;
  RecentProjectsArgs?: RecentProjectsArgs;
  RecentProjectsReply?: RecentProjectsReply;
  RefinerDefaults?: RefinerDefaults;
  RefusalReason?: RefusalReason;
  RejectReason?: RejectReason;
  RejectedMarker?: RejectedMarker;
  RejectedPoint?: RejectedPoint;
  RelationRefusal?: RelationRefusal;
  RemoveRootArgs?: RemoveRootArgs;
  ReportQuery?: ReportQuery;
  ReprojectionStats?: ReprojectionStats;
  ResidualKind?: ResidualKind;
  ResidualMap?: ResidualMap;
  ResidualMapArgs?: ResidualMapArgs;
  ResidualMapOptions?: ResidualMapOptions;
  ResidualNoise?: ResidualNoise;
  ResidualRecords?: ResidualRecords;
  ResidualRecordsArgs?: ResidualRecordsArgs;
  ResidualStats?: ResidualStats;
  ResidualStatsArgs?: ResidualStatsArgs;
  ResolveConfigArgs?: ResolveConfigArgs;
  ResolveConfigReply?: ResolveConfigReply;
  RigConfig?: RigConfig;
  RigExtrinsicsConfig?: RigExtrinsicsConfig;
  RigExtrinsicsExport?: RigExtrinsicsExport;
  RigHandeyeConfig?: RigHandeyeConfig;
  RigHandeyeExport?: RigHandeyeExport;
  RigHandeyeLaserlineConfig?: RigHandeyeLaserlineConfig;
  RigHandeyeLaserlineExport?: RigHandeyeLaserlineExport;
  RigHandeyeLaserlinePerCamStats?: RigHandeyeLaserlinePerCamStats;
  RigLaserlineDeviceConfig?: RigLaserlineDeviceConfig;
  RigLaserlineDeviceExport?: RigLaserlineDeviceExport;
  RingCenter?: RingCenter;
  RingDetail?: RingDetail;
  RinggridCenterSpec?: RinggridCenterSpec;
  RinggridCodingSpec?: RinggridCodingSpec;
  RinggridCovarianceSpec?: RinggridCovarianceSpec;
  RinggridDefaults?: RinggridDefaults;
  RinggridDetail?: RinggridDetail;
  RinggridDetectorSpec?: RinggridDetectorSpec;
  RinggridDistortionAwareSpec?: RinggridDistortionAwareSpec;
  RinggridLatticeSpec?: RinggridLatticeSpec;
  RobotPoseConfig?: RobotPoseConfig;
  RobotPoseFormat?: RobotPoseFormat;
  RobotPosePairing?: RobotPosePairing;
  RobotPoseSigma?: RobotPoseSigma;
  RobotPoseSource?: RobotPoseSource;
  RobotRefinement?: RobotRefinement;
  RobotSigmaParts?: RobotSigmaParts;
  RobustLoss?: RobustLoss;
  RootFolder?: RootFolder;
  RotationFormat?: RotationFormat;
  RunComparison?: RunComparison;
  RunDifference?: RunDifference;
  RunEvidence?: RunEvidence;
  RunExport?: RunExport;
  RunExportArgs?: RunExportArgs;
  RunInfo?: RunInfo;
  RunInfoArgs?: RunInfoArgs;
  RunInputs?: RunInputs;
  RunNotes?: RunNotes;
  RunOrigin?: RunOrigin;
  RunQualityArgs?: RunQualityArgs;
  RunRecord?: RunRecord;
  RunRef?: RunRef;
  RunSeed?: RunSeed;
  RunSeedUse?: RunSeedUse;
  RunSide?: RunSide;
  RunSource?: RunSource;
  RunState?: RunState;
  RunSummary?: RunSummary;
  SaddlePointDefaults?: SaddlePointDefaults;
  SaddlePointRefinerSpec?: SaddlePointRefinerSpec;
  SampleInfo?: SampleInfo;
  SampleProject?: SampleProject;
  SaveProjectArgs?: SaveProjectArgs;
  ScanFailure?: ScanFailure;
  ScanLibraryArgs?: ScanLibraryArgs;
  ScheimpflugParams?: ScheimpflugParams;
  SecondOrderError?: SecondOrderError;
  SeedCamera?: SeedCamera;
  SeedFrom?: SeedFrom;
  SeedHandeye?: SeedHandeye;
  SeedLens?: SeedLens;
  SeedPreview?: SeedPreview;
  SeedPreviewArgs?: SeedPreviewArgs;
  SeedRun?: SeedRun;
  SeedSource?: SeedSource;
  SeedSpread?: SeedSpread;
  SensorKind?: SensorKind;
  SensorParams?: SensorParams;
  SeriesGroup?: SeriesGroup;
  SeriesPoint?: SeriesPoint;
  SeriesRun?: SeriesRun;
  SeriesStatistics?: SeriesStatistics;
  ServerEvent?: ServerEvent;
  ServerInfo?: ServerInfo;
  ServerInfoArgs?: ServerInfoArgs;
  SetProjectSeedArgs?: SetProjectSeedArgs;
  SetRunNotesArgs?: SetRunNotesArgs;
  ShapeDifference?: ShapeDifference;
  Show?: Show;
  SigmaBasis?: SigmaBasis;
  SigmaUnavailable?: SigmaUnavailable;
  SingleCamHandeyeConfig?: SingleCamHandeyeConfig;
  SingleCamHandeyeExport?: SingleCamHandeyeExport;
  SingleCamHandeyeOptimizeConfig?: SingleCamHandeyeOptimizeConfig;
  SingleCamHandeyeSolution?: SingleCamHandeyeSolution;
  SnapImage?: SnapImage;
  SnapLine?: SnapLine;
  SniffAlternative?: SniffAlternative;
  SniffFolderArgs?: SniffFolderArgs;
  SniffedFolder?: SniffedFolder;
  SolverBackend?: SolverBackend;
  SolverConfig?: SolverConfig;
  StudioError?: StudioError;
  TargetConfig?: TargetConfig;
  TargetCover?: TargetCover;
  TargetCoverSpec?: TargetCoverSpec;
  TargetDetail?: TargetDetail;
  TargetFeatureResidual?: TargetFeatureResidual;
  TargetSpec?: TargetSpec;
  TransformConvention?: TransformConvention;
  TranslationUnits?: TranslationUnits;
  Uncertainty?: Uncertainty;
  UncertaintyUnavailable?: UncertaintyUnavailable;
  UndistortPointsArgs?: UndistortPointsArgs;
  UndistortPointsReply?: UndistortPointsReply;
  UndistortedImageQuery?: UndistortedImageQuery;
  Unit?: Unit;
  UnmatchedCornerSpec?: UnmatchedCornerSpec;
  UnpairedLaserFrameRef?: UnpairedLaserFrameRef;
  UnrecordedRun?: UnrecordedRun;
  UsedImage?: UsedImage;
  UserPath?: UserPath;
  Verdict?: Verdict;
  ViewCovariance?: ViewCovariance;
  ViewDetections?: ViewDetections;
  ViewExclusion?: ViewExclusion;
  ViewRef?: ViewRef;
  ViewRow?: ViewRow;
  ViewStats?: ViewStats;
}
/**
 * Add the folder `path` to the root folders (the desktop: the folder the
 * user picked in the native dialog, the one act that grants a folder).
 * `roots_fixed` on a server.
 */
export interface AddRootArgs {
  path: UserPath;
}
/**
 * The bend of a laser's sheet
 * ([`LaserBend`](vision_calibration_core::LaserBend)) in two runs. A plane
 * without a bend counts as exactly flat.
 */
export interface BendDifference {
  /**
   * `other − reference`, radians.
   */
  delta_rad: number;
  /**
   * The other run's bend, its plane's sign matched to the reference's
   * normal, radians; `None` for a plane without one.
   */
  other_rad?: number | null;
  /**
   * `delta_rad` over the reference's σ of the bend. Not a test.
   */
  over_reference_sigma?: number | null;
  /**
   * The reference's bend, radians; `None` for a plane without one.
   */
  reference_rad?: number | null;
  /**
   * The test of the difference, when the data relation supports one;
   * between two runs that both estimated a bend.
   */
  test: DifferenceTest;
}
/**
 * The blob `id` a command made (a value plane, raw floats, a PNG).
 * `blob_expired` once the store has evicted it: run the command again.
 */
export interface BlobQuery {
  id: string;
}
/**
 * A blob a command made: fetch it from the `blob` resource with its id.
 */
export interface BlobRef {
  id: string;
  /**
   * Its length in bytes.
   */
  len: number;
  /**
   * `application/x-vam1` (a value plane), `application/x-f32` (raw
   * little-endian floats), `image/png`, …
   */
  media_type: string;
}
/**
 * The shift of a feature's observed centre per pixel of its blur width:
 * a feature of blur width `σ` px is observed `σ·(u, v)` px from the
 * projection of its target point.
 *
 * Dimensionless (pixels of shift per pixel of blur). Finite by
 * construction.
 *
 * # Example
 *
 * ```
 * use vision_calibration_core::BlurShift;
 *
 * let shift = BlurShift::new(0.01, -0.12).unwrap();
 * assert_eq!(shift.shift_px(2.0), [0.02, -0.24]);
 * assert!(BlurShift::new(f64::NAN, 0.0).is_err());
 * ```
 */
export interface BlurShift {
  /**
   * Shift along the image `u` axis per pixel of blur width.
   */
  u: number;
  /**
   * Shift along the image `v` axis per pixel of blur width.
   */
  v: number;
}
/**
 * The blur shift of a target's features: each feature's observed centre
 * moves by `σ·c` with its blur width `σ`, `c` estimated per camera; see
 * [`TargetConfig::blur_shift`].
 *
 * In JSON / TOML: `{}`. It has no options yet.
 */
export interface BlurShiftConfig {}
/**
 * Calibrate the project as it is on disk and write the run as its next
 * `runs/run-NNN/` (export, quality report, record, the HTML report, and
 * `notes` when given). `config_patch` changes the configuration for this
 * run only, over the project's, and is recorded with it; `redetect`
 * detects every image again instead of reading the detection cache. Every
 * file the project names must lie inside a root. Its events are the
 * library's progress reports; a cancelled run writes nothing and ends the
 * job `cancelled`.
 */
export interface CalibrateArgs {
  config_patch?: ConfigPatch;
  /**
   * The project folder.
   */
  dir: UserPath;
  notes?: RunNotes;
  redetect?: boolean;
}
/**
 * Changes to a workflow's default configuration: what the patch names
 * replaces the default, what it leaves out keeps it.
 *
 * A patch is keyed like the problem's own config, a table of its fields
 * (`{"solver": {"max_iters": 20}}`, or in TOML `solver.max_iters = 20`),
 * not the tagged `{"topology": …, "config": …}` form of
 * [`CalibrationConfig`]. It applies by one rule: two tables merge key by
 * key, and any other value (a number, a string, a list, `null`) replaces
 * what it lands on. [`CalibrationConfig::patched`] applies a patch to the
 * defaults of a topology and checks the result; a field the workflow does
 * not have is an error there, so a misspelt name never passes silently.
 *
 * TOML has no `null`, so a patch read from TOML cannot set an optional
 * field back to none; JSON can.
 *
 * The patch serializes as its table, with the keys of every table sorted.
 *
 * ```
 * use vision_calibration_dataset::ProblemKind;
 * use vision_calibration_pipeline::dataset_runner::{CalibrationConfig, ConfigPatch};
 *
 * let patch = ConfigPatch::from_toml_str("solver.max_iters = 20")?;
 * let config = CalibrationConfig::patched(ProblemKind::PlanarIntrinsics, &patch)?;
 * let CalibrationConfig::PlanarIntrinsics(planar) = &config else {
 *     unreachable!("the patch applies to the topology's own config");
 * };
 * assert_eq!(planar.solver.max_iters, 20);
 * // The smallest patch that makes the configuration from the defaults.
 * assert_eq!(ConfigPatch::from_config(&config), patch);
 * # Ok::<(), vision_calibration_pipeline::Error>(())
 * ```
 */
export interface ConfigPatch {
  [k: string]: unknown;
}
/**
 * What a person notes on a run, `notes.json`: the only file of a run that
 * changes after it is written.
 */
export interface RunNotes {
  /**
   * A short name for the run.
   */
  label?: string | null;
  /**
   * Free text.
   */
  notes?: string | null;
  /**
   * Whether the run is marked as one to keep.
   */
  starred?: boolean;
}
/**
 * A run the project calibrated: its inputs, their digest and what the
 * detection kept.
 */
export interface CalibratedRun {
  /**
   * The digest of the inputs.
   */
  digest: InputDigest;
  /**
   * How long the run took, milliseconds; for display only.
   */
  duration_ms: number;
  /**
   * The first calibration of a distortion-aware run
   * (`detector.ringgrid.distortion_aware`): each camera's lens and
   * whether the second pass re-detected its images through it. Absent
   * for any other run.
   */
  first_pass?: FirstPass | null;
  /**
   * Each image the calibration used, one per frame of the export's image
   * manifest and in its order, with the hash of its content: what tells
   * whether two runs share observations. Empty in a run written before
   * it was recorded.
   */
  images?: UsedImage[];
  /**
   * What the run was given.
   */
  inputs: RunInputs;
  /**
   * The images left out, rejected by the screening or excluded.
   */
  left_out: LeftOutImage[];
  /**
   * Whether every image was detected again rather than read from the
   * detection cache.
   */
  redetected: boolean;
  /**
   * Views the dataset's images formed before screening.
   */
  total_views: number;
  /**
   * Feature exclusions whose points matched no feature of the detection
   * they were applied to, with those points only. An image left out
   * before its features were screened is listed in `left_out` instead.
   */
  unmatched_exclusions?: FeatureExclusion[];
  /**
   * Views that entered the calibration.
   */
  usable_views: number;
}
/**
 * The digest of a calibrated run's inputs: each `sha256:<hex>` of the
 * canonical JSON (keys sorted) of what it covers.
 *
 * Two runs with equal `inputs` digests, by the same library version, have
 * byte-identical `export.json` and `quality.json`. The data root's
 * location is not part of any digest: a dataset moved whole keeps them.
 * A run without a seed has no `seed` digest, and its `inputs` digest is
 * the one it would have had before seeds were recorded.
 */
export interface InputDigest {
  /**
   * The resolved configuration.
   */
  config: string;
  /**
   * The manifest, and the content of the files it names other than
   * images (the robot pose file, the upstream calibration).
   */
  dataset: string;
  /**
   * The sorted set of detection cache keys the run read or wrote: each
   * image's content, its detector and detector configuration and the
   * detector's version.
   */
  detections: string;
  /**
   * The exclusions, notes left out, each list sorted and without
   * repeats.
   */
  exclusions: string;
  /**
   * Over the others, in their order here: the five, and `seed` when the
   * run had one.
   */
  inputs: string;
  /**
   * The quality thresholds.
   */
  quality: string;
  /**
   * The seed's values ([`RunSeed::value`]), when the run started from
   * one; where they were read from is not part of it.
   */
  seed?: string | null;
}
/**
 * The first calibration of a distortion-aware run
 * (`detector.ringgrid.distortion_aware`): each camera's calibration, and
 * whether the second pass re-detected its images through it.
 */
export interface FirstPass {
  /**
   * Each camera, in camera order.
   */
  cameras: FirstPassCamera[];
  /**
   * Why the second calibration failed, when it did. The run's result is
   * then this first calibration, from every camera's plain detections:
   * a failed second pass never loses a run that succeeded. `None` when
   * the second calibration is the result, or was not run (every camera
   * fell back).
   */
  second_pass_error?: string | null;
}
/**
 * One camera of a [`FirstPass`].
 */
export interface FirstPassCamera {
  /**
   * Why its images were not re-detected through `lens`, so the second
   * calibration used its plain detections; `None` when they were (and
   * then the result used them unless the second pass failed:
   * [`FirstPass::detection_lens`]).
   */
  fallback?: LensFallback | null;
  /**
   * Its features in the first calibration.
   */
  features: number;
  /**
   * The camera the first calibration gave: the lens its images are
   * re-detected through.
   */
  lens: CameraParams;
  /**
   * The root-mean-square reprojection error of those features, pixels;
   * `None` without residuals.
   */
  rms_px?: number | null;
}
/**
 * Serializable camera parameters for building a runtime model.
 */
export interface CameraParams {
  /**
   * Distortion model parameters.
   */
  distortion: DistortionParams;
  /**
   * Pinhole intrinsics (`fx, fy, cx, cy` in pixels).
   */
  intrinsics: FxFyCxCy;
  /**
   * Projection model parameters.
   */
  projection: ProjectionParams;
  /**
   * Sensor model parameters.
   */
  sensor: SensorParams;
}
/**
 * Standard pinhole intrinsics: focal lengths and principal point in pixels.
 *
 * The pixel grid is assumed orthogonal, so `K` carries no skew term.
 */
export interface FxFyCxCy {
  /**
   * Principal point X coordinate in pixels.
   */
  cx: number;
  /**
   * Principal point Y coordinate in pixels.
   */
  cy: number;
  /**
   * Focal length in pixels along X.
   */
  fx: number;
  /**
   * Focal length in pixels along Y.
   */
  fy: number;
}
/**
 * An image a calibrated run used.
 */
export interface UsedImage {
  /**
   * The camera's id in the manifest.
   */
  camera: string;
  /**
   * The 64-bit FNV-1a hash of the image file's bytes, 16 hex digits: the
   * image part of its detection cache key. It identifies content, not a
   * file; it is no security hash.
   */
  content: string;
  /**
   * The image, relative to the data root (absolute when outside it),
   * `/`-separated.
   */
  image: string;
}
/**
 * What a calibrated run was given, resolved.
 */
export interface RunInputs {
  /**
   * The configuration they made.
   */
  config: CalibrationConfig;
  /**
   * The configuration changes: the project's, then the run's own.
   */
  config_patch: ConfigPatch;
  /**
   * The data root as the project stated it: the inline manifest's
   * `root`, or the manifest file's path. For the reader only.
   */
  data_root: string;
  /**
   * The manifest as the run used it.
   */
  dataset: DatasetSpec;
  /**
   * The project's exclusions.
   */
  exclusions: Exclusions;
  /**
   * The thresholds the quality report was judged by.
   */
  quality: QualityThresholds;
  /**
   * The seed the run started from, when it had one.
   */
  seed?: RunSeed | null;
}
/**
 * Configuration for planar intrinsics calibration.
 *
 * Grouped by stage: the camera model with its fix lists in
 * [`CameraConfig`], the linear initialization in [`IntrinsicsInitConfig`],
 * the non-linear refinement in [`PlanarOptimizeConfig`], and the solver
 * engine in [`SolverConfig`].
 */
export interface PlanarIntrinsicsConfig {
  /**
   * The camera model and its fixed parameters.
   *
   * Any distortion kind with an identity sensor. A Scheimpflug sensor's
   * free tilt needs a lens distortion to determine it: a distortion
   * model with a free term, or one held at known non-zero values;
   * otherwise the configuration (or, for distortion held at zero, the
   * optimize step before it solves) is an error. A tilted sensor's solve without a tilt seed
   * runs a multi-start tilt sweep (see `step_optimize`).
   */
  camera?: CameraConfig;
  /**
   * Linear-initialization stage settings (`step_init`). The linear stage
   * fits only the distortion terms the camera's solves estimate.
   */
  intrinsics_init: IntrinsicsInitConfig;
  /**
   * Non-linear refinement stage settings (`step_optimize`).
   */
  optimize: PlanarOptimizeConfig;
  /**
   * Solver engine settings. `solver.max_iters` defaults to 120, sized for
   * a tilted sensor's tilt valley; the solver stops at convergence, so
   * the cap only bounds runs that do not converge.
   */
  solver: SolverConfig;
  /**
   * The target beyond its points: a transparent cover over the pattern
   * of a stated thickness, which `step_optimize` models. One camera's
   * views do not determine the thickness (each view's pose takes up
   * almost all of its effect), so an estimated thickness is an error
   * here; estimate it with a rig. With `blur_shift`, `step_optimize`
   * ends with a joint solve of the camera, the poses and the camera's
   * blur shift. Default: none.
   */
  target?: TargetConfig;
}
/**
 * The camera model a workflow calibrates, and which of its parameters stay
 * fixed.
 *
 * The model names one kind per slot — projection, distortion and sensor —
 * so a tilted (Scheimpflug) sensor is a value of `model.sensor`, not a
 * separate workflow. Behaviour that depends on the sensor (default fix
 * lists, the linear stage's tangential terms, the tilt multi-start) follows
 * from the model.
 */
export interface CameraConfig {
  /**
   * Parameters held fixed during the non-linear solve, named per slot
   * (`{"intrinsics": ["cx", "cy"], "distortion": ["k3"], "sensor":
   * ["tilt_y"]}`). A slot left out keeps the model's default: `k3` for
   * Brown-Conrady, and everything but the low-order radial terms (`k1`,
   * `k2`; the division model's `lambda`) under a Scheimpflug sensor,
   * because tangential and higher-order terms trade off against the tilt.
   * An unknown name is a configuration error.
   */
  fix?: CameraFix;
  /**
   * The camera model, one kind per slot. Default: pinhole projection,
   * Brown-Conrady (`k1, k2, k3, p1, p2`) distortion and an identity
   * (untilted) sensor — the model every workflow accepts.
   */
  model: CameraModelSpec;
}
/**
 * Camera parameters held fixed during a solve, named per slot.
 *
 * Each list names parameters of the model in that slot (`fx`, `cy`, `k3`,
 * `tilt_y`, …). `None` means the model's default
 * ([`CameraModelSpec::default_fix`]); an empty list fixes nothing in that
 * slot. Names are checked against the model by [`CameraFix::resolve`], before
 * any work.
 */
export interface CameraFix {
  /**
   * Fixed distortion coefficients; default: `k3` for Brown-Conrady, and
   * everything but the low-order radial terms under a Scheimpflug sensor.
   */
  distortion?: string[] | null;
  /**
   * Fixed intrinsics (`fx`, `fy`, `cx`, `cy`); default: none.
   */
  intrinsics?: string[] | null;
  /**
   * Fixed projection parameters; default: none.
   */
  projection?: string[] | null;
  /**
   * Fixed sensor parameters (`tilt_x`, `tilt_y`); default: none.
   */
  sensor?: string[] | null;
}
/**
 * A camera model: the kind in each slot. The values live in
 * [`CameraParams`](super::CameraParams); [`CameraParams::spec`](super::CameraParams::spec)
 * recovers the spec from them.
 */
export interface CameraModelSpec {
  /**
   * Distortion slot.
   */
  distortion: DistortionKind;
  /**
   * Projection slot.
   */
  projection: ProjectionKind;
  /**
   * Sensor slot.
   */
  sensor: SensorKind;
}
/**
 * Per-camera linear-initialization stage (Zhang's method + iterative
 * Brown-Conrady distortion fit).
 *
 * Shared by every intrinsics-bearing problem's `intrinsics_init` config
 * group.
 */
export interface IntrinsicsInitConfig {
  /**
   * Hold `k3` at zero in the linear stage even where the camera's
   * non-linear solves estimate it (default `true`: a sixth-order term
   * fitted linearly overfits typical data, and the solve that frees it
   * starts it from zero).
   *
   * Which terms the linear stage fits otherwise follows the camera: a
   * `k3`, `p1` or `p2` the camera holds fixed, or its model lacks, stays
   * at zero, and so do the tangential terms of a camera whose tilt is
   * estimated; `k1` and `k2` follow `hold_fixed_k1_k2`.
   */
  fix_k3: boolean;
  /**
   * Hold `k1` and `k2` in the linear stage wherever the camera does not
   * estimate them (held by `camera.fix.distortion`, or absent from its
   * distortion model): each at the value of that name in the distortion
   * seed when a seed gives one, else at zero. Zhang's method, or for a
   * fisheye camera the bearing-based initializer, then estimates the
   * intrinsics under the distortion the non-linear solves start from and
   * keep.
   *
   * Default `false`: for a pinhole camera those terms are fitted linearly
   * like free ones, and a held one stays at that fit; a fisheye
   * (Kannala-Brandt) camera's initializer holds them at zero, seed or
   * not. Turn it on when `k1` or `k2` is held at a known value (a lens
   * spec, an earlier calibration), so the intrinsics start consistent
   * with it.
   *
   * The planar Scheimpflug warm start from a seeded tilt and focal
   * length chooses its own leading radial start and is not affected.
   * `k3` and `k4` of a fisheye seed do not reach the linear stage.
   */
  hold_fixed_k1_k2?: boolean;
  /**
   * Rounds of the linear intrinsics bootstrap: each fits the distortion
   * with the current intrinsics matrix, undistorts the corners and
   * re-estimates the matrix from them. Valid range: 1 or more (0 is a
   * configuration error). Default 2: one distortion fit and one
   * re-estimate of the matrix remove most of the bias distortion puts
   * in Zhang's method; more rounds change the start little, and the
   * non-linear solves refine it anyway.
   */
  iterations: number;
}
/**
 * The non-linear refinement stage of a planar intrinsics calibration
 * (`step_optimize`).
 */
export interface PlanarOptimizeConfig {
  /**
   * Indices of poses to fix during optimization (e.g., \[0\] to fix first
   * pose). Default: none — the board fixes the target frame, and a fixed
   * pose makes the reported uncertainty conditional on it.
   */
  fix_poses: number[];
  /**
   * Robust loss on the target-corner reprojection residuals; its scale is
   * in pixels. Default `none`: plain least squares, the
   * maximum-likelihood estimate under Gaussian corner noise. A tilted
   * sensor's tilt sweep runs plain least squares and applies this loss
   * in its final solve.
   */
  reprojection_loss: RobustLoss;
}
/**
 * The solver engine: iteration budget, verbosity and backend, shared by
 * every problem's non-linear stages.
 *
 * It holds engine settings only. What a stage minimizes — its robust losses
 * and weights — belongs to the stage's own group (`optimize`,
 * `intrinsics_optimize`, `rig`, `handeye_optimize`, `joint_optimize`), named
 * by the residual family it applies to (`reprojection_loss`,
 * `laser_loss`).
 *
 * `max_iters` has no single workspace-wide default — problems override it
 * per solve-stage cost. Documented per-problem defaults: 50 standard; 120
 * for planar intrinsics (sized for a tilted sensor's tilt valley; the
 * solver stops at convergence, so the cap only bounds runs that do not
 * converge); 30 for a warm-started joint
 * rig+hand-eye+laser polish; 200 for the rig-laserline frozen-geometry
 * stage (cheap 1-DOF-per-view problem). This struct's own [`Default`] is
 * 50 — the plain value used by problems with no reason to deviate.
 */
export interface SolverConfig {
  /**
   * Engine that linearizes the problem for the Levenberg–Marquardt loop.
   * Both reach the same minimizer; see [`SolverBackend`]. Default
   * `tiny_solver`; `factrs` in a WebAssembly build.
   */
  backend?: SolverBackend & string;
  /**
   * Iteration cap of the Levenberg–Marquardt solve. Valid range: 1 or
   * more (0 is a configuration error). The solver stops at convergence,
   * so the cap only bounds a solve that does not converge; each problem
   * sizes its default to its stage's cost (50 for most solves, 120 for
   * planar intrinsics, 30 for the warm-started joint laser stage, 200
   * for the rig-laserline plane stage — see the type's documentation).
   */
  max_iters: number;
  /**
   * Verbosity level (0 = silent, 1 = summary, 2+ = detailed).
   */
  verbosity: number;
}
/**
 * The calibration target beyond its nominal points: what the cameras see
 * of it. Default: the pattern seen directly, each feature observed where
 * its point projects.
 *
 * The `target` group of the configs of the workflows that support it.
 */
export interface TargetConfig {
  /**
   * Model each feature's observed centre as shifted by its blur: every
   * camera gets a shift `c = (u, v)` per pixel of blur width, and a
   * feature of blur width `σ` is predicted at its projection plus `σ·c`.
   * The shift is a property of the camera with this target and detector,
   * not of the camera model: it is estimated by each camera's solve and
   * exported beside the cameras (`blur_shift`, or `blur_shifts` with one
   * per camera in a rig), with its standard deviation in the covariance
   * (`blur_shift.u`, `blur_shift.v`; `cam<i>.blur_shift.u` in a rig).
   *
   * Every feature needs a measured blur (ring-grid photometric centres
   * and chessboard corners carry one), and a camera's blur widths must
   * vary by at least 5 % of their mean: at one common blur the shift is
   * a principal-point shift. Either failure is an error before any
   * solve. Default: none, every feature observed where its point
   * projects.
   */
  blur_shift?: BlurShiftConfig | null;
  /**
   * A transparent plane-parallel layer over the pattern, such as the
   * front glass of a display the pattern is shown on. Every camera then
   * sees each feature displaced by refraction toward its own foot point
   * on the target. Default: none.
   */
  cover?: TargetCoverSpec | null;
}
/**
 * A transparent plane-parallel cover over a planar target: its thickness,
 * stated or estimated, and its refractive index.
 *
 * A camera sees each feature through the cover, displaced by refraction
 * toward its own foot point on the target. Only the part of the
 * displacement that changes with the viewing angle is observable: its
 * constant part, the apparent rise `t·(1 − 1/n)` at normal incidence, is
 * the same as moving the target along its normal, which the target pose
 * takes up. So the thickness is estimable only where one target pose is
 * seen from several directions (two or more cameras in one view), and the
 * index is given, not estimated.
 */
export interface TargetCoverSpec {
  /**
   * Where a laser line projected on the target scatters: a property of
   * the cover's surface, with no default. The laser workflows require it
   * with a cover and refuse to guess; the other workflows ignore it. A
   * matte or anti-glare top scatters the line on the cover
   * (`cover_top`); a clear cover lets it through to the pattern
   * (`pattern`). The wrong choice moves the fitted laser planes by a
   * few tenths of the cover's thickness.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Refractive index of the cover (≥ 1). Default 1.5, a typical glass or
   * acrylic. Not estimated: fits of the same data at 1.33 and 2.0 differ
   * by under 0.001 px, so a datasheet value serves; a wrong index changes
   * the fitted thickness (by up to about 16 % over that range), not the
   * calibration.
   */
  refractive_index?: number;
  /**
   * The cover's thickness: stated (held fixed) or estimated from an
   * initial value.
   */
  thickness: CoverThickness;
}
/**
 * Configuration for single-camera hand-eye calibration.
 *
 * Grouped by stage, in the order the steps run: the camera model, the
 * intrinsics linear init and refinement, the hand-eye linear init and
 * bundle adjustment, and the solver engine. Every group's own `Default` is
 * the plain workspace default (no per-problem override is needed here,
 * unlike `PlanarIntrinsicsConfig`'s iteration cap).
 *
 * Two stages solve the target corners, each with its own
 * `reprojection_loss`: `intrinsics_optimize` and `handeye_optimize`. A
 * robust calibration sets both; the final stage's loss is the estimator.
 */
export interface SingleCamHandeyeConfig {
  /**
   * The camera model and the parameters its solves (the intrinsics stage
   * and the hand-eye bundle adjustment) hold fixed. Any distortion kind
   * with an identity sensor; a Scheimpflug sensor needs a distortion
   * model. A tilted sensor's intrinsics stage runs a multi-start tilt
   * sweep; seed its tilt through the intrinsics manual init.
   */
  camera?: CameraConfig;
  /**
   * Hand-eye linear-initialization stage settings (`step_handeye_init`).
   */
  handeye_init: HandeyeInitConfig;
  /**
   * Hand-eye bundle-adjustment stage settings (`step_handeye_optimize`).
   */
  handeye_optimize: SingleCamHandeyeOptimizeConfig;
  /**
   * Linear-initialization stage settings (`step_intrinsics_init`). The
   * linear stage fits only the distortion terms the camera's solves
   * estimate.
   */
  intrinsics_init: IntrinsicsInitConfig;
  /**
   * Intrinsics refinement stage settings (`step_intrinsics_optimize`).
   */
  intrinsics_optimize: IntrinsicsOptimizeConfig;
  /**
   * Solver engine settings, for both non-linear stages.
   */
  solver: SolverConfig;
  /**
   * The target beyond its points: a transparent cover over the pattern
   * (the front glass of a display showing it), of a stated thickness.
   * Both stages see the corners through it. One camera's views do not
   * determine the thickness, so estimating it is an error; so is a blur
   * shift, which this calibration does not model. Default: none.
   */
  target?: TargetConfig;
}
/**
 * Hand-eye linear-initialization stage options.
 *
 * Shared by every hand-eye problem's `handeye_init` config group.
 */
export interface HandeyeInitConfig {
  /**
   * Hand-eye mode: `eye_in_hand` or `eye_to_hand`.
   */
  handeye_mode: HandeyeMode;
  /**
   * The closed-form solver of the initialization: `tsai_lenz` (default),
   * `park_martin`, `daniilidis` or `shah`. They differ in the accuracy of
   * the starting point, not in where the bundle adjustment ends: on
   * synthetic captures with robot rotations down to ±2° it converged from
   * each. `daniilidis` is the most accurate rotation when the robot
   * rotates by only a few degrees; `shah` estimates the fixed target
   * (eye-in-hand) or camera (eye-to-hand) pose over all views, where the
   * others close it through the first view.
   */
  method?: HandeyeMethod & string;
  /**
   * Minimum rotation (degrees) between two views, in the robot and in the
   * camera, for the pair to enter the linear solve; the pairs that clear
   * it must rotate the robot about two non-parallel axes. Positive.
   * Default 5°: smaller rotations amplify noise into the translation.
   */
  min_motion_angle_deg: number;
}
/**
 * The hand-eye bundle adjustment of a single-camera hand-eye calibration
 * (`step_handeye_optimize`): the camera, the hand-eye transform, the
 * target pose and, by default, the robot poses refined together, the
 * camera's `fix` lists held.
 */
export interface SingleCamHandeyeOptimizeConfig {
  /**
   * Robust loss on the target-corner reprojection residuals; its scale is
   * in pixels. Default `none`.
   */
  reprojection_loss: RobustLoss;
  /**
   * Robot-pose refinement.
   */
  robot_poses: RobotPoseConfig;
}
/**
 * The per-camera intrinsics refinement stage (`intrinsics_optimize`): each
 * camera solved on its own views, before the joint stages.
 *
 * Shared by the single-camera hand-eye and the two rig problems. The
 * stage's iteration budget and backend come from `solver`.
 */
export interface IntrinsicsOptimizeConfig {
  /**
   * Robust loss on the target-corner reprojection residuals of this
   * stage; its scale is in pixels. Default `none`: plain least squares,
   * the maximum-likelihood estimate under Gaussian corner noise. The
   * later stages have their own: a redescending loss (`cauchy`,
   * `arctan`) needs a good start, so a convex `huber` here and the
   * redescending one in the final stage is a sound pairing.
   */
  reprojection_loss: RobustLoss;
}
/**
 * Configuration for laserline device calibration.
 *
 * Settings are grouped by stage; the camera model and its fixed parameters
 * live in [`CameraConfig`].
 */
export interface LaserlineDeviceConfig {
  /**
   * The camera model and the parameters the bundle adjustment holds
   * fixed. Any distortion kind, and an identity or Scheimpflug sensor;
   * the line-distance laser residual needs a projection that keeps lines
   * straight. A Scheimpflug sensor's tilt is held by default at the
   * manual-init `sensor` seed (zero when unseeded): a device's mount tilt
   * is measured separately. An explicit `fix.sensor` list estimates it
   * instead (`[]` refines both angles; unseeded, the tilt then comes from
   * the linear tilt sweep and a staged multi-start).
   */
  camera?: CameraConfig;
  /**
   * Linear-initialization stage settings (`step_init`). The linear stage
   * fits only the distortion terms the bundle adjustment estimates
   * ([`Self::effective_fix`]). A Scheimpflug camera whose tilt is
   * estimated and not seeded is solved alone by the staged tilt
   * multi-start before the plane fit, in plain least squares.
   */
  intrinsics_init: IntrinsicsInitConfig;
  /**
   * The apex of the laser's fan (the point its rays spread from) in the
   * camera frame, metres. Required when the target's cover declares
   * `laser_scatter: pattern`: the sheet refracts
   * entering the cover, and a fan does not stay a plane inside it, so
   * the fit traces each ray from the apex. Required too for a bend
   * (`optimize.estimate_bend`), whichever surface the line scatters on,
   * and used only for these two. Only the apex's position
   * within the laser plane matters (its foot on the fitted plane is
   * used), and weakly: an error of 5 mm at 0.2 m moves the plane by
   * about 5 µm, so a value from the mechanical design serves. No
   * default: the apex is a property of the device.
   *
   * @minItems 3
   * @maxItems 3
   */
  laser_apex?: [number, number, number] | null;
  /**
   * Bundle-adjustment stage settings (`step_optimize`).
   */
  optimize: DeviceOptimizeConfig;
  /**
   * Solver engine settings.
   */
  solver: SolverConfig;
  /**
   * The target beyond its points: a transparent cover over the pattern
   * of a stated thickness. The corners are then seen through the cover.
   * The laser line scatters where the cover's `laser_scatter` says: on
   * its top surface, the plane the thickness above the pattern toward
   * the camera, or on the pattern under it, seen through the cover
   * (which needs [`laser_apex`](Self::laser_apex)). One
   * camera's views do not determine the thickness (each view's pose
   * takes up almost all of the refraction), so an estimated thickness is
   * an error here; estimate it with a rig. A blur shift is not supported
   * in this workflow. Default: none.
   */
  target?: TargetConfig;
}
/**
 * Bundle-adjustment options for laserline device calibration.
 */
export interface DeviceOptimizeConfig {
  /**
   * Estimate the bend of the laser's sheet
   * ([`LaserBend`](vision_calibration_core::LaserBend)): one more
   * parameter, radians, for a laser whose fan leaves a plane (its line on
   * a flat target is an arc). Needs `laser_apex`, and excludes
   * `fix_plane`. The plane then carries the bend, and the covariance
   * lists `plane.bend`. Lines that do not determine a bend, their fan too
   * narrow, are an error.
   *
   * Default: `false`, a plane. Turn it on when a check on views the fit
   * did not use shows that it helps: a line's shape can also come from
   * the extraction or the lens, which the bend would then take up.
   */
  estimate_bend?: boolean;
  /**
   * Estimate the shape of the laser's sheet beyond its bend too
   * ([`LaserShape`](vision_calibration_core::LaserShape)): four more
   * coefficients, radians, of a smooth correction over the fan of
   * the laser's rays, for a line that keeps a repeatable error along it
   * with the bend. Needs `estimate_bend`. The covariance then lists
   * `plane.shape3` to `plane.shape6`. At least three lines must cross every part of the
   * fan; fewer, or lines too noisy, are an error.
   *
   * Default: `false`. It takes varied views of long lines, and takes up
   * every error that depends only on the place along the line, the
   * lens's and the extraction's with the laser's, so the result holds for the camera and the
   * extraction it was fitted with. Turn it on when views the fit did not
   * use show that it helps.
   */
  estimate_shape?: boolean;
  /**
   * Fix laser plane parameters during optimization, with the bend of a
   * seeded plane that has one.
   */
  fix_plane: boolean;
  /**
   * Indices of target poses to hold fixed. None by default: each view's
   * pose is measured by its own corners, so there is no gauge to fix. A
   * held pose keeps its initial value, and the linear init is not robust
   * to outlying corners: holding one keeps the solve off the minimum when
   * some corners are outliers.
   */
  fix_poses: number[];
  /**
   * Robust loss on the laser residuals. Its scale is in the residual's
   * unit: pixels for the line distance (the default residual), meters for
   * point-to-plane.
   */
  laser_loss: RobustLoss;
  /**
   * Laser residual type.
   */
  laser_residual_type: LaserlineResidualType;
  /**
   * Weight of the laser residuals.
   */
  laser_weight: number;
  /**
   * Robust loss on the target-corner reprojection residuals; its scale is
   * in pixels.
   */
  reprojection_loss: RobustLoss;
  /**
   * Weight of the reprojection residuals.
   */
  reprojection_weight: number;
}
/**
 * Configuration for multi-camera rig extrinsics calibration.
 *
 * Grouped by stage. Every camera has the model of `camera` unless
 * `camera_overrides` names it, so one rig can mix lenses and sensors.
 *
 * Two stages solve the target corners, each with its own
 * `reprojection_loss`: `intrinsics_optimize` (each camera alone) and `rig`
 * (the rig bundle adjustment). A robust calibration sets both; the final
 * stage's loss is the estimator.
 *
 * The reference-camera gauge fix (`rig.reference_camera_idx`) alone removes
 * the full 6-DOF rig gauge; an extra per-view pose constraint would be
 * redundant and mildly pessimizing. View-0's rig-from-target pose is always free in the rig BA.
 */
export interface RigExtrinsicsConfig {
  /**
   * The camera model of every rig camera and the parameters its solves
   * hold fixed. A tilted (Scheimpflug) sensor's per-camera solve runs a
   * multi-start tilt sweep.
   */
  camera?: CameraConfig;
  /**
   * Cameras whose model differs from `camera`, at most one entry per
   * camera index.
   */
  camera_overrides?: CameraOverride[];
  /**
   * Per-camera linear-initialization stage settings
   * (`step_intrinsics_init_all`). The linear stage fits only the
   * distortion terms each camera's solves estimate.
   */
  intrinsics_init: IntrinsicsInitConfig;
  /**
   * Per-camera refinement stage settings (`step_intrinsics_optimize_all`).
   */
  intrinsics_optimize: IntrinsicsOptimizeConfig;
  /**
   * Rig stage settings (`step_rig_init`, `step_rig_optimize`): the
   * reference camera, and the scope and loss of the rig bundle
   * adjustment.
   */
  rig: RigConfig;
  /**
   * Solver engine settings, for every non-linear stage.
   */
  solver: SolverConfig;
  /**
   * The target beyond its points: a transparent cover over the pattern,
   * its thickness stated or estimated. The per-camera stages hold the
   * thickness at its stated or initial value; the rig bundle adjustment
   * estimates it when asked. Default: none.
   */
  target?: TargetConfig;
}
/**
 * One camera of a rig whose model differs from the rig's `camera`, so a
 * rig can mix lenses (a tilted laser camera beside a frontal one, a fisheye
 * beside a narrow lens).
 */
export interface CameraOverride {
  /**
   * Index of the camera in the rig (`0..num_cameras`).
   */
  camera: number;
  /**
   * Parameters held fixed during the non-linear solves, named per slot;
   * a slot left out keeps the model's default (see [`CameraConfig::fix`]).
   */
  fix?: CameraFix;
  /**
   * The camera's model, one kind per slot.
   */
  model: CameraModelSpec;
}
/**
 * The rig stage: the reference-camera gauge, and the scope and loss of the
 * rig bundle adjustment.
 *
 * The `rig` group of `RigExtrinsicsConfig` and `RigHandeyeConfig`.
 */
export interface RigConfig {
  /**
   * How `step_rig_init` averages the per-camera target poses into the
   * initial rig. The linear rig fit averages each camera link (the
   * camera's pose relative to its neighbour toward the reference camera)
   * over the views the two cameras share, and each view's rig-from-target
   * pose over the cameras that see it. Default `mean`: the plain average
   * of every sample. `robust` down-weights samples that disagree with the
   * rest (Huber weights, optionally a rejection cutoff), so a few bad
   * target poses do not pull the start of the rig bundle adjustment;
   * its translation scale is in the target's point units and its
   * rotation scale in radians.
   *
   * A seeded rig (`step_rig_init_with_seed`) skips the fit and this
   * setting. An average of one or two samples cannot reject an outlier;
   * with two, the robust result depends on their order. The Scheimpflug
   * tilt recovery inside the per-camera intrinsics stage keeps the plain
   * mean. Omitted from JSON when `mean`.
   */
  pose_averaging?: PoseAveraging;
  /**
   * Reference camera index for the rig frame (identity extrinsics).
   */
  reference_camera_idx: number;
  /**
   * Refine per-camera intrinsics and distortion jointly with the rig in
   * its bundle adjustment, holding the camera's `fix` lists. Default:
   * `true`. Each camera's solve fits them from its own views only; the
   * joint solve is the estimate that uses every view, and its covariance
   * carries the intrinsics and their correlation with the extrinsics.
   * Held fixed, the extrinsics' standard deviations are conditional on
   * the intrinsics and understate the uncertainty (several-fold on real
   * stereo rigs).
   */
  refine_intrinsics: boolean;
  /**
   * Refine the sensor tilt of each Scheimpflug camera in the rig bundle
   * adjustment, holding its `fix.sensor` list. Default: `true`, for the
   * reason given on `refine_intrinsics`: a camera's own views pin its
   * tilt poorly (it trades with the principal point), the views of the
   * whole rig pin it several times better, and a tilt held at the
   * per-camera estimate leaves its error in the focal length and the
   * principal point while the covariance, conditional on the held tilt,
   * understates their standard deviations several-fold. `false` holds
   * the tilt at the per-camera estimate; the covariance then lists it as
   * fixed. Cameras with an untilted sensor have no tilt.
   */
  refine_sensor?: boolean;
  /**
   * Robust loss on the target-corner reprojection residuals of the rig
   * bundle adjustment; its scale is in pixels. Default `none`.
   */
  reprojection_loss: RobustLoss;
}
/**
 * Configuration for multi-camera rig hand-eye calibration.
 *
 * Grouped by stage. Every camera has the model of `camera` unless
 * `camera_overrides` names it, so one rig can mix lenses and sensors.
 *
 * Three stages solve the target corners, each with its own
 * `reprojection_loss`: `intrinsics_optimize` (each camera alone), `rig`
 * (the rig bundle adjustment) and `handeye_optimize`. A robust calibration
 * sets all three; the final stage's loss is the estimator.
 *
 * The reference-camera gauge fix (`rig.reference_camera_idx`) alone removes
 * the full 6-DOF rig gauge; an extra per-view pose constraint would be
 * redundant and mildly pessimizing (as for `RigExtrinsicsConfig`).
 * View-0's rig-from-target pose is always free in the rig BA.
 */
export interface RigHandeyeConfig {
  /**
   * The camera model of every rig camera and the parameters its solves
   * hold fixed. A tilted (Scheimpflug) sensor's per-camera solve runs a
   * multi-start tilt sweep; a run seeds its tilt through
   * `step_intrinsics_init_all_with_seed` or the seed of a dataset run.
   */
  camera?: CameraConfig;
  /**
   * Cameras whose model differs from `camera`, at most one entry per
   * camera index.
   */
  camera_overrides?: CameraOverride[];
  /**
   * Hand-eye linear-initialization stage settings (`step_handeye_init`).
   */
  handeye_init: HandeyeInitConfig;
  /**
   * Final hand-eye bundle-adjustment stage settings
   * (`step_handeye_optimize`).
   */
  handeye_optimize: HandeyeOptimizeConfig;
  /**
   * Per-camera linear-initialization stage settings
   * (`step_intrinsics_init_all`). The linear stage fits only the
   * distortion terms each camera's solves estimate.
   */
  intrinsics_init: IntrinsicsInitConfig;
  /**
   * Per-camera refinement stage settings (`step_intrinsics_optimize_all`).
   */
  intrinsics_optimize: IntrinsicsOptimizeConfig;
  /**
   * Rig stage settings (`step_rig_init`, `step_rig_optimize`): the
   * reference camera, and the scope and loss of the rig bundle
   * adjustment.
   */
  rig: RigConfig;
  /**
   * Solver engine settings, for every non-linear stage.
   */
  solver: SolverConfig;
  /**
   * The target beyond its points: a transparent cover over the pattern,
   * its thickness stated or estimated. The per-camera stages hold the
   * thickness at its stated or initial value; the rig bundle adjustment
   * estimates it when asked, and the hand-eye bundle adjustment refines
   * the rig stage's estimate. Default: none.
   */
  target?: TargetConfig;
}
/**
 * The final hand-eye bundle adjustment of a rig hand-eye calibration
 * (`step_handeye_optimize`): its loss, robot-pose refinement and scope.
 */
export interface HandeyeOptimizeConfig {
  /**
   * Refine each camera's extrinsics (`cam_se3_rig`) in the hand-eye BA,
   * holding the reference camera's (`rig.reference_camera_idx`), which
   * defines the rig frame. Default: `true`. The rig stage estimates the
   * extrinsics from the target views alone; the final solve is the
   * estimate that uses every view through the robot chain, and its
   * covariance carries the extrinsics and their correlation with the
   * intrinsics and the hand-eye. Held fixed, the extrinsics keep the rig
   * stage's noisy values, the covariance leaves them out, and the
   * hand-eye and intrinsics standard deviations are conditional on them
   * and understate the uncertainty (by a factor of about 1.3 to 1.5 on a
   * synthetic two-camera rig). The robot-pose corrections
   * (`robot_poses`) keep robot error out of the extrinsics: freeing them
   * costs no accuracy over a sweep of robot errors up to 0.2° and
   * 1 mm per axis.
   */
  refine_cam_se3_rig: boolean;
  /**
   * Refine each camera's intrinsics and distortion in the hand-eye BA,
   * holding the camera's `fix` lists. Default: `true`, for the reason
   * given on `rig.refine_intrinsics`: the final solve's covariance then
   * includes the intrinsics.
   */
  refine_intrinsics: boolean;
  /**
   * Refine the sensor tilt of each Scheimpflug camera in the hand-eye
   * BA, holding its `fix.sensor` list. Default: `true`, for the reason
   * given on `rig.refine_sensor`: the final solve's covariance then
   * includes the tilts. Cameras with an untilted sensor have no tilt.
   */
  refine_sensor?: boolean;
  /**
   * Robust loss on the target-corner reprojection residuals; its scale is
   * in pixels. Default `none`.
   */
  reprojection_loss: RobustLoss;
  /**
   * Robot-pose refinement settings for the final hand-eye BA.
   */
  robot_poses: RobotPoseConfig;
}
/**
 * Configuration for rig laserline calibration.
 *
 * Grouped by stage. `solver.max_iters` defaults to 200: this stage
 * refines only per-camera laser-plane parameters against an already-frozen
 * rig geometry (three parameters per camera), so iterations are nearly
 * free.
 */
export interface RigLaserlineDeviceConfig {
  /**
   * The apex of each camera's laser fan (the point its rays spread from)
   * in that camera's frame, metres; one per camera, in camera order.
   * Required when the laser lines scatter on the pattern under the
   * target's cover (`laser_scatter: pattern`): a
   * sheet refracts entering the cover, and a fan does not stay a plane
   * inside it, so the fit traces each ray from the apex. Required too
   * for a bend (`optimize.estimate_bend`), whichever surface the lines
   * scatter on, and used only for these two. Only an apex's
   * position within its laser plane matters (its foot on the fitted
   * plane is used), and weakly: an error of 5 mm at 0.2 m moves the
   * plane by about 5 µm, so values from the mechanical design serve.
   * Default: none; the apexes are properties of the device.
   */
  laser_apexes_cam?: [number, number, number][];
  /**
   * Laser-plane refinement stage settings (`step_optimize`).
   */
  optimize: PlaneOptimizeConfig;
  /**
   * Solver engine settings.
   */
  solver: SolverConfig;
}
/**
 * The laser-plane refinement of a rig laserline calibration
 * (`step_optimize`): each camera's plane fitted to its laser pixels, the
 * cameras and the target poses held at the upstream calibration. The
 * target corners only place the target; with everything they constrain
 * held, they have no loss or weight here.
 */
export interface PlaneOptimizeConfig {
  /**
   * Estimate the bend of each laser's sheet
   * ([`LaserBend`](vision_calibration_core::LaserBend)): one more
   * parameter per camera, radians, for a laser whose fan leaves a plane
   * (its line on a flat target is an arc). Needs
   * `laser_apexes_cam`. The planes then carry the
   * bend, and their covariance lists `cam<i>.plane.bend`. Lines that do
   * not determine a bend, their fan too narrow, are an error.
   *
   * Default: `false`, planes. Turn it on when a check on views the fit
   * did not use shows that it helps: a line's shape can also come from
   * the extraction or the lens, which the bend would then take up.
   */
  estimate_bend?: boolean;
  /**
   * Estimate the shape of each laser's sheet beyond its bend too
   * ([`LaserShape`](vision_calibration_core::LaserShape)): four more
   * coefficients per camera, radians, of a smooth correction over the fan of
   * the laser's rays, for a line that keeps a repeatable error along it
   * with the bend. Needs `estimate_bend`. The covariance then lists
   * `cam<i>.plane.shape3` to `cam<i>.plane.shape6`. At least three lines must cross every part of the
   * fan; fewer, or lines too noisy, are an error.
   *
   * Default: `false`. It takes varied views of long lines, and takes up
   * every error that depends only on the place along the line, the
   * lens's and the extraction's with the laser's, so the result holds for the camera and the
   * extraction it was fitted with. Turn it on when views the fit did not
   * use show that it helps.
   */
  estimate_shape?: boolean;
  /**
   * Robust loss on the laser residuals, its scale in the residual's unit:
   * pixels for the line distance, meters for point-to-plane. Default
   * Huber at 1, a pixel for the line distance; for point-to-plane a
   * scale of 1 m is plain least squares in effect, so state one in
   * meters to robustify it.
   */
  laser_loss: RobustLoss;
  /**
   * The laser residual: the line distance in pixels (the default) or the
   * point-to-plane distance in meters.
   */
  laser_residual_type: LaserlineResidualType;
}
/**
 * Configuration for joint rig hand-eye laserline calibration.
 *
 * The calibration runs two warm-start problems and then its own joint
 * solve. Each warm start is configured by its problem's whole config —
 * `handeye` a rig hand-eye calibration, `laserline` a rig laserline
 * calibration of the planes against that frozen geometry — and every one
 * of their fields applies to that stage. The joint bundle adjustment is
 * configured by `joint_optimize` and `solver`, the same shape as a
 * single-camera laserline device's `optimize` and `solver`.
 */
export interface RigHandeyeLaserlineConfig {
  /**
   * The warm-start rig hand-eye calibration: cameras, extrinsics,
   * hand-eye transform and target reference pose. Its `rig`
   * reference camera also fixes the rig gauge of the joint solve.
   */
  handeye: RigHandeyeConfig;
  /**
   * The joint bundle-adjustment stage.
   */
  joint_optimize: JointOptimizeConfig;
  /**
   * The warm-start laser-plane stage against the frozen hand-eye
   * geometry: its `optimize` and `solver` settings.
   */
  laserline: RigLaserlineDeviceConfig;
  /**
   * Solver engine settings of the joint stage. `max_iters` defaults to
   * 30: the stage starts from both warm starts and needs few iterations.
   */
  solver: SolverConfig;
}
/**
 * Final joint BA options.
 *
 * The joint stage always pins the upstream rig's reference camera
 * (`handeye.rig.reference_camera_idx`) — see `joint_fix_extrinsics`. Each
 * camera's fixed parameters are named lists in that camera's model
 * (`fix`).
 */
export interface JointOptimizeConfig {
  /**
   * Camera parameters held fixed in the joint stage, one entry per camera
   * in camera order, each named per slot in that camera's model
   * (`{"distortion": ["k3", "p1", "p2"], "sensor": ["tilt_x"]}`); a slot
   * left out of an entry keeps the model's default. Empty (the default)
   * gives every camera the fix lists its warm start held: its `fix` in
   * `handeye.camera` (or `handeye.camera_overrides`), the model's default
   * where that leaves a slot unset (`k3` of Brown-Conrady; everything but
   * the low-order radial terms under a Scheimpflug sensor). So the joint
   * stage refines every camera parameter the warm start estimated, the
   * tangential and higher-order distortion terms included: the joint
   * covariance is conditional on what the stage holds, and a held term
   * would keep its warm-start error out of the stated standard
   * deviations of everything correlated with it. A name the camera's
   * model does not have is a configuration error.
   */
  fix?: CameraFix[];
  /**
   * Fix the hand-eye transform during the joint stage.
   */
  fix_handeye: boolean;
  /**
   * Fix the static target's pose (the hand-eye solution's target pose:
   * `base_se3_target` eye-in-hand, `gripper_se3_target` eye-to-hand)
   * during the joint stage.
   */
  fix_target_pose: boolean;
  /**
   * Robust loss on the laser residuals, its scale in the residual's unit
   * (meters for point-to-plane, pixels for the line distance).
   */
  laser_loss: RobustLoss;
  /**
   * Which laser residual drives the joint solve.
   */
  laser_residual_type: LaserlineResidualType;
  /**
   * Weight of the laser residuals: each is scaled by
   * `sqrt(laser_weight)`, so the weight multiplies its squared term in
   * the cost. The residual is in metres for point-to-plane and in pixels
   * for the line distance. Use a positive, finite value. Default
   * `1.0e4`, sized for the point-to-plane residual (the default type):
   * it scales a plane distance by 100, so a tenth of a millimetre weighs
   * as a hundredth of a pixel of reprojection. With the line distance,
   * already in pixels, a weight near 1 puts the two residuals on the same
   * scale.
   */
  laser_weight: number;
  /**
   * Robust loss on the target-corner reprojection residuals; its scale is
   * in pixels.
   */
  reprojection_loss: RobustLoss;
  /**
   * Weight of the reprojection residuals.
   */
  reprojection_weight: number;
  /**
   * Robot-pose refinement settings for the joint stage.
   */
  robot_poses: RobotPoseConfig;
}
/**
 * Top-level dataset manifest. Authoritative description of where
 * the user's calibration data lives and how to interpret it.
 */
export interface DatasetSpec {
  /**
   * Field paths the manifest generator could not determine.
   * Validated to be empty before the runner accepts the manifest.
   * Populated as e.g. `["pose_convention.transform"]`.
   */
  _unresolved?: string[];
  /**
   * Per-camera image sources. Length must match the topology's
   * expected camera count (a single-camera topology requires exactly
   * one entry, a rig topology at least two, `rig_handeye_laserline` at
   * least one).
   */
  cameras: CameraSource[];
  /**
   * Free-form human-readable description.
   */
  description?: string | null;
  /**
   * Detector-stage overrides shared by target families. Defaults
   * preserve the detector's built-in behavior.
   */
  detector?: DetectorSpec | null;
  /**
   * Laser-line extraction parameters for the laser topologies.
   * `None` means defaults — extraction tuning has safe
   * defaults and is not a fail-fast ambiguity. Rejected on
   * non-laser topologies.
   */
  laser?: LaserExtractionSpec | null;
  /**
   * Frame conventions for robot poses. **No defaults** — every
   * component is required when `robot_poses` is set.
   */
  pose_convention?: PoseConvention | null;
  /**
   * How per-camera images are paired across views (and optionally
   * with robot poses). `None` is permitted only where pairing is
   * irrelevant: a single camera without robot poses.
   */
  pose_pairing?: PosePairing | null;
  /**
   * Robot-pose source for hand-eye topologies. `None` for
   * pure-intrinsics calibrations.
   */
  robot_poses?: RobotPoseSource | null;
  /**
   * Calibration-target specification. Tagged enum on `kind`.
   */
  target: TargetSpec;
  /**
   * A transparent plane-parallel cover over the target's pattern (the
   * front glass of a display showing it, a protective plate), which
   * refracts every camera's view of the pattern; a laser line lies on its
   * top surface or on the pattern under it, as its `laser_scatter` says.
   * Accepted by the `rig_extrinsics`, `rig_handeye` and
   * `rig_handeye_laserline` topologies, and by `planar_intrinsics`,
   * `single_cam_handeye` and `laserline_device` with a stated thickness;
   * rejected elsewhere (a
   * `rig_laserline_device` takes the cover from its upstream
   * calibration). The laser topologies also need its `laser_scatter`.
   */
  target_cover?: TargetCoverSpec | null;
  /**
   * Calibration topology — selects which problem type the runner
   * will dispatch to.
   */
  topology: ProblemKind;
  /**
   * Path to a frozen upstream `RigHandeyeExport` JSON, relative to
   * the manifest directory unless absolute. Required for
   * `ProblemKind::RigLaserlineDevice`, rejected elsewhere. Joint hand-eye
   * laserline calibration computes its own hand-eye warm start and does not
   * use this field.
   */
  upstream_calibration?: string | null;
  /**
   * Manifest format version; must be [`DATASET_SPEC_VERSION`] (`1`).
   * Required: a manifest without it, or with another value, is rejected.
   */
  version: number;
}
/**
 * Per-camera image source.
 */
export interface CameraSource {
  /**
   * Stable camera identifier (e.g. `"cam0"`). Used as a key in
   * pose pairings and downstream exports.
   */
  id: string;
  /**
   * Glob pattern (e.g. `"cam0/*.png"`) or explicit list of image
   * paths, relative to the manifest's directory unless absolute.
   */
  images: ImagePattern;
  /**
   * Laser-frame image source for the laser topologies.
   * One laser image per view, captured by the same sensor with the
   * line projector on; `roi_xywh` applies to laser frames too.
   * Laser images pair with target views through `pose_pairing`.
   */
  laser_images?: ImagePattern | null;
  /**
   * Optional rectangular ROI in source-image pixels — `[x, y, w, h]`.
   * When set, only the cropped region is fed to the detector and
   * stored in the export's image manifest.
   *
   * @minItems 4
   * @maxItems 4
   */
  roi_xywh?: [number, number, number, number] | null;
}
/**
 * Target-detector settings: how the target's features are found, where
 * [`TargetSpec`] is what the target is. These options affect feature
 * detection only; the runner hashes the detector they make into the
 * detection-cache key, so a setting keeps its cached detections wherever
 * the manifest spells it.
 *
 * A setting for another target family than the manifest's is an error when
 * it would change anything (an all-default group is accepted for any
 * target).
 *
 * The manifest declares its own detector types (this one,
 * [`ChessCornersDetectorSpec`], [`CornerStrategySpec`],
 * [`CornerRefinerSpec`], [`SaddlePointRefinerSpec`], [`RadonLocatorSpec`],
 * [`UnmatchedCornerSpec`], [`CornerCovarianceSpec`], [`ImageNoiseSpec`],
 * [`RinggridDetectorSpec`], [`RinggridCenterSpec`],
 * [`RinggridCovarianceSpec`]) instead of reusing the
 * detector crate's: the manifest crate and the detector crate do not depend
 * on each other, so a manifest is read and validated without the detectors.
 * The runner maps each to its detector counterpart, which has the same JSON
 * spelling.
 */
export interface DetectorSpec {
  /**
   * ChESS corner extractor options shared by the chessboard-like
   * detectors (plain chessboard, ChArUco and PuzzleBoard; a PuzzleBoard
   * refuses `covariance`, and `upscale_2x` is for ChArUco only).
   */
  chess_corners?: ChessCornersDetectorSpec | null;
  /**
   * Measure the blur at each corner, for the `chessboard` and
   * `puzzleboard` targets: the covariance `Σ` (px², image axes,
   * including the pixel aperture) of the Gaussian kernel that best blurs
   * the printed pattern around the corner into the image, with the
   * covariance of that estimate, carried into each observation. A corner
   * the estimate declines has none. Corner positions are the same with or
   * without it.
   *
   * `None` (the default) is off: the measurement costs a few
   * milliseconds per corner, single-threaded (a 476-corner board adds
   * about 1–2 s per image), and a calibration does not need it. `true`
   * for another target is an error: the ChArUco detector does not
   * measure blur, and a ring grid with photometric centres
   * (`ringgrid.center_method = "photometric"`) reports each marker's blur
   * without it.
   */
  measure_blur?: boolean | null;
  /**
   * Minimum detected features for a view (or a camera's slot in a rig
   * view) to be kept, in every topology. `None` keeps the runner default
   * (4, the homography minimum). Raise it for detectors whose sparse
   * detections are unreliable — e.g. ring-grid decodes with < 8 markers
   * are noisy enough to poison a solve. A plain chessboard needs no
   * floor to stay consistent: where views share one target frame the
   * runner already keeps only views that span the whole board.
   */
  min_features_per_view?: number | null;
  /**
   * Ring-grid detector options, for the `ringgrid` target. `None` keeps
   * the detector's defaults.
   */
  ringgrid?: RinggridDetectorSpec | null;
}
/**
 * ChESS corner extractor overrides. The manifest's copy of the detector's
 * ChESS options (see [`DetectorSpec`]).
 */
export interface ChessCornersDetectorSpec {
  /**
   * @deprecated
   * Deprecated: removed in the next major release, as the corner detector
   * underneath removes its corner covariance. Leave it out: every corner
   * then counts alike, and the calibration estimates the noise from its
   * residuals. [`RinggridDetectorSpec::covariance`] and the covariances
   * observations carry (`cov_px`) stay.
   *
   * Attach the detector's per-corner position covariance to every
   * observation. Absent (the default) = off.
   *
   * The covariance is the image noise propagated through the corner
   * localizer, plus the localizer's systematic-error model. When present,
   * a calibration weights each corner by it (whitened residuals) and its
   * report gives the unit-weight scale factor σ̂₀ instead of an RMS in
   * pixels.
   *
   * Off by default, and not recommended for calibration. On real
   * chessboard and ChArUco images, weighting by it did not improve the
   * accuracy on held-out views and made it slightly worse on some
   * cameras; its stated uncertainty was no closer to the real scatter.
   * It even ranks corners in the wrong order: corners with a larger
   * reported covariance agree better with the calibrated geometry. Use it
   * as a report, not as a weight.
   *
   * Supported by the `chessboard` and `charuco` targets only: the
   * PuzzleBoard detector reports no corner covariance (under the ChESS
   * strategy it finds its corners on an upscaled image, for which none
   * is reported), and a ring grid states its markers' through
   * [`RinggridDetectorSpec::covariance`]. A manifest that sets it for
   * another target is an error.
   */
  covariance?: CornerCovarianceSpec | null;
  /**
   * Minimum corner strength for a detected corner to enter the grid
   * builder. `None` keeps the detector default (`33.0`). The floor is on
   * the strategy's response scale, of the image the corner finder runs on
   * (for a PuzzleBoard under ChESS, and with `upscale_2x`, the image
   * upscaled 2×); under Radon the default never binds.
   *
   * The default drops weakly-firing corners, which is the right trade
   * whenever corners are plentiful. Set `0.0` to disable it on small or
   * soft image tiles, where the floor can remove a third of the board and
   * the resulting sparse view conditions worse than the weak corners did.
   */
  min_corner_strength?: number | null;
  /**
   * How each corner the strategy finds is placed to sub-pixel accuracy.
   * `None` (the default) is, for a chessboard or a PuzzleBoard under the
   * ChESS strategy, the saddle point at its default tuning; otherwise the strategy's own
   * localizer (ChESS's centre of mass, Radon's peak fit).
   *
   * `{ saddle_point = {} }` fits a quadratic surface to the image around
   * each corner (with either strategy); `{ center_of_mass = {} }` is
   * ChESS's own centre of mass, with no refiner (with the ChESS strategy
   * only); `{ radon_locator = {} }` (deprecated) is ChESS located by
   * Radon: ChESS finds the corners and each moves to the nearest corner
   * of a whole-image Radon detection (with the ChESS strategy only). See
   * [`CornerRefinerSpec`].
   */
  refiner?: CornerRefinerSpec | null;
  /**
   * Corner detector. `None` keeps ChESS.
   */
  strategy?: CornerStrategySpec | null;
  /**
   * Acceptance threshold on the corner response. `None` keeps the
   * strategy's default.
   *
   * Under ChESS it is an absolute floor on the raw response: a corner is
   * kept when its response exceeds it. Under Radon it is a fraction in
   * `(0, 1]` of the frame's maximum response. The response is that of the
   * image the corner finder runs on: for a PuzzleBoard under ChESS, and
   * with `upscale_2x`, the image upscaled 2×.
   *
   * A sibling `threshold_mode` key is rejected by `deny_unknown_fields`:
   * the corner detector has no threshold mode.
   */
  threshold_value?: number | null;
  /**
   * Find a ChArUco board's corners on a copy of the image upscaled 2×
   * (bilinear). Absent or `false` (the default) finds them on the image
   * as given.
   *
   * Set it for boards with small squares (about 35 px and less), where
   * the detector can otherwise lose part of the board or all of it. On
   * larger or softer squares it can lose corners instead, and it costs
   * time.
   *
   * Positions and the refiner's pixel quantities stay in pixels of the
   * image as given; `threshold_value` and `min_corner_strength` act on
   * the copy's responses.
   *
   * For the `charuco` target under the ChESS strategy only. An error for
   * a chessboard, for a PuzzleBoard (whose ChESS corner finder always
   * runs on such a copy, so `false` is an error there too), under the
   * Radon strategy (which supersamples the image 2× itself), and
   * together with `covariance` (neighbouring pixels of the copy share
   * their noise, which the covariance does not model).
   */
  upscale_2x?: boolean | null;
}
/**
 * @deprecated
 * Per-corner covariance options; see [`ChessCornersDetectorSpec::covariance`],
 * with which they are deprecated.
 * The manifest's copy of the detector's covariance options (see
 * [`DetectorSpec`]).
 */
export interface CornerCovarianceSpec {
  /**
   * The image noise that the propagated covariance is expressed in.
   * Defaults to `estimate`: the noise is estimated from each image, which
   * is unreliable on JPEG or demosaiced images; give `stated` for those.
   */
  image_noise?: ImageNoiseSpec & string;
}
/**
 * The saddle-point refiner's tuning: see [`CornerRefinerSpec::SaddlePoint`].
 * Each field left out keeps the detector's default (stated on each field).
 * The determinant thresholds are on the quadratic fitted to the 8-bit gray
 * levels, whose Hessian is in gray levels per pixel².
 */
export interface SaddlePointRefinerSpec {
  /**
   * @deprecated
   * Deprecated: a constant, `1e-3`, from the next major release on. Leave
   * it out.
   *
   * Margin on the fitted Hessian's determinant (finite, `>= 0`): a saddle
   * needs `det(H) < −det_margin`. `None` keeps `1e-3`.
   */
  det_margin?: number | null;
  /**
   * @deprecated
   * Deprecated: a constant, 1.5, from the next major release on. Leave it
   * out.
   *
   * Largest move from the detector's position to the fitted saddle, in
   * pixels, in `[0, 16.5]` (and in effect at most `radius + 0.5`). `None`
   * keeps 1.5.
   */
  max_offset?: number | null;
  /**
   * @deprecated
   * Deprecated: a constant, `1e-4`, from the next major release on. Leave
   * it out.
   *
   * Smallest `|det(H)|` of an accepted fit (finite, `>= 0`). `None`
   * keeps `1e-4`.
   */
  min_abs_det?: number | null;
  /**
   * Half-size of the fitted patch in pixels, in `1..=16` (the patch is
   * `(2·radius + 1)²`). `None` keeps 2.
   */
  radius?: number | null;
}
/**
 * @deprecated
 * The Radon locator's settings: see [`CornerRefinerSpec::RadonLocator`],
 * with which they are deprecated.
 */
export interface RadonLocatorSpec {
  /**
   * How far the Radon corner may lie from the ChESS corner it locates,
   * in pixels of the input image, in `[0.05, 4.0]`. `None` keeps 1.0.
   */
  max_distance_px?: number | null;
  /**
   * What happens to a ChESS corner left without a Radon corner: `"drop"`
   * (the default) or `"keep_chess"`.
   */
  on_unmatched?: UnmatchedCornerSpec | null;
  /**
   * The Radon detection's response floor, a fraction in `(0, 1]` of the
   * frame's strongest Radon response. `None` keeps 0.05, low enough to
   * keep the corners of a dimly lit part of the board.
   */
  threshold_value?: number | null;
}
/**
 * [`CornerRefinerSpec::CenterOfMass`]'s settings: none today
 * (`{ center_of_mass = {} }`).
 */
export interface CenterOfMassRefinerSpec {}
/**
 * Ring-grid detector overrides (see [`DetectorSpec::ringgrid`]).
 */
export interface RinggridDetectorSpec {
  /**
   * How each marker's centre is estimated. `None` keeps `"ellipse"`, the
   * projective centre of the fitted ellipses: fast, and accurate on sharp
   * images. `"photometric"` fits the blurred marker pattern instead, for
   * blurred or low-contrast images, at about 2.5x the detection time.
   */
  center_method?: RinggridCenterSpec | null;
  /**
   * Weight each marker by its centre's error covariance. Absent (the
   * default) = off: every marker counts alike.
   *
   * When present, each marker carries the photometric fit's total centre
   * error covariance (px²): the fit's statistical covariance, with a
   * floor for sharp markers, plus the systematic displacement a blur
   * gradient across the marker predicts. A calibration whitens each
   * residual by it, so blurred markers count less, and its report gives
   * the unit-weight scale factor σ̂₀ instead of an RMS in pixels; a
   * robust loss's scale is then in units of each marker's own σ.
   *
   * Requires `center_method = "photometric"` (ellipse centres carry no
   * covariance); a manifest that sets it with ellipse centres is an
   * error. It changes neither the markers nor their positions: only
   * markers the photometric fit refined are features, and each has a
   * covariance (a marker the fit declined, whose edge-based centre is
   * biased under blur, is left out with or without it).
   */
  covariance?: RinggridCovarianceSpec | null;
  /**
   * Detect the rings a second time through the lens model of a first
   * calibration. Absent (the default) = off: one detection, without a
   * lens model.
   *
   * Without a lens model the detector models each marker through the
   * board homography and a per-marker affine map, which cannot bend with
   * a strong lens distortion across the marker: on a lens with `k1`
   * about −0.4, a centre is pulled towards the principal point by a few
   * hundredths of a pixel at 18 px outer radius in the image and by up
   * to a tenth at 40 px. A calibration absorbs that pull at a small
   * reprojection error while its focal length, distortion and poses
   * move.
   *
   * When present, a run calibrates once, re-detects every camera's
   * images through its calibrated camera, and calibrates again from those
   * detections, with the same configuration and seed; the result is the
   * second calibration's, and the result records the first. Ellipse
   * centres are then fitted in the camera's undistorted frame;
   * photometric centres are still fitted in the image, through the best
   * projective map of the marker's undistorted neighbourhood, which
   * removes most of the pull but not all. The gain is shown on synthetic
   * views only; on real captures it is not yet shown. A camera whose
   * first calibration fails the run's quality checks, or whose lens
   * cannot map its whole image one to one, keeps its plain detections;
   * when the second calibration fails, the first is the result and the
   * record says why. It costs a second detection (one plain and four
   * through the lens per image) and a second calibration: about four
   * times the run time of a single pass on six synthetic views of one
   * camera without a detection cache. The step belongs to
   * the run (`DatasetRun`, `vcal`, the Python dataset runner, a project
   * run); the input converters (`build_*_input`) and `detect_target`
   * refuse it.
   */
  distortion_aware?: RinggridDistortionAwareSpec | null;
  /**
   * Floor on the detector's per-marker confidence, dimensionless in
   * `[0, 1]`. `None` keeps the detector's floor of 0.03, which drops only
   * markers too weak to fit. The confidence is a product of factors in
   * `[0, 1]`. With ellipse centres one of them is the edge sharpness
   * `1 / (1 + (w / 3 px)²)`, so a floor `c` keeps only markers whose outer
   * edge width `w` is at most `3 · √(1/c − 1)` px (0.17: 6.6 px); with
   * photometric centres it is the centre's precision `1 / (1 + σ /
   * 0.03 px)`, `σ` its predicted error, so the floor keeps markers with
   * `σ` at most `0.03 · (1/c − 1)` px (0.17: 0.15 px).
   */
  min_confidence?: number | null;
}
/**
 * Per-marker covariance options; see [`RinggridDetectorSpec::covariance`].
 * The manifest's copy of the detector's ring-centre covariance option (see
 * [`DetectorSpec`]).
 *
 * In JSON / TOML: `{}`. It has no options yet.
 */
export interface RinggridCovarianceSpec {}
/**
 * The second, distortion-aware detection pass; see
 * [`RinggridDetectorSpec::distortion_aware`].
 *
 * In JSON / TOML: `{}`. It has no options yet.
 */
export interface RinggridDistortionAwareSpec {}
/**
 * Laser-line extraction parameters. Consumed by the
 * runner's injected `LaserPixelExtractor`; hashed (canonical JSON)
 * into the detection-cache key so edits re-extract. The runner itself
 * applies `min_points`, `target_margin_m` and `line_sigma_px`, and the last
 * two are not part of the key.
 */
export interface LaserExtractionSpec {
  /**
   * The width of the laser line in the image: the Gaussian σ of its
   * profile along the scan direction, in pixels, on a plain white part of
   * the target. With it each laser point is corrected for the pattern it
   * lies on: where the brightness of the target changes across the line,
   * the line's measured centre is pulled toward the brighter side by about
   * `line_sigma_px² · d ln(brightness)/dy`, which the target image of the
   * same view gives. Measure it: it belongs to one extractor and one focus
   * of the laser, so there is no default value. It needs a target image of
   * every laser image, of the same camera, view and size, exposed so that
   * its white is not saturated, with nothing moved between the two. The
   * target image is read also where the target was not found in it or its
   * detection was rejected. One that was excluded from the calibration is
   * not read, and its laser image is then an error. A correction to first
   * order; it adds no term to the uncertainty. Applied after `target_margin_m`. Finite, above 0 and at most 5. Absent
   * (the default) corrects nothing.
   */
  line_sigma_px?: number | null;
  /**
   * Minimum extracted points for a usable laser view. Views below
   * the bar are dropped (single camera) or become gap slots (rig).
   * Must be at least 2 (a line needs two points); 0/1 would let an
   * empty extraction pass as usable and leave the plane
   * unconstrained.
   */
  min_points?: number;
  /**
   * Negative-edge response threshold.
   */
  neg_thresh?: number;
  /**
   * Positive-edge response threshold.
   */
  pos_thresh?: number;
  /**
   * Scan direction. `cols` walks image columns (one point per
   * column; for laser lines running mostly left-to-right), `rows`
   * walks image rows.
   */
  scan_axis?: LaserScanAxis & string;
  /**
   * Gaussian derivative sigma in pixels for the edge detector.
   */
  sigma?: number;
  /**
   * How far outside the pattern a laser point may lie, in metres;
   * points farther out are left out of the calibration. For a target whose
   * surroundings are not in its plane, such as the frame of a display: the
   * margin is then the flat border around the pattern, less a millimetre or
   * two. The pattern is the rectangle that holds every feature detected in
   * the run. A point is placed on the target by the features the same
   * camera saw in the same view, to about a millimetre, so a laser image
   * whose camera did not detect the target in that view is left out too.
   * Finite and at least 0. Absent (the default) keeps every point.
   */
  target_margin_m?: number | null;
}
/**
 * Frame conventions for the robot pose stream.
 *
 * All three components are required (no defaults). Each is a closed
 * enum so the runtime supports a finite, validated set of conventions.
 */
export interface PoseConvention {
  /**
   * How rotation is parameterised in the file.
   */
  rotation_format: RotationFormat;
  /**
   * Which transform the pose row encodes.
   */
  transform: TransformConvention;
  /**
   * Translation units in the file.
   */
  translation_units: TranslationUnits;
}
/**
 * Where and how robot poses are stored on disk.
 */
export interface RobotPoseSource {
  /**
   * Column / field mapping from the user's file to the canonical
   * fields the converter consumes. Required for the tabular formats
   * (`csv` / `json` / `jsonl`) unless `matrix_field` is set; must be
   * absent for `rowmajor4x4` and `counted4x4`, whose matrix layout is
   * fixed.
   */
  columns?: PoseColumnMap | null;
  /**
   * File-format selector.
   */
  format: RobotPoseFormat;
  /**
   * For `json` / `jsonl` files whose rows store the whole pose as a
   * single nested 4×4 (or flat-16) array field, names that field
   * (e.g. `"tcp2base"`). Mutually exclusive with `columns`; requires
   * `pose_convention.rotation_format = matrix4x4_row_major`.
   * Translation comes from the matrix's fourth column, scaled by
   * `translation_units`. No `pose_id` ⇒ `by_index` pairing only.
   */
  matrix_field?: string | null;
  /**
   * Path to the pose file, relative to the manifest directory
   * unless absolute.
   */
  path: string;
}
/**
 * Mapping from user-defined column / field names to the canonical
 * pose fields. All seven of `tx, ty, tz, qx, qy, qz, qw` are required
 * when `rotation_format` is a quaternion; the runner rejects partial
 * mappings as a fail-fast event.
 */
export interface PoseColumnMap {
  /**
   * Optional view-id column (string or integer). When absent, the
   * pose row index is used as the implicit pose id.
   */
  pose_id?: string | null;
  /**
   * Rotation columns. Length and meaning depend on the
   * `pose_convention.rotation_format`.
   */
  rotation: string[];
  /**
   * Translation x column.
   */
  tx: string;
  /**
   * Translation y column.
   */
  ty: string;
  /**
   * Translation z column.
   */
  tz: string;
}
/**
 * What a project leaves out of its dataset.
 *
 * Image paths are relative to the dataset's folder unless absolute, and
 * `/`-separated; they match the images the manifest lists after both are
 * made absolute and their `.` and `..` folded.
 *
 * In TOML:
 *
 * ```toml
 * [exclude]
 * views  = [{ view = { token = "0012" }, note = "robot pose glitch" }]
 * images = [{ camera = "cam1", image = "cam1/0003.png" }]
 * [[exclude.features]]
 * camera = "cam0"
 * image  = "cam0/0005.png"
 * points = [[0.03, 0.06, 0.0]]
 * ```
 */
export interface Exclusions {
  /**
   * Single features of one camera's detection in one image.
   */
  features?: FeatureExclusion[];
  /**
   * One camera's image of a view; the view keeps its other cameras.
   */
  images?: ImageExclusion[];
  /**
   * Whole views: every camera's image of the view, its robot pose and
   * its laser frames.
   */
  views?: ViewExclusion[];
}
/**
 * Features of one camera's detection in one image, left out.
 *
 * A feature is named by its target point as the detector labelled it,
 * before a rig turns a plain chessboard's labels to agree with its other
 * cameras: the detection a review shows. A point matches a feature within
 * a micrometre in each coordinate. A point that matches no feature of the
 * detection leaves nothing out and is not an error, since what the
 * detector finds is known only once it has run.
 */
export interface FeatureExclusion {
  /**
   * The camera's id in the manifest.
   */
  camera: string;
  /**
   * The image, one of the camera's.
   */
  image: string;
  /**
   * Why, for the reader; the calibration does not read it.
   */
  note?: string | null;
  /**
   * The target points of the features to leave out, metres.
   */
  points: [number, number, number][];
}
/**
 * One camera's image of a view, left out.
 *
 * The camera is named with the image because a tiled image holds several
 * cameras' views.
 */
export interface ImageExclusion {
  /**
   * The camera's id in the manifest.
   */
  camera: string;
  /**
   * The image, one of the camera's.
   */
  image: string;
  /**
   * Why, for the reader; the calibration does not read it.
   */
  note?: string | null;
}
/**
 * A view left out, with every camera's image of it.
 */
export interface ViewExclusion {
  /**
   * Why, for the reader; the calibration does not read it.
   */
  note?: string | null;
  /**
   * Which view.
   */
  view: ViewRef;
}
/**
 * Thresholds of the quality checks.
 *
 * Every default is a limit a well-planned calibration of a perspective
 * camera clears, and that a calibration with a known planning flaw (views
 * bunched in one part of the image, near-identical board poses) does not.
 * The expected feature noise has no default: it depends on the detector,
 * the target and the optics.
 */
export interface QualityThresholds {
  /**
   * Share of the image's coverage cells, in `[0, 1]` and at most
   * `coverage_warn_below`, below which the coverage check fails. Default
   * `0.3`: the views reached little more than one quadrant of the image,
   * so the rest of it, corners included, is extrapolated.
   */
  coverage_fail_below?: number;
  /**
   * Share of the image's coverage cells, in `[0, 1]`, below which the
   * coverage check warns. Default `0.5`: features in fewer than half of
   * the cells leave the distortion to be extrapolated over the rest.
   */
  coverage_warn_below?: number;
  /**
   * Expected noise of one feature coordinate, σ₀, in pixels per axis
   * (> 0). `None` (the default) leaves the variance-factor check not
   * applicable: there is no universal value, since it depends on the
   * detector, the target and the image quality. State it to test whether
   * the residuals are consistent with it.
   */
  expected_feature_noise_px?: number | null;
  /**
   * The distance above which the laser-crossing check fails, metres
   * (> 0), at least `laser_crossing_warn_m`; the views with a crossing
   * above it are named. Default `None`: the check does not fail.
   */
  laser_crossing_fail_m?: number | null;
  /**
   * Largest acceptable distance between two laser lines where they cross
   * on the target, metres (> 0): for a pair of cameras the median over
   * its views. A pair above it is named and the laser-crossing check
   * warns. Default `None`; with neither this nor `laser_crossing_fail_m`
   * set there is no such check, because what is acceptable depends on
   * what the rig measures.
   */
  laser_crossing_warn_m?: number | null;
  /**
   * Largest acceptable absolute correlation of two parameters of one
   * camera, in `(0, 1]`; a pair above it is named and the check warns.
   * Default `0.99`: at that level the data determines the pair's sum or
   * difference, not the two parameters, so each one's value is mostly the
   * trade-off's choice. The two focal lengths `fx` and `fy` are left out:
   * the board's distance scales both, so they correlate almost fully in
   * every planar calibration, while their ratio is well determined.
   */
  max_parameter_correlation?: number;
  /**
   * Largest acceptable projection σ anywhere in the image, in pixels
   * (> 0); above it the check warns. Default `1.0`: where the views
   * covered the image, σ stays a fraction of a pixel; it exceeds a pixel
   * where the distortion is extrapolated, typically in corners the board
   * never reached. The map is conservative for uses that re-estimate the
   * camera's pose, so the check warns rather than fails.
   */
  max_projection_sigma_px?: number;
  /**
   * Largest acceptable predicted scatter of the worst combination of the
   * shared parameters over its stated σ, once the error's second-order
   * term is counted (≥ 1); above it the covariance-linearity check warns,
   * naming the combination. Default `1.2`: on synthetic stereo rigs and
   * single cameras whose error the covariance describes the prediction
   * stayed at or below 1.06, and every stereo capture predicted above 1.3
   * scattered 1.4–3 times its σ along that combination.
   */
  max_second_order_scatter?: number;
  /**
   * Largest acceptable σ inflation `1/√(1 − R²)` of one camera parameter,
   * R its multiple correlation with the camera's other parameters (≥ 1);
   * above it the conditioning check warns, naming the parameter and the
   * partners it trades off against. The other focal length is left out
   * of a focal length's regressors, and the other radial coefficients out
   * of a radial coefficient's. Default `7.0`: a pair at the correlation
   * limit 0.99 inflates both by 7.09; well-determined sensor tilts
   * measured 1.2–5, tilts the data cannot separate from the principal
   * point or the tangential terms 14–2900.
   */
  max_sigma_inflation?: number;
  /**
   * Largest acceptable mean normalized residual of one view, in units of
   * the noise level σ̂ (> 0); a view above it is named and the check warns.
   * Default `3.0`: the mean of `|r| / σ̂` over Gaussian inliers is about
   * 1.25, so a view at 3 has residuals well over twice the typical ones,
   * as from a misdetection, motion blur or a wrong robot pose.
   */
  max_view_residual?: number;
  /**
   * How near the laser's mirror reflection a crossing may be seen to
   * count in the laser-crossing check, degrees in `[0, 180]`; `0` counts
   * every crossing. Default `20`: under a cover, light from the cover's
   * top joins the line there and moves it, by some tenths of a
   * millimetre in height. Without known laser apexes every crossing
   * counts.
   */
  min_mirror_angle_deg?: number;
  /**
   * Significance level α of the two-sided χ² variance-factor test, in
   * `(0, 1)`. Default `0.01`: a result consistent with σ₀ fails the test
   * once in a hundred calibrations.
   */
  variance_test_alpha?: number;
}
/**
 * The seed a calibrated run started from, as its record keeps it.
 */
export interface RunSeed {
  /**
   * What the workflow took from the seed: `<camera>.lens`,
   * `<camera>.cam_se3_rig`, `<camera>.laser_plane` and `handeye`, in the
   * seed's camera order.
   */
  applied: string[];
  /**
   * What the seed holds that the workflow does not use, labelled the
   * same way.
   */
  ignored?: string[];
  /**
   * Where the seed came from, as the project file (or the run's options)
   * named it.
   */
  source: SeedSource;
  /**
   * The seed as it was resolved: the values the run started from, in
   * the seed's own rig frame.
   */
  value: DeviceSeed;
}
/**
 * The device quantities a calibration starts from, by camera id: a
 * datasheet's nominal values or a previous calibration's estimates.
 *
 * A seed is an initial value, not a prior, and it carries no uncertainty.
 * The one place it limits a solve is a Scheimpflug sensor's weakly
 * determined tilt: planar intrinsics refines within bounds around a seeded
 * tilt, and a laserline device holds it. It holds what belongs to the hardware:
 * each camera's lens, its mount in the rig, its laser plane and the rig's
 * hand-eye. Nothing of a capture is in it (no target poses, robot-pose
 * corrections or residuals), and no configuration: the camera model is the
 * config's, and a calibrated lens must be of that model.
 *
 * Units are the pipeline's: pixels, radians and metres. A seed is made by
 * [`from_spec`](Self::from_spec) or
 * [`from_calibration`](Self::from_calibration), not transcribed by hand;
 * its JSON form is how it is stored.
 *
 * The rig frame of the mounts and the hand-eye is the seed's own (a
 * drawing's frame, or the reference camera of the run it came from). The
 * derivations that take a `reference` camera re-express them so that
 * camera's mount is the identity, as a rig problem's gauge requires; laser
 * planes are in their camera's frame and need no change.
 */
export interface DeviceSeed {
  /**
   * The cameras, ids unique; at least one.
   */
  cameras: SeedCamera[];
  /**
   * Where the seed came from, for its reader.
   */
  description?: string | null;
  /**
   * The rig on the robot, in the seed's rig frame (see
   * [`SeedCamera::cam_se3_rig`]).
   */
  handeye?: SeedHandeye | null;
  /**
   * Format version, [`DEVICE_SEED_VERSION`].
   */
  version: number;
}
/**
 * One camera of a [`DeviceSeed`].
 */
export interface SeedCamera {
  /**
   * Camera-from-rig (`T_C_R`) in the seed's rig frame. Every camera has
   * one or none does; a seed of one camera without it has the camera's
   * frame as its rig frame.
   */
  cam_se3_rig?: Iso3Schema | null;
  /**
   * The camera's id in the dataset manifest.
   */
  id: string;
  /**
   * `[width, height]` in pixels of the images the values are for (the
   * tile, for a camera that is a region of a larger sensor). A seed for
   * another image size (another binning or region) is for another
   * camera.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_size: [number, number];
  /**
   * The camera's laser plane, in the camera's own frame.
   */
  laser_plane?: LaserPlane | null;
  /**
   * The lens: intrinsics, distortion and sensor tilt.
   */
  lens: SeedLens;
}
/**
 * JSON Schema proxy for [`Iso3`] (`nalgebra::Isometry3<f64>`).
 *
 * `nalgebra` does not implement [`schemars::JsonSchema`], so `*Export` and
 * parameter types that embed [`Iso3`] annotate the field with
 * `#[cfg_attr(feature = "schemars", schemars(with = "Iso3Schema"))]`
 * (or `Vec<Iso3Schema>` / `Option<Iso3Schema>`). This proxy mirrors the exact
 * serde wire format of `Isometry3`:
 * `{ "rotation": [qx, qy, qz, qw], "translation": [tx, ty, tz] }`.
 *
 * It exists only to describe that shape to `schemars`; it is never
 * constructed at runtime.
 */
export interface Iso3Schema {
  /**
   * Unit quaternion `[qx, qy, qz, qw]` (i, j, k, w order).
   *
   * @minItems 4
   * @maxItems 4
   */
  rotation: [number, number, number, number];
  /**
   * Translation `[tx, ty, tz]` in meters.
   *
   * @minItems 3
   * @maxItems 3
   */
  translation: [number, number, number];
}
/**
 * Laser plane in camera frame: unit normal + signed distance.
 *
 * The plane equation is: n̂ · p + d = 0
 * where p is a point in camera coordinates.
 *
 * A plane may carry a [`bend`](Self::bend), when the calibration estimated
 * one: the laser's sheet then leaves the plane by up to a few tenths of a
 * millimetre. Measure with [`intersect`](Self::intersect) or
 * [`point_distance`](Self::point_distance), which follow the bent sheet;
 * [`normal`](Self::normal) and [`distance`](Self::distance) are the plane
 * closest to it.
 *
 * A plane is valid by construction: its normal has unit length (within
 * `1e-9`) and every value is finite, and a plane read from JSON is checked
 * the same way.
 */
export interface LaserPlane {
  /**
   * The bend of the laser's sheet, when one was estimated. Absent: the
   * sheet is the plane.
   */
  bend?: LaserBend | null;
  /**
   * Signed distance from camera origin
   */
  distance: number;
  /**
   * Unit normal vector in camera frame. Serializes as `[nx, ny, nz]`.
   *
   * @minItems 3
   * @maxItems 3
   */
  normal: [number, number, number];
}
/**
 * The bend of a laser's light sheet: how it leaves the plane it is given
 * with.
 *
 * A line laser projects a cone rather than a plane when its beam does not
 * meet the line optics at a right angle. With the plane `n̂ · p + d = 0`,
 * the foot `a` on it of the laser's apex (the point its fan of rays spreads
 * from) and `q = p − a`, a point of the sheet satisfies
 *
 * ```text
 * n̂ · p + d = κ (|q| − g · q)
 * ```
 *
 * a circular cone with its tip at `a`. `κ`, the bend, is in radians: the
 * angle between the sheet's rays and the plane at a right angle to the
 * cone's axis, to first order. At `κ = 0` the sheet is the plane.
 *
 * `g`, dimensionless, is a vector in the plane that says which plane the
 * bend is given with. The term `κ g · q` is linear in `q`, so another `g` tilts the plane
 * and leaves the sheet where it is. The calibration takes the
 * least-squares gradient of `|q|` over its laser points, which makes the
 * plane the one closest to the sheet there: a reader that knows only the
 * plane is then as close to the sheet as a plane can be. `g` is a choice
 * of coordinates and not a measured value, so it has no uncertainty.
 *
 * A bend may carry a [`LaserShape`], a finer correction over the fan, whose
 * term is added to the right side.
 *
 * Every value is finite, and `κ` is below
 * [`MAX_BEND_RAD`](Self::MAX_BEND_RAD) in size.
 */
export interface LaserBend {
  /**
   * The laser's apex in the plane's frame, metres. Only its foot on the
   * plane matters.
   *
   * @minItems 3
   * @maxItems 3
   */
  apex: [number, number, number];
  /**
   * The bend `κ`, radians, positive where the sheet leaves the plane to
   * the side its normal points to.
   */
  bend_rad: number;
  /**
   * The gradient `g` of `|q|` that the plane carries, a vector in the
   * plane, dimensionless.
   *
   * @minItems 3
   * @maxItems 3
   */
  gradient: [number, number, number];
  /**
   * The shape of the sheet beyond its bend, when one was estimated.
   */
  shape?: LaserShape | null;
}
/**
 * The shape of a laser's light sheet beyond its [`LaserBend`]: a smooth
 * correction over the fan the laser lines covered.
 *
 * With `q` as in [`LaserBend`] and `φ` its angle in the plane from the
 * fan's `middle` (positive from it toward `n̂ × middle`), the sheet's
 * equation gains
 *
 * ```text
 * n̂ · p + d = κ (|q| − g · q) + |q| Σ cₖ Pₖ(t),   k = 3 … 6
 * t = φ / half_angle, held at −1 and 1 beyond the fan
 * ```
 *
 * with the Legendre polynomials `Pₖ` and a rounded hold: where `|φ|` is 95
 * to 105 % of the half angle, `|t| = 1 − 5 (1.05 − |φ| / half_angle)²`, so
 * the sheet has no kink at the fan's ends. Their first two orders are the
 * plane's own and the next is the bend's, so the sum starts at the third.
 * The coefficients `cₖ` are in radians: at a coefficient of 0.1 mrad a
 * sheet 0.2 m from the laser leaves the bent one by up to 20 µm.
 *
 * Beyond the fan the correction keeps the value of the fan's end: lines
 * say nothing of the sheet there, and a polynomial grows without bound.
 *
 * The correction belongs to the camera as much as to the laser. An error
 * of the line's row that depends only on the image column, from the lens
 * or the extraction, draws the same shape: use it with the camera and the
 * line extraction it was fitted with.
 *
 * Every value is finite, `middle` has unit length, `half_angle` is above 0
 * and below 90°, and each coefficient is below
 * [`MAX_COEFFICIENT_RAD`](Self::MAX_COEFFICIENT_RAD) in size.
 */
export interface LaserShape {
  /**
   * The coefficients of the Legendre polynomials of order 3, 4, 5 and 6,
   * radians, positive where the sheet leaves the plane to the side its
   * normal points to.
   *
   * @minItems 4
   * @maxItems 4
   */
  coefficients_rad: [number, number, number, number];
  /**
   * Half the angle of that fan, radians.
   */
  half_angle_rad: number;
  /**
   * The middle of the fan the laser lines covered: a unit vector in the
   * plane, from the apex's foot.
   *
   * @minItems 3
   * @maxItems 3
   */
  middle: [number, number, number];
}
/**
 * Scheimpflug tilt parameters (OpenCV-compatible).
 */
export interface ScheimpflugParams {
  /**
   * Tilt around X axis in radians. OpenCV's spelling of the tilt
   * parameters, `tau_x`, is accepted on input.
   */
  tilt_x: number;
  /**
   * Tilt around Y axis in radians. OpenCV's spelling of the tilt
   * parameters, `tau_y`, is accepted on input.
   */
  tilt_y: number;
}
/**
 * An image a run left out, with the reason.
 */
export interface LeftOutImage {
  /**
   * The camera's id in the manifest.
   */
  camera: string;
  /**
   * The image, relative to the data root (absolute when outside it),
   * `/`-separated.
   */
  image: string;
  /**
   * Why it was left out.
   */
  reason: RejectReason;
}
/**
 * A view of a calibration as its lasers measure it.
 */
export interface CalibrationSnap {
  /**
   * Where two lines cross, by their cameras.
   */
  crossings: LaserCrossing[];
  /**
   * The height the laser reads at each point against the target's pose:
   * one little-endian `f32` per point, metres, positive toward the
   * camera.
   */
  heights: BlobRef;
  /**
   * What a crossing's distance is held to.
   */
  limits: CrossingLimits;
  /**
   * The laser lines, in camera order: how many of the points each has.
   */
  lines: SnapLine[];
  /**
   * Every line's points, one line after the other: little-endian `f32`
   * `x, y, z`, metres, rig frame.
   */
  positions: BlobRef;
}
/**
 * Two laser lines where they cross: one point of the surface, measured by
 * two camera-laser pairs.
 */
export interface LaserCrossing {
  /**
   * The angle between the two lines, degrees, at most 90.
   */
  angle_deg: number;
  /**
   * The two cameras, the lower index first.
   *
   * @minItems 2
   * @maxItems 2
   */
  cameras: [number, number];
  /**
   * The distance between the two lines along `normal`, metres: positive
   * where the first camera's line is nearer the frame's origin.
   */
  distance_m: number;
  /**
   * How near the crossing is seen to the laser's mirror reflection,
   * degrees: the smallest
   * [`mirror_angle_deg`](super::LaserSnapLine::mirror_angle_deg) of
   * either line's points within the half width. `None` when it is not
   * known, as always from [`laser_crossings`], which knows no lasers.
   */
  mirror_angle_deg?: number | null;
  /**
   * The unit common perpendicular of the two lines, the surface's normal
   * there, on the side of the frame's origin.
   *
   * @minItems 3
   * @maxItems 3
   */
  normal: [number, number, number];
  /**
   * The crossing, midway between the two fitted lines, metres, in the
   * lines' frame.
   *
   * @minItems 3
   * @maxItems 3
   */
  point: [number, number, number];
  /**
   * Standard deviation of `distance_m` from the noise of the points,
   * metres. It allows for noise that is correlated over a few
   * millimetres of the line. An error of the calibration is not in it.
   */
  sigma_m: number;
}
/**
 * The run's quality thresholds on crossings; the project's for a run
 * without a record of its own.
 */
export interface CrossingLimits {
  /**
   * Metres; absent when none is set.
   */
  fail_m?: number | null;
  /**
   * A crossing seen nearer than this to the laser's mirror reflection,
   * degrees, is not judged.
   */
  min_mirror_angle_deg: number;
  /**
   * Metres; absent when none is set.
   */
  warn_m?: number | null;
}
/**
 * One laser line of a snap.
 */
export interface SnapLine {
  camera: number;
  /**
   * Its points, in order along the line.
   */
  points: number;
}
/**
 * One camera both runs have.
 */
export interface CameraDifference {
  /**
   * The camera's id.
   */
  id: string;
  /**
   * Its parameters side by side, when both runs use one camera model.
   */
  parameters: ParameterComparison;
  /**
   * Where the two calibrations project the same rays.
   */
  projection: ProjectionComparison;
}
/**
 * One parameter in two runs.
 */
export interface ParameterDifference {
  /**
   * `other − reference`.
   */
  delta: number;
  /**
   * `delta / reference_sigma`, signed: whether the change matters at
   * the precision the reference claims. Not a test: two runs of the same
   * observations can differ by many σ of either without disagreeing, and
   * by a fraction of one while disagreeing.
   */
  delta_over_reference_sigma?: number | null;
  /**
   * The parameter, as the covariance labels it without its camera
   * prefix (`fx`, `k1`, `tilt_x`).
   */
  label: string;
  /**
   * Its value in the other run.
   */
  other: number;
  /**
   * The other run's stated σ, likewise.
   */
  other_sigma?: number | null;
  /**
   * Its value in the reference.
   */
  reference: number;
  /**
   * The reference's stated σ; `None` when it did not estimate the
   * parameter or has no covariance.
   */
  reference_sigma?: number | null;
  /**
   * The test of the difference, when the data relation supports one.
   */
  test: DifferenceTest;
}
/**
 * One camera's fit in one run. The residual statistics are in-sample:
 * they compare like with like only between runs of the same observations
 * ([`DataRelation::Identical`], [`DataRelation::SameData`]); a run that
 * left out its worst features always has a lower residual.
 */
export interface CameraEvidence {
  /**
   * Its features in the calibration.
   */
  features: number;
  /**
   * The camera's id.
   */
  id: string;
  /**
   * Its image size `[width, height]`, pixels.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_size: [number, number];
  /**
   * The largest major-axis projection σ over a grid across the image,
   * pixels; `None` without a covariance of the camera's parameters.
   */
  max_projection_sigma_px?: number | null;
  /**
   * Its model; `None` for a general sensor homography, which no model
   * spec describes.
   */
  model?: CameraModelSpec | null;
  /**
   * The statistics of its reprojection error lengths (mean, RMS, median,
   * 95th percentile, largest), pixels; `None` without projected features.
   */
  reprojection?: ReprojectionStats | null;
  /**
   * Features the calibrated camera could not project.
   */
  unprojected: number;
  /**
   * The views it observed features in.
   */
  views: number;
}
/**
 * Summary statistics for reprojection errors.
 *
 * The percentiles (`median`, `p95`) interpolate linearly between order
 * statistics of the ascending-sorted errors, the default of numpy and
 * pandas: the `q`-quantile of `n` errors lies at fractional rank
 * `q * (n - 1)`, so the median of an even count is the mean of the middle
 * two. They are present when the statistics were computed from the errors
 * ([`from_errors`](Self::from_errors)), and absent when built from
 * aggregates ([`from_summary`](Self::from_summary)).
 */
export interface ReprojectionStats {
  /**
   * Number of points evaluated.
   */
  count: number;
  /**
   * Maximum reprojection error in pixels.
   */
  max: number;
  /**
   * Mean reprojection error in pixels.
   */
  mean: number;
  /**
   * Median reprojection error in pixels (the 50th percentile, linearly
   * interpolated); `None` when built from aggregates. `0.0` for no
   * errors, as the other statistics.
   */
  median?: number | null;
  /**
   * 95th percentile of the reprojection error in pixels, linearly
   * interpolated; `None` when built from aggregates.
   */
  p95?: number | null;
  /**
   * Root mean square error in pixels.
   */
  rms: number;
}
/**
 * One parameter of a camera.
 */
export interface CameraParameter {
  /**
   * The solve ended with it on a box bound (the reason the run has no
   * covariance). The bounds themselves are the workflow's own and not
   * recorded in the export.
   */
  at_bound: boolean;
  group: ParameterGroup;
  /**
   * Its label in the export's uncertainty (`fx`, `cam1.k1`).
   */
  label: string;
  /**
   * Its name in the camera model (`fx`, `k1`, `tilt_x`).
   */
  name: string;
  sigma: ParameterSigma;
  /**
   * `px` (intrinsics), `rad` (sensor tilt) or empty (a coefficient).
   */
  unit: string;
  value: number;
}
/**
 * One camera's model and parameters.
 */
export interface CameraParameterSet {
  camera: number;
  distortion: DistortionKind;
  /**
   * Its parameters in the solver's order; empty for a model the solver
   * does not estimate (`unsupported` says why).
   */
  parameters: CameraParameter[];
  projection: ProjectionKind;
  /**
   * `null` for a general sensor homography.
   */
  sensor?: SensorKind | null;
  unsupported?: string | null;
}
/**
 * Every parameter of every camera of the run, whatever its model: its
 * label in the export's uncertainty, name, group, value and unit, its σ
 * or why it has none (no covariance and the library's reason, held fixed,
 * not listed), and whether the solve ended with it on a bound. Also the
 * poses the run estimates (each camera's pose in a rig of several, the
 * hand-eye: translation in metres, axis-angle rotation in degrees, the σ
 * of the perturbation the covariance is over) and its laser planes (normal
 * and distance with their σ).
 */
export interface CameraParameterValuesArgs {
  run: RunRef;
}
/**
 * A run of a project: the project folder and the run's id (its folder
 * under `runs/`).
 */
export interface RunRef {
  /**
   * The project folder.
   */
  dir: UserPath;
  /**
   * The run's id, as `run-007`.
   */
  id: string;
}
/**
 * Every camera's parameters, in camera order, and the poses and laser
 * planes the run estimates besides them.
 */
export interface CameraParameters {
  cameras: CameraParameterSet[];
  /**
   * Each camera's laser plane; absent for a run without a laser.
   */
  planes?: PlaneParameter[];
  /**
   * Each camera's pose in a rig of several cameras, then the hand-eye;
   * absent for one camera without a robot.
   */
  poses?: PoseParameter[];
}
/**
 * A camera's laser plane, in the camera's frame.
 */
export interface PlaneParameter {
  /**
   * The bend of the laser's sheet, radians: `null` when the sheet was
   * fitted as a plane.
   */
  bend_rad?: number | null;
  camera: number;
  /**
   * The signed distance from the camera centre, metres.
   */
  distance_m: number;
  /**
   * Its name (`plane`, `cam1.plane`): its labels in the export's
   * uncertainty are `<label>.nx`, `.ny`, `.nz` and `.d`, and `.bend`
   * with a bend.
   */
  label: string;
  /**
   * The unit normal.
   *
   * @minItems 3
   * @maxItems 3
   */
  normal: [number, number, number];
  /**
   * The σ of `nx`, `ny`, `nz` (unitless; the covariance of a unit normal
   * has rank 2) and of the distance (metres), then of the bend (radians)
   * when there is one.
   */
  sigma: ParameterSigma[];
}
/**
 * A rigid pose the run estimates: a camera's pose in the rig, or the
 * hand-eye.
 */
export interface PoseParameter {
  /**
   * The camera whose pose in the rig it is; `null` for the hand-eye.
   */
  camera?: number | null;
  /**
   * Its name, `<to>_se3_<from>` (`cam1.cam_se3_rig`, `gripper_se3_rig`,
   * `rig_se3_base`): its labels in the export's uncertainty are
   * `<label>.rx … <label>.tz`.
   */
  label: string;
  /**
   * The rotation as an axis-angle vector, degrees: along the axis, as
   * long as the angle.
   *
   * @minItems 3
   * @maxItems 3
   */
  rotation_deg: [number, number, number];
  /**
   * The σ of `[rx, ry, rz, tx, ty, tz]`, the right perturbation
   * `pose·Exp(δ)` the covariance is over: small rotations about the
   * `from` frame's axes in degrees, then small translations along them
   * in metres. Not the σ of `rotation_deg`'s or `translation_m`'s
   * components, which the covariance does not give.
   */
  sigma: ParameterSigma[];
  /**
   * The translation, metres: the `from` frame's origin in the `to`
   * frame.
   *
   * @minItems 3
   * @maxItems 3
   */
  translation_m: [number, number, number];
}
/**
 * A camera's reprojection RMS in a run.
 */
export interface CameraRms {
  /**
   * The camera's id in the manifest.
   */
  id: string;
  /**
   * Pixels; absent without residuals.
   */
  rms_px?: number | null;
}
/**
 * One camera's statistics.
 */
export interface CameraStats {
  camera: number;
  /**
   * Mean, RMS and largest error length `|observed − projected|`, pixels,
   * over the records with a projection (all zero when there is none).
   */
  stats: ReprojectionStats;
  /**
   * Records without a projection (it diverged), not in `stats`.
   */
  unprojected: number;
  /**
   * The views it has records in.
   */
  views: number;
}
/**
 * One camera of a [`RunSummary`].
 */
export interface CameraSummary {
  /**
   * Its features in the calibration.
   */
  features: number;
  /**
   * The camera's id in the manifest.
   */
  id: string;
  /**
   * Its image size `[width, height]`, pixels (its region's, for a camera
   * cut from a larger image); `None` when the run did not record it.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_size?: [number, number] | null;
  /**
   * The root-mean-square reprojection error of its features, pixels:
   * √(mean of the squared error lengths); `None` without residuals.
   */
  rms_px?: number | null;
  /**
   * The views it saw.
   */
  views: number;
}
/**
 * Cancel the job `id`: a queued job at once, a running one at its next
 * image or solver iteration. A finished job is answered as it is.
 */
export interface CancelJobArgs {
  id: string;
}
/**
 * One camera's statistics in one view.
 */
export interface CellStats {
  camera: number;
  /**
   * Mean, RMS and largest error length `|observed − projected|`, pixels,
   * over the records with a projection (all zero when there is none).
   */
  stats: ReprojectionStats;
  /**
   * Records without a projection (it diverged), not in `stats`.
   */
  unprojected: number;
  view: number;
}
/**
 * A ChArUco board's overlay data.
 */
export interface CharucoDetail {
  /**
   * One per feature, in feature order.
   */
  corners: CornerDetail[];
  /**
   * The markers the board alignment kept.
   */
  markers: MarkerDetail[];
  /**
   * How well the corners are localized.
   */
  quality: CornerQuality;
  /**
   * Marker cells, of the board the detection was built from, whose bits
   * match another marker of the board better than the one the chosen
   * alignment places there: a misread or wrongly placed marker.
   */
  rejected_markers?: RejectedMarker[];
}
/**
 * One labelled board corner, aligned with a [`Feature`].
 */
export interface CornerDetail {
  /**
   * Directions of the two grid lines through the corner, radians in
   * `[0, 2π)`, as the corner stage measured them. Present on a chessboard
   * corner whose corner stage fitted at least one axis; `None` on ChArUco
   * and PuzzleBoard corners, whose detectors do not report them.
   *
   * @minItems 2
   * @maxItems 2
   */
  axes_rad?: [number, number] | null;
  /**
   * The detector's lattice label `[u, v]`: `u` along the board's +x, `v`
   * along its +y. A plain chessboard labels each view from its own
   * top-left corner; a ChArUco board and a PuzzleBoard label it on the
   * board (the PuzzleBoard on its master pattern).
   *
   * @minItems 2
   * @maxItems 2
   */
  grid: [number, number];
  /**
   * The ChArUco corner id, or the PuzzleBoard master corner id; `None`
   * on a chessboard.
   */
  id?: number | null;
  /**
   * The detector's corner score: higher is better, not comparable across
   * detectors.
   */
  score: number;
}
/**
 * One decoded ArUco marker of a ChArUco board.
 */
export interface MarkerDetail {
  /**
   * The board square it sits in, `[column, row]`.
   *
   * @minItems 2
   * @maxItems 2
   */
  cell: [number, number];
  /**
   * Bits read in the image that differ from the marker's code.
   */
  hamming: number;
  /**
   * The marker's dictionary id.
   */
  id: number;
  /**
   * The square's corners in image pixels, in the board's order: the
   * square's top-left on the board (the marker's own top-left) first,
   * then clockwise on the board.
   *
   * @minItems 4
   * @maxItems 4
   */
  quad_px: [[number, number], [number, number], [number, number], [number, number]];
  /**
   * The rotation, in quarter turns, that aligns the bits read in the
   * image with the dictionary's code.
   */
  rotation: number;
  /**
   * The decoding's confidence, in `[0, 1]`.
   */
  score: number;
}
/**
 * How well a detection's corners are localized, as the detector measured
 * it on the corners it returned.
 */
export interface CornerQuality {
  /**
   * Number of corners with enough labelled neighbours (six of the eight)
   * for the leave-one-out check: each such corner's position is
   * predicted from its neighbours.
   */
  local_residual_count: number;
  /**
   * RMS length of the leave-one-out residuals (observed minus predicted
   * position) over those corners, px; `None` when no corner qualifies.
   * The detectors report this aggregate only, not each corner's residual.
   */
  local_residual_rms_px?: number | null;
  /**
   * Median over the corners of their 1σ position uncertainty along the
   * least certain direction, px; `None` when no corner carries a
   * covariance. Goes with the deprecated corner covariance in the next
   * major release.
   */
  median_sigma_px?: number | null;
  /**
   * The image noise level, gray levels (1σ), the corner covariances were
   * computed with; `None` when no covariance was computed. Goes with the
   * deprecated corner covariance in the next major release.
   */
  noise_sigma?: number | null;
}
/**
 * A ChArUco marker cell whose bits match another marker of the board
 * better than the one the board places there.
 */
export interface RejectedMarker {
  /**
   * The board marker the cell's bits match best, over every marker of the
   * board and every rotation.
   */
  decoded_id: number;
  /**
   * The marker the board places in this cell under the chosen alignment.
   */
  expected_id: number;
  /**
   * The cell's corners in image pixels, in the board's order (as
   * [`MarkerDetail::quad_px`]).
   *
   * @minItems 4
   * @maxItems 4
   */
  quad_px: [[number, number], [number, number], [number, number], [number, number]];
  /**
   * The matcher's log-likelihood of the cell's bits under the decoded
   * marker: higher is better, comparable within one image.
   */
  score: number;
}
/**
 * A chessboard's overlay data.
 */
export interface ChessboardDetail {
  /**
   * The board's cell size in pixels (median labelled edge length);
   * `None` when no board was detected.
   */
  cell_size_px?: number | null;
  /**
   * One per feature, in feature order.
   */
  corners: CornerDetail[];
  /**
   * How well the corners are localized.
   */
  quality: CornerQuality;
}
/**
 * One term of a combination of parameters: a parameter and its weight, in
 * units of the parameter's σ.
 */
export interface CombinationTerm {
  /**
   * The parameter's label.
   */
  label: string;
  /**
   * The weight of `parameter / σ(parameter)` in the combination, in
   * `[-1, 1]` with the largest term at +1. Terms of equal weight and
   * opposite sign are a difference the combination measures.
   */
  weight: number;
}
/**
 * The project's runs `runs` side by side against the first, the reference:
 * each run's own evidence (its verdict, its covariance, each camera's fit),
 * and for each later run its data relation to the reference (read from the
 * records: independent, identical, the same data, nested, overlapping or
 * unknown), its configuration and exclusion changes, and per camera (matched
 * by id) its parameters with `Δ`, `Δ / σ_ref` and the test the relation
 * supports, and the projection difference's summary; the rig poses, the
 * hand-eye and the laser planes likewise. A test the relation does not
 * support is `not_available` with the reason. `options` are the library's
 * (`grid_columns` at most 1024). At least two runs; an unknown id is
 * `run_not_found`, runs the library cannot compare (other workflows, no
 * shared camera) are `invalid`.
 */
export interface CompareRunsArgs {
  /**
   * The project folder.
   */
  dir: UserPath;
  options?: CompareRunsOptions;
  /**
   * The run ids, the reference first.
   */
  runs: string[];
}
/**
 * The options of [`compare_runs`].
 */
export interface CompareRunsOptions {
  /**
   * How the projection difference aligns the two camera frames; default
   * [`Compensation::Rotation`].
   */
  compensation?: Compensation & string;
  /**
   * Grid columns of the projection difference, at least 1; default 64.
   * The rows follow from the image's aspect.
   */
  grid_columns?: number;
  /**
   * The thresholds each run's quality verdict is judged by.
   */
  thresholds?: QualityThresholds;
}
/**
 * One setting where two configurations differ.
 */
export interface ConfigChange {
  /**
   * The other run's value as JSON text; `None` where it has none.
   */
  other?: string | null;
  /**
   * The setting, as a path into the configuration's JSON
   * (`config.optimize.reprojection_loss`, `config.camera.fix[2]`).
   */
  path: string;
  /**
   * The reference's value as JSON text; `None` where it has none.
   */
  reference?: string | null;
}
/**
 * The config form of the workflow `topology`: the schema of its config
 * (`PlanarIntrinsicsConfig`, `RigHandeyeConfig`, …) and the library's
 * default configuration.
 */
export interface ConfigFormArgs {
  topology: ProblemKind;
}
/**
 * The configuration changes that make `config` (the workflow `topology`'s
 * config object, as a form edits it) from the library's defaults: the
 * fewest that do, as a project file stores them. The inverse of
 * `resolve_config`; an invalid config is a `config` error.
 */
export interface ConfigPatchArgs {
  config: unknown;
  topology: ProblemKind;
}
/**
 * Why a command, job or resource failed.
 */
export interface StudioError {
  /**
   * The field it is about, as a dotted path into the project file or
   * the manifest (`device.id`, `exclude.images[0]`, `pose_pairing`),
   * when there is one.
   */
  field?: string | null;
  /**
   * What the UI branches on.
   */
  kind: ErrorKind;
  /**
   * What it shows.
   */
  message: string;
  /**
   * The path the failure is about, when there is one.
   */
  path?: string | null;
  /**
   * The values to offer for `field` (`needs_input`).
   */
  suggestions?: string[];
}
/**
 * The corner stage's defaults under one strategy
 * (`detector.chess_corners`).
 */
export interface CornerDefaults {
  /**
   * `chess_corners.min_corner_strength`: the grid builder's floor on a
   * corner's strength, on the strategy's response scale. Radon's scores
   * are orders of magnitude above ChESS's, so it never binds under Radon.
   */
  min_corner_strength: number;
  /**
   * `chess_corners.threshold_value`: the corner detector's acceptance
   * threshold. Under ChESS an absolute floor on the raw response; under
   * Radon a fraction in `(0, 1]` of the frame's maximum response.
   */
  threshold_value: number;
}
/**
 * Make the folder `dir` (created when missing, inside a root) a project of
 * `spec`, written as `calibration-project.toml`. Every path the spec names
 * must lie inside a root; `project_exists` when the folder already holds a
 * project. It becomes the most recent project.
 */
export interface CreateProjectArgs {
  dir: UserPath;
  spec: ProjectSpec;
}
/**
 * A calibration project's definition: its dataset, the changes to its
 * workflow's default configuration, the quality thresholds its runs are
 * judged by and what it leaves out of the dataset.
 *
 * It is the content of `calibration-project.toml` (or of
 * `calibration-project.json`). An unknown field is an error, so a misspelt
 * section such as `[exlude]` never passes silently.
 *
 * ```toml
 * version = 2
 * name = "Bench camera"
 *
 * [device]
 * product = "line scanner"
 * id = "SN-0042"
 *
 * [seed]
 * run = "../SN-0041/runs/run-002"
 *
 * [dataset]
 * manifest = "captures/dataset.toml"
 *
 * [config]
 * solver.max_iters = 80
 *
 * [exclude]
 * images = [{ camera = "cam0", image = "cam0/0003.png" }]
 * ```
 */
export interface ProjectSpec {
  /**
   * Changes to the default configuration of the dataset's workflow.
   */
  config?: ConfigPatch;
  /**
   * The dataset: its manifest, written in the project file or kept in a
   * file of its own.
   */
  dataset: DatasetSource;
  /**
   * What the project is about, for the reader.
   */
  description?: string | null;
  /**
   * The device the project calibrates: the key its runs are grouped by
   * across projects.
   */
  device?: DeviceIdentity | null;
  /**
   * What the runs leave out of the dataset.
   */
  exclude?: Exclusions;
  /**
   * The project's name, for display; without one, the project's folder
   * name is shown.
   */
  name?: string | null;
  /**
   * The thresholds the runs' quality is judged by; `None` for the
   * defaults.
   */
  quality?: QualityThresholds | null;
  /**
   * The seed every run starts from instead of the closed-form
   * initialization; `None` for none.
   */
  seed?: SeedSource | null;
  /**
   * The project file's format version, [`PROJECT_VERSION`].
   */
  version: number;
}
/**
 * Where a project's dataset manifest is: `manifest` the path of a
 * manifest file of its own, or the manifest itself, written in the project
 * file, with `root` the folder its relative paths resolve against.
 */
export interface DatasetSource {
  /**
   * The manifest file's path (relative to the project folder unless
   * absolute), or the manifest.
   */
  manifest: DatasetManifest;
  /**
   * For a manifest written in the project file: the folder its relative
   * paths resolve against, relative to the project folder unless
   * absolute. Default `.`. Not allowed beside a manifest file.
   */
  root?: string | null;
}
/**
 * The device a project calibrates.
 *
 * Projects of one device, in any folder, form its calibration history:
 * the library groups them by `product` and `id` together.
 */
export interface DeviceIdentity {
  /**
   * The device's own identifier: a serial number, a MAC address. Not
   * empty, without leading or trailing white space, compared as written.
   */
  id: string;
  /**
   * A name for display.
   */
  label?: string | null;
  /**
   * The device type or product line it belongs to; `None` when the id
   * alone names the device.
   */
  product?: string | null;
}
/**
 * What two runs' observations share. A feature is one target point (or
 * laser pixel) of one camera in one image, identified by the image's
 * content and its observed pixel: two runs share it only when they read
 * the same image and their detections agree.
 */
export interface DataOverlap {
  /**
   * Features only the other run used.
   */
  other_only_features: number;
  /**
   * Images only the other run used.
   */
  other_only_images: number;
  /**
   * Features only the reference used.
   */
  reference_only_features: number;
  /**
   * Images only the reference used.
   */
  reference_only_images: number;
  /**
   * Features both runs used.
   */
  shared_features: number;
  /**
   * Images both runs used.
   */
  shared_images: number;
}
/**
 * The dataset manifest form.
 */
export interface DatasetForm {
  /**
   * The manifest a new setup starts from: one camera, a 9 × 6 chessboard
   * with 25 mm squares, planar intrinsics.
   */
  default: unknown;
  /**
   * What the detector does for each `detector` option the manifest
   * leaves out (`None` in the manifest means these values).
   */
  detector_defaults: DetectorDefaults;
  /**
   * The JSON Schema of `DatasetSpec` (draft 2020-12, as the library
   * emits it), with one addition: the ChArUco target's `dictionary`
   * carries an `enum` of the ArUco dictionaries the detector accepts.
   */
  schema: unknown;
}
/**
 * The effective values of the manifest's `detector` options when it leaves
 * them out, read from the detector and the runner this back end links.
 */
export interface DetectorDefaults {
  /**
   * The corner stage under the ChESS strategy (`chess_corners.strategy`
   * left out or `"chess"`).
   */
  chess: CornerDefaults;
  /**
   * `measure_blur`, for a `chessboard` or `puzzleboard` target: off, as
   * the detectors start.
   */
  measure_blur: boolean;
  /**
   * The fewest detected features a view (or a camera's slot in a rig
   * view) keeps: the runner's floor, the homography minimum. A manifest
   * value below it is raised to it.
   */
  min_features_per_view: number;
  /**
   * The corner stage under the Radon strategy.
   */
  radon: CornerDefaults;
  /**
   * The corner refiners (`chess_corners.refiner`), under either
   * strategy.
   */
  refiner: RefinerDefaults;
  /**
   * The ring-grid detector (`detector.ringgrid`), for a `ringgrid`
   * target.
   */
  ringgrid: RinggridDefaults;
}
/**
 * The corner refiners' defaults (`chess_corners.refiner`): what a field
 * left out of a refiner's table means.
 */
export interface RefinerDefaults {
  /**
   * `refiner.radon_locator`.
   */
  radon_locator: RadonLocatorDefaults;
  /**
   * `refiner.saddle_point`.
   */
  saddle_point: SaddlePointDefaults;
}
/**
 * The Radon locator's defaults.
 */
export interface RadonLocatorDefaults {
  /**
   * `max_distance_px`: how far a Radon corner may lie from the ChESS
   * corner it locates, px.
   */
  max_distance_px: number;
  /**
   * `on_unmatched`: what happens to a corner without a Radon corner.
   */
  on_unmatched: UnmatchedCornerSpec;
  /**
   * `threshold_value`: the Radon detection's floor, a fraction of the
   * frame's strongest response.
   */
  threshold_value: number;
}
/**
 * The saddle-point refiner's defaults, in pixels of the input image.
 */
export interface SaddlePointDefaults {
  /**
   * `det_margin`: the margin on the fitted Hessian's determinant.
   */
  det_margin: number;
  /**
   * `max_offset`: the largest move to the fitted saddle, px.
   */
  max_offset: number;
  /**
   * `min_abs_det`: the smallest accepted `|det(H)|`.
   */
  min_abs_det: number;
  /**
   * `radius`: the fitted patch's half-size, px.
   */
  radius: number;
}
/**
 * The ring-grid detector's defaults (`detector.ringgrid`).
 */
export interface RinggridDefaults {
  /**
   * `ringgrid.center_method`: how a marker's centre is estimated.
   */
  center_method: RinggridCenterSpec;
  /**
   * `ringgrid.min_confidence`: the detector's floor on a marker's
   * confidence, dimensionless in `[0, 1]`.
   */
  min_confidence: number;
}
/**
 * The dataset manifest form: the schema of `DatasetSpec` (its ChArUco
 * `dictionary` closed to the dictionaries the detector accepts), the
 * manifest a new setup starts from (one chessboard camera, planar
 * intrinsics), and the values the detector uses for the options a manifest
 * leaves out.
 */
export interface DatasetFormArgs {}
/**
 * Delete run `id` with every file in it. Answers the runs left.
 */
export interface DeleteRunArgs {
  dir: UserPath;
  id: string;
}
/**
 * One run of a project, as a listing shows it.
 */
export interface RunInfo {
  /**
   * The run's folder, absolute.
   */
  dir: string;
  /**
   * The run's id: its folder's name under `runs/`.
   */
  id: string;
  /**
   * Its notes.
   */
  notes: RunNotes;
  /**
   * What its files say.
   */
  state: RunState;
}
/**
 * The record of one run, `run.json`: what went in, a digest of it, and a
 * summary of what came out. Written once with the run and never changed.
 *
 * `timestamp` and `CalibratedRun::duration_ms` are the only clock
 * readings in a run's files; neither enters a digest, the export or the
 * quality report.
 */
export interface RunRecord {
  /**
   * The version of this library that wrote the run.
   */
  library_version: string;
  /**
   * Where the run's export came from.
   */
  source: RunSource;
  /**
   * What came out, for listing without reading the export.
   */
  summary: RunSummary;
  /**
   * When the run was written, seconds since the Unix epoch; for display
   * and ordering only.
   */
  timestamp: number;
  /**
   * The program that made the run, as it named itself (`vcal 1.1.0`).
   */
  tool: string;
  /**
   * The record's format version, [`RUN_RECORD_VERSION`](super::RUN_RECORD_VERSION).
   */
  version: number;
}
/**
 * What a run produced, in brief: enough to list runs without reading
 * their exports, and recomputable from the export.
 */
export interface RunSummary {
  /**
   * Each camera, in camera order.
   */
  cameras: CameraSummary[];
  /**
   * The workflow that produced the export.
   */
  kind: ProblemKind;
  /**
   * The quality report's verdict; `None` when the quality could not be
   * assessed.
   */
  verdict?: Verdict | null;
}
/**
 * A run of the desktop app's earlier format.
 */
export interface UnrecordedRun {
  /**
   * The summary of its export, when the export reads.
   */
  summary?: RunSummary | null;
  /**
   * Views attempted, from its `diagnostics.json`.
   */
  total_views?: number | null;
  /**
   * Views that entered the calibration, from its `diagnostics.json`.
   */
  usable_views?: number | null;
}
/**
 * Detect every image of the project into its detection cache (images it
 * already holds are read from it, unless `redetect`), several at a time;
 * its events count the images done, its output is the
 * `detection_overview` of the result. An image that cannot be read or
 * detected is reported in the overview, not as the job's failure.
 * Cancelling stops between images; what was detected stays cached.
 */
export interface DetectAllArgs {
  /**
   * The project folder.
   */
  dir: UserPath;
  redetect?: boolean;
}
/**
 * `detection_detail` of one image with `detector` in place of the
 * project's detector settings (the manifest's `detector` section; `{}` is
 * the detectors' defaults), to preview an edit: detected now, and nothing
 * is written (neither the project nor its detection cache).
 */
export interface DetectPreviewArgs {
  camera: number;
  detector: DetectorSpec;
  /**
   * The project folder.
   */
  dir: UserPath;
  image: string;
}
/**
 * How far `detect_all` is.
 */
export interface DetectProgress {
  /**
   * The image last done: its camera and path (relative to the data
   * folder).
   */
  camera: number;
  /**
   * Images done.
   */
  done: number;
  image: string;
  /**
   * Images in all.
   */
  total: number;
}
/**
 * What a detector found in one image: the correspondences
 * [`DetectorConfig::detect`](crate::DetectorConfig::detect) returns, and
 * what an overlay needs to judge them.
 */
export interface DetectionDetail {
  /**
   * The features, equal bit for bit to what
   * [`DetectorConfig::detect`](crate::DetectorConfig::detect) returns for
   * the same image and config.
   */
  features: Feature[];
  /**
   * The image-level outcome.
   */
  outcome: DetectionOutcome;
  /**
   * Point candidates the detector or this crate saw and did not keep,
   * each with its reason. Empty when there were none, and on an
   * [`DetectionOutcome::Ambiguous`] image (its dropped points are not
   * listed).
   */
  rejected?: RejectedPoint[];
  /**
   * Target-specific overlay data. Its per-feature vector (`corners` or
   * `rings`) holds one entry per feature, in the order of
   * [`features`](Self::features).
   */
  target: TargetDetail;
}
/**
 * Single 2D-3D feature correspondence in canonical units.
 *
 * `image_xy` is in source-image pixels (pre-ROI-crop if a ROI is
 * declared in the manifest, the converter adjusts as needed).
 * `world_xyz` is in metres, expressed in the calibration target's
 * own frame (target origin at `(0, 0, 0)`, target plane at `z = 0`).
 */
export interface Feature {
  /**
   * The blur the detector measured at this feature, with its covariance
   * ([`FeatureBlur`]). Present when the detector was asked to measure one
   * (`measure_blur` on the chessboard and PuzzleBoard configs) and the
   * estimate at this corner was not declined, and on every photometric
   * ring centre (`RinggridCenterMethod::Photometric`), whose fit measures
   * it; `None` otherwise.
   *
   * A measurement only: no calibration reads it.
   */
  blur?: FeatureBlur | null;
  /**
   * Covariance of `image_xy` as `[xx, xy, yy]` in px², in the image
   * frame of `image_xy`. Present only when the detector was asked for it
   * (`ChessCornersConfig::covariance` for a corner,
   * `RinggridConfig::covariance` for a photometric ring centre) and
   * measured one; `None` otherwise.
   *
   * @minItems 3
   * @maxItems 3
   */
  cov_px?: [number, number, number] | null;
  /**
   * Pixel coordinates `[x, y]` (column, row).
   *
   * @minItems 2
   * @maxItems 2
   */
  image_xy: [number, number];
  /**
   * World coordinates `[x, y, z]` in metres in the target frame.
   *
   * @minItems 3
   * @maxItems 3
   */
  world_xyz: [number, number, number];
}
/**
 * The blur a detector measured at one feature: the Gaussian point-spread
 * function (PSF) that best explains the blurred print around the feature,
 * and the covariance of that estimate.
 *
 * **`psf_px`** is the PSF's covariance matrix `Σ = [[xx, xy], [xy, yy]]`
 * in px², stored as `[xx, xy, yy]` (the layout of
 * [`Feature::cov_px`]), in the image frame of `image_xy`. Its principal
 * axes are the directions of least and most blur, and `√(tr Σ / 2) =
 * √((xx + yy) / 2)` is the fitted Gaussian's width σ in pixels. That is
 * the PSF's width when the PSF is Gaussian; for other PSFs see below.
 *
 * `Σ` is the blur **as the image shows it, including the pixel's area
 * integration**: for a Gaussian optical PSF of covariance `Σ_o` seen by
 * square pixels, `Σ = Σ_o + I/12`, so a perfectly focused camera has
 * `Σ = I/12`. A model of the optics that predicts `Σ_o` adds `I/12` to its
 * prediction before comparing it with `psf_px`. The constant is not
 * subtracted here: it is what the detector measured, its covariance is
 * unchanged by a constant shift, and on a sharp feature `Σ − I/12` is
 * within the estimate's error of zero and need not be positive definite.
 *
 * **`cov`** is the 3×3 covariance of `(xx, xy, yy)`, px⁴, row-major. How
 * far it can be trusted is the detector's statement. For chessboard and
 * PuzzleBoard corners it allows for residuals correlated between
 * neighbouring pixels, and a combination of `Σ` the print around the
 * corner constrains weakly (with one edge direction, the width along that
 * edge) shows as a large variance. For a ring marker it is propagated from
 * the photometric fit's covariance of its edge width and anisotropy, and
 * is honest for differences between markers of one image: with print radii
 * estimated per image, every marker of an image shares one further width
 * offset it does not contain (about 0.001 px on coded markers, 0.008–0.05
 * px on plain rings).
 *
 * Under a non-Gaussian PSF (a defocus disc, a halo) `Σ` is the covariance
 * of the Gaussian that blurs the print most like the lens does, not the
 * PSF's second moment; it then depends on the cell size and the pattern,
 * so compare values measured on the same board. On rendered images
 * blurred by a known defocus PSF (sensor tilt 0–15°, both sides of
 * focus), the ratio of `√(tr Σ / 2)` to the PSF's second-moment width
 * (pixel aperture removed on both sides) grows with the blur and depends
 * on the target. As the PSF's σ goes from 0.5 to 4 px it goes from about
 * 1.05 to 1.12 on chessboard corners, 1.06 to 1.19 on PuzzleBoard
 * corners, 1.07 to 1.24 on plain ring markers (highest near σ = 2 px) and
 * 1.07 to 1.37 on coded ring markers. A Gaussian part in the PSF brings
 * the ratio closer to 1. So the width is not yet a measurement of the
 * PSF's second moment that holds across target kinds and blur levels.
 */
export interface FeatureBlur {
  /**
   * The covariance of `psf_px`, px⁴, row-major.
   *
   * @minItems 3
   * @maxItems 3
   */
  cov: [[number, number, number], [number, number, number], [number, number, number]];
  /**
   * The PSF covariance `[xx, xy, yy]`, px², including the pixel's area
   * integration.
   *
   * @minItems 3
   * @maxItems 3
   */
  psf_px: [number, number, number];
}
/**
 * A point candidate the detector or this crate saw and did not keep.
 */
export interface RejectedPoint {
  /**
   * Its lattice label, when it had one.
   *
   * @minItems 2
   * @maxItems 2
   */
  grid?: [number, number] | null;
  /**
   * Its id (a ring's codebook id, a PuzzleBoard master corner id), when
   * it had one.
   */
  id?: number | null;
  /**
   * Its position, image pixels.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_xy: [number, number];
  /**
   * Why it was left out.
   */
  reason: PointRejection;
  /**
   * The target point it would have had, metres, when it had a label.
   *
   * @minItems 3
   * @maxItems 3
   */
  world_xyz?: [number, number, number] | null;
}
/**
 * A PuzzleBoard's overlay data.
 */
export interface PuzzleboardDetail {
  /**
   * One per feature, in feature order.
   */
  corners: CornerDetail[];
  /**
   * The decode summary; `None` when no board was decoded.
   */
  decode?: PuzzleboardDecode | null;
  /**
   * The code bits read on the edges between two kept corners.
   */
  edge_bits?: EdgeBitDetail[];
  /**
   * How well the corners are localized.
   */
  quality: CornerQuality;
}
/**
 * How a PuzzleBoard decoded.
 */
export interface PuzzleboardDecode {
  /**
   * Fraction of the read bits that disagree with the master pattern.
   */
  bit_error_rate: number;
  /**
   * Fraction of the read confidence that lost its majority vote; high
   * means noisy dots or a mislabelled grid.
   */
  dot_dissent_rate: number;
  /**
   * Edges whose bit matched the master pattern after alignment.
   */
  edges_matched: number;
  /**
   * Edges whose bit was read.
   */
  edges_observed: number;
  /**
   * The same, over the distinct master bits the view reads, after the
   * repeated reads of each were majority-voted.
   */
  logical_bit_error_rate: number;
  /**
   * Where the view's local corner `(0, 0)` lies on the master pattern,
   * `[row, column]`.
   *
   * @minItems 2
   * @maxItems 2
   */
  master_origin: [number, number];
}
/**
 * One code bit read on a PuzzleBoard edge.
 */
export interface EdgeBitDetail {
  /**
   * The bit read: the dot on the edge is black (`0`) or white (`1`).
   */
  bit: number;
  /**
   * The read's confidence, in `[0, 1]`.
   */
  confidence: number;
  /**
   * The two corners the edge joins, image pixels. An edge is listed only
   * when both are features.
   *
   * @minItems 2
   * @maxItems 2
   */
  endpoints_px: [[number, number], [number, number]];
  /**
   * Whether the bit equals the master pattern's bit at this edge under
   * the decoded alignment.
   */
  matches_master: boolean;
}
/**
 * A ring grid's overlay data.
 */
export interface RinggridDetail {
  /**
   * Whether the labels are absolute board positions: always for a coded
   * board that was labelled, for a plain one when its origin dots placed
   * the view on the board.
   */
  anchored: boolean;
  /**
   * Whether every marker of the board was detected; `None` when nothing
   * was labelled.
   */
  board_complete?: boolean | null;
  /**
   * The origin dots of a plain board, predicted through the board-to-image
   * homography (no lens model), image pixels. The detector does not
   * report the dots it found, so these are where the board places them.
   * Empty for a coded board and for a view not placed on the board.
   */
  origin_dots_px?: [number, number][];
  /**
   * One per feature, in feature order.
   */
  rings: RingDetail[];
}
/**
 * One ring marker, aligned with a [`Feature`].
 */
export interface RingDetail {
  /**
   * Which estimator produced the feature's position.
   */
  center: RingCenter;
  /**
   * The statistical covariance of the centre as the detector stated it,
   * `[xx, xy, yy]` px²: photometric centres only. It leaves out the
   * systematic displacement a blur gradient predicts; the covariance a
   * calibration weights by, with `RinggridConfig::covariance`, is the
   * total, which adds it ([`Feature::cov_px`]).
   *
   * @minItems 3
   * @maxItems 3
   */
  center_cov_px?: [number, number, number] | null;
  /**
   * The detector's confidence in the centre, in `[0, 1]`.
   */
  confidence: number;
  /**
   * The lattice cell `[u, v]` (axial coordinates on a hex lattice).
   *
   * @minItems 2
   * @maxItems 2
   */
  grid?: [number, number] | null;
  /**
   * The decoded codebook id (coded boards); `None` on a plain board.
   */
  id?: number | null;
  /**
   * The fitted inner ellipse.
   */
  inner?: EllipseDetail | null;
  /**
   * The fitted outer ellipse.
   */
  outer?: EllipseDetail | null;
}
/**
 * An ellipse in image pixels.
 */
export interface EllipseDetail {
  /**
   * The direction of the major axis, radians.
   */
  angle_rad: number;
  /**
   * The centre, px.
   *
   * @minItems 2
   * @maxItems 2
   */
  center_px: [number, number];
  /**
   * The semi-axes `[a, b]`, `a ≥ b`, px.
   *
   * @minItems 2
   * @maxItems 2
   */
  semi_axes_px: [number, number];
}
/**
 * Camera `camera`'s detection of `image` (relative to the data folder, as
 * `project_views` lists it) with what an overlay needs: the features (in
 * the camera's region of interest when it has one), the target's per-kind
 * detail aligned with them, the candidates the detector left out and the
 * image's outcome. Read from the project's detection cache, or detected
 * and stored there (features and detail) when it holds none: the
 * detection a calibration of the project uses. For a distortion-aware ring
 * grid, the detection run `run` (else the latest calibrated run) used: its
 * second pass's, through the camera's first calibration, unless the run
 * kept the camera's plain detections. A feature is excluded by its
 * `world_xyz`. `invalid` for an image that is not one of the camera's.
 */
export interface DetectionDetailArgs {
  camera: number;
  /**
   * The project folder.
   */
  dir: UserPath;
  image: string;
  run?: string | null;
}
/**
 * The project's images as its detection cache knows them.
 */
export interface DetectionOverview {
  /**
   * The cameras' ids, in manifest order.
   */
  cameras: string[];
  /**
   * The features a complete detection of the board has (corners of a
   * chessboard or ChArUco board, markers of a ring grid); `null` for a
   * PuzzleBoard, which is made to be seen in part.
   */
  expected?: number | null;
  /**
   * The run whose `left_out` reasons are given: the one asked for, else
   * the project's latest calibrated run; `null` when there is none.
   */
  run?: string | null;
  /**
   * The views, in pairing order.
   */
  views: ViewDetections[];
}
/**
 * One view: each camera's image.
 */
export interface ViewDetections {
  /**
   * One entry per camera; `null` where the camera has no image of the
   * view.
   */
  images: (ImageDetection | null)[];
  /**
   * The view's pairing token (as `project_views` lists it).
   */
  token: string;
}
/**
 * One camera's image of a view.
 */
export interface ImageDetection {
  /**
   * The image, relative to the data folder (absolute outside it),
   * `/`-separated: as `project_views` lists it, and as an exclusion
   * names it.
   */
  image: string;
  /**
   * Why the overview's run left the image out; `null` when it used it
   * (or there is no run).
   */
  left_out?: RejectReason | null;
  state: ImageDetectionState;
}
/**
 * What the project's detection cache holds of every image, view by view
 * and camera by camera (the views of `project_views`): the features found
 * and the detector's outcome, or that the image has no cached detection
 * with the project's detector settings. No image is decoded or detected;
 * each is read to find its cache entry. `left_out` gives why run `run`
 * (default: the latest calibrated run) left an image out.
 */
export interface DetectionOverviewArgs {
  /**
   * The project folder.
   */
  dir: UserPath;
  run?: string | null;
}
/**
 * The histories of the devices asked for.
 */
export interface DeviceHistories {
  /**
   * One per device, by product, then id.
   */
  devices: DeviceHistoryView[];
  /**
   * What the library scan could not read, by path.
   */
  failures: ScanFailure[];
}
/**
 * One device's runs.
 */
export interface DeviceHistoryView {
  /**
   * The device, as the first of its projects (by folder) states it.
   */
  device: DeviceIdentity;
  /**
   * Its runs, in the history's order.
   */
  runs: DeviceRunRow[];
}
/**
 * One run of a device's history.
 */
export interface DeviceRunRow {
  /**
   * Each camera's reprojection RMS, in camera order; empty when the run
   * has no summary.
   */
  cameras: CameraRms[];
  /**
   * The run's id (`run-003`).
   */
  id: string;
  label?: string | null;
  /**
   * Where its export came from, or why its record cannot be read.
   */
  origin: RunOrigin;
  /**
   * The project folder.
   */
  project: string;
  /**
   * The project's name, or its folder's.
   */
  project_name: string;
  /**
   * Whether it is the run that stands for its device (the library's
   * representative run).
   */
  representative: boolean;
  /**
   * The seed the run started from, for a seeded calibrated run.
   */
  seed?: RunSeedUse | null;
  starred: boolean;
  /**
   * When the run was written, seconds since the Unix epoch; absent for a
   * run of the app's earlier format.
   */
  timestamp?: number | null;
  /**
   * Its quality verdict; absent when it was not assessed.
   */
  verdict?: Verdict | null;
}
/**
 * The seed a run started from, as its record keeps it (its values are in
 * `run_info`'s record).
 */
export interface RunSeedUse {
  /**
   * What the workflow took from it (`cam0.lens`, `cam1.cam_se3_rig`,
   * `cam0.laser_plane`, `handeye`).
   */
  applied: string[];
  /**
   * The seed's own description (`the calibrated run run-003`).
   */
  description?: string | null;
  /**
   * What it holds that the workflow does not use.
   */
  ignored: string[];
  /**
   * Where it came from, as the project (or the run's options) named it.
   */
  source: SeedSource;
}
/**
 * A folder or project a scan could not read, or a project file it did not
 * read ([`LibraryScan::skipped`]). A scan never fails on one.
 */
export interface ScanFailure {
  /**
   * Why it could not be read, or was not.
   */
  message: string;
  /**
   * The folder.
   */
  path: string;
}
/**
 * The calibration history of a device (or of every device of a product):
 * every run of every project under the roots that names it, in the
 * library's order (runs without a timestamp first, then by timestamp, then
 * by project folder and listing order), with the run that stands for each
 * device (its latest starred run, else its latest pass run calibrated in a
 * project). A device no project names has no history (`devices` is
 * empty); a folder or project the scan cannot read is a failure, not an
 * error.
 */
export interface DeviceHistoryArgs {
  device: DeviceSelector;
}
/**
 * One device, by what a project's `[device]` states: its product (none for
 * a device of no stated product) and its id, both compared as written.
 */
export interface DeviceKey {
  id: string;
  product?: string | null;
}
/**
 * One device's parameters over its runs.
 */
export interface DeviceSeries {
  device: DeviceIdentity;
  /**
   * Each parameter, in the order the runs first name them (each run's
   * cameras in camera order, the solver's order within a camera, then
   * mounts, the hand-eye and laser planes).
   */
  parameters: ParameterSeries[];
  /**
   * The x axis: the runs, in the history's order.
   */
  runs: SeriesRun[];
  /**
   * The spread of every value across the runs' seeds.
   */
  statistics: SeriesStatistics;
}
/**
 * One parameter over the runs.
 */
export interface ParameterSeries {
  /**
   * The camera's id; absent for the hand-eye.
   */
  camera?: string | null;
  group: SeriesGroup;
  /**
   * `<camera>.<name>` (`cam0.fx`), `<camera>.cam_se3_rig.<rx…tz>`,
   * `<pose>.<rx…tz>` for the hand-eye (`gripper_se3_rig.tx`),
   * `<camera>.laser_plane.<nx, ny, nz, distance>`; cameras by their id.
   */
  key: string;
  /**
   * The parameter or component (`fx`, `k1`, `tx`, `nx`).
   */
  name: string;
  /**
   * One per run of `runs`, in its order; `null` where the run does not
   * have the parameter.
   */
  points: (SeriesPoint | null)[];
  sigma_of: SigmaBasis;
  /**
   * The label of its spread in `statistics` (the same as `key`), when
   * the library's spread is of these values: a camera parameter's. A
   * mount's, hand-eye's or laser plane's spread is listed under the
   * library's own labels, over its own parametrization.
   */
  spread?: string | null;
  /**
   * `px`, `rad`, `deg` (a rotation's axis-angle component), `m`, or
   * empty (a coefficient, a normal's component).
   */
  unit: string;
}
/**
 * A run's value of a parameter.
 */
export interface SeriesPoint {
  /**
   * The solve ended with it on a bound.
   */
  at_bound: boolean;
  sigma: ParameterSigma;
  value: number;
}
/**
 * One run on the x axis.
 */
export interface SeriesRun {
  /**
   * Why it has no values (its export cannot be read, its cameras are not
   * named): every series has a gap there.
   */
  error?: StudioError | null;
  id: string;
  /**
   * Its position in the device's history (`device_history`).
   */
  order: number;
  /**
   * The project folder.
   */
  project: string;
  /**
   * When it was written, seconds since the Unix epoch; absent for a run
   * of the app's earlier format.
   */
  timestamp?: number | null;
}
/**
 * A run left out of the statistics.
 */
export interface LeftOutRun {
  reason: StudioError;
  /**
   * Its position in `runs`.
   */
  run: number;
}
/**
 * The values one quantity takes across the aggregated seeds, and their
 * robust summary.
 *
 * With the values `x₁ … xₙ`: `median` is the middle one in sorted order
 * (the mean of the two middle ones for an even `n`); `mad_sigma` is
 * `1.4826 · median(|xᵢ − median|)`, the median absolute deviation scaled
 * to estimate a standard deviation for normally spread values (0 for one
 * value); `min` and `max` the extremes. One outlying unit moves neither the
 * median nor `mad_sigma` much; with two units the median is their mean.
 */
export interface SeedSpread {
  /**
   * The quantity: `<camera>.<parameter>` for a camera parameter by its
   * covariance name (`cam0.fx`, `cam0.k1`, `cam0.tilt_x`);
   * `<camera>.cam_se3_rig.<axis>` for a mount; `<camera>.laser_plane.<nx,
   * ny, nz, distance>` for a laser plane; `handeye.<axis>` for the
   * hand-eye. A pose's axes are `rx`, `ry`, `rz`, the rotation vector
   * about the seeds' chordal mean rotation, radians, and `tx`, `ty`,
   * `tz`, the translation, metres.
   */
  label: string;
  /**
   * `1.4826 · median(|xᵢ − median|)`, in the values' unit.
   */
  mad_sigma: number;
  /**
   * The largest value.
   */
  max: number;
  /**
   * The median of the values: the aggregate's value.
   */
  median: number;
  /**
   * The smallest value.
   */
  min: number;
  /**
   * Each seed's value, in the order the seeds were given.
   */
  values: number[];
}
/**
 * The values of a device's parameters (or of each device of a product)
 * over its history, for a trend chart: every camera parameter, each
 * camera's mount in a rig, the hand-eye and each laser plane, as each run
 * estimated them, with their σ. A parameter only some runs have is a gap
 * in the others (`null`), never dropped. `starred_only` keeps the starred
 * runs. Each series of a camera parameter names its spread across the
 * runs, the library's robust summary (median, 1.4826·MAD, min, max) of
 * the runs' seeds.
 */
export interface DeviceSeriesArgs {
  device: DeviceSelector;
  starred_only?: boolean;
}
/**
 * The series of the devices asked for.
 */
export interface DeviceSeriesSet {
  /**
   * One per device, by product, then id.
   */
  devices: DeviceSeries[];
  /**
   * What the library scan could not read, by path.
   */
  failures: ScanFailure[];
}
/**
 * One entry of a listing.
 */
export interface DirEntry {
  /**
   * A folder holding a calibration project.
   */
  is_project: boolean;
  kind: EntryKind;
  name: string;
  /**
   * Its canonical path, for the next `list_dir` or a command.
   */
  path: string;
  /**
   * A file's size in bytes.
   */
  size?: number | null;
}
/**
 * A folder's entries.
 */
export interface DirListing {
  /**
   * Folders first, then files, each by name.
   */
  entries: DirEntry[];
  /**
   * Its parent while that is inside a root; `null` at a root (go back to
   * the roots) and for the roots.
   */
  parent?: string | null;
  /**
   * The folder listed (canonical); `null` for the roots.
   */
  path?: string | null;
  /**
   * Whether entries were left out past the limit.
   */
  truncated: boolean;
}
/**
 * A disparity map of the stereo pair `path_a` (camera `cam_a`) and
 * `path_b` (camera `cam_b`) at `pose`: rectified from the run's export and
 * dense-matched. The output names its fields as blobs: a value plane of
 * disparity, depth and the rectified left image, the point cloud, and the
 * rectified pair. The same request again answers from the blob store while
 * it still holds them.
 */
export interface DisparityArgs {
  cam_a: number;
  cam_b: number;
  params: DisparityParams;
  path_a: UserPath;
  path_b: UserPath;
  pose: number;
  /**
   * The rectangle of `path_a` that is camera `cam_a`'s image, when the
   * cameras are tiles of one file; the whole file when absent.
   */
  roi_a?: PixelRect | null;
  /**
   * The same for `path_b` and camera `cam_b`.
   */
  roi_b?: PixelRect | null;
  run: RunRef;
}
/**
 * Frontend-supplied matching controls.
 */
export interface DisparityParams {
  /**
   * Matching-window side length (odd). 11 is a good default for real imagery.
   */
  block_size: number;
  /**
   * Integer image downscale before matching (keeps the search tractable).
   */
  downscale: number;
  /**
   * Use semi-global aggregation (fills low-texture regions) vs block matching.
   */
  semi_global: boolean;
}
/**
 * Inclusive-exclusive pixel rectangle: `[x, x+w) × [y, y+h)`.
 */
export interface PixelRect {
  /**
   * Height in pixels.
   */
  h: number;
  /**
   * Width in pixels.
   */
  w: number;
  /**
   * Left edge in pixels.
   */
  x: number;
  /**
   * Top edge in pixels.
   */
  y: number;
}
/**
 * The quality of a dense match.
 */
export interface DisparityMetrics {
  /**
   * Stereo baseline in calibration units (m).
   */
  baseline_m: number;
  /**
   * Fraction of pixels with a valid disparity.
   */
  density: number;
  /**
   * See [`DisparityMetrics::disp_min`].
   */
  disp_max: number;
  /**
   * Min / max recovered disparity (px).
   */
  disp_min: number;
  /**
   * The inliers' share of the valid pixels (`plane_inliers / valid`,
   * 0–1; 0 with no valid pixel). Low ⇒ the map holds more than the one
   * surface `plane_rms` describes.
   */
  plane_inlier_fraction: number;
  /**
   * Inlier pixel count of that planar fit.
   */
  plane_inliers: number;
  /**
   * Robust planar-fit RMS over the dominant surface (px) — low ⇒ coherent;
   * `None` when fewer than 3 finite disparities are available or the fit is degenerate.
   */
  plane_rms?: number | null;
  /**
   * Whether semi-global aggregation was used.
   */
  semi_global: boolean;
}
/**
 * A dense match, its fields as blobs (`blob` resource).
 */
export interface DisparityResult {
  /**
   * Matched (downscaled) image height.
   */
  height: number;
  metrics: DisparityMetrics;
  /**
   * A `VAM1` value plane of the matched size with three channels:
   * disparity (px) and metric depth (m), both `NaN` where there is no
   * match, and the rectified left image's luminance (0–255).
   */
  planes: BlobRef;
  /**
   * Its colours: `3 · point_count` little-endian `f32` in `[0, 1]`.
   */
  point_colors: BlobRef;
  point_count: number;
  /**
   * The point cloud's positions: `3 · point_count` little-endian `f32`
   * (x, y, z in the reference camera's frame, metres).
   */
  point_positions: BlobRef;
  /**
   * Rectified left | right side by side with shared horizontal epipolar
   * lines (a PNG).
   */
  rectified_pair: BlobRef;
  /**
   * Matched (downscaled) image width.
   */
  width: number;
}
/**
 * A camera's distortion map (see `distortion_map`).
 */
export interface DistortionMap {
  camera: number;
  distortion: MapPlane;
  grid: MapGrid;
  /**
   * Whether the sensor model can add a layer (a tilted or homography
   * sensor); without one `sensor` is zero.
   */
  has_sensor_layer: boolean;
  sensor: MapPlane;
  total: MapPlane;
  /**
   * Nodes with a value (the others are `NaN` in every layer).
   */
  valid_nodes: number;
}
/**
 * A value plane of a map: a `VAM1` blob (the `blob` resource) whose
 * channels, in order, are `channels`. `NaN` marks a node without a value.
 */
export interface MapPlane {
  blob: BlobRef;
  channels: PlaneChannel[];
}
/**
 * One channel of a [`MapPlane`].
 */
export interface PlaneChannel {
  /**
   * `[min, max]` of its finite values; `null` when no node has one.
   *
   * @minItems 2
   * @maxItems 2
   */
  domain?: [number, number] | null;
  /**
   * What the channel holds (`dx`, `dy`, `magnitude`, `rms`, …).
   */
  name: string;
  /**
   * Its unit: `px`, `chi` (a significance), `samples`, `views`, `flag`
   * (1 or 0).
   */
  unit: string;
}
/**
 * The nodes every plane of a map is sampled at: the centres of
 * `stride × stride` pixel blocks over the camera's image (its region of
 * interest for a tiled camera), row-major from the top-left. Pixel
 * centres are at integer coordinates; block `(c, r)`'s node is at
 * `x = (c·stride + min((c + 1)·stride, width) − 1) / 2` (likewise `y`), so
 * a trailing partial block is centred on its in-image pixels. The
 * `VAM1` header of every plane carries `columns`, `rows` and `stride`.
 */
export interface MapGrid {
  columns: number;
  /**
   * `[width, height]` of the camera's image, pixels.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_size: [number, number];
  rows: number;
  /**
   * The block size, pixels.
   */
  stride: number;
}
/**
 * The lens and sensor displacement of camera `camera` of the run over its
 * image: three layers, each a plane of `dx`, `dy` and `magnitude` in
 * pixels, `actual − reference` at the same ray (where the ray lands minus
 * where it would land without the stage), indexed by the camera's own
 * pixel. `distortion` is the lens alone (the camera without its sensor
 * tilt minus the camera without distortion), `sensor` what the sensor
 * model adds (zero for an untilted sensor), `total` their sum. `NaN` where
 * no ray reaches a node. `columns` (default 64, at most 1024) sets the
 * grid every map of the camera shares.
 */
export interface DistortionMapArgs {
  camera: number;
  columns?: number | null;
  run: RunRef;
}
/**
 * The project that calibrates the lasers of the rig hand-eye run `run` of
 * the project in `dir` (workflow `rig_laserline_device`, the run's export
 * its `upstream_calibration`), as a draft: nothing is written. The target,
 * cameras, robot poses and exclusions are those the run was made with.
 * Each camera's laser images are looked for by the name and folder of its
 * target images and left out where none are found. The lasers' apexes
 * (`laser_apexes_cam`) are the user's to add. `invalid` (on `run`) for a
 * run that is not a rig hand-eye calibration made in the project; `io` for
 * one without its export.
 */
export interface DraftLaserProjectArgs {
  dir: UserPath;
  run: string;
}
/**
 * Result of a single epipolar overlay computation.
 */
export interface EpipolarOverlay {
  /**
   * Pane-B pixel coordinate of cam A's optical center. `None` when
   * the cameras are arranged so the epipole is at infinity (or
   * behind cam B).
   *
   * @minItems 2
   * @maxItems 2
   */
  epipole_b?: [number, number] | null;
  /**
   * Pane-B distorted pixel coordinates of each depth sample that
   * projected successfully. `[]` when the ray never crosses pane B's
   * image plane in front of cam B.
   */
  line_b: [number, number][];
  /**
   * Number of depth samples whose projection diverged (point behind
   * cam B, distortion fixed-point failure, …). For diagnostic UI.
   */
  samples_clipped: number;
}
/**
 * The epipolar polyline and epipole in camera `cam_b` (distorted pixels)
 * of the pixel `point_px` of camera `cam_a`, through each camera's full
 * model of the run.
 */
export interface EpipolarOverlayArgs {
  cam_a: number;
  cam_b: number;
  /**
   * @minItems 2
   * @maxItems 2
   */
  point_px: [number, number];
  run: RunRef;
}
/**
 * A straight epipolar segment in camera `cam_b`'s undistorted frame,
 * clipped to its `image_width_b` × `image_height_b` image, of the pixel
 * `point_px` of camera `cam_a`'s undistorted frame.
 */
export interface EpipolarOverlayUndistortedArgs {
  cam_a: number;
  cam_b: number;
  image_height_b: number;
  image_width_b: number;
  /**
   * @minItems 2
   * @maxItems 2
   */
  point_px: [number, number];
  run: RunRef;
}
/**
 * A job's state, and the progress report that came with it.
 */
export interface JobEvent {
  /**
   * The job command that started it.
   */
  command: string;
  /**
   * The job's progress report (its command's event type), when this
   * event carries one.
   */
  event?: unknown;
  /**
   * The job's id.
   */
  id: string;
  state: JobState;
}
/**
 * The exclusions that differ between two project runs, notes left out.
 */
export interface ExclusionChanges {
  /**
   * What only the other run left out.
   */
  other_only: Exclusions;
  /**
   * What only the reference left out.
   */
  reference_only: Exclusions;
}
/**
 * Evidence about how an export's result was reached: what a viewer or a
 * debugging session reads, not what a consumer needs to use the
 * calibration.
 *
 * The result fields of an export (camera parameters, poses, uncertainty,
 * mean reprojection error) are the stable contract; this group may gain
 * detail between releases.
 */
export interface ExportDiagnostics {
  /**
   * Where each view's source images are, for a viewer that overlays the
   * residuals on them. The calibration never reads it; `None` means no
   * images were recorded (the dataset runner and the desktop app fill it).
   */
  image_manifest?: ImageManifest | null;
  /**
   * When the final solve stopped on its iteration budget (the result's
   * uncertainty then unavailable, not converged): the first-order
   * covariance at its last iterate. Not an uncertainty, as that iterate
   * is not a minimum: it tells which parameters the data separates
   * there, and the quality report's parameter-conditioning check reads
   * it. `None` otherwise, and in workflows that do not record it.
   */
  last_iterate_covariance?: ParameterCovariance | null;
  /**
   * The reprojection (and, for a laser workflow, laser) residual of every
   * feature, with per-camera histograms.
   */
  per_feature_residuals?: PerFeatureResiduals;
}
/**
 * Image manifest carried alongside a calibration export.
 *
 * `root` is interpreted relative to the directory of the `export.json` that
 * embeds the manifest. Each [`FrameRef::path`] is interpreted relative to
 * `root`. Both layers of indirection make exports portable across machines
 * as long as the image directory is co-located with the export.
 *
 * The dataset runner fills the manifest before the export has a file: its
 * `root` is `.`, the dataset folder its manifest's paths resolve against,
 * and each frame's path is relative to that folder (absolute for an image
 * outside it). A writer that puts the export in another folder restates
 * the root with [`rebased`](Self::rebased).
 */
export interface ImageManifest {
  /**
   * One entry per `(view, camera)` slot the viewer can render.
   * View-major; aligns with the indexing of `PerFeatureResiduals.target`.
   */
  frames: FrameRef[];
  /**
   * Image root directory, relative to the export file's directory.
   */
  root: string;
}
/**
 * Reference to a single image (or sub-image) for one `(view, camera)`.
 */
export interface FrameRef {
  /**
   * Camera index. `0` for single-camera problem types.
   */
  camera: number;
  /**
   * What the frame depicts. Absent in JSON means [`FrameKind::Target`],
   * so target-only exports deserialize unchanged.
   */
  kind?: FrameKind;
  /**
   * Image path relative to the enclosing [`ImageManifest::root`].
   */
  path: string;
  /**
   * Sub-image rectangle in pixel coordinates. `None` means the entire
   * image is this `(view, camera)`. Used for tiled multi-camera frames.
   *
   * **Coordinate convention:** see the module-level `# Coordinate
   * convention` block. ROI is a render-time crop hint only —
   * per-feature residuals are already in the ROI-local pixel frame
   * (i.e. the camera's own image frame, since intrinsics were
   * calibrated against the cropped tile), so a viewer must not
   * subtract `(x, y)` from `observed_px` / `projected_px` when
   * drawing.
   */
  roi?: PixelRect | null;
  /**
   * View index in the input dataset.
   */
  view: number;
}
/**
 * The covariance of a result's estimated parameters.
 */
export interface ParameterCovariance {
  /**
   * Covariance of the shared parameters: one row per label, symmetric.
   */
  covariance: number[][];
  /**
   * Residuals minus estimated parameters.
   */
  dof: number;
  /**
   * Labels of the parameters held fixed. The covariance is conditional on
   * them.
   */
  fixed?: string[];
  /**
   * Labels of the shared parameters, in the order of `covariance`.
   */
  labels: string[];
  /**
   * The noise level of each kind of residual, estimated from the
   * residuals at the solution.
   */
  noise: ResidualNoise[];
  /**
   * Number of scalar residuals, priors included.
   */
  num_residuals: number;
  /**
   * How far the error of the shared parameters is predicted to depart
   * from `covariance` once its second-order term is counted. `None` when
   * the result has no shared parameters or more than 64 (the prediction
   * costs `s (s + 1)` residual evaluations for `s` of them), its data is
   * noise-free, or the covariance was derived from others rather than
   * from one solve.
   */
  second_order?: SecondOrderError | null;
  /**
   * The a-posteriori variance factor `c` of a covariance from one
   * residual family with an estimated noise level and no prior:
   * `covariance = view_scatter · c · (JᵀJ)⁻¹`, `J` the Jacobian of the
   * residuals (whitened by their stated covariances, when they have
   * them). Under least squares `c` is `σ̂²`, the residuals' sum of squares
   * per degree of freedom (px², or dimensionless for whitened residuals);
   * under a robust loss, the sandwich's `E[ψ²] · m/(m − n) / E[ψ′]²`
   * (`m` residuals, `n` estimated parameters). It puts two
   * solves of nested data on one noise level. `None` when the covariance
   * combines residual families, stated priors or another calibration's
   * share, or was derived from several solves.
   */
  variance_factor?: number | null;
  /**
   * How many times the variance of the shared parameters across views
   * exceeds what the residual noise predicts, measured by leaving out one
   * view at a time. The residual noise model takes every corner's error
   * as independent; errors shared by a view's corners (a lens model or
   * target that does not fit exactly, a detector bias) are not in it, and
   * on real images make the estimate vary between view sets several
   * times more than predicted. `covariance` and `views` are already
   * scaled by it. `None` when the views scatter no more than the noise
   * predicts (within the scatter's own sampling noise, at 97.5 %), and
   * below six views.
   */
  view_scatter?: number | null;
  /**
   * The view scatter of each group of parameters (the cameras, the rig's
   * extrinsics, the hand-eye, the laser planes): which of them scatter,
   * where `view_scatter` is one mean over all. A diagnostic:
   * `covariance` is scaled by `view_scatter` alone. Empty when the result
   * has fewer than two groups, below six views, and for a covariance
   * derived from several solves.
   */
  view_scatter_groups?: GroupScatter[];
  /**
   * Per-view parameters, one block per view that has free ones.
   */
  views?: ViewCovariance[];
}
/**
 * The error of a result's shared parameters at second order, against
 * their covariance.
 *
 * The covariance is the first-order error: linear in the noise. Where the
 * views pin a combination of parameters down only through large errors of
 * others that cancel in it (centred, mildly tilted views leave a camera's
 * rotation and its principal point to trade off this way), the error's
 * second-order term, quadratic in the noise, can exceed the first along
 * that combination while every parameter's own σ still holds. A consumer
 * that takes the whole covariance as a Gaussian (a prior, a test of two
 * calibrations against each other) then trusts the combination too much.
 *
 * The prediction comes from the residuals' curvature along simulated
 * first-order errors, at the result's own noise level; it grows with the
 * noise's variance.
 */
export interface SecondOrderError {
  /**
   * The worst combination, `Σ wᵢ pᵢ / σᵢ` over the shared parameters
   * `pᵢ`: its largest terms, by decreasing magnitude of the weight `wᵢ`
   * (the largest +1, the others down to a quarter of it, at most six).
   */
  combination: CombinationTerm[];
  /**
   * The predicted scatter of the worst combination of the shared
   * parameters, over the σ the covariance states for it: 1 when the
   * first order describes the error, 3 when the error there is three
   * times its stated σ.
   */
  max_scatter_ratio: number;
  /**
   * The predicted mean normalized estimation error squared of the shared
   * parameters (`eᵀ Σ⁻¹ e`), per parameter: 1 when the first order
   * describes the error.
   */
  nees_ratio: number;
}
/**
 * The view scatter of one group of parameters.
 *
 * The covariance is scaled by one factor for all parameters, so where the
 * groups scatter differently it overstates the σ of some and understates
 * others': by `√(view_scatter / total)`, averaged over the group (a `None`
 * counts as 1). The ratios are not factors to rescale the
 * covariance with. Errors of different groups cancel in the quantities a
 * calibration is used for (a principal point's against a camera's rotation
 * in the rig), and scaling each group's rows and columns by its own factor
 * undoes that.
 */
export interface GroupScatter {
  /**
   * The same for the part of the group's error that does not follow from
   * the groups listed before it. A hand-eye with a `total` of 7 and no
   * `added` scatters only because the cameras' parameters do. `None` when
   * not significantly more than predicted.
   */
  added?: number | null;
  /**
   * The group.
   */
  group: ParameterGroup2;
  /**
   * Labels of its parameters.
   */
  labels: string[];
  /**
   * How many times the variance of the group's parameters across views
   * exceeds what the residual noise predicts, as
   * [`ParameterCovariance::view_scatter`] measures it for all of them.
   * `None` when not significantly more (at 97.5 %).
   */
  total?: number | null;
}
/**
 * The covariance of one view's own parameters.
 */
export interface ViewCovariance {
  /**
   * Their covariance: one row per label, symmetric.
   */
  covariance: number[][];
  /**
   * Labels of the view's parameters, e.g. `cam_se3_target.rx`.
   */
  labels: string[];
  /**
   * View index, as in the result's per-view lists.
   */
  view: number;
}
/**
 * Container bundled into every `*Export` carrying the per-feature drill-down
 * data the diagnose UI consumes.
 *
 * Empty `Vec`s mean "this problem type does not produce observations of that
 * flavor" (e.g., `PlanarIntrinsicsExport.per_feature_residuals.laser` is
 * always empty). The histogram fields are `Option`: `None` means the problem
 * type chose not to produce a per-camera aggregate; `Some(vec)` length must
 * match `num_cameras`.
 */
export interface PerFeatureResiduals {
  /**
   * Per-laser-pixel residual records, view-major.
   */
  laser?: LaserFeatureResidual[];
  /**
   * Per-camera laser pixel-distance histogram (length = `num_cameras`).
   */
  laser_hist_per_cam?: FeatureResidualHistogram[] | null;
  /**
   * The projected laser line of each (view, camera) with laser pixels,
   * view-major.
   */
  laser_lines?: LaserLineTrace[];
  /**
   * Per-target-corner reprojection records, view-major.
   */
  target?: TargetFeatureResidual[];
  /**
   * Per-camera target reprojection histogram (length = `num_cameras`).
   */
  target_hist_per_cam?: FeatureResidualHistogram[] | null;
}
/**
 * Reprojection record for a single laser pixel in a single view.
 */
export interface LaserFeatureResidual {
  /**
   * Camera index. `0` for single-camera problem types.
   */
  camera: number;
  /**
   * Pixel index within the view's laser pixel list.
   */
  feature: number;
  /**
   * Observed laser pixel coordinate.
   *
   * @minItems 2
   * @maxItems 2
   */
  observed_px: [number, number];
  /**
   * Point-to-plane distance in meters between the back-projected ray and
   * the calibrated laser plane. `None` if the ray does not intersect.
   */
  residual_m?: number | null;
  /**
   * Distance (non-negative) from `observed_px` to the projected laser
   * line, in pixels: the magnitude of the line-distance residual the laser
   * solve minimizes, measured on the undistorted image plane and scaled by
   * `sqrt(fx·fy)`. For parallel laser and target planes the line is their
   * common vanishing line. `None` if the planes share no line with a
   * finite image (see the module documentation).
   */
  residual_px?: number | null;
  /**
   * View index in the input dataset.
   */
  view: number;
}
/**
 * Aggregate residual histogram for a (set of) reprojection error samples.
 *
 * Buckets are fixed at `[<=1, <=2, <=5, <=10, >10]` pixels — see
 * [`REPROJECTION_HISTOGRAM_EDGES_PX`].
 */
export interface FeatureResidualHistogram {
  /**
   * Bucket edges in pixels: `[1.0, 2.0, 5.0, 10.0]`.
   *
   * @minItems 4
   * @maxItems 4
   */
  bucket_edges_px: [number, number, number, number];
  /**
   * Total number of error samples included in the histogram.
   */
  count: number;
  /**
   * Counts in each bucket: `[<=1, <=2, <=5, <=10, >10]`.
   * `counts.iter().sum() == count`.
   *
   * @minItems 5
   * @maxItems 5
   */
  counts: [number, number, number, number, number];
  /**
   * Maximum error (pixels). `0.0` when `count == 0`.
   */
  max: number;
  /**
   * Mean error (pixels). `0.0` when `count == 0`.
   */
  mean: number;
}
/**
 * The calibrated laser line in one view's image.
 */
export interface LaserLineTrace {
  /**
   * Camera index. `0` for single-camera problem types.
   */
  camera: number;
  /**
   * Points of the line in pixels, in order along it, spanning the view's
   * laser pixels.
   */
  points_px: [number, number][];
  /**
   * View index in the input dataset.
   */
  view: number;
}
/**
 * Reprojection record for a single target feature in a single view.
 */
export interface TargetFeatureResidual {
  /**
   * Camera index. `0` for single-camera problem types.
   */
  camera: number;
  /**
   * Euclidean pixel distance `|projected - observed|`.
   * `None` iff `projected_px` is `None`.
   */
  error_px?: number | null;
  /**
   * The error whitened by the feature's stated covariance,
   * `√(eᵀ Σ⁻¹ e)`: its size in units of the feature's standard deviation
   * along it. `None` when the input states no covariance or the
   * projection failed.
   */
  error_whitened?: number | null;
  /**
   * Feature index within the view's `points_3d`.
   */
  feature: number;
  /**
   * Observed pixel coordinate.
   *
   * @minItems 2
   * @maxItems 2
   */
  observed_px: [number, number];
  /**
   * Projected pixel using the calibrated camera + recovered pose.
   * `None` when projection diverges (point behind camera, distortion failure).
   *
   * @minItems 2
   * @maxItems 2
   */
  projected_px?: [number, number] | null;
  /**
   * 3D point in target / world frame (meters).
   *
   * @minItems 3
   * @maxItems 3
   */
  target_xyz_m: [number, number, number];
  /**
   * View index in the input dataset.
   */
  view: number;
}
/**
 * Write the seed `from` makes (as `seed_preview` answers it) to the file
 * `dest` inside a root: TOML by its `.toml` extension, JSON by `.json`,
 * the format a project's `[seed] file` reads. An existing file is
 * `file_exists` unless `overwrite`; the file's folder must exist.
 */
export interface ExportSeedArgs {
  dest: UserPath;
  from: SeedFrom;
  overwrite?: boolean;
}
/**
 * A seed written to a file.
 */
export interface ExportedSeed {
  /**
   * The file written, absolute.
   */
  path: string;
  /**
   * The seed and where it came from, as `seed_preview` answers it.
   */
  preview: SeedPreview;
}
/**
 * A seed and where it came from.
 */
export interface SeedPreview {
  /**
   * What only some of the aggregated runs have (`<camera>.cam_se3_rig`,
   * `<camera>.laser_plane`, `handeye`), left out of the aggregate rather
   * than filled in; without mounts, a seed of several cameras leaves out
   * the hand-eye too. Empty for one run's seed.
   */
  omitted: string[];
  /**
   * The runs it was made from, in the order given (for `units`, each
   * device's representative run).
   */
  runs: SeedRun[];
  /**
   * The seed: what a seeded run starts from.
   */
  seed: DeviceSeed;
  /**
   * Each aggregated value's values across the runs, median, 1.4826·MAD,
   * min and max (the library's labels: `cam0.fx`, `cam1.cam_se3_rig.tx`,
   * `cam0.laser_plane.nx`, `handeye.rz`); empty for one run's seed.
   */
  spread: SeedSpread[];
}
/**
 * A run a seed was made from.
 */
export interface SeedRun {
  id: string;
  /**
   * The project folder.
   */
  project: string;
}
/**
 * Make the sample dataset `id` (one of `server_info.samples`) available
 * as a project and answer its folder: the files are downloaded into the
 * back end's samples folder (always one of its roots), checked against
 * their SHA-256 and reused later, and the folder becomes a project
 * holding an editable copy of the sample's manifest (once; an existing project is kept
 * with its runs). A back end built without samples answers `invalid`.
 */
export interface FetchSampleArgs {
  id: string;
}
/**
 * Drop `dir` from the recent projects (one that no longer opens).
 */
export interface ForgetRecentArgs {
  dir: UserPath;
}
/**
 * A form: the JSON Schema it renders and the value it starts from.
 */
export interface FormSchema {
  /**
   * The value a new form starts from: the type's default.
   */
  default: unknown;
  /**
   * A JSON Schema (draft 2020-12, as the library emits it).
   */
  schema: unknown;
}
/**
 * The image file at `path`, as a browser can decode it: JPEG, PNG, WebP,
 * GIF and BMP are the file itself; TIFF, PNM and the other formats the
 * back end reads become an 8-bit PNG (a 16-bit image reduced as the
 * detectors reduce it). With `max`, a JPEG thumbnail whose longest side is
 * at most `max`, snapped up to 160, 320, 640 or 1280.
 */
export interface ImageQuery {
  max?: number | null;
  path: UserPath;
}
/**
 * Add an export calibrated elsewhere to the project as its next run: an
 * export file, a `vcal run -o` folder (its `calibration.json`) or a run
 * folder (its `export.json`). `import_mismatch` for another workflow or
 * camera count than the project's; the export, and every image its image
 * manifest names, must lie inside a root.
 */
export interface ImportExportArgs {
  dir: UserPath;
  export: UserPath;
  notes?: RunNotes;
}
/**
 * A job as the registry knows it.
 */
export interface JobInfo {
  /**
   * The job command that started it.
   */
  command: string;
  /**
   * `<counter>-<8 random hex digits>`: unique within the process and not
   * reused by the next one.
   */
  id: string;
  /**
   * Its latest progress report, if it sent one.
   */
  last_event?: unknown;
  state: JobState;
}
/**
 * The job `id`: its state, its last progress report, its output once
 * done.
 */
export interface JobStatusArgs {
  id: string;
}
/**
 * A camera of a [`LaserProjectDraft`].
 */
export interface LaserDraftCamera {
  id: string;
  /**
   * The laser images the drafted pattern matches; 0 when none were found
   * and the draft names none.
   */
  laser_frames: number;
  /**
   * The target images its pattern matches.
   */
  target_frames: number;
}
/**
 * What the laser frame pairing leaves over.
 */
export interface LaserFramePairing {
  /**
   * The laser frames that pair with no view, by camera, each camera's in
   * the order its images sort.
   */
  unpaired: UnpairedLaserFrameRef[];
}
/**
 * A laser frame that pairs with no view.
 */
export interface UnpairedLaserFrameRef {
  /**
   * Index of the camera in the manifest's `cameras`.
   */
  camera: number;
  /**
   * The laser image, as `images` names images.
   */
  image: string;
  /**
   * The pairing token it carries: its index among the camera's laser
   * images under index pairing, the token its file name yields under
   * token pairing; absent when the file name yields none. A token of a
   * view belongs to a view another frame of the camera pairs with.
   */
  token?: string | null;
}
/**
 * A drafted laser project.
 */
export interface LaserProjectDraft {
  /**
   * The cameras, in manifest order.
   */
  cameras: LaserDraftCamera[];
  /**
   * The folder the dataset's relative paths resolve against, absolute:
   * the source project's. `spec` names it relative to `dir`.
   */
  data_root: string;
  /**
   * A folder for it that does not exist yet: beside the source project
   * when that lies inside a root, else inside the source project.
   */
  dir: string;
  /**
   * Where the laser lines scatter on the target's cover, as the run
   * states it: `pattern` needs the lasers' apexes. Absent without a
   * cover.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Why the library would refuse the run as an upstream calibration,
   * whatever the draft says (a cover that does not state where the laser
   * lines scatter); absent when it takes it.
   */
  refused?: string | null;
  /**
   * The definition to complete and give to `create_project`.
   */
  spec: ProjectSpec;
}
/**
 * View `view` of a rig laser run (`rig_laserline_device`,
 * `rig_handeye_laserline`) as its lasers measure the target: every laser
 * line's points in the rig frame, their heights against the target's pose,
 * and the distance of every two lines where they cross. No image is read.
 * `invalid`, in the library's words, for another workflow's run, a view the
 * run does not have, or an export that lacks what the measurement needs.
 */
export interface LaserSnapArgs {
  run: RunRef;
  /**
   * The view, by index in the export's `rig_se3_target`.
   */
  view: number;
}
/**
 * Export type for laserline device calibration.
 */
export interface LaserlineDeviceExport {
  /**
   * Per-view target poses (`cam_se3_target`).
   */
  cam_se3_target: Iso3Schema[];
  /**
   * The calibrated camera, in its model.
   */
  camera: CameraParams;
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * Export-type discriminator — always [`ProblemKind::LaserlineDevice`].
   */
  kind: ProblemKind;
  /**
   * The laser plane in the camera frame.
   */
  laser_plane: LaserPlane;
  /**
   * The laser residual the plane was fitted with, which sets the unit of
   * `stats.mean_laser_error` and `stats.per_view_laser_errors`: metres for
   * `point_to_plane`, pixels for `line_dist_normalized`. Absent in exports
   * written before this field existed.
   */
  laser_residual_type?: LaserlineResidualType | null;
  /**
   * Where the laser lines were taken to scatter on the cover
   * ([`LaserScatter`]); present with a cover.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Mean reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera reprojection errors (single element for single-camera workflows).
   */
  per_cam_reproj_errors: number[];
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * Laserline statistics payload.
   */
  stats: LaserlineStats;
  /**
   * The transparent cover over the target the calibration modelled (its
   * stated thickness, held): the laser plane was fitted to the line on
   * it, where `laser_scatter` says. Absent without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the calibrated parameters (camera and laser plane), with
   * the noise level the residuals imply.
   */
  uncertainty?: Uncertainty;
}
/**
 * Summary statistics for a laserline calibration result.
 */
export interface LaserlineStats {
  /**
   * Mean laser residual (units depend on residual type).
   */
  mean_laser_error: number;
  /**
   * Mean reprojection error for calibration points (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-view mean laser residual (same units as `mean_laser_error`).
   */
  per_view_laser_errors: number[];
  /**
   * Per-view mean reprojection error (pixels).
   */
  per_view_reproj_errors: number[];
}
/**
 * A transparent plane-parallel cover over a planar target: a layer of
 * thickness `thickness_m` and refractive index `refractive_index` lying on
 * the pattern, on the side the cameras see it from, such as the front
 * glass of a display a pattern is shown on.
 *
 * A cover is valid by construction: both values are finite and the index
 * is at least 1. The thickness may be negative only as an estimate (the
 * analytic continuation of the refraction through zero); a declared
 * thickness is not.
 */
export interface TargetCover {
  /**
   * Refractive index of the layer (1 is air).
   */
  refractive_index: number;
  /**
   * Thickness of the layer in metres.
   */
  thickness_m: number;
}
/**
 * The library scan, and for each project that has one a preview image.
 */
export interface LibraryListing {
  /**
   * The folders and projects that could not be read, sorted by path.
   */
  failures: ScanFailure[];
  /**
   * By project folder, the first image of the project's first view (its
   * first camera's), absolute: what a card shows as the project's
   * thumbnail. A project whose images cannot be listed, or lie outside
   * the roots, has none.
   */
  previews?: {
    [k: string]: string;
  };
  /**
   * The projects, sorted by folder.
   */
  projects: ProjectEntry[];
  /**
   * The project files the scan found and did not read, sorted by path:
   * a project inside another project's folder (projects do not nest),
   * each with the reason (`inside the project <folder>`).
   */
  skipped?: ScanFailure[];
}
/**
 * One project a scan found.
 */
export interface ProjectEntry {
  /**
   * The device it calibrates.
   */
  device?: DeviceIdentity | null;
  /**
   * The project folder, absolute.
   */
  dir: string;
  /**
   * The project's name, or its folder's.
   */
  name: string;
  /**
   * Its runs, in listing order.
   */
  runs: RunInfo[];
  /**
   * Its dataset's workflow; `None` when a referenced manifest cannot be
   * read.
   */
  topology?: ProblemKind | null;
}
/**
 * The folder `path`, or the root folders without one. Entries whose name
 * starts with a dot are left out, and so is a symbolic link that leads out
 * of the roots; past 5 000 entries the listing is `truncated`.
 */
export interface ListDirArgs {
  path?: UserPath | null;
  show?: Show;
}
/**
 * Every job the back end still knows of, live or recently finished, in
 * start order.
 */
export interface ListJobsArgs {}
/**
 * The project's runs (as `open_project` lists them).
 */
export interface ListRunsArgs {
  dir: UserPath;
}
/**
 * A check's measured value and the limit that decided its status.
 */
export interface Measurement {
  /**
   * The limit it was compared to: the one it crossed, or, for a pass, the
   * nearest one.
   */
  threshold: number;
  /**
   * The unit of both.
   */
  unit: Unit;
  /**
   * The measured value; for a check over several items (views, parameter
   * pairs), the worst one.
   */
  value: number;
}
/**
 * An object as the rig's lasers measure it.
 */
export interface ObjectSnap {
  /**
   * Where two lines cross, by their cameras, each line fitted there with
   * a parabola. Their mirror angles are not known.
   */
  crossings: LaserCrossing[];
  /**
   * The laser line of each image, in camera order; one with no points is
   * an image no line was found in.
   */
  lines: SnapLine[];
  /**
   * Every line's points, as `CalibrationSnap.positions`.
   */
  positions: BlobRef;
}
/**
 * One laser image per camera of any object, measured by the run's
 * calibration: each laser's line is found in its camera's image, its
 * points measured in the rig frame, and every two lines compared where they
 * cross. The images are read as the calibration read its own: a camera's
 * region of interest and the lasers' scan axis are those the run was made
 * with (the project's, for an imported run). The object is taken to be
 * bare: no cover is corrected for. Nothing is stored. `invalid` for a run
 * without laser planes, a camera the run does not have or that is named
 * twice, and an image of another size than the camera's.
 */
export interface ObjectSnapArgs {
  images: SnapImage[];
  run: RunRef;
}
/**
 * One camera's laser image.
 */
export interface SnapImage {
  /**
   * The camera, by index in the run's export.
   */
  camera: number;
  path: UserPath;
}
/**
 * Open the project in `dir`: its definition, the resolved dataset and
 * configuration, the digests of its inputs and its runs. A version 1
 * project of the app's earlier format opens as it is (it is migrated when
 * saved). `not_a_project` for a folder without a project file,
 * `forbidden_path` when the project names a data folder or manifest
 * outside the roots. It becomes the most recent project. Opening again is
 * how a client reloads a project: the back end keeps none open.
 */
export interface OpenProjectArgs {
  dir: UserPath;
}
/**
 * Export format for planar intrinsics calibration.
 */
export interface PlanarIntrinsicsExport {
  /**
   * The camera's blur shift, when the config models one: a feature of
   * blur width `σ` is predicted at its projection plus `σ·(u, v)` px. Its
   * standard deviations are `blur_shift.u` and `blur_shift.v` in
   * `uncertainty`; the residuals and errors are against the shifted
   * prediction. Absent without a blur shift.
   */
  blur_shift?: BlurShift | null;
  /**
   * Per-view target poses (`cam_se3_target`).
   */
  cam_se3_target: Iso3Schema[];
  /**
   * The calibrated camera, in its model; `camera.sensor` states whether a
   * tilted sensor was calibrated.
   */
  camera: CameraParams;
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * Export-type discriminator — always [`ProblemKind::PlanarIntrinsics`].
   */
  kind: ProblemKind;
  /**
   * Mean reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera reprojection errors (single element for single-camera workflows).
   */
  per_cam_reproj_errors: number[];
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The transparent cover over the target the calibration modelled, of
   * the configured thickness; absent without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the calibrated parameters: `fx ± σ` (and `tilt_x ± σ`
   * for a tilted sensor), correlations, and the noise level the residuals
   * imply.
   */
  uncertainty?: Uncertainty;
}
/**
 * A camera's laser plane in two runs, in the camera's frame.
 */
export interface PlaneDifference {
  /**
   * The bends of the laser's sheet, when either plane has one.
   */
  bend?: BendDifference | null;
  /**
   * The camera's id.
   */
  camera: string;
  /**
   * `other − reference`, metres.
   */
  distance_delta_m: number;
  /**
   * The other run's distance, its plane's sign matched to the
   * reference's normal, metres.
   */
  distance_other_m: number;
  /**
   * `distance_delta_m` over the reference's σ of `d`. Not a test.
   */
  distance_over_reference_sigma?: number | null;
  /**
   * The reference's distance `d` of `n · p + d = 0`, metres.
   */
  distance_reference_m: number;
  /**
   * The test of the distance difference, when the data relation
   * supports one.
   */
  distance_test: DifferenceTest;
  /**
   * The angle between the two normals, degrees.
   */
  normal_angle_deg: number;
  /**
   * The shapes of the laser's sheet beyond its bend, when either plane
   * has one.
   */
  shape?: ShapeDifference | null;
}
/**
 * The shape of a laser's sheet beyond its bend
 * ([`LaserShape`](vision_calibration_core::LaserShape)) in two runs. A
 * plane without a shape counts as having none to correct.
 *
 * Each run gives its shape over the fan its own lines covered, so the two
 * lists of coefficients are not compared one by one, and the difference has
 * no test.
 */
export interface ShapeDifference {
  /**
   * The other run's, radians, over its own fan and to the side of its own
   * normal; `None` for a plane without a shape.
   *
   * @minItems 4
   * @maxItems 4
   */
  other_rad?: [number, number, number, number] | null;
  /**
   * The reference's coefficients of order 3 to 6, radians; `None` for a
   * plane without a shape.
   *
   * @minItems 4
   * @maxItems 4
   */
  reference_rad?: [number, number, number, number] | null;
  /**
   * The root mean square over the reference's fan (over the other's when
   * the reference has no shape) of the difference of the two corrections
   * toward the same points, radians: times the distance from the laser,
   * how far apart they put the sheet.
   */
  rms_rad: number;
}
/**
 * A pose in two runs.
 */
export interface PoseDifference {
  /**
   * The tangent's length in the reference's covariance,
   * `√(τᵀ Σ_ref⁻¹ τ)`: the change in units of the reference's stated
   * uncertainty. Not a test.
   */
  delta_over_reference_sigma?: number | null;
  /**
   * The pose, its frames named by camera id: `<camera>_se3_<reference>`
   * for a camera's pose relative to the reference run's reference
   * camera; `gripper_se3_<reference>` or `<reference>_se3_base` for the
   * hand-eye.
   */
  label: string;
  /**
   * The angle of the rotation between the two, degrees.
   */
  rotation_deg: number;
  /**
   * `Log(P_ref⁻¹ · P_other)` as `[ωx, ωy, ωz, vx, vy, vz]` (radians,
   * metres): the difference in the covariance's right-perturbation
   * tangent, in the pose's source frame.
   *
   * @minItems 6
   * @maxItems 6
   */
  tangent: [number, number, number, number, number, number];
  /**
   * The test of the difference, when the data relation supports one.
   */
  test: JointTest;
  /**
   * The translations' difference, `other − reference`, in the pose's
   * target frame, metres.
   *
   * @minItems 3
   * @maxItems 3
   */
  translation_m: [number, number, number];
  /**
   * Its length, metres.
   */
  translation_norm_m: number;
}
/**
 * One pose of the manifest's robot pose file.
 */
export interface PoseRef {
  /**
   * Its `pose_id`, when the manifest maps a `pose_id` column.
   */
  id?: string | null;
  /**
   * Its zero-based position among the file's poses (a CSV's header
   * excluded), as a pose parse error names it.
   */
  index: number;
}
/**
 * The digests of a project's inputs as they stand, for what is known
 * before any image is read: each part of an [`InputDigest`] but the
 * detections, computed as a run computes it. A calibrated run whose
 * digest differs from its project's in one of these parts was made from
 * other inputs than the project now states (a run's own configuration
 * changes count as such a difference).
 */
export interface ProjectDigest {
  /**
   * As [`InputDigest::config`], of the project's configuration.
   */
  config: string;
  /**
   * As [`InputDigest::dataset`].
   */
  dataset: string;
  /**
   * As [`InputDigest::exclusions`].
   */
  exclusions: string;
  /**
   * As [`InputDigest::quality`].
   */
  quality: string;
  /**
   * As [`InputDigest::seed`], of the project's `[seed]`.
   */
  seed?: string | null;
}
/**
 * An open project: its definition as on disk, what it resolves to, and its
 * runs.
 */
export interface ProjectView {
  /**
   * The workflow's configuration: its defaults with the project's
   * changes, or why they do not make a valid one.
   */
  config: ConfigState;
  /**
   * The folder the manifest's relative paths resolve against.
   */
  data_root: string;
  /**
   * The dataset's manifest, or why it cannot be read: a broken
   * referenced manifest still opens the project.
   */
  dataset: DatasetState;
  /**
   * Whether the manifest is the project file's (and edited with it); a
   * referenced manifest file is never written.
   */
  dataset_editable: boolean;
  /**
   * The project folder.
   */
  dir: string;
  /**
   * The project file's format version on disk: 1 for a project of the
   * app's earlier format until it is saved (then 2).
   */
  file_version: number;
  /**
   * The digests of the project's inputs as they stand (no image read),
   * to compare with each run's: absent when the dataset or the
   * configuration does not resolve.
   */
  input_digest?: ProjectDigest | null;
  /**
   * Its name, or its folder's.
   */
  name: string;
  /**
   * The project file's content revision as read: `save_project` sends it
   * back, and is refused with `changed_on_disk` when the file changed
   * since.
   */
  revision: string;
  /**
   * The runs: numbered runs by number, then others by name.
   */
  runs: RunInfo[];
  /**
   * The project file's definition.
   */
  spec: ProjectSpec;
}
/**
 * The dataset's views and the project's problems.
 */
export interface ProjectViews {
  /**
   * The cameras' ids, in manifest order.
   */
  cameras: string[];
  /**
   * How the views pair with the cameras' laser frames (each view's
   * `laser_frames`); absent when no camera declares laser images, or
   * when they cannot be listed (a message says why).
   */
  laser_frames?: LaserFramePairing | null;
  /**
   * What a run would refuse, each with the field it is about when there
   * is one; empty when the project would run.
   */
  messages: StudioError[];
  /**
   * How the views pair with the manifest's robot poses (each view's
   * `pose`); absent when the manifest declares none, or when the pose
   * file cannot be listed (a message says why).
   */
  poses?: RobotPosePairing | null;
  /**
   * The views, in pairing order; empty when the images cannot be
   * listed or paired (a message says why).
   */
  views: ViewRow[];
}
/**
 * What the robot pose pairing leaves over.
 */
export interface RobotPosePairing {
  /**
   * The poses that pair with no view, in file order.
   */
  unpaired: PoseRef[];
}
/**
 * One view of the dataset.
 */
export interface ViewRow {
  /**
   * Each camera's image, relative to the data folder (absolute outside
   * it), `/`-separated; `null` where a camera has none.
   */
  images: (string | null)[];
  /**
   * Each camera's laser frame in the view, as `images` names images;
   * `null` where a camera has none. Empty when the reply has no
   * `laser_frames`.
   */
  laser_frames?: (string | null)[];
  /**
   * The robot pose the view pairs with; absent when none does, or when
   * the reply has no `poses`.
   */
  pose?: PoseRef | null;
  /**
   * Its pairing token (the view's index under index pairing).
   */
  token: string;
}
/**
 * The views the project's images pair into, without reading an image, and
 * what is wrong with the project as a run would find it before detection:
 * of the saved project, or of the draft `spec` when given (nothing is
 * written). Each problem is a message with the field it is about. With
 * robot poses or laser images in the manifest, each view also names the
 * pose and the laser frames it pairs with, and what pairs with no view is
 * listed.
 *
 * With a `spec`, `dir` may also be a folder that is not a project yet (a
 * new project's data folder): the draft is then judged as a project in
 * that folder, its inline manifest's `root` read against it.
 */
export interface ProjectViewsArgs {
  dir: UserPath;
  spec?: ProjectSpec | null;
}
/**
 * Where run `other`'s calibration of camera `camera` (its id: cameras are
 * matched by id, as `compare_runs` matches them) projects the rays run
 * `reference`'s calibration of it sees, on the maps' grid over the
 * reference's image: one plane of `dx`, `dy` and `magnitude` (px, `other −
 * reference` at the same ray, after `compensation`, by default the
 * rotation of the other camera's frame that brings the two closest) and
 * `fitted` (1 where the node is in the region either run's features cover,
 * which the rotation is fitted on and the `*_fit_px` statistics are taken
 * over; 0 outside it, where both models extrapolate). `NaN` where either
 * camera has no value. With the same `columns` (`grid_columns`) and
 * `compensation` its numbers are `compare_runs`' projection summary of the
 * camera. `unavailable`, with the library's reason, when the difference
 * cannot be made (too few covered nodes with a value, a singular fit, a
 * camera that is not central). `columns` as `distortion_map`'s; a run whose
 * record states another image size for the camera than the dataset's
 * images have now is `invalid`.
 */
export interface ProjectionDifferenceMapArgs {
  /**
   * The camera's id.
   */
  camera: string;
  columns?: number | null;
  compensation?: Compensation & string;
  /**
   * The project folder.
   */
  dir: UserPath;
  /**
   * The id of the run compared with it.
   */
  other: string;
  /**
   * The reference run's id: the grid is its camera's image.
   */
  reference: string;
}
/**
 * The projection uncertainty of camera `camera` on the maps' grid: one
 * plane, `sigma`, the major-axis σ in pixels of where the camera-frame ray
 * through each node lands, from the covariance of the camera's
 * parameters; `NaN` where no ray reaches a node. `unavailable`, with the
 * reason, for a run without a covariance or whose camera parameters were
 * all held fixed. `columns` as `distortion_map`'s.
 */
export interface ProjectionSigmaMapArgs {
  camera: number;
  columns?: number | null;
  run: RunRef;
}
/**
 * The projection uncertainty of one camera over its image.
 *
 * Grid nodes are evenly spaced from pixel `(0, 0)` to
 * `(width − 1, height − 1)`, corners included, and listed row by row from
 * the top-left. Each value is the major-axis standard deviation, in pixels,
 * of where the ray through the node projects.
 */
export interface ProjectionUncertainty {
  /**
   * σ at the image centre, pixels.
   */
  center: number;
  /**
   * Nodes per grid row.
   */
  columns: number;
  /**
   * The largest σ of the four corners, pixels; `None` when no ray reaches
   * any of them.
   */
  corner?: number | null;
  /**
   * `[width, height]` of the image, pixels.
   *
   * @minItems 2
   * @maxItems 2
   */
  image_size: [number, number];
  /**
   * The largest σ of the grid and the centre, pixels.
   */
  max: number;
  /**
   * Grid rows.
   */
  rows: number;
  /**
   * Major-axis σ at each node, pixels. `None` where no ray reaches the
   * node, as where a strong distortion folds the image over.
   */
  sigma: (number | null)[];
}
/**
 * The projection uncertainty of `camera` of the run over an image of
 * `image_width` × `image_height` pixels.
 */
export interface ProjectionUncertaintyArgs {
  camera: number;
  image_height: number;
  image_width: number;
  run: RunRef;
}
/**
 * One check of a [`QualityReport`].
 */
export interface QualityCheck {
  /**
   * The camera, for a check made per camera; `None` for one about the
   * whole result.
   */
  camera?: number | null;
  /**
   * What the check examines.
   */
  kind: CheckKind;
  /**
   * The measured value; absent for a check not applicable, and for the
   * observability and convergence checks, which read a status.
   */
  measurement?: Measurement | null;
  /**
   * One sentence on the outcome, or on why the check was not applicable.
   */
  message: string;
  /**
   * Its outcome.
   */
  status: CheckStatus;
  /**
   * What the check names: unobservable or at-bound parameter labels,
   * correlated parameter pairs (`fx/cx`), outlier views (`view 3`), or
   * pairs of cameras (`cam1/cam2`).
   */
  subjects?: string[];
}
/**
 * The verdict on a calibration result and the checks behind it.
 */
export interface QualityReport {
  /**
   * Every check, the result-wide ones first, then each camera's.
   */
  checks: QualityCheck[];
  /**
   * The worst verdict of the assessed checks; `warn` when no check could
   * be assessed, since then nothing vouches for the result.
   */
  verdict: Verdict;
}
/**
 * Read the dataset manifest at `path`: TOML for a `.toml` extension, JSON
 * otherwise.
 */
export interface ReadManifestArgs {
  path: UserPath;
}
/**
 * The projects opened most recently on this back end, newest first.
 */
export interface RecentProjectsArgs {}
/**
 * A stated relation the runs contradict, and why: the difference is then
 * treated as [`DataRelation::Overlapping`].
 */
export interface RelationRefusal {
  /**
   * Why it does not hold.
   */
  reason: RefusalReason;
  /**
   * The relation as stated.
   */
  stated: DataRelation;
}
/**
 * Remove `path` from the root folders (the desktop). The samples' folder
 * is always a root.
 */
export interface RemoveRootArgs {
  path: UserPath;
}
/**
 * The run's page, `report.html` (written with every calibration this app
 * runs), served sandboxed: its scripts run without access to the app.
 * `io` when the run has none.
 */
export interface ReportQuery {
  run: RunRef;
}
/**
 * A camera's residual map (see `residual_map`). The residual is
 * `observed − projected`, the sign of a distortion map's layer.
 */
export interface ResidualMap {
  /**
   * The Gaussian kernel's σ the map used, pixels.
   */
  bandwidth_px: number;
  bandwidth_selection: BandwidthSelection;
  camera: number;
  /**
   * Whether the run's board poses come through a rig or robot chain
   * (rig and hand-eye workflows): the residuals then include the chain's
   * pose error, with a smooth pattern per view, besides the camera
   * model's misfit.
   */
  chain_level: boolean;
  grid: MapGrid;
  /**
   * The options as used (`views` sorted): `min_effective_samples` is
   * the support boundary, the `effective_samples` level where the map
   * ends; `min_effective_views` where `std_error` and `significance`
   * end.
   */
  options: ResidualMapOptions;
  /**
   * The records left out as outliers, as indices into the export's
   * `per_feature_residuals.target` (and `residual_records`' `index`).
   */
  outliers: number[];
  plane: MapPlane;
  /**
   * The selected records without a projection, left out.
   */
  unprojected: number;
  /**
   * The records mapped.
   */
  used: number;
  /**
   * The number of views mapped.
   */
  views: number;
}
/**
 * Options of [`residual_map`].
 */
export interface ResidualMapOptions {
  /**
   * The kernel's bandwidth. Default [`Bandwidth::Auto`]: a field's scale
   * differs from capture to capture, and cross-validation over views
   * finds it without fitting each view's pose error as a field.
   */
  bandwidth?: Bandwidth & string;
  /**
   * The fewest effective samples `1/Σ l_k²` a node needs for a value;
   * finite, ≥ 1. Default 8: below it the local fit is mostly one or two
   * records' noise.
   */
  min_effective_samples?: number;
  /**
   * The fewest effective views a node needs for a standard error and a
   * significance; finite, ≥ 2. Default 5: the view-clustered standard
   * error is estimated from that many independent captures, and with
   * fewer it understates the scatter.
   */
  min_effective_views?: number;
  /**
   * Records with `|e|` above this many robust σ (`median |e| / 1.1774`,
   * the Rayleigh median) are left out as outliers; finite, > 0. Default
   * 8, a tail of `exp(−32)` under Gaussian noise: a genuine systematic
   * field at the corners can reach several σ, and a global threshold must
   * not clip the signal the map is meant to show.
   */
  outlier_factor?: number;
  /**
   * The views to map, by their index in the input; `None` (the default)
   * maps all. With one view (or fewer effective views than
   * [`min_effective_views`](Self::min_effective_views)) the mean includes
   * that view's pose error and has no significance.
   */
  views?: number[] | null;
}
/**
 * The systematic part of camera `camera`'s reprojection residuals over its
 * image, the library's local-linear residual map: one plane of eight
 * channels, `mean_dx`, `mean_dy`, `mean_magnitude` (the smoothed mean of
 * `observed − projected`, px), `rms` (px), `std_error` (px, view-clustered),
 * `significance` (χ: above 3.03 is p < 0.01), `effective_samples` and
 * `effective_views`. Records sit at their projection. `NaN` where the
 * support is too thin (`effective_samples` below
 * `options.min_effective_samples`) and, for `std_error` and
 * `significance`, with too few effective views. `options.views` maps a
 * subset of the views (their indices in the export); one view, or too few
 * effective views, gives a mean that includes the views' pose error and no
 * significance. `columns` as `distortion_map`'s. `invalid` for a run
 * without per-feature residuals of the camera.
 */
export interface ResidualMapArgs {
  camera: number;
  columns?: number | null;
  options?: ResidualMapOptions;
  run: RunRef;
}
/**
 * A camera's per-feature residual records, one column per field; entry
 * `i` of every column is one record.
 */
export interface ResidualRecords {
  /**
   * Its feature's index in the view's detection.
   */
  feature: number[];
  /**
   * The record's index in the export's `per_feature_residuals.target`
   * (what `residual_map`'s `outliers` name).
   */
  index: number[];
  /**
   * The detected pixel.
   */
  observed_px: [number, number][];
  /**
   * The model's projection of the target point; `null` where it
   * diverged.
   */
  projected_px: ([number, number] | null)[];
  /**
   * `observed − projected`, pixels; `null` where the projection
   * diverged.
   */
  residual_px: ([number, number] | null)[];
  /**
   * The target point, metres, as the calibration used it.
   */
  target_xyz_m: [number, number, number][];
  /**
   * Its view.
   */
  view: number[];
}
/**
 * Camera `camera`'s per-feature residual records (of one `view`, when
 * given), one column per field, in the export's order: each record's
 * index in the export, view, feature, target point, observed and
 * projected pixel and `observed − projected`. The target point is the one
 * the calibration used: an exclusion names a feature by its detection's
 * `world_xyz` (`detection_detail`), which a rig of plain chessboards may
 * have relabelled.
 */
export interface ResidualRecordsArgs {
  camera: number;
  run: RunRef;
  view?: number | null;
}
/**
 * The reprojection statistics of a run's per-feature records: per camera,
 * per view (cameras pooled) and per (camera, view), each ascending.
 */
export interface ResidualStats {
  cameras: CameraStats[];
  cells: CellStats[];
  views: ViewStats[];
}
/**
 * One view's statistics, over every camera that saw it.
 */
export interface ViewStats {
  /**
   * Mean, RMS and largest error length `|observed − projected|`, pixels,
   * over the records with a projection (all zero when there is none).
   */
  stats: ReprojectionStats;
  /**
   * Records without a projection (it diverged), not in `stats`.
   */
  unprojected: number;
  view: number;
}
/**
 * The run's reprojection statistics from its per-feature residuals (the
 * library's mean, RMS, largest error and count of `|observed −
 * projected|`, px), per camera, per view over every camera, and per
 * camera and view, with the records whose projection diverged.
 */
export interface ResidualStatsArgs {
  run: RunRef;
}
/**
 * The configuration of the workflow `topology` that `patch` makes from its
 * defaults: tables merge key by key, anything else replaces (the library's
 * rule, as `vcal run --config` applies it), then checked. A field the
 * workflow does not have, or an invalid value, is a `config` error.
 */
export interface ResolveConfigArgs {
  patch?: ConfigPatch;
  topology: ProblemKind;
}
/**
 * Export format for rig extrinsics calibration.
 */
export interface RigExtrinsicsExport {
  /**
   * Each camera's blur shift, one per camera, when the config models
   * one: a feature of blur width `σ` is predicted at its projection plus
   * `σ·(u, v)` px. Their standard deviations are `cam<i>.blur_shift.u`
   * and `cam<i>.blur_shift.v` in `uncertainty` (listed as fixed when the
   * bundle adjustment held them); the residuals and errors are against
   * the shifted prediction. Absent without a blur shift.
   */
  blur_shifts?: BlurShift[] | null;
  /**
   * Per-camera extrinsics: `cam_se3_rig` (T_C_R).
   * Transform from rig frame to camera frame.
   */
  cam_se3_rig: Iso3Schema[];
  /**
   * Per-camera calibrated parameters, each in its camera's model.
   */
  cameras: CameraParams[];
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * Export-type discriminator — always [`ProblemKind::RigExtrinsics`].
   */
  kind: ProblemKind;
  /**
   * Mean reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera reprojection errors (pixels).
   */
  per_cam_reproj_errors: number[];
  /**
   * Per-view rig poses: `rig_se3_target` (T_R_T).
   */
  rig_se3_target: Iso3Schema[];
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The transparent cover over the target the calibration modelled, its
   * thickness stated or estimated (the standard deviation of an estimated
   * thickness is `target.cover_thickness` in `uncertainty`); absent
   * without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the calibrated parameters: `fx ± σ`, correlations, and
   * the noise level the residuals imply.
   */
  uncertainty?: Uncertainty;
}
/**
 * Export format for rig hand-eye calibration.
 */
export interface RigHandeyeExport {
  /**
   * Each camera's blur shift, one per camera, when the config models
   * one: a feature of blur width `σ` is predicted at its projection plus
   * `σ·(u, v)` px. Their standard deviations are `cam<i>.blur_shift.u`
   * and `cam<i>.blur_shift.v` in `uncertainty` (listed as fixed when the
   * bundle adjustment held them); the residuals and errors are against
   * the shifted prediction. Absent without a blur shift.
   */
  blur_shifts?: BlurShift[] | null;
  /**
   * Per-camera extrinsics: `cam_se3_rig` (T_C_R).
   * Transform from rig frame to camera frame.
   */
  cam_se3_rig: Iso3Schema[];
  /**
   * Per-camera calibrated parameters, each in its camera's model.
   */
  cameras: CameraParams[];
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * The hand-eye and the target reference pose of the calibration's mode.
   */
  handeye: HandeyeSolution;
  /**
   * Export-type discriminator — always [`ProblemKind::RigHandeye`].
   */
  kind: ProblemKind;
  /**
   * Where a laser line on the cover scatters, as the config's cover
   * declares it (`target.cover.laser_scatter`). This calibration does not
   * use it; a laser fit against it as an upstream does
   * ([`to_upstream_calibration`](Self::to_upstream_calibration)). Absent
   * when not declared.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Mean reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera reprojection errors (pixels).
   */
  per_cam_reproj_errors: number[];
  /**
   * Per-view rig poses: `rig_se3_target` (T_R_T), derived from the
   * hand-eye chain (`handeye_observer_se3_target`) so downstream
   * viewers (3D scene, epipolar overlay) can read board poses
   * without re-implementing the chain. One entry per input view.
   * `#[serde(default)]` lets exports without this field load;
   * they decode with an empty Vec.
   */
  rig_se3_target?: Iso3Schema[];
  /**
   * The per-view robot-pose corrections and the pose error they were
   * weighed with: the configured `robot_poses` prior, or its estimate with
   * `estimate_sigma`. Only present if robot refinement was enabled.
   */
  robot_refinement?: RobotRefinement | null;
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The transparent cover over the target the calibration modelled, its
   * thickness stated or estimated (the standard deviation of an estimated
   * thickness is `target.cover_thickness` in `uncertainty`); absent
   * without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the calibrated parameters: `fx ± σ`, correlations, and
   * the noise level the residuals imply.
   */
  uncertainty?: Uncertainty;
}
/**
 * The robot-pose correction a hand-eye solve estimated with
 * `refine_robot_poses`.
 *
 * Absent from a result when the robot poses were taken as exact.
 */
export interface RobotRefinement {
  /**
   * Each view's corrected robot pose `base_se3_gripper · exp(δ)` (T_B_G),
   * in view order: the measured gripper pose with its correction
   * applied, the pose the solved hand-eye chain goes through. Every
   * hand-eye solve that refines robot poses fills it. Absent from
   * results written before it existed and from a value built with
   * `RobotRefinement::new`; `apply_robot_delta` computes it from a
   * measured pose and its delta.
   */
  corrected_base_se3_gripper?: Iso3Schema[] | null;
  /**
   * Per-view robot-pose corrections, one se(3) tangent
   * `[rx, ry, rz, tx, ty, tz]` per view, in the gripper frame: the view's
   * corrected pose is `base_se3_gripper · exp(δ)`.
   */
  deltas: [number, number, number, number, number, number][];
  /**
   * The robot's pose error the corrections were weighed with: the
   * configured one, or the estimate when it was estimated.
   */
  sigma: RobotPoseSigma;
  /**
   * The parts of an estimated `sigma` that are upper bounds rather than
   * estimates: the corrections could not separate the robot's error
   * there from corner noise correlated within views, so that part of
   * `sigma` counts some of the corner noise as the robot's. Reported only
   * when the estimate leaves view-correlated corner noise out
   * (`discount_view_scatter`); `None` when every estimated part was
   * resolved, without that option, and when `sigma` was configured.
   */
  unresolved?: RobotSigmaParts | null;
}
/**
 * A robot's pose error: the standard deviations of the tool's orientation
 * error about each gripper axis and of its position error along each.
 */
export interface RobotPoseSigma {
  /**
   * Orientation error, radians.
   */
  rot_sigma: number;
  /**
   * Position error, metres.
   */
  trans_sigma: number;
}
/**
 * Export format for joint rig hand-eye laserline calibration.
 */
export interface RigHandeyeLaserlineExport {
  /**
   * Per-camera extrinsics `cam_se3_rig` (T_C_R).
   */
  cam_se3_rig: Iso3Schema[];
  /**
   * Per-camera parameters, each in its camera's model.
   */
  cameras: CameraParams[];
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * The hand-eye and the target reference pose of the calibration's mode.
   */
  handeye: HandeyeSolution;
  /**
   * Export-type discriminator — always [`ProblemKind::RigHandeyeLaserline`].
   */
  kind: ProblemKind;
  /**
   * The apex of each camera's laser fan in that camera's frame, metres,
   * as the configuration stated them (`laserline.laser_apexes_cam`), in
   * camera order: a measurement on the calibration's own covered target
   * needs them ([`laser_snap`](crate::analysis::laser_snap)). Absent when the
   * configuration stated none, and in exports of earlier versions.
   */
  laser_apexes_cam?: [number, number, number][];
  /**
   * Per-camera laser planes in camera frame.
   */
  laser_planes_cam: LaserPlane[];
  /**
   * Per-camera laser planes in rig frame.
   */
  laser_planes_rig: LaserPlane[];
  /**
   * Where the laser lines were taken to scatter on the cover
   * ([`LaserScatter`]); present with a cover.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Mean target reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera target reprojection errors (pixels).
   */
  per_cam_reproj_errors: number[];
  /**
   * Joint per-camera stats.
   */
  per_cam_stats: RigHandeyeLaserlinePerCamStats[];
  /**
   * Per-view target poses `rig_se3_target` (T_R_T).
   */
  rig_se3_target: Iso3Schema[];
  /**
   * The per-view robot-pose corrections and the pose error they were
   * weighed with: the configured `robot_poses` prior, or its estimate with
   * `estimate_sigma`. Only present if robot refinement was enabled.
   */
  robot_refinement?: RobotRefinement | null;
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The transparent cover over the target the calibration modelled, its
   * thickness as the joint stage left it (estimated when the config says
   * so; its standard deviation is `target.cover_thickness` in
   * `uncertainty`): the corners are seen through it and the laser planes
   * were fitted to the lines on it, where `laser_scatter` says. Absent
   * without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the jointly refined parameters, labelled as the export
   * fields (`cam1.fx`, `cam1.cam_se3_rig.tx`, `gripper_se3_rig.rz`), with
   * each camera's laser plane in its camera frame (`cam1.plane.nx`).
   */
  uncertainty?: Uncertainty;
}
/**
 * Per-camera statistics for [`RigHandeyeLaserlineEstimate`].
 */
export interface RigHandeyeLaserlinePerCamStats {
  /**
   * Number of laser pixel residuals evaluated for this camera.
   */
  laser_count: number;
  /**
   * Laser point-to-plane histogram with buckets
   * `[<=0.1mm, <=1mm, <=10mm, <=100mm, >100mm]`.
   *
   * @minItems 5
   * @maxItems 5
   */
  laser_histogram_m: [number, number, number, number, number];
  /**
   * Maximum absolute laser point-to-plane distance (meters).
   */
  max_laser_error_m: number;
  /**
   * Maximum absolute laser line-distance in undistorted pixel space (pixels).
   */
  max_laser_error_px: number;
  /**
   * Maximum target-corner reprojection error (pixels).
   */
  max_reproj_error: number;
  /**
   * Mean laser point-to-plane distance (meters).
   */
  mean_laser_error_m: number;
  /**
   * Mean laser line-distance in undistorted pixel space (pixels).
   */
  mean_laser_error_px: number;
  /**
   * Mean target-corner reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Number of target corner residuals evaluated for this camera.
   */
  reproj_count: number;
  /**
   * Reprojection error histogram with buckets `[<=1, <=2, <=5, <=10, >10]` pixels.
   *
   * @minItems 5
   * @maxItems 5
   */
  reproj_histogram: [number, number, number, number, number];
}
/**
 * Export format for rig laserline calibration.
 */
export interface RigLaserlineDeviceExport {
  /**
   * Frozen upstream per-camera extrinsics `T_C_R`.
   */
  cam_se3_rig?: Iso3Schema[];
  /**
   * Frozen upstream cameras, echoed so the export is self-contained for
   * downstream viewers (3D rig scene, epipolar) — same field name as
   * `RigHandeyeExport`. Empty when absent in the JSON (`serde(default)`).
   */
  cameras?: CameraParams[];
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * Export-type discriminator — always [`ProblemKind::RigLaserlineDevice`].
   */
  kind: ProblemKind;
  /**
   * The apex of each camera's laser fan in that camera's frame, metres,
   * as the configuration stated them (`laser_apexes_cam`), in camera
   * order: a measurement on the calibration's own covered target needs
   * them ([`laser_snap`](crate::analysis::laser_snap)). Absent when the
   * configuration stated none, and in exports of earlier versions.
   */
  laser_apexes_cam?: [number, number, number][];
  /**
   * Per-camera laser planes in their own camera frames.
   */
  laser_planes_cam: LaserPlane[];
  /**
   * Per-camera laser planes in rig frame.
   */
  laser_planes_rig: LaserPlane[];
  /**
   * The laser residual the planes were fitted with, which sets the unit
   * of each `per_cam_stats[i].mean_laser_error`: metres for
   * `point_to_plane`, pixels for `line_dist_normalized`. Absent in exports
   * written before this field existed.
   */
  laser_residual_type?: LaserlineResidualType | null;
  /**
   * Where the laser lines were taken to scatter on the cover
   * ([`LaserScatter`]); present with a cover.
   */
  laser_scatter?: LaserScatter | null;
  /**
   * Mean target reprojection error (pixels) against the frozen
   * upstream. Diagnostic echo — this problem type does not optimize
   * reprojection.
   */
  mean_reproj_error?: number;
  /**
   * Per-camera mean target reprojection errors (pixels) against the frozen
   * upstream, in camera order, over every target view of the camera
   * (`per_cam_stats[i].mean_reproj_error` averages only the views that also
   * have laser pixels); `0.0` for a camera with no projected feature, and
   * empty in exports serialized before this field existed.
   */
  per_cam_reproj_errors?: number[];
  /**
   * Per-camera stats (reprojection + laser residuals).
   */
  per_cam_stats: LaserlineStats[];
  /**
   * Frozen upstream per-view rig poses `T_R_T`.
   */
  rig_se3_target?: Iso3Schema[];
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The upstream calibration's cover over the target: the planes were
   * fitted to the lines on it, where `laser_scatter` says. Absent
   * without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the laser planes in their camera frames
   * (`cam1.plane.nx … cam1.plane.d`). When the upstream calibration
   * carries its covariance, the planes' carries its share, and the
   * cameras' parameters and extrinsics are listed with it, correlated
   * with the planes: a laser point's σ then has the whole calibration in
   * it. The views' target poses enter the planes' share but are not
   * listed. Without one, the covariance is conditional on the upstream
   * calibration (its parameters are among `fixed`) and the planes of
   * different cameras are uncorrelated. Each camera's plane is solved on
   * its own, so each camera has its own noise levels.
   */
  uncertainty?: Uncertainty;
}
/**
 * One root folder.
 */
export interface RootFolder {
  /**
   * Its canonical path.
   */
  path: string;
  /**
   * The Quick Start samples' folder: always a root, never removed.
   */
  samples: boolean;
}
/**
 * Runs side by side against the first, the reference: what
 * [`compare_runs`] returns.
 */
export interface RunComparison {
  /**
   * Each run after the first against the reference, in run order.
   */
  differences: RunDifference[];
  /**
   * What each run says of itself, in the given order; the first is the
   * reference.
   */
  runs: RunEvidence[];
}
/**
 * One run against the reference.
 */
export interface RunDifference {
  /**
   * Each camera both runs have, in the reference's camera order.
   */
  cameras: CameraDifference[];
  /**
   * Where the two configurations differ; `None` when either run's
   * configuration was not given.
   */
  config_changes?: ConfigChange[] | null;
  /**
   * What the two runs' observations share, by image content and
   * feature: the evidence of the relation. `None` unless both runs
   * recorded the content of the images they used (project runs).
   */
  data?: DataOverlap | null;
  /**
   * The exclusions one run made and the other did not. `None` unless
   * both are runs a project calibrated.
   */
  exclusion_changes?: ExclusionChanges | null;
  /**
   * The hand-eye, expressed for the reference run's reference camera;
   * `None` unless both runs calibrated one in the same mode.
   */
  handeye?: PoseDifference | null;
  /**
   * Each camera's laser plane, for the cameras both runs have one for.
   */
  laser_planes: PlaneDifference[];
  /**
   * The cameras, by id, whose camera models differ between the runs.
   */
  model_changes: string[];
  /**
   * How its observations relate to the reference's: the stated relation,
   * or [`DataRelation::Overlapping`] when the runs contradict it.
   */
  relation: DataRelation;
  /**
   * The stated relation the runs contradict, and why; `None` when the
   * stated relation was used.
   */
  relation_refused?: RelationRefusal | null;
  /**
   * Each camera's pose relative to the reference run's reference camera,
   * for the cameras both runs have (a rig).
   */
  rig: PoseDifference[];
  /**
   * The run's position in the comparison (1 for the first run after the
   * reference).
   */
  run: number;
  /**
   * The cameras of the run the reference does not have, and the
   * reference's cameras it does not have, by id.
   */
  unmatched_cameras: string[];
}
/**
 * One run's own evidence: its quality verdict, its covariance and the fit
 * of each camera.
 */
export interface RunEvidence {
  /**
   * Each camera, in the run's camera order.
   */
  cameras: CameraEvidence[];
  /**
   * Whether it has a covariance.
   */
  covariance: CovarianceStatus;
  /**
   * The workflow that produced it.
   */
  kind: ProblemKind;
  /**
   * The run's name.
   */
  name: string;
  /**
   * The camera whose frame is the rig frame (its pose in the rig is the
   * identity), by id; for one camera, that camera.
   */
  reference_camera?: string | null;
  /**
   * Its quality verdict, judged by the options' thresholds.
   */
  verdict: Verdict;
}
/**
 * A run's export.
 */
export interface RunExport {
  /**
   * The export JSON; the frontend narrows it by its `kind`.
   */
  export: unknown;
  /**
   * The folder the image manifest's frame paths resolve against
   * (absolute, `/`-separated): the project's data folder for a run it
   * calibrated, else the manifest's root as the run folder states it.
   * `null` without an image manifest.
   */
  image_root?: string | null;
}
/**
 * A run's export, with the folder its image manifest's frames resolve
 * against.
 */
export interface RunExportArgs {
  run: RunRef;
}
/**
 * A run's listing entry: its state (with the record of a run this library
 * wrote) and its notes.
 */
export interface RunInfoArgs {
  run: RunRef;
}
/**
 * A run's quality report; `not found` (`io`) for an imported export whose
 * quality could not be assessed.
 */
export interface RunQualityArgs {
  run: RunRef;
}
/**
 * One Quick Start sample.
 */
export interface SampleInfo {
  /**
   * How many cameras it has.
   */
  cameras: number;
  /**
   * What it holds: the workflow, the views, the target.
   */
  description: string;
  /**
   * The id `fetch_sample` takes.
   */
  id: string;
  /**
   * Whether it has laser images.
   */
  laser: boolean;
  /**
   * Its licence (SPDX; `NOASSERTION` when the publisher states none).
   */
  licence: string;
  /**
   * Whether it comes with robot poses.
   */
  robot: boolean;
  /**
   * The target its views show: a card draws it before the images are
   * downloaded.
   */
  target: TargetSpec;
  /**
   * A short name for a person; the id when the catalogue gives none.
   */
  title: string;
  /**
   * Its workflow.
   */
  topology: ProblemKind;
}
/**
 * A Quick Start sample, ready to open.
 */
export interface SampleProject {
  /**
   * The sample's project folder.
   */
  dir: string;
}
/**
 * Replace the project's definition with `spec` and write it, in its
 * format (a version 1 project becomes version 2). `revision` is the one
 * `open_project` answered: when the file changed on disk since, nothing is
 * written and the answer is `changed_on_disk` (open it again and apply the
 * edit). Every path the spec names must lie inside a root. A changed
 * `seed` is checked as `set_project_seed` checks it.
 */
export interface SaveProjectArgs {
  dir: UserPath;
  revision: string;
  spec: ProjectSpec;
}
/**
 * Every project under the root folders, with its runs; a folder or
 * project that cannot be read is listed as a failure, never an error.
 */
export interface ScanLibraryArgs {}
/**
 * The seed `from` makes, without writing anything: its values, each
 * value's spread across the runs of an aggregate, and what the aggregate
 * left out. A run's seed carries its cameras, the mounts of a rig of
 * several cameras, its laser planes and its hand-eye; never anything of
 * the capture (target poses, robot-pose corrections, residuals) nor the
 * uncertainty. `seed` when a run makes no seed (a run without a record, a
 * record without its image sizes) or the runs do not aggregate (other
 * cameras, image sizes, models or hand-eye modes); `invalid` (on
 * `devices[i]`) for a device with no representative run.
 */
export interface SeedPreviewArgs {
  from: SeedFrom;
}
/**
 * One numbered event.
 */
export interface ServerEvent {
  body: EventBody;
  /**
   * Process-wide, increasing; a subscriber resumes after the last one it
   * saw.
   */
  seq: number;
}
/**
 * This back end.
 */
export interface ServerInfo {
  /**
   * The root folders: the only ones it reads and writes, where the folder
   * browser starts.
   */
  roots: RootFolder[];
  /**
   * Whether `add_root` and `remove_root` change them (the desktop); a
   * server's are fixed when it starts.
   */
  roots_editable: boolean;
  /**
   * The Quick Start samples `fetch_sample` makes into projects: the
   * library's sample catalogue, empty when this back end was built
   * without them.
   */
  samples: SampleInfo[];
  /**
   * The shell: `desktop` or `server`.
   */
  shell: string;
  /**
   * The app's version.
   */
  version: string;
}
/**
 * What this back end is and what it serves. The frontend branches on
 * these values, never on which transport carries them.
 */
export interface ServerInfoArgs {}
/**
 * Set the project's `[seed]` (a run's folder, a device specification or
 * a seed file, relative to the project folder unless absolute), or clear
 * it with `null`, and save the project as `save_project` does (`revision`
 * as `open_project` answered it, else `changed_on_disk`). The seed's path
 * must lie inside a root. The library's pre-flight check runs on the
 * edited project before anything is written: a seed that cannot be made
 * or does not fit the dataset's cameras and the configuration's camera
 * model is refused with the library's error (`seed`, on the field
 * `seed`). When the project fails that check for another reason (an open
 * manifest choice, a stale exclusion) but its dataset and configuration
 * resolve, the seed is still made, so one that cannot be is refused; its
 * fit is checked by the next run.
 */
export interface SetProjectSeedArgs {
  dir: UserPath;
  revision: string;
  seed?: SeedSource | null;
}
/**
 * Replace the notes (label, notes, star) of run `id`; empty notes remove
 * them. Answers the run as listed after.
 */
export interface SetRunNotesArgs {
  dir: UserPath;
  id: string;
  notes: RunNotes;
}
/**
 * Export format for single-camera hand-eye calibration.
 */
export interface SingleCamHandeyeExport {
  /**
   * Per-view target poses (`cam_se3_target`), each the hand-eye chain
   * through that view's robot pose (with its correction, when robot
   * poses were refined). Absent from exports written before the field
   * existed; they decode with an empty Vec.
   */
  cam_se3_target?: Iso3Schema[];
  /**
   * Calibrated camera, in the configured model.
   */
  camera: CameraParams;
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics?: ExportDiagnostics;
  /**
   * The hand-eye and the target pose of the calibration's mode.
   */
  handeye: SingleCamHandeyeSolution;
  /**
   * Export-type discriminator — always [`ProblemKind::SingleCamHandeye`].
   */
  kind: ProblemKind;
  /**
   * Mean reprojection error (pixels).
   */
  mean_reproj_error: number;
  /**
   * Per-camera reprojection errors (pixels). Single element for single-camera.
   */
  per_cam_reproj_errors: number[];
  /**
   * The per-view robot-pose corrections and the pose error they were
   * weighed with: the configured `handeye_optimize.robot_poses` prior, or its estimate with
   * `estimate_sigma`. Only present if robot refinement was enabled.
   */
  robot_refinement?: RobotRefinement | null;
  /**
   * Format version of this export, [`VersionedExport::SCHEMA_VERSION`].
   * Reading an export of another version is an error.
   */
  schema_version: number;
  /**
   * The transparent cover over the target the calibration modelled (its
   * stated thickness, held). Absent without a cover.
   */
  target_cover?: TargetCover | null;
  /**
   * Covariance of the calibrated parameters: `fx ± σ`, correlations, and
   * the noise level the residuals imply.
   */
  uncertainty?: Uncertainty;
}
/**
 * Another reading of a sniffed folder.
 */
export interface SniffAlternative {
  /**
   * The draft manifest of this reading.
   */
  spec: DatasetSpec;
  /**
   * What the reading is, in words: its cameras and views
   * (`"3 cameras (cam1, cam2, cam3), 8 views"`).
   */
  summary: string;
}
/**
 * Infer a draft dataset manifest from the folder `folder` (the same
 * inference as `vcal project init`): images grouped into cameras and laser
 * frames, a robot-pose file, a pairing, a guessed topology. What cannot be
 * determined is left at a placeholder and listed in `unresolved`; a run
 * refuses the manifest until each is set and cleared from its
 * `_unresolved`. A folder whose names read more than one way also answers
 * the other readings in `alternatives`, with `cameras` unresolved.
 */
export interface SniffFolderArgs {
  folder: UserPath;
}
/**
 * A sniffed folder.
 */
export interface SniffedFolder {
  /**
   * The other readings of the folder, most plausible first; empty when
   * its names read one way. Each is a summary and a complete draft;
   * choosing one replaces `spec` and settles `cameras`.
   */
  alternatives: SniffAlternative[];
  /**
   * The sniffer's notes: images left out, why a pairing is open, the
   * readings a pose file ruled out.
   */
  notes: string[];
  /**
   * The draft manifest, its relative paths against the folder.
   */
  spec: DatasetSpec;
  /**
   * The fields the sniffer could not determine, as dotted paths into the
   * manifest (`target`, `topology`, `pose_pairing`, …): the draft's
   * `_unresolved`.
   */
  unresolved: string[];
}
/**
 * Map raw (distorted) pixels of `camera` of the run into its undistorted
 * pixel frame; `null` where back-projection has no finite ray.
 */
export interface UndistortPointsArgs {
  camera: number;
  points_px: [number, number][];
  run: RunRef;
}
/**
 * The image at `path` rendered into `camera`'s undistorted pixel frame of
 * the run's export (a PNG), cropped to `roi` when given.
 */
export interface UndistortedImageQuery {
  camera: number;
  path: UserPath;
  roi?: PixelRect | null;
  run: RunRef;
}
