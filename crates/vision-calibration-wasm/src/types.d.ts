// The JSON of the bindings. Generated from the library's JSON Schemas by
// `bun run generate:wasm-types`; do not edit.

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
 * Serializable distortion model parameters.
 */
export type DistortionParams =
  | {
      type: "none";
    }
  | {
      /**
       * Maximum Newton iterations of `DistortionModel::undistort` (0 → 20).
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
       * Maximum Newton iterations of `DistortionModel::undistort` (0 → 20).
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
       * Maximum Newton iterations of `DistortionModel::undistort` (0 → 20).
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
       * Maximum Newton iterations of `DistortionModel::undistort` (0 → 20).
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
 * What a frame depicts, distinguishing target images from laser-on images.
 *
 * Laser problem types capture two images per `(view, camera)` slot: one of
 * the calibration target and one with the laser line on. Both can appear in
 * the same `ImageManifest`, discriminated by `FrameRef::kind`.
 *
 * Serialized in `snake_case`; absent in JSON means `FrameKind::Target`,
 * which keeps exports without laser frames byte-stable and forward-readable.
 */
export type FrameKind = "target" | "laser";
/**
 * Where a laser line projected on a covered target scatters, and so where
 * the laser workflows put its points.
 */
export type LaserScatter = "cover_top" | "pattern";
/**
 * Empty metadata marker for views that do not need extra metadata.
 */
export type NoMeta = null;
/**
 * A group of a result's shared parameters that is likely to scatter alike.
 * Its order is the order of the groups in
 * `ParameterCovariance::view_scatter_groups`.
 */
export type ParameterGroup =
  "camera" | "rig_extrinsics" | "hand_eye" | "laser_plane";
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
 * Which projection model a camera uses.
 */
export type ProjectionKind = "pinhole" | "equidistant";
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
 * A kind of residual, which sets its unit.
 */
export type ResidualKind =
  | "reprojection"
  | "laser_plane"
  | "laser_line"
  | {
      custom: string;
    };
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
export type ResidualNoise1 =
  | {
      sigma: number;
    }
  | {
      sigma0: number;
    };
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
 * Which sensor model a camera uses.
 */
export type SensorKind = "identity" | "scheimpflug";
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
      h: [
        [number, number, number],
        [number, number, number],
        [number, number, number],
      ];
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
 * Which engine linearizes the problem.
 *
 * Both run the same Levenberg–Marquardt loop over the same residual
 * kernels, fold a robust loss in by iterative reweighting (each residual
 * block scaled by `√ρ′`, as in Ceres) and reach the same minimizer; they
 * differ in how they evaluate the Jacobian and in how a step moves a pose.
 *
 * A WebAssembly build has `Factrs` only, and it is the
 * default there; asking for `TinySolver` in one is an
 * error, never a silent change of backend.
 */
export type SolverBackend = "tiny_solver" | "factrs";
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
 * The shift of a feature's observed centre per pixel of its blur width:
 * a feature of blur width `σ` px is observed `σ·(u, v)` px from the
 * projection of its target point.
 *
 * Dimensionless (pixels of shift per pixel of blur). Finite by
 * construction.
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
 * `TargetConfig::blur_shift`.
 *
 * In JSON / TOML: `{}`. It has no options yet.
 */
export interface BlurShiftConfig {}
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
 * (`CameraModelSpec::default_fix`); an empty list fixes nothing in that
 * slot. Names are checked against the model by `CameraFix::resolve`, before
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
 * `CameraParams`; `CameraParams::spec`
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
 * A single view containing 2D-3D point correspondences.
 *
 * This is the canonical observation type used across planar intrinsics,
 * rig extrinsics, hand-eye calibration, and other calibration problems.
 *
 * # Fields
 *
 * - `points_3d`: 3D points in world/target coordinates
 * - `points_2d`: Corresponding 2D pixel observations
 * - `cov_px`: optionally, the covariance of each image point
 *   (`PointCovariance`, px²)
 * - `blur`: optionally, the blur measured at each image point
 *   (`PointBlur`), `None` for a point without one
 *
 * Within one calibration input either every view carries covariances or
 * none does. The blur is a measurement carried with the points: any point
 * may have one or not; a calibration reads it only to model a
 * `BlurShift`, which needs it on every point.
 */
export interface CorrespondenceView {
  /**
   * The blur measured at each image point, one per point, `null` for a
   * point without one; absent or empty when no point has one.
   */
  blur?: (PointBlur | null)[];
  /**
   * The covariance of each image point, px², one per point; absent or
   * empty when not stated. Within one calibration input either every
   * view states them or none does.
   */
  cov_px?: PointCovariance[];
  /**
   * The matching image points `[u, v]`, pixels.
   */
  points_2d: [number, number][];
  /**
   * 3D points `[x, y, z]` in the target frame, metres.
   */
  points_3d: [number, number, number][];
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
  per_feature_residuals: PerFeatureResiduals;
}
/**
 * Aggregate residual histogram for a (set of) reprojection error samples.
 *
 * Buckets are fixed at `[<=1, <=2, <=5, <=10, >10]` pixels — see
 * `REPROJECTION_HISTOGRAM_EDGES_PX`.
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
 * Reference to a single image (or sub-image) for one `(view, camera)`.
 */
export interface FrameRef {
  /**
   * Camera index. `0` for single-camera problem types.
   */
  camera: number;
  /**
   * What the frame depicts. Absent in JSON means `FrameKind::Target`,
   * so target-only exports deserialize unchanged.
   */
  kind?: FrameKind;
  /**
   * Image path relative to the enclosing `ImageManifest::root`.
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
  group: ParameterGroup;
  /**
   * Labels of its parameters.
   */
  labels: string[];
  /**
   * How many times the variance of the group's parameters across views
   * exceeds what the residual noise predicts, as
   * `ParameterCovariance::view_scatter` measures it for all of them.
   * `None` when not significantly more (at 97.5 %).
   */
  total?: number | null;
}
/**
 * Image manifest carried alongside a calibration export.
 *
 * `root` is interpreted relative to the directory of the `export.json` that
 * embeds the manifest. Each `FrameRef::path` is interpreted relative to
 * `root`. Both layers of indirection make exports portable across machines
 * as long as the image directory is co-located with the export.
 *
 * The dataset runner fills the manifest before the export has a file: its
 * `root` is `.`, the dataset folder its manifest's paths resolve against,
 * and each frame's path is relative to that folder (absolute for an image
 * outside it). A writer that puts the export in another folder restates
 * the root with `rebased`.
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
 * A file by its name and its text.
 */
export interface InterchangeFile {
  /**
   * The file's name, without a folder.
   */
  file_name: string;
  /**
   * Its text.
   */
  text: string;
}
/**
 * A calibration written in another tool's format: the files, and what they
 * do not hold.
 */
export interface InterchangeFiles {
  /**
   * The files, in camera order.
   */
  files: InterchangeFile[];
  /**
   * What the calibration has and the format does not hold:
   * `<camera>.cam_se3_rig`, `<camera>.laser_plane`,
   * `<camera>.blur_shift`, `handeye`, `target_cover`, `uncertainty`. The
   * cameras in the files do not depend on any of it.
   */
  omitted: string[];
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
 * JSON Schema proxy for `Iso3` (`nalgebra::Isometry3<f64>`).
 *
 * `nalgebra` does not implement `schemars::JsonSchema`, so `*Export` and
 * parameter types that embed `Iso3` annotate the field with
 * `#[cfg_attr(feature = "schemars", schemars(with = "Iso3Schema"))]`
 * (or `Vec<Iso3Schema>` / `Option<Iso3Schema>`). This proxy mirrors the exact
 * serde wire format of `Isometry3`:
 * `{ "rotation": [qx, qy, qz, qw], "translation": [tx, ty, tz] }`.
 *
 * It exists only to describe that shape to `schemars`; it is never
 * constructed at runtime.
 */
export interface Iso3 {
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
  residual_m: number | null;
  /**
   * Distance (non-negative) from `observed_px` to the projected laser
   * line, in pixels: the magnitude of the line-distance residual the laser
   * solve minimizes, measured on the undistorted image plane and scaled by
   * `sqrt(fx·fy)`. For parallel laser and target planes the line is their
   * common vanishing line. `None` if the planes share no line with a
   * finite image (see the module documentation).
   */
  residual_px: number | null;
  /**
   * View index in the input dataset.
   */
  view: number;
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
 * Configuration for planar intrinsics calibration.
 *
 * Grouped by stage: the camera model with its fix lists in
 * `CameraConfig`, the linear initialization in `IntrinsicsInitConfig`,
 * the non-linear refinement in `PlanarOptimizeConfig`, and the solver
 * engine in `SolverConfig`.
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
  cam_se3_target: Iso3[];
  /**
   * The calibrated camera, in its model; `camera.sensor` states whether a
   * tilted sensor was calibrated.
   */
  camera: CameraParams;
  /**
   * Residuals and the image manifest: evidence for viewers and
   * debugging, not part of the result.
   */
  diagnostics: ExportDiagnostics;
  /**
   * Export-type discriminator — always `ProblemKind::PlanarIntrinsics`.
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
   * Format version of this export, `VersionedExport::SCHEMA_VERSION`.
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
  uncertainty: Uncertainty;
}
/**
 * A planar dataset consisting of multiple views.
 *
 * Each view observes a planar calibration target in pixel coordinates.
 */
export interface PlanarIntrinsicsInput {
  /**
   * Sequence of planar calibration views.
   */
  views: PlanarView[];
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
 * Single-camera observation view with attached metadata.
 */
export interface PlanarView {
  /**
   * Arbitrary metadata payload associated with the view.
   */
  meta: NoMeta;
  /**
   * 2D-3D correspondences observed in this view.
   */
  obs: CorrespondenceView;
}
/**
 * The blur measured at one observed image point: the Gaussian point-spread
 * function (PSF) that best explains the blurred image around it, and the
 * covariance of that estimate.
 *
 * `psf_px` is the PSF's covariance matrix `Σ = [[xx, xy],
 * [xy, yy]]`, px², stored as `[xx, xy, yy]` (the layout of
 * `PointCovariance`'s entries). Its principal axes are the directions of
 * least and most blur, and `sigma_px` `= √(tr Σ / 2)` is
 * that Gaussian's width. It equals the optical PSF's second-moment width
 * only for a Gaussian PSF: under defocus the detectors read it 5–37 % wide,
 * depending on the target kind and the blur, so compare widths measured on
 * one kind of target. `Σ` is the blur as the image shows it, **including the
 * pixel's area integration**: for a Gaussian optical PSF of covariance `Σ_o`
 * seen by square pixels, `Σ ≈ Σ_o + I/12`, so a model of the optics adds
 * `I/12` to its prediction before comparing it with `Σ`.
 *
 * `cov` is the 3×3 covariance of `(xx, xy, yy)`, px⁴. What it
 * covers is the detector's statement: chessboard and PuzzleBoard corners
 * report one that allows for residuals correlated between neighbouring
 * pixels, and a combination of `Σ` the print around the corner constrains
 * weakly shows as a large variance.
 *
 * Constructed only through `PointBlur::new` (or deserialization), which
 * checks that it is finite, that `Σ` is positive definite and that `cov` is
 * symmetric and positive semi-definite, so every quantity derived from the
 * PSF (its width, an axis) has a non-negative variance. A `cov` of zeros
 * states no precision.
 */
export interface PointBlur {
  /**
   * The covariance of `psf_px`, px⁴, row-major.
   *
   * @minItems 3
   * @maxItems 3
   */
  cov: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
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
 * The covariance of one observed image point, px²: the symmetric matrix
 * `[[xx, xy], [xy, yy]]`.
 *
 * It states the point's measurement noise. A calibration whose views carry
 * covariances weighs each reprojection residual by its inverse (it
 * *whitens* it): an uncertain point counts less, and an elongated one is
 * trusted more across its long axis than along it. A uniform weight `w` on
 * every point corresponds to the covariance `I / w`.
 *
 * Constructed only through `PointCovariance::new` (or deserialization),
 * which checks that it is finite and positive definite.
 */
export interface PointCovariance {
  /**
   * Variance along the image `u` axis, px².
   */
  xx: number;
  /**
   * Covariance of `u` and `v`, px².
   */
  xy: number;
  /**
   * Variance along the image `v` axis, px².
   */
  yy: number;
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
 * stage (cheap 1-DOF-per-view problem). This struct's own `Default` is
 * 50 — the plain value used by problems with no reason to deviate.
 */
export interface SolverConfig {
  /**
   * Engine that linearizes the problem for the Levenberg–Marquardt loop.
   * Both reach the same minimizer; see `SolverBackend`. Default
   * `tiny_solver`; `factrs` in a WebAssembly build, where `tiny_solver` is
   * a configuration error.
   */
  backend?: SolverBackend;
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
  error_px: number | null;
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
  projected_px: [number, number] | null;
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
