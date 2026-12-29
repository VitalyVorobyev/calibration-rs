/** Wire-typed fixtures of the "Calibrate lasers" dialog: the draft of a
 * two-camera rig whose second camera's laser images were not found, and the
 * library's pairing of a completed one. */
import type {
  DatasetSpec,
  LaserProjectDraft,
  ProjectViews,
} from "../../../api/generated/types";

export const LASERS_DRAFT: LaserProjectDraft = {
  dir: "/data/rig-lasers",
  data_root: "/data/rig/images",
  cameras: [
    { id: "cam0", target_frames: 20, laser_frames: 20 },
    { id: "cam1", target_frames: 20, laser_frames: 0 },
  ],
  spec: {
    version: 2,
    name: "rig lasers",
    config: {
      optimize: {
        laser_residual_type: "line_dist_normalized",
        estimate_bend: true,
        estimate_shape: true,
        laser_loss: { kind: "arctan", scale: 0.09 },
      },
    },
    dataset: {
      root: "../rig/images",
      manifest: {
        version: 1,
        topology: "rig_laserline_device",
        upstream_calibration: "../runs/run-001/export.json",
        target: { kind: "chessboard", rows: 6, cols: 8, square_size_m: 0.03 },
        laser: { target_margin_m: 0.003 },
        cameras: [
          {
            id: "cam0",
            images: { kind: "glob", pattern: "cam0/target_*.png" },
            laser_images: { kind: "glob", pattern: "cam0/laser_*.png" },
          },
          { id: "cam1", images: { kind: "glob", pattern: "cam1/target_*.png" } },
        ],
      } as unknown as DatasetSpec,
    },
  },
};

/** 20 views of which `paired[i]` have a laser frame of camera `i`, and a
 * frame without a view for each camera index in `unpaired`. */
export const laserViews = (paired: number[], unpaired: number[] = []): ProjectViews => ({
  cameras: paired.map((_, i) => `cam${i}`),
  messages: [],
  views: Array.from({ length: 20 }, (_, view) => ({
    token: String(view),
    images: paired.map((_, i) => `cam${i}/target_${view}.png`),
    laser_frames: paired.map((n, i) => (view < n ? `cam${i}/laser_${view}.png` : null)),
  })),
  laser_frames: {
    unpaired: unpaired.map((camera, i) => ({ camera, image: `extra_${i}.png` })),
  },
});
