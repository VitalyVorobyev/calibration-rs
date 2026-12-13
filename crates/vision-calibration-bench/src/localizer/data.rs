//! A dataset's detections under one localizer, in one shape for every
//! problem kind, and the views and corners every localizer found.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use vision_calibration_core::{CorrespondenceView, Iso3, RunControl};
use vision_calibration_dataset::{DatasetSpec, ProblemKind};
use vision_calibration_detect::DetectionCache;
use vision_calibration_pipeline::dataset_runner::{
    Detection as DetectionMode, build_planar_input, build_rig_extrinsics_input,
    build_rig_handeye_input, build_single_cam_handeye_input,
};

/// One view: each camera's observation and, for a robot dataset, the
/// gripper pose `base_se3_gripper`.
#[derive(Debug, Clone)]
pub struct StudyView {
    /// The view's identity, the same for every localizer (see
    /// [`assign_keys`]); `usize::MAX` until assigned.
    pub key: usize,
    /// Per camera, its observation (`None` where it has none).
    pub cameras: Vec<Option<CorrespondenceView>>,
    /// The robot's `base_se3_gripper` at this view.
    pub robot: Option<Iso3>,
    /// Per camera, the source image.
    pub paths: Vec<Option<PathBuf>>,
}

/// A dataset after detection under one localizer.
#[derive(Debug, Clone)]
pub struct StudyData {
    /// The calibration problem.
    pub problem: ProblemKind,
    /// The number of cameras.
    pub num_cameras: usize,
    /// The kept views.
    pub views: Vec<StudyView>,
    /// Images (or paired views) the detector was given.
    pub total_views: usize,
    /// Wall-clock detection time, ms (cache reads included).
    pub detection_ms: u64,
}

impl StudyData {
    /// Detected corners, all cameras.
    pub fn feature_count(&self) -> usize {
        self.views
            .iter()
            .flat_map(|v| v.cameras.iter().flatten())
            .map(CorrespondenceView::len)
            .sum()
    }

    /// Camera observations (view × camera with corners).
    pub fn observation_count(&self) -> usize {
        self.views
            .iter()
            .map(|v| v.cameras.iter().flatten().count())
            .sum()
    }
}

/// Detect `spec` (its localizer already set) through `cache`.
pub fn detect(
    spec: &DatasetSpec,
    base_dir: &Path,
    problem: ProblemKind,
    cache: &dyn DetectionCache,
) -> Result<StudyData> {
    let control = RunControl::default();
    let mode = DetectionMode::Cached(cache);
    let start = Instant::now();
    let (num_cameras, views, total_views) = match problem {
        ProblemKind::PlanarIntrinsics => {
            let built = build_planar_input(spec, base_dir, mode, &control)?;
            let views = built
                .input
                .views
                .into_iter()
                .zip(built.view_paths)
                .map(|(v, p)| single_view(v.obs, None, p))
                .collect();
            (1, views, built.total_views)
        }
        ProblemKind::SingleCamHandeye => {
            let built = build_single_cam_handeye_input(spec, base_dir, mode, &control)?;
            let views = built
                .input
                .views
                .into_iter()
                .zip(built.view_paths)
                .map(|(v, p)| single_view(v.obs, Some(v.meta.base_se3_gripper), p))
                .collect();
            (1, views, built.total_views)
        }
        ProblemKind::RigExtrinsics => {
            let built = build_rig_extrinsics_input(spec, base_dir, mode, &control)?;
            let n = built.input.num_cameras;
            let views = built
                .input
                .views
                .into_iter()
                .zip(built.view_paths)
                .map(|(v, paths)| StudyView {
                    key: usize::MAX,
                    cameras: v.obs.cameras,
                    robot: None,
                    paths,
                })
                .collect();
            (n, views, built.total_views)
        }
        ProblemKind::RigHandeye => {
            let built = build_rig_handeye_input(spec, base_dir, mode, &control)?;
            let n = built.input.num_cameras;
            let views = built
                .input
                .views
                .into_iter()
                .zip(built.view_paths)
                .map(|(v, paths)| StudyView {
                    key: usize::MAX,
                    cameras: v.obs.cameras,
                    robot: Some(v.meta.base_se3_gripper),
                    paths,
                })
                .collect();
            (n, views, built.total_views)
        }
        other => anyhow::bail!("the localizer study does not cover {other:?}"),
    };
    Ok(StudyData {
        problem,
        num_cameras,
        views,
        total_views,
        detection_ms: crate::detect::ms(start.elapsed()),
    })
}

fn single_view(obs: CorrespondenceView, robot: Option<Iso3>, path: PathBuf) -> StudyView {
    StudyView {
        key: usize::MAX,
        cameras: vec![Some(obs)],
        robot,
        paths: vec![Some(path)],
    }
}

/// Give every view of every dataset its identity: views of different
/// localizers that share a camera image are the same view. Keys are
/// numbered in the order of each view's first image path, so they (and
/// the folds drawn from them) do not depend on which localizer found what.
pub fn assign_keys(datasets: &mut [StudyData]) {
    // Union-find over (camera, image path) nodes, joined within each view.
    let mut node_of: BTreeMap<(usize, PathBuf), usize> = BTreeMap::new();
    let mut parent: Vec<usize> = Vec::new();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut view_nodes: Vec<Vec<Vec<usize>>> = Vec::new();
    for data in datasets.iter() {
        let mut per_view = Vec::new();
        for view in &data.views {
            let mut nodes = Vec::new();
            for (c, path) in view.paths.iter().enumerate() {
                let Some(path) = path else { continue };
                let next = node_of.len();
                let id = *node_of.entry((c, path.clone())).or_insert_with(|| {
                    parent.push(next);
                    next
                });
                nodes.push(id);
            }
            for w in nodes.windows(2) {
                let (a, b) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                parent[a] = b;
            }
            per_view.push(nodes);
        }
        view_nodes.push(per_view);
    }
    // Number the roots by their smallest node (node_of is path-ordered).
    let mut first_name: BTreeMap<usize, (usize, PathBuf)> = BTreeMap::new();
    for ((c, path), &id) in &node_of {
        let root = find(&mut parent, id);
        first_name.entry(root).or_insert_with(|| (*c, path.clone()));
    }
    let mut order: Vec<(&(usize, PathBuf), usize)> = first_name
        .iter()
        .map(|(root, name)| (name, *root))
        .collect();
    order.sort();
    let key_of_root: HashMap<usize, usize> = order
        .iter()
        .enumerate()
        .map(|(k, (_, root))| (*root, k))
        .collect();
    for (data, per_view) in datasets.iter_mut().zip(view_nodes) {
        for (view, nodes) in data.views.iter_mut().zip(per_view) {
            if let Some(&n) = nodes.first() {
                view.key = key_of_root[&find(&mut parent, n)];
            }
        }
    }
}

/// A target point's identity within a view: its target coordinates' bits.
pub type PointId = [u64; 3];

/// The identity of the `i`-th point of `obs`.
pub fn point_id(obs: &CorrespondenceView, i: usize) -> PointId {
    let p = obs.points_3d[i];
    [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
}

/// The views and corners every dataset found: a view is kept when every
/// dataset has it, a camera's observation when every dataset has it with
/// at least `min_points` common corners, and of those only the corners all
/// found. Each returned dataset keeps its own corner positions.
pub fn common(datasets: &[StudyData], min_points: usize) -> Result<Vec<StudyData>> {
    let first = datasets.first().context("no datasets")?;
    let n_cam = first.num_cameras;
    let mut keys: Option<BTreeSet<usize>> = None;
    for data in datasets {
        let these: BTreeSet<usize> = data.views.iter().map(|v| v.key).collect();
        keys = Some(match keys {
            None => these,
            Some(k) => k.intersection(&these).copied().collect(),
        });
    }
    let keys = keys.unwrap_or_default();
    let index: Vec<HashMap<usize, &StudyView>> = datasets
        .iter()
        .map(|d| d.views.iter().map(|v| (v.key, v)).collect())
        .collect();
    // Per (key, camera), the corners every dataset found.
    let mut keep: HashMap<(usize, usize), BTreeSet<PointId>> = HashMap::new();
    for &key in &keys {
        for c in 0..n_cam {
            let mut set: Option<BTreeSet<PointId>> = None;
            for views in &index {
                let ids: BTreeSet<PointId> = match &views[&key].cameras[c] {
                    Some(obs) => (0..obs.len()).map(|i| point_id(obs, i)).collect(),
                    None => BTreeSet::new(),
                };
                set = Some(match set {
                    None => ids,
                    Some(s) => s.intersection(&ids).copied().collect(),
                });
            }
            let set = set.unwrap_or_default();
            if set.len() >= min_points {
                keep.insert((key, c), set);
            }
        }
    }
    datasets
        .iter()
        .map(|data| {
            let mut views = Vec::new();
            for view in data.views.iter().filter(|v| keys.contains(&v.key)) {
                let mut cameras = Vec::with_capacity(n_cam);
                for (c, obs) in view.cameras.iter().enumerate() {
                    cameras.push(match (obs, keep.get(&(view.key, c))) {
                        (Some(obs), Some(ids)) => {
                            Some(subset(obs, |i| ids.contains(&point_id(obs, i)))?)
                        }
                        _ => None,
                    });
                }
                if cameras.iter().any(Option::is_some) {
                    views.push(StudyView {
                        cameras,
                        ..view.clone()
                    });
                }
            }
            Ok(StudyData {
                views,
                ..data.clone()
            })
        })
        .collect()
}

/// The points of `obs` that `keep` selects, with their covariances and
/// blur.
pub fn subset(
    obs: &CorrespondenceView,
    keep: impl Fn(usize) -> bool,
) -> Result<CorrespondenceView> {
    let idx: Vec<usize> = (0..obs.len()).filter(|&i| keep(i)).collect();
    let p3 = idx.iter().map(|&i| obs.points_3d[i]).collect();
    let p2 = idx.iter().map(|&i| obs.points_2d[i]).collect();
    let mut out = match obs.covariances() {
        Some(cov) => {
            CorrespondenceView::new_with_covariances(p3, p2, idx.iter().map(|&i| cov[i]).collect())?
        }
        None => CorrespondenceView::new(p3, p2)?,
    };
    if let Some(blur) = obs.blurs() {
        out = out.with_blur(idx.iter().map(|&i| blur[i]).collect())?;
    }
    Ok(out)
}
