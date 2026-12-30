//! Study of the view scatter per parameter group: does scaling each group's
//! covariance by its own scatter state honest covariances?
//!
//!   ratios <entry>...              the groups' ratios on the full sets
//!   split <entry> <splits>         disjoint random halves against each other
//!   mc <kind> <views> <trials>     synthetic truth, kind = clean | robot |
//!                                  robot_heavy | warp | field | target
//!
//! Lines are `quantity | mean z²/dim per scheme`; 1 is honest.

use anyhow::{Result, bail};
use nalgebra::{DMatrix, DVector, Point3, Translation3, UnitQuaternion, Vector3};
use rayon::prelude::*;
use serde_json::Value;
use vision_calibration::core::{CameraParams, CorrespondenceView, Iso3, Pt2, Pt3};
use vision_calibration::optim::RobustLoss;
use vision_calibration::session::CalibrationSession;
use vision_calibration::{rig_handeye, single_cam_handeye};
use vision_calibration_bench::solver::scenes::{
    CameraKind, OutlierSpec, Problem, Scale, Scene, SceneData, SceneSpec,
};
use vision_calibration_bench::suite::observations::{ObservationSet, ProblemInput};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

const GROUPS: [&str; 3] = ["camera", "rig", "handeye"];

fn group_of(label: &str) -> usize {
    if label.contains("cam_se3_rig.") {
        1
    } else if label.contains("_se3_") {
        2
    } else {
        0
    }
}

/// A calibration's shared parameters.
#[derive(Clone)]
struct Params {
    cameras: Vec<CameraParams>,
    cam_se3_rig: Vec<Iso3>,
    handeye: Option<(Iso3, Iso3)>,
}

fn exp(d: &[f64; 6]) -> Iso3 {
    Iso3::from_parts(
        Translation3::new(d[3], d[4], d[5]),
        UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2])),
    )
}

fn log(a: &Iso3, b: &Iso3) -> [f64; 6] {
    let r = a.rotation.inverse() * b.rotation;
    let w = r.scaled_axis();
    let t = a.rotation.inverse() * (b.translation.vector - a.translation.vector);
    [w.x, w.y, w.z, t.x, t.y, t.z]
}

const AXES: [&str; 6] = ["rx", "ry", "rz", "tx", "ty", "tz"];

impl Params {
    fn slot(label: &str) -> (usize, &str) {
        match label.strip_prefix("cam").and_then(|r| r.split_once('.')) {
            Some((i, rest)) if i.parse::<usize>().is_ok() => (i.parse().unwrap(), rest),
            _ => (0, label),
        }
    }
    fn scalar(&self, cam: usize, name: &str) -> f64 {
        let v = serde_json::to_value(&self.cameras[cam]).unwrap();
        v["intrinsics"][name]
            .as_f64()
            .or_else(|| v["distortion"][name].as_f64())
            .unwrap_or_else(|| panic!("no parameter {name}"))
    }
    /// `other ⊖ self` over the labels.
    fn minus(&self, other: &Params, labels: &[String]) -> DVector<f64> {
        DVector::from_iterator(
            labels.len(),
            labels.iter().map(|l| {
                let (cam, name) = Self::slot(l);
                match name.rsplit_once('.') {
                    None => other.scalar(cam, name) - self.scalar(cam, name),
                    Some((pose, axis)) => {
                        let k = AXES.iter().position(|a| *a == axis).unwrap();
                        let (a, b) = if pose == "cam_se3_rig" {
                            (self.cam_se3_rig[cam], other.cam_se3_rig[cam])
                        } else if pose.starts_with("gripper") {
                            (self.handeye.unwrap().0, other.handeye.unwrap().0)
                        } else {
                            (self.handeye.unwrap().1, other.handeye.unwrap().1)
                        };
                        log(&a, &b)[k]
                    }
                }
            }),
        )
    }
    /// `self ⊕ step` along one label.
    fn plus(&self, label: &str, step: f64) -> Params {
        let mut out = self.clone();
        let (cam, name) = Self::slot(label);
        match name.rsplit_once('.') {
            None => {
                let mut v = serde_json::to_value(&out.cameras[cam]).unwrap();
                let at = if v["intrinsics"].get(name).is_some() {
                    &mut v["intrinsics"][name]
                } else {
                    &mut v["distortion"][name]
                };
                *at = (at.as_f64().unwrap() + step).into();
                out.cameras[cam] = serde_json::from_value(v).unwrap();
            }
            Some((pose, axis)) => {
                let k = AXES.iter().position(|a| *a == axis).unwrap();
                let mut d = [0.0; 6];
                d[k] = step;
                let e = exp(&d);
                if pose == "cam_se3_rig" {
                    out.cam_se3_rig[cam] *= e;
                } else if pose.starts_with("gripper") {
                    out.handeye.as_mut().unwrap().0 *= e;
                } else {
                    out.handeye.as_mut().unwrap().1 *= e;
                }
            }
        }
        out
    }
}

/// One solve: its parameters, the covariance without view scatter and the
/// scatter ratios.
#[derive(Clone)]
struct Solve {
    p: Params,
    labels: Vec<String>,
    sigma: DMatrix<f64>,
    /// `(ratio, threshold, null sd, conditional)`; the last is the total.
    k: [Option<[f64; 8]>; 4],
}

fn iso(v: &Value) -> Iso3 {
    serde_json::from_value(v.clone()).unwrap()
}

fn parse(e: &Value) -> Option<Solve> {
    let u = &e["uncertainty"];
    if u["status"] != "available" {
        return None;
    }
    let labels: Vec<String> = serde_json::from_value(u["labels"].clone()).unwrap();
    let rows: Vec<Vec<f64>> = serde_json::from_value(u["covariance"].clone()).unwrap();
    let k = u["view_scatter"].as_f64().unwrap_or(1.0);
    let sigma = DMatrix::from_fn(rows.len(), rows.len(), |a, b| rows[a][b] / k);
    let mut ks = [None; 4];
    for g in u["proto"].as_array().into_iter().flatten() {
        let i = ["camera", "rig", "handeye", "all"]
            .iter()
            .position(|n| g["group"] == *n)?;
        ks[i] = Some(["ratio", "threshold", "null_sd", "conditional", "seq", "seq_threshold", "rev", "rev_threshold"].map(|f| g[f].as_f64().unwrap()));
    }
    let cameras: Vec<CameraParams> = match e.get("cameras") {
        Some(c) => serde_json::from_value(c.clone()).unwrap(),
        None => vec![serde_json::from_value(e["camera"].clone()).unwrap()],
    };
    let cam_se3_rig = match e.get("cam_se3_rig") {
        Some(v) => v.as_array().unwrap().iter().map(iso).collect(),
        None => vec![Iso3::identity(); cameras.len()],
    };
    let h = &e["handeye"];
    let handeye = h.is_object().then(|| {
        let x = h.get("gripper_se3_rig").or(h.get("gripper_se3_cam")).unwrap();
        (iso(x), iso(&h["base_se3_target"]))
    });
    Some(Solve {
        p: Params {
            cameras,
            cam_se3_rig,
            handeye,
        },
        labels,
        sigma,
        k: ks,
    })
}

/// How a solve's covariance is scaled.
#[derive(Clone, Copy)]
enum Scheme {
    None,
    /// The library's: one `k`, when significant.
    Single,
    /// `D Σ D`, each group's own `k_g` when that is significant.
    Grouped,
    /// `L D² Lᵀ`, `Σ = L Lᵀ` in the order camera, rig, hand-eye.
    Seq,
    /// The same in the order hand-eye, rig, camera.
    Rev,
    /// One `k`, taken from a reference solve (the full set).
    SingleRef,
    /// `D Σ D` with the reference's `k_g`.
    GroupedRef,
    SeqRef,
    RevRef,
}
const SCHEMES: [(&str, Scheme); 9] = [
    ("none", Scheme::None),
    ("single", Scheme::Single),
    ("group", Scheme::Grouped),
    ("seq", Scheme::Seq),
    ("rev", Scheme::Rev),
    ("single*", Scheme::SingleRef),
    ("group*", Scheme::GroupedRef),
    ("seq*", Scheme::SeqRef),
    ("rev*", Scheme::RevRef),
];

/// The groups' variance factors under a scheme.
fn factors(s: &Solve, reference: Option<&Solve>, scheme: Scheme) -> Option<[f64; 3]> {
    let sig = |k: Option<[f64; 8]>| k.map_or(1.0, |k| if k[0] > k[1] { k[0] } else { 1.0 });
    let seq = |k: Option<[f64; 8]>| k.map_or(1.0, |k| if k[4] > k[5] { k[4] } else { 1.0 });
    let rev = |k: Option<[f64; 8]>| k.map_or(1.0, |k| if k[6] > k[7] { k[6] } else { 1.0 });
    Some(match scheme {
        Scheme::None => [1.0; 3],
        Scheme::Single => [sig(s.k[3]); 3],
        Scheme::Grouped => [0, 1, 2].map(|g| sig(s.k[g])),
        Scheme::Seq => [0, 1, 2].map(|g| seq(s.k[g])),
        Scheme::Rev => [0, 1, 2].map(|g| rev(s.k[g])),
        Scheme::SingleRef => [sig(reference?.k[3]); 3],
        Scheme::GroupedRef => {
            let r = reference?;
            [0, 1, 2].map(|g| sig(r.k[g]))
        }
        Scheme::SeqRef => {
            let r = reference?;
            [0, 1, 2].map(|g| seq(r.k[g]))
        }
        Scheme::RevRef => {
            let r = reference?;
            [0, 1, 2].map(|g| rev(r.k[g]))
        }
    })
}

fn scaled(s: &Solve, f: [f64; 3], scheme: Scheme) -> DMatrix<f64> {
    let n = s.labels.len();
    let reversed = matches!(scheme, Scheme::Rev | Scheme::RevRef);
    if reversed || matches!(scheme, Scheme::Seq | Scheme::SeqRef) {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| {
            let g = group_of(&s.labels[i]);
            (if reversed { 2 - g } else { g }, i)
        });
        let m = DMatrix::from_fn(n, n, |a, b| s.sigma[(order[a], order[b])]);
        let mut l = m.cholesky().unwrap().l();
        for j in 0..n {
            l.column_mut(j).scale_mut(f[group_of(&s.labels[order[j]])].sqrt());
        }
        let m = &l * l.transpose();
        let mut out = DMatrix::zeros(n, n);
        for a in 0..n {
            for b in 0..n {
                out[(order[a], order[b])] = m[(a, b)];
            }
        }
        return out;
    }
    let d: Vec<f64> = s.labels.iter().map(|l| f[group_of(l)].sqrt()).collect();
    DMatrix::from_fn(d.len(), d.len(), |a, b| d[a] * d[b] * s.sigma[(a, b)])
}

/// A derived quantity: its values at every evaluation point, stacked.
type Quantity = (&'static str, usize, Box<dyn Fn(&Params) -> DVector<f64> + Sync + Send>);

/// The Jacobian of a quantity over the solve's labels.
fn jacobian(s: &Solve, q: &Quantity) -> DMatrix<f64> {
    let mut cols = Vec::new();
    for (i, l) in s.labels.iter().enumerate() {
        let h = 0.3 * s.sigma[(i, i)].sqrt();
        cols.push(((q.2)(&s.p.plus(l, h)) - (q.2)(&s.p.plus(l, -h))) / (2.0 * h));
    }
    DMatrix::from_columns(&cols)
}

/// `(name, mean z²/dim per scheme)` of the difference between `a` and `b`
/// (`b` exact when it has no covariance).
fn score(
    a: &Solve,
    b: &Solve,
    exact: bool,
    reference: Option<&Solve>,
    quantities: &[Quantity],
) -> Vec<(String, Vec<f64>)> {
    let covs: Vec<Option<(DMatrix<f64>, DMatrix<f64>)>> = SCHEMES
        .iter()
        .map(|&(_, sch)| {
            let fa = factors(a, reference, sch)?;
            let fb = factors(b, reference, sch)?;
            let cb = if exact {
                DMatrix::zeros(b.labels.len(), b.labels.len())
            } else {
                scaled(b, fb, sch)
            };
            Some((scaled(a, fa, sch), cb))
        })
        .collect();
    let d = a.p.minus(&b.p, &a.labels);
    let mut out = Vec::new();
    for (g, name) in GROUPS.iter().enumerate() {
        let at: Vec<usize> = (0..a.labels.len())
            .filter(|&i| group_of(&a.labels[i]) == g)
            .collect();
        if at.is_empty() {
            continue;
        }
        let dg = DVector::from_iterator(at.len(), at.iter().map(|&i| d[i]));
        let mut nees = Vec::new();
        let mut diag = Vec::new();
        for c in &covs {
            let Some((ca, cb)) = c else {
                nees.push(f64::NAN);
                diag.push(f64::NAN);
                continue;
            };
            let m = DMatrix::from_fn(at.len(), at.len(), |i, j| {
                ca[(at[i], at[j])] + cb[(at[i], at[j])]
            });
            let n = at.len() as f64;
            diag.push((0..at.len()).map(|i| dg[i] * dg[i] / m[(i, i)]).sum::<f64>() / n);
            nees.push(m.cholesky().map_or(f64::NAN, |c| dg.dot(&c.solve(&dg)) / n));
        }
        out.push((format!("{name} nees"), nees));
        out.push((format!("{name} diag"), diag));
    }
    // The whole vector.
    let n = d.len() as f64;
    out.push((
        "all nees".into(),
        covs.iter()
            .map(|c| {
                c.as_ref().map_or(f64::NAN, |(ca, cb)| {
                    (ca + cb).cholesky().map_or(f64::NAN, |c| d.dot(&c.solve(&d)) / n)
                })
            })
            .collect(),
    ));
    for q in quantities {
        let (va, vb) = ((q.2)(&a.p), (q.2)(&b.p));
        let (ja, jb) = (jacobian(a, q), (!exact).then(|| jacobian(b, q)));
        let points = va.len() / q.1;
        let row = covs
            .iter()
            .map(|c| {
                let Some((ca, cb)) = c else { return f64::NAN };
                let (mut sum, mut count) = (0.0, 0);
                for p in 0..points {
                    let e = (vb.rows(p * q.1, q.1) - va.rows(p * q.1, q.1)).into_owned();
                    let j = ja.rows(p * q.1, q.1);
                    let mut m = &j * ca * j.transpose();
                    if let Some(jb) = &jb {
                        let j = jb.rows(p * q.1, q.1);
                        m += &j * cb * j.transpose();
                    }
                    if let Some(c) = m.cholesky() {
                        sum += e.dot(&c.solve(&e)) / q.1 as f64;
                        count += 1;
                    }
                }
                sum / f64::from(count)
            })
            .collect();
        out.push((q.0.to_string(), row));
    }
    out
}

/// The evaluation points: each view's robot pose and, per camera that saw
/// the target, the board's centre and extreme corners.
struct Points {
    /// `(base_se3_gripper, camera, target point)`.
    at: Vec<(Iso3, usize, Pt3)>,
    /// `(camera, pixel)` of observed corners, thinned.
    pixels: Vec<(usize, Pt2)>,
}

fn extremes(v: &CorrespondenceView) -> Vec<Pt3> {
    let n = v.points_3d.len() as f64;
    let c = v.points_3d.iter().fold(Vector3::zeros(), |a, p| a + p.coords) / n;
    let far = |f: &dyn Fn(&Pt3) -> f64| {
        *v.points_3d.iter().max_by(|a, b| f(a).total_cmp(&f(b))).unwrap()
    };
    vec![
        Pt3::from(c),
        far(&|p| p.x + p.y),
        far(&|p| -p.x - p.y),
        far(&|p| p.x - p.y),
        far(&|p| p.y - p.x),
    ]
}

fn points(views: &[(Option<Iso3>, Vec<Option<CorrespondenceView>>)]) -> Points {
    let mut out = Points {
        at: Vec::new(),
        pixels: Vec::new(),
    };
    for (robot, cams) in views {
        for (c, v) in cams.iter().enumerate() {
            let Some(v) = v else { continue };
            for p in extremes(v) {
                if let Some(r) = robot {
                    out.at.push((*r, c, p));
                }
                let i = v.points_3d.iter().position(|q| *q == p);
                if let Some(i) = i {
                    out.pixels.push((c, v.points_2d[i]));
                }
            }
        }
    }
    out
}

fn stack(v: Vec<f64>) -> DVector<f64> {
    DVector::from_vec(v)
}

/// The derived quantities. `reference` fixes what a quantity is evaluated at
/// (rays, depths).
fn quantities(pts: &Points, reference: &Params) -> Vec<Quantity> {
    let mut out: Vec<Quantity> = Vec::new();
    let models: Vec<_> = reference.cameras.iter().map(|c| c.build().unwrap()).collect();
    // The camera alone: a fixed ray's pixel.
    let rays: Vec<(usize, Pt3)> = pts
        .pixels
        .iter()
        .step_by(3)
        .filter_map(|&(c, p)| {
            let r = models[c].backproject_pixel(&p).point_at_unit_depth()?;
            Some((c, Pt3::from(r)))
        })
        .collect();
    out.push((
        "pixel of a ray [camera]",
        2,
        Box::new({
            let rays = rays.clone();
            move |p: &Params| {
                let m: Vec<_> = p.cameras.iter().map(|c| c.build().unwrap()).collect();
                stack(
                    rays.iter()
                        .flat_map(|(c, r)| {
                            let q = m[*c].project_point_c(&r.coords).unwrap();
                            [q.x, q.y]
                        })
                        .collect(),
                )
            }
        }),
    ));
    if reference.cameras.len() > 1 {
        // Pixel transfer between cameras: camera + extrinsics.
        let depth = 1.0_f64.max(0.0);
        let z: f64 = if let Some((x, y)) = &reference.handeye {
            let (r, _, p) = &pts.at[0];
            ((r * x).inverse() * y * p).z
        } else {
            depth
        };
        let base = reference
            .cam_se3_rig
            .iter()
            .map(|t| t.translation.vector.norm())
            .fold(0.0, f64::max);
        let z = if reference.handeye.is_some() { z } else { 8.0 * base };
        let list: Vec<(usize, Pt2, usize)> = pts
            .pixels
            .iter()
            .step_by(3)
            .flat_map(|&(c, p)| (0..reference.cameras.len()).filter(move |&o| o != c).map(move |o| (c, p, o)))
            .filter(|(c, p, o)| {
                models[*c].backproject_pixel(p).point_at_unit_depth().is_some_and(|r| {
                    let x = reference.cam_se3_rig[*o]
                        * reference.cam_se3_rig[*c].inverse()
                        * Point3::from(r * z);
                    x.z > 0.1 * z && models[*o].project_point_c(&x.coords).is_some_and(|q| {
                        let k = &reference.cameras[*o].intrinsics;
                        q.x > 0.0 && q.x < 2.0 * k.cx && q.y > 0.0 && q.y < 2.0 * k.cy
                    })
                })
            })
            .collect();
        if !list.is_empty() {
            out.push((
                "pixel transfer [camera+rig]",
                2,
                Box::new(move |p: &Params| {
                    let m: Vec<_> = p.cameras.iter().map(|c| c.build().unwrap()).collect();
                    stack(
                        list.iter()
                            .flat_map(|(c, px, o)| {
                                let r = m[*c].backproject_pixel(px).point_at_unit_depth().unwrap();
                                let x = p.cam_se3_rig[*o]
                                    * p.cam_se3_rig[*c].inverse()
                                    * Point3::from(r * z);
                                let q = m[*o].project_point_c(&x.coords).unwrap();
                                [q.x, q.y]
                            })
                            .collect(),
                    )
                }),
            ));
        }
    }
    if reference.handeye.is_some() {
        let in_cam = |p: &Params, (r, c, x): &(Iso3, usize, Pt3)| {
            let (he, tg) = p.handeye.as_ref().unwrap();
            p.cam_se3_rig[*c] * (r * he).inverse() * tg * x
        };
        let at = pts.at.clone();
        out.push((
            "target in rig [handeye]",
            3,
            Box::new({
                let at = at.clone();
                move |p: &Params| {
                    let (he, tg) = p.handeye.as_ref().unwrap();
                    stack(
                        at.iter()
                            .flat_map(|(r, _, x)| {
                                let q = (r * he).inverse() * tg * x;
                                [q.x, q.y, q.z]
                            })
                            .collect(),
                    )
                }
            }),
        ));
        if reference.cameras.len() > 1 {
            out.push((
                "target in camera [he+rig]",
                3,
                Box::new({
                    let at: Vec<_> = at.iter().filter(|a| a.1 > 0).cloned().collect();
                    move |p: &Params| {
                        stack(at.iter().flat_map(|a| <[f64; 3]>::from(in_cam(p, a).coords)).collect())
                    }
                }),
            ));
        }
        out.push((
            "target pixel [all]",
            2,
            Box::new({
                let at = at.clone();
                move |p: &Params| {
                    let m: Vec<_> = p.cameras.iter().map(|c| c.build().unwrap()).collect();
                    stack(
                        at.iter()
                            .flat_map(|a| {
                                let q = m[a.1].project_point_c(&in_cam(p, a).coords).unwrap();
                                [q.x, q.y]
                            })
                            .collect(),
                    )
                }
            }),
        ));
        // A seen pixel at the target's depth, in the gripper frame.
        let seen: Vec<(usize, Pt2, f64)> = at
            .iter()
            .filter_map(|a| {
                let x = in_cam(reference, a);
                let q = models[a.1].project_point_c(&x.coords)?;
                Some((a.1, q, x.z))
            })
            .collect();
        out.push((
            "seen point in gripper [cam+rig+he]",
            3,
            Box::new(move |p: &Params| {
                let m: Vec<_> = p.cameras.iter().map(|c| c.build().unwrap()).collect();
                let he = p.handeye.as_ref().unwrap().0;
                stack(
                    seen.iter()
                        .flat_map(|(c, q, z)| {
                            let r = m[*c].backproject_pixel(q).point_at_unit_depth().unwrap();
                            let x = he * p.cam_se3_rig[*c].inverse() * Point3::from(r * *z);
                            [x.x, x.y, x.z]
                        })
                        .collect(),
                )
            }),
        ));
    }
    out
}

/// Prints pooled scores: the mean over the trials and, for each scheme, the
/// 5–95 % range of a trial's own value.
fn report(all: &[Vec<(String, Vec<f64>)>]) {
    print!("{:<36}", "mean z²/dim [5–95 % of a trial]");
    for (n, _) in SCHEMES {
        print!("{n:>22}");
    }
    println!();
    for i in 0..all[0].len() {
        print!("{:<36}", all[0][i].0);
        for s in 0..SCHEMES.len() {
            let mut v: Vec<f64> = all.iter().map(|t| t[i].1[s]).filter(|x| x.is_finite()).collect();
            if v.is_empty() {
                print!("{:>22}", "-");
                continue;
            }
            v.sort_by(f64::total_cmp);
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
            print!("{:>22}", format!("{mean:.2} [{:.2}–{:.2}]", q(0.05), q(0.95)));
        }
        println!();
    }
}

fn report_ks(solves: &[&Solve]) {
    for (i, name) in ["camera", "rig", "handeye", "all"].iter().enumerate() {
        let ks: Vec<[f64; 8]> = solves.iter().filter_map(|s| s.k[i]).collect();
        if ks.is_empty() {
            continue;
        }
        let n = ks.len() as f64;
        let mean = ks.iter().map(|k| k[0]).sum::<f64>() / n;
        let sd = (ks.iter().map(|k| (k[0] - mean).powi(2)).sum::<f64>() / n).sqrt();
        let sig = ks.iter().filter(|k| k[0] > k[1]).count() as f64 / n;
        println!(
            "k {name:<8} mean {mean:7.2} sd {sd:6.2}  null sd {:.2} threshold {:.2}  significant {:.1} %  conditional {:.2}  seq {:.2} ({:.1} %)  rev {:.2} ({:.1} %)",
            ks.iter().map(|k| k[2]).sum::<f64>() / n,
            ks.iter().map(|k| k[1]).sum::<f64>() / n,
            100.0 * sig,
            ks.iter().map(|k| k[3]).sum::<f64>() / n,
            ks.iter().map(|k| k[4]).sum::<f64>() / n,
            100.0 * ks.iter().filter(|k| k[4] > k[5]).count() as f64 / n,
            ks.iter().map(|k| k[6]).sum::<f64>() / n,
            100.0 * ks.iter().filter(|k| k[6] > k[7]).count() as f64 / n,
        );
    }
}

fn load(id: &str) -> Result<ObservationSet> {
    let path = format!(
        "{}/../../regression/observations/{id}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn overrides(id: &str) -> Option<Value> {
    id.contains("fisheye").then(|| {
        serde_json::json!({"camera": {"model": {"projection": "equidistant", "distortion": "kannala_brandt4"}}})
    })
}

fn subset(input: &ProblemInput, keep: &[bool]) -> ProblemInput {
    let mut out = input.clone();
    macro_rules! keep {
        ($v:expr) => {{
            let mut i = 0;
            $v.retain(|_| {
                i += 1;
                keep[i - 1]
            });
        }};
    }
    match &mut out {
        ProblemInput::PlanarIntrinsics(d) => keep!(d.views),
        ProblemInput::SingleCamHandeye(d) => keep!(d.views),
        ProblemInput::RigExtrinsics(d) => keep!(d.views),
        ProblemInput::RigHandeye(d) => keep!(d.views),
        _ => unimplemented!(),
    }
    out
}

fn views(input: &ProblemInput) -> Vec<(Option<Iso3>, Vec<Option<CorrespondenceView>>)> {
    match input {
        ProblemInput::PlanarIntrinsics(d) => {
            d.views.iter().map(|v| (None, vec![Some(v.obs.clone())])).collect()
        }
        ProblemInput::SingleCamHandeye(d) => d
            .views
            .iter()
            .map(|v| (Some(v.meta.base_se3_gripper), vec![Some(v.obs.clone())]))
            .collect(),
        ProblemInput::RigExtrinsics(d) => {
            d.views.iter().map(|v| (None, v.obs.cameras.clone())).collect()
        }
        ProblemInput::RigHandeye(d) => d
            .views
            .iter()
            .map(|v| (Some(v.meta.base_se3_gripper), v.obs.cameras.clone()))
            .collect(),
        _ => unimplemented!(),
    }
}

fn split(id: &str, splits: usize) -> Result<()> {
    let set = load(id)?;
    let over = overrides(id);
    let full = parse(&set.input.calibrate(over.as_ref(), None)?).unwrap();
    println!("== {id}: full set");
    report_ks(&[&full]);
    let v = views(&set.input);
    let q = quantities(&points(&v), &full.p);
    let mut rng = Rng(553);
    let masks: Vec<Vec<bool>> = (0..splits)
        .map(|s| {
            if s == 0 {
                return (0..v.len()).map(|i| i % 2 == 0).collect();
            }
            let mut order: Vec<usize> = (0..v.len()).collect();
            rng.shuffle(&mut order);
            let mut m = vec![false; v.len()];
            order[..v.len() / 2].iter().for_each(|&i| m[i] = true);
            m
        })
        .collect();
    let done: Vec<_> = masks
        .par_iter()
        .map(|m| {
            let not: Vec<bool> = m.iter().map(|b| !b).collect();
            let a = parse(&subset(&set.input, m).calibrate(over.as_ref(), None).ok()?)?;
            let b = parse(&subset(&set.input, &not).calibrate(over.as_ref(), None).ok()?)?;
            if a.labels != b.labels {
                return None;
            }
            let s = score(&a, &b, false, Some(&full), &q);
            Some((a, b, s))
        })
        .collect();
    let ok: Vec<_> = done.into_iter().flatten().collect();
    println!("-- halves: {} of {splits} splits solved", ok.len());
    report_ks(&ok.iter().flat_map(|(a, b, _)| [a, b]).collect::<Vec<_>>());
    report(&ok.into_iter().map(|o| o.2).collect::<Vec<_>>());
    Ok(())
}

/// Per-view errors added to a synthetic observation.
fn disturb(kind: &str, v: &mut CorrespondenceView, center: (f64, f64), half: f64, rng: &mut Rng) {
    match kind {
        "warp" => {
            // A view's own radial error: 0.5 px at the image's half width.
            let k = 0.5 * rng.normal() / half.powi(3);
            for p in &mut v.points_2d {
                let (dx, dy) = (p.x - center.0, p.y - center.1);
                let r2 = dx * dx + dy * dy;
                p.x += k * r2 * dx;
                p.y += k * r2 * dy;
            }
        }
        "field" => {
            // A smooth random field per view: quadratic and cubic terms.
            let c: Vec<f64> = (0..14).map(|_| 0.3 * rng.normal()).collect();
            for p in &mut v.points_2d {
                let (x, y) = ((p.x - center.0) / half, (p.y - center.1) / half);
                let b = [x * x, x * y, y * y, x * x * x, x * x * y, x * y * y, y * y * y];
                p.x += b.iter().zip(&c[..7]).map(|(b, c)| b * c).sum::<f64>();
                p.y += b.iter().zip(&c[7..]).map(|(b, c)| b * c).sum::<f64>();
            }
        }
        _ => {}
    }
}

fn mc(problem: &str, kind: &str, n_views: usize, trials: u64) -> Result<()> {
    let spec = SceneSpec {
        problem: if problem == "rig" {
            Problem::RigHandeye
        } else {
            Problem::SingleCamHandeye
        },
        camera: CameraKind::Pinhole,
        scale: if n_views <= 20 { Scale::Medium } else { Scale::Large },
        noise_px: 0.1,
        outliers: OutlierSpec::None,
        loss: RobustLoss::None,
    };
    let runs: Vec<_> = (0..trials)
        .into_par_iter()
        .map(|t| -> Option<(Solve, Vec<(String, Vec<f64>)>)> {
            let scene = Scene::build_with_noise_draw(&spec, 1 + t).ok()?;
            let mut rng = Rng(77_000 + t);
            let truth = Params {
                cameras: scene.truth.cameras.clone(),
                cam_se3_rig: if scene.truth.cam_se3_rig.is_empty() {
                    vec![Iso3::identity()]
                } else {
                    scene.truth.cam_se3_rig.clone()
                },
                handeye: scene.truth.handeye.zip(scene.truth.base_se3_target),
            };
            let robot = |rng: &mut Rng, pose: &mut Iso3| {
                let s = match kind {
                    "robot" => 1.0,
                    // One station in five is five times worse.
                    "robot_heavy" => {
                        if rng.uniform() < 0.2 {
                            5.0
                        } else {
                            1.0
                        }
                    }
                    _ => return,
                };
                let mut d = [0.0; 6];
                for (i, x) in d.iter_mut().enumerate() {
                    *x = s * rng.normal() * if i < 3 { 0.03_f64.to_radians() } else { 0.2e-3 };
                }
                *pose *= exp(&d);
            };
            let spoil = |v: &mut CorrespondenceView, cam: usize, rng: &mut Rng| {
                let k = &truth.cameras[cam].intrinsics;
                disturb(kind, v, (k.cx, k.cy), k.cx, rng);
            };
            let (export, v) = match scene.data {
                SceneData::RigHandeye { mut input, config } => {
                    input.views.truncate(n_views);
                    let v = views(&ProblemInput::RigHandeye(input.clone()));
                    for view in &mut input.views {
                        robot(&mut rng, &mut view.meta.base_se3_gripper);
                        for (c, o) in view.obs.cameras.iter_mut().enumerate() {
                            spoil(o.as_mut().unwrap(), c, &mut rng);
                        }
                    }
                    let mut s = CalibrationSession::<rig_handeye::RigHandeyeProblem>::new();
                    s.set_config(config).ok()?;
                    s.set_input(input).ok()?;
                    rig_handeye::run_calibration(&mut s).ok()?;
                    (serde_json::to_value(s.export().ok()?).unwrap(), v)
                }
                SceneData::SingleCamHandeye { mut input, config } => {
                    input.views.truncate(n_views);
                    let v = views(&ProblemInput::SingleCamHandeye(input.clone()));
                    for view in &mut input.views {
                        robot(&mut rng, &mut view.meta.base_se3_gripper);
                        spoil(&mut view.obs, 0, &mut rng);
                    }
                    let mut s = CalibrationSession::<single_cam_handeye::SingleCamHandeyeProblem>::new();
                    s.set_config(config).ok()?;
                    s.set_input(input).ok()?;
                    single_cam_handeye::run_calibration(&mut s).ok()?;
                    (serde_json::to_value(s.export().ok()?).unwrap(), v)
                }
                _ => unreachable!(),
            };
            let a = parse(&export)?;
            let b = Solve {
                p: truth.clone(),
                ..a.clone()
            };
            let q = quantities(&points(&v), &truth);
            let s = score(&a, &b, true, None, &q);
            Some((a, s))
        })
        .collect();
    let ok: Vec<_> = runs.into_iter().flatten().collect();
    println!("== mc {problem} {kind}, {n_views} views: {} of {trials} trials", ok.len());
    report_ks(&ok.iter().map(|o| &o.0).collect::<Vec<_>>());
    report(&ok.into_iter().map(|o| o.1).collect::<Vec<_>>());
    Ok(())
}

fn main() -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build_global()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["ratios", ids @ ..] => {
            for id in ids {
                let set = load(id)?;
                println!("== {id}: {} views", views(&set.input).len());
                report_ks(&[&parse(&set.input.calibrate(overrides(id).as_ref(), None)?).unwrap()]);
            }
        }
        ["split", id, n] => split(id, n.parse()?)?,
        ["mc", problem, kind, views, trials] => mc(problem, kind, views.parse()?, trials.parse()?)?,
        _ => bail!("see the module docs"),
    }
    Ok(())
}
