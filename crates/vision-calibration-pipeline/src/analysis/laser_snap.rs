//! Laser lines that cross check each other.
//!
//! In a rig of several cameras, each with a line laser of its own, the lines
//! of two lasers cross on the surface, and two camera-laser pairs measure
//! one point there. How far apart they put it is the error a user of the
//! rig sees. The residuals do not tell it: each laser's sheet is fitted to
//! its own camera's line.
//!
//! - [`laser_crossings`] takes the measured points of each line, on any
//!   surface, and gives the distance of every two lines that cross.
//! - [`laser_snap`] takes a calibration result and one of the views it was
//!   made from: it measures the target with the calibrated lasers, gives
//!   the height each laser reads against the target's pose, and the
//!   crossings.

use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    CameraModel, CameraParams, Iso3, LaserFeatureResidual, LaserPlane, Pt2, Pt3, TargetCover,
    cover_refract_to_pattern,
};
use vision_calibration_dataset::LaserScatter;

use crate::Error;
use crate::common::CalibratedCameras;

mod crossing;
pub use crossing::{CrossingOptions, LaserCrossing, LaserLine, LineShape, laser_crossings};

/// The step of the numerical derivative of a point's distance from its
/// laser's sheet by the target's height, metres. The distance is linear in
/// the height up to the refraction and the bend, so the derivative's error
/// is of relative order 10⁻⁵ and only slows the convergence.
const HEIGHT_STEP_M: f64 = 1e-6;

/// The Newton step below which a height has converged, metres.
const HEIGHT_CONVERGED_M: f64 = 1e-12;

/// Newton steps of a height; three or four suffice.
const MAX_HEIGHT_STEPS: usize = 20;

/// One laser line of a [`LaserSnap`] or a [`SnapCheck`](super::SnapCheck):
/// what one camera and its laser measure of the target.
///
/// `points`, `pixels`, `height_m` and `mirror_angle_deg` have one entry per
/// point, in the order of the laser pixels. A pixel whose ray does not reach
/// the target or the laser's sheet is left out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserSnapLine {
    /// The camera.
    pub camera: usize,
    /// The measured points in the rig frame, metres: where the pixel sees
    /// the surface the laser scatters on, moved by `height_m` along the
    /// target's normal.
    #[cfg_attr(feature = "schemars", schemars(with = "Vec<[f64; 3]>"))]
    pub points: Vec<Pt3>,
    /// The laser pixels.
    pub pixels: Vec<[f64; 2]>,
    /// The height the laser reads at each point against the target's pose,
    /// metres, positive toward the camera: how far the target, cover and all,
    /// would have to move along its normal for the pixel's light to lie on
    /// the laser's sheet. Zero for an exact calibration and an exact pixel.
    pub height_m: Vec<f64>,
    /// How near each point is seen to the laser's mirror reflection,
    /// degrees: the angle at the point between the direction to the camera
    /// and the laser ray reflected off the target. At 0 the camera looks
    /// into the reflection. `None` when the result does not state where
    /// the laser is (its apex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror_angle_deg: Option<Vec<f64>>,
}

/// One view of a calibration's target as its lasers measure it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserSnap {
    /// The view, by index in the calibration's input.
    pub view: usize,
    /// The laser line of each camera that has one in this view, in camera
    /// order.
    pub lines: Vec<LaserSnapLine>,
    /// The crossings of the lines ([`laser_crossings`]), each with its
    /// mirror angle when the result states where the lasers are.
    pub crossings: Vec<LaserCrossing>,
}

/// View `view` of the calibration `export` as its lasers measure it: the
/// points of every laser line with the height each reads against the
/// target's pose, and the distance of every two lines where they cross
/// ([`laser_crossings`], with `options`; the default suits a flat target).
///
/// The export is one of a rig with a laser per camera: a rig laserline
/// device or a joint rig hand-eye laserline result. It holds everything
/// needed; no image is read. On a covered target whose lines scatter on
/// the pattern, the camera's ray and the laser's are both refracted at the
/// cover, as in the calibration.
///
/// The views are the ones the lasers' sheets were fitted to, so the errors
/// are a little smaller than on a new view, which
/// [`check_snap`](super::check_snap) measures.
///
/// # Errors
///
/// [`Error::InvalidInput`] for an export of another workflow, a view it does
/// not have, a half width that is not finite and positive, or an export
/// that lacks what the measurement needs. An export of an earlier version
/// may: one whose lines scatter on the pattern under a cover and whose
/// sheets have no bend does not say where the lasers' apexes are.
/// Calibrate again to add them.
pub fn laser_snap<E: CalibratedCameras + ?Sized>(
    export: &E,
    view: usize,
    options: &CrossingOptions,
) -> Result<LaserSnap, Error> {
    options.validate()?;
    let scene = export.laser_scene().ok_or_else(|| {
        Error::invalid_input(format!(
            "a {} result has no laser lines of several cameras; laser_snap reads the export of \
             a rig laserline device or a rig hand-eye laserline calibration",
            super::report::name(&export.kind())
        ))
    })?;
    SnapModel::new(&scene)?.snap(view, options)
}

/// What a rig laser export holds of its lasers' lines on the target.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LaserScene<'a> {
    /// The cameras, and per camera the next two.
    pub cameras: &'a [CameraParams],
    /// Each camera's pose in the rig.
    pub cam_se3_rig: &'a [Iso3],
    /// Each laser's sheet in its camera's frame.
    pub planes_cam: &'a [LaserPlane],
    /// The target's pose in each view.
    pub rig_se3_target: &'a [Iso3],
    /// The cover over the target.
    pub cover: Option<TargetCover>,
    /// Where the lines scatter on the cover.
    pub scatter: Option<LaserScatter>,
    /// Each laser's apex in its camera's frame; empty when not stated.
    pub apexes_cam: &'a [[f64; 3]],
    /// The laser pixels of every view and camera.
    pub pixels: &'a [LaserFeatureResidual],
}

/// Where a laser's light scatters, and what bends it on the way.
#[derive(Clone, Copy)]
enum Surface {
    /// On a plane this high above the pattern, seen directly.
    Bare(f64),
    /// On the pattern under the cover, refracted on both ways: the laser's
    /// starts at `apex`.
    UnderCover { cover: TargetCover, apex: Pt3 },
}

/// One camera and its laser.
struct Head {
    model: CameraModel,
    cam_se3_rig: Iso3,
    sheet: LaserPlane,
    /// The laser's apex in the camera's frame, when stated: moved onto the
    /// sheet's plane, as the fit of the sheet uses it.
    apex: Option<Pt3>,
    /// In the camera's frame.
    surface: Surface,
}

/// A [`LaserScene`] checked and ready to measure.
pub(super) struct SnapModel<'a> {
    heads: Vec<Head>,
    rig_se3_target: &'a [Iso3],
    pixels: &'a [LaserFeatureResidual],
}

impl<'a> SnapModel<'a> {
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when the export's parts do not fit together
    /// or lack something the measurement needs.
    pub(super) fn new(scene: &LaserScene<'a>) -> Result<Self, Error> {
        let n = scene.planes_cam.len();
        if scene.cameras.len() != n || scene.cam_se3_rig.len() != n {
            return Err(Error::invalid_input(format!(
                "the export has {n} laser planes, {} cameras and {} camera poses",
                scene.cameras.len(),
                scene.cam_se3_rig.len()
            )));
        }
        if !(scene.apexes_cam.is_empty() || scene.apexes_cam.len() == n) {
            return Err(Error::invalid_input(format!(
                "the export has {n} cameras and {} laser apexes",
                scene.apexes_cam.len()
            )));
        }
        let surface = |c: usize, apex: Option<Pt3>| match (scene.cover, scene.scatter, apex) {
            (None, ..) => Ok(Surface::Bare(0.0)),
            (Some(cover), Some(LaserScatter::CoverTop), _) => {
                Ok(Surface::Bare(cover.thickness_m()))
            }
            (Some(cover), Some(LaserScatter::Pattern), Some(apex)) => {
                Ok(Surface::UnderCover { cover, apex })
            }
            (Some(_), Some(LaserScatter::Pattern), None) => Err(Error::invalid_input(format!(
                "the laser lines scatter on the pattern under the cover, and the export does \
                 not state where laser {c} is (laser_apexes_cam), which the refraction needs; \
                 an export of an earlier version lacks it: calibrate again"
            ))),
            _ => Err(Error::invalid_input(
                "the export has a target cover and does not say where the laser lines scatter \
                 on it (laser_scatter)",
            )),
        };
        let heads = (0..n)
            .map(|c| {
                let sheet = scene.planes_cam[c].clone();
                let apex = scene
                    .apexes_cam
                    .get(c)
                    .copied()
                    .or_else(|| sheet.bend().map(|bend| bend.apex()))
                    .map(|apex| foot_on_plane(&sheet, &Pt3::from(apex)));
                Ok(Head {
                    model: scene.cameras[c].build()?,
                    cam_se3_rig: scene.cam_se3_rig[c],
                    sheet,
                    apex,
                    surface: surface(c, apex)?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            heads,
            rig_se3_target: scene.rig_se3_target,
            pixels: scene.pixels,
        })
    }

    pub(super) fn num_views(&self) -> usize {
        self.rig_se3_target.len()
    }

    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a view the export does not have.
    pub(super) fn snap(&self, view: usize, options: &CrossingOptions) -> Result<LaserSnap, Error> {
        let rig_se3_target = self.rig_se3_target.get(view).ok_or_else(|| {
            Error::invalid_input(format!(
                "view {view} out of range: the result has {} views",
                self.num_views()
            ))
        })?;
        let mut pixels = vec![Vec::new(); self.heads.len()];
        for record in self.pixels.iter().filter(|r| r.view == view) {
            pixels
                .get_mut(record.camera)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "the export has a laser pixel of camera {} and {} cameras",
                        record.camera,
                        self.heads.len()
                    ))
                })?
                .push(record.observed_px);
        }
        let (lines, crossings) = self.measure(rig_se3_target, &pixels, options)?;
        Ok(LaserSnap {
            view,
            lines,
            crossings,
        })
    }

    /// What the lasers measure of the target at `rig_se3_target`, from the
    /// laser pixels of each camera: the line of each camera that has any, and
    /// the crossings.
    pub(super) fn measure(
        &self,
        rig_se3_target: &Iso3,
        pixels: &[Vec<[f64; 2]>],
        options: &CrossingOptions,
    ) -> Result<(Vec<LaserSnapLine>, Vec<LaserCrossing>), Error> {
        let lines: Vec<LaserSnapLine> = self
            .heads
            .iter()
            .zip(pixels)
            .enumerate()
            .filter(|(_, (_, pixels))| !pixels.is_empty())
            .map(|(camera, (head, pixels))| head.line(camera, rig_se3_target, pixels))
            .collect();
        let measured: Vec<LaserLine> = lines
            .iter()
            .map(|line| LaserLine::new(line.camera, line.points.clone()))
            .collect();
        let mut crossings = laser_crossings(&measured, options)?;
        for crossing in &mut crossings {
            crossing.mirror_angle_deg = mirror_angle_at(crossing, &lines, options.half_width_m);
        }
        Ok((lines, crossings))
    }
}

impl Head {
    /// The line this head, of camera `camera`, measures on the target at
    /// `rig_se3_target`.
    fn line(&self, camera: usize, rig_se3_target: &Iso3, pixels: &[[f64; 2]]) -> LaserSnapLine {
        let target_se3_cam = (self.cam_se3_rig * rig_se3_target).inverse();
        let view = TargetView {
            surface: match self.surface {
                Surface::UnderCover { cover, apex } => Surface::UnderCover {
                    cover,
                    apex: target_se3_cam * apex,
                },
                bare => bare,
            },
            centre: target_se3_cam * Pt3::origin(),
            sheet: self.sheet.transform_by(&target_se3_cam),
            apex: self.apex.map(|apex| target_se3_cam * apex),
        };
        let mut line = LaserSnapLine {
            camera,
            points: Vec::with_capacity(pixels.len()),
            pixels: Vec::with_capacity(pixels.len()),
            height_m: Vec::with_capacity(pixels.len()),
            mirror_angle_deg: self.apex.map(|_| Vec::with_capacity(pixels.len())),
        };
        for pixel in pixels {
            let ray = self.model.backproject_pixel(&Pt2::from(*pixel)).direction;
            let Some((seen, height)) = view.measure(&(target_se3_cam.rotation * ray)) else {
                continue;
            };
            line.points
                .push(rig_se3_target * (seen + view.normal() * height));
            line.pixels.push(*pixel);
            line.height_m.push(height);
            if let (Some(angles), Some(apex)) = (&mut line.mirror_angle_deg, &view.apex) {
                angles.push(mirror_angle_deg(&seen, &view.centre, apex));
            }
        }
        line
    }
}

/// One camera and its laser over the target, in the target's frame: the
/// pattern on `z = 0`.
struct TargetView {
    surface: Surface,
    /// The camera's centre.
    centre: Pt3,
    sheet: LaserPlane,
    apex: Option<Pt3>,
}

impl TargetView {
    /// The target's normal on the camera's side.
    fn normal(&self) -> Vector3<f64> {
        Vector3::z() * self.centre.z.signum()
    }

    /// Where the camera's ray along `ray` meets the surface the light
    /// scatters on, and how far along its normal the target would have to
    /// move for that light to come from the laser's sheet. `None` when the
    /// ray does not reach the target, or no height within the camera's
    /// own puts the light on the sheet.
    fn measure(&self, ray: &Vector3<f64>) -> Option<(Pt3, f64)> {
        let (seen, _) = self.light(ray, 0.0)?;
        let mut height = 0.0;
        for _ in 0..MAX_HEIGHT_STEPS {
            let off_sheet = |height| Some(self.sheet.point_distance(&self.light(ray, height)?.1));
            let distance: f64 = off_sheet(height)?;
            let slope = (off_sheet(height + HEIGHT_STEP_M)? - distance) / HEIGHT_STEP_M;
            let step = distance / slope;
            height -= step;
            if !height.is_finite() {
                return None;
            }
            if step.abs() < HEIGHT_CONVERGED_M {
                return Some((seen, height));
            }
        }
        None
    }

    /// The point of the surface seen along `ray` with the target moved by
    /// `height` toward the camera, and the point of the laser's sheet its
    /// light came through. `None` when the ray does not reach the target
    /// ahead of the camera.
    fn light(&self, ray: &Vector3<f64>, height: f64) -> Option<(Pt3, Pt3)> {
        let above_pattern = match &self.surface {
            Surface::Bare(thickness) => *thickness,
            Surface::UnderCover { cover, .. } => cover.thickness_m(),
        };
        let z = self.centre.z.signum() * (above_pattern + height);
        let along = (z - self.centre.z) / ray.z;
        if !(along.is_finite() && along > 0.0) {
            return None;
        }
        let top = self.centre + ray * along;
        match &self.surface {
            Surface::Bare(_) => Some((top, top)),
            Surface::UnderCover { cover, apex } => {
                let pattern = cover_refract_to_pattern(
                    &top.coords,
                    ray,
                    cover.thickness_m(),
                    cover.refractive_index(),
                );
                Some((pattern.into(), cover.laser_entry_point(&top, ray, apex)))
            }
        }
    }
}

/// The foot of `apex` on the plane of `sheet`. A stated apex is off the
/// fitted plane by the error of its statement, and the fit refracts the
/// laser's rays from its foot: a height has to be read the same way to be
/// zero where the fit's residual is.
fn foot_on_plane(sheet: &LaserPlane, apex: &Pt3) -> Pt3 {
    let normal = sheet.normal().into_inner();
    apex - normal * (normal.dot(&apex.coords) + sheet.distance())
}

/// The angle at `point` between the direction to the camera at `centre` and
/// the ray from `apex` reflected off the target's plane, degrees.
fn mirror_angle_deg(point: &Pt3, centre: &Pt3, apex: &Pt3) -> f64 {
    let mut reflected = point - apex;
    reflected.z = -reflected.z;
    (centre - point).angle(&reflected).to_degrees()
}

/// The smallest mirror angle of the points of the two lines of `crossing`
/// within `half_width` of it; `None` unless both lines have their angles.
fn mirror_angle_at(
    crossing: &LaserCrossing,
    lines: &[LaserSnapLine],
    half_width: f64,
) -> Option<f64> {
    let mut smallest = f64::INFINITY;
    for line in lines
        .iter()
        .filter(|l| crossing.cameras.contains(&l.camera))
    {
        for (point, angle) in line.points.iter().zip(line.mirror_angle_deg.as_ref()?) {
            if (point - crossing.point).norm() < half_width {
                smallest = smallest.min(*angle);
            }
        }
    }
    smallest.is_finite().then_some(smallest)
}

#[cfg(test)]
pub(crate) mod test_rig;
#[cfg(test)]
mod tests;
