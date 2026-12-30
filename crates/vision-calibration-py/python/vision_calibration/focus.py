"""The plane of sharp focus and the depth of field, fitted to measured blur.

:func:`~vision_calibration.fit_focus` returns a :data:`FocusDiagnostic`: one
class per outcome, each carrying only what that outcome has. A fit is a
:class:`FittedFocus` (views cross the plane of sharp focus) or a
:class:`NotCrossedFocus` (none does), both :class:`FocusFit`; otherwise the
result says why there is no fit. Every class's ``status`` is the outcome's
name in the JSON payload, and ``to_payload()`` gives that payload back.

Planes are written ``p·X = 1`` with ``p`` in 1/m and ``X`` in the camera
frame, metres; the in-focus distance along a ray ``r`` is ``1 / (π·r)`` in
units of ``r``'s length.

.. code-block:: python

    focus = vc.fit_focus(dataset, result.camera, result.cam_se3_target, 1.5)
    if isinstance(focus, vc.FocusFit):
        print(1.0 / focus.plane_inv_m[2], "m in focus on the axis")

Given the pixel pitch and the lens's pupil magnification
(:class:`FocusLens`), the fit also reports the sensor tilt the plane of sharp
focus implies (:data:`FocusTilt`), an estimate independent of the lens
distortion through which a calibration determines its tilt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeAlias, cast

__all__ = [
    "DepthOfField",
    "FittedFocus",
    "FocusDiagnostic",
    "FocusFit",
    "FocusImageLine",
    "FocusJackknife",
    "FocusJackknifeCovariance",
    "FocusLens",
    "FocusTilt",
    "FocusTiltEstimate",
    "FocusViewStats",
    "NoBlurFocus",
    "NotCrossedFocus",
    "NotCrossedFocusTilt",
    "TooFewPointsFocus",
    "TooFewViewsJackknife",
    "UndeterminedFocus",
    "UndeterminedJackknife",
]

Vec3 = tuple[float, float, float]
Matrix = tuple[tuple[float, ...], ...]


def _vec3(value: Any) -> Vec3:
    v = [float(x) for x in cast(list[Any], value)]
    return (v[0], v[1], v[2])


def _matrix(value: Any) -> Matrix:
    return tuple(tuple(float(x) for x in cast(list[Any], row)) for row in cast(list[Any], value))


def _rows(matrix: Matrix) -> Matrix:
    return tuple(tuple(row) for row in matrix)


@dataclass(frozen=True, slots=True)
class FocusImageLine:
    """The image line where the plane of sharp focus is at infinity.

    The pixels ``(u, v)`` with ``u·cos θ + v·sin θ = ρ``, in the camera's
    distortion-free projection (distortion bends the line by its own
    amount). On the side ``u·cos θ + v·sin θ < ρ`` the in-focus distance is
    finite and grows towards the line; beyond it the plane lies behind the
    camera. ``(cos θ, sin θ)`` is the image direction in which the focus
    recedes, the tilt direction of the plane of sharp focus.
    """

    angle_rad: float
    """``θ``, radians, in ``(−π, π]``."""
    offset_px: float
    """``ρ``, pixels."""
    covariance: Matrix
    """Covariance of ``(θ, ρ)``, 2 × 2, from the plane's."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusImageLine:
        return cls(
            angle_rad=float(payload["angle_rad"]),
            offset_px=float(payload["offset_px"]),
            covariance=_matrix(payload["covariance"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "angle_rad": self.angle_rad,
            "offset_px": self.offset_px,
            "covariance": _rows(self.covariance),
        }


@dataclass(frozen=True, slots=True)
class DepthOfField:
    """The depth of field for a blur limit ``σ_max``: the wedge between a near
    and a far plane.

    A point is within it when its defocus satisfies ``|d| ≤ ε``,
    ``ε = √(σ_max² − σ0² − 1/12) / κ``, at the spot scale ``s = 1``. The
    limits are the planes ``(π ± ε·n)·X = 1``, which meet the plane of sharp
    focus on the line where it crosses the plane through the projection
    centre parallel to the sensor. Where the spot is scaled by ``s``
    (distortion's change of magnification, a tilted sensor's oblique view of
    the pupil) the limit there is ``ε/s``, so the true limits are not quite
    planes; the planes are those of ``s = 1``.
    """

    blur_limit_px: float
    """The blur limit ``σ_max``, px."""
    defocus_limit_inv_m: float
    """The defocus limit ``ε``, 1/m."""
    defocus_limit_sigma_inv_m: float
    """The standard deviation of ``ε``, 1/m."""
    near_plane_inv_m: Vec3
    """The near limit ``π + ε·n``, 1/m, camera frame."""
    near_plane_covariance: Matrix
    """Covariance of the near plane's coefficients, 3 × 3, 1/m²."""
    far_plane_inv_m: Vec3
    """The far limit ``π − ε·n``, 1/m, camera frame. Where its ``p·X`` is
    not positive along a ray, the depth of field extends to infinity."""
    far_plane_covariance: Matrix
    """Covariance of the far plane's coefficients, 3 × 3, 1/m²."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DepthOfField:
        return cls(
            blur_limit_px=float(payload["blur_limit_px"]),
            defocus_limit_inv_m=float(payload["defocus_limit_inv_m"]),
            defocus_limit_sigma_inv_m=float(payload["defocus_limit_sigma_inv_m"]),
            near_plane_inv_m=_vec3(payload["near_plane_inv_m"]),
            near_plane_covariance=_matrix(payload["near_plane_covariance"]),
            far_plane_inv_m=_vec3(payload["far_plane_inv_m"]),
            far_plane_covariance=_matrix(payload["far_plane_covariance"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "blur_limit_px": self.blur_limit_px,
            "defocus_limit_inv_m": self.defocus_limit_inv_m,
            "defocus_limit_sigma_inv_m": self.defocus_limit_sigma_inv_m,
            "near_plane_inv_m": tuple(self.near_plane_inv_m),
            "near_plane_covariance": _rows(self.near_plane_covariance),
            "far_plane_inv_m": tuple(self.far_plane_inv_m),
            "far_plane_covariance": _rows(self.far_plane_covariance),
        }


def _optional(value: Any, parse: Any) -> Any:
    return None if value is None else parse(cast(Mapping[str, Any], value))


@dataclass(frozen=True, slots=True)
class FocusViewStats:
    """The blur fit in one view."""

    points: int
    """Points of the view that carry a blur."""
    used: bool
    """Whether the fit used the view (at least three blur points). An
    unused view's other fields are 0 and ``False``."""
    offset_px: float
    """The view's blur offset ``δ``, px, relative to the mean over the
    fitted views (the offsets sum to zero)."""
    offset_sigma_px: float
    """The standard deviation of ``δ``, px."""
    rms_px: float
    """RMS of the view's blur residuals, px."""
    max_abs_px: float
    """The largest absolute blur residual of the view, px."""
    crosses_focus: bool
    """Whether the view has points on both sides of the plane of sharp
    focus."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusViewStats:
        return cls(
            points=int(payload["points"]),
            used=bool(payload["used"]),
            offset_px=float(payload["offset_px"]),
            offset_sigma_px=float(payload["offset_sigma_px"]),
            rms_px=float(payload["rms_px"]),
            max_abs_px=float(payload["max_abs_px"]),
            crosses_focus=bool(payload["crosses_focus"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "points": self.points,
            "used": self.used,
            "offset_px": self.offset_px,
            "offset_sigma_px": self.offset_sigma_px,
            "rms_px": self.rms_px,
            "max_abs_px": self.max_abs_px,
            "crosses_focus": self.crosses_focus,
        }


# ─── The sensor tilt ─────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True, kw_only=True)
class FocusLens:
    """The sensor and lens data that turn the plane of sharp focus into a
    sensor tilt; neither can be read from the images.

    Built by keyword only, ``FocusLens(pixel_pitch_m=5e-6,
    pupil_magnification=2.0)``; ``pupil_magnification_sigma`` defaults to 0
    (``m_p`` taken as exact).

    The tilt the plane implies has sensor normal ``n ∝ (−c·π_x, −c·π_y, 1)``,
    ``c = v0/m_p``: ``v0`` the pixel pitch times the camera's pixel scale at
    the image of the axis along the tilt's hinge, ``m_p`` the pupil
    magnification. Its direction needs neither datum, its size both; the
    plane carries the target's metric scale, so a target ``λ`` times its
    stated size reads as a ``c`` ``λ`` times too small.
    """

    pixel_pitch_m: float
    """The sensor's pixel pitch, metres (finite, positive; square pixels)."""
    pupil_magnification: float
    """The pupil magnification ``m_p``, the exit pupil's diameter over the
    entrance pupil's (finite, positive; 1 for a thin lens)."""
    pupil_magnification_sigma: float = 0.0
    """The standard deviation of ``m_p`` (finite, non-negative), carried into
    the tilt's covariance; 0 takes ``m_p`` as exact."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusLens:
        return cls(
            pixel_pitch_m=float(payload["pixel_pitch_m"]),
            pupil_magnification=float(payload["pupil_magnification"]),
            pupil_magnification_sigma=float(payload.get("pupil_magnification_sigma", 0.0)),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "pixel_pitch_m": self.pixel_pitch_m,
            "pupil_magnification": self.pupil_magnification,
            "pupil_magnification_sigma": self.pupil_magnification_sigma,
        }


@dataclass(frozen=True, slots=True)
class FocusTiltEstimate:
    """A sensor tilt implied by the plane of sharp focus
    (``status == "estimated"``).

    ``tilt_x``, ``tilt_y`` are the Scheimpflug sensor's angles as the camera
    model takes them, whatever the calibrated camera's sensor. It is the tilt
    to the lens's axis as the focus sees it: comparing it with a calibrated
    tilt checks that the calibrated frame's axis is the lens's.
    """

    tilt_x: float
    """The tilt about the sensor's ``x`` axis, radians."""
    tilt_y: float
    """The tilt about the sensor's ``y`` axis, radians."""
    covariance: Matrix
    """Covariance of ``(tilt_x, tilt_y)``, 2 × 2, rad²: the plane's (stated,
    or the view jackknife's where the jackknife carries it) and the pupil
    magnification's, to first order; conditional on the calibration, the
    pixel pitch and the target's metric scale."""
    status: ClassVar[Literal["estimated"]] = "estimated"

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusTiltEstimate:
        return cls(
            tilt_x=float(payload["tilt_x"]),
            tilt_y=float(payload["tilt_y"]),
            covariance=_matrix(payload["covariance"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tilt_x": self.tilt_x,
            "tilt_y": self.tilt_y,
            "covariance": _rows(self.covariance),
        }


@dataclass(frozen=True, slots=True)
class NotCrossedFocusTilt:
    """No view crosses the plane of sharp focus: the plane's position along
    the sensor normal rests on the views' common blur level, and the tilt's
    size moves with it."""

    status: ClassVar[Literal["not_crossed"]] = "not_crossed"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status}


FocusTilt: TypeAlias = FocusTiltEstimate | NotCrossedFocusTilt
"""The sensor tilt the plane of sharp focus implies, or why there is none."""


def _tilt_from_payload(payload: Mapping[str, Any]) -> FocusTilt:
    status = payload["status"]
    if status == "estimated":
        return FocusTiltEstimate.from_payload(payload)
    if status == "not_crossed":
        return NotCrossedFocusTilt()
    raise ValueError(f"unknown focus tilt status: {status!r}")


def _tilt_estimate_from_payload(payload: Mapping[str, Any]) -> FocusTiltEstimate:
    return FocusTiltEstimate.from_payload(payload)


# ─── The view jackknife ──────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class FocusJackknifeCovariance:
    """The view jackknife's covariance of the focus model and of what is
    derived from it (``status == "estimated"``).

    Each fitted view is left out in turn and the model refitted; with ``V``
    views and ``θ_v`` the refit without view ``v``, the covariance is
    ``(V − 1)/V · Σ_v (θ_v − θ̄)(θ_v − θ̄)ᵀ``. It measures how the estimate
    moves with the choice of images, whatever correlates the blur errors
    within an image, which the stated covariance does not see. It is noisy
    with few views (its σ has a relative spread of about ``1/√(2(V − 1))``).
    """

    views: int
    """Views left out in turn."""
    covariance: Matrix
    """Covariance of ``(π_x, π_y, π_z, κ, σ0²)``, 5 × 5, in their units."""
    image_line: FocusImageLine | None
    """The fit's image line with its covariance from the jackknife's."""
    depth_of_field: DepthOfField | None
    """The fit's depth of field with its covariances from the jackknife's."""
    sensor_tilt: FocusTiltEstimate | None = None
    """The fit's sensor tilt with its covariance from the jackknife's;
    ``None`` when the fit has no estimated tilt."""
    status: ClassVar[Literal["estimated"]] = "estimated"

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusJackknifeCovariance:
        return cls(
            views=int(payload["views"]),
            covariance=_matrix(payload["covariance"]),
            image_line=_optional(payload.get("image_line"), FocusImageLine.from_payload),
            depth_of_field=_optional(payload.get("depth_of_field"), DepthOfField.from_payload),
            sensor_tilt=_optional(payload.get("sensor_tilt"), _tilt_estimate_from_payload),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "views": self.views,
            "covariance": _rows(self.covariance),
            "image_line": None if self.image_line is None else self.image_line.to_payload(),
            "depth_of_field": (
                None if self.depth_of_field is None else self.depth_of_field.to_payload()
            ),
        }
        if self.sensor_tilt is not None:
            payload["sensor_tilt"] = self.sensor_tilt.to_payload()
        return payload


@dataclass(frozen=True, slots=True)
class TooFewViewsJackknife:
    """Fewer than three views were fitted: no jackknife."""

    views: int
    """Views fitted."""
    status: ClassVar[Literal["too_few_views"]] = "too_few_views"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status, "views": self.views}


@dataclass(frozen=True, slots=True)
class UndeterminedJackknife:
    """Leaving out a view does not leave a fit: too few points remain, or the
    refit does not converge."""

    view: int
    """The input index of the view."""
    status: ClassVar[Literal["undetermined"]] = "undetermined"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status, "view": self.view}


FocusJackknife: TypeAlias = (
    FocusJackknifeCovariance | TooFewViewsJackknife | UndeterminedJackknife
)
"""The delete-one-view jackknife of the focus fit, or why there is none."""


def _jackknife_from_payload(payload: Mapping[str, Any]) -> FocusJackknife:
    status = payload["status"]
    if status == "estimated":
        return FocusJackknifeCovariance.from_payload(payload)
    if status == "too_few_views":
        return TooFewViewsJackknife(views=int(payload["views"]))
    if status == "undetermined":
        return UndeterminedJackknife(view=int(payload["view"]))
    raise ValueError(f"unknown focus jackknife status: {status!r}")


# ─── The fit ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class FocusFit:
    """The focus model fitted to a calibrated dataset's blur: what
    :class:`FittedFocus` and :class:`NotCrossedFocus` carry.

    The blur ``σ`` of each point is predicted as
    ``sqrt(σ0² + 1/12 + (κ·s·d)²) + δ``, ``d = (1 − π·X)/(n·X)`` the point's
    defocus from the plane of sharp focus ``π·X = 1``.
    """

    plane_inv_m: Vec3
    """The plane of sharp focus ``π``, 1/m, camera frame: ``π·X = 1``. On the
    optical axis the camera is focused at ``1 / π_z`` metres."""
    blur_scale_px_m: float
    """The blur per unit defocus ``κ``, px·m (> 0)."""
    in_focus_variance_px2: float
    """The optical blur variance at focus ``σ0²``, px², pixel integration
    excluded. Estimated freely: noise can make it slightly negative when the
    optics are sharper than a pixel."""
    covariance: Matrix
    """Covariance of ``(π_x, π_y, π_z, κ, σ0²)``, 5 × 5, in their units,
    scaled by ``noise_scale²`` and marginal over the view offsets. It treats
    the blur errors of one image as independent beyond the image's offset;
    on real captures a view jackknife can measure several times this σ."""
    sensor_normal: Vec3
    """The unit sensor normal ``n`` in the camera frame: ``(0, 0, 1)`` for an
    untilted sensor."""
    image_line: FocusImageLine | None
    """Where the plane of sharp focus meets infinity in the image; ``None``
    when the plane is parallel to the sensor."""
    depth_of_field: DepthOfField | None
    """The depth of field for the blur limit; ``None`` when no limit was
    given or the limit is not above the in-focus blur."""
    points: int
    """Blur points the fit used (in views with at least three)."""
    unprojected_points: int
    """Blur points left out because they do not project at their calibrated
    pose."""
    residual_dof: int
    """Residual degrees of freedom: ``points`` minus the five model
    parameters and one offset per fitted view but one."""
    stated_weights: bool
    """Whether the points were weighted by the inverse variance of their
    ``σ`` from their stated blur covariance (``True``), or equally."""
    noise_scale: float
    """``√(χ² / residual_dof)`` of the weighted residuals: about 1 when the
    model explains the blur to the detector's stated precision; in px with
    equal weights. The covariance is scaled by its square."""
    residual_rms_px: float
    """RMS of the blur residuals ``σ − σ_pred``, px."""
    views: list[FocusViewStats]
    """One entry per input view, in input order."""
    view_jackknife: FocusJackknife | None
    """The delete-one-view jackknife of the covariance, when asked for;
    ``None`` otherwise."""
    sensor_tilt: FocusTilt | None = None
    """The sensor tilt the plane of sharp focus implies, when the lens data
    were given; ``None`` otherwise."""
    status: ClassVar[Literal["fitted", "not_crossed"]]

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FocusFit:
        """Parse a fit's payload into ``cls``: call it on
        :class:`FittedFocus` or :class:`NotCrossedFocus`."""
        return cls(
            plane_inv_m=_vec3(payload["plane_inv_m"]),
            blur_scale_px_m=float(payload["blur_scale_px_m"]),
            in_focus_variance_px2=float(payload["in_focus_variance_px2"]),
            covariance=_matrix(payload["covariance"]),
            sensor_normal=_vec3(payload["sensor_normal"]),
            image_line=_optional(payload.get("image_line"), FocusImageLine.from_payload),
            depth_of_field=_optional(payload.get("depth_of_field"), DepthOfField.from_payload),
            points=int(payload["points"]),
            unprojected_points=int(payload["unprojected_points"]),
            residual_dof=int(payload["residual_dof"]),
            stated_weights=bool(payload["stated_weights"]),
            noise_scale=float(payload["noise_scale"]),
            residual_rms_px=float(payload["residual_rms_px"]),
            views=[
                FocusViewStats.from_payload(cast(Mapping[str, Any], v))
                for v in cast(list[Any], payload["views"])
            ],
            view_jackknife=_optional(payload.get("view_jackknife"), _jackknife_from_payload),
            sensor_tilt=_optional(payload.get("sensor_tilt"), _tilt_from_payload),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "plane_inv_m": tuple(self.plane_inv_m),
            "blur_scale_px_m": self.blur_scale_px_m,
            "in_focus_variance_px2": self.in_focus_variance_px2,
            "covariance": _rows(self.covariance),
            "sensor_normal": tuple(self.sensor_normal),
            "image_line": None if self.image_line is None else self.image_line.to_payload(),
            "depth_of_field": (
                None if self.depth_of_field is None else self.depth_of_field.to_payload()
            ),
            "points": self.points,
            "unprojected_points": self.unprojected_points,
            "residual_dof": self.residual_dof,
            "stated_weights": self.stated_weights,
            "noise_scale": self.noise_scale,
            "residual_rms_px": self.residual_rms_px,
            "views": [v.to_payload() for v in self.views],
            "view_jackknife": (
                None if self.view_jackknife is None else self.view_jackknife.to_payload()
            ),
        }
        if self.sensor_tilt is not None:
            payload["sensor_tilt"] = self.sensor_tilt.to_payload()
        return payload


@dataclass(frozen=True, slots=True)
class FittedFocus(FocusFit):
    """The model was fitted and determines the plane of sharp focus."""

    status: ClassVar[Literal["fitted"]] = "fitted"


@dataclass(frozen=True, slots=True)
class NotCrossedFocus(FocusFit):
    """The model was fitted, but no view has points on both sides of the
    plane of sharp focus.

    The plane's direction across the sensor normal is determined as in a
    crossed fit, with its covariance, and so is the image line's angle. Its
    position along the normal (the in-focus distance, the image line's
    offset and the depth of field) is held only by the per-image offsets
    summing to zero: a blur level common to every image moves it, and the
    covariance does not include that. Views that cross the plane (a target
    tilted through it) determine the position.
    """

    status: ClassVar[Literal["not_crossed"]] = "not_crossed"


@dataclass(frozen=True, slots=True)
class NoBlurFocus:
    """No point of the dataset carries a blur."""

    status: ClassVar[Literal["no_blur"]] = "no_blur"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status}


@dataclass(frozen=True, slots=True)
class TooFewPointsFocus:
    """Too few blur points for the parameters: the five of the model plus one
    offset per view with at least three blur points but one, and one more."""

    need: int
    """Blur points needed."""
    got: int
    """Blur points in views with at least three."""
    status: ClassVar[Literal["too_few_points"]] = "too_few_points"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status, "need": self.need, "got": self.got}


@dataclass(frozen=True, slots=True)
class UndeterminedFocus:
    """The views do not determine the model: its normal equations are
    singular (for one, every view at one depth facing the camera, where the
    blur scale and the plane's tilt trade), or the fit does not converge."""

    status: ClassVar[Literal["undetermined"]] = "undetermined"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status}


FocusDiagnostic: TypeAlias = (
    FittedFocus | NotCrossedFocus | NoBlurFocus | TooFewPointsFocus | UndeterminedFocus
)
"""The result of :func:`~vision_calibration.fit_focus`: the fitted focus
model, or why there is none."""


def _focus_diagnostic_from_payload(payload: Mapping[str, Any]) -> FocusDiagnostic:
    status = payload["status"]
    if status == "fitted":
        return cast(FittedFocus, FittedFocus.from_payload(payload))
    if status == "not_crossed":
        return cast(NotCrossedFocus, NotCrossedFocus.from_payload(payload))
    if status == "no_blur":
        return NoBlurFocus()
    if status == "too_few_points":
        return TooFewPointsFocus(need=int(payload["need"]), got=int(payload["got"]))
    if status == "undetermined":
        return UndeterminedFocus()
    raise ValueError(f"unknown focus diagnostic status: {status!r}")
