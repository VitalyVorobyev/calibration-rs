"""Comparisons: camera models scored on held-out views, and calibration runs
side by side.

:func:`~vision_calibration.compare_camera_models` returns a
:class:`ModelComparison`; :func:`~vision_calibration.compare_runs` (and
:meth:`~vision_calibration.project.Project.compare_runs`) a
:class:`RunComparison` of :class:`ComparedRun`\\ s.

A result that is one of several outcomes is one class per outcome, each
carrying only what that outcome has: a candidate's :data:`ModelOutcome` is a
:class:`HeldOutScore` or a :class:`FailedModel`, a difference's test an
:class:`IndependentDifferenceTest`, a :class:`NestedDifferenceTest` or a
:class:`NoDifferenceTest` with the reason. Each such class's ``kind`` (or
``status``) is its tag in the JSON payload, and every class's
``to_payload()`` gives the payload back.

.. code-block:: python

    comparison = vc.compare_runs([first, second])
    for p in comparison.differences[0].cameras[0].parameters.parameters:
        if isinstance(p.test, vc.NoDifferenceTest):
            print(p.label, p.delta, "no test:", p.test.reason)
        else:
            print(p.label, p.delta, "p =", p.test.p_value)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, cast

from ._generated_types import (
    Compensation,
    Exclusions,
    NoTest,
    ProblemKind,
    ProjectionUnavailable,
    RefusalReason,
    RunSide,
    Verdict,
)
from .models import CameraConfig, CameraModelSpec

if TYPE_CHECKING:
    from .dataset_runner import CalibrationConfig, CalibrationExport

__all__ = [
    "AvailableCovariance",
    "BendDifference",
    "ShapeDifference",
    "CameraDifference",
    "CameraEvidence",
    "ComparedProjection",
    "ComparedRun",
    "ConfigChange",
    "CovarianceStatus",
    "DataOverlap",
    "DataRelation",
    "DifferenceTest",
    "DifferentModelsComparison",
    "ExclusionChanges",
    "FailedModel",
    "FoldScore",
    "HeldOutScore",
    "IdenticalRelation",
    "IndependentDifferenceTest",
    "IndependentJointTest",
    "IndependentRelation",
    "JointTest",
    "ModelComparison",
    "ModelOutcome",
    "ModelScore",
    "NestedDifferenceTest",
    "NestedJointTest",
    "NestedRelation",
    "NoDifferenceTest",
    "NoJointTest",
    "OverlappingRelation",
    "ParameterComparison",
    "ParameterDifference",
    "PlaneDifference",
    "PoseDifference",
    "ProjectionComparison",
    "RelationRefusal",
    "ReprojectionStats",
    "RunComparison",
    "RunDifference",
    "RunEvidence",
    "SameDataRelation",
    "SameModelComparison",
    "UnavailableCovariance",
    "UnavailableProjection",
    "UnknownRelation",
    "UnparameterizedComparison",
]


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _floats(value: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in cast(list[Any], value))


def _strs(value: Any) -> list[str]:
    return [str(x) for x in cast(list[Any], value)]


def _items(value: Any) -> list[Mapping[str, Any]]:
    return [cast(Mapping[str, Any], x) for x in cast(list[Any], value)]


# ─── Reprojection statistics ─────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ReprojectionStats:
    """Summary statistics of reprojection error lengths, pixels.

    The percentiles interpolate linearly between order statistics of the
    ascending-sorted errors (numpy's default); they are ``None`` when the
    statistics were built from aggregates rather than from the errors.
    """

    mean: float
    """Mean reprojection error."""
    rms: float
    """Root mean square error."""
    max: float
    """Maximum reprojection error."""
    count: int
    """Number of points evaluated."""
    median: float | None = None
    """Median reprojection error; ``0.0`` for no errors."""
    p95: float | None = None
    """95th percentile of the reprojection error."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReprojectionStats:
        return cls(
            mean=float(payload["mean"]),
            rms=float(payload["rms"]),
            max=float(payload["max"]),
            count=int(payload["count"]),
            median=_opt_float(payload.get("median")),
            p95=_opt_float(payload.get("p95")),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mean": self.mean,
            "rms": self.rms,
            "max": self.max,
            "count": self.count,
        }
        if self.median is not None:
            payload["median"] = self.median
        if self.p95 is not None:
            payload["p95"] = self.p95
        return payload


# ─── Camera-model comparison ─────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class FoldScore:
    """One fold of a candidate's score."""

    training_rms_px: float
    """The RMS of the fold's fit on its own training views, pixels."""
    held_out_rms_px: float
    """The RMS of the fold's held-out views, pixels."""
    held_out_points: int
    """Held-out points that project, the count behind ``held_out_rms_px``."""
    converged: bool
    """Whether every solve of the fold (the fit and each held-out pose)
    stopped by a convergence rule rather than at its iteration budget."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FoldScore:
        return cls(
            training_rms_px=float(payload["training_rms_px"]),
            held_out_rms_px=float(payload["held_out_rms_px"]),
            held_out_points=int(payload["held_out_points"]),
            converged=bool(payload["converged"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "training_rms_px": self.training_rms_px,
            "held_out_rms_px": self.held_out_rms_px,
            "held_out_points": self.held_out_points,
            "converged": self.converged,
        }


@dataclass(frozen=True, slots=True)
class HeldOutScore:
    """A scored candidate (``status == "scored"``): its reprojection error on
    the views it was fitted to and on the views it was not. All errors are
    Euclidean pixel distances."""

    training: ReprojectionStats
    """The fit to all views, on those views (in-sample). It only falls as
    the model grows; it does not rank models."""
    held_out: ReprojectionStats
    """Pooled over the folds: each view scored once, by the fit of the fold
    that held it out. ``count`` excludes points that do not project."""
    folds: list[FoldScore]
    """One entry per fold, in fold order."""
    per_view_rms_px: list[float]
    """The held-out RMS of each view, pixels, by view index; 0 for a view
    none of whose points project."""
    fold_scatter_px: float
    """The sample standard deviation of the folds' held-out RMS, pixels."""
    delta_vs_best_px: float
    """This candidate's pooled held-out RMS minus that of the best ranked
    candidate, pixels; 0 for the best itself and when none is ranked."""
    delta_se_px: float
    """The standard error of ``delta_vs_best_px``, paired by fold, pixels."""
    unprojected_points: int
    """Held-out points that do not project through the fold's camera at the
    solved pose. A candidate with any is listed but not ranked."""
    status: ClassVar[Literal["scored"]] = "scored"

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> HeldOutScore:
        return cls(
            training=ReprojectionStats.from_payload(payload["training"]),
            held_out=ReprojectionStats.from_payload(payload["held_out"]),
            folds=[FoldScore.from_payload(f) for f in _items(payload["folds"])],
            per_view_rms_px=[float(v) for v in cast(list[Any], payload["per_view_rms_px"])],
            fold_scatter_px=float(payload["fold_scatter_px"]),
            delta_vs_best_px=float(payload["delta_vs_best_px"]),
            delta_se_px=float(payload["delta_se_px"]),
            unprojected_points=int(payload["unprojected_points"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "training": self.training.to_payload(),
            "held_out": self.held_out.to_payload(),
            "folds": [f.to_payload() for f in self.folds],
            "per_view_rms_px": list(self.per_view_rms_px),
            "fold_scatter_px": self.fold_scatter_px,
            "delta_vs_best_px": self.delta_vs_best_px,
            "delta_se_px": self.delta_se_px,
            "unprojected_points": self.unprojected_points,
        }


@dataclass(frozen=True, slots=True)
class FailedModel:
    """A candidate whose fit or held-out pose solve failed; the other
    candidates are still scored."""

    fold: int | None
    """The fold whose fit or held-out view failed; ``None`` for the fit to
    all views."""
    reason: str
    """The error, as text."""
    status: ClassVar[Literal["failed"]] = "failed"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status, "fold": self.fold, "reason": self.reason}


ModelOutcome: TypeAlias = HeldOutScore | FailedModel
"""Whether a candidate was scored."""


def _model_outcome_from_payload(payload: Mapping[str, Any]) -> ModelOutcome:
    status = payload["status"]
    if status == "scored":
        return HeldOutScore.from_payload(payload)
    if status == "failed":
        fold = payload.get("fold")
        return FailedModel(fold=None if fold is None else int(fold), reason=str(payload["reason"]))
    raise ValueError(f"unknown model outcome status: {status!r}")


@dataclass(frozen=True, slots=True)
class ModelScore:
    """One candidate camera configuration and how it scored."""

    camera: CameraConfig
    """The candidate: the camera model and its fixed parameters."""
    free_parameters: int
    """The camera parameters the candidate's fit estimates: its intrinsics,
    projection, distortion and sensor parameters minus those its fix lists
    (or the model's default fix list) hold fixed."""
    outcome: ModelOutcome
    """The held-out score, or why the candidate could not be scored."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ModelScore:
        return cls(
            camera=CameraConfig.from_payload(payload["camera"]),
            free_parameters=int(payload["free_parameters"]),
            outcome=_model_outcome_from_payload(payload["outcome"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "camera": self.camera.to_payload(),
            "free_parameters": self.free_parameters,
            "outcome": self.outcome.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class ModelComparison:
    """The candidates of :func:`~vision_calibration.compare_camera_models`,
    each scored on held-out views, and their ranking.

    Prefer the candidate with the fewest ``free_parameters`` among those
    within about two ``delta_se_px`` of the best.
    """

    folds: list[list[int]]
    """The held-out view indices of each fold, ascending within a fold.
    Every view is in exactly one fold."""
    candidates: list[ModelScore]
    """One score per candidate, in input order: the config's camera first,
    then the alternatives."""
    ranking: list[int]
    """Indices into ``candidates`` of the comparable ones (scored, with
    every held-out point projected), by pooled held-out RMS, lowest first;
    ties go to fewer free parameters, then to the earlier candidate. Empty
    when no candidate is comparable."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ModelComparison:
        return cls(
            folds=[[int(v) for v in cast(list[Any], f)] for f in cast(list[Any], payload["folds"])],
            candidates=[ModelScore.from_payload(c) for c in _items(payload["candidates"])],
            ranking=[int(i) for i in cast(list[Any], payload["ranking"])],
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "folds": [list(f) for f in self.folds],
            "candidates": [c.to_payload() for c in self.candidates],
            "ranking": list(self.ranking),
        }


# ─── Run comparison: the data relation ───────────────────────────────────────


@dataclass(frozen=True, slots=True)
class UnknownRelation:
    """The relation is not established: no test."""

    kind: ClassVar[Literal["unknown"]] = "unknown"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True, slots=True)
class IndependentRelation:
    """No observation in common: independent captures of the device."""

    kind: ClassVar[Literal["independent"]] = "independent"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True, slots=True)
class IdenticalRelation:
    """The same observations and the same configuration."""

    kind: ClassVar[Literal["identical"]] = "identical"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True, slots=True)
class SameDataRelation:
    """The same observations under another configuration (camera model,
    loss, solver)."""

    kind: ClassVar[Literal["same_data"]] = "same_data"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True, slots=True)
class NestedRelation:
    """One run's observations are a strict subset of the other's, and the
    configurations are equal: the runs differ by what was left out."""

    smaller: RunSide
    """The run with fewer observations: ``"reference"`` or ``"other"``."""
    kind: ClassVar[Literal["nested"]] = "nested"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "smaller": self.smaller}


@dataclass(frozen=True, slots=True)
class OverlappingRelation:
    """Shared and differing observations, or nested observations under
    different configurations."""

    kind: ClassVar[Literal["overlapping"]] = "overlapping"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


DataRelation: TypeAlias = (
    UnknownRelation
    | IndependentRelation
    | IdenticalRelation
    | SameDataRelation
    | NestedRelation
    | OverlappingRelation
)
"""How the observations of a run relate to the reference run's: what decides
which test of a difference is valid. A run of :func:`compare_runs` states it
(``ComparedRun.relation``); a difference reports the one it used."""

_UNIT_RELATIONS: dict[str, DataRelation] = {
    "unknown": UnknownRelation(),
    "independent": IndependentRelation(),
    "identical": IdenticalRelation(),
    "same_data": SameDataRelation(),
    "overlapping": OverlappingRelation(),
}


def _relation_from_payload(payload: Mapping[str, Any]) -> DataRelation:
    kind = payload["kind"]
    if kind == "nested":
        return NestedRelation(smaller=cast(RunSide, payload["smaller"]))
    relation = _UNIT_RELATIONS.get(kind)
    if relation is None:
        raise ValueError(f"unknown data relation kind: {kind!r}")
    return relation


@dataclass(frozen=True, slots=True)
class RelationRefusal:
    """A stated relation the runs contradict, and why: the difference is then
    treated as an :class:`OverlappingRelation`."""

    stated: DataRelation
    """The relation as stated."""
    reason: RefusalReason
    """Why it does not hold: ``"shared_features"`` (stated independent, the
    runs share bit-identical features), ``"not_a_subset"`` (stated nested,
    the smaller run has a feature the larger lacks, or both have the same
    features) or ``"configurations_differ"`` (stated nested, the
    configurations differ)."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RelationRefusal:
        return cls(
            stated=_relation_from_payload(payload["stated"]),
            reason=cast(RefusalReason, payload["reason"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {"stated": self.stated.to_payload(), "reason": self.reason}


# ─── Run comparison: tests ───────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class IndependentDifferenceTest:
    """Independent captures: ``σ_Δ = √(σ_ref² + σ_other²)``,
    ``z = Δ / σ_Δ``, standard normal when both runs estimate the same
    value."""

    sigma: float
    """``σ_Δ``."""
    z: float
    """``Δ / σ_Δ``."""
    p_value: float
    """The two-sided p-value of ``z``."""
    kind: ClassVar[Literal["independent"]] = "independent"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "sigma": self.sigma, "z": self.z, "p_value": self.p_value}


@dataclass(frozen=True, slots=True)
class NestedDifferenceTest:
    """Nested observations under one configuration (the Hausman form), both
    variances on the smaller run's noise level. ``z = Δ / σ_Δ`` is standard
    normal when the left-out observations fit the model as the others do and
    were not chosen by their residuals."""

    sigma: float
    """``σ_Δ``."""
    z: float
    """``Δ / σ_Δ``."""
    p_value: float
    """The two-sided p-value of ``z``."""
    kind: ClassVar[Literal["nested"]] = "nested"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "sigma": self.sigma, "z": self.z, "p_value": self.p_value}


@dataclass(frozen=True, slots=True)
class NoDifferenceTest:
    """No valid test of the difference."""

    reason: NoTest
    """Why, e.g. ``"unknown_relation"``, ``"shared_data"``,
    ``"no_covariance"`` or ``"not_estimated"``."""
    kind: ClassVar[Literal["not_available"]] = "not_available"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason}


DifferenceTest: TypeAlias = IndependentDifferenceTest | NestedDifferenceTest | NoDifferenceTest
"""The test of a scalar difference ``Δ = other − reference``."""


def _difference_test_from_payload(payload: Mapping[str, Any]) -> DifferenceTest:
    kind = payload["kind"]
    if kind == "not_available":
        return NoDifferenceTest(reason=cast(NoTest, payload["reason"]))
    if kind not in ("independent", "nested"):
        raise ValueError(f"unknown difference test kind: {kind!r}")
    test = IndependentDifferenceTest if kind == "independent" else NestedDifferenceTest
    return test(
        sigma=float(payload["sigma"]), z=float(payload["z"]), p_value=float(payload["p_value"])
    )


@dataclass(frozen=True, slots=True)
class IndependentJointTest:
    """Independent captures: ``χ² = δᵀ (Σ_ref + Σ_other)⁻¹ δ``."""

    chi2: float
    """``χ²``."""
    dof: int
    """Its degrees of freedom."""
    p_value: float
    """The upper-tail p-value of ``χ²``."""
    kind: ClassVar[Literal["independent"]] = "independent"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "chi2": self.chi2, "dof": self.dof, "p_value": self.p_value}


@dataclass(frozen=True, slots=True)
class NestedJointTest:
    """Nested observations under one configuration (the Hausman form, on one
    noise level), through a generalized inverse over the directions whose
    variance grows without the left-out data, ``dof`` their number. Offered
    for poses; a camera's parameters have no nested joint test."""

    chi2: float
    """``χ²``."""
    dof: int
    """Its degrees of freedom."""
    p_value: float
    """The upper-tail p-value of ``χ²``."""
    kind: ClassVar[Literal["nested"]] = "nested"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "chi2": self.chi2, "dof": self.dof, "p_value": self.p_value}


@dataclass(frozen=True, slots=True)
class NoJointTest:
    """No valid joint test."""

    reason: NoTest
    """Why, e.g. ``"unknown_relation"`` or ``"nested_joint"``."""
    kind: ClassVar[Literal["not_available"]] = "not_available"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind, "reason": self.reason}


JointTest: TypeAlias = IndependentJointTest | NestedJointTest | NoJointTest
"""The test of several quantities at once (a pose's tangent, a camera's
parameters): their difference ``δ`` against the covariance of the
difference, ``χ² = δᵀ Σ_Δ⁻¹ δ``."""


def _joint_test_from_payload(payload: Mapping[str, Any]) -> JointTest:
    kind = payload["kind"]
    if kind == "not_available":
        return NoJointTest(reason=cast(NoTest, payload["reason"]))
    if kind not in ("independent", "nested"):
        raise ValueError(f"unknown joint test kind: {kind!r}")
    test = IndependentJointTest if kind == "independent" else NestedJointTest
    return test(
        chi2=float(payload["chi2"]), dof=int(payload["dof"]), p_value=float(payload["p_value"])
    )


# ─── Run comparison: one run's evidence ──────────────────────────────────────


@dataclass(frozen=True, slots=True)
class AvailableCovariance:
    """The run has a covariance of its estimates."""

    shared_parameters: int
    """The number of shared (not per-view) parameters it covers."""
    view_scatter: float | None
    """The factor the covariance was scaled by because the views scatter
    more than the residual noise predicts; ``None`` when it was not
    scaled."""
    variance_factor: float | None
    """Its a-posteriori variance factor, when it comes from one residual
    family with an estimated noise level; what a nested test needs."""
    status: ClassVar[Literal["available"]] = "available"

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "shared_parameters": self.shared_parameters,
            "view_scatter": self.view_scatter,
            "variance_factor": self.variance_factor,
        }


# The key of each unavailability reason that names parameters.
_REASON_LABEL_KEYS = {"rank_deficient": "unobservable", "at_bound": "labels"}


@dataclass(frozen=True, slots=True)
class UnavailableCovariance:
    """The run has no covariance, for the reason given (as
    :class:`~vision_calibration.ParameterCovariance` states it)."""

    reason: str
    """``"not_converged"``, ``"rank_deficient"``, ``"at_bound"``,
    ``"no_redundancy"``, ``"not_computed"`` or
    ``"calibration_without_covariance"``."""
    reason_labels: list[str] = field(default_factory=list)
    """The parameters involved: the unobservable ones (``"rank_deficient"``)
    or those at a bound (``"at_bound"``); empty otherwise."""
    status: ClassVar[Literal["unavailable"]] = "unavailable"

    def to_payload(self) -> dict[str, Any]:
        reason: dict[str, Any] = {"kind": self.reason}
        key = _REASON_LABEL_KEYS.get(self.reason)
        if key is not None:
            reason[key] = list(self.reason_labels)
        return {"status": self.status, "reason": reason}


CovarianceStatus: TypeAlias = AvailableCovariance | UnavailableCovariance
"""Whether a run has a covariance of its estimates."""


def _covariance_status_from_payload(payload: Mapping[str, Any]) -> CovarianceStatus:
    status = payload["status"]
    if status == "available":
        return AvailableCovariance(
            shared_parameters=int(payload["shared_parameters"]),
            view_scatter=_opt_float(payload.get("view_scatter")),
            variance_factor=_opt_float(payload.get("variance_factor")),
        )
    if status == "unavailable":
        reason = cast(Mapping[str, Any], payload["reason"])
        kind = str(reason["kind"])
        key = _REASON_LABEL_KEYS.get(kind)
        return UnavailableCovariance(
            reason=kind, reason_labels=[] if key is None else _strs(reason[key])
        )
    raise ValueError(f"unknown covariance status: {status!r}")


@dataclass(frozen=True, slots=True)
class CameraEvidence:
    """One camera's fit in one run. The residual statistics are in-sample:
    they compare like with like only between runs of the same observations;
    a run that left out its worst features always has a lower residual."""

    id: str
    """The camera's id."""
    model: CameraModelSpec | None
    """Its model; ``None`` for a general sensor homography, which no model
    spec describes."""
    image_size: tuple[int, int]
    """Its image size ``(width, height)``, pixels."""
    views: int
    """The views it observed features in."""
    features: int
    """Its features in the calibration."""
    unprojected: int
    """Features the calibrated camera could not project."""
    reprojection: ReprojectionStats | None
    """The statistics of its reprojection error lengths, pixels; ``None``
    without projected features."""
    max_projection_sigma_px: float | None
    """The largest major-axis projection σ over a grid across the image,
    pixels; ``None`` without a covariance of the camera's parameters."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CameraEvidence:
        model = payload.get("model")
        size = cast(list[Any], payload["image_size"])
        reprojection = payload.get("reprojection")
        return cls(
            id=str(payload["id"]),
            model=None if model is None else CameraModelSpec.from_payload(model),
            image_size=(int(size[0]), int(size[1])),
            views=int(payload["views"]),
            features=int(payload["features"]),
            unprojected=int(payload["unprojected"]),
            reprojection=(
                None if reprojection is None else ReprojectionStats.from_payload(reprojection)
            ),
            max_projection_sigma_px=_opt_float(payload.get("max_projection_sigma_px")),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": None if self.model is None else self.model.to_payload(),
            "image_size": tuple(self.image_size),
            "views": self.views,
            "features": self.features,
            "unprojected": self.unprojected,
            "reprojection": None if self.reprojection is None else self.reprojection.to_payload(),
            "max_projection_sigma_px": self.max_projection_sigma_px,
        }


@dataclass(frozen=True, slots=True)
class RunEvidence:
    """One run's own evidence: its quality verdict, its covariance and the fit
    of each camera."""

    name: str
    """The run's name."""
    kind: ProblemKind
    """The workflow that produced it (``"planar_intrinsics"``, …)."""
    verdict: Verdict
    """Its quality verdict (``"pass"``, ``"warn"`` or ``"fail"``), judged by
    the comparison's thresholds."""
    covariance: CovarianceStatus
    """Whether it has a covariance."""
    reference_camera: str | None
    """The camera whose frame is the rig frame, by id; for one camera, that
    camera."""
    cameras: list[CameraEvidence]
    """Each camera, in the run's camera order."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RunEvidence:
        reference = payload.get("reference_camera")
        return cls(
            name=str(payload["name"]),
            kind=cast(ProblemKind, payload["kind"]),
            verdict=cast(Verdict, payload["verdict"]),
            covariance=_covariance_status_from_payload(payload["covariance"]),
            reference_camera=None if reference is None else str(reference),
            cameras=[CameraEvidence.from_payload(c) for c in _items(payload["cameras"])],
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "verdict": self.verdict,
            "covariance": self.covariance.to_payload(),
            "reference_camera": self.reference_camera,
            "cameras": [c.to_payload() for c in self.cameras],
        }


# ─── Run comparison: one run against the reference ───────────────────────────


@dataclass(frozen=True, slots=True)
class ParameterDifference:
    """One parameter in two runs."""

    label: str
    """The parameter, as the covariance labels it without its camera prefix
    (``fx``, ``k1``, ``tilt_x``)."""
    reference: float
    """Its value in the reference."""
    other: float
    """Its value in the other run."""
    delta: float
    """``other − reference``."""
    reference_sigma: float | None
    """The reference's stated σ; ``None`` when it did not estimate the
    parameter or has no covariance."""
    other_sigma: float | None
    """The other run's stated σ, likewise."""
    delta_over_reference_sigma: float | None
    """``delta / reference_sigma``, signed: whether the change matters at
    the precision the reference claims. Not a test."""
    test: DifferenceTest
    """The test of the difference, when the data relation supports one."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ParameterDifference:
        return cls(
            label=str(payload["label"]),
            reference=float(payload["reference"]),
            other=float(payload["other"]),
            delta=float(payload["delta"]),
            reference_sigma=_opt_float(payload.get("reference_sigma")),
            other_sigma=_opt_float(payload.get("other_sigma")),
            delta_over_reference_sigma=_opt_float(payload.get("delta_over_reference_sigma")),
            test=_difference_test_from_payload(payload["test"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "reference": self.reference,
            "other": self.other,
            "delta": self.delta,
            "reference_sigma": self.reference_sigma,
            "other_sigma": self.other_sigma,
            "delta_over_reference_sigma": self.delta_over_reference_sigma,
            "test": self.test.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class SameModelComparison:
    """Both runs use one camera model: its parameters side by side."""

    parameters: list[ParameterDifference]
    """Each parameter, in the solver's order, with its own test."""
    joint: JointTest
    """One test of every parameter both runs estimated, over their full
    covariance. Read it before the per-parameter tests: of eight parameters
    tested at 5 % each, one rejects by chance in about a quarter of
    comparisons. Not offered for nested runs (``"nested_joint"``)."""
    kind: ClassVar[Literal["same_model"]] = "same_model"

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "parameters": [p.to_payload() for p in self.parameters],
            "joint": self.joint.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class DifferentModelsComparison:
    """The models differ, so a parameter of one is not a parameter of the
    other; the projection difference compares them."""

    kind: ClassVar[Literal["different_models"]] = "different_models"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True, slots=True)
class UnparameterizedComparison:
    """A camera whose parameters the solver does not name: a general sensor
    homography."""

    kind: ClassVar[Literal["unparameterized"]] = "unparameterized"

    def to_payload(self) -> dict[str, Any]:
        return {"kind": self.kind}


ParameterComparison: TypeAlias = (
    SameModelComparison | DifferentModelsComparison | UnparameterizedComparison
)
"""A camera's parameters in two runs."""


def _parameter_comparison_from_payload(payload: Mapping[str, Any]) -> ParameterComparison:
    kind = payload["kind"]
    if kind == "same_model":
        return SameModelComparison(
            parameters=[ParameterDifference.from_payload(p) for p in _items(payload["parameters"])],
            joint=_joint_test_from_payload(payload["joint"]),
        )
    if kind == "different_models":
        return DifferentModelsComparison()
    if kind == "unparameterized":
        return UnparameterizedComparison()
    raise ValueError(f"unknown parameter comparison kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class ComparedProjection:
    """The projection difference, ``other − reference`` at the reference's
    rays after the compensation, fitted on the grid blocks either run's
    features cover. :func:`~vision_calibration.run_projection_difference`
    gives the whole map."""

    compensation: Compensation
    """How the other camera's frame was aligned: ``"rotation"`` or
    ``"none"``."""
    rotation_deg: float
    """The angle of the compensating rotation, degrees."""
    valid_nodes: int
    """Grid nodes where both cameras have a value."""
    fit_nodes: int
    """Grid nodes the rotation was fitted on and the ``*_fit_px``
    statistics are taken over: the covered region."""
    rms_fit_px: float
    """The root mean square difference over the fitted nodes, pixels."""
    max_fit_px: float
    """The largest difference over the fitted nodes, pixels."""
    rms_valid_px: float
    """The root mean square over every valid node, pixels: outside the
    covered region, an extrapolation of both models."""
    max_valid_px: float
    """The largest difference over every valid node, pixels."""
    status: ClassVar[Literal["compared"]] = "compared"

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "compensation": self.compensation,
            "rotation_deg": self.rotation_deg,
            "valid_nodes": self.valid_nodes,
            "fit_nodes": self.fit_nodes,
            "rms_fit_px": self.rms_fit_px,
            "max_fit_px": self.max_fit_px,
            "rms_valid_px": self.rms_valid_px,
            "max_valid_px": self.max_valid_px,
        }


@dataclass(frozen=True, slots=True)
class UnavailableProjection:
    """The projection difference was not computed."""

    reason: ProjectionUnavailable
    """Why: ``"invalid_image"``, ``"too_few_nodes"``, ``"singular"`` or
    ``"not_central"``."""
    status: ClassVar[Literal["unavailable"]] = "unavailable"

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status, "reason": self.reason}


ProjectionComparison: TypeAlias = ComparedProjection | UnavailableProjection
"""Where two calibrations of a camera project the same rays."""


def _projection_comparison_from_payload(payload: Mapping[str, Any]) -> ProjectionComparison:
    status = payload["status"]
    if status == "compared":
        return ComparedProjection(
            compensation=cast(Compensation, payload["compensation"]),
            rotation_deg=float(payload["rotation_deg"]),
            valid_nodes=int(payload["valid_nodes"]),
            fit_nodes=int(payload["fit_nodes"]),
            rms_fit_px=float(payload["rms_fit_px"]),
            max_fit_px=float(payload["max_fit_px"]),
            rms_valid_px=float(payload["rms_valid_px"]),
            max_valid_px=float(payload["max_valid_px"]),
        )
    if status == "unavailable":
        return UnavailableProjection(reason=cast(ProjectionUnavailable, payload["reason"]))
    raise ValueError(f"unknown projection comparison status: {status!r}")


@dataclass(frozen=True, slots=True)
class CameraDifference:
    """One camera both runs have."""

    id: str
    """The camera's id."""
    parameters: ParameterComparison
    """Its parameters side by side, when both runs use one camera model."""
    projection: ProjectionComparison
    """Where the two calibrations project the same rays."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CameraDifference:
        return cls(
            id=str(payload["id"]),
            parameters=_parameter_comparison_from_payload(payload["parameters"]),
            projection=_projection_comparison_from_payload(payload["projection"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parameters": self.parameters.to_payload(),
            "projection": self.projection.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class PoseDifference:
    """A pose in two runs."""

    label: str
    """The pose, its frames named by camera id: ``<camera>_se3_<reference>``
    for a camera's pose relative to the reference run's reference camera;
    ``gripper_se3_<reference>`` or ``<reference>_se3_base`` for the
    hand-eye."""
    rotation_deg: float
    """The angle of the rotation between the two, degrees."""
    translation_m: tuple[float, float, float]
    """The translations' difference, ``other − reference``, in the pose's
    target frame, metres."""
    translation_norm_m: float
    """Its length, metres."""
    tangent: tuple[float, float, float, float, float, float]
    """``Log(P_ref⁻¹ · P_other)`` as ``(ωx, ωy, ωz, vx, vy, vz)`` (radians,
    metres), in the pose's source frame."""
    delta_over_reference_sigma: float | None
    """The tangent's length in the reference's covariance,
    ``√(τᵀ Σ_ref⁻¹ τ)``. Not a test."""
    test: JointTest
    """The test of the difference, when the data relation supports one."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PoseDifference:
        t = _floats(payload["translation_m"])
        tau = _floats(payload["tangent"])
        return cls(
            label=str(payload["label"]),
            rotation_deg=float(payload["rotation_deg"]),
            translation_m=(t[0], t[1], t[2]),
            translation_norm_m=float(payload["translation_norm_m"]),
            tangent=(tau[0], tau[1], tau[2], tau[3], tau[4], tau[5]),
            delta_over_reference_sigma=_opt_float(payload.get("delta_over_reference_sigma")),
            test=_joint_test_from_payload(payload["test"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rotation_deg": self.rotation_deg,
            "translation_m": tuple(self.translation_m),
            "translation_norm_m": self.translation_norm_m,
            "tangent": tuple(self.tangent),
            "delta_over_reference_sigma": self.delta_over_reference_sigma,
            "test": self.test.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class BendDifference:
    """The bend of a laser's sheet in two runs. A plane without a bend counts
    as exactly flat."""

    reference_rad: float | None
    """The reference's bend, radians; ``None`` for a plane without one."""
    other_rad: float | None
    """The other run's bend, its plane's sign matched to the reference's
    normal, radians; ``None`` for a plane without one."""
    delta_rad: float
    """``other − reference``, radians."""
    over_reference_sigma: float | None
    """``delta_rad`` over the reference's σ of the bend. Not a test."""
    test: DifferenceTest
    """The test of the difference, when the data relation supports one;
    between two runs that both estimated a bend."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> BendDifference:
        return cls(
            reference_rad=_opt_float(payload.get("reference_rad")),
            other_rad=_opt_float(payload.get("other_rad")),
            delta_rad=float(payload["delta_rad"]),
            over_reference_sigma=_opt_float(payload.get("over_reference_sigma")),
            test=_difference_test_from_payload(payload["test"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "reference_rad": self.reference_rad,
            "other_rad": self.other_rad,
            "delta_rad": self.delta_rad,
            "over_reference_sigma": self.over_reference_sigma,
            "test": self.test.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class ShapeDifference:
    """The shape of a laser's sheet beyond its bend in two runs. A plane
    without a shape counts as having none to correct.

    Each run gives its shape over the fan its own lines covered, so the two
    lists of coefficients are not compared one by one, and the difference has
    no test."""

    reference_rad: tuple[float, ...] | None
    """The reference's coefficients of order 3 to 6, radians; ``None`` for a
    plane without a shape."""
    other_rad: tuple[float, ...] | None
    """The other run's, radians, over its own fan and to the side of its own
    normal; ``None`` for a plane without a shape."""
    rms_rad: float
    """The root mean square over the reference's fan (over the other's when
    the reference has no shape) of the difference of the two corrections
    toward the same points, radians: times the distance from the laser, how
    far apart they put the sheet."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ShapeDifference:
        def side(key: str) -> tuple[float, ...] | None:
            values = payload.get(key)
            return None if values is None else tuple(float(v) for v in values)

        return cls(
            reference_rad=side("reference_rad"),
            other_rad=side("other_rad"),
            rms_rad=float(payload["rms_rad"]),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "reference_rad": None if self.reference_rad is None else list(self.reference_rad),
            "other_rad": None if self.other_rad is None else list(self.other_rad),
            "rms_rad": self.rms_rad,
        }


@dataclass(frozen=True, slots=True)
class PlaneDifference:
    """A camera's laser plane in two runs, in the camera's frame."""

    camera: str
    """The camera's id."""
    normal_angle_deg: float
    """The angle between the two normals, degrees."""
    distance_reference_m: float
    """The reference's distance ``d`` of ``n · p + d = 0``, metres."""
    distance_other_m: float
    """The other run's distance, its plane's sign matched to the reference's
    normal, metres."""
    distance_delta_m: float
    """``other − reference``, metres."""
    distance_over_reference_sigma: float | None
    """``distance_delta_m`` over the reference's σ of ``d``. Not a test."""
    distance_test: DifferenceTest
    """The test of the distance difference, when the data relation supports
    one."""
    bend: BendDifference | None = None
    """The bends of the laser's sheet; ``None`` when neither plane has one."""
    shape: ShapeDifference | None = None
    """The shapes of the laser's sheet beyond its bend; ``None`` when neither
    plane has one."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PlaneDifference:
        bend = payload.get("bend")
        shape = payload.get("shape")
        return cls(
            camera=str(payload["camera"]),
            normal_angle_deg=float(payload["normal_angle_deg"]),
            distance_reference_m=float(payload["distance_reference_m"]),
            distance_other_m=float(payload["distance_other_m"]),
            distance_delta_m=float(payload["distance_delta_m"]),
            distance_over_reference_sigma=_opt_float(payload.get("distance_over_reference_sigma")),
            distance_test=_difference_test_from_payload(payload["distance_test"]),
            bend=None if bend is None else BendDifference.from_payload(bend),
            shape=None if shape is None else ShapeDifference.from_payload(shape),
        )

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "camera": self.camera,
            "normal_angle_deg": self.normal_angle_deg,
            "distance_reference_m": self.distance_reference_m,
            "distance_other_m": self.distance_other_m,
            "distance_delta_m": self.distance_delta_m,
            "distance_over_reference_sigma": self.distance_over_reference_sigma,
            "distance_test": self.distance_test.to_payload(),
        }
        if self.bend is not None:
            payload["bend"] = self.bend.to_payload()
        if self.shape is not None:
            payload["shape"] = self.shape.to_payload()
        return payload


@dataclass(frozen=True, slots=True)
class ConfigChange:
    """One setting where two configurations differ."""

    path: str
    """The setting, as a path into the configuration's JSON
    (``config.optimize.reprojection_loss``, ``config.camera.fix[2]``)."""
    reference: str | None
    """The reference's value as JSON text; ``None`` where it has none."""
    other: str | None
    """The other run's value as JSON text; ``None`` where it has none."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ConfigChange:
        reference, other = payload.get("reference"), payload.get("other")
        return cls(
            path=str(payload["path"]),
            reference=None if reference is None else str(reference),
            other=None if other is None else str(other),
        )

    def to_payload(self) -> dict[str, Any]:
        return {"path": self.path, "reference": self.reference, "other": self.other}


@dataclass(frozen=True, slots=True)
class DataOverlap:
    """What two runs' observations share. A feature is one target point (or
    laser pixel) of one camera in one image, identified by the image's
    content and its observed pixel."""

    shared_images: int
    """Images both runs used."""
    reference_only_images: int
    """Images only the reference used."""
    other_only_images: int
    """Images only the other run used."""
    shared_features: int
    """Features both runs used."""
    reference_only_features: int
    """Features only the reference used."""
    other_only_features: int
    """Features only the other run used."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DataOverlap:
        return cls(**{name: int(payload[name]) for name in _DATA_OVERLAP_FIELDS})

    def to_payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _DATA_OVERLAP_FIELDS}


_DATA_OVERLAP_FIELDS = (
    "shared_images",
    "reference_only_images",
    "other_only_images",
    "shared_features",
    "reference_only_features",
    "other_only_features",
)


@dataclass(frozen=True, slots=True)
class ExclusionChanges:
    """The exclusions that differ between two project runs, notes left out.
    Each side is an exclusion list as a project's dataset states it
    (``views``, ``images``, ``features``)."""

    reference_only: Exclusions
    """What only the reference left out."""
    other_only: Exclusions
    """What only the other run left out."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ExclusionChanges:
        return cls(
            reference_only=cast(Exclusions, dict(payload["reference_only"])),
            other_only=cast(Exclusions, dict(payload["other_only"])),
        )

    def to_payload(self) -> dict[str, Any]:
        return {"reference_only": dict(self.reference_only), "other_only": dict(self.other_only)}


@dataclass(frozen=True, slots=True)
class RunDifference:
    """One run against the reference."""

    run: int
    """The run's position in the comparison (1 for the first run after the
    reference)."""
    relation: DataRelation
    """How its observations relate to the reference's: the stated relation,
    or an :class:`OverlappingRelation` when the runs contradict it."""
    model_changes: list[str]
    """The cameras, by id, whose camera models differ between the runs."""
    config_changes: list[ConfigChange] | None
    """Where the two configurations differ; ``None`` when either run's
    configuration was not given."""
    cameras: list[CameraDifference]
    """Each camera both runs have, in the reference's camera order."""
    rig: list[PoseDifference]
    """Each camera's pose relative to the reference run's reference camera,
    for the cameras both runs have (a rig)."""
    handeye: PoseDifference | None
    """The hand-eye, expressed for the reference run's reference camera;
    ``None`` unless both runs calibrated one in the same mode."""
    laser_planes: list[PlaneDifference]
    """Each camera's laser plane, for the cameras both runs have one for."""
    unmatched_cameras: list[str]
    """The cameras of the run the reference does not have, and the
    reference's cameras it does not have, by id."""
    relation_refused: RelationRefusal | None = None
    """The stated relation the runs contradict, and why; ``None`` when the
    stated relation was used."""
    data: DataOverlap | None = None
    """What the two runs' observations share; ``None`` unless both runs
    recorded the content of the images they used (project runs)."""
    exclusion_changes: ExclusionChanges | None = None
    """The exclusions one run made and the other did not; ``None`` unless
    both are runs a project calibrated."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RunDifference:
        changes = payload.get("config_changes")
        handeye = payload.get("handeye")
        refused = payload.get("relation_refused")
        data = payload.get("data")
        exclusions = payload.get("exclusion_changes")
        return cls(
            run=int(payload["run"]),
            relation=_relation_from_payload(payload["relation"]),
            model_changes=_strs(payload["model_changes"]),
            config_changes=(
                None if changes is None else [ConfigChange.from_payload(c) for c in _items(changes)]
            ),
            cameras=[CameraDifference.from_payload(c) for c in _items(payload["cameras"])],
            rig=[PoseDifference.from_payload(p) for p in _items(payload["rig"])],
            handeye=None if handeye is None else PoseDifference.from_payload(handeye),
            laser_planes=[PlaneDifference.from_payload(p) for p in _items(payload["laser_planes"])],
            unmatched_cameras=_strs(payload["unmatched_cameras"]),
            relation_refused=None if refused is None else RelationRefusal.from_payload(refused),
            data=None if data is None else DataOverlap.from_payload(data),
            exclusion_changes=(
                None if exclusions is None else ExclusionChanges.from_payload(exclusions)
            ),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run": self.run,
            "relation": self.relation.to_payload(),
            "model_changes": list(self.model_changes),
            "config_changes": (
                None
                if self.config_changes is None
                else [c.to_payload() for c in self.config_changes]
            ),
            "cameras": [c.to_payload() for c in self.cameras],
            "rig": [p.to_payload() for p in self.rig],
            "handeye": None if self.handeye is None else self.handeye.to_payload(),
            "laser_planes": [p.to_payload() for p in self.laser_planes],
            "unmatched_cameras": list(self.unmatched_cameras),
        }
        # Absent from the payload when there is none.
        if self.relation_refused is not None:
            payload["relation_refused"] = self.relation_refused.to_payload()
        if self.data is not None:
            payload["data"] = self.data.to_payload()
        if self.exclusion_changes is not None:
            payload["exclusion_changes"] = self.exclusion_changes.to_payload()
        return payload


@dataclass(frozen=True, slots=True)
class RunComparison:
    """Runs side by side against the first, the reference: what
    :func:`~vision_calibration.compare_runs` returns."""

    runs: list[RunEvidence]
    """What each run says of itself, in the given order; the first is the
    reference."""
    differences: list[RunDifference]
    """Each run after the first against the reference, in run order."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RunComparison:
        return cls(
            runs=[RunEvidence.from_payload(r) for r in _items(payload["runs"])],
            differences=[RunDifference.from_payload(d) for d in _items(payload["differences"])],
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "runs": [r.to_payload() for r in self.runs],
            "differences": [d.to_payload() for d in self.differences],
        }


# ─── The runs compared ───────────────────────────────────────────────────────


@dataclass(slots=True)
class ComparedRun:
    """One run of :func:`~vision_calibration.compare_runs`: a calibration with
    the ids and image sizes of its cameras, and optionally the configuration
    it was calibrated with and how its observations relate to the
    reference's (the first run's).

    A mapping with the same keys is accepted wherever a ``ComparedRun`` is.
    """

    name: str
    """The name the comparison shows for the run (``run-003``, or any
    label)."""
    export: CalibrationExport | Mapping[str, Any]
    """The run's result (any workflow's export class), or its export JSON
    as a dict."""
    camera_ids: Sequence[str]
    """Each camera's id, in the export's camera order. Cameras are matched
    across runs by id, not by position."""
    image_sizes: Sequence[tuple[int, int]]
    """Each camera's image size ``(width, height)``, pixels, in the export's
    camera order."""
    config: CalibrationConfig | None = None
    """The configuration the run was calibrated with (its workflow's config,
    or a dataset-runner payload); when both runs of a difference have one,
    the difference lists the configuration changes."""
    relation: DataRelation | Mapping[str, Any] | None = None
    """How the run's observations relate to the reference's: it decides
    which test a difference gets, so it is stated, never guessed. ``None``
    is an :class:`UnknownRelation`. The reference itself has none."""

    def to_payload(self) -> dict[str, Any]:
        """The run as the native comparison reads it."""
        export = self.export
        export = export if isinstance(export, Mapping) else export.export
        if not export:
            raise ValueError(f"run {self.name!r} carries no export")
        config = _payload_or_none(self.config)
        if config is not None and "topology" not in config:
            # A workflow's own configuration: tag it with the export's workflow.
            config = {"topology": export["kind"], "config": config}
        return {
            "name": str(self.name),
            "export": dict(export),
            "camera_ids": [str(i) for i in self.camera_ids],
            "image_sizes": [[int(w), int(h)] for w, h in self.image_sizes],
            "config": config,
            "relation": _payload_or_none(self.relation),
        }


def _payload_or_none(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    return cast(dict[str, Any], value.to_payload())


def _compared_run_payload(run: ComparedRun | Mapping[str, Any]) -> dict[str, Any]:
    """A run of a comparison, a :class:`ComparedRun` or a mapping of its
    fields, as the native functions take it."""
    if isinstance(run, ComparedRun):
        return run.to_payload()
    return ComparedRun(
        name=run["name"],
        export=run["export"],
        camera_ids=run["camera_ids"],
        image_sizes=run["image_sizes"],
        config=run.get("config"),
        relation=run.get("relation"),
    ).to_payload()
