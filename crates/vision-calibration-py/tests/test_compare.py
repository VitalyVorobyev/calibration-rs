from __future__ import annotations

import unittest

import vision_calibration as vc
from _fixtures import planar_calibration_dataset

SIZE = (1280, 720)


def _run(name: str, views: int) -> dict:
    result = vc.planar_intrinsics.run_calibration(
        planar_calibration_dataset(views), vc.PlanarIntrinsicsConfig()
    )
    return {"name": name, "export": result, "camera_ids": ["cam"], "image_sizes": [SIZE]}


def _same_model(camera: vc.CameraDifference) -> vc.SameModelComparison:
    assert isinstance(camera.parameters, vc.SameModelComparison)
    return camera.parameters


class CompareRunsTest(unittest.TestCase):
    def test_two_runs_side_by_side(self) -> None:
        full, part = _run("full", 10), _run("part", 8)
        part["relation"] = vc.NestedRelation(smaller="other")
        comparison = vc.compare_runs([full, part])
        self.assertEqual([r.name for r in comparison.runs], ["full", "part"])
        evidence = comparison.runs[0]
        self.assertEqual(evidence.kind, "planar_intrinsics")
        self.assertIn(evidence.verdict, {"pass", "warn", "fail"})
        self.assertIsInstance(evidence.covariance, vc.CovarianceAvailable)
        self.assertEqual(evidence.cameras[0].id, "cam")
        self.assertEqual(evidence.cameras[0].views, 10)
        self.assertEqual(evidence.cameras[0].image_size, SIZE)
        difference = comparison.differences[0]
        # The 8 views are the first 8 of the 10: the stated relation holds.
        self.assertEqual(difference.relation, vc.NestedRelation(smaller="other"))
        self.assertIsNone(difference.relation_refused)
        camera = difference.cameras[0]
        parameters = _same_model(camera)
        fx = next(p for p in parameters.parameters if p.label == "fx")
        # Noise-free views: both runs recover the same camera.
        self.assertAlmostEqual(fx.delta, 0.0, places=4)
        self.assertIsInstance(fx.test, vc.NestedDifferenceTest)
        self.assertEqual(parameters.joint, vc.NoJointTest(reason="nested_joint"))
        projection = camera.projection
        assert isinstance(projection, vc.ComparedProjection)
        self.assertLess(projection.rms_fit_px, 1e-3)

    def test_the_payload_round_trips(self) -> None:
        a, b = _run("a", 10), _run("b", 9)
        b["relation"] = {"kind": "independent"}
        a["config"] = b["config"] = vc.PlanarIntrinsicsConfig()
        runs = [vc.compare._compared_run_payload(r) for r in (a, b)]
        options = {"compensation": "rotation", "grid_columns": 64}
        payload = vc._vision_calibration.compare_runs(runs, options)
        comparison = vc.compare_runs([a, b])
        self.assertEqual(comparison, vc.RunComparison.from_payload(payload))
        self.assertEqual(comparison.to_payload(), payload)
        # The optional keys, and the variants this capture does not reach.
        unavailable = vc.CovarianceUnavailable(reason="rank_deficient", reason_labels=["cx"])
        self.assertEqual(
            unavailable.to_payload(),
            {"status": "unavailable", "reason": {"kind": "rank_deficient", "unobservable": ["cx"]}},
        )
        self.assertEqual(
            vc.NoProjectionComparison(reason="singular").to_payload(),
            {"status": "unavailable", "reason": "singular"},
        )
        self.assertEqual(
            vc.IndependentJointTest(chi2=3.0, dof=6, p_value=0.8).to_payload(),
            {"kind": "independent", "chi2": 3.0, "dof": 6, "p_value": 0.8},
        )

    def test_a_contradicted_relation_is_refused(self) -> None:
        a, b = _run("a", 10), _run("b", 9)
        b["relation"] = {"kind": "independent"}
        difference = vc.compare_runs([a, b]).differences[0]
        self.assertEqual(difference.relation, vc.OverlappingRelation())
        self.assertEqual(
            difference.relation_refused,
            vc.RelationRefusal(stated=vc.IndependentRelation(), reason="shared_features"),
        )

    def test_without_a_relation_there_is_no_test(self) -> None:
        a = vc.ComparedRun(**_run("a", 10), config=vc.PlanarIntrinsicsConfig())
        b = vc.ComparedRun(**_run("b", 9), config=vc.PlanarIntrinsicsConfig())
        difference = vc.compare_runs([a, b]).differences[0]
        self.assertEqual(difference.relation, vc.UnknownRelation())
        self.assertEqual(difference.config_changes, [])
        for p in _same_model(difference.cameras[0]).parameters:
            self.assertEqual(p.test, vc.NoDifferenceTest(reason="unknown_relation"))

    def test_a_cameras_projection_difference_is_the_comparisons(self) -> None:
        a, b = _run("a", 10), _run("b", 8)
        summary = (
            vc.compare_runs([a, b], compensation="none", grid_columns=32)
            .differences[0]
            .cameras[0]
            .projection
        )
        assert isinstance(summary, vc.ComparedProjection)
        d = vc.run_projection_difference(
            vc.ComparedRun(**a), b, "cam", compensation="none", grid_columns=32
        )
        assert isinstance(d, vc.ProjectionDifference)
        self.assertEqual(d.grid.columns, 32)
        self.assertEqual(d.fit_nodes, summary.fit_nodes)
        self.assertEqual(d.valid_nodes, summary.valid_nodes)
        self.assertEqual(d.rms_fit_px, summary.rms_fit_px)
        self.assertEqual(d.max_valid_px, summary.max_valid_px)
        bare = dict(a, export=dict(a["export"].export))
        bare["export"]["diagnostics"] = dict(
            bare["export"]["diagnostics"], per_feature_residuals={"target": [], "laser": []}
        )
        self.assertEqual(vc.run_projection_difference(bare, bare, "cam"), "too_few_nodes")
        with self.assertRaises(ValueError):
            vc.run_projection_difference(a, b, "other")

    def test_rejects_bad_input(self) -> None:
        a = _run("a", 8)
        with self.assertRaises(ValueError):
            vc.compare_runs([])
        with self.assertRaises(ValueError):
            vc.compare_runs([a])
        with self.assertRaises(ValueError):
            vc.compare_runs([a, dict(a, camera_ids=["other"])])
        with self.assertRaises(ValueError):
            vc.compare_runs([dict(a, relation={"kind": "independent"}), a])


if __name__ == "__main__":
    unittest.main()
