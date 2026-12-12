import unittest

from outlieratlas.engine import LOFModel, fit


class OutlierAtlasTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[0.0], [0.1], [-0.1], [0.2], [-0.2], [0.05], [20.0]]

    def test_far_point_scores_above_local_cluster(self):
        model = fit(self.rows, ["value"], neighbors=2, contamination=0.15)
        normal = model.score([0.0])
        anomaly = model.score([20.0])
        self.assertGreater(anomaly.score, normal.score)
        self.assertTrue(anomaly.is_anomaly)

    def test_model_round_trip_and_dimension_check(self):
        model = fit(self.rows, ["value"], neighbors=2)
        restored = LOFModel.from_json(model.to_json())
        self.assertEqual(restored, model)
        with self.assertRaises(ValueError):
            restored.score([1.0, 2.0])

    def test_validates_parameters_and_finite_values(self):
        with self.assertRaises(ValueError):
            fit([[1], [2]], ["x"], neighbors=1)
        with self.assertRaises(ValueError):
            fit([[1], [2], [float("nan")]], ["x"], neighbors=1)


if __name__ == "__main__":
    unittest.main()
