import unittest

from gcm_reference import CompiledRBF, Example, GatedCellManifold


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [Example("warm", (0.0,), 1.0),
                     Example("neutral", (1.0,), 0.0),
                     Example("cool", (2.0,), -1.0)]

    def test_old_weights_freeze_and_new_gate_learns(self):
        model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.0)
        model.fit_one(self.rows[0])
        old_weights = model.weights
        old_probe = model.predict((0.0,))
        model.fit_one(self.rows[1])
        self.assertEqual(model.weights[0], old_weights[0])
        self.assertEqual(model.weights[1], 0.0)
        self.assertNotEqual(model.predict((1.0,)), 0.0)  # overlap from warm gate
        model.fit_one(self.rows[2])
        self.assertEqual(model.weights, (1.0, 0.0, -1.0))
        self.assertAlmostEqual(model.predict((0.0,)), old_probe)

    def test_base_is_unmodified_and_radius_is_exact(self):
        calls = []
        def base(x):
            calls.append(tuple(x))
            return 7.0
        model = GatedCellManifold(base, sigma=0.5, radius=1.0)
        model.fit_one(Example("a", (0.0,), 8.0))
        self.assertAlmostEqual(model.predict((0.0,)), 8.0)
        self.assertEqual(model.correction((1.01,)), 0.0)
        self.assertEqual(model.predict((1.01,)), 7.0)
        self.assertTrue(calls)

    def test_address_code_has_hard_radius_and_overlap(self):
        model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.0)
        model.fit(self.rows)
        code = model.encode((0.5,))
        self.assertEqual(code[0], code[1])
        self.assertEqual(code[2], 0.0)
        self.assertAlmostEqual(model.predict((0.5,)), 0.6065306597)

    def test_withdrawal_preserves_survivors_without_replay(self):
        model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.0)
        model.fit(self.rows)
        survivor_weights = (model.weights[1], model.weights[2])
        model.withdraw("warm")
        self.assertEqual(model.weights, survivor_weights)
        self.assertEqual(model.centers, ((1.0,), (2.0,)))
        self.assertEqual(model.predict((0.0,)), 0.0)

    def test_compiled_rbf_matches_one_hot_gate_values_at_centers(self):
        model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.0)
        model.fit(self.rows)
        fn = CompiledRBF.compile(model)
        for center, weight in zip(model.centers, model.weights):
            self.assertAlmostEqual(fn.predict(center), weight, places=7)
        self.assertFalse(hasattr(fn, "gates"))
        self.assertEqual(fn.predict((4.1,)), 0.0)

    def test_contrasting_overlap_case_changes_compiled_weights(self):
        rows = [Example("north", (0.0,), 1.0),
                Example("middle", (1.0,), 0.4),
                Example("south", (2.0,), -1.0)]
        model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.35)
        model.fit(rows)
        compiled = CompiledRBF.compile(model)
        self.assertEqual(model.weights, (1.0, 0.4, -1.0))
        self.assertEqual(len(set(model.weights)), 3)
        self.assertNotEqual(compiled.coefficients, model.weights)
        for center, weight in zip(model.centers, model.weights):
            self.assertAlmostEqual(compiled.predict(center), weight, places=7)
        self.assertNotAlmostEqual(model.predict(model.centers[0]), model.weights[0], places=3)
        self.assertNotAlmostEqual(compiled.predict((0.5,)), model.predict((0.5,)), places=3)
        self.assertNotEqual(model.encode((3.35,))[-1], 0.0)  # inclusive radius boundary
        self.assertEqual(model.encode((3.350001,))[-1], 0.0)
        self.assertEqual(compiled.predict((3.350001,)), 0.0)


if __name__ == "__main__":
    unittest.main()
