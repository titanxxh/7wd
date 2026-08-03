import copy
import unittest

from tools.ai.check_gpu_inference_route import (
    GuideParityError,
    compare_search_traces,
    validate_search_parity,
)


class GpuInferenceRouteParityTest(unittest.TestCase):
    def setUp(self):
        self.trace = {
            "action": 106,
            "belief_hash": 14055978512315343142,
            "expanded_nodes": 256,
            "root_actions": [
                {
                    "action": 106,
                    "prior": 0.9201335899351709,
                    "search_prior": 0.9201335899351709,
                    "value_mean": 0.0,
                    "visits": 240,
                },
                {
                    "action": 197,
                    "prior": 0.07986641006482911,
                    "search_prior": 0.07986641006482911,
                    "value_mean": 0.0,
                    "visits": 16,
                },
            ],
            "search_contract": "release-search-v1",
        }

    def test_accepts_observed_cpu_gpu_rounding_with_exact_discrete_trace(self):
        gpu = copy.deepcopy(self.trace)
        gpu["root_actions"][0]["prior"] = 0.9201163652447591
        gpu["root_actions"][0]["search_prior"] = 0.9201163652447591
        gpu["root_actions"][1]["prior"] = 0.07988363475524086
        gpu["root_actions"][1]["search_prior"] = 0.07988363475524086

        maximum_delta = compare_search_traces(self.trace, gpu)

        self.assertAlmostEqual(maximum_delta, 1.7224690411761228e-5)

    def test_rejects_model_derived_float_above_tolerance(self):
        gpu = copy.deepcopy(self.trace)
        gpu["root_actions"][0]["prior"] += 2.0e-4

        with self.assertRaisesRegex(GuideParityError, "prior"):
            compare_search_traces(self.trace, gpu)

    def test_rejects_discrete_or_non_finite_drift(self):
        for path, value in [
            (("action",), 197),
            (("root_actions", 0, "visits"), 239),
            (("root_actions", 0, "prior"), float("nan")),
        ]:
            with self.subTest(path=path):
                gpu = copy.deepcopy(self.trace)
                target = gpu
                for component in path[:-1]:
                    target = target[component]
                target[path[-1]] = value
                with self.assertRaises(GuideParityError):
                    compare_search_traces(self.trace, gpu)

    def test_accepts_gpu_client_rounding_but_checks_client_contract(self):
        cpu = {"action": 106, "trace": self.trace}
        first_trace = copy.deepcopy(self.trace)
        first_trace["root_actions"][0]["prior"] -= 1.7e-5
        second_trace = copy.deepcopy(self.trace)
        second_trace["root_actions"][1]["search_prior"] += 1.8e-5
        reports = [
            {
                "action": 106,
                "decisions": 1,
                "ok": True,
                "root_actions": 2,
                "trace": first_trace,
                "visits": 256,
            },
            {
                "action": 106,
                "decisions": 1,
                "ok": True,
                "root_actions": 2,
                "trace": second_trace,
                "visits": 256,
            },
        ]

        differences = validate_search_parity(cpu, reports, simulations=256)

        self.assertAlmostEqual(differences["maximum_cpu_gpu"], 1.8e-5)
        self.assertAlmostEqual(differences["maximum_gpu_client"], 1.8e-5)
        reports[1]["visits"] = 255
        with self.assertRaisesRegex(GuideParityError, "client contract"):
            validate_search_parity(cpu, reports, simulations=256)


if __name__ == "__main__":
    unittest.main()
