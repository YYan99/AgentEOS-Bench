"""Independent case study for the paper's segmented pose time and full-time domain resource formulas."""

import unittest
from dataclasses import replace

from eos.environment.planning.rules import _transition_time, _resource_errors
from eos.environment.scenario.generator import config_for_profile
from tests.workflow_fixtures import tiny_problem


class PaperPhysicalFormulaTests(unittest.TestCase):
    def test_piecewise_transition_boundaries_and_three_axis_sum(self):
        instance = tiny_problem().snapshot
        instance.environment_config = {"transition_model": "three_axis_piecewise_static"}
        original = instance.candidates[0]
        before = replace(original, roll_deg=0, pitch_deg=0, yaw_deg=0)
        for delta, expected in ((0, 11.66), (10, 11.66), (30, 25), (60, 40), (90, 52), (120, 62)):
            after = replace(original, roll_deg=delta, pitch_deg=0, yaw_deg=0)
            self.assertAlmostEqual(_transition_time(instance, before, after), expected)
        after = replace(original, roll_deg=-10, pitch_deg=15, yaw_deg=-5)
        self.assertEqual(_transition_time(instance, before, after), 25)

    def test_agentad_fixed_transition_energy_and_no_orbit_reset(self):
        instance = tiny_problem().snapshot
        first = instance.candidates[0]
        second = replace(first, candidate_id=2, task_id="T2", orbit_index=2, window_start_s=40, window_end_s=80)
        instance.candidates = [replace(first, orbit_index=1), second]
        instance.tasks = [replace(instance.tasks[0], energy_wh=2, data_mb=1),
                          replace(instance.tasks[0], task_id="T2", energy_wh=2, data_mb=1)]
        instance.satellites = [replace(instance.satellites[0], energy_capacity_wh=4.5, storage_capacity_mb=10)]
        instance.environment_config = {'enable_energy_constraints': True, 'enable_storage_constraints': True,
            "resource_reset_per_orbit": False, "energy_model": "duration_plus_fixed_transition",
            "transition_energy_wh": 1, "maneuver_energy_wh_per_degree": 999}
        self.assertEqual(_resource_errors(instance, [1], {1: 0}), [])
        self.assertTrue(_resource_errors(instance, [1, 2], {1: 0, 2: 40}))
        instance.satellites = [replace(instance.satellites[0], energy_capacity_wh=5)]
        self.assertEqual(_resource_errors(instance, [1, 2], {1: 0, 2: 40}), [])

    def test_paper_resource_profiles_accumulate_over_planning_horizon(self):
        for profile in ("quality", "resource"):
            config = config_for_profile(profile)
            self.assertTrue(config["enable_energy_constraints"])
            self.assertFalse(config["resource_reset_per_orbit"])


if __name__ == "__main__":
    unittest.main()
