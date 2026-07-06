#!/usr/bin/env python3
"""Tests for `council doctor` (tools/doctor.py) — stdlib only.

Verifies each check returns a valid level + the aggregate exit-code contract
(FAIL → 1, WARN/OK → 0). Run: python3 test_doctor.py
"""
import unittest

import doctor


class TestChecks(unittest.TestCase):
    def test_every_check_returns_valid_triple(self):
        for fn in doctor.CHECKS:
            lvl, name, detail = fn()
            self.assertIn(lvl, (doctor.OK, doctor.WARN, doctor.FAIL, doctor.INFO))
            self.assertTrue(name and isinstance(name, str))
            self.assertIsInstance(detail, str)

    def test_python_check_passes_on_this_interpreter(self):
        # the suite only runs on >=3.12 interpreters
        self.assertEqual(doctor.check_python()[0], doctor.OK)

    def test_path_layer_resolves_in_repo(self):
        self.assertEqual(doctor.check_path_layer()[0], doctor.OK)

    def test_registry_parses(self):
        self.assertEqual(doctor.check_registry()[0], doctor.OK)


class TestExitContract(unittest.TestCase):
    def setUp(self):
        self._orig = doctor.CHECKS

    def tearDown(self):
        doctor.CHECKS = self._orig

    def test_fail_yields_exit_1(self):
        doctor.CHECKS = [lambda: (doctor.FAIL, "x", "boom")]
        self.assertEqual(doctor.main([]), 1)

    def test_warn_only_yields_exit_0(self):
        doctor.CHECKS = [lambda: (doctor.WARN, "x", "meh"),
                         lambda: (doctor.OK, "y", "fine")]
        self.assertEqual(doctor.main([]), 0)

    def test_all_ok_yields_exit_0(self):
        doctor.CHECKS = [lambda: (doctor.OK, "y", "fine")]
        self.assertEqual(doctor.main([]), 0)


if __name__ == "__main__":
    unittest.main()
