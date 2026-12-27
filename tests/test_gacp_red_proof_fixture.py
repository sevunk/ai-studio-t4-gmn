"""Throwaway red-CI proof fixture for GaCP Lite G0.

This test fails on purpose to prove the pull-request CI goes red when a
regression fails. It lives only on the throwaway red-proof branch/PR and
must never be merged into main or infra/gacp-lite.
"""
import unittest


class TestGaCPRedProofFixture(unittest.TestCase):
    def test_deliberate_failure_proves_ci_goes_red(self):
        self.fail("Deliberate GaCP Lite red-CI proof failure (throwaway fixture)")


if __name__ == "__main__":
    unittest.main()
