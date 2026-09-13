#!/usr/bin/env python3
"""Run the linked lifetime checks after the complete change batch is built."""
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]

class JobLifetimeTest(unittest.TestCase):
    def test_lifetime_boundaries(self):
        executable = ROOT / 'build/job_lifetime_check'
        self.assertTrue(executable.is_file(), 'Build the job_lifetime_check target before running this check')
        subprocess.run([str(executable), '--config', str(ROOT / 'tests/job_lifetime.ini')],
                       check=True, timeout=90)

if __name__ == '__main__':
    unittest.main()
