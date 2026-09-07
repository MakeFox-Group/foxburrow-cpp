"""Host-only regression checks; all installer mutations use logged stand-ins."""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AuditRunnerTest(unittest.TestCase):
    def run_statuses(self, statuses):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            shutil.copyfile(ROOT / "scripts/audit/run_audit.sh", base / "run_audit.sh")
            (base / "tests").mkdir()
            for index, status in enumerate(statuses):
                (base / "tests" / f"test_1_{index}_fixture.sh").write_text(f"exit {status}\n")
            return subprocess.run(["bash", str(base / "run_audit.sh")], capture_output=True).returncode

    def test_aggregate_statuses(self):
        for statuses in [()] + [(s,) for s in (0, 1, 2, 3, 127, 139)] + list(itertools.product((0, 1, 2, 3, 127, 139), repeat=2)):
            expected = (2 if not statuses else 1 if any(s not in (0, 2, 3) for s in statuses)
                        else 2 if 2 in statuses else 3 if 3 in statuses else 0)
            with self.subTest(statuses=statuses):
                self.assertEqual(self.run_statuses(statuses), expected)


class InstallerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.log = self.base / "commands.log"
        self.prefix = self.base / "prefix"
        (self.prefix / "data").mkdir(parents=True)
        self.unit_dir = self.base / "units"
        (self.base / "foxburrow.service").write_text("[Service]\nExecStart=/usr/foxburrow/bin/foxburrowd\n")
        for command in ("id", "getent", "groupadd", "useradd", "chown", "systemctl"):
            script = self.bin / command
            script.write_text('''#!/bin/bash
command=${0##*/}
printf '%s %s\\n' "$command" "$*" >> "$FB_TEST_LOG"
if [[ "$FB_TEST_FAIL" == "$command" ]]; then echo "injected $command failure" >&2; exit 17; fi
case "$command" in
  id) if [[ "$#" == 1 ]]; then echo "$FB_TEST_UID"; else exit 1; fi ;;
  getent) exit 2 ;;
esac
''')
            script.chmod(0o755)

    def run_install(self, *, stage=False, fail="", uid="0", systemd=True):
        content = (ROOT / "cmake/post_install.cmake.in").read_text()
        substitutions = {
            "FB_USER": "fixture-user", "CMAKE_CURRENT_BINARY_DIR": str(self.base),
            "FB_SYSTEMD_UNIT_DIR": str(self.unit_dir), "FB_INSTALL_SYSTEMD_UNIT": "ON" if systemd else "OFF",
        }
        for key, value in substitutions.items():
            content = content.replace(f"@{key}@", value)
        script = self.base / "post_install.cmake"
        script.write_text(content)
        env = os.environ.copy()
        env.update(PATH=f"{self.bin}:{env['PATH']}", DESTDIR=str(self.base / "stage") if stage else "",
                   FB_TEST_LOG=str(self.log), FB_TEST_FAIL=fail, FB_TEST_UID=uid)
        return subprocess.run(["cmake", f"-DCMAKE_INSTALL_PREFIX={self.prefix}", "-P", str(script)], env=env, capture_output=True, text=True)

    def test_root_staging_never_invokes_host_commands(self):
        result = self.run_install(stage=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.unit_dir.exists())
        staged = self.base / "stage" / self.unit_dir.relative_to("/") / "foxburrow.service"
        self.assertEqual(staged.read_text(), (self.base / "foxburrow.service").read_text())

    def test_live_install_checks_each_required_command(self):
        for command in ("id", "getent", "groupadd", "useradd", "chown", "systemctl"):
            with self.subTest(command=command):
                result = self.run_install(fail=command)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"injected {command} failure", result.stderr)
                self.assertNotIn("unit installed;", result.stdout)

    def test_live_install_success(self):
        result = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = self.log.read_text()
        for command in ("groupadd", "useradd", "chown", "systemctl"):
            self.assertIn(command, commands)
        self.assertTrue((self.unit_dir / "foxburrow.service").is_file())

    def test_non_systemd_install_does_not_reload_or_write_unit(self):
        result = self.run_install(systemd=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("systemctl", self.log.read_text())
        self.assertFalse(self.unit_dir.exists())

    def test_unprivileged_install_skips_mutations(self):
        result = self.run_install(uid="1000")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.log.read_text(), "id -u\n")
        self.assertFalse(self.unit_dir.exists())

    def test_missing_unit_fails_staging(self):
        (self.base / "foxburrow.service").unlink()
        result = self.run_install(stage=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing configured unit", result.stderr)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
