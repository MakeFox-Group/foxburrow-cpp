#!/usr/bin/env python3
"""Host-only lifetime regression probes against production method bodies.

The real Job declaration and OwnedTasks implementation are compiled. GPU model
interfaces and queue telemetry are replaced by inert fixtures; selected Job and
WorkQueue method bodies are copied verbatim, so no CUDA context is created.
This does not replace compiling/linking the complete daemon. Set SANITIZE to
address, undefined, or thread when the corresponding compiler runtime exists.
"""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def method(source: str, signature: str) -> str:
    start = source.index(signature)
    end = source.index("\n}", start) + 2
    return source[start:end] + "\n"


class JobLifetimeTest(unittest.TestCase):
    def test_lifetime_boundaries(self):
        with tempfile.TemporaryDirectory(prefix="foxburrow-job-lifetime-") as td:
            tmp = Path(td)
            inc = tmp / "foxburrow"
            inc.mkdir()
            stubs = {
                "job_params.hpp": "",
                "gpu.hpp": "namespace foxburrow { class Gpu; }",
                "lane.hpp": "namespace foxburrow { class Lane; }",
                "model_family.hpp": "namespace foxburrow { enum class ModelFamily { SDXL }; }",
                "model.hpp": '#include <string>\nnamespace foxburrow { struct ModelRef { std::string label; }; }',
                "pipeline.hpp": "namespace foxburrow { struct GenerateParams {}; }",
                "urgency.hpp": "namespace foxburrow { enum class ServiceTier { Premium, Free }; }",
            }
            for name, text in stubs.items():
                (inc / name).write_text("#pragma once\n" + text + "\n")
            job = (ROOT / "src/job.cpp").read_text()
            queue = (ROOT / "src/work_queue.cpp").read_text()
            driver = (ROOT / "src/scheduler_driver.cpp").read_text()
            parts = [(ROOT / "tests/job_lifetime_fixture.hpp").read_text()]
            # The first helper and every base-Job method, excluding GPU subclasses.
            start = job.index("namespace {\nstd::uint64_t next_job_attempt()")
            end = job.index("// ============================================================================", start)
            parts.append(job[start:end])
            for signature in (
                "void WorkQueue::submit(",
                "std::shared_ptr<Job> WorkQueue::get_job_for_stage(",
                "void WorkQueue::on_stage_job_complete(",
                "void WorkQueue::on_job_complete(",
                "void WorkQueue::on_job_failed(",
                "bool WorkQueue::release_result(",
            ):
                parts.append(method(queue, signature))
            for signature in (
                "void SchedulerDriver::stop(",
                "bool SchedulerDriver::try_begin_warm(",
                "void SchedulerDriver::end_warm(",
                "void SchedulerDriver::wake(",
            ):
                parts.append(method(driver, signature))
            parts.append("} // namespace foxburrow\n")
            parts.append((ROOT / "tests/job_lifetime_test.cpp").read_text())
            cpp = tmp / "probe.cpp"
            cpp.write_text("\n".join(parts))
            exe = tmp / "probe"
            command = [os.environ.get("CXX", "g++"), "-std=c++20", "-pthread", "-O1", "-g",
                       "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-I", str(tmp),
                       "-I", str(ROOT / "include"), str(cpp), "-o", str(exe)]
            if os.environ.get("SANITIZE"):
                command.extend(["-fsanitize=" + os.environ["SANITIZE"], "-fno-omit-frame-pointer"])
            subprocess.run(command, check=True, timeout=90)
            subprocess.run([str(exe)], check=True, timeout=90)


if __name__ == "__main__":
    unittest.main()
