"""Compile disposable warning fixtures using the repository's compiler policy."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NVCC = Path('/usr/local/cuda/bin/nvcc')
CXX = shutil.which('g++-15') or shutil.which('g++')


class WarningPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.has_cuda = NVCC.is_file()
        languages = 'CXX CUDA' if cls.has_cuda else 'CXX'
        (cls.base / 'CMakeLists.txt').write_text(f'''cmake_minimum_required(VERSION 3.27)
project(warning_policy LANGUAGES {languages})
include("{ROOT / 'cmake/Warnings.cmake'}")
if(TEST_DEVELOPER_WARNING)
  message(AUTHOR_WARNING "fixture developer warning")
endif()
if(TEST_DEPRECATION_WARNING)
  message(DEPRECATION "fixture deprecation warning")
endif()
add_library(cxx_fixture OBJECT fixture.cpp)
if(TEST_CXX_WARNING)
  target_compile_definitions(cxx_fixture PRIVATE FIXTURE_WARNING)
endif()
'''+('''add_library(cuda_fixture OBJECT fixture.cu)
if(TEST_CUDA_WARNING)
  target_compile_definitions(cuda_fixture PRIVATE FIXTURE_WARNING)
endif()
''' if cls.has_cuda else ''))
        (cls.base / 'fixture.cpp').write_text('''int fixture() {
#ifdef FIXTURE_WARNING
    int unused_local;
#endif
    return 0;
}
''')
        (cls.base / 'fixture.cu').write_text('''__global__ void fixture() {
#ifdef FIXTURE_WARNING
    int unused_device_local;
#endif
}
''')

    def configure(self, build, option):
        args = ['cmake', '-S', str(self.base), '-B', str(build), '-G', 'Ninja', f'-DCMAKE_CXX_COMPILER={CXX}']
        if self.has_cuda:
            args += [f'-DCMAKE_CUDA_COMPILER={NVCC}', f'-DCMAKE_CUDA_HOST_COMPILER={CXX}', '-DCMAKE_CUDA_ARCHITECTURES=86-real']
        if option:
            args += [f'-D{option}=ON']
        return subprocess.run(args, capture_output=True, text=True)

    def check_build(self, option, target, warning):
        build = self.base / ('build-' + (option or 'clean'))
        result = self.configure(build, option)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = subprocess.run(['cmake', '--build', str(build), '--target', target], capture_output=True, text=True)
        if warning:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('unused', result.stdout + result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_clean_build(self):
        self.check_build('', 'all', False)

    def test_cxx_warning_fails(self):
        self.check_build('TEST_CXX_WARNING', 'cxx_fixture', True)

    def test_cuda_device_warning_fails(self):
        if not self.has_cuda:
            self.skipTest('CUDA toolkit unavailable')
        self.check_build('TEST_CUDA_WARNING', 'cuda_fixture', True)

    def test_cmake_warnings_fail(self):
        for option in ('TEST_DEVELOPER_WARNING', 'TEST_DEPRECATION_WARNING'):
            with self.subTest(option=option):
                result = self.configure(self.base / option, option)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('fixture', result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
