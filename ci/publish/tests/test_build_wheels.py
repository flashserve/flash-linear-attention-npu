import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import build_env
import build_wheels
import prepare_publish_dependencies as prep
from build_env import supported_torch


class DailyImageTests(unittest.TestCase):
    def test_native_cpu_build_pairs(self):
        for cpu in ("aarch64", "x86_64"):
            self.assertTrue(supported_torch(cpu, "2.12.0+cpu", "2.12.0"))
            self.assertFalse(supported_torch(cpu, "2.12.0+cpu", "2.7.1.post5"))
        self.assertTrue(supported_torch("aarch64", "2.7.1", "2.7.1.post5"))
        self.assertFalse(supported_torch("x86_64", "2.7.1", "2.7.1.post5"))


@unittest.skipUnless(shutil.which('nproc') and shutil.which('bash'), 'Requires Linux build tools')
class BuildParallelismTests(unittest.TestCase):
    def test_default_uses_all_available_cpus_and_respects_explicit_job_count(self):
        env = dict(os.environ, OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1', MAX_JOBS='1', OPS_CPU_NUMBER='1')
        env.pop('FLA_PKG_BUILD_JOBS', None)
        available = subprocess.check_output(
            ['env', '-u', 'OMP_NUM_THREADS', '-u', 'OMP_THREAD_LIMIT', 'nproc'], text=True).strip()
        show = 'echo "$FLA_NPU_BUILD_ARGS $OPS_CPU_NUMBER $CMAKE_BUILD_PARALLEL_LEVEL $MAX_JOBS $MAKEFLAGS"'
        for override in (None, '7'):
            if override:
                env['FLA_PKG_BUILD_JOBS'] = override
            n = override or available
            output = subprocess.check_output(
                ['bash', '-ec', build_wheels.BUILD_PARALLELISM + show], env=env, text=True)
            self.assertEqual(output.splitlines()[-1], f'-j{n} {n} {n} {n} -j{n}')

    def test_invalid_job_count_fails_before_build(self):
        for jobs in ('0', '-2', 'auto'):
            result = subprocess.run(['bash', '-ec', build_wheels.BUILD_PARALLELISM],
                                    env=dict(os.environ, FLA_PKG_BUILD_JOBS=jobs), capture_output=True)
            self.assertEqual(result.returncode, 2)


class SharedImageBuildTests(unittest.TestCase):
    def exercise(self, build_rc=0, cleanup_fails=False, arch='arm'):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, wheels = root / 'repo', root / 'wheels'
            repo.mkdir()
            calls, build_calls = [], []

            def docker(argv, **kwargs):
                calls.append(argv)
                if argv[:3] == ['docker', 'image', 'inspect']:
                    return subprocess.CompletedProcess(argv, 0, json.dumps([{'Id': 'sha256:immutable-ci-id'}]), '')
                if cleanup_fails:
                    raise subprocess.CalledProcessError(1, argv)
                return subprocess.CompletedProcess(argv, 0)

            def build(argv, *args, **kwargs):
                build_calls.append(argv)
                if not build_rc:
                    (wheels / 'flash_linear_attention_npu_a5-0.dev20261113+main.7065b0c-py3-none-manylinux_2_34_aarch64.whl').touch()
                return build_rc

            with patch.object(build_wheels.platform, 'machine', return_value=build_wheels.ARCH_TO_WHEEL[arch]), \
                 patch.object(build_wheels, 'docker_image', return_value='shared-ci:mutable'), \
                 patch.object(build_wheels.os, 'getuid', return_value=1000, create=True), \
                 patch.object(build_wheels.os, 'getgid', return_value=1000, create=True), \
                 patch.object(build_wheels, 'clean_build_state'), \
                 patch.object(build_wheels, 'wheel_check_version_args', return_value=''), \
                 patch.object(build_wheels.subprocess, 'run', side_effect=docker), \
                 patch.object(build_wheels, 'run_logged', side_effect=build):
                if cleanup_fails:
                    with self.assertRaises(subprocess.CalledProcessError):
                        build_wheels.build_local(repo, 'ascend950', wheels, root / 'log', arch='arm')
                elif build_rc:
                    with self.assertRaises(RuntimeError):
                        build_wheels.build_local(repo, 'ascend950', wheels, root / 'log', arch='arm')
                else:
                    result = build_wheels.build_local(repo, 'ascend950', wheels, root / 'log', arch=arch)
                    self.assertEqual(len(result), 1)
            self.assertIn('sha256:immutable-ci-id', build_calls[0])
            self.assertNotIn('shared-ci:mutable', build_calls[0])
            self.assertNotIn('--cpus', build_calls[0])
            self.assertNotIn('--cpuset-cpus', build_calls[0])
            command = build_calls[0][-1]
            self.assertLess(command.index(build_wheels.BUILD_PARALLELISM), command.index('scripts/build_wheel.py'))
            self.assertEqual(build_calls[0][build_calls[0].index('--user') + 1], '0:0')
            source = '/workspace/daily-src'
            self.assertIn(f'{repo}:{source}', build_calls[0])
            self.assertIn(f'cd {source}\n', build_calls[0][-1])
            self.assertIn(f'--repo {source}', build_calls[0][-1])
            self.assertTrue(build_wheels.HELPER.is_file())
            self.assertIn(f'{build_wheels.HELPER}:/workspace/prepare_ci_dependencies.py:ro', build_calls[0])
            for cmd in (build_calls[0], calls[-1]):
                self.assertNotIn('/workspace/repo', ' '.join(cmd))
                self.assertNotIn('--device', cmd)
            self.assertEqual(calls[-1][-2:], [source, '/workspace/pkg-out'])
            self.assertIn('-Rh', calls[-1])
            self.assertIn('sha256:immutable-ci-id', calls[-1])
            return build_calls[0], calls[-1]

    def test_daily_seed_only_mounted_read_only_for_cached_builds(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLA_PKG_RUN_ROOT=tmp, FLA_PKG_BUILD_TYPE='daily',
                CI_SEED_THIRD_PARTY='true', FLA_PKG_NO_CACHE='0'):
            seed = Path(tmp) / 'cache/third_party'
            mount = f'{seed}:/opt/fla-ci/third_party:ro'
            self.assertNotIn(mount, self.exercise()[0])
            self.assertFalse(seed.exists())
            seed.mkdir(parents=True)
            for arch in ('arm', 'x86'):
                build, cleanup = self.exercise(arch=arch)
                self.assertEqual(build.count(mount), 1)
                self.assertEqual(build[build.index(mount) - 1], '-v')
                self.assertNotIn(mount, cleanup)
                self.assertNotIn('--fresh', build[-1])
            for override in ({'FLA_PKG_BUILD_TYPE': 'release'}, {'FLA_PKG_NO_CACHE': '1'},
                             {'CI_SEED_THIRD_PARTY': 'false'}):
                with self.subTest(override=override), patch.dict(os.environ, override):
                    build, _ = self.exercise()
                    self.assertNotIn(mount, build)
                    self.assertEqual('--fresh' in build[-1], 'FLA_PKG_BUILD_TYPE' not in override)

    def test_success_restores_ownership_using_pinned_image(self):
        self.exercise()

    def test_compile_failure_still_restores_ownership(self):
        self.exercise(build_rc=1)

    def test_ownership_failure_is_not_reported_as_success(self):
        self.exercise(cleanup_fails=True)


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.out = self.root / "out"
        (self.repo / "cmake/third_party").mkdir(parents=True)
        (self.repo / "scripts/tools").mkdir(parents=True)
        self.pins = {}
        for name in ("catlass", "opbase"):
            origin = self.root / name
            origin.mkdir()
            git(origin, "init", "-q")
            git(origin, "config", "user.email", "test@localhost")
            git(origin, "config", "user.name", "test")
            marker = origin / ("include/catlass/catlass.hpp" if name == "catlass" else "marker.txt")
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("fixture")
            git(origin, "add", ".")
            git(origin, "commit", "-qm", "fixture")
            self.pins[name] = git(origin, "rev-parse", "HEAD")
        (self.repo / "cmake/third_party/catlass.cmake").write_text(
            f'set(CATLASS_VENDOR_GIT_REPOSITORY "{self.root / "catlass"}")\n'
            f'set(CATLASS_VENDOR_GIT_TAG "{self.pins["catlass"]}" CACHE STRING "pin")\n')
        (self.repo / "cmake/third_party/opbase.cmake").write_text(
            f'set(OPBASE_TAG_ID {self.pins["opbase"]})\nGIT_REPOSITORY "{self.root / "opbase"}"\n')
        self.archive = self.root / "lib-1.tar.gz"
        with tarfile.open(self.archive, "w:gz") as bundle:
            info = tarfile.TarInfo("lib/header.h")
            info.size = 5
            bundle.addfile(info, io.BytesIO(b"hello"))
        (self.repo / "scripts/tools/third_lib_download.py").write_text(f"my_urls = {[self.archive.as_uri()]!r}")
        (self.repo / "scripts/tools/prepare_offline_bundle.py").write_text(f"_ARCHIVES = {[self.archive.name]!r}")
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "test@localhost")
        git(self.repo, "config", "user.name", "test")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "fixture")

    def tearDown(self):
        self.tmp.cleanup()

    def run_prepare(self, fresh=False, seed=None):
        return prep.prepare(self.repo, self.out, seed, fresh)

    def test_complete_set_reused_and_fresh_mode_downloads_once(self):
        first = self.run_prepare()
        self.assertEqual(first["archives"][0]["source"], "download")
        with patch.object(prep.compat, "fetch", side_effect=AssertionError("unexpected Git fetch")), \
             patch.object(prep.urllib.request, "urlopen", side_effect=AssertionError("unexpected download")):
            second = self.run_prepare()
        self.assertTrue(all(x["source"] == "cache" for x in second["git"] + second["archives"]))
        with patch.object(prep.compat, "fetch", wraps=prep.compat.fetch) as fetch, \
             patch.object(prep.urllib.request, "urlopen", wraps=prep.urllib.request.urlopen) as download:
            third = self.run_prepare(fresh=True)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(download.call_count, 1)
        self.assertTrue(all(x["source"] == "download" for x in third["git"] + third["archives"]))

    def test_wrong_git_seed_and_corrupt_archive_replaced(self):
        seed = self.root / "seed"
        seed.mkdir()
        shutil.copytree(self.root / "catlass", seed / "catlass")
        git(seed / "catlass", "commit", "--allow-empty", "-qm", "wrong revision")
        self.run_prepare(seed=seed)
        cached = self.repo / "third_party/pkg" / self.archive.name
        cached.write_bytes(b"corrupt")
        result = self.run_prepare(seed=seed)
        self.assertEqual(result["archives"][0]["source"], "download")
        self.assertEqual(git(self.repo / "third_party/catlass", "rev-parse", "HEAD"), self.pins["catlass"])

    def test_clean_build_reuses_only_verified_seed_entries(self):
        self.run_prepare()
        seed = self.root / "seed"
        (self.repo / "third_party").rename(seed)
        with patch.object(prep.compat, "fetch", side_effect=AssertionError("unexpected Git fetch")), \
             patch.object(prep.urllib.request, "urlopen", side_effect=AssertionError("unexpected download")):
            for _ in range(2):
                build_wheels.clean_build_state(self.repo)
                result = self.run_prepare(seed=seed)
                self.assertTrue(all(x["source"] == "cache" for x in result["git"] + result["archives"]))
        build_wheels.clean_build_state(self.repo)
        git(seed / "catlass", "config", "user.email", "test@localhost")
        git(seed / "catlass", "config", "user.name", "test")
        git(seed / "catlass", "commit", "--allow-empty", "-qm", "old pin")
        old_pin = git(seed / "catlass", "rev-parse", "HEAD")
        archive = seed / "pkg" / self.archive.name
        archive.write_bytes(b"corrupt")
        result = self.run_prepare(seed=seed)
        self.assertEqual({d["name"]: d["source"] for d in result["git"]},
                         {"catlass": "download", "opbase": "cache"})
        self.assertEqual(result["archives"][0]["source"], "download")
        self.assertEqual(git(seed / "catlass", "rev-parse", "HEAD"), old_pin)
        self.assertEqual(archive.read_bytes(), b"corrupt")

    def test_partial_failure_keeps_previous_complete_set(self):
        self.run_prepare()
        before = (self.repo / "third_party" / prep.REPORT).read_bytes()
        with patch.object(prep.urllib.request, "urlopen", side_effect=OSError("offline")), \
             patch.object(prep.time, "sleep"):
            with self.assertRaises(OSError):
                self.run_prepare(fresh=True)
        self.assertEqual((self.repo / "third_party" / prep.REPORT).read_bytes(), before)

    def test_old_opbase_declaration_uses_toolkit_api(self):
        path = self.repo / "cmake/third_party/opbase.cmake"
        new = "f" * 40
        path.write_text(f"set(OPBASE_LEGACY_TAG_ID {self.pins['opbase']})\n"
                        f"set(OPBASE_CONST_API_TAG_ID {new})\n"
                        f'GIT_REPOSITORY "{self.root / "opbase"}"\n')
        toolkit = self.root / "cann"
        header = toolkit / (prep.platform.machine() + "-linux/pkg_inc/op_common/atvoss/elewise/elewise_tiling.h")
        with patch.dict(os.environ, {"ASCEND_HOME_PATH": str(toolkit)}):
            self.assertEqual(prep.git_requirements(self.repo, prep.compat)[1].revision, self.pins["opbase"])
            header.parent.mkdir(parents=True)
            header.write_text("int64_t GetBlockDim() const;")
            self.assertEqual(prep.git_requirements(self.repo, prep.compat)[1].revision, new)

    def test_normal_entrypoints_have_one_preparation_step(self):
        for fresh in ("0", "1"):
            with patch.dict(os.environ, {"FLA_PKG_NO_CACHE": fresh, "CI_SEED_THIRD_PARTY": "true"}):
                command = build_wheels.dependency_preparation_command()
                self.assertEqual(command.count("prepare_publish_dependencies.py"), 1)
                self.assertEqual("--fresh" in command, fresh == "1")

    def test_next_soc_clears_all_previous_build_outputs(self):
        for name in ("build", "build_out", "output", "third_party"):
            (self.repo / name).mkdir()
            (self.repo / name / "old-platform-result").touch()
        build_wheels.clean_build_state(self.repo)
        for name in ("build", "build_out", "output", "third_party"):
            self.assertFalse((self.repo / name).exists())


FLUSH_ERROR = ("fatal: could not read Username for 'https://github.com': "
               "terminal prompts disabled\nfatal: expected flush after ref listing")


class ReleaseVersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'fla').mkdir()
        self.file = self.root/'fla/__init__.py'

    def test_matching_dev0_changes_only_version_and_is_idempotent(self):
        before = '__version__ = "26.10.0.dev0"  # marker\nOTHER = 1\n'
        self.file.write_text(before)
        self.assertEqual(build_wheels.prepare_release_version(self.root, '26.10.0'), '26.10.0.dev0')
        self.assertEqual(self.file.read_text(), before.replace('26.10.0.dev0', '26.10.0'))
        self.assertEqual(build_wheels.prepare_release_version(self.root, '26.10.0'), '26.10.0')

    def test_reject_other_release_prerelease_and_ambiguous_markers(self):
        for version in ('26.9.1.dev0', '26.11.0.dev0', '26.10.0.dev1', '26.10.0rc1', '26.10.0+foo'):
            with self.subTest(version=version):
                before = f"__version__ = '{version}'\n"
                self.file.write_text(before)
                with self.assertRaises(RuntimeError):
                    build_wheels.prepare_release_version(self.root, '26.10.0')
                self.assertEqual(self.file.read_text(), before)
        self.file.write_text('__version__ = "26.10.0.dev0"\n__version__ = "26.10.0.dev0"\n')
        with self.assertRaises(RuntimeError):
            build_wheels.prepare_release_version(self.root, '26.10.0')

    def test_reject_nonformal_target(self):
        self.file.write_text('__version__ = "26.10.0.dev0"\n')
        with self.assertRaises(RuntimeError):
            build_wheels.prepare_release_version(self.root, '26.10.0.dev0')


class InstallGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wheel = self.root / 'flash_linear_attention_npu_a2-0.dev20261126+main.abcdef0-py3-none-manylinux_2_34_aarch64.whl'
        self.wheel.write_bytes(b'fixture')

    def test_cache_has_to_match_the_official_wheel_for_this_cpu(self):
        for arch, digest in build_env.CPU_SHA256.items():
            remote = build_env.cpu_requirement(arch, self.root)
            self.assertIn("https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.12.0%2Bcpu-", remote)
            self.assertTrue(remote.endswith("#sha256=" + digest))
            path = self.root / f"torch-2.12.0+cpu-cp312-cp312-manylinux_2_28_{arch}.whl"
            path.touch()
            self.assertEqual(build_env.cpu_requirement(arch, self.root),
                             f"torch @ {path.as_uri()}#sha256={digest}")
            hashes = {"sha256": digest}
            info = {"url": path.as_uri(), "archive_info": {"hashes": hashes}}
            record = {"metadata": {"name": "torch", "version": "2.12.0+cpu"}, "download_info": info}
            with patch.object(build_env.platform, "machine", return_value=arch):
                build_env.validate_report({"install": [record]}, build_env.PINS)
                info["url"] = remote.split(" @ ")[1]
                build_env.validate_report({"install": [record]}, build_env.PINS)
                with patch.dict(info, url=info["url"].replace("mirrors.aliyun.com", "example.invalid")):
                    with self.assertRaisesRegex(RuntimeError, "mirror"):
                        build_env.validate_report({"install": [record]}, build_env.PINS)
                hashes["sha256"] = "0" * 64
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    build_env.validate_report({"install": [record]}, build_env.PINS)
                info["url"] = path.as_uri()
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    build_env.validate_report({"install": [record]}, build_env.PINS)

    def test_cpu_install_uses_same_pins_for_resolution_and_install(self):
        report = self.root / 'plan.json'
        report.write_text(json.dumps({'install': []}))
        commands = []

        def run(command, **kwargs):
            if '--constraint' in command:
                path = Path(command[command.index('--constraint') + 1])
                self.assertEqual(path.read_text().splitlines(),
                                 [f'{name}=={version}' for name, version in build_env.PINS.items()])
                commands.append(path)

        with patch('sys.platform', 'linux'), patch('sys.version_info', (3, 12)), patch('sys.prefix', 'venv'), \
                patch.object(build_env.platform, 'machine', return_value='aarch64'), \
                patch.object(build_env.metadata, 'distributions', return_value=[]), \
                patch.object(build_env, 'validate_report', return_value={}), \
                patch.object(build_env.subprocess, 'run', side_effect=run), \
                patch.object(build_env.subprocess, 'check_output', return_value=json.dumps(build_env.EXPECTED_RUNTIME)):
            build_env.install(self.wheel, report)
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0], commands[1])
        self.assertFalse(commands[0].exists())
        self.assertEqual(json.loads((self.root / 'plan-runtime.json').read_text()), build_env.EXPECTED_RUNTIME)

    def test_daily_dependency_profile_tracks_requirements_abi_pins_and_sources(self):
        def profile(requirement='numpy>=2'):
            with zipfile.ZipFile(self.wheel, 'w') as archive:
                archive.writestr('fla.dist-info/METADATA', 'Requires-Dist: ' + requirement + '\n')
            return build_env.dependency_cache(self.wheel)

        with patch.object(build_env.platform, 'machine', return_value='aarch64'):
            key = profile()
            self.wheel = self.root / self.wheel.name.replace('_a2-', '_a3-')
            self.assertEqual(profile(), key)
            self.assertNotEqual(profile('numpy<2'), key)
            with patch.object(build_env.platform, 'machine', return_value='x86_64'):
                self.assertNotEqual(profile(), key)
            with patch.object(build_env.sysconfig, 'get_config_var', return_value='other-abi'):
                self.assertNotEqual(profile(), key)
            with patch.dict(build_env.PINS, {'torch-npu': '2.13.0'}):
                self.assertNotEqual(profile(), key)
            with patch.object(build_env, 'PYPI_INDEX', 'https://other.invalid/simple'):
                self.assertNotEqual(profile(), key)

    def test_daily_cache_repairs_only_unverified_files(self):
        cache = self.root / 'cache'
        stage = self.root / 'stage'
        stage.mkdir()
        for name in ('good.whl', 'missing.whl', 'corrupt.whl'):
            (stage / name).write_bytes(b'expected')
        build_env.save_dependencies(cache, stage)
        (cache / 'missing.whl').unlink()
        (cache / 'corrupt.whl').write_bytes(b'bad')
        (cache / 'unlisted.whl').touch()
        self.assertFalse(build_env.restore_dependencies(cache, stage))
        self.assertEqual(list(stage.iterdir()), [stage / 'good.whl'])

    def test_daily_cache_skips_unreadable_and_unlinkable_wheels(self):
        cache, stage = self.root / 'cache', self.root / 'stage'
        stage.mkdir()
        for name in ('good.whl', 'unreadable.whl', 'no_link.whl'):
            (stage / name).write_bytes(b'expected')
        build_env.save_dependencies(cache, stage)
        digest, link = build_env.digest, os.link

        def read(path):
            if path.name == 'unreadable.whl':
                raise PermissionError('read denied')
            return digest(path)

        def hardlink(src, dst):
            if src.name == 'no_link.whl':
                raise OSError('link failed')
            link(src, dst)

        with patch.object(build_env, 'digest', side_effect=read), patch.object(os, 'link', side_effect=hardlink):
            self.assertFalse(build_env.restore_dependencies(cache, stage))
        self.assertEqual(list(stage.iterdir()), [stage / 'good.whl'])

    @contextmanager
    def daily_install_fixture(self, *, fail_resolution=False):
        report = self.root / 'plan.json'
        selected = [{'metadata': {'name': name, 'version': version}}
                    for name, version in build_env.PINS.items()]
        selected[0]['download_info'] = {'url': 'file:///torch.whl', 'archive_info': {
            'hashes': {'sha256': build_env.CPU_SHA256['aarch64']}}}
        report.write_text(json.dumps({'install': selected}))
        cache = self.root / 'cache'
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if 'download' in command:
                stage = Path(command[command.index('--dest') + 1])
                for name in (self.wheel.name, build_env.cpu_wheel_name('aarch64'), 'torch_npu.whl'):
                    if not (stage / name).exists():
                        (stage / name).write_bytes(b'fixture')
            if '--dry-run' in command:
                stage = Path(command[command.index('--find-links') + 1])
                if fail_resolution or not (stage / 'torch_npu.whl').is_file():
                    raise subprocess.CalledProcessError(1, command)

        with patch('sys.platform', 'linux'), patch('sys.version_info', (3, 12)), patch('sys.prefix', 'venv'), \
                patch.object(build_env.platform, 'machine', return_value='aarch64'), \
                patch.object(build_env.metadata, 'distributions', return_value=[]), \
                patch.object(build_env, 'DAILY_DEPS', self.root), \
                patch.object(build_env, 'dependency_cache', return_value=cache), \
                patch.object(build_env.subprocess, 'run', side_effect=run), \
                patch.object(build_env.subprocess, 'check_output', return_value=json.dumps(build_env.EXPECTED_RUNTIME)):
            yield report, cache, commands

    def test_daily_download_once_and_install_offline_after_runtime_validation(self):
        with self.daily_install_fixture() as (report, cache, commands):
            with patch.object(build_env.subprocess, 'check_output', return_value='{}'), \
                    self.assertRaisesRegex(RuntimeError, 'runtime mismatch'):
                build_env.install(self.wheel, report)
            self.assertFalse(cache.exists())
            commands.clear()
            build_env.install(self.wheel, report)
            self.assertFalse((cache / self.wheel.name).exists())
            build_env.install(self.wheel, report)
        self.assertEqual(sum('download' in cmd for cmd in commands), 1)
        self.assertEqual(sum(cmd[-1] == 'check' for cmd in commands), 2)
        installs = [cmd for cmd in commands if 'install' in cmd]
        self.assertEqual(len(installs), 4)
        for cmd in installs:
            self.assertIn('--no-index', cmd)
            self.assertNotIn('--index-url', cmd)
            self.assertIn(str(self.wheel.resolve()), cmd)
            self.assertTrue(any(arg.startswith('torch @ file:') for arg in cmd))

    def test_daily_incomplete_manifest_is_repaired_before_next_offline_install(self):
        with self.daily_install_fixture() as (report, cache, commands):
            build_env.install(self.wheel, report)
            manifest = cache / 'sha256.json'
            original = json.loads(manifest.read_text())
            manifest.write_text(json.dumps({k: v for k, v in original.items() if k != 'torch_npu.whl'}))
            commands.clear()
            build_env.install(self.wheel, report)
            self.assertEqual(json.loads(manifest.read_text()), original)
            self.assertEqual(sum('download' in cmd for cmd in commands), 1)
            self.assertEqual(sum('--dry-run' in cmd and '--no-index' in cmd for cmd in commands), 2)
            commands.clear()
            build_env.install(self.wheel, report)
            self.assertFalse(any('download' in cmd for cmd in commands))

    def test_daily_resolution_failure_stops_after_one_refresh(self):
        with self.daily_install_fixture() as (report, cache, commands):
            build_env.install(self.wheel, report)
        manifest = cache / 'sha256.json'
        original = manifest.read_bytes()
        with self.daily_install_fixture(fail_resolution=True) as (report, cache, commands):
            with self.assertRaises(subprocess.CalledProcessError):
                build_env.install(self.wheel, report)
            self.assertEqual(sum('download' in cmd for cmd in commands), 1)
            self.assertEqual(sum('--dry-run' in cmd for cmd in commands), 2)
            self.assertFalse(any('install' in cmd and '--dry-run' not in cmd for cmd in commands))
            self.assertEqual(manifest.read_bytes(), original)

    def test_both_channels_use_the_cann_entrypoint_for_cpu_install(self):
        with patch.dict(os.environ, FLA_PKG_DOCKER_IMAGE='base', FLA_PKG_RUN_ROOT=str(self.root)), \
                patch.object(build_env.platform, 'machine', return_value='aarch64'), \
                patch.object(build_env.os, 'getuid', create=True, return_value=1000), \
                patch.object(build_env.os, 'getgid', create=True, return_value=1000), \
                patch.object(build_env.subprocess, 'check_output', return_value='sha256:test'), \
                patch.object(build_env.subprocess, 'run', side_effect=RuntimeError('probe')) as run:
            for channel in ('daily', 'release'):
                with self.subTest(channel=channel), self.assertRaisesRegex(RuntimeError, 'probe'):
                    build_env.ensure_cpu_install(self.wheel, 'arm', channel, '9.3.0')
                command = run.call_args.args[0]
                self.assertNotIn('--entrypoint', command)
                self.assertEqual(any(arg.endswith(':/gate/cpu-deps') for arg in command), channel == 'daily')
                self.assertEqual(command[-5:-3], ['sha256:test', 'python3'])

    def test_receipt_is_bound_to_bytes_policy_and_environment(self):
        receipt = {'policy': build_env.POLICY, 'policy_sha256': build_env.policy_digest(),
                   'channel': 'daily', 'cann_version': '9.3.0', 'image_id': 'sha256:daily',
                   'wheel': self.wheel.name, 'sha256': build_env.digest(self.wheel), 'arch': 'arm', 'status': 'success'}
        path = self.wheel.with_suffix('.cpu-install.json')
        path.write_text(json.dumps(receipt))
        with patch.dict(os.environ, FLA_PKG_DOCKER_IMAGE='daily', FLA_PKG_RUN_ROOT=str(self.root)), \
                patch.object(build_env.platform, 'machine', return_value='aarch64'), \
                patch.object(build_env.subprocess, 'check_output', return_value='sha256:daily'), \
                patch.object(build_env.os, 'getuid', create=True, return_value=1000), \
                patch.object(build_env.os, 'getgid', create=True, return_value=1000), \
                patch.object(build_env.subprocess, 'run', side_effect=RuntimeError('must revalidate')):
            args = (self.wheel, 'arm', 'daily', '9.3.0')
            self.assertEqual(build_env.ensure_cpu_install(*args), receipt)
            for key in ('policy_sha256', 'channel', 'image_id', 'cann_version'):
                with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'must revalidate'):
                    path.write_text(json.dumps(dict(receipt, **{key: 'old'})))
                    build_env.ensure_cpu_install(*args)
            path.write_text(json.dumps(receipt))
            self.wheel.write_bytes(b'replaced')
            with self.assertRaisesRegex(RuntimeError, 'must revalidate'):
                build_env.ensure_cpu_install(*args)

    def test_cross_arch_refused(self):
        with patch.object(build_env.platform, 'machine', return_value='x86_64'):
            with self.assertRaisesRegex(RuntimeError, 'native architecture'):
                build_env.ensure_cpu_install(self.wheel, 'arm', 'daily', '9.3.0')
