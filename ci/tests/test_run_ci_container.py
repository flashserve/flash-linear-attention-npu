"""Exercise host storage and container cleanup without a Docker daemon."""

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux shell is required")
class RunCiContainerTests(unittest.TestCase):
    def run_ci(self, root, *, run_status=0, cleanup_status=0, write_id=True, interrupt=False,
               broad_tmp=False, host_arch="x86_64", image_platform="linux/amd64", image_present=True,
               smoke=False, allowlist="", devices=((0, "OK"),), idle=(), soc="ascend910b", probe=False,
               image_user="", driver_errors=None, require_preloaded=False, container_device="",
               lock_wait_seconds=1, lock_retry_seconds=1, share_query="echo 'Device-share Status : False'",
               npu_smi='printf "%s\\n" "$TEST_NPU_INFO"', image_store=None, changed_file=None, build_status=0):
        repo = root / "repo"
        (repo / "ci").mkdir(parents=True)
        shutil.copyfile(REPO_ROOT / "ci/run_ci_container.sh", repo / "ci/run_ci_container.sh")
        shutil.copyfile(REPO_ROOT / "ci/prepare_ci_image.sh", repo / "ci/prepare_ci_image.sh")
        shutil.copyfile(REPO_ROOT / "ci/detect_npu.sh", repo / "ci/detect_npu.sh")
        dockerfile = "ci/Dockerfile.ascend950" if soc == "ascend950" else "ci/Dockerfile"
        shutil.copyfile(REPO_ROOT / dockerfile, repo / dockerfile)
        for path in ("requirements.txt", "ci/atk_release.py"):
            shutil.copyfile(REPO_ROOT / path, repo / path)
        if changed_file:
            with (repo / changed_file).open("a") as stream:
                stream.write("\n# changed in this PR\n")
        local_image = image_store or root / "local-image"
        if image_present:
            context = subprocess.check_output([
                "tar", "--format=gnu", "--mtime=@0", "--owner=0", "--group=0", "--numeric-owner",
                "-cf", "-", "--", dockerfile, "requirements.txt", "ci/atk_release.py",
            ], cwd=repo)
            local_image.write_text(hashlib.sha256(context).hexdigest())
        commands = root / "bin"
        commands.mkdir()
        (commands / "npu-smi").write_text(
            '#!/bin/sh\ncase "$*" in\n'
            f'  info) {npu_smi}\n    ;;\n'
            f'  "info -t device-share -i $5") {share_query}\n    ;;\n'
            '  *) exit 1 ;;\nesac\n'
        )
        (commands / "npu-smi").chmod(0o755)
        (commands / "hostname").write_text("#!/bin/sh\necho '172.17.0.1 192.0.2.12'\n")
        (commands / "hostname").chmod(0o755)
        (commands / "nproc").write_text("#!/bin/sh\necho 256\n")
        (commands / "nproc").chmod(0o755)
        (commands / "uname").write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_HOST_ARCH"\n')
        (commands / "uname").chmod(0o755)
        (commands / "docker").write_text(
            "#!/usr/bin/env python3\n"
            "import hashlib, json, os, pathlib, signal, sys, time\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['DOCKER_RECORD'], 'a') as stream:\n"
            "    stream.write(json.dumps(args) + '\\n')\n"
            "local_image = pathlib.Path(os.environ['TEST_LOCAL_IMAGE'])\n"
            "if args[0] == 'tag' or args[:2] == ['image', 'rm']: sys.exit(0)\n"
            "if args[0] == 'build':\n"
            "    if int(os.environ['TEST_BUILD_STATUS']): sys.exit(int(os.environ['TEST_BUILD_STATUS']))\n"
            "    digest = hashlib.sha256(sys.stdin.buffer.read()).hexdigest()\n"
            "    assert args[args.index('--label') + 1] == 'org.flashserve.fla-npu-ci.inputs=' + digest\n"
            "    local_image.write_text(digest)\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['image', 'ls']:\n"
            "    if local_image.exists(): print('a1b2c3d4e5f6')\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['image', 'inspect']:\n"
            "    if not local_image.exists(): sys.exit(1)\n"
            "    if '--format' in args:\n"
            "        template = args[args.index('--format') + 1]\n"
            "        if '.Id' in template:\n"
            "            digest = local_image.read_text()\n"
            "            image_id = 'sha256:' + hashlib.sha256(('account:' + digest).encode()).hexdigest()\n"
            "            print(image_id + (' ' + digest if 'Labels' in template else ''))\n"
            "        else: print(os.environ['TEST_IMAGE_USER' if 'User' in template else 'TEST_IMAGE_PLATFORM'])\n"
            "    sys.exit(0)\n"
            "if '--entrypoint' in args and args[args.index('--entrypoint') + 1] == 'python3':\n"
            "    from unittest import mock\n"
            "    real_open = os.open\n"
            "    def open_device(path, flags):\n"
            "        assert str(path) in args, f'Probe tried to open an unmapped device: {path}'\n"
            "        device = pathlib.Path(path).name.removeprefix('davinci')\n"
            "        error = json.loads(os.environ['TEST_DRIVER_ERRORS']).get(device)\n"
            "        if error: raise OSError(error, os.strerror(error), path)\n"
            "        return real_open('/dev/null', flags)\n"
            "    index = args.index('-c')\n"
            "    sys.argv = ['-c', *args[index + 2:]]\n"
            "    with mock.patch('os.open', open_device): exec(args[index + 1], {'__name__': '__main__'})\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['rm', '-f']:\n"
            "    pid = pathlib.Path(os.environ['WAIT_PID'])\n"
            "    if args[:2] == ['rm', '-f'] and pid.exists():\n"
            "        os.kill(int(pid.read_text()), signal.SIGKILL)\n"
            "    sys.exit(0)\n"
            "if '--cidfile' in args:\n"
            "    if os.environ['WRITE_ID'] == 'true':\n"
            "        pathlib.Path(args[args.index('--cidfile') + 1]).write_text('owned-container-id')\n"
            "    if os.environ['RUN_WAIT'] == 'true':\n"
            "        signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "        pathlib.Path(os.environ['WAIT_PID']).write_text(str(os.getpid()))\n"
            "        while True: time.sleep(1)\n"
            "    sys.exit(int(os.environ['RUN_STATUS']))\n"
            "sys.exit(int(os.environ['CLEANUP_STATUS']))\n"
        )
        (commands / "docker").chmod(0o755)
        env = dict(os.environ)
        env.update(
            PATH=str(commands) + os.pathsep + env["PATH"],
            TMPDIR=str(root / "storage/host"),
            CI_TMPDIR="/tmp/fla-npu-ci",
            CI_HOST_TMPDIR=str(root / "storage/container"),
            CI_CACHE_ROOT=str(root / "storage/cache"),
            CI_NPU_LOCK_DIR=str(root / "storage/locks"),
            CI_NPU_LOCK_WAIT_SECONDS=str(lock_wait_seconds),
            CI_NPU_LOCK_RETRY_SECONDS=str(lock_retry_seconds),
            CI_FULL_RESOURCE_RUNNER_IPS=allowlist,
            CI_SOC=soc,
            CI_DOCKER_PRIVILEGED="true",
            CI_JOBS="48",
            CI_CPACK_JOBS="48",
            TEST_NPU_INFO="\n".join(
                [f"| {card} | Ascend950PR | {health} |" for card, health in devices]
                + [f"| No running processes found in NPU {card} |" for card in idle]
            ),
            CI_IMAGE="test-image",
            CI_DOCKERFILE=dockerfile,
            CI_CONTAINER_NAME="ci-test",
            CI_CONTAINER_DEVICE=container_device,
            CI_REQUIRE_PRELOADED_IMAGE=str(require_preloaded).lower(),
            CI_REBUILD_IMAGE="false",
            CI_REQUIRE_HEALTHY_NPU="false",
            TEST_HOST_ARCH=host_arch,
            TEST_IMAGE_PLATFORM=image_platform,
            TEST_IMAGE_USER=image_user,
            TEST_DRIVER_ERRORS=json.dumps(driver_errors or {}),
            TEST_LOCAL_IMAGE=str(local_image),
            TEST_BUILD_STATUS=str(build_status),
            DOCKER_RECORD=str(root / "docker.jsonl"),
            RUN_STATUS=str(run_status),
            CLEANUP_STATUS=str(cleanup_status),
            WRITE_ID=str(write_id).lower(),
            RUN_WAIT=str(interrupt).lower(),
            WAIT_PID=str(root / "waiting-pid"),
        )
        if smoke:
            selector = repo / "tests/atk/smoke/run.py"
            selector.parent.mkdir(parents=True)
            selector.write_text(
                'import sys\n'
                'assert sys.argv[1:] == ["affected", "--platform", "arch35", "--git-range", "tested-base", "HEAD"]\n'
                'print("chunk_fwd_h")\nprint("recurrent_kda")\n'
            )
            # The protected target-branch workflow publishes the actual merge base parent here.
            env.pop("CI_ATK_BASE_SHA", None)
            env.update(NPU_CI_BASE_SHA="tested-base", CI_ACCURACY_PLATFORM="a5", CI_STAGE="all", CI_OPS="")
        if broad_tmp:
            env["CI_HOST_TMPDIR"] = env["TMPDIR"]
        command = ["bash", "ci/run_ci_container.sh"]
        if probe:
            command.append("--probe-preferred")
        if interrupt:
            process = subprocess.Popen(command, cwd=repo, env=env, start_new_session=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 10
                while not Path(env["WAIT_PID"]).exists():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise AssertionError("Mock container did not start")
                    time.sleep(0.02)
                process.terminate()
                stdout, stderr = process.communicate(timeout=10)
                result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        else:
            result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, check=False)
        log = root / "docker.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls, env

    def test_root_image_probe_checks_and_releases_the_build_locks(self):
        import fcntl

        for contended, allowlist, expected in (
            (False, "192.0.2.12", 0), (True, "192.0.2.12", 1), (False, "", 1),
        ):
            with self.subTest(contended=contended, allowlist=allowlist), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                locks = root / "storage/locks"
                locks.mkdir(parents=True)
                with (locks / "fla-npu-ci-npu-4.lock").open("w") as card:
                    if contended:
                        fcntl.flock(card, fcntl.LOCK_EX)
                    result, calls, _ = self.run_ci(root, probe=True, allowlist=allowlist,
                                                   devices=((1, "OK"), (4, "OK")))
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertFalse(any(call[0] == "run" for call in calls))
                    if allowlist:
                        self.assertTrue((locks / "fla-npu-ci-npu-1.lock").exists())
                        self.assertEqual(subprocess.call(["flock", "-n", str(locks / "fla-npu-ci-npu-1.lock"), "true"]), 0)

    def test_preferred_probe_missing_image_uses_host_locks_only_for_buildable_images(self):
        for soc, required in (("ascend910b", False), ("ascend950", False), ("ascend950", True)):
            with self.subTest(soc=soc, required=required), tempfile.TemporaryDirectory() as temporary:
                result, calls, env = self.run_ci(Path(temporary), probe=True, allowlist="192.0.2.12", soc=soc,
                                                 devices=((2, "OK"),), idle=(2,), image_present=False,
                                                 require_preloaded=required)
                self.assertEqual(result.returncode == 0, not required, result.stdout + result.stderr)
                lock = Path(env["CI_NPU_LOCK_DIR"]) / "fla-npu-ci-npu-2.lock"
                self.assertEqual(lock.exists(), not required)
                self.assertFalse(any(call[0] in ("build", "run") for call in calls))

    def test_cold_probe_needs_one_healthy_idle_card_with_a_free_lock(self):
        import fcntl

        for soc in ("ascend910b", "ascend950"):
            for idle, expected in (((1, 2), 1), ((1, 2, 4), 0)):
                with self.subTest(soc=soc, idle=idle), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    locks = root / "storage/locks"
                    locks.mkdir(parents=True)
                    with (locks / "fla-npu-ci-npu-2.lock").open("w") as held:
                        fcntl.flock(held, fcntl.LOCK_EX)
                        result, calls, _ = self.run_ci(
                            root, probe=True, soc=soc, allowlist="192.0.2.12", image_present=False,
                            devices=((0, "OK"), (1, "Warning"), (2, "OK"), (4, "OK")), idle=idle,
                        )
                    self.assertEqual(result.returncode, expected, result.stderr)
                    if expected == 0:
                        self.assertIn("Locked physical NPUs: 4", result.stdout)
                    self.assertFalse(any(call[0] in ("build", "run") for call in calls))
                    self.assertFalse((locks / "fla-npu-ci-npu-0.lock").exists())

    def test_atk_selection_is_forwarded_to_the_ci_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, _ = self.run_ci(Path(temporary), smoke=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            job = next(call for call in calls if "--cidfile" in call)
            self.assertIn("CI_ATK_SMOKE_OPS=chunk_fwd_h\nrecurrent_kda", job)
            self.assertFalse(any("fla-atk-smoke-cp312" in arg for arg in job))

    def test_only_exact_allowlist_match_gets_all_healthy_devices_and_host_cpu_count(self):
        devices = ((0, "Warning"), (1, "OK"), (2, "Alarm"), (4, "OK"))
        for soc, image_user, allowlist, visible, count, jobs in (
            ("ascend910b", "", "192.0.2.99 192.0.2.12", "1,4", 2, 256),
            ("ascend950", "root:root", "192.0.2.123 192.0.2.1", "1", 1, 48),
            ("ascend910b", "0:0", "", "1", 1, 48),
        ):
            with self.subTest(allowlist=allowlist), tempfile.TemporaryDirectory() as temporary:
                result, calls, env = self.run_ci(Path(temporary), soc=soc, image_user=image_user,
                                                 allowlist=allowlist, devices=devices)
                self.assertEqual(result.returncode, 0, result.stderr)
                job = next(call for call in calls if "--cidfile" in call)
                for arg in (f"ASCEND_RT_VISIBLE_DEVICES={visible}", f"CI_ATK_DEVICE_COUNT={count}",
                            f"CI_JOBS={jobs}", f"CI_CPACK_JOBS={jobs}", "NPU_SELECTED_DEVICE=1", "--privileged"):
                    self.assertIn(arg, job)
                locks = sorted(p.name for p in Path(env["CI_NPU_LOCK_DIR"]).glob("*.lock"))
                self.assertEqual(locks, [f"fla-npu-ci-npu-{card}.lock" for card in visible.split(",")])

    def test_st_device_override_only_applies_when_devices_are_not_isolated(self):
        for image_user, expected_device in (("1000:1000", "0"), ("root", "1")):
            with self.subTest(image_user=image_user), tempfile.TemporaryDirectory() as temporary:
                result, calls, _ = self.run_ci(
                    Path(temporary), image_user=image_user, container_device="1", allowlist="192.0.2.12",
                    devices=((4, "OK"), (7, "OK")), idle=(4, 7),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                job = next(call for call in calls if "--cidfile" in call)
                self.assertEqual([arg for arg in job if arg.startswith("CI_CONTAINER_DEVICE=")],
                                 [f"CI_CONTAINER_DEVICE={expected_device}"])

    def test_device_share_status_does_not_override_the_device_open_result(self):
        for reply, expected in (("echo 'Device-share Status : False'", "False"),
                                ("echo 'This device does not support querying device-share.'", "unsupported"),
                                ("exit 1", "unknown")):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary:
                share_query = f'if [ "$5" = 5 ]; then echo "Device-share Status : True"; else {reply}; fi'
                result, calls, _ = self.run_ci(
                    Path(temporary), image_user="ubuntu", devices=((5, "OK"), (7, "OK")), idle=(5, 7),
                    driver_errors={5: errno.EBUSY}, share_query=share_query,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("NPU 5 Device-share Status: True", result.stdout)
                self.assertIn(f"NPU 7 Device-share Status: {expected}", result.stdout)
                job = next(call for call in calls if "--cidfile" in call)
                self.assertIn("/dev/davinci7", job)
                self.assertNotIn("/dev/davinci5", job)

    def test_preferred_a5_stops_at_first_usable_card_and_keeps_host_cpu_count(self):
        import fcntl

        devices = ((0, "OK"), (1, "OK"), (2, "Warning"), (3, "OK"), (4, "OK"), (7, "OK"))
        for probe in (True, False):
            with self.subTest(probe=probe), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                locks = root / "storage/locks"
                locks.mkdir(parents=True)
                with (locks / "fla-npu-ci-npu-1.lock").open("w") as held:
                    fcntl.flock(held, fcntl.LOCK_EX)
                    result, calls, _ = self.run_ci(root, probe=probe, soc="ascend950", image_user="1002:1002",
                                                   allowlist="192.0.2.12", devices=devices, idle=(1, 2, 3, 4, 7),
                                                   driver_errors={3: errno.EBUSY})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                probes = [call for call in calls if "--entrypoint" in call and "python3" in call]
                self.assertEqual([[call[i + 1] for i, arg in enumerate(call) if arg == "--device"]
                                  for call in probes], [["/dev/davinci3"], ["/dev/davinci4"]])
                for call in probes:
                    self.assertIn("--rm", call)
                    self.assertEqual(call[call.index("--network") + 1], "none")
                self.assertFalse((locks / "fla-npu-ci-npu-7.lock").exists())
                if probe:
                    self.assertFalse(any("--cidfile" in call for call in calls))
                else:
                    job = next(call for call in calls if "--cidfile" in call)
                    nodes = [job[i + 1] for i, arg in enumerate(job) if arg == "--device"]
                    self.assertEqual([dev for dev in nodes if Path(dev).name.removeprefix("davinci").isdigit()],
                                     ["/dev/davinci4"])
                    self.assertNotIn("--privileged", job)
                    self.assertFalse(any("ASCEND_RT_VISIBLE_DEVICES" in arg for arg in job))
                    for arg in ("NPU_SELECTED_DEVICE=0", "CI_CONTAINER_DEVICE=0", "CI_ATK_DEVICE_COUNT=1",
                                "CI_JOBS=256", "CI_CPACK_JOBS=256"):
                        self.assertIn(arg, job)

    def test_nonroot_pool_uses_first_card_accessible_in_the_container(self):
        devices = ((1, "OK"), (4, "OK"), (7, "OK"))
        for driver_busy in ((1,), (1, 4, 7)):
            with self.subTest(driver_busy=driver_busy), tempfile.TemporaryDirectory() as temporary:
                result, calls, _ = self.run_ci(Path(temporary), soc="ascend950", image_user="cann",
                                               devices=devices, idle=(1, 4, 7),
                                               driver_errors=dict.fromkeys(driver_busy, errno.EBUSY))
                jobs = [call for call in calls if "--cidfile" in call]
                if len(driver_busy) == len(devices):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(jobs)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(len(jobs), 1)
                    job = jobs[0]
                    self.assertIn("/dev/davinci4", job)
                    self.assertNotIn("/dev/davinci1", job)
                    self.assertNotIn("/dev/davinci7", job)
                    for arg in ("CI_ATK_DEVICE_COUNT=1", "CI_JOBS=48", "CI_CONTAINER_DEVICE=0", "NPU_SELECTED_DEVICE=0"):
                        self.assertIn(arg, job)
                    self.assertNotIn("--privileged", job)

    def test_container_device_permission_error_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, _ = self.run_ci(Path(temporary), image_user="cann", devices=((1, "OK"), (4, "OK")),
                                           idle=(1, 4), driver_errors={1: errno.EACCES})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Permission denied", result.stderr)
            self.assertFalse(any("--cidfile" in call for call in calls))

    def test_preferred_a5_cannot_fall_back_to_a_busy_or_locked_card(self):
        import fcntl

        for probe in (True, False):
            for idle in ((), (1,)):
                with self.subTest(probe=probe, idle=idle), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    locks = root / "storage/locks"
                    locks.mkdir(parents=True)
                    with (locks / "fla-npu-ci-npu-1.lock").open("w") as held:
                        fcntl.flock(held, fcntl.LOCK_EX)
                        result, calls, _ = self.run_ci(root, probe=probe, soc="ascend950", image_user="cann",
                                                       allowlist="192.0.2.12", devices=((0, "OK"), (1, "OK")),
                                                       idle=idle)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(any("--cidfile" in call for call in calls))

    def test_preferred_a5_rechecks_idle_cards_after_locking(self):
        # An external job can start using a card without taking the CI lock.
        smi = """
echo '| 4 | Ascend950PR | OK |'
if [ ! -e "$CI_NPU_LOCK_DIR/fla-npu-ci-npu-4.lock" ]; then
    echo '| No running processes found in NPU 4 |'
fi
"""
        for cold_probe in (True, False):
            with self.subTest(cold_probe=cold_probe), tempfile.TemporaryDirectory() as temporary:
                result, calls, env = self.run_ci(
                    Path(temporary), soc="ascend950", image_user="1002", allowlist="192.0.2.12",
                    npu_smi=smi, probe=cold_probe, image_present=not cold_probe,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any("--cidfile" in call for call in calls))
                lock = Path(env["CI_NPU_LOCK_DIR"]) / "fla-npu-ci-npu-4.lock"
                self.assertTrue(lock.exists())
                self.assertEqual(subprocess.call(["flock", "-n", str(lock), "true"]), 0)

    def test_npu_selection_stops_after_twenty_unsuccessful_rounds(self):
        for available_on in (20, 21):
            with self.subTest(available_on=available_on), tempfile.TemporaryDirectory() as temporary:
                smi = f"""
echo scan >> "$CI_NPU_LOCK_DIR/scans"
echo "$TEST_NPU_INFO"
if [ "$(wc -l < "$CI_NPU_LOCK_DIR/scans")" -ge {available_on} ]; then
    echo '| No running processes found in NPU 7 |'
fi
"""
                result, calls, _ = self.run_ci(
                    Path(temporary), image_user="ubuntu", devices=((5, "OK"), (7, "OK")), idle=(5,),
                    driver_errors={5: errno.EBUSY}, npu_smi=smi, lock_wait_seconds=0, lock_retry_seconds=0,
                )
                self.assertEqual(result.stdout.count("retrying in"), 19)
                self.assertEqual(result.stderr.count("NPU 5 is busy"), 20)
                self.assertEqual(result.stdout.count("NPU 5 Device-share Status:"), 1)
                jobs = [call for call in calls if "--cidfile" in call]
                if available_on == 20:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("/dev/davinci7", jobs[0])
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("No available NPU after 20 selection rounds", result.stderr)
                    self.assertFalse(jobs)

    def test_allowlisted_runner_with_no_healthy_device_fails_before_docker_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, _ = self.run_ci(Path(temporary), allowlist="192.0.2.12",
                                           devices=((0, "Warning"), (1, "Critical")))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No eligible NPU", result.stderr)
            self.assertFalse(any("--cidfile" in call for call in calls))

    def test_contended_multi_card_allocation_does_not_launch_or_keep_partial_locks(self):
        import fcntl

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            locks = root / "storage/locks"
            locks.mkdir(parents=True)
            with (locks / "fla-npu-ci-npu-4.lock").open("w") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                result, calls, _ = self.run_ci(root, allowlist="192.0.2.12", devices=((1, "OK"), (4, "OK")))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Timed out", result.stderr)
                self.assertFalse(any("--cidfile" in call for call in calls))
                self.assertEqual(subprocess.call(["flock", "-n", str(locks / "fla-npu-ci-npu-1.lock"), "true"]), 0)

    def test_missing_storage_is_created_and_only_owned_container_is_cleaned(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result, calls, env = self.run_ci(root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn(["volume", "inspect", "fla-atk-smoke-cp312"], calls)
            for name in ("TMPDIR", "CI_HOST_TMPDIR", "CI_CACHE_ROOT", "CI_NPU_LOCK_DIR"):
                self.assertTrue(Path(env[name]).is_dir(), name)
            self.assertTrue((Path(env["CI_CACHE_ROOT"]) / "third_party").is_dir())
            self.assertTrue((Path(env["CI_CACHE_ROOT"]) / "gdr_accuracy_golden").is_dir())
            self.assertIn(["rm", "-f", "owned-container-id"], calls)
            helper = next(call for call in calls if "--entrypoint" in call and "bash" in call)
            self.assertEqual(helper[helper.index("--network") + 1], "none")
            mounts = [helper[index + 1] for index, arg in enumerate(helper) if arg == "-v"]
            self.assertEqual(mounts, [
                str(root / "repo") + ":/ci-repo", env["CI_HOST_TMPDIR"] + ":/ci-tmp",
            ])
            self.assertEqual(helper[-3:], [f"{os.getuid()}:{os.getgid()}", "/ci-repo", "/ci-tmp"])
            self.assertFalse(list(Path(env["TMPDIR"]).iterdir()))
            lock = Path(env["CI_NPU_LOCK_DIR"]) / "fla-npu-ci-npu-0.lock"
            self.assertTrue(lock.exists())
            self.assertEqual(subprocess.run(["flock", "-n", str(lock), "true"]).returncode, 0)

    def test_cleanup_preserves_ci_failure_and_reports_cleanup_failure(self):
        for run_status, cleanup_status, expected in (
            (17, 0, 17), (137, 0, 137), (0, 39, 1), (17, 39, 17),
        ):
            with self.subTest(run_status=run_status, cleanup_status=cleanup_status):
                with tempfile.TemporaryDirectory() as temporary:
                    result, calls, _ = self.run_ci(
                        Path(temporary), run_status=run_status, cleanup_status=cleanup_status,
                    )
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    self.assertIn(["rm", "-f", "owned-container-id"], calls)
                    self.assertIn("--entrypoint", calls[-2])
                    self.assertEqual(calls[-1][:2], ["image", "rm"])

    def test_failed_docker_start_does_not_remove_another_named_container(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, env = self.run_ci(Path(temporary), run_status=125, write_id=False)
            self.assertEqual(result.returncode, 125, result.stdout + result.stderr)
            self.assertFalse(any(call[:2] == ["rm", "-f"] for call in calls))
            self.assertFalse(any("--entrypoint" in call for call in calls))
            self.assertFalse(list(Path(env["TMPDIR"]).iterdir()))

    def test_cancellation_stops_unresponsive_container_and_returns_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, env = self.run_ci(Path(temporary), interrupt=True)
            self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
            self.assertIn(["rm", "-f", "owned-container-id"], calls)
            self.assertIn("--entrypoint", calls[-2])
            self.assertEqual(calls[-1][:2], ["image", "rm"])
            self.assertFalse(list(Path(env["TMPDIR"]).iterdir()))
            lock = Path(env["CI_NPU_LOCK_DIR"]) / "fla-npu-ci-npu-0.lock"
            self.assertEqual(subprocess.run(["flock", "-n", str(lock), "true"]).returncode, 0)

    def test_shared_host_temp_root_is_never_given_to_ownership_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, _ = self.run_ci(Path(temporary), broad_tmp=True)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("dedicated temporary subdirectory", result.stderr)
            self.assertFalse(any(call[0] == "run" for call in calls))

    def test_native_x64_and_arm64_images_can_run(self):
        for host_arch, image_platform in (
            ("x86_64", "linux/amd64"), ("amd64", "linux/amd64"),
            ("aarch64", "linux/arm64"), ("arm64", "linux/arm64"),
        ):
            with self.subTest(host_arch=host_arch), tempfile.TemporaryDirectory() as temporary:
                result, calls, _ = self.run_ci(
                    Path(temporary), host_arch=host_arch, image_platform=image_platform,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Native Docker image verified", result.stdout)
                self.assertTrue(any("--cidfile" in call for call in calls))

    def test_incompatible_image_is_rejected_before_npu_lock_or_container_start(self):
        for host_arch, image_platform in (
            ("x86_64", "linux/arm64"), ("aarch64", "linux/amd64"),
            ("aarch64", "linux/unknown"), ("x86_64", "windows/amd64"),
            ("aarch64", ""), ("riscv64", "linux/riscv64"),
        ):
            with self.subTest(host_arch=host_arch, image_platform=image_platform):
                with tempfile.TemporaryDirectory() as temporary:
                    result, calls, env = self.run_ci(
                        Path(temporary), host_arch=host_arch, image_platform=image_platform,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(list(Path(env["CI_NPU_LOCK_DIR"]).glob("*.lock")))
                    self.assertFalse(any(call[0] in ("run", "build") for call in calls))
                    expected = "Unsupported host architecture" if host_arch == "riscv64" else "matching native image"
                    self.assertIn(expected, result.stderr)

    def test_job_builds_missing_image_before_selecting_a_device(self):
        for soc, dockerfile in (("ascend910b", "ci/Dockerfile"), ("ascend950", "ci/Dockerfile.ascend950")):
            with self.subTest(soc=soc), tempfile.TemporaryDirectory() as temporary:
                result, calls, _ = self.run_ci(Path(temporary), soc=soc, image_present=False,
                                               image_user="1000", idle=(0,))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                build = next(i for i, call in enumerate(calls) if call[0] == "build")
                self.assertEqual(calls[build][-5:], ["-t", "test-image", "-f", dockerfile, "-"])
                probe = next(i for i, call in enumerate(calls) if "--entrypoint" in call and "python3" in call)
                job = next(i for i, call in enumerate(calls) if "--cidfile" in call)
                self.assertLess(build, probe)
                self.assertLess(probe, job)

    def test_missing_preloaded_image_does_not_build_or_lock_npu(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, calls, env = self.run_ci(Path(temporary), image_present=False, require_preloaded=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Required preloaded Docker image is missing", result.stderr)
            self.assertFalse(list(Path(env["CI_NPU_LOCK_DIR"]).glob("*.lock")))
            self.assertFalse(any(call[0] in ("run", "build") for call in calls))

    def test_stale_image_is_never_run_if_build_is_disabled_or_fails(self):
        for required in (False, True):
            with self.subTest(required=required), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                tag = root / "shared-image"
                tag.write_text("stale")
                result, calls, _ = self.run_ci(root, image_present=False, image_store=tag,
                                               require_preloaded=required, build_status=42)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(any(call[0] == "build" for call in calls), not required)
                self.assertFalse(any(call[0] in ("run", "tag") for call in calls))
                self.assertEqual(tag.read_text(), "stale")

    def test_prs_reuse_only_matching_inputs_and_run_by_account_image_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tag = root / "shared-image"
            tag.write_text("")  # An older preloaded image has no input label.
            for i, (changed, rebuild) in enumerate((
                (None, True), ("operator.cpp", False), ("requirements.txt", True),
                ("requirements.txt", False), ("ci/atk_release.py", True), ("ci/Dockerfile", True),
                (None, True),
            )):
                with self.subTest(changed=changed, i=i):
                    result, calls, _ = self.run_ci(
                        root / str(i), image_store=tag, image_present=False, changed_file=changed,
                        image_user="ubuntu", idle=(0,),
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(sum(call[0] == "build" for call in calls), int(rebuild))
                    expected_id = "sha256:" + hashlib.sha256(("account:" + tag.read_text()).encode()).hexdigest()
                    pin = next(call for call in calls if call[0] == "tag")
                    self.assertEqual(pin[1], expected_id)
                    self.assertTrue(pin[2].startswith("fla-npu-ci-job:"))
                    self.assertEqual(calls[-1], ["image", "rm", pin[2]])
                    runs = [call for call in calls if call[0] == "run"]
                    self.assertEqual(len(runs), 3)  # device probe, job, cleanup
                    for run in runs:
                        self.assertIn(expected_id, run)
                        self.assertNotIn("test-image", run)


if __name__ == "__main__":
    unittest.main()
