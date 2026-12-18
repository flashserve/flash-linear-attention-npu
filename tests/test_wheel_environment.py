from __future__ import annotations

import csv
import importlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import setuptools
import zipfile


try:
    import packaging.version  # noqa: F401
except ImportError:
    from pip._vendor import packaging as vendored_packaging
    from pip._vendor.packaging import version as vendored_packaging_version

    sys.modules["packaging"] = vendored_packaging
    sys.modules["packaging.version"] = vendored_packaging_version


if not hasattr(importlib, "metadata"):
    # The project requires Python >=3.9. This compatibility shim only lets the
    # source-only packaging tests run on older maintenance hosts.
    metadata_module = types.ModuleType("importlib.metadata")

    def _missing_distribution(_name: str) -> str:
        raise RuntimeError("distribution metadata is unavailable")

    metadata_module.version = _missing_distribution
    importlib.metadata = metadata_module
    sys.modules["importlib.metadata"] = metadata_module


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SOURCE = (
    REPO_ROOT
    / "torch_custom"
    / "fla_npu"
    / "fla_npu"
    / "__init__.py"
)
OP_ABI_SOURCE = RUNTIME_SOURCE.with_name("_op_abi.py")


def _load_setup() -> tuple[dict[str, object], dict[str, object]]:
    setup_kwargs: dict[str, object] = {}

    def capture_setup(**kwargs) -> None:
        setup_kwargs.update(kwargs)

    with mock.patch.object(setuptools, "setup", side_effect=capture_setup):
        setup_globals = runpy.run_path(str(REPO_ROOT / "setup.py"))
    return setup_globals, setup_kwargs


def _load_run_package_finalizer() -> dict[str, object]:
    return runpy.run_path(
        str(
            REPO_ROOT
            / "scripts"
            / "package"
            / "ops_transformer"
            / "scripts"
            / "finalize_wheel_opp.py"
        )
    )


def _create_minimal_vendor(vendor_dir: Path, *, include_alias: bool = False) -> None:
    required_files = (
        vendor_dir / "op_api" / "lib" / "libcust_opapi.so",
        vendor_dir
        / "op_impl"
        / "ai_core"
        / "tbe"
        / "op_host"
        / "lib"
        / "linux"
        / "x86_64"
        / "libophost.so",
        vendor_dir
        / "op_impl"
        / "ai_core"
        / "tbe"
        / "kernel"
        / "ascend910b"
        / "sample"
        / "sample.o",
        vendor_dir
        / "op_impl"
        / "ai_core"
        / "tbe"
        / "kernel"
        / "config"
        / "ascend910b"
        / "binary_info_config.json",
    )
    for path in required_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")

    if include_alias:
        (vendor_dir / "op_api" / "lib" / "libopapi.so").write_bytes(b"unsafe")
    _write_aclnn_header(vendor_dir, "int64_t")


def _write_aclnn_header(vendor_dir: Path, scalar_type: str, *, symbol: str = "aclnnDemo") -> None:
    from tests.opp_abi_fixtures import write_elf_exports
    header = vendor_dir / "op_api" / "include" / "aclnnop" / "aclnn_demo.h"
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(
        f"aclnnStatus {symbol}GetWorkspaceSize(\n"
        "    const aclTensor *x,\n"
        f"    {scalar_type} mode,\n"
        "    uint64_t *workspaceSize,\n"
        "    aclOpExecutor **executor);\n"
        f"aclnnStatus {symbol}(void *workspace, uint64_t workspaceSize, "
        "aclOpExecutor *executor, aclrtStream stream);\n",
        encoding="utf-8",
    )

    abi = runpy.run_path(str(OP_ABI_SOURCE))
    write_elf_exports(vendor_dir / abi["LIBRARY"], {symbol, symbol + "GetWorkspaceSize"})
    with mock.patch.dict(abi["write_manifest"].__globals__, {
        "exported_symbols": lambda _: {symbol, symbol + "GetWorkspaceSize"}
    }):
        abi["write_manifest"](vendor_dir)


def _create_runtime_package(site_root: Path) -> tuple[Path, Path, Path]:
    package_dir = site_root / "fla_npu"
    package_dir.mkdir(parents=True)
    runtime_path = package_dir / "__init__.py"
    shutil.copy2(RUNTIME_SOURCE, runtime_path)
    for name in ("_op_abi.py", "_backend_policy.py", "_guard.py"):
        shutil.copy2(RUNTIME_SOURCE.parent / name, package_dir / name)
    vendor_dir = package_dir / "opp" / "vendors" / "fla_npu_transformer"
    packaged_opapi = vendor_dir / "op_api" / "lib" / "libcust_opapi.so"
    packaged_opapi.parent.mkdir(parents=True)
    packaged_opapi.write_bytes(b"packaged-test")
    return runtime_path, vendor_dir, packaged_opapi


def _load_runtime(path: Path) -> dict[str, object]:
    """Load package-relative policy imports just as an installed package does."""
    spec = importlib.util.spec_from_file_location("fla_npu", path,
                                                 submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "fla_npu" or name.startswith("fla_npu."):
                del sys.modules[name]
        sys.modules["fla_npu"] = module
        spec.loader.exec_module(module)
    return vars(module)


class WheelEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.setup_globals, cls.setup_kwargs = _load_setup()

    def test_staged_wheel_requires_installed_manifest(self) -> None:
        validate = self.setup_globals["_validate_staged_opp"]
        with tempfile.TemporaryDirectory() as temp_dir:
            vendor = Path(temp_dir) / "vendor"
            _create_minimal_vendor(vendor)
            validate(vendor)
            (vendor / "abi_manifest.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing.*abi_manifest"):
                validate(vendor)

    def test_staging_removes_conflicting_libopapi_alias(self) -> None:
        stage_run_package = self.setup_globals["_stage_run_package"]

        with tempfile.TemporaryDirectory() as temp_dir:
            opp_root = Path(temp_dir) / "opp"

            def fake_install_run_package(_run_file, target_root) -> None:
                _create_minimal_vendor(
                    Path(target_root) / "vendors" / "fla_npu_transformer",
                    include_alias=True,
                )

            stage_run_package.__globals__["_install_run_package"] = fake_install_run_package
            stage_run_package(Path(temp_dir) / "unused.run", opp_root)

            lib_dir = (
                opp_root
                / "vendors"
                / "fla_npu_transformer"
                / "op_api"
                / "lib"
            )
            self.assertTrue((lib_dir / "libcust_opapi.so").is_file())
            self.assertFalse((lib_dir / "libopapi.so").exists())
            self.assertFalse((opp_root.parent / "_lib").exists())

            custom_build = (REPO_ROOT / "cmake" / "custom_build.cmake").read_text(
                encoding="utf-8"
            )
            symbol_build = (REPO_ROOT / "cmake" / "symbol.cmake").read_text(
                encoding="utf-8"
            )
            self.assertIn("NO_SONAME ON", custom_build)
            self.assertIn("NO_SONAME ON", symbol_build)

    def test_package_build_always_starts_from_clean_outputs(self) -> None:
        setup_source = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
        build_source = (REPO_ROOT / "build.sh").read_text(encoding="utf-8")

        self.assertNotIn("FLA_NPU_INCREMENTAL_BUILD", setup_source)
        self.assertNotIn("FLA_NPU_SKIP_RUN_BUILD", setup_source)
        self.assertNotIn("FLA_NPU_SKIP_RUN_INSTALL", setup_source)
        self.assertNotIn("--incremental", build_source)
        self.assertIn("set_env\n\nclean\nclean_build_out", build_source)

    def test_package_build_supports_single_op_filter(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        try:
            from wheel_ops import native_ops_filter
            for raw, native in (("chunk_fwd_o", "chunk_fwd_o"), ("tla_add", None),
                                ("tla_add,chunk_fwd_o", "chunk_fwd_o")):
                with self.subTest(raw=raw), mock.patch.dict(os.environ, FLA_NPU_SOC="ascend950", FLA_NPU_OPS=raw):
                    self.assertEqual(native_ops_filter(REPO_ROOT), native)
        finally:
            sys.path.pop(0)

    def test_forwarded_ops_selects_the_same_tags_sources_and_native_targets(self):
        scripts = REPO_ROOT / "scripts"
        with mock.patch.object(sys, "path", [str(scripts), *sys.path]), tempfile.TemporaryDirectory() as tmp:
            from fla_npu_artifacts import selected_dsl_operators, wheel_python_tag
            from wheel_ops import native_ops_filter
            root = Path(tmp)
            native_source = root / "fla/ops/ascendc/group"
            for name in ("chunk_fwd_o", "tla_add"):
                (native_source / name).mkdir(parents=True)
                (native_source / name / "CMakeLists.txt").touch()
            cases = [
                ("--ops=chunk_fwd_o", "chunk_fwd_o", set()),
                ("--ops=tla_add", "tla_add", {"tla_add"}),  # both backends provide it
                ("--ops=all", "all", {"tla_add"}),
                ("--ops=chunk_fwd_o --ops tla_add,chunk_fwd_o", "tla_add,chunk_fwd_o", {"tla_add"}),
            ]
            for forwarded, native, dsl in cases:
                with self.subTest(forwarded=forwarded), mock.patch.dict(
                        os.environ, FLA_NPU_SOC="ascend950", FLA_NPU_OPS="tla_add",
                        FLA_NPU_BUILD_ARGS=forwarded + " -j4"):
                    loaded, root_metadata = _load_setup()
                    with mock.patch.object(setuptools, "setup") as setup:
                        runpy.run_path(str(REPO_ROOT / "torch_custom/fla_npu/setup.py"))
                        self.assertEqual(root_metadata["python_requires"], setup.call_args.kwargs["python_requires"])
                    self.assertEqual(selected_dsl_operators(), dsl)
                    self.assertEqual(wheel_python_tag(), f"cp3{sys.version_info.minor}" if dsl else "py3")
                    build = loaded["_build_run_package"]
                    run = mock.Mock()
                    with mock.patch.dict(build.__globals__, {
                            "REPO_ROOT": root, "_run": run, "_find_single_run_package": lambda: root / "out.run"}):
                        build()
                    command = run.call_args.args[0]
                    self.assertEqual([arg for arg in command if arg.startswith("--ops=")], [f"--ops={native}"])
                    self.assertIn("-j4", command)
            (native_source / "tla_add/CMakeLists.txt").unlink()
            with mock.patch.dict(os.environ, FLA_NPU_SOC="ascend950", FLA_NPU_OPS="chunk_fwd_o"):
                self.assertIsNone(native_ops_filter(root, "--ops=tla_add"))

    def test_dsl_only_wheel_exports_the_selected_adapter_without_an_opp(self) -> None:
        scripts = REPO_ROOT / "scripts"
        with mock.patch.object(sys, "path", [str(scripts), *sys.path]), tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
                os.environ, FLA_NPU_SOC="ascend950", FLA_NPU_OPS="tla_add", FLA_NPU_OVERLAY_OPS=""):
            from build_layer_manifest import write_layer_manifest
            from wheel_ops import stage_dsl_sources
            package = Path(tmp) / "fla_npu"
            source = REPO_ROOT / "torch_custom/fla_npu/fla_npu/ops/catlass_dsl"
            shutil.copytree(source, package / "ops/catlass_dsl")
            (package / "ops/ascendc").mkdir()
            (package / "ops/ascendc/_stable_hash.py").write_text("SOURCE_HASH = 'test'\n")
            (package / "opp").mkdir()
            stage_dsl_sources(package, adapter_only=True)
            write_layer_manifest(package, adapter_only=True)
            manifest = json.loads((package / "layer_manifest.json").read_text())
            self.assertEqual(manifest["exports"], ["npu_tla_add"])
            self.assertEqual(manifest["components"], ["adapter"])
            self.assertFalse((package / "opp").exists())
            with mock.patch.dict(os.environ, FLA_NPU_OPS="chunk_fwd_o"):
                stage_dsl_sources(package, adapter_only=False)
            self.assertFalse((package / "ops/catlass_dsl").exists())

    def test_scoped_package_build_runs_stable_aclnn_abi_gate(self) -> None:
        build_source = (REPO_ROOT / "build.sh").read_text(encoding="utf-8")
        ci_source = (REPO_ROOT / "ci" / "run_checks.sh").read_text(encoding="utf-8")
        self.assertIn("function check_stable_aclnn_abi", build_source)
        self.assertIn('include_args+=(--ops "${OPS_FILTER_VALUE}")', build_source)
        self.assertIn("check_stable_aclnn_abi", build_source)
        gate_source = build_source.split("function check_stable_aclnn_abi(){", 1)[1].split(
            "function build_package(){", 1)[0]
        self.assertIn("cannot disable the mandatory Stable-ABI launcher", gate_source)
        self.assertNotIn("ENFORCE_OVERLAY_ABI", build_source)
        self.assertNotIn("--enforce-overlay-abi", build_source)
        self.assertNotIn("check_stable_aclnn_abi", ci_source)

    def test_default_build_is_the_abi_free_one(self) -> None:
        """The default artifact must not pin the CPython/libtorch C++ ABI.

        The stable launcher is plain package data and the legacy extension is
        off, so no CPython ABI is involved -- but the payload is still built for
        one host platform, which is what the wheel has to say about itself.
        """

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLA_NPU_BUILD_STABLE_ABI", None)
            setup_globals, setup_kwargs = _load_setup()
            # The predicate reads os.environ, so it has to be called while the
            # environment under test is still in place.
            setup_globals["validate_build_options"]()
            distribution = setup_kwargs["distclass"]()
            self.assertFalse(distribution.is_pure())
            self.assertFalse(distribution.has_ext_modules())

    def test_default_wheel_is_tagged_by_platform_not_by_python(self) -> None:
        """py3-none-manylinux: one wheel per host, not one per Python minor.

        ``any`` would let pip install an aarch64 launcher on x86_64, and a
        cp3xx tag would multiply the release matrix for a wheel that carries no
        CPython extension at all.  The platform tag is the PEP 600 watermark
        every build claims, local builds included.
        """

        setup_globals, setup_kwargs = _load_setup()
        with mock.patch.dict(os.environ, {"FLA_NPU_ARCH": "aarch64"}):
            command = setup_globals["CMDCLASS"]["bdist_wheel"](
                setup_kwargs["distclass"]({
                    "name": "flash-linear-attention-npu-a2",
                    "version": "0"}))
            command.finalize_options()
            python, abi, platform = command.get_tag()
        self.assertEqual((python, abi), ("py3", "none"))
        self.assertNotEqual(platform, "any")
        self.assertEqual(platform, "manylinux_2_34_aarch64")

    def test_stable_launcher_cannot_be_turned_off(self) -> None:
        with mock.patch.dict(os.environ, {"FLA_NPU_BUILD_STABLE_ABI": "0"}):
            with self.assertRaisesRegex(RuntimeError, "mandatory Stable-ABI"):
                _load_setup()

    @staticmethod
    def _artifacts_globals() -> dict[str, object]:
        return runpy.run_path(str(REPO_ROOT / "scripts" / "fla_npu_artifacts.py"))

    @staticmethod
    def _public_version() -> str:
        text = (REPO_ROOT / "fla" / "__init__.py").read_text(encoding="utf-8")
        match = re.search(r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]', text, re.MULTILINE)
        assert match is not None, "fla/__init__.py carries no __version__"
        return match.group(1)

    def test_pypi_wheel_is_named_after_the_tier_and_the_arch(self) -> None:
        """One project per tier, one platform tag per arch, no build tag.

        pip picks the artifact from the distribution name and the wheel tags, so
        the name has to say both: the tier (which SoC the payload serves) and the
        arch (which host libraries it carries).  No flag is set here -- this is
        what every build, local or published, produces.
        """

        artifacts = self._artifacts_globals()
        version = self._public_version()
        for soc, tier in (("ascend910b", "a2"),
                          ("ascend910_93", "a3"),
                          ("ascend950", "a5"),
                          ("ascend960dt", "a6")):
            for arch in ("aarch64", "x86_64"):
                with mock.patch.dict(os.environ, {
                        "FLA_NPU_DISABLE_LOCAL_VERSION": "TRUE",
                        "FLA_NPU_SOC": soc,
                        "FLA_NPU_ARCH": arch}):
                    self.assertEqual(artifacts["get_tier"](), tier)
                    self.assertEqual(
                        artifacts["get_distribution_name"](),
                        f"flash-linear-attention-npu-{tier}")
                    py_tag = f"cp3{sys.version_info.minor}" if tier == "a5" else "py3"
                    self.assertEqual(
                        artifacts["get_wheel_filename"](REPO_ROOT),
                        f"flash_linear_attention_npu_{tier}-{version}-{py_tag}-none-"
                        f"manylinux_2_34_{arch}.whl")

    def test_soc_case_matches_between_wheel_metadata_and_build_command(self) -> None:
        for soc, tier in (("ascend910b", "a2"), ("ascend910_93", "a3"), ("ascend950", "a5")):
            for spelling in (soc, soc.capitalize(), soc.upper()):
                with self.subTest(soc=spelling), tempfile.TemporaryDirectory() as tmp, \
                        mock.patch.dict(os.environ, {
                            "FLA_NPU_SOC": spelling, "FLA_NPU_OPS": "", "FLA_NPU_BUILD_ARGS": "",
                        }):
                    loaded, metadata = _load_setup()
                    build = loaded["_build_run_package"]
                    run = mock.Mock()
                    artifact = Path(tmp) / "fla_npu_linux-x86_64.run"
                    with mock.patch.dict(build.__globals__, {
                        "REPO_ROOT": Path(tmp), "_run": run,
                        "_find_single_run_package": lambda: artifact,
                    }):
                        self.assertEqual(build(), artifact)
                    self.assertEqual(metadata["name"], f"flash-linear-attention-npu-{tier}")
                    command = run.call_args.args[0]
                    self.assertEqual([arg for arg in command if arg.startswith("--soc=")],
                                     [f"--soc={soc}"])

    def test_a5_triton_preflight_is_case_insensitive(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        try:
            loaded = runpy.run_path(str(REPO_ROOT / "scripts/check_npu_env.py"))
        finally:
            sys.path.pop(0)
        check = loaded["_check_triton_ascend_a5_compat"]
        for spelling in ("ascend950", "Ascend950", "ASCEND950"):
            for version, rejected in (("3.2.0", True), ("3.2.1", False), ("unknown", True)):
                with self.subTest(soc=spelling, version=version), \
                        mock.patch.dict(os.environ, {"FLA_NPU_SOC": spelling}):
                    failures = []
                    check(failures, version)
                    self.assertEqual(bool(failures), rejected)
                    if rejected:
                        self.assertIn("FLA_NPU_SOC=ascend950", failures[0])
        for spelling in ("Ascend910B", "ASCEND910_93"):
            with self.subTest(soc=spelling), mock.patch.dict(os.environ, {"FLA_NPU_SOC": spelling}):
                failures = []
                check(failures, "3.2.0")
                self.assertEqual(failures, [])

    def test_soc_normalization_preserves_default_and_rejects_unknown_tier(self) -> None:
        artifacts = self._artifacts_globals()
        with mock.patch.dict(os.environ):
            os.environ.pop("FLA_NPU_SOC", None)
            self.assertEqual(artifacts["get_soc"](), "ascend910b")
            os.environ["FLA_NPU_SOC"] = "Ascend999"
            self.assertEqual(artifacts["get_soc"](), "ascend999")
            with self.assertRaisesRegex(ValueError, "no published product tier"):
                artifacts["get_tier"]()

    def test_local_build_matches_the_published_name_and_tag(self) -> None:
        """An un-flagged build produces the published distribution identity.

        FLA_NPU_PYPI used to switch the distribution name, the platform tag and
        the embedded tier metadata, so a wheel built by a developer was a
        different project from the one users install: pip kept both, each owning
        ``fla_npu/``, and uninstalling either left the other behind.  The flag is
        inert now precisely so that the two cannot drift apart again.
        """

        artifacts = self._artifacts_globals()
        version = self._public_version()
        for soc, tier in (("ascend910b", "a2"),
                          ("ascend910_93", "a3"),
                          ("ascend950", "a5")):
            environment = {
                "FLA_NPU_DISABLE_LOCAL_VERSION": "TRUE",
                "FLA_NPU_SOC": soc,
                "FLA_NPU_ARCH": "aarch64",
            }
            with mock.patch.dict(os.environ, environment):
                os.environ.pop("FLA_NPU_PYPI", None)
                plain = (artifacts["get_distribution_name"](),
                         artifacts["get_wheel_filename"](REPO_ROOT))
            with mock.patch.dict(os.environ, dict(environment, FLA_NPU_PYPI="TRUE")):
                flagged = (artifacts["get_distribution_name"](),
                           artifacts["get_wheel_filename"](REPO_ROOT))
            self.assertEqual(plain, flagged)
            py_tag = f"cp3{sys.version_info.minor}" if tier == "a5" else "py3"
            self.assertEqual(
                plain,
                (f"flash-linear-attention-npu-{tier}",
                 f"flash_linear_attention_npu_{tier}-{version}-{py_tag}-none-"
                 "manylinux_2_34_aarch64.whl"))

    def test_daily_build_is_labelled_with_its_branch_and_the_release_is_not(self) -> None:
        """A daily build says ``<branch>_dev<commit>``; a release build says nothing.

        The published wheel carries the bare version from ``fla/__init__.py``, so a
        daily build of the same tree must not: daily wheels are handed out as a file,
        and two of them must never be indistinguishable from each other or from the
        release.  The label is also what makes ``pip install .`` replace a released
        wheel of the same version instead of skipping it as already satisfied.
        """

        artifacts = self._artifacts_globals()
        version = self._public_version()
        daily_base = re.sub(r"\.dev\d+$", "", version)
        for branch, label in (("main", "main"), ("v26.9.1", "26.9.1")):
            # A release line names itself in the public part; only the development
            # line has to name the branch in the local part.
            expected = f"{label}.dev0a1b2c3" if label != version else "dev0a1b2c3"
            with mock.patch.dict(os.environ, {
                    "FLA_NPU_BRANCH_NAME": branch,
                    "FLA_NPU_COMMIT_ID": "0a1b2c3d"}):
                os.environ.pop("FLA_NPU_DISABLE_LOCAL_VERSION", None)
                os.environ.pop("FLA_NPU_LOCAL_VERSION", None)
                self.assertEqual(artifacts["get_local_version"](REPO_ROOT),
                                 expected)
                self.assertEqual(artifacts["get_package_version"](REPO_ROOT),
                                 f"{daily_base}+{expected}")
                # The release switch is what keeps the three tiers of one release
                # on the single version the index expects.
                with mock.patch.dict(os.environ,
                                     {"FLA_NPU_DISABLE_LOCAL_VERSION": "TRUE"}):
                    self.assertEqual(artifacts["get_local_version"](REPO_ROOT), "")
                    self.assertEqual(artifacts["get_package_version"](REPO_ROOT),
                                     version)

        # Same rule stated as a property: whatever the branch is called, the local
        # part never repeats the public version.
        with mock.patch.dict(os.environ, {
                "FLA_NPU_BRANCH_NAME": f"v{version}" if version[0].isdigit() else version,
                "FLA_NPU_COMMIT_ID": "0a1b2c3d"}):
            os.environ.pop("FLA_NPU_DISABLE_LOCAL_VERSION", None)
            self.assertEqual(artifacts["get_local_version"](REPO_ROOT),
                             "dev0a1b2c3")

    def test_daily_build_of_a_development_line_drops_the_dev_number(self) -> None:
        """``26.10.0.dev0`` builds as ``26.10.0+main_dev<commit>``.

        The development line carries the next release as ``<next>.dev0`` in
        ``fla/__init__.py``.  A daily build of that line names the release it
        leads to, so the local part is the only thing that says "not released
        yet" -- and the gate has to read the same rule, or the wheel the build
        produces would be rejected by the gate that guards it.
        """

        artifacts = self._artifacts_globals()
        self.assertEqual(artifacts["daily_base_version"]("26.10.0.dev0"), "26.10.0")
        # A released version has nothing to drop, and the rule only eats the
        # ``.devN`` PEP 440 spells a development release with.
        self.assertEqual(artifacts["daily_base_version"]("26.9.1"), "26.9.1")
        self.assertEqual(artifacts["daily_base_version"]("26.10.0.dev"),
                         "26.10.0.dev")

        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))
        self.assertEqual(gate["DAILY_BASE_SUFFIX"].sub("", "26.10.0.dev0"),
                         "26.10.0")
        self.assertEqual(gate["DAILY_BASE_SUFFIX"].sub("", "26.9.1"), "26.9.1")

    def test_pypi_file_name_and_wheel_tag_agree(self) -> None:
        """The upload name and the METADATA tag come from two places.

        ``get_wheel_filename`` predicts the artifact for CI, while bdist_wheel
        writes the tag from ``get_tag``.  If they disagree, pip installs an
        aarch64 payload on x86_64 (or PyPI rejects linux_<arch> outright), which
        is only discovered after upload.
        """

        artifacts = self._artifacts_globals()
        for arch in ("aarch64", "x86_64"):
            with mock.patch.dict(os.environ, {
                    "FLA_NPU_SOC": "ascend950",
                    "FLA_NPU_ARCH": arch}):
                setup_globals, setup_kwargs = _load_setup()
                command = setup_globals["CMDCLASS"]["bdist_wheel"](
                    setup_kwargs["distclass"]({
                        "name": "flash-linear-attention-npu-a5",
                        "version": "0"}))
                command.finalize_options()
                python, abi, platform = command.get_tag()
                self.assertEqual((python, abi), (f"cp3{sys.version_info.minor}", "none"))
                self.assertEqual(setup_kwargs["python_requires"], f"==3.{sys.version_info.minor}.*")
                self.assertIn("ascend-catlass-dsl>=2.1", setup_kwargs["extras_require"]["catlass"])
                # PEP 600 tags only: this must not be linux_<arch> (the
                # sysconfig spelling), which PyPI rejects on upload.
                self.assertEqual(platform, f"manylinux_2_34_{arch}")
                self.assertTrue(
                    artifacts["get_wheel_filename"](REPO_ROOT).endswith(
                        f"-{platform}.whl"))

    def test_release_gate_and_pypi_helper_claim_the_same_glibc(self) -> None:
        """The tag the build writes and the watermark the gate asserts are one.

        A mismatch publishes a wheel labelled for an older glibc than its
        payload can load on, or blocks a release that is actually fine.
        """

        artifacts = self._artifacts_globals()
        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))
        self.assertEqual(gate["EXPECTED_PLATFORM_PREFIX"],
                         artifacts["WHEEL_PLATFORM_TAG"])
        self.assertEqual(
            gate["DEFAULT_MAX_GLIBC"],
            artifacts["WHEEL_PLATFORM_TAG"].removeprefix("manylinux_").replace("_", "."))

    def test_tier_metadata_is_generated_for_every_build(self) -> None:
        """Every wheel records its tier, so a local build behaves like the release.

        scripts/check_pypi_wheel.py reads TIER to catch a wheel published under
        the wrong project, and the version promise is generated from
        scripts/npu_compat.py so the guard cannot drift from the README.
        Generating it only for published wheels left a developer building from
        source unable to see the import-time advisory at all.
        """

        package_dir = REPO_ROOT / "torch_custom" / "fla_npu" / "fla_npu"
        build_meta = package_dir / "_build_meta.py"
        compat_py = package_dir / "_compat.py"
        try:
            with mock.patch.dict(os.environ, {"FLA_NPU_SOC": "ascend950"}):
                os.environ.pop("FLA_NPU_PYPI", None)
                setup_globals, _ = _load_setup()
                setup_globals["_write_runtime_meta"]()
            self.assertIn("TIER = 'a5'", build_meta.read_text(encoding="utf-8"))
            compat = compat_py.read_text(encoding="utf-8")
            self.assertIn("MIN_CANN = '9.0.0'", compat)
            self.assertIn("MIN_TORCH = '2.7.1'", compat)

            # Rebuilding another tier must overwrite, never inherit, the marker.
            with mock.patch.dict(os.environ, {"FLA_NPU_SOC": "ascend910b"}):
                setup_globals["_write_runtime_meta"]()
            self.assertIn("TIER = 'a2'", build_meta.read_text(encoding="utf-8"))
            self.assertIn("MIN_CANN = '8.5.2'",
                          compat_py.read_text(encoding="utf-8"))
        finally:
            build_meta.unlink(missing_ok=True)
            compat_py.unlink(missing_ok=True)

    def _write_release_wheel(self, path: Path, *, tier: str, soc: str,
                             declared_tier: str | None = None,
                             prefix: str = "", version: str = "26.9.0", dsl_minor: int | None = None) -> None:
        """A minimal wheel with the file name, metadata and payload the gate reads."""

        info = f"flash_linear_attention_npu_{tier}-{version}.dist-info"
        vendor = "fla_npu/opp/vendors/fla_npu_transformer"
        entries = {
            "fla_npu/libfla_npu_stable.so": b"\x7fELF stable",
            "fla_npu/ops/ascendc/_stable_hash.py": b"SOURCE_HASH = '0123456789abcdef0123456789abcdef'\n",
            "fla_npu/_build_meta.py": f"TIER = {declared_tier or tier!r}\n".encode(),
            "fla_npu/_compat.py": b"MIN_CANN = '8.5.2'\nMIN_TORCH = '2.7.1'\n",
            f"{vendor}/op_api/lib/libcust_opapi.so": b"\x7fELF opapi",
            f"{vendor}/op_impl/ai_core/tbe/kernel/{soc}/demo/demo.o": b"kernel",
            f"{vendor}/op_impl/ai_core/tbe/config/{soc}/aic-ops-info.json": b"{}",
        }
        requires_python = ">=3.9"
        extras = ""
        if dsl_minor is not None:
            requires_python = f"==3.{dsl_minor}.*"
            extras = 'Provides-Extra: catlass\nRequires-Dist: ascend-catlass-dsl>=2.1; extra == "catlass"\n'
            for rel in ("runtime.py", "tla_add.py", "kernels/tla_add.py"):
                entries["fla_npu/ops/catlass_dsl/" + rel] = b"# source\n"
            entries[f"{info}/WHEEL"] = f"Tag: cp3{dsl_minor}-none-manylinux_2_34_aarch64\n".encode()
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{info}/METADATA", (
                "Metadata-Version: 2.1\n"
                f"Name: flash-linear-attention-npu-{tier}\n"
                f"Version: {version}\n"
                f"Requires-Python: {requires_python}\n"
                f"{extras}"
                "Requires-Dist: torch>=2.7.1\n"
                "Requires-Dist: torch_npu>=2.7.1\n"))
            for name, payload in entries.items():
                archive.writestr(f"{prefix}{name}", payload)
            archive.writestr(f"{info}/RECORD",
                             f"{info}/METADATA,,\n{info}/RECORD,,\n")

    def test_gate_validates_all_four_catlass_python_wheels(self):
        gate = runpy.run_path(str(REPO_ROOT / "scripts/check_pypi_wheel.py"))
        with tempfile.TemporaryDirectory() as tmp, mock.patch("shutil.which", return_value=None):
            for minor in (10, 11, 12, 13):
                wheel = Path(tmp) / f"flash_linear_attention_npu_a5-26.9.0-cp3{minor}-none-manylinux_2_34_aarch64.whl"
                kwargs = dict(expect_tier="a5", expect_arch="aarch64", expect_version="26.9.0",
                              require_offline_bundle=False, max_glibc="2.34", max_glibcxx="3.4.29",
                              allow_missing_readelf=True)
                self._write_release_wheel(wheel, tier="a5", soc="ascend950", dsl_minor=minor)
                gate["check_wheel"](wheel, **kwargs)
                other_minor = 11 if minor == 10 else 10
                self._write_release_wheel(wheel, tier="a5", soc="ascend950", dsl_minor=other_minor)
                with self.assertRaisesRegex(gate["CheckFailure"], "Requires-Python"):
                    gate["check_wheel"](wheel, **kwargs)

    def test_release_gate_rejects_a_mislabelled_tiered_wheel(self) -> None:
        """The upload gate has to fail on the wheels a user would trip over.

        Its ELF checks need readelf, so the structural checks are exercised here
        and the ELF ones run against the real wheel in CI (and locally on Linux).
        """

        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))

        def run_gate(wheel: Path):
            return gate["check_wheel"](
                wheel,
                expect_tier="a2",
                expect_arch="aarch64",
                expect_version="26.9.0",
                require_offline_bundle=False,
                max_glibc="2.28",
                max_glibcxx="3.4.29",
                allow_missing_readelf=True,
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / (
                "flash_linear_attention_npu_a2-26.9.0-py3-none-"
                "manylinux_2_34_aarch64.whl")
            self._write_release_wheel(wheel, tier="a2", soc="ascend910b")
            with mock.patch("shutil.which", return_value=None):
                notes = run_gate(wheel)
            self.assertTrue(any("kernel" in note for note in notes), notes)

            # A wheel whose tier marker contradicts its name installs under the
            # wrong project and serves the wrong SoC.
            self._write_release_wheel(wheel, tier="a2", soc="ascend910b",
                                      declared_tier="a5")
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaisesRegex(gate["CheckFailure"], "TIER"):
                    run_gate(wheel)

            # Kernels for another SoC: the file name promises a2, the payload
            # carries 950 kernels.
            self._write_release_wheel(wheel, tier="a2", soc="ascend950")
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaisesRegex(gate["CheckFailure"], "kernels"):
                    run_gate(wheel)

    def test_release_gate_tells_a_daily_build_from_a_release(self) -> None:
        """The gate is strict by default; a daily build has to say it is one.

        A daily wheel is ``<release>+<branch>_dev<commit>``.  If the gate accepted
        that by default, the same command that guards an upload would also let a
        daily artifact through, so a local version is rejected unless the caller
        declares the build as a daily one.
        """

        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))

        def run_gate(wheel: Path, *, allow_local_version: bool,
                     expect_version: str = "26.9.0"):
            return gate["check_wheel"](
                wheel,
                expect_tier="a2",
                expect_arch="aarch64",
                expect_version=expect_version,
                allow_local_version=allow_local_version,
                require_offline_bundle=False,
                max_glibc="2.34",
                max_glibcxx="3.4.29",
                allow_missing_readelf=True,
            )

        daily_version = "26.9.0+dev989856a"
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / (
                f"flash_linear_attention_npu_a2-{daily_version}-py3-none-"
                "manylinux_2_34_aarch64.whl")
            self._write_release_wheel(wheel, tier="a2", soc="ascend910b",
                                      version=daily_version)
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaisesRegex(gate["CheckFailure"],
                                            r"allow-local-version"):
                    run_gate(wheel, allow_local_version=False)
                run_gate(wheel, allow_local_version=True)

            # The same daily shape built from another tree still fails: the flag
            # must not double as "any version is fine".
            self._write_release_wheel(wheel, tier="a2", soc="ascend910b",
                                      version="26.9.1+dev989856a")
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaisesRegex(gate["CheckFailure"], "daily build"):
                    run_gate(wheel, allow_local_version=True)

            # A daily build of the development line: the wheel drops the
            # ``.dev0`` that ``__version__`` carries, and the gate reads the same
            # rule instead of demanding the version it will never see.
            self._write_release_wheel(wheel, tier="a2", soc="ascend910b",
                                      version="26.10.0+main.dev0a1b2c3")
            with mock.patch("shutil.which", return_value=None):
                run_gate(wheel, allow_local_version=True,
                         expect_version="26.10.0.dev0")
                with self.assertRaisesRegex(gate["CheckFailure"], "daily build"):
                    run_gate(wheel, allow_local_version=True,
                             expect_version="26.10.1.dev0")

    def test_release_gate_accepts_wheels_staged_under_data_purelib(self) -> None:
        """The layout setup.py really produces has to pass the gate.

        FlaNpuBdistWheel.finalize_options forces root_is_pure = False while the
        staged payload stays pure Python plus the launcher, so setuptools writes
        every member under ``<dist>.data/purelib/``.  Matching only top-level
        members would fail every real wheel even though pip installs it into
        site-packages just the same.
        """

        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / (
                "flash_linear_attention_npu_a2-26.9.0-py3-none-"
                "manylinux_2_34_aarch64.whl")
            self._write_release_wheel(
                wheel, tier="a2", soc="ascend910b",
                prefix="flash_linear_attention_npu_a2-26.9.0.data/purelib/")
            with mock.patch("shutil.which", return_value=None):
                notes = gate["check_wheel"](
                    wheel,
                    expect_tier="a2",
                    expect_arch="aarch64",
                    expect_version="26.9.0",
                    require_offline_bundle=False,
                        max_glibc="2.34",
                    max_glibcxx="3.4.29",
                    allow_missing_readelf=True,
                )
        self.assertTrue(any("kernel" in note for note in notes), notes)
        self.assertTrue(any("purelib" in note for note in notes), notes)

    def test_release_gate_rejects_missing_stable_payload_and_old_backends(self) -> None:
        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))
        cases = (
            ("fla_npu/libfla_npu_stable.so", None, "Stable-ABI launcher"),
            ("fla_npu/ops/ascendc/_stable_hash.py", None, "build stamp"),
            ("fla_npu/libfla_npu_stable.so", b"", "launcher is empty"),
            ("fla_npu/ops/ascendc/_stable_hash.py", b"", "Invalid Stable-ABI build stamp"),
            ("fla_npu/ops/ascendc/_stable_hash.py", b"SOURCE_HASH = 'unknown'", "Invalid Stable-ABI build stamp"),
            ("fla_npu/ops/ascendc/_stable_hash.py", b"SOURCE_HASH = call()", "Invalid Stable-ABI build stamp"),
            ("fla_npu/custom_aclnn_extension_lib.cpython-311.so", b"old", "removed backend"),
            ("fla_npu/ops/ascendc/_aclnn_ctypes.py", b"old", "removed backend"),
            ("fla_npu/ops/ascendc/_runtime.py", b"old", "removed backend"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / (
                "flash_linear_attention_npu_a5-26.9.0-py3-none-"
                "manylinux_2_34_x86_64.whl")
            for member, value, message in cases:
                with self.subTest(member=member):
                    self._write_release_wheel(wheel, tier="a5", soc="ascend950")
                    with zipfile.ZipFile(wheel) as archive:
                        payload = {i.filename: archive.read(i.filename) for i in archive.infolist()}
                    if value is None:
                        payload.pop(member)
                    else:
                        payload[member] = value
                    with zipfile.ZipFile(wheel, "w") as archive:
                        for name, blob in payload.items():
                            archive.writestr(name, blob)
                    with mock.patch("shutil.which", return_value=None):
                        with self.assertRaisesRegex(gate["CheckFailure"], message):
                            gate["check_wheel"](
                                wheel, expect_tier="a5", expect_arch="x86_64",
                                expect_version="26.9.0", require_offline_bundle=False,
                                max_glibc="2.34", max_glibcxx="3.4.29",
                                allow_missing_readelf=True,
                            )

    def test_release_gate_requires_each_runtime_dependency(self) -> None:
        gate = runpy.run_path(str(REPO_ROOT / "scripts" / "check_pypi_wheel.py"))
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / (
                "flash_linear_attention_npu_a5-26.9.0-py3-none-manylinux_2_34_x86_64.whl")
            for pin in ("torch>=2.7.1", "torch_npu>=2.7.1"):
                with self.subTest(pin=pin):
                    self._write_release_wheel(wheel, tier="a5", soc="ascend950")
                    with zipfile.ZipFile(wheel) as archive:
                        payload = {name: archive.read(name) for name in archive.namelist()}
                    meta = next(name for name in payload if name.endswith("/METADATA"))
                    payload[meta] = payload[meta].replace(f"Requires-Dist: {pin}\n".encode(), b"")
                    with zipfile.ZipFile(wheel, "w") as archive:
                        for name, blob in payload.items():
                            archive.writestr(name, blob)
                    with self.assertRaisesRegex(gate["CheckFailure"], re.escape(pin)):
                        gate["check_wheel"](
                            wheel, expect_tier="a5", expect_arch="x86_64",
                            expect_version="26.9.0", require_offline_bundle=False,
                            max_glibc="2.34", max_glibcxx="3.4.29", allow_missing_readelf=True,
                        )

    def _write_minimal_wheel(self, path: Path, entries: dict) -> None:
        info = "demo-1.0.dist-info"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{info}/METADATA", (
                "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n"
                "Requires-Dist: numpy\n"))
            for name, payload in entries.items():
                archive.writestr(name, payload)
            archive.writestr(f"{info}/RECORD",
                             f"{info}/METADATA,,\n{info}/RECORD,,\n")

    @staticmethod
    def _wheel_metadata(wheel: Path) -> str:
        with zipfile.ZipFile(wheel) as archive:
            name = next(entry for entry in archive.namelist()
                        if entry.endswith("METADATA"))
            return archive.read(name).decode("utf-8")

    def test_abi_free_wheel_declares_a_torch_lower_bound(self) -> None:
        """One wheel for every torch above the floor, not an exact pin.

        The Stable-ABI launcher resolves its aoti_torch_* symbols at load, so
        what it needs is a minimum version rather than the exact build it was
        compiled against.
        """

        build_wheel = runpy.run_path(str(REPO_ROOT / "scripts" / "build_wheel.py"))
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / "demo-1.0-py3-none-any.whl"
            self._write_minimal_wheel(
                wheel, {"fla_npu/libfla_npu_stable.so": b"\x7fELF",
                        "fla_npu/ops/ascendc/_stable_hash.py": b"SOURCE_HASH = '0123456789abcdef0123456789abcdef'"})
            build_wheel["_inject_runtime_pins"](wheel)
            text = self._wheel_metadata(wheel)
        self.assertIn("Requires-Dist: torch>=2.7.1", text)
        self.assertIn("Requires-Dist: torch_npu>=2.7.1", text)
        self.assertNotIn("Requires-Dist: torch==", text)

    def test_wheel_without_launcher_cannot_be_finalized(self) -> None:
        build_wheel = runpy.run_path(str(REPO_ROOT / "scripts" / "build_wheel.py"))
        with tempfile.TemporaryDirectory() as temp_dir:
            wheel = Path(temp_dir) / "demo-1.0-py3-none-any.whl"
            self._write_minimal_wheel(wheel, {"fla_npu/__init__.py": b""})
            with self.assertRaisesRegex(RuntimeError, "required Stable-ABI payload"):
                build_wheel["_inject_runtime_pins"](wheel)

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_generated_set_env_is_idempotent(self) -> None:
        rewrite_set_env = self.setup_globals["_rewrite_set_env"]

        with tempfile.TemporaryDirectory() as temp_dir:
            vendor_dir = (
                Path(temp_dir) / "opp" / "vendors" / "fla_npu_transformer"
            )
            rewrite_set_env(vendor_dir)
            set_env = vendor_dir / "bin" / "set_env.bash"
            script = f"""
set -euo pipefail
unset ASCEND_CUSTOM_OPP_PATH LD_LIBRARY_PATH FLA_NPU_OPP_PATH FLA_NPU_OP_API_LIB
source {set_env!s}
source {set_env!s}
[[ "${{ASCEND_CUSTOM_OPP_PATH}}" == "{vendor_dir}" ]]
[[ -z "${{LD_LIBRARY_PATH-}}" ]]
[[ "${{FLA_NPU_OPP_PATH}}" == "{vendor_dir.parent.parent}" ]]
[[ "${{FLA_NPU_OP_API_LIB}}" == "{vendor_dir}/op_api/lib/libcust_opapi.so" ]]
"""
            subprocess.run(["bash", "-c", script], check=True)

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_generated_set_env_normalizes_overlay_order(self) -> None:
        rewrite_set_env = self.setup_globals["_rewrite_set_env"]

        with tempfile.TemporaryDirectory() as temp_dir:
            vendors = Path(temp_dir) / "opp" / "vendors"
            base = vendors / "fla_npu_transformer"
            overlay = vendors / "fla_npu_overlay_transformer"
            base.mkdir(parents=True)
            overlay.mkdir()
            (vendors / "config.ini").write_text(
                "load_priority=fla_npu_overlay_transformer,fla_npu_transformer\n",
                encoding="utf-8",
            )
            rewrite_set_env(base)
            rewrite_set_env(overlay)
            base_env = base / "bin" / "set_env.bash"
            overlay_env = overlay / "bin" / "set_env.bash"
            external = Path(temp_dir) / "external-vendor"
            script = f"""
set -euo pipefail
ASCEND_CUSTOM_OPP_PATH="{base}:{external}:{overlay}:{vendors.parent}:{overlay}/op_api/lib"
source {overlay_env!s}
source {base_env!s}
[[ "${{ASCEND_CUSTOM_OPP_PATH}}" == "{overlay}:{base}:{external}" ]]
ASCEND_CUSTOM_OPP_PATH="{overlay}:{base}:{external}"
source {base_env!s}
source {overlay_env!s}
[[ "${{ASCEND_CUSTOM_OPP_PATH}}" == "{overlay}:{base}:{external}" ]]
"""
            subprocess.run(["bash", "-c", script], check=True)

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_shell_pth_and_runtime_agree_on_overlay_selection(self) -> None:
        installer = runpy.run_path(str(RUNTIME_SOURCE.with_name("install_opp.py")))
        generators = (self.setup_globals["_rewrite_set_env"], installer["_write_set_env"],
                      _load_run_package_finalizer()["_write_set_env"])
        with tempfile.TemporaryDirectory() as temp_dir:
            site = Path(temp_dir) / "site"
            runtime, base, _ = _create_runtime_package(site)
            a, b = (base.parent / ("fla_npu_overlay_" + name) for name in ("Z", "a"))
            for vendor in (base, a, b):
                _create_minimal_vendor(vendor)
            hook = site / "fla_npu_opp_env.py"
            shutil.copy2(REPO_ROOT / "torch_custom/fla_npu/fla_npu_opp_env.py", hook)
            config = base.parent / "config.ini"
            external = str(Path(temp_dir) / "external")
            # Explicit expectations are independent of all three implementations.
            cases = ((None, [b, a, base]), ("", [base]), (" \t ", [base]),
                     ("::", [base]), (" \t:: ", [base]),
                     (f"{b.name}:{a.name}:{b.name}", [b, a, base]),
                     (a.name, [a, base]), ("fla_npu_overlay_missing", [base]),
                     ("../fla_npu_overlay_a:fla_npu_transformer", [base]))
            import shlex

            for generate in generators:
                for vendor in (base, a):
                    generate(vendor)
                    for selection, expected in cases:
                        with self.subTest(generator=generate.__code__.co_filename,
                                          sourced=vendor.name, selection=selection):
                            config.write_text(f"load_priority={b.name},{base.name},{a.name}\n")
                            env = {k: v for k, v in os.environ.items() if not k.startswith("FLA_NPU_")}
                            env.update(ASCEND_HOME_PATH="/fake/cann", FLA_NPU_DISABLE_PTH="1",
                                       ASCEND_CUSTOM_OPP_PATH=f"{base}:{external}:{a}:{base.parent.parent}",
                                       FLA_NPU_OP_API_LIB=str(a / "op_api/lib/libcust_opapi.so"),
                                       FLA_NPU_OP_API_LIBS=str(a / "op_api/lib/libcust_opapi.so"))
                            if selection is not None:
                                env["FLA_NPU_OVERLAY_VENDOR"] = selection
                            keys = ("ASCEND_CUSTOM_OPP_PATH", "FLA_NPU_OP_API_LIB", "FLA_NPU_OP_API_LIBS")
                            dump = "import os,json; print(json.dumps({k:os.environ.get(k) for k in " + repr(keys) + "}))"
                            shell = ("set -euo pipefail\nsource " + shlex.quote(str(vendor / "bin/set_env.bash"))
                                     + "\nsource " + shlex.quote(str(vendor / "bin/set_env.bash"))
                                     + "\n" + shlex.quote(sys.executable) + " -S -c " + shlex.quote(dump))
                            result = subprocess.run(["bash", "-c", shell], env=env, text=True,
                                                    check=True, capture_output=True)
                            prepared = json.loads(result.stdout)
                            expected_paths = [str(p) for p in expected] + [external]
                            self.assertEqual(prepared["ASCEND_CUSTOM_OPP_PATH"].split(":"), expected_paths)
                            expected_libs = [str(p / "op_api/lib/libcust_opapi.so") for p in expected]
                            self.assertEqual(prepared["FLA_NPU_OP_API_LIBS"].split(":"), expected_libs)
                            self.assertEqual(prepared["FLA_NPU_OP_API_LIB"], expected_libs[-1])
                            # Capture what an earlier CANN initialization sees;
                            # later root import must not change its vendor order.
                            with mock.patch.dict(os.environ, {**env, **prepared}, clear=True), \
                                    mock.patch("ctypes.CDLL", return_value=mock.sentinel.library):
                                _load_runtime(runtime)
                                self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":"), expected_paths)
                                self.assertEqual(os.environ["FLA_NPU_OP_API_LIBS"].split(":"), expected_libs)
                            with mock.patch.dict(os.environ, env, clear=True):
                                del os.environ["FLA_NPU_DISABLE_PTH"]
                                runpy.run_path(str(hook))
                                self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":"), expected_paths)
                    config.unlink()
                    env.pop("FLA_NPU_OVERLAY_VENDOR", None)
                    result = subprocess.run(["bash", "-c", shell], env=env, text=True,
                                            check=True, capture_output=True)
                    self.assertEqual(json.loads(result.stdout)["ASCEND_CUSTOM_OPP_PATH"].split(":"),
                                     [str(a), str(b), str(base), external])

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_set_env_preserves_standalone_external_vendor(self) -> None:
        import shlex

        installer = runpy.run_path(str(RUNTIME_SOURCE.with_name("install_opp.py")))
        with tempfile.TemporaryDirectory() as temp_dir:
            vendor = Path(temp_dir) / "opp/vendors/standalone_vendor"
            for generate in (self.setup_globals["_rewrite_set_env"], installer["_write_set_env"],
                             _load_run_package_finalizer()["_write_set_env"]):
                generate(vendor)
                env = {k: v for k, v in os.environ.items() if not k.startswith("FLA_NPU_")}
                env.update(FLA_NPU_OVERLAY_VENDOR="", ASCEND_CUSTOM_OPP_PATH="")
                script = ("set -euo pipefail\nsource " + shlex.quote(str(vendor / "bin/set_env.bash"))
                          + '\n[[ "$ASCEND_CUSTOM_OPP_PATH" == ' + shlex.quote(str(vendor)) + ' ]]'
                          + '\n[[ "$FLA_NPU_OP_API_LIB" == "$FLA_NPU_OP_API_LIBS" ]]')
                subprocess.run(["bash", "-c", script], env=env, check=True)

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_resourcing_scripts_updates_overlay_selection(self) -> None:
        import shlex

        installer = runpy.run_path(str(RUNTIME_SOURCE.with_name("install_opp.py")))
        generators = (self.setup_globals["_rewrite_set_env"], installer["_write_set_env"],
                      _load_run_package_finalizer()["_write_set_env"])
        with tempfile.TemporaryDirectory() as temp_dir:
            vendors = Path(temp_dir) / "opp/vendors"
            base = vendors / "fla_npu_transformer"
            overlay = vendors / "fla_npu_overlay_demo"
            external = str(Path(temp_dir) / "external")
            base.mkdir(parents=True)
            overlay.mkdir()
            (vendors / "config.ini").write_text(
                f"load_priority={overlay.name},{base.name}\n", encoding="utf-8")
            base_lib = str(base / "op_api/lib/libcust_opapi.so")
            overlay_lib = str(overlay / "op_api/lib/libcust_opapi.so")
            # A wheel-written base script and an installer-written overlay script
            # must also agree when sourced in either order within one shell.
            installer["_write_set_env"](overlay)
            for generate in generators:
                generate(base)
                for order in ((base, overlay), (overlay, base)):
                    with self.subTest(generator=generate.__code__.co_filename,
                                      order=[vendor.name for vendor in order]):
                        source = "\n".join(
                            "source " + shlex.quote(str(vendor / "bin/set_env.bash"))
                            for vendor in order)
                        script = ["set -euo pipefail"]
                        for selection, paths, libs in (
                            ("unset FLA_NPU_OVERLAY_VENDOR", f"{overlay}:{base}:{external}",
                             f"{overlay_lib}:{base_lib}"),
                            ("export FLA_NPU_OVERLAY_VENDOR=''", f"{base}:{external}", base_lib),
                            ("export FLA_NPU_OVERLAY_VENDOR=" + shlex.quote(overlay.name),
                             f"{overlay}:{base}:{external}", f"{overlay_lib}:{base_lib}"),
                        ):
                            script.extend((selection, source,
                                           '[[ "$ASCEND_CUSTOM_OPP_PATH" == ' + shlex.quote(paths) + ' ]]',
                                           '[[ "$FLA_NPU_OP_API_LIBS" == ' + shlex.quote(libs) + ' ]]',
                                           '[[ "$FLA_NPU_OP_API_LIB" == ' + shlex.quote(base_lib) + ' ]]',
                                           '[[ "$LD_LIBRARY_PATH" == /external/cann/lib ]]'))
                        env = {k: v for k, v in os.environ.items() if not k.startswith("FLA_NPU_")}
                        env.update(ASCEND_CUSTOM_OPP_PATH=external,
                                   LD_LIBRARY_PATH="/external/cann/lib")
                        subprocess.run(["bash", "-c", "\n".join(script)], env=env,
                                       check=True, capture_output=True, text=True)

    def test_external_opp_install_removes_conflicting_alias(self) -> None:
        install_opp_globals = runpy.run_path(
            str(
                REPO_ROOT
                / "torch_custom"
                / "fla_npu"
                / "fla_npu"
                / "install_opp.py"
            )
        )
        install_opp = install_opp_globals["install_opp"]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            package_opp_root = temp_root / "package-opp"
            vendor_src = (
                package_opp_root
                / "vendors"
                / "fla_npu_transformer"
            )
            _create_minimal_vendor(vendor_src, include_alias=True)
            install_opp.__globals__["PACKAGE_OPP_ROOT"] = package_opp_root

            install_root = temp_root / "external-opp"
            install_opp(install_root)
            installed_vendor = (
                install_root
                / "vendors"
                / "fla_npu_transformer"
            )
            self.assertTrue(
                (installed_vendor / "op_api" / "lib" / "libcust_opapi.so").is_file()
            )
            self.assertFalse(
                (installed_vendor / "op_api" / "lib" / "libopapi.so").exists()
            )

    @unittest.skipUnless(shutil.which("bash"), "requires bash; exercised by Linux CI")
    def test_run_package_overlay_finalization_is_idempotent(self) -> None:
        finalize_wheel_opp = _load_run_package_finalizer()["finalize_wheel_opp"]

        with tempfile.TemporaryDirectory() as temp_dir:
            site_root = Path(temp_dir) / "site-packages"
            package_dir = site_root / "fla_npu"
            vendor_dir = (
                package_dir / "opp" / "vendors" / "fla_npu_transformer"
            )
            _create_minimal_vendor(vendor_dir, include_alias=True)
            config = package_dir / "opp" / "vendors" / "config.ini"
            config.write_text("load_priority=fla_npu_transformer\n", encoding="utf-8")

            # A tiered name is what a real install looks like now: the run
            # package finalizer has to find it, not only the old base name.
            dist_info = site_root / "flash_linear_attention_npu_a3-1.0.dist-info"
            dist_info.mkdir(parents=True)
            record = dist_info / "RECORD"
            with record.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, lineterminator="\n").writerows(
                    [
                        ["fla_npu/__init__.py", "", ""],
                        ["fla_npu/opp/stale-from-older-overlay.json", "", ""],
                        [f"{dist_info.name}/RECORD", "", ""],
                    ]
                )

            finalize_wheel_opp(package_dir)
            first_record = record.read_bytes()
            first_set_env = (vendor_dir / "bin" / "set_env.bash").read_bytes()
            finalize_wheel_opp(package_dir)

            self.assertEqual(record.read_bytes(), first_record)
            self.assertEqual(
                (vendor_dir / "bin" / "set_env.bash").read_bytes(),
                first_set_env,
            )
            self.assertTrue(
                (vendor_dir / "op_api" / "lib" / "libcust_opapi.so").is_file()
            )
            self.assertFalse((package_dir / "_lib").exists())
            self.assertFalse(
                (vendor_dir / "op_api" / "lib" / "libopapi.so").exists()
            )

            with record.open("r", encoding="utf-8", newline="") as handle:
                recorded_paths = {row[0] for row in csv.reader(handle) if row}
            current_opp_paths = {
                path.relative_to(site_root).as_posix()
                for path in (package_dir / "opp").rglob("*")
                if path.is_file() or path.is_symlink()
            }
            self.assertTrue(current_opp_paths.issubset(recorded_paths))
            self.assertNotIn(
                "fla_npu/opp/stale-from-older-overlay.json",
                recorded_paths,
            )
            self.assertIn("fla_npu/__init__.py", recorded_paths)

            set_env = vendor_dir / "bin" / "set_env.bash"
            script = f"""
set -euo pipefail
unset ASCEND_CUSTOM_OPP_PATH LD_LIBRARY_PATH FLA_NPU_OPP_PATH FLA_NPU_OP_API_LIB
source {set_env!s}
source {set_env!s}
[[ "${{ASCEND_CUSTOM_OPP_PATH}}" == "{vendor_dir}" ]]
[[ -z "${{LD_LIBRARY_PATH-}}" ]]
[[ "${{FLA_NPU_OPP_PATH}}" == "{vendor_dir.parent.parent}" ]]
[[ "${{FLA_NPU_OP_API_LIB}}" == "{vendor_dir}/op_api/lib/libcust_opapi.so" ]]
"""
            subprocess.run(["bash", "-c", script], check=True)

            dynamic_dir = (
                vendor_dir
                / "op_impl"
                / "ai_core"
                / "tbe"
                / "fla_npu_transformer_impl"
                / "dynamic"
            )
            dynamic_dir.mkdir(parents=True)
            source = dynamic_dir / "sample.py"
            source.write_text("VALUE = 1\n", encoding="utf-8")
            bytecode = dynamic_dir / "__pycache__" / "sample.cpython-311.pyc"
            bytecode.parent.mkdir()
            bytecode.write_bytes(b"generated-by-pip")
            finalize_wheel_opp(package_dir)

            bytecode_relative = bytecode.relative_to(site_root).as_posix()
            with record.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            for row in rows:
                if row and row[0] == bytecode_relative:
                    row[1:] = ["", ""]
            with record.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, lineterminator="\n").writerows(rows)

            checker = runpy.run_path(
                str(REPO_ROOT / "scripts" / "check_install_workflows.py")
            )
            checker["_assert_record_covers_opp"](package_dir)
            self.assertNotIn(
                bytecode_relative,
                checker["_manifest_from_directory"](package_dir),
            )

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux shell required")
    def test_builtin_run_rejects_base_with_only_vendor_directory(self) -> None:
        installer = REPO_ROOT / "scripts/package/ops_transformer/scripts/install.sh"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scripts = root / "share/info/ops_transformer/script"
            scripts.mkdir(parents=True)
            (root / "ops_transformer/packages/vendors/fla_npu_transformer").mkdir(parents=True)
            base = root / "wheel/opp"
            vendor = base / "vendors/fla_npu_transformer"
            vendor.mkdir(parents=True)
            script = """
set -eu
source <(sed -n '/^install_wheel_opp_package() {/,/^}/p' "$1")
IS_INSTALL=y
CURR_PATH="$2"
base="$3"
get_wheel_opp_root() { echo "$base"; }
logandprint() { echo "$*"; }
exitlog() { :; }
install_wheel_opp_package
"""
            result = subprocess.run(["bash", "-c", script, "bash", str(installer), str(scripts), str(base)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("base wheel with embedded OPP", result.stdout)
            self.assertIn(str(vendor / "op_api/lib/libcust_opapi.so"), result.stdout)
            self.assertEqual(list(vendor.iterdir()), [])

    def test_builtin_run_installer_keeps_legacy_finalizer(self) -> None:
        installers = (
            REPO_ROOT
            / "scripts"
            / "package"
            / "ops_transformer"
            / "scripts"
            / "install.sh",
        )
        for installer in installers:
            with self.subTest(installer=installer):
                source = installer.read_text(encoding="utf-8")
                self.assertIn('finalize_wheel_opp "${wheel_opp_root}"', source)
                self.assertNotIn(
                    '"${dst_vendor}/op_api/lib/libopapi.so"',
                    source,
                )

        custom_build = (REPO_ROOT / "cmake" / "custom_build.cmake").read_text(
            encoding="utf-8"
        )
        self.assertIn("finalize_wheel_opp.py", custom_build)

    def test_standalone_build_has_no_legacy_codegen_or_extension(self) -> None:
        setup_source = (REPO_ROOT / "torch_custom/fla_npu/setup.py").read_text(encoding="utf-8")
        build_source = (REPO_ROOT / "torch_custom/fla_npu/build.sh").read_text(encoding="utf-8")
        self.assertNotIn("CppExtension", setup_source)
        self.assertNotIn("bash gen.sh", build_source)
        self.assertFalse((REPO_ROOT / "torch_custom/fla_npu/gen.sh").exists())

    def test_public_environment_diagnostic_recognizes_packaged_opapi(self) -> None:
        collector = runpy.run_path(str(REPO_ROOT / "scripts" / "collect_public_env.py"))
        has_op_api = collector["_has_op_api"]

        with tempfile.TemporaryDirectory() as temp_dir:
            packaged_opapi = (
                Path(temp_dir)
                / "fla_npu"
                / "opp"
                / "vendors"
                / "fla_npu_transformer"
                / "op_api"
                / "lib"
                / "libcust_opapi.so"
            )
            packaged_opapi.parent.mkdir(parents=True)
            packaged_opapi.write_bytes(b"packaged-test")
            with mock.patch.dict(
                os.environ,
                {"FLA_NPU_OP_API_LIB": str(packaged_opapi)},
                clear=True,
            ):
                self.assertTrue(has_op_api(Path(temp_dir) / "empty-opp"))

    def test_import_requires_cann_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CANN environment is not initialized"):
                _load_runtime(RUNTIME_SOURCE)

    def test_import_loads_runtime_and_removes_stale_libopapi_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, vendor_dir, packaged_opapi = _create_runtime_package(
                Path(temp_dir) / "site-packages"
            )
            stale_alias = vendor_dir / "op_api" / "lib" / "libopapi.so"
            stale_alias.parent.mkdir(parents=True, exist_ok=True)
            stale_alias.write_bytes(b"unsafe")
            external_vendor = Path(temp_dir) / "cann" / "vendors" / "other"
            _create_minimal_vendor(external_vendor)

            with mock.patch.dict(
                os.environ,
                {
                    "ASCEND_HOME_PATH": "/fake/cann",
                    "FLA_NPU_OPP_PATH": str(external_vendor),
                    "ASCEND_CUSTOM_OPP_PATH": str(external_vendor),
                    "ASCEND_OPP_PATH": str(external_vendor.parent.parent),
                },
                clear=True,
            ):
                def fake_cdll(path, *, mode):
                    del mode
                    if str(path) == "libopapi.so":
                        return mock.sentinel.cann_opapi
                    return mock.sentinel.custom_opapi

                with mock.patch("ctypes.CDLL", side_effect=fake_cdll) as cdll:
                    with self.assertWarnsRegex(RuntimeWarning, "Removed a stale"):
                        runtime_globals = _load_runtime(runtime_path)
                    first = runtime_globals["load_ascendc_opapi_libraries"]()
                    second = runtime_globals["load_ascendc_opapi_libraries"]()
                    self.assertIs(first, second)
                    self.assertEqual(
                        first,
                        [mock.sentinel.custom_opapi, mock.sentinel.cann_opapi],
                    )

                    self.assertEqual(len(cdll.call_args_list), 2)
                    cann_call, custom_call = cdll.call_args_list
                    cann_args, cann_kwargs = cann_call
                    custom_args, custom_kwargs = custom_call
                    self.assertEqual(cann_args, ("libopapi.so",))
                    self.assertEqual(
                        custom_args,
                        (str(packaged_opapi),),
                    )
                    expected_mode = (
                        getattr(os, "RTLD_LOCAL", 0)
                        | getattr(os, "RTLD_NOW", 0)
                        | getattr(os, "RTLD_NODELETE", 0)
                    )
                    self.assertEqual(cann_kwargs["mode"], expected_mode)
                    self.assertEqual(custom_kwargs["mode"], expected_mode)
                    self.assertEqual(
                        expected_mode & getattr(os, "RTLD_GLOBAL", 0),
                        0,
                    )
                    self.assertEqual(
                        os.environ["ASCEND_CUSTOM_OPP_PATH"],
                        os.pathsep.join(
                            [
                                str(vendor_dir),
                                str(external_vendor),
                            ]
                        ),
                    )
                    self.assertEqual(
                        os.environ["ASCEND_OPP_PATH"],
                        str(external_vendor.parent.parent),
                    )
                    self.assertNotIn("LD_LIBRARY_PATH", os.environ)
                    self.assertEqual(
                        os.environ["FLA_NPU_OP_API_LIB"],
                        str(packaged_opapi),
                    )
            self.assertFalse(
                (vendor_dir / "op_api" / "lib" / "libopapi.so").exists()
            )

    def test_import_rejects_overlay_aclnn_abi_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, base, _ = _create_runtime_package(
                Path(temp_dir) / "site-packages"
            )
            overlay = base.parent / "fla_npu_overlay_transformer"
            _create_minimal_vendor(overlay)
            _write_aclnn_header(base, "int64_t")
            _write_aclnn_header(overlay, "bool")
            with mock.patch.dict(
                os.environ,
                {
                    "ASCEND_HOME_PATH": "/fake/cann",
                    "FLA_NPU_STABLE_ABI": "stable",
                },
                clear=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "overlay aclnn ABI differs"):
                    _load_runtime(runtime_path)

    def test_overlay_import_prepares_order_without_loading_torch_or_launcher(self) -> None:
        for symbol in ("aclnnDemo", "aclnnRecurrentGatedDeltaRuleV2"):
            self._check_overlay_import(symbol)

    def test_latest_installed_overlay_is_the_only_loaded_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.dict(os.environ, {
            "ASCEND_HOME_PATH": "/fake/cann", "FLA_NPU_STABLE_ABI": "stable",
        }, clear=True):
            site = Path(temp_dir) / "package"
            runtime, base, _ = _create_runtime_package(site)
            _create_minimal_vendor(base)
            source = Path(temp_dir) / "source"
            _create_minimal_vendor(source)
            installer = runpy.run_path(str(RUNTIME_SOURCE.with_name("install_opp.py")))
            installer["install_overlay"].__globals__["PACKAGE_OPP_ROOT"] = base.parent.parent
            _write_aclnn_header(source, "float", symbol="aclnnNew")
            a = installer["install_overlay"](source, overlay_name="fla_npu_overlay_a")
            _write_aclnn_header(source, "double", symbol="aclnnNew")
            b = installer["install_overlay"](source, overlay_name="fla_npu_overlay_b")
            self.assertFalse(a.exists())
            hook = site / "fla_npu_opp_env.py"
            shutil.copy2(REPO_ROOT / "torch_custom/fla_npu/fla_npu_opp_env.py", hook)
            runpy.run_path(str(hook))
            self.assertEqual(os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep), [str(b), str(base)])
            with mock.patch("ctypes.CDLL", return_value=mock.sentinel.library):
                _load_runtime(runtime)
            self.assertEqual(os.environ["FLA_NPU_OP_API_LIBS"].split(os.pathsep),
                             [str(path / "op_api/lib/libcust_opapi.so") for path in (b, base)])

    def test_multiple_overlay_signatures_and_explicit_load_order(self) -> None:
        for conflict in (False, True):
            with self.subTest(conflict=conflict), tempfile.TemporaryDirectory() as temp_dir:
                runtime, base, _ = _create_runtime_package(Path(temp_dir) / "package")
                _create_minimal_vendor(base)
                one, two = [base.parent / f"fla_npu_overlay_{name}" for name in ("one", "two")]
                for path, scalar in ((one, "float"), (two, "double" if conflict else "float")):
                    _create_minimal_vendor(path)
                    _write_aclnn_header(path, scalar, symbol="aclnnNew")
                for selected in ((one, two), (two, one), (one,)):
                    with self.subTest(selected=selected), mock.patch.dict(os.environ, {
                        "ASCEND_HOME_PATH": "/fake/cann", "FLA_NPU_STABLE_ABI": "stable",
                        "FLA_NPU_OVERLAY_VENDOR": os.pathsep.join(path.name for path in selected),
                    }, clear=True), mock.patch("ctypes.CDLL", return_value=mock.sentinel.library):
                        if conflict and len(selected) == 2:
                            with self.assertRaisesRegex(RuntimeError, "aclnnNewGetWorkspaceSize"):
                                _load_runtime(runtime)
                        else:
                            _load_runtime(runtime)
                            self.assertEqual(os.environ["FLA_NPU_OP_API_LIBS"].split(os.pathsep),
                                [str(path / "op_api/lib/libcust_opapi.so") for path in (*selected, base)])

    def _check_overlay_import(self, symbol: str) -> None:
        with self.subTest(symbol=symbol), tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, base, _ = _create_runtime_package(
                Path(temp_dir) / "site-packages"
            )
            overlay = base.parent / "fla_npu_overlay_transformer"
            _create_minimal_vendor(overlay)
            _write_aclnn_header(base, "int64_t")
            _write_aclnn_header(overlay, "int64_t", symbol=symbol)

            with mock.patch.dict(
                os.environ,
                {
                    "ASCEND_HOME_PATH": "/fake/cann",
                    "FLA_NPU_STABLE_ABI": "stable",
                },
                clear=True,
            ):
                import builtins

                real_import = builtins.__import__

                def import_without_torch(name, *args, **kwargs):
                    if name.split(".", 1)[0] in {"torch", "torch_npu"}:
                        raise AssertionError("root import must prepare OPP before torch")
                    return real_import(name, *args, **kwargs)

                with mock.patch("ctypes.CDLL", return_value=mock.sentinel.library) as cdll, \
                        mock.patch("builtins.__import__", side_effect=import_without_torch):
                    _load_runtime(runtime_path)
                self.assertEqual(os.environ["FLA_NPU_STABLE_ABI"], "stable")
                expected = [str(overlay / "op_api/lib/libcust_opapi.so"),
                            str(base / "op_api/lib/libcust_opapi.so")]
                self.assertEqual(os.environ["FLA_NPU_OP_API_LIBS"].split(os.pathsep), expected)
                self.assertEqual([call.args[0] for call in cdll.call_args_list[1:]], expected)
                self.assertFalse(any("libfla_npu_stable" in str(call) for call in cdll.call_args_list))

    def test_import_reports_missing_cann_opapi(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, _, _ = _create_runtime_package(Path(temp_dir) / "site-packages")

            with mock.patch.dict(
                os.environ,
                {
                    "ASCEND_HOME_PATH": "/fake/cann",
                },
                clear=True,
            ):
                with mock.patch("ctypes.CDLL", side_effect=OSError("not found")):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        r"Unable to load the CANN op_api library.*source.*CANN set_env\.sh",
                    ):
                        _load_runtime(runtime_path)

    def test_import_accepts_packaged_opapi_in_standard_vendor_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, _, packaged_opapi = _create_runtime_package(
                Path(temp_dir) / "site-packages"
            )

            with mock.patch.dict(
                os.environ,
                {"ASCEND_HOME_PATH": "/fake/cann"},
                clear=True,
            ):
                with mock.patch(
                    "ctypes.CDLL",
                    side_effect=(mock.sentinel.cann_opapi, mock.sentinel.custom_opapi),
                ) as cdll:
                    runtime_globals = _load_runtime(runtime_path)
                    self.assertEqual(
                        runtime_globals["load_ascendc_opapi_libraries"](),
                        [mock.sentinel.custom_opapi, mock.sentinel.cann_opapi],
                    )
                    self.assertEqual(
                        Path(cdll.call_args_list[1][0][0]).resolve(),
                        packaged_opapi.resolve(),
                    )

    def test_import_does_not_fallback_to_external_custom_opp(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runtime_path, _, packaged_opapi = _create_runtime_package(
                Path(temp_dir) / "site-packages"
            )
            packaged_opapi.unlink()
            external_vendor = Path(temp_dir) / "cann" / "vendors" / "external"
            _create_minimal_vendor(external_vendor)

            with mock.patch.dict(
                os.environ,
                {
                    "ASCEND_HOME_PATH": "/fake/cann",
                    "FLA_NPU_OPP_PATH": str(external_vendor),
                    "ASCEND_CUSTOM_OPP_PATH": str(external_vendor),
                    "ASCEND_OPP_PATH": str(external_vendor.parent.parent),
                },
                clear=True,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError,
                    r"packaged FLA NPU op_api library",
                ):
                    _load_runtime(runtime_path)

@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "run installer requires Linux/bash")
class DefaultRunInstallTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run installer ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / "payload"
        self.site = self.root / "site"
        self.source = self.stage / "packages/vendors/fla_npu_transformer"
        self.base = self.site / "fla_npu/opp/vendors/fla_npu_transformer"
        for vendor, content in ((self.source, b"new scoped library"), (self.base, b"old full library")):
            _create_minimal_vendor(vendor)
            (vendor / "op_api/lib/libcust_opapi.so").write_bytes(content)
        (self.site / "fla_npu/__init__.py").write_text("raise RuntimeError('installer must not import runtime')\n")
        self.manager = self.site / "fla_npu_opp_manage.py"
        self.manager.write_text(
            "import json,os,sys\nfrom pathlib import Path\n"
            "Path(os.environ['RUN_CALL_LOG']).write_text(json.dumps(sys.argv[1:]))\n"
            "raise SystemExit(int(os.environ.get('RUN_MANAGER_EXIT','0')))\n")
        installer = REPO_ROOT / "cmake/scripts/custom/install.sh"
        self.script = self.stage / "install.sh"
        self.script.write_text(installer.read_text(encoding="utf-8").replace(
            "vendor_name=customize", "vendor_name=fla_npu_transformer"))
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "python").symlink_to(sys.executable)
        self.log = self.root / "manager.json"
        self.env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                        PYTHONPATH=str(self.site), RUN_CALL_LOG=str(self.log), FLA_NPU_DISABLE_PTH="1")

    def run_installer(self, *args):
        return subprocess.run(["bash", str(self.script), *args], cwd=self.stage,
                              env=self.env, capture_output=True, text=True, timeout=30)

    def test_no_options_and_install_delegate_without_touching_base(self):
        for args in ((), ("--install",), ("--quiet",), ("--full", "--install"), ("--install", "--full")):
            with self.subTest(args=args):
                result = self.run_installer(*args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads(self.log.read_text()),
                                 ["--overlay", "--source", str(self.source)])
                self.assertEqual((self.base / "op_api/lib/libcust_opapi.so").read_bytes(), b"old full library")

    def test_failed_manager_does_not_fall_back_to_base_replacement(self):
        self.env["RUN_MANAGER_EXIT"] = "42"
        result = self.run_installer("--./scoped-update.run")
        self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
        self.assertIn("Incremental installation failed for ./scoped-update.run", result.stdout)
        self.assertEqual((self.base / "op_api/lib/libcust_opapi.so").read_bytes(), b"old full library")

    def test_missing_manager_does_not_fall_back_to_base_replacement(self):
        self.manager.write_text("raise ModuleNotFoundError('fla_npu_opp_manage unavailable')\n")
        result = self.run_installer("--install")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("the base was not overwritten", result.stdout)
        self.assertEqual((self.base / "op_api/lib/libcust_opapi.so").read_bytes(), b"old full library")

    def test_explicit_full_is_incremental_and_keeps_base(self):
        result = self.run_installer("--full")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(self.log.read_text()), ["--overlay", "--source", str(self.source)])
        self.assertEqual((self.base / "op_api/lib/libcust_opapi.so").read_bytes(), b"old full library")
        self.env["RUN_MANAGER_EXIT"] = "42"
        result = self.run_installer("--full")
        self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
        self.assertEqual((self.base / "op_api/lib/libcust_opapi.so").read_bytes(), b"old full library")


if __name__ == "__main__":
    unittest.main()
