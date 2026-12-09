"""Generate a CANN-only <<<>>> launcher from an existing device entry.

The production device body remains in its operator source. Generated files
are build artifacts, never maintained copies of an algorithm. The whitelist
keeps kernel names, argument counts and TilingKeys explicit and reviewable.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[5]


@dataclasses.dataclass(frozen=True)
class Entry:
    source: str
    keys: tuple[int, ...]
    tiling_header: str = ""
    soc: str = ""
    # name, legal compile-time values, default. These are the production
    # template parameters, in the order of GET_TPL_TILING_KEY.
    parameters: tuple[tuple[str, tuple[int, ...], int], ...] = ()
    key_header: str = ""
    key_namespace: str = "GDN"
    wire_header: str = ""
    wire_type: str = ""
    include_dirs: tuple[str, ...] = ()
    entry_index: int = 0
    entry_count: int = 1
    defines: tuple[str, ...] = ()


ENTRIES = {
    "gdn_prepare_arch22": Entry(
        "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch22/"
        "chunk_gated_delta_rule_fwd_prepare_standalone.h", (22,), soc="ascend910b",
        include_dirs=("gdn/chunk_gdn_fwd/solve_tri/op_kernel",)),
    "gdn_prepare_arch35": Entry(
        "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/"
        "chunk_gated_delta_rule_fwd_prepare.cpp", (0,), soc="ascend950"),
    "fwd_o": Entry(
        "gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o.cpp", (),
        parameters=(("USE_EXP2", (0, 1), 0), ("OUTPUT_TOKEN_FIRST", (0, 1), 1)),
        key_header="gdn/chunk_gdn_fwd/chunk_fwd_o/op_kernel/chunk_fwd_o_tiling_key.h",
        key_namespace=""),
    "kda_fwd_prepare_arch22": Entry(
        "kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp", (), soc="ascend910b",
        parameters=(("NORM_MODE", (0, 1), 0), ("GATE_MODE", (0, 1, 2), 0)),
        key_header="kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_runtime_key.h",
        key_namespace="KdaPrepare::RuntimeKey", defines=("CHUNK_KDA_PREPARE_RUNTIME_KEYS",)),
    "kda_fwd_prepare_arch35": Entry(
        "kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare.cpp", (), soc="ascend950",
        parameters=(("D_T_GATE", (10, 30), 30), ("D_T_BETA", (10, 30), 30),
                    ("NORM_MODE", (0, 1), 0), ("BETA_MODE", (0, 1, 2), 0),
                    ("GATE_MODE", (0, 1, 2), 0), ("USE_EXP2", (0, 1), 1),
                    ("SAFE_GATE", (0, 1), 0), ("OUTPUT_MODE", (0, 1, 2, 3), 2)),
        key_header="kda/chunk_kda_fwd_prepare/op_kernel/chunk_kda_fwd_prepare_tiling_key.h",
        key_namespace="KdaPrepare"),
    "kda_fwd_finalize": Entry(
        "kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize.cpp", (),
        parameters=(("USE_AIV_INPUT_MOVER", (0, 1), 0),),
        key_header="kda/chunk_kda_fwd_finalize/op_kernel/chunk_kda_fwd_finalize_tiling_key.h",
        key_namespace="KdaFinalize"),
    "kda_bwd_prepare": Entry(
        "kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare.cpp", (),
        parameters=(("INPUT_LAYOUT", (0, 1, 2, 3), 1), ("IS_VARIABLE", (0, 1), 0),
                    ("DO_TOKEN_MAJOR", (0, 1), 0)),
        key_header="kda/chunk_kda_bwd_prepare/op_kernel/chunk_kda_bwd_prepare_tiling_key.h",
        key_namespace=""),
    "kda_bwd_recompute": Entry(
        "kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute.cpp", (),
        parameters=(("D_T_G", (10, 30), 30), ("D_T_BETA", (10, 30), 30), ("K_DIM", (128,), 128)),
        key_header="kda/chunk_kda_bwd_recompute/op_kernel/chunk_kda_bwd_recompute_tiling_key.h",
        key_namespace="KDA",
        defines=("CopyTilingFromGm(source, target) FlaDirectLoadTiling(reinterpret_cast<GM_ADDR>(source), target)",)),
    "kda_bwd_finalize_arch22": Entry(
        "kda/chunk_kda_bwd_finalize/op_kernel/chunk_kda_bwd_finalize.cpp", (101, 102),
        soc="ascend910b", entry_index=1, entry_count=3),
    "kda_bwd_finalize_arch35": Entry(
        "kda/chunk_kda_bwd_finalize/op_kernel/chunk_kda_bwd_finalize.cpp", (1, 2, 3, 4),
        soc="ascend950", entry_index=2, entry_count=3),
    "kda_fwd": Entry(
        "kda/chunk_kda_fwd/op_kernel/chunk_kda_fwd.cpp", (2,),
        tiling_header="kda/chunk_kda_fwd/op_host/chunk_kda_fwd_tiling.h"),
    "kda_bwd": Entry(
        "kda/chunk_kda_bwd/op_kernel/chunk_kda_bwd.cpp", (1, 2, 3, 4)),
    "kda_gate_bwd_post": Entry(
        "kda/chunk_kda_bwd/op_kernel/kda_gate_bwd_post.cpp", (1, 3)),
    "gdn_fwd_arch35": Entry(
        "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/"
        "chunk_gated_delta_rule_fwd_arch35.cpp", (1,), soc="ascend950"),
    "gdn_fwd_arch22": Entry(
        "gdn/chunk_gdn_fwd/chunk_gated_delta_rule_fwd/op_kernel/internal/arch22/"
        "chunk_gated_delta_rule_fwd_arch22.cpp", (1, 3, 100, 101, 102, 103),
        soc="ascend910b", include_dirs=("gdn/chunk_gdn_fwd/solve_tri/op_kernel",)),
    "gdn_bwd_intra": Entry(
        "gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/chunk_gdn_bwd_intra.cpp", (),
        parameters=(("STRATEGY_KEY", (0, 1), 0), ("G_KEY", (0, 1, 2, 3, 4, 5), 1),
                    ("MAIN_KEY", (0,), 0), ("GATE_KEY", (0, 1), 1),
                    ("BETA_KEY", (0, 1), 1)),
        key_header="gdn/chunk_gdn_bwd/chunk_gdn_bwd_intra/op_kernel/"
                   "chunk_gdn_bwd_intra_tiling_key.h", key_namespace=""),
    "fwd_h": Entry(
        "gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h.cpp", (),
        tiling_header="gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling.h",
        parameters=(("D_T_G", (10, 30), 30), ("V_DIM", (128,), 128),
                    ("USE_GK", (0, 1), 0), ("USE_EXP2", (0, 1), 1),
                    ("STATE_FP32", (0, 1), 1), ("STATE_V_FIRST", (0, 1), 0),
                    ("STORE_FINAL", (0, 1), 0), ("DENSE_T16", (0, 1), 0)),
        key_header="gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_tiling_key.h",
        wire_header="gdn/chunk_gdn_fwd/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h",
        wire_type="ChunkFwdHPlainTilingData"),
    "bwd_dhu": Entry(
        "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/"
        "chunk_gated_delta_rule_bwd_dhu.cpp", (),
        parameters=(("D_T_Q", (10,), 10), ("D_T_G", (10, 30), 30),
                    ("V", (128,), 128), ("USE_GK", (0, 1), 0),
                    ("DO_TOKEN_MAJOR", (0, 1), 0)),
        key_header="gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/op_kernel/"
                   "chunk_gated_delta_rule_bwd_dhu_struct.h"),
    "gdn_bwd_finalize_arch35": Entry(
        "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/"
        "chunk_gated_delta_rule_bwd_finalize.cpp", (), soc="ascend950",
        parameters=(("D_T_Q", (10,), 10), ("D_T_G", (10, 30), 30),
                    ("USE_QK_L2NORM", (0, 1), 0), ("USE_BETA_SIGMOID", (0, 1), 0),
                    ("USE_EXP2", (0, 1), 1)),
        key_header="gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/"
                   "arch35/chunk_gated_delta_rule_bwd_finalize_struct.h"),
    "gdn_bwd_finalize_arch22": Entry(
        "gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/"
        "chunk_gated_delta_rule_bwd_finalize.cpp", (), soc="ascend910b",
        parameters=(("D_T_Q", (10,), 10), ("D_T_G", (10, 30), 30),
                    ("USE_QK_L2NORM", (0, 1), 0), ("USE_BETA_SIGMOID", (0, 1), 0),
                    ("USE_EXP2", (0, 1), 1), ("ENABLE_MHA_OWNER", (0, 1), 0)),
        key_header="gdn/chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_kernel/"
                   "arch22/chunk_gated_delta_rule_bwd_finalize_workspace.h",
        key_namespace="GDN::FinalizeArch22"),
}


def _code_mask(text: str) -> str:
    """Keep source offsets while excluding comments and quoted literals."""
    return re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda match: re.sub(r"[^\n]", " ", match.group()), text)


def extract_entry(text: str, index: int = 0, count: int = 1) -> tuple[str, str, list[str], str]:
    masked = _code_mask(text)
    matches = list(re.finditer(
        r"__global__\s+__aicore__\s+void\s+"
        r"(\w+)\s*\(([^)]*)\)\s*\{", masked))
    if len(matches) != count:
        expected = "one explicit device entry" if count == 1 else f"{count} explicit device entries"
        raise ValueError(f"Expected {expected}, found {len(matches)}")
    match = matches[index]
    arguments = []
    for value in text[match.start(2):match.end(2)].split(","):
        argument = re.fullmatch(r"\s*GM_ADDR\s+(\w+)\s*", value)
        if argument is None:
            raise ValueError(f"Unsupported kernel argument: {value!r}")
        arguments.append(argument.group(1))
    if arguments[-2:] != ["workspace", "tiling"]:
        raise ValueError("Entry must end with workspace and tiling")
    depth = 1
    end = match.end()
    while depth and end < len(text):
        depth += (masked[end] == "{") - (masked[end] == "}")
        end += 1
    if depth:
        raise ValueError("Unterminated device entry")
    return (match.group(1), text[match.start(2):match.end(2)], arguments,
            text[match.end():end - 1])


def plain_tiling(header: str) -> str:
    # This source uses scalar fields only. CANN serializes scalar fields using
    # their native alignment and rounds the complete record to eight bytes.
    # Refuse future arrays/nested structs until their ABI has an explicit check.
    if "TILING_DATA_FIELD_DEF_ARR" in header or "TILING_DATA_FIELD_DEF_STRUCT" in header:
        raise ValueError("Nested/array tiling requires an explicit wire declaration")
    declaration = re.search(r"BEGIN_TILING_DATA_DEF\((\w+)\)", header)
    if declaration is None:
        raise ValueError("Missing tiling declaration")
    name = declaration.group(1)
    fields = re.findall(r"TILING_DATA_FIELD_DEF\((\w+),\s*(\w+)\)", header)
    if not fields:
        raise ValueError("Empty tiling declaration")
    return "struct alignas(8) " + name + " {\n" + "".join(
        f"    {dtype} {field};\n" for dtype, field in fields) + "};\n"


def select_key(name: str, key: int | None = None) -> int:
    keys = ENTRIES[name].keys
    if key is not None and (type(key) is not int or not 0 <= key < 2**64):
        raise ValueError("TilingKey must be a uint64 integer")
    if ENTRIES[name].parameters:
        if key is None or not 0 <= key < 2**64:
            raise ValueError("Template stage requires a uint64 key from the CANN encoder")
        return key
    if key is None:
        if len(keys) != 1:
            raise ValueError(f"{name} requires an explicit key from {keys}")
        return keys[0]
    if key not in keys:
        raise ValueError(f"Unsupported {name} key {key}; expected one of {keys}")
    return key


def parameter_values(name: str, values: dict[str, int] | None = None) -> dict[str, int]:
    supplied = {} if values is None else values
    allowed = {name: (choices, default) for name, choices, default in ENTRIES[name].parameters}
    if supplied.keys() - allowed.keys():
        raise ValueError(f"Unknown template parameters: {sorted(supplied.keys() - allowed.keys())}")
    result = {}
    for parameter, (choices, default) in allowed.items():
        value = supplied.get(parameter, default)
        if type(value) is not int or value not in choices:
            raise ValueError(f"{parameter}={value!r}; expected one of {choices}")
        result[parameter] = value
    if (name == "gdn_bwd_intra" and result["STRATEGY_KEY"] == 1 and
            result["G_KEY"] == 5):
        raise ValueError("G_KEY=5 is registered only for fixed-length Intra; use runtime G_KEY=0 for varlen")
    return result


def parse_parameters(values: list[str]) -> dict[str, int]:
    result = {}
    for item in values:
        name, separator, value = item.partition("=")
        if not separator or name in result:
            raise ValueError(f"Expected a unique NAME=INTEGER, got {item!r}")
        result[name] = int(value)
    return result


def generate(name: str, beta: str = "fp32", *, key: int | None = None,
             parameters: dict[str, int] | None = None, raw_g: str = "fp32") -> str:
    if beta not in ("bf16", "fp32") or raw_g not in ("bf16", "fp32"):
        raise ValueError("beta and raw_g must be bf16 or fp32")
    if beta != "fp32" and name not in ("kda_fwd", "kda_bwd", "kda_fwd_prepare_arch22",
                                       "kda_bwd_finalize_arch22", "kda_bwd_finalize_arch35",
                                       "gdn_prepare_arch35"):
        raise ValueError("--beta is a KDA specialization; GDN dtype is fixed or selected by --param")
    if raw_g != "fp32" and name not in ("kda_bwd", "kda_gate_bwd_post", "kda_fwd_prepare_arch22",
                                        "kda_bwd_finalize_arch22", "kda_bwd_finalize_arch35"):
        raise ValueError("--raw-g is a KDA backward specialization")
    entry = ENTRIES[name]
    key = select_key(name, key)
    values = parameter_values(name, parameters)
    bindings = "\n".join(f"constexpr auto {name} = {value};" for name, value in values.items())
    source = ROOT / "fla/ops/ascendc" / entry.source
    text = source.read_text(encoding="utf-8")
    kernel, signature, args, body = extract_entry(text, entry.entry_index, entry.entry_count)
    if entry.wire_header:
        header = (ROOT / "fla/ops/ascendc" / entry.tiling_header).read_text(encoding="utf-8")
        wire_name = re.search(r"BEGIN_TILING_DATA_DEF\((\w+)\)", header).group(1)
        wire = (f'#include "fla/ops/ascendc/{entry.wire_header}"\n'
                f'using {wire_name} = {entry.wire_type};\n')
    else:
        wire = plain_tiling((ROOT / "fla/ops/ascendc" / entry.tiling_header).read_text(
            encoding="utf-8")) if entry.tiling_header else ""
    argument_count = len(args) - 2
    calls = ", ".join(f"(GM_ADDR)stage->arguments[{index}]"
                      for index in range(argument_count))
    # Rename the original entry so its helpers can be included without defining
    # the public launcher kernel twice. TORCH_MODE removes OPP-only entries.
    return f'''// Generated by common/direct_launch/generate.py; do not edit.
#include "fla/ops/ascendc/common/direct_launch/stage_api.h"
// bisheng otherwise supplies a default key before the production source's
// architecture-specific include guard is evaluated. Bind this specialization
// before including kernel_operator.h, as the OPP compiler does.
#undef TILING_KEY_VAR
#define TILING_KEY_VAR {key}UL
// Parse the Host template encoder before the device printf overloads.
#include "ascendc/host_api/tiling/template_argument.h"
#include "kernel_operator.h"
// The host pass only needs the global declaration and launch stub. In
// particular, A5 VF headers are invalid when __NPU_ARCH__ is not defined.
#if defined(__NPU_ARCH__)
template <typename T>
__aicore__ inline void FlaDirectLoadTiling(GM_ADDR address, T& value)
{{
    static_assert(sizeof(T) % sizeof(uint32_t) == 0, "Unaligned tiling record");
    // may_alias permits copying the object representation without violating
    // strict aliasing for mixed bool/float/int64 fields.
    typedef uint32_t AliasWord __attribute__((may_alias));
    auto* source = reinterpret_cast<__gm__ const AliasWord*>(address);
    auto* destination = reinterpret_cast<AliasWord*>(&value);
    for (uint32_t i = 0; i < sizeof(T) / sizeof(uint32_t); ++i) {{
        destination[i] = source[i];
    }}
}}
#undef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(type, name, address) \\
    type name{{}}; FlaDirectLoadTiling(address, name)
#undef REGISTER_TILING_DEFAULT
#define REGISTER_TILING_DEFAULT(...)
#define DTYPE_Q bfloat16_t
#define DTYPE_BETA {"bfloat16_t" if beta == "bf16" else "float"}
#define DTYPE_D_BETA DTYPE_BETA
#define DTYPE_D_G {"bfloat16_t" if raw_g == "bf16" else "float"}
#define DTYPE_G {"bfloat16_t" if (name == "kda_fwd_prepare_arch22" and raw_g == "bf16") or (name == "gdn_prepare_arch35" and beta == "bf16") else "float"}
#define DTYPE_RAW_G {"bfloat16_t" if raw_g == "bf16" else "float"}
{chr(10).join("#define " + define for define in entry.defines)}
{wire}
#define TORCH_MODE
#define {kernel} fla_unused_{kernel}
// Some sources retain an OPP entry under TORCH_MODE. Bind it to the same
// specialization so the compiler can infer its AIC/AIV task type as well.
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == {key}ULL)
#include "fla/ops/ascendc/{entry.source}"
#undef {kernel}
#undef TILING_KEY_IS
#define TILING_KEY_IS(key) ((key) == {key}ULL)
#endif
extern "C" __global__ __aicore__ void fla_direct_{kernel}(
    {signature})
{{
#if defined(__NPU_ARCH__)
    AscendC::SetSysWorkspaceForce(workspace);
    {bindings}
    {body}
#endif
}}
extern "C" int FlaDirectLaunchStage(const FlaDirectStage* stage)
{{
    if (!stage || stage->struct_size != sizeof(FlaDirectStage) ||
        stage->reserved || !stage->block_dim ||
        stage->argument_count != {argument_count} || !stage->arguments ||
        !stage->workspace || !stage->tiling || !stage->stream) {{
        return FLA_DIRECT_STAGE_INVALID_ARGUMENT;
    }}
    if (stage->tiling_key != {key}ULL) return FLA_DIRECT_STAGE_UNSUPPORTED;
    fla_direct_{kernel}<<<stage->block_dim, nullptr, stage->stream>>>(
        {calls}, (GM_ADDR)stage->workspace, (GM_ADDR)stage->tiling);
    return FLA_DIRECT_STAGE_SUCCESS;
}}
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=ENTRIES, required=True)
    parser.add_argument("--beta", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--raw-g", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--key", type=int)
    parser.add_argument("--param", action="append", default=[], metavar="NAME=INTEGER")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    content = generate(args.stage, args.beta, key=args.key,
                       parameters=parse_parameters(args.param), raw_g=args.raw_g)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
