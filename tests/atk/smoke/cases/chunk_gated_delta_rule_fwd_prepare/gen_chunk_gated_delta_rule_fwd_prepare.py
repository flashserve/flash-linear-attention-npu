"""Reuse the standalone chunk_gated_delta_rule_fwd_prepare profiles for arch35 smoke."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "common")]

from chunk_gated_delta_rule_fwd_prepare import gen_chunk_gated_delta_rule_fwd_prepare as upstream
from double_benchmark_cases import double_benchmark_cases, write_arch35


# ATK PR 63, smart seed 42, then cover the case_spec rules in test_prepare_smoke.py.
# Keep historical profile IDs and seeds, including both prefix-sum failures on shape 31.
BASE_IDS = (
    0, 36, 57, 83, 111, 127, 197, 220, 265, 329, 355, 373, 448, 478, 514, 586, 591, 614, 627, 656, 690,
    705, 722, 885, 891, 1007, 1035, 1041, 1100, 1134, 1137, 1143, 1359, 1377, 1456, 1508, 1595, 1629,
    1683, 1728, 1764, 1838, 1945, 1961, 1976, 1994, 2035, 2046, 2122, 2154, 2167, 2213, 2260, 2327, 2374, 2389,
)
# G=5 needs the pinned 2501 as well as external L2 with gate off/on (2503/2509).
SMOKE_IDS = BASE_IDS + tuple(range(2400, 2416)) + (2416, 2451, 2479, 2501, 2503, 2509, 2533, 2544, 2578, 2588)

# A5 ATK 26.11.11 full replay on 2026-12-09 (FLA 79a52793, tests a010bc87).
# Replay the historical IDs with the same input policy as the current smoke set.
REGRESSION_IDS = (
    3, 4, 5, 15, 16, 17, 27, 29, 39, 40, 41, 51, 53, 57, 58, 64, 65, 75, 76, 77, 81, 83, 87, 89, 99, 100,
    101, 111, 123, 135, 136, 147, 148, 149, 159, 160, 171, 172, 183, 185, 195, 196, 197, 207, 208, 209,
    219, 220, 231, 233, 243, 244, 245, 255, 256, 257, 267, 268, 269, 273, 280, 292, 293, 303, 304, 305,
    316, 317, 327, 328, 329, 339, 341, 351, 352, 353, 363, 365, 369, 370, 376, 377, 388, 389, 399, 400,
    401, 411, 413, 423, 424, 425, 435, 436, 437, 447, 448, 449, 459, 460, 461, 471, 472, 473, 478, 484,
    485, 495, 496, 497, 507, 508, 514, 519, 520, 521, 531, 532, 533, 543, 544, 545, 555, 556, 557, 567,
    568, 569, 579, 580, 581, 585, 591, 592, 603, 605, 615, 617, 627, 628, 629, 639, 640, 641, 651, 652,
    653, 663, 664, 670, 675, 676, 677, 687, 688, 689, 699, 700, 701, 705, 711, 712, 713, 723, 725, 735,
    736, 737, 748, 749, 755, 759, 760, 771, 772, 773, 779, 783, 784, 785, 795, 796, 797, 801, 802, 819,
    820, 821, 831, 832, 833, 843, 845, 855, 856, 867, 868, 869, 874, 879, 880, 881, 885, 891, 892, 893,
    903, 904, 905, 915, 916, 917, 927, 928, 929, 933, 939, 940, 941, 951, 952, 953, 963, 964, 965, 975,
    976, 977, 987, 988, 989, 999, 1000, 1007, 1011, 1012, 1013, 1017, 1023, 1024, 1025, 1035, 1036, 1037,
    1047, 1048, 1049, 1059, 1060, 1061, 1071, 1072, 1083, 1085, 1090, 1095, 1096, 1097, 1101, 1107, 1108,
    1109, 1119, 1120, 1121, 1131, 1132, 1133, 1137, 1143, 1144, 1145, 1155, 1156, 1157, 1167, 1168, 1169,
    1179, 1180, 1181, 1191, 1683, 1838, 1945, 1961, 2213, 2403, 2419, 2420, 2421, 2431, 2443, 2444, 2451,
    2455, 2457, 2461, 2467, 2468, 2479, 2481, 2491, 2492, 2501, 2503, 2504, 2509,
)


def _smoke_profile(spec):
    distribution = "normal" if spec["use_gate_in_kernel"] else "negative_half_normal"
    return dict(spec, g_distribution=distribution)


if upstream.GENERATOR_REGISTRY is not None:
    @upstream.GENERATOR_REGISTRY.register(f"generator_smoke_{upstream.OP_NAME}")
    class SmokeGenerator(upstream.Generator):
        def after_case_config(self, case_config):
            case_config = super().after_case_config(case_config)
            field = case_config.get_input_data_config(name="case_spec")
            field.range_values = json.dumps(_smoke_profile(json.loads(field.range_values)), separators=(",", ":"))
            return case_config


def accuracy_cases(case_ids=SMOKE_IDS):
    profiles = upstream.PROFILES
    if case_ids is None:
        case_ids = range(len(profiles))
    cases = []
    for i in case_ids:
        spec = profiles[i]
        if spec["case_id"] != i:
            raise ValueError(f"Unexpected profile order at case {i}")
        cases.append(upstream._case_json(_smoke_profile(spec), i))
    return double_benchmark_cases(cases)


if __name__ == "__main__":
    write_arch35(
        upstream.OP_NAME,
        accuracy_cases,
        full=lambda: accuracy_cases(None),
        regression=lambda: accuracy_cases(REGRESSION_IDS),
    )
