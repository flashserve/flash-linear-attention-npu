#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Run after sourcing CANN set_env.sh and installing the matching fla_npu wheel.
set -eo pipefail
cd "$(dirname "$0")"
cann=${ASCEND_HOME_PATH:?Source the CANN environment first}
pkg=$(python3 -c 'from importlib.util import find_spec; print(next(iter(find_spec("fla_npu").submodule_search_locations)))')
vendor="$pkg/opp/vendors/fla_npu_transformer"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build=$(mktemp -d)
trap 'rm -f "$build/example_aclnn"; rmdir "$build"' EXIT
g++ -O2 -std=c++17 -I"$vendor/op_api/include/aclnnop" -I"$cann/include" -I"$cann/pkg_inc" \
    example_aclnn.cpp "$vendor/op_api/lib/libcust_opapi.so" -L"$cann/lib64" -lascendcl -lnnopbase \
    -o "$build/example_aclnn"
"$build/example_aclnn" "${1:-0}"
