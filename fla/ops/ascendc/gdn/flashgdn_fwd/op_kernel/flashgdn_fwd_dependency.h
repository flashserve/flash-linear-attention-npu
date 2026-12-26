// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BSD-3-Clause. 原仓直接编译与自包含 OPP 源码共用同版本依赖。
#ifndef FLA_FLASHGDN_FWD_DEPENDENCY_H
#define FLA_FLASHGDN_FWD_DEPENDENCY_H

#define FLA_FLASHGDN_STRINGIFY_IMPL(path) #path
#define FLA_FLASHGDN_STRINGIFY(path) FLA_FLASHGDN_STRINGIFY_IMPL(path)

#if __has_include("internal/operators/chunk_fwd_h/op_kernel/chunk_fwd_h_struct.h")
#define FLA_FLASHGDN_DEPENDENCY(path) FLA_FLASHGDN_STRINGIFY(internal/operators/path)
#else
#define FLA_FLASHGDN_DEPENDENCY(path) FLA_FLASHGDN_STRINGIFY(../../chunk_gdn_fwd/path)
#endif

#endif
