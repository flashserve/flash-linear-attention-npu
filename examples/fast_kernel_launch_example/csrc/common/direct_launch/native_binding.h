/** Copyright (c) 2026 Tianjin University, Ltd. Licensed under the BSD 3-Clause License. */
#pragma once
#include "native_tiling.h"
#include "native_launch.h"
#include <ATen/ATen.h>
#include <torch/library.h>
namespace ascend_ops::NativeLaunch {
using OptionalTensors = c10::List<c10::optional<at::Tensor>>;
using LaunchFunction = void (*)(const LaunchArguments &);
void Run(const char *name, TileFunction tile, const OptionalTensors &inputs,
         at::TensorList outputs, const std::vector<Attribute> &attributes, LaunchFunction launch);
}
