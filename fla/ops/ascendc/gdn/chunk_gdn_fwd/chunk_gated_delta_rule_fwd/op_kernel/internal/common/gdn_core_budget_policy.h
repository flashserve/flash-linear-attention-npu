/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*
 * \file gdn_core_budget_policy.h
 * \brief Host 与 device 共用的 AICore 软切分配置约定。
 *
 * 这里只定义 kernel 编译组成与通知协议自身的常数，不含任何硬件资源上限。
 * 实际可用核数一律来自 CANN（host: GetCoreNumAic/GetCoreNumAiv；device: GetBlockNum）。
 */

#ifndef GDN_CORE_BUDGET_POLICY_H
#define GDN_CORE_BUDGET_POLICY_H

#include <cstdint>

namespace GDN {

// 当前融合 kernel 以 MIX_AIC_1_2 编译：一个 Cube 组固定搭配两个 Vector 子核。
// 这是 kernel 执行组成协议，不是设备 Vector 总资源上限。
constexpr uint32_t GDN_MIX_VECTOR_SUBBLOCKS = 2;

constexpr uint32_t GDN_VECTOR_SUBBLOCKS = GDN_MIX_VECTOR_SUBBLOCKS;

// 原 HO 通知协议（IBSet/IBWait）使用的 bank 数。每个 (head, 有效 bank)
// 都必须保留独立消费者，不能把多个 bank 复用到同一消费者。
constexpr uint32_t GDN_HO_READY_BANKS = 2;

}  // namespace GDN

#endif  // GDN_CORE_BUDGET_POLICY_H
