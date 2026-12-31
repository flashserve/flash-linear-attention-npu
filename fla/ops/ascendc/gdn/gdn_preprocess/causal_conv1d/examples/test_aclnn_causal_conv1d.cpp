/**
 * Copyright (c) 2025 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file test_aclnn_causal_conv1d.cpp
 * \brief Example of invoking the aclnnCausalConv1d operator.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_causal_conv1d.h"

#define CHECK_ACL(call)                                             \
    do {                                                            \
        const int status = (call);                                  \
        if (status != ACL_SUCCESS) {                                \
            std::cerr << #call << " failed: " << status << '\n';    \
            return 1;                                               \
        }                                                           \
    } while (0)

int CheckOutput(std::vector<aclFloat16> &output, void *deviceAddr, int32_t dim, int32_t seqLen, int32_t width)
{
    const size_t bytes = output.size() * sizeof(output[0]);
    CHECK_ACL(aclrtMemcpy(output.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    const int32_t tokens = static_cast<int32_t>(output.size() / dim);
    for (int32_t token = 0; token < tokens; ++token) {
        const float actual = aclFloat16ToFloat(output[token * dim]);
        const int32_t position = token % seqLen + 1;
        const float expected = position < width ? position : width;
        std::cout << "y[" << token << ", 0] = " << std::fixed << actual << " (expected " << expected << ")\n";
        if (actual != expected) {
            return 1;
        }
    }
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    const size_t bytes = hostData.size() * sizeof(T);
    CHECK_ACL(aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    return *tensor != nullptr ? ACL_SUCCESS : 1;
}

int main()
{
    constexpr int32_t deviceId = 0;
    aclrtStream stream;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    void *xDeviceAddr = nullptr;
    void *weightDeviceAddr = nullptr;
    void *queryStartLocDeviceAddr = nullptr;
    void *yDeviceAddr = nullptr;

    aclTensor *x = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *queryStartLoc = nullptr;
    aclTensor *y = nullptr;

    constexpr int32_t batchSize = 2, seqLen = 4, dim = 64, width = 3;
    const std::vector<int64_t> xShape = {batchSize * seqLen, dim};
    const aclFloat16 one = aclFloatToFloat16(1.0f);
    const std::vector<aclFloat16> xHostData(batchSize * seqLen * dim, one);
    const std::vector<aclFloat16> weightHostData(width * dim, one);
    const std::vector<int32_t> queryStartLocHostData = {0, seqLen, batchSize * seqLen};
    std::vector<aclFloat16> yHostData(xHostData.size());

    CHECK_ACL(CreateAclTensor(xHostData, xShape, &xDeviceAddr, ACL_FLOAT16, &x));
    CHECK_ACL(CreateAclTensor(weightHostData, {width, dim}, &weightDeviceAddr, ACL_FLOAT16, &weight));
    CHECK_ACL(CreateAclTensor(queryStartLocHostData, {batchSize + 1}, &queryStartLocDeviceAddr,
                              ACL_INT32, &queryStartLoc));
    CHECK_ACL(CreateAclTensor(yHostData, xShape, &yDeviceAddr, ACL_FLOAT16, &y));

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    char activation[] = "none";
    // FN with no bias or cached state; queryStartLoc separates the two sequences.
    CHECK_ACL(aclnnCausalConv1dGetWorkspaceSize(
        x, weight, nullptr, nullptr, queryStartLoc, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        activation, /*padSlotId=*/-1, /*nullBlockId=*/-1, /*runMode=*/0, /*headNum=*/0, /*maxQueryLen=*/-1,
        y, &workspaceSize, &executor));

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACL(aclnnCausalConv1d(workspaceAddr, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    const int ret = CheckOutput(yHostData, yDeviceAddr, dim, seqLen, width);

    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(queryStartLoc);
    aclDestroyTensor(y);

    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(queryStartLocDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return ret;
}
