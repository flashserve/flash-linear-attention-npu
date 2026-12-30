// SPDX-License-Identifier: BSD-3-Clause
// Standalone ACLNN example. Select a device with ./example_aclnn <device-id>.
#include <acl/acl.h>
#include "aclnn_inplace_gdn_recoverssm_commit_compact_fused.h"

#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(int rc, const char *what)
{
    if (rc != 0) throw std::runtime_error(std::string(what) + " returned " + std::to_string(rc));
}

struct Inputs {
    std::vector<void *> storage;
    std::vector<aclTensorList *> lists;
    std::vector<aclTensor *> plans;

    Inputs() = default;
    Inputs(const Inputs &) = delete;
    Inputs &operator=(const Inputs &) = delete;
    ~Inputs()
    {
        for (auto *list : lists) aclDestroyTensorList(list);  // also destroys its member tensors
        for (auto *plan : plans) aclDestroyTensor(plan);
        for (auto *ptr : storage) aclrtFree(ptr);
    }

    void *Allocate(size_t bytes)
    {
        void *addr = nullptr;
        Check(aclrtMalloc(&addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        storage.push_back(addr);
        return addr;
    }

    template<class T>
    aclTensor *Tensor(const std::vector<T> &values, const std::vector<int64_t> &shape, aclDataType dtype)
    {
        const size_t bytes = values.size() * sizeof(T);
        void *addr = Allocate(bytes);
        Check(aclrtMemcpy(addr, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * shape[i - 1];
        auto *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                       shape.data(), shape.size(), addr);
        if (!tensor) throw std::runtime_error("aclCreateTensor failed");
        return tensor;
    }

    void Layer(aclTensor *tensor)
    {
        auto *list = aclCreateTensorList(&tensor, 1);
        if (!list) {
            aclDestroyTensor(tensor);
            throw std::runtime_error("aclCreateTensorList failed");
        }
        lists.push_back(list);
    }

    int Query(uint64_t &bytes, aclOpExecutor *&executor)
    {
        return aclnnInplaceGdnRecoverssmCommitCompactFusedGetWorkspaceSize(
            lists[0], lists[1], lists[2], lists[3], lists[4], plans[0], plans[1], plans[2],
            plans[3], plans[4], plans[5], 0, true, &bytes, &executor);
    }

    template<class T>
    void Verify(size_t index, const std::vector<T> &expected)
    {
        std::vector<T> result(expected.size());
        const size_t bytes = expected.size() * sizeof(T);
        Check(aclrtMemcpy(result.data(), bytes, storage.at(index), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "readback");
        if (result != expected) throw std::runtime_error("output mismatch at tensor " + std::to_string(index));
    }
};

struct Example {
    // One layer. Four value heads share two key heads. All arithmetic is exact.
    std::vector<uint16_t> conv = std::vector<uint16_t>(4 * 17 * 6);
    std::vector<float> state = std::vector<float>(4 * 4 * 128 * 128, 1.0f);
    Inputs args;

    Example()
    {
        std::iota(conv.begin(), conv.end(), 0x3c00);  // consecutive FP16 bit patterns
        args.Layer(args.Tensor(conv, {4, 17, 6}, ACL_FLOAT16));
        args.Layer(args.Tensor(state, {4, 4, 128, 128}, ACL_FLOAT));
        args.Layer(args.Tensor(std::vector<float>(4 * 4 * 4 * 128, 1.0f), {4, 4, 4, 128}, ACL_FLOAT));
        args.Layer(args.Tensor(std::vector<uint16_t>(4 * 2 * 4 * 128, 0x3f80), {4, 2, 4, 128}, ACL_BF16));
        args.Layer(args.Tensor(std::vector<uint16_t>(4 * 4 * 4, 0x3f80), {4, 4, 4}, ACL_BF16));
        // Source, destination, commit length, boundary page, recovery length, boundary commit length.
        for (int32_t v : {1, 2, 3, 1, 1, 2}) {
            args.plans.push_back(args.Tensor(std::vector<int32_t>{v}, {1}, ACL_INT32));
        }
    }

    void Verify()
    {
        // State = state * 1 + 1 * 1 per step. Snapshot overwrites source after two steps.
        for (size_t i = 0; i < state.size(); ++i) {
            const size_t page = i / (4 * 128 * 128);
            if (page == 1) state[i] = 3.0f;
            if (page == 2) state[i] = 4.0f;
        }
        // Copy the final history from the original source and preserve all tail elements.
        for (size_t i = 0; i < 17; ++i) {
            for (size_t j = 0; j < 3; ++j) conv[(34 + i) * 6 + j] = conv[(17 + i) * 6 + j + 2];
        }
        args.Verify(0, conv);
        args.Verify(1, state);
    }
};

void Run(aclrtStream stream)
{
    Example example;
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    Check(example.args.Query(bytes, executor), "GetWorkspaceSize");
    void *workspace = bytes ? example.args.Allocate(bytes) : nullptr;
    Check(aclnnInplaceGdnRecoverssmCommitCompactFused(workspace, bytes, executor, stream), "launch");
    Check(aclrtSynchronizeStream(stream), "synchronize");
    example.Verify();
    std::cout << "{\"id\":\"rt_example\",\"workspace_bytes\":" << bytes
              << ",\"conv_points\":408,\"state_points\":262144,\"status\":\"PASS\"}\n";
}
} // namespace

#ifndef GDN_EXAMPLE_NO_MAIN
int main(int argc, char **argv)
{
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        Run(stream);
        Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        stream = nullptr;
        Check(aclrtResetDevice(device), "aclrtResetDevice");
        Check(aclFinalize(), "aclFinalize");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        if (stream) aclrtDestroyStream(stream);
        aclrtResetDevice(device);
        aclFinalize();
        return 1;
    }
}
#endif
