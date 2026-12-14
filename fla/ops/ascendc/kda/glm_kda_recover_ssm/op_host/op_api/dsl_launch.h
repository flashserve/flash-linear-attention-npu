#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <map>
#include <mutex>
#include "acl/acl_rt.h"

namespace glm_kda {
struct Field {
    unsigned arg, member, offset, bytes;
};
struct Kernel {
    const char *name;
    const unsigned char *data;
    size_t length;
    const Field *fields;
    size_t count, bytes;
};
#include "glm_kda_kernels.inc"

struct Arg {
    uint64_t v[13]{};
    static Arg scalar(int64_t x)
    {
        Arg a{};
        a.v[0] = static_cast<uint64_t>(x);
        return a;
    }
    static Arg real(float x)
    {
        Arg a{};
        std::memcpy(&a.v[0], &x, sizeof(x));
        return a;
    }
    static Arg preparedNz(void *ptr, int64_t k, int64_t n)
    {
        const uint64_t address = reinterpret_cast<uintptr_t>(ptr);
        return {{address, address, 0, 16, static_cast<uint64_t>(k / 16), 16,
                 static_cast<uint64_t>(n / 16), 1, static_cast<uint64_t>(n * 16),
                 16, 256, static_cast<uint64_t>(k), static_cast<uint64_t>(n)}};
    }
    static Arg tensor(void *ptr, int64_t rows, int64_t cols = 1, bool column = false)
    {
        uint64_t addr = reinterpret_cast<uintptr_t>(ptr);
        auto m = static_cast<uint64_t>(rows), n = static_cast<uint64_t>(cols);
        return {{addr, addr, 0, m, n, 1, 1, column ? 1 : n, column ? m : 1, 1, 1, m, n}};
    }
};
inline aclError Function(const Kernel &kernel, aclrtFuncHandle &func)
{
    // Module ownership follows the ACL context. Keep binaries live across asynchronous dispatches.
    static std::mutex lock;
    static std::map<std::pair<aclrtContext, const Kernel *>, aclrtFuncHandle> cached;
    aclrtContext ctx{};
    auto rc = aclrtGetCurrentContext(&ctx);
    if (rc != ACL_SUCCESS)
        return rc;
    std::lock_guard<std::mutex> guard(lock);
    const auto key = std::make_pair(ctx, &kernel);
    auto it = cached.find(key);
    if (it != cached.end()) {
        func = it->second;
        return ACL_SUCCESS;
    }
    aclrtBinHandle image{};
    rc = aclrtBinaryLoadFromData(kernel.data, kernel.length, nullptr, &image);
    if (rc != ACL_SUCCESS)
        return rc;
    rc = aclrtBinaryGetFunction(image, kernel.name, &func);
    if (rc != ACL_SUCCESS) {
        aclrtBinaryUnLoad(image);
        return rc;
    }
    cached.emplace(key, func);
    return ACL_SUCCESS;
}
inline aclError Dispatch(const Kernel &kernel, std::initializer_list<Arg> args, uint32_t blocks, aclrtStream stream)
{
    std::array<uint64_t, 512> packet{};
    if (kernel.bytes > sizeof(packet))
        return ACL_ERROR_INVALID_PARAM;
    for (size_t i = 0; i < kernel.count; ++i) {
        const auto &f = kernel.fields[i];
        if (f.arg >= args.size() || f.member >= 13 || f.bytes > 8 || f.offset + f.bytes > kernel.bytes)
            return ACL_ERROR_INVALID_PARAM;
        std::memcpy(reinterpret_cast<char *>(packet.data()) + f.offset, &args.begin()[f.arg].v[f.member], f.bytes);
    }
    aclrtFuncHandle fn{};
    auto rc = Function(kernel, fn);
    if (rc != ACL_SUCCESS)
        return rc;
    // Device-wide barriers require all participating blocks to be scheduled together.
    aclrtLaunchKernelAttr attr{};
    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    attr.value.schemMode = 1;
    aclrtLaunchKernelCfg config{&attr, 1};
    return aclrtLaunchKernelWithHostArgs(fn, blocks, stream, &config, packet.data(), kernel.bytes, nullptr, 0);
}
} // namespace glm_kda
