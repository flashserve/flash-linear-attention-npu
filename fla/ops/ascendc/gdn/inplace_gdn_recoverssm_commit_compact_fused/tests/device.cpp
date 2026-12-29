// SPDX-License-Identifier: BSD-3-Clause
#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "../op_kernel/inplace_gdn_recoverssm_commit_compact_fused_tiling.h"

extern "C" void LaunchGdn(uint32_t, void *, uint8_t **);

static void Check(aclError err)
{
    if (err != ACL_SUCCESS) throw std::runtime_error("ACL error " + std::to_string(err));
}

struct Buffers {
    std::vector<void *> ptrs;
    ~Buffers() { for (auto ptr : ptrs) aclrtFree(ptr); }

    template<class T>
    uint8_t *Upload(const std::vector<T> &v)
    {
        void *ptr = nullptr;
        size_t bytes = v.size() * sizeof(T);
        Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        ptrs.push_back(ptr);
        Check(aclrtMemcpy(ptr, bytes, v.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return static_cast<uint8_t *>(ptr);
    }

    uint8_t *List(uint8_t *base, uint32_t layers, size_t stride)
    {
        std::vector<uint64_t> table{24, uint64_t(layers) << 32, 0xffffffff};
        for (uint32_t l = 0; l < layers; ++l)
            table.push_back(reinterpret_cast<uint64_t>(base) + l * stride);
        return Upload(table);
    }
};

static uint16_t Bf(float x)
{
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

static float Float(uint16_t b)
{
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Stats {
    double maxRel = 0, sumRel = 0, squared = 0;
    size_t small = 0, regular = 0;
    void Add(double x, double y, bool bf)
    {
        if (!std::isfinite(x)) throw std::runtime_error("unexpected nonfinite result");
        double ae = std::abs(x - y);
        squared += ae * ae;
        if (std::abs(y) < (bf ? 0x1p-8 : 0x1p-14)) {
            small += ae > (bf ? 0x1p-16 : 0x1p-30);
        } else {
            ++regular;
            double r = ae / (std::abs(y) + 1e-7);
            maxRel = std::max(maxRel, r);
            sumRel += r;
        }
    }
};

using Ratios = std::array<double, 4>;
Ratios Run(aclrtStream stream, GdnCommitTiling p, unsigned seed, int repeats, bool profile, bool retest = false)
{
    Buffers mem;
    if (!p.keyHeads) p.keyHeads = p.heads;
    const size_t pages = p.layers * p.blocks;
    const size_t words = pages * p.heads * 128 * 128;
    const size_t records = pages * p.heads * p.tokens;
    std::vector<float> state(words), c(records * 128);
    std::vector<uint16_t> shortState(words), key(pages * p.keyHeads * p.tokens * 128), decay(records), conv(pages * p.channels * p.width);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1, 1);
    auto params = rng;
    float mean = dist(params) * 100;
    std::normal_distribution<float> normal(mean, 1 + (dist(params) + 1) * 12);
    auto sample = [&]() { return seed % 2 ? normal(rng) : 5 * dist(rng); };
    for (size_t i = 0; i < words; ++i) {
        state[i] = seed < 3 ? dist(rng) * .05f : sample();
        shortState[i] = Bf(state[i]);
        if (p.bf16) state[i] = Float(shortState[i]);
    }
    for (size_t i = 0; i < c.size(); ++i) {
        c[i] = seed < 3 ? dist(rng) : sample();
        if (i < key.size()) key[i] = Bf(seed < 3 ? dist(rng) : sample());
    }
    for (auto &d : decay) d = Bf(seed < 3 ? .5f + .5f * dist(rng) : sample());
    for (auto &v : conv) v = rng();
    std::vector<int32_t> src{2,5,7}, dst{2,5,7}, n{4,4,3}, bound{0,0,0}, r{0,0,0};
    if (seed >= 3) n = {int(p.tokens), 1, int(p.tokens / 2 + 1)};
    if (p.align) {
        dst = {3,5,8};
        bound = {2,5,0};
        n = {int(p.tokens),int(p.tokens),0};
        r = {int(p.tokens / 2),int(p.tokens),0};
    }
    auto cv = mem.Upload(conv);
    auto st = p.bf16 ? mem.Upload(shortState) : mem.Upload(state);
    size_t cvBytes = conv.size() * 2;
    size_t stBytes = words * (p.bf16 ? 2 : 4);
    uint8_t *args[] = {
        mem.List(cv, p.layers, cvBytes / p.layers), mem.List(st, p.layers, stBytes / p.layers),
        mem.List(mem.Upload(c), p.layers, 4 * c.size() / p.layers),
        mem.List(mem.Upload(key), p.layers, 2 * key.size() / p.layers),
        mem.List(mem.Upload(decay), p.layers, 2 * records / p.layers),
        mem.Upload(src), mem.Upload(dst), mem.Upload(n), mem.Upload(bound), mem.Upload(r), mem.Upload(r),
        mem.Upload(std::vector<GdnCommitTiling>{p})};
    std::vector<uint16_t> gotConv(conv.size()), gotShort(words);
    std::vector<float> got(words);
    std::vector<float> first;
    for (int i = 0; i < repeats; ++i) {
        if (i) {
            Check(aclrtMemcpy(cv, cvBytes, conv.data(), cvBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            const void *origin = p.bf16 ? static_cast<const void *>(shortState.data()) : state.data();
            Check(aclrtMemcpy(st, stBytes, origin, stBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
        LaunchGdn(std::min(40u, p.tasks), stream, args);
        Check(aclrtSynchronizeStream(stream));
        if (profile) continue;
        Check(aclrtMemcpy(gotConv.data(), cvBytes, cv, cvBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        if (p.bf16) {
            Check(aclrtMemcpy(gotShort.data(), stBytes, st, stBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            std::transform(gotShort.begin(), gotShort.end(), got.begin(), Float);
        } else {
            Check(aclrtMemcpy(got.data(), stBytes, st, stBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        }
        if (i && std::memcmp(got.data(), first.data(), words * 4)) throw std::runtime_error("non-deterministic");
        if (!i) first = got;
        auto expected = conv;
        size_t history = p.width - p.tokens + 1;
        for (size_t l = 0; l < p.layers; ++l) {
            for (int b = 0; b < 3; ++b) {
                if (!n[b]) continue;
                for (int j = 0; j < 2; ++j) {
                    if (j && (!p.align || !bound[b] || bound[b] == dst[b])) continue;
                    size_t from = l * p.blocks + src[b], to = l * p.blocks + (j ? bound[b] : dst[b]);
                    for (size_t d = 0; d < p.channels; ++d) {
                        auto input = conv.begin() + (from * p.channels + d) * p.width + (j ? r[b] : n[b]) - 1;
                        std::copy_n(input, history, expected.begin() + (to * p.channels + d) * p.width);
                    }
                }
            }
        }
        if (expected != gotConv) throw std::runtime_error("convolution bit mismatch");
    }
    if (profile) return {};
    Stats actual, ref;
    size_t checked = 0;
    for (size_t page = 0; page < pages; ++page) {
        int b = -1, steps = 0;
        for (int j = 0; j < 3; ++j) {
            if (!n[j]) continue;
            if (page % p.blocks == size_t(dst[j])) { b = j; steps = n[j]; }
            else if (p.align && bound[j] && page % p.blocks == size_t(bound[j])) { b = j; steps = r[j]; }
        }
        size_t span = p.heads * 128 * 128;
        if (b < 0) {
            if (std::memcmp(&got[page * span], &state[page * span], span * 4))
                throw std::runtime_error("inactive block modified");
            continue;
        }
        size_t from = page / p.blocks * p.blocks + src[b];
        for (size_t i = 0; i < span; ++i) {
            float f = state[from * span + i];
            double g = f;
            for (int t = 0; t < steps; ++t) {
                size_t rec = (from * p.heads + i / 16384) * p.tokens + t;
                size_t hk = (i / 16384) / (p.heads / p.keyHeads);
                size_t keyRec = (from * p.keyHeads + hk) * p.tokens + t;
                float x = c[rec * 128 + i / 128 % 128], y = Float(key[keyRec * 128 + i % 128]);
                float d = Float(decay[rec]);
                f = std::fma(x, y, f * d);
                g = g * d + double(x) * y;
            }
            actual.Add(got[page * span + i], g, p.bf16);
            ref.Add(p.bf16 ? Float(Bf(f)) : f, g, p.bf16);
            ++checked;
        }
    }
    double floor = p.bf16 ? 0x1p-16 : 0x1p-30;
    double mare = actual.maxRel / std::max(ref.maxRel, floor);
    double mere = actual.sumRel / std::max(ref.sumRel, floor * std::max<size_t>(1, ref.regular));
    double rmse = std::sqrt(actual.squared / std::max(ref.squared, floor * floor * checked));
    double small = double(actual.small) / std::max<size_t>(ref.small, 1);
    if (!retest) std::cout << "seed=" << seed << " checked=" << checked << " ratios=" << mare << "," << mere << ","
              << rmse << "," << small << " repeats=" << repeats << std::endl;
    return {mare, mere, rmse, small};
}

static bool Passed(const Ratios &r)
{
    return r[0] <= 10 && r[1] <= 2 && r[2] <= 2 && r[3] <= 2;
}

static GdnCommitTiling Case(uint32_t i)
{
    constexpr uint32_t channels[] = {1, 7, 8, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257};
    uint32_t tokens = 1 + (i / 8) % 16;
    uint32_t align = (i / 4) % 2 && tokens > 1;
    uint32_t heads = 1 + (i / 128) % 3;
    uint32_t layers = 1 + (i % 37 == 0);
    return {layers,10,heads,tokens,channels[i % 15],tokens + i % 19,3,align,0,
            (i / 2) % 2, i % 2, 6 * heads * layers};
}

static bool Recheck(aclrtStream stream, unsigned seed, int metric, int samples)
{
    if (seed < 4 || seed >= 5004 || metric < 0 || metric > 3 || samples < 200)
        throw std::invalid_argument("invalid retest parameters");
    std::vector<double> values(samples), draw(samples), medians(2000);
    std::mt19937 rng(seed);
    for (int i = 0; i < samples; ++i) {
        // Keep the distribution family, plan, attributes, dtypes and sizes.
        unsigned newSeed = seed + (i + 1) * 5000;
        values[i] = Run(stream, Case(seed - 4), newSeed, 1, false, true)[metric];
    }
    std::uniform_int_distribution<int> select(0, samples - 1);
    for (auto &m : medians) {
        for (auto &x : draw) x = values[select(rng)];
        std::sort(draw.begin(), draw.end());
        m = .5 * (draw[samples / 2] + draw[(samples - 1) / 2]);
    }
    std::sort(medians.begin(), medians.end());
    double lower = .025 * medians[49] + .975 * medians[50];
    double upper = .975 * medians[1949] + .025 * medians[1950];
    std::cout << "recheck seed=" << seed << " metric=" << metric << " N=" << samples
              << " CI=" << lower << "," << upper << std::endl;
    return lower <= 1.;
}

int main(int argc, char **argv)
{
    bool profile = argc > 1 && std::string(argv[1]) == "profile";
    int repeats = argc > 2 ? std::stoi(argv[2]) : 1;
    Check(aclInit(nullptr));
    const char *configured = std::getenv("GDN_DEVICE_ID");
    const int device = configured ? std::stoi(configured) : 1;
    if (repeats < 1) throw std::invalid_argument("expected at least one launch");
    Check(aclrtSetDevice(device));
    aclrtStream stream{};
    Check(aclrtCreateStream(&stream));
    bool ok = true;
    if (argc > 1 && std::string(argv[1]) == "sweep") {
        for (uint32_t i = 0; i < 5000; ++i)
            ok &= Passed(Run(stream, Case(i), i + 4, repeats, false));
    } else if (argc == 5 && std::string(argv[1]) == "recheck") {
        ok = Recheck(stream, std::stoul(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
    } else if (argc > 1 && std::string(argv[1]) == "edges") {
        ok &= Passed(Run(stream, {2,10,8,5,65,7,3,1,0,1,1,96,4}, 18, repeats, false));
        ok &= Passed(Run(stream, {1,10,48,9,32,11,3,0,0,0,0,288,16}, 20, repeats, false));
        // Each maximum is independent, keeping the fixture below one GiB.
        ok &= Passed(Run(stream, {1,10,1,1,1,1,3,0,0,0,0,6}, 10, repeats, false));
        ok &= Passed(Run(stream, {1,10,1,4,4099,6,3,1,0,1,1,6}, 12, repeats, false));
        ok &= Passed(Run(stream, {128,10,1,2,3,2,3,1,0,1,0,768}, 14, repeats, false));
        ok &= Passed(Run(stream, {1,10,128,4,256,6,3,0,0,0,0,768}, 16, repeats, false));
    } else {
        ok = Passed(Run(stream, {1,10,48,4,8,6,3,0,0,0,0,288}, 0, repeats, profile));
        if (!profile) {
            ok &= Passed(Run(stream, {2,10,3,16,65,18,3,1,0,1,1,36}, 1, repeats, false));
            ok &= Passed(Run(stream, {1,10,1,4,17,4102,3,1,0,0,0,6}, 2, repeats, false));
        }
    }
    Check(aclrtDestroyStream(stream));
    Check(aclrtResetDevice(device));
    Check(aclFinalize());
    return ok ? 0 : 1;
}
