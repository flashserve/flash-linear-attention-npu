// SPDX-License-Identifier: BSD-3-Clause
// Build like example_aclnn.cpp. Run ./aclnn_lifetime <idle-device-id> on Linux.
#define GDN_EXAMPLE_NO_MAIN
#include "../example/example_aclnn.cpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <utility>

namespace {
constexpr int INTERVAL = 50;
constexpr int ROUNDS = 1000;
using Series = std::vector<int64_t>;

int64_t ResidentKiB()
{
    // VmRSS in /proc/self/status can change in batches. Count resident pages across mappings.
    std::ifstream input("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(input, line)) {
        if (line.compare(0, 4, "Rss:") != 0) continue;
        std::istringstream field(line.substr(4));
        int64_t kib = 0;
        std::string unit;
        if (field >> kib >> unit && kib > 0 && unit == "kB") return kib;
        break;
    }
    throw std::runtime_error("cannot read Rss from /proc/self/smaps_rollup");
}

void Sample(Series &rss, Series &hbm)
{
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    Check(aclrtGetMemInfo(ACL_HBM_MEM, &freeBytes, &totalBytes), "HBM");
    if (!totalBytes || freeBytes > totalBytes) throw std::runtime_error("invalid HBM counters");
    rss.push_back(ResidentKiB());
    hbm.push_back(static_cast<int64_t>(totalBytes - freeBytes));
    std::cout << (rss.size() - 1) * INTERVAL << ' ' << rss.back() << ' ' << hbm.back() << '\n';
}

// Both 250-query halves of one window, or both 500-query windows, must have
// a positive median pairwise slope. An alarm requires investigation, not just an end-point delta.
bool Growing(const Series &samples)
{
    auto positive = [&](int first, int last) {
        std::vector<double> slopes;
        for (int j = first + 1; j <= last; ++j) {
            for (int i = first; i < j; ++i) {
                slopes.push_back(static_cast<double>(samples[j] - samples[i]) / (j - i));
            }
        }
        auto mid = slopes.begin() + slopes.size() / 2;
        std::nth_element(slopes.begin(), mid, slopes.end());
        return *mid > 0;  // 15 or 55 slopes
    };
    return (positive(0, 5) && positive(5, 10)) || (positive(10, 15) && positive(15, 20)) ||
           (positive(0, 10) && positive(10, 20));
}

void RejectShortState(Inputs &args)
{
    // A short view over the original allocation. Recreate and destroy only the bad descriptor.
    Inputs invalid;
    const int64_t shape[] = {4, 4, 127, 128};
    const int64_t strides[] = {4 * 127 * 128, 127 * 128, 128, 1};
    auto *tensor = aclCreateTensor(shape, 4, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape, 4, args.storage.at(1));
    if (!tensor) throw std::runtime_error("short state descriptor");
    invalid.Layer(tensor);
    uint64_t bytes = UINT64_MAX;
    auto *executor = reinterpret_cast<aclOpExecutor *>(&invalid);
    (void)aclGetRecentErrMsg();
    std::swap(args.lists[1], invalid.lists[0]);
    const int rc = args.Query(bytes, executor);
    std::swap(args.lists[1], invalid.lists[0]);
    const char *error = aclGetRecentErrMsg();
    const std::string message = error ? error : "";
    if (rc != 561002 || bytes != 0 || executor || message.find("state") == std::string::npos ||
        message.find("127") == std::string::npos || message.find("128") == std::string::npos) {
        throw std::runtime_error("unexpected short-state result: " + std::to_string(rc) + " " + message);
    }
}

void Probe(aclrtStream stream)
{
    Example example;
    auto &args = example.args;
    Series rss, hbm;
    rss.reserve(ROUNDS / INTERVAL + 1);
    hbm.reserve(ROUNDS / INTERVAL + 1);
    for (int i = 0; i < 20; ++i) RejectShortState(args);
    // Keep successful launches, workspace allocation and readback out of the measurement window.
    std::cout << "queries rss_KiB used_HBM_bytes\n";
    Sample(rss, hbm);
    for (int i = 1; i <= ROUNDS; ++i) {
        RejectShortState(args);
        if (i % INTERVAL == 0) Sample(rss, hbm);
    }
    args.Verify(0, example.conv);
    args.Verify(1, example.state);

    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    Check(args.Query(bytes, executor), "valid query after rejection");
    if (!executor) throw std::runtime_error("missing executor");
    void *workspace = bytes ? args.Allocate(bytes) : nullptr;
    Check(aclnnGdnRecoverssmCommitCompactFused(workspace, bytes, executor, stream), "launch");
    // Retire only Host descriptors. All backing allocations survive the stream fence.
    int rc = 0;
    for (auto *list : args.lists) rc |= aclDestroyTensorList(list);
    args.lists.clear();
    for (auto *plan : args.plans) rc |= aclDestroyTensor(plan);
    args.plans.clear();
    Check(aclrtSynchronizeStream(stream), "synchronize");
    Check(rc, "release descriptors");
    example.Verify();
    if (Growing(rss)) throw std::runtime_error("sustained RSS growth during rejected queries");
    if (Growing(hbm)) throw std::runtime_error("device-wide HBM growth, check concurrent device use");
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        std::cerr << "usage: aclnn_lifetime <idle-device-id>\n";
        return 2;
    }
    aclrtStream stream = nullptr;
    int device = -1;
    bool initialized = false;
    try {
        Check(aclInit(nullptr), "init");
        initialized = true;
        const int id = std::stoi(argv[1]);
        Check(aclrtSetDevice(id), "device");
        device = id;
        Check(aclrtCreateStream(&stream), "stream");
        Run(stream);  // Initialize the valid execution path before measuring rejections.
        Probe(stream);
        Check(aclrtDestroyStream(stream), "destroy stream");
        stream = nullptr;
        Check(aclrtResetDevice(device), "reset");
        device = -1;
        initialized = false;
        Check(aclFinalize(), "finalize");
        std::cout << "PASS: rejected queries and asynchronous retry\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        if (stream) aclrtDestroyStream(stream);
        if (device >= 0) aclrtResetDevice(device);
        if (initialized) aclFinalize();
        return 1;
    }
}
