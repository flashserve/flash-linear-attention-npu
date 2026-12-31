// SPDX-License-Identifier: BSD-3-Clause
// Build in place with the installed ACLNN example's flags, replacing example_aclnn.cpp
// with tests/aclnn_format.cpp. Run ./aclnn_format <device-id> in a fresh process.
#define GDN_EXAMPLE_NO_MAIN
#include "../example/example_aclnn.cpp"
#include <utility>

namespace {
void RejectNchw(Example &example)
{
    auto &args = example.args;
    // Borrow the same device buffer. Only the format differs from the original state.
    Inputs alternate;
    const int64_t dims[] = {4, 4, 128, 128};
    const int64_t strides[] = {4 * 128 * 128, 128 * 128, 128, 1};
    auto *state = aclCreateTensor(dims, 4, ACL_FLOAT, strides, 0, ACL_FORMAT_NCHW, dims, 4, args.storage.at(1));
    if (!state) throw std::runtime_error("failed to create NCHW state");
    alternate.Layer(state);
    std::swap(args.lists[1], alternate.lists[0]);
    for (int i = 0; i < 2; ++i) {
        uint64_t bytes = UINT64_MAX;
        auto *executor = reinterpret_cast<aclOpExecutor *>(&example);
        (void)aclGetRecentErrMsg();
        const int rc = args.Query(bytes, executor);
        const char *error = aclGetRecentErrMsg();
        const std::string message = error ? error : "";
        if (rc != 561002 || bytes != 0 || executor != nullptr ||
            message.find(" state ") == std::string::npos || message.find(" ND ") == std::string::npos) {
            std::cerr << "NCHW query " << i + 1 << " rc=" << rc << " bytes=" << bytes
                      << " executor=" << executor << " message=" << message << '\n';
            throw std::runtime_error("unexpected workspace query result");
        }
        args.Verify(0, example.conv);
        args.Verify(1, example.state);
    }
    std::swap(args.lists[1], alternate.lists[0]);
}

void Run(aclrtStream stream, Example &example)
{
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    Check(example.args.Query(bytes, executor), "ND query");
    if (!executor) throw std::runtime_error("missing ND executor");
    void *workspace = bytes ? example.args.Allocate(bytes) : nullptr;
    Check(aclnnGdnRecoverssmCommitCompactFused(workspace, bytes, executor, stream), "launch");
    Check(aclrtSynchronizeStream(stream), "synchronize");
    example.Verify();
}
} // namespace

int main(int argc, char **argv)
{
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    try {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        {
            Example example;
            RejectNchw(example);
            Run(stream, example);
        }
        Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        stream = nullptr;
        Check(aclrtResetDevice(device), "aclrtResetDevice");
        Check(aclFinalize(), "aclFinalize");
        std::cout << "PASS: state NCHW rejected twice, original ND launch verified\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        if (stream) aclrtDestroyStream(stream);
        aclrtResetDevice(device);
        aclFinalize();
        return 1;
    }
}
