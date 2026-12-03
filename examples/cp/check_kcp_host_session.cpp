// SPDX-License-Identifier: BSD-3-Clause
// Run two processes as: check_kcp_host_session <logical rank> <device> <shared scratch directory>.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "acl/acl.h"
#include "session_api.h"

namespace {
using namespace std::chrono_literals;

void Check(int status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status) +
            " " + kcp_host_last_error());
    }
}

void Require(bool condition, const char* detail)
{
    if (!condition) throw std::runtime_error(detail);
}

void Wait(const std::filesystem::path& path)
{
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    while (!std::filesystem::exists(path)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("timed out waiting for " + path.string());
        }
        std::this_thread::sleep_for(25ms);
    }
}

void Barrier(const std::filesystem::path& root, const std::string& stage, int rank)
{
    std::ofstream(root / (stage + std::to_string(rank))).close();
    Wait(root / (stage + std::to_string(1 - rank)));
}
}

int main(int argc, char** argv)
{
    try {
        Require(argc == 4, "expected logical rank, device and shared scratch directory");
        const auto rank = std::stoul(argv[1]);
        const auto device = std::stoi(argv[2]);
        const std::filesystem::path root(argv[3]);
        Require(rank < 2 && kcp_host_abi_version() == KCP_HOST_ABI_VERSION, "unexpected rank or ABI");
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        aclrtStream stream = nullptr;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        const int64_t peers[] = {1, 0};
        const KcpHostConfig config{device, static_cast<uint32_t>(rank), 2, 3, 1, 1, 1,
            reinterpret_cast<uintptr_t>(stream)};
        const int64_t duplicatePeers[] = {0, 0};
        Require(kcp_host_preflight(&config, duplicatePeers) != 0, "accepted a duplicate PE mapping");
        int64_t previous = 0;
        for (int round = 0; round < 2; ++round) {
            const auto stage = std::to_string(round);
            const auto path = root / ("uid-" + stage);
            std::vector<uint8_t> uid(kcp_host_uid_size());
            Check(kcp_host_preflight(&config, peers), "preflight");
            if (peers[rank] == 0) {
                Check(kcp_host_get_uid(uid.data(), uid.size()), "get UID");
                const auto temp = path.string() + ".tmp";
                std::ofstream output(temp, std::ios::binary);
                output.write(reinterpret_cast<const char*>(uid.data()), uid.size());
                output.close();
                std::filesystem::rename(temp, path);
            } else {
                Wait(path);
                std::ifstream input(path, std::ios::binary);
                input.read(reinterpret_cast<char*>(uid.data()), uid.size());
                Require(static_cast<bool>(input), "could not read UID");
            }
            int64_t current = 0;
            Check(kcp_host_create(&config, peers, uid.data(), uid.size(), &current), "create");
            Require(current != previous && current > 0, "reused session handle");
            Require(kcp_host_destroy(current) != 0, "destroy accepted an active session");

            KcpHostSubmission submit{};
            Check(kcp_host_begin(current, KCP_HOST_FORWARD, device, config.stream, &submit), "borrow forward");
            Require(submit.words == 7 && submit.rank == rank && submit.epoch == 1, "invalid forward descriptor");
            kcp_host_finish(current, KCP_HOST_FORWARD, 0);
            Check(kcp_host_prepare_reverse(current), "prepare reverse");
            std::vector<int64_t> forward(7), reverse(10);
            Check(kcp_host_read_context(current, KCP_HOST_FORWARD, forward.data(), forward.size()), "read forward");
            Check(kcp_host_read_context(current, KCP_HOST_REVERSE, reverse.data(), reverse.size()), "read reverse");
            Require(forward[1] == static_cast<int64_t>(rank) && reverse[1] == static_cast<int64_t>(1 - rank) &&
                forward[2] != reverse[2] && forward[5] == 1 && forward[6] == 0 &&
                reverse[5] == 0 && reverse[6] == 1, "forward and reverse descriptor mismatch");

            Check(kcp_host_seal(current), "seal");
            Require(kcp_host_begin(current, KCP_HOST_FORWARD, device, config.stream, &submit) != 0,
                "sealed session accepted a submission");
            int completion = 0;
            Check(kcp_host_drain(current, &completion), "drain");
            Require(completion == 0, "empty stream reported an incomplete operation");
            Barrier(root, "drained-" + stage, rank);
            Check(kcp_host_destroy(current), "destroy");
            Require(kcp_host_seal(current) != 0, "closed handle was accepted");
            previous = current;
            Barrier(root, "closed-" + stage, rank);
        }
        Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        Check(aclrtResetDevice(device), "aclrtResetDevice");
        Check(aclFinalize(), "aclFinalize");
        std::cout << "pure C++ SHMEM create, drain, close and reopen PASS rank=" << rank << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
