// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <type_traits>
#include "chunk32_prepare.h"

namespace KcpStateArch22 {
using namespace KcpPrepareArch22;

constexpr uint32_t kHalfDim = kDim / 2;
constexpr uint32_t kHalfChunk = kChunk32 / 2;
constexpr uint16_t kShadowReady = 8;
constexpr uint16_t kProjectionReady = 9;
constexpr uint16_t kInnovationReady = 10;
constexpr uint16_t kDeltaReady = 11;
constexpr uint16_t kStateFree = 12;

struct StateScratch {
    GM_ADDR state;
    GM_ADDR shadow;
    GM_ADDR kgT;
    GM_ADDR innovation;
    GM_ADDR projected;
    GM_ADDR delta;
    GM_ADDR history;
    GM_ADDR local;
};

template<bool Forward>
constexpr uint32_t kWidth = Forward ? kDim : 2 * kDim;

template<bool Forward>
constexpr uint32_t kStateScratchBytes =
    (kDim * kWidth<Forward> + kFeature + kChunk32 * kWidth<Forward>) * sizeof(bfloat16_t) +
    (2 * kDim * kWidth<Forward> + kChunk32 * kWidth<Forward> + (Forward ? 2 * kFeature : 0)) * sizeof(float);

template<bool Forward>
__aicore__ inline StateScratch GetStateScratch(GM_ADDR memory, uint32_t owner)
{
    constexpr uint32_t state = kDim * kWidth<Forward>, tile = kChunk32 * kWidth<Forward>;
    GM_ADDR base = memory + static_cast<uint64_t>(owner) * kStateScratchBytes<Forward>;
    GM_ADDR shadow = base + state * sizeof(float);
    GM_ADDR kgT = shadow + state * sizeof(bfloat16_t);
    GM_ADDR innovation = kgT + kFeature * sizeof(bfloat16_t);
    GM_ADDR projected = innovation + tile * sizeof(bfloat16_t);
    GM_ADDR delta = projected + tile * sizeof(float);
    GM_ADDR history = Forward ? delta + state * sizeof(float) : nullptr;
    GM_ADDR local = Forward ? history + kFeature * sizeof(float) : nullptr;
    return {base, shadow, kgT, innovation, projected, delta, history, local};
}

template<bool Forward>
class StateVector {
public:
    static constexpr uint32_t kColumns = kWidth<Forward>;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(fp_, (2 * kColumns + kHalfDim) * sizeof(float));
        pipe.InitBuffer(bf_, (kColumns + kHalfDim * kChunk32) * sizeof(bfloat16_t));
    }

    __aicore__ inline void Begin(const StateScratch& scratch, GM_ADDR initial, uint32_t lane)
    {
        auto row = fp_.Get<float>();
        auto state = Gm<float>(scratch.state);
        auto h0 = Gm<float>(initial);
        for (uint32_t k = lane * kHalfDim; k < (lane + 1) * kHalfDim; ++k) {
            if (Forward && initial != nullptr) {
                DataCopy(row, h0[k * kColumns], kColumns);
            } else {
                Duplicate(row, 0.0f, kColumns);
                PipeBarrier<PIPE_ALL>();
                if constexpr (!Forward) {
                    row.SetValue(kDim + k, 1.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(state[k * kColumns], row, kColumns);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void End(const StateScratch& scratch, GM_ADDR output, uint32_t lane)
    {
        auto row = fp_.Get<float>();
        auto state = Gm<float>(scratch.state);
        auto destination = Gm<float>(output);
        for (uint32_t k = lane * kHalfDim; k < (lane + 1) * kHalfDim; ++k) {
            DataCopy(row, state[k * kColumns], kColumns);
            PipeBarrier<PIPE_ALL>();
            DataCopy(destination[k * kColumns], row, kColumns);
            PipeBarrier<PIPE_ALL>();
        }
    }


    template <typename Output>
    __aicore__ inline void Export(const StateScratch& scratch, GM_ADDR output, uint32_t lane, bool vFirst)
    {
        auto state = Gm<float>(scratch.state);
        auto destination = Gm<Output>(output);
        auto input = fp_.Get<float>();
        AscendC::LocalTensor<Output> packed;
        if constexpr (std::is_same_v<Output, float>) {
            packed = input[128];
        } else {
            packed = bf_.Get<bfloat16_t>();
        }
        constexpr uint32_t width = 8;
        constexpr uint32_t height = 16;
        const uint32_t firstK = lane * kHalfDim;
        if (!vFirst) {
            for (uint32_t key = firstK; key < firstK + kHalfDim; ++key) {
                DataCopy(input, state[key * kDim], kDim);
                PipeBarrier<PIPE_ALL>();
                if constexpr (std::is_same_v<Output, float>) {
                    DataCopy(destination[key * kDim], input, kDim);
                } else {
                    Cast(packed, input, RoundMode::CAST_RINT, kDim);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(destination[key * kDim], packed, kDim);
                }
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        // Read only this AIV's K rows. Each output burst writes its own K columns.
        const AscendC::DataCopyParams load{height, 1, kDim / width - 1, 0};
        constexpr uint32_t rowBlocks = height * sizeof(Output) / 32;
        const AscendC::DataCopyParams store{width, rowBlocks, 0, kDim * sizeof(Output) / 32 - rowBlocks};
        auto transposed = input[width * height];
        for (uint32_t key = firstK; key < firstK + kHalfDim; key += height) {
            for (uint32_t value = 0; value < kDim; value += width) {
                DataCopy(input, state[key * kDim + value], load);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t i = 0; i < width; ++i) {
                    for (uint32_t j = 0; j < height; ++j) {
                        transposed.SetValue(i * height + j, input.GetValue(j * width + i));
                    }
                }
                if constexpr (std::is_same_v<Output, float>) {
                    DataCopy(destination[value * kDim + key], transposed, store);
                } else {
                    Cast(packed, transposed, RoundMode::CAST_RINT, width * height);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(destination[value * kDim + key], packed, store);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    __aicore__ inline void Run(const StateScratch& scratch, const Prepared& prepared,
        GM_ADDR output, uint32_t rows, uint32_t lane, uint32_t outputStride, GM_ADDR vNew)
    {
        auto x = fp_.Get<float>();
        auto y = x[kColumns];
        auto decay = x[2 * kColumns];
        auto bf = bf_.Get<bfloat16_t>();
        auto transpose = bf[kColumns];
        auto state = Gm<float>(scratch.state);
        auto shadow = Gm<bfloat16_t>(scratch.shadow);
        const uint32_t firstK = lane * kHalfDim;
        const uint32_t firstT = lane * kHalfChunk;
        DataCopy(decay, Gm<float>(prepared.decay)[firstK], kHalfDim);
        for (uint32_t k = firstK; k < firstK + kHalfDim; ++k) {
            DataCopy(x, state[k * kColumns], kColumns);
            PipeBarrier<PIPE_ALL>();
            Cast(bf, x, RoundMode::CAST_RINT, kColumns);
            PipeBarrier<PIPE_ALL>();
            DataCopy(shadow[k * kColumns], bf, kColumns);
            PipeBarrier<PIPE_ALL>();
        }
        auto kbar = Gm<bfloat16_t>(prepared.kbar);
        auto bfBits = bf.ReinterpretCast<uint16_t>();
        auto transposedBits = transpose.ReinterpretCast<uint16_t>();
        for (uint32_t t = 0; t < kChunk32; ++t) {
            DataCopy(bf, kbar[t * kDim + firstK], kHalfDim);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0; k < kHalfDim; ++k) {
                transposedBits.SetValue(k * kChunk32 + t, bfBits.GetValue(k));
            }
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(Gm<bfloat16_t>(scratch.kgT)[firstK * kChunk32], transpose, kHalfDim * kChunk32);
        PublishVector(kShadowReady);
        WaitForCube(kProjectionReady);

        auto u = Gm<bfloat16_t>(prepared.u);
        auto projected = Gm<float>(scratch.projected);
        auto innovation = Gm<bfloat16_t>(scratch.innovation);
        for (uint32_t t = firstT; t < firstT + kHalfChunk; ++t) {
            DataCopy(bf, u[t * kDim], kDim);
            DataCopy(y, projected[t * kColumns], kColumns);
            if constexpr (!Forward) {
                Duplicate(x[kDim], 0.0f, kDim);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(x, bf, RoundMode::CAST_NONE, kDim);
            PipeBarrier<PIPE_V>();
            Sub(x, x, y, kColumns);
            PipeBarrier<PIPE_V>();
            Cast(bf, x, RoundMode::CAST_RINT, kColumns);
            PipeBarrier<PIPE_ALL>();
            DataCopy(innovation[t * kColumns], bf, kColumns);
            if constexpr (Forward) {
                if (vNew != nullptr && t < rows) {
                    DataCopy(Gm<bfloat16_t>(vNew)[t * kDim], bf, kDim);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
        PublishVector(kInnovationReady);
        WaitForCube(kDeltaReady);
        auto delta = Gm<float>(scratch.delta);
        for (uint32_t k = firstK; k < firstK + kHalfDim; ++k) {
            const uint32_t row = k * kColumns;
            DataCopy(x, state[row], kColumns);
            DataCopy(y, delta[row], kColumns);
            PipeBarrier<PIPE_ALL>();
            Muls(x, x, decay.GetValue(k - firstK), kColumns);
            PipeBarrier<PIPE_V>();
            Add(x, x, y, kColumns);
            PipeBarrier<PIPE_ALL>();
            DataCopy(state[row], x, kColumns);
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (Forward) {
            auto history = Gm<float>(scratch.history);
            auto local = Gm<float>(scratch.local);
            auto out = Gm<bfloat16_t>(output);
            for (uint32_t t = firstT; t < rows && t < firstT + kHalfChunk; ++t) {
                const uint32_t row = t * kDim;
                DataCopy(x, history[row], kDim);
                DataCopy(y, local[row], kDim);
                PipeBarrier<PIPE_ALL>();
                Add(x, x, y, kDim);
                PipeBarrier<PIPE_V>();
                Cast(bf, x, RoundMode::CAST_RINT, kDim);
                PipeBarrier<PIPE_ALL>();
                DataCopy(out[t * outputStride], bf, kDim);
                PipeBarrier<PIPE_ALL>();
            }
        }
        PublishVector(kStateFree);
    }

private:
    TBuf<TPosition::VECCALC> fp_, bf_;
};

template<bool Forward>
class StateCube {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        gemm_.Init(pipe);
    }

    __aicore__ inline void Run(const StateScratch& scratch, const Prepared& prepared)
    {
        constexpr uint32_t columns = kWidth<Forward>;
        WaitForVectors(kShadowReady);
        for (uint32_t c = 0; c < columns; c += kChunk32) {
            gemm_.Run<kChunk32, kChunk32, kDim, float>(scratch.projected + c * sizeof(float),
                prepared.w, scratch.shadow + c * sizeof(bfloat16_t), kDim, columns, columns);
            if constexpr (Forward) {
                gemm_.Run<kChunk32, kChunk32, kDim, float>(scratch.history + c * sizeof(float),
                    prepared.qbar, scratch.shadow + c * sizeof(bfloat16_t), kDim, columns, columns);
            }
        }
        PublishCube(kProjectionReady);
        WaitForVectors(kInnovationReady);
        for (uint32_t c = 0; c < columns; c += kChunk32) {
            gemm_.Run<kDim, kChunk32, kChunk32, float>(scratch.delta + c * sizeof(float),
                scratch.kgT, scratch.innovation + c * sizeof(bfloat16_t), kChunk32, columns, columns);
            if constexpr (Forward) {
                gemm_.Run<kChunk32, kChunk32, kChunk32, float>(scratch.local + c * sizeof(float),
                    prepared.aqk, scratch.innovation + c * sizeof(bfloat16_t), kChunk32, columns, columns);
            }
        }
        PublishCube(kDeltaReady);
        WaitForVectors(kStateFree);
    }

private:
    PrepareGemm gemm_;
};

struct RecurrenceLayout {
    uint32_t tokens = 0;
    uint32_t outputHeads = 1;
    uint32_t initialTasks = UINT32_MAX;
    uint32_t firstFinalTask = 0;
    const uint64_t (*inputStrides)[3] = nullptr;
    bool stateVFirst = false;
    GM_ADDR chunkStates = nullptr;
    uint32_t segmentStart = 0;
    uint32_t firstChunk = 0;
    bool saveH0 = false;
    bool relativeScores = false;
    const KcpShmem::ForwardCaches* caches = nullptr;
};

template<bool Forward>
class RecurrenceVector {
public:
    static constexpr uint32_t kLaneStride = kPrepareLaneBytes;
    static constexpr bool kForward = Forward;

    __aicore__ inline RecurrenceVector(GM_ADDR v, GM_ADDR initial, GM_ADDR temporary,
        GM_ADDR output, GM_ADDR final, float scale, const RecurrenceLayout& layout = {})
        : v_(v), initial_(initial), temporary_(temporary), output_(output), final_(final), scale_(scale), layout_(layout)
    {}

    __aicore__ inline void Init(TPipe& pipe)
    {
        prepare_.Init(pipe);
        state_.Init(pipe);
        if (layout_.caches != nullptr) {
            pipe.InitBuffer(export_, kDim * sizeof(float));
        }
    }

    __aicore__ inline void Begin(uint32_t owner, uint32_t task)
    {
        scratch_ = GetStateScratch<Forward>(temporary_, owner);
        GM_ADDR input = task < layout_.initialTasks ? initial_ : nullptr;
        if (input != nullptr) {
            input += static_cast<uint64_t>(task) * kDim * kWidth<Forward> * sizeof(float);
        }
        state_.Begin(scratch_, input, GetSubBlockIdx());
        if constexpr (Forward) {
            if (layout_.saveH0) {
                state_.template Export<float>(scratch_, layout_.caches->h0 +
                    (task % layout_.outputHeads) * kDim * kDim * sizeof(float), GetSubBlockIdx(), layout_.stateVFirst);
            }
        }
    }

    __aicore__ inline void End(uint32_t task)
    {
        if (final_ != nullptr) {
            const uint64_t offset = static_cast<uint64_t>(task - layout_.firstFinalTask) *
                                    kDim * kWidth<Forward> * sizeof(float);
            if constexpr (Forward) {
                if (layout_.stateVFirst) {
                    state_.template Export<float>(scratch_, final_ + offset, GetSubBlockIdx(), true);
                    return;
                }
            }
            state_.End(scratch_, final_ + offset, GetSubBlockIdx());
        }
    }

    __aicore__ inline void Run(VectorScores&, GM_ADDR workspace, uint32_t owner, uint32_t laneIndex,
        uint32_t bank, uint32_t start, uint32_t end, uint64_t headBase)
    {
        const uint32_t token = start + laneIndex * kChunk32;
        const uint32_t rows = ActiveRows(token, end);
        if (rows != 0) {
            const auto lane = GetLane(workspace, owner, bank, laneIndex, kLaneStride);
            const auto values = layout_.inputStrides == nullptr
                ? KcpPreprocess::InputRows{(headBase + token) * kDim, kDim, 1}
                : KcpPreprocess::ResolveRows(layout_.inputStrides, 2, headBase / layout_.tokens, token,
                                             layout_.tokens, kDim);
            GM_ADDR qg = nullptr;
            if (layout_.caches != nullptr && layout_.caches->qg != nullptr) {
                qg = layout_.caches->qg + (headBase + token) * kDim * sizeof(bfloat16_t);
            }
            prepare_.Run<Forward>(lane, GetPrepared(lane), v_ + values.base * sizeof(bfloat16_t),
                                  rows, scale_, values.rowStride, values.featureStride, qg, layout_.relativeScores);
        }
        PublishVector(kLeavesReady + bank);
        WaitForCube(kWyReady + bank);
        if (layout_.caches != nullptr && rows != 0) {
            const auto lane = GetLane(workspace, owner, bank, laneIndex, kLaneStride);
            SavePrepared(lane, GetPrepared(lane), headBase + token, rows);
        }
        for (uint32_t chunk = 0; chunk < 2; ++chunk) {
            const uint32_t begin = start + chunk * kChunk32;
            const uint32_t active = ActiveRows(begin, end);
            if (active != 0) {
                GM_ADDR destination = nullptr;
                if constexpr (Forward) {
                    const uint64_t row = layout_.tokens == 0 ? headBase + begin :
                        static_cast<uint64_t>(begin) * layout_.outputHeads + headBase / layout_.tokens;
                    destination = output_ + row * kDim * sizeof(bfloat16_t);
                    if (layout_.chunkStates != nullptr) {
                        const uint64_t index = layout_.firstChunk + (begin - layout_.segmentStart) / kChunk32;
                        const uint64_t matrix = index * layout_.outputHeads + headBase / layout_.tokens;
                        state_.template Export<bfloat16_t>(scratch_,
                            layout_.chunkStates + matrix * kDim * kDim * sizeof(bfloat16_t),
                            laneIndex, layout_.stateVFirst);
                    }
                }
                GM_ADDR vNew = nullptr;
                if (layout_.caches != nullptr && layout_.caches->vNew != nullptr) {
                    vNew = layout_.caches->vNew + (headBase + begin) * kDim * sizeof(bfloat16_t);
                }
                state_.Run(scratch_, GetPrepared(GetLane(workspace, owner, bank, chunk, kLaneStride)),
                           destination, active, laneIndex, layout_.outputHeads * kDim, vNew);
            }
        }
    }

private:

    __aicore__ inline void ExportRows(GM_ADDR output, uint64_t target, GM_ADDR input, uint32_t offset, uint32_t count)
    {
        auto bf = export_.Get<bfloat16_t>();
        DataCopy(bf, Gm<bfloat16_t>(input)[offset], count);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Gm<bfloat16_t>(output)[target], bf, count);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void SavePrepared(const Lane& lane, const Prepared& prepared,
        uint64_t first, uint32_t rows)
    {
        const auto& cache = *layout_.caches;
        auto fp = export_.Get<float>();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint64_t token = first + row;
            const uint64_t feature = token * kDim;
            const uint32_t local = row * kDim;
            if (cache.qHat != nullptr) {
                ExportRows(cache.qHat, feature, lane.q, local, kDim);
                ExportRows(cache.kHat, feature, lane.k, local, kDim);
            }
            ExportRows(cache.aqk, token * kChunk32, prepared.aqk, row * kChunk32, kChunk32);
            ExportRows(cache.akk, token * kChunk32, prepared.inverse, row * kChunk32, kChunk32);
            if (cache.betaEff != nullptr) {
                DataCopy(fp, Gm<float>(lane.beta)[row * KcpPreprocess::kBetaStride], KcpPreprocess::kBetaStride);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(Gm<float>(cache.betaEff)[token], fp, DataCopyExtParams{1, sizeof(float), 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
            }
            if (cache.gk != nullptr) {
                DataCopy(fp, Gm<float>(lane.g)[local], kDim);
                PipeBarrier<PIPE_ALL>();
                Muls(fp, fp, 0.6931471805599453f, kDim);
                PipeBarrier<PIPE_ALL>();
                DataCopy(Gm<float>(cache.gk)[feature], fp, kDim);
                PipeBarrier<PIPE_ALL>();
                ExportRows(cache.w, feature, prepared.w, local, kDim);
                ExportRows(cache.kg, feature, prepared.kbar, local, kDim);
            }
        }
    }

    GM_ADDR v_;
    GM_ADDR initial_;
    GM_ADDR temporary_;
    GM_ADDR output_;
    GM_ADDR final_;
    float scale_;
    RecurrenceLayout layout_;
    StateScratch scratch_;
    PrepareVector prepare_;
    StateVector<Forward> state_;
    TBuf<TPosition::VECCALC> export_;
};

template<bool Forward>
class RecurrenceCube {
public:
    static constexpr uint32_t kLaneStride = kPrepareLaneBytes;
    static constexpr bool kForward = Forward;

    __aicore__ inline explicit RecurrenceCube(GM_ADDR temporary) : temporary_(temporary) {}

    __aicore__ inline void Init(TPipe& pipe)
    {
        prepare_.Init(pipe);
        state_.Init(pipe);
    }

    __aicore__ inline void Run(GM_ADDR workspace, uint32_t owner, uint32_t bank, uint32_t start, uint32_t end)
    {
        prepare_.Run(workspace, owner, bank, start, end);
        const auto scratch = GetStateScratch<Forward>(temporary_, owner);
        for (uint32_t chunk = 0; chunk < 2; ++chunk) {
            if (ActiveRows(start + chunk * kChunk32, end) != 0) {
                state_.Run(scratch, GetPrepared(GetLane(workspace, owner, bank, chunk, kLaneStride)));
            }
        }
    }

private:
    GM_ADDR temporary_;
    PrepareCube<Forward> prepare_;
    StateCube<Forward> state_;
};
} // namespace KcpStateArch22
