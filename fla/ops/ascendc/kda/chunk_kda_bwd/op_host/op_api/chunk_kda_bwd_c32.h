// Copyright (c) 2026 Tianjin University, Ltd. SPDX-License-Identifier: BSD-3-Clause
#pragma once

static aclnnStatus RunKdaFused32Backward(
    const aclTensor *q, const aclTensor *k, const aclTensor *v,
    const aclTensor *beta, const aclTensor *gk,
    const aclTensor *aqk, const aclTensor *akk,
    const aclTensor *wOptional, const aclTensor *qgOptional,
    const aclTensor *kgOptional, const aclTensor *vNewOptional,
    const aclTensor *hOptional, const aclTensor *dO,
    const aclTensor *rawGOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, const aclTensor *initialStateOptional,
    const aclTensor *dhtOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    double scale, bool safeGate,
    bool useGateInKernel, double lowerBound,
    bool disableRecompute, bool useExp2, bool stateVFirst,
    const aclTensor *qRstdOptional, const aclTensor *kRstdOptional,
    const aclTensor *betaEffOptional, const char *layout,
    bool useBetaSigmoidInKernel, bool allowNegEigval,
    const aclTensor *dqOut, const aclTensor *dkOut,
    const aclTensor *dvOut, const aclTensor *dbOut,
    const aclTensor *dgOut, const aclTensor *dh0OutOptional,
    const aclTensor *dAOutOptional, const aclTensor *dBiasOutOptional,
    uint64_t *workspaceSize, aclOpExecutor **executor,
    const aclTensor *cuSeqlensDevice = nullptr)
{
    auto invalid = [&](const char *name, const char *why) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, name, why);
        return ACLNN_ERR_PARAM_INVALID;
    };
    if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        return invalid("soc", "C32 backward requires A2/A3");
    }
    if (allowNegEigval && !useBetaSigmoidInKernel) {
        return invalid("allow_neg_eigval", "requires beta sigmoid");
    }
    if (useGateInKernel && !rawGOptional) {
        return invalid("raw_g", "raw gate backward requires original logits");
    }
    if (!useGateInKernel && (rawGOptional || aLogOptional || dtBiasOptional || dAOutOptional || dBiasOutOptional)) {
        return invalid("gate", "raw_g/a_log/dt_bias/dA/dbias require use_gate_in_kernel=true");
    }
    if (!layout) {
        return invalid("layout", "missing");
    }
    const bool packed = std::strcmp(layout, "NTD") == 0 || std::strcmp(layout, "TND") == 0;
    const bool tm = std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0;
    if (!packed && std::strcmp(layout, "BNSD") != 0 && std::strcmp(layout, "BSND") != 0) {
        return invalid("layout", "unsupported");
    }
    const size_t rank = packed ? 3 : 4;
    const size_t base = packed ? 0 : 1;
    const auto &vs = v->GetViewShape();
    const auto &qs = q->GetViewShape();
    if (vs.GetDimNum() != rank || qs.GetDimNum() != rank) {
        return invalid("rank", "layout mismatch");
    }
    const bool norm = qRstdOptional != nullptr;
    const size_t outHeadAxis = base + (tm ? 1 : 0);
    const size_t qkHeadAxis = base + (norm ? 0 : (tm ? 1 : 0));
    const int64_t HV = vs.GetDim(outHeadAxis);
    const int64_t HK = qs.GetDim(qkHeadAxis);
    if (HK <= 0 || HV <= 0 || HV < HK || (HV % HK) != 0) {
        return invalid("heads", "GVA requires HV >= HK > 0 and HV % HK == 0");
    }
    const int64_t group = HV / HK;

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (!uniqueExecutor.get()) {
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto *ex = uniqueExecutor.get();

    auto toFp32 = [&](const aclTensor *t) -> const aclTensor * {
        if (!t || t->GetDataType() == DataType::DT_FLOAT) {
            return t;
        }
        return l0op::Cast(t, DataType::DT_FLOAT, ex);
    };
    auto expandGva = [&](const aclTensor *t, size_t headAxis) -> const aclTensor * {
        if (!t || group == 1) {
            return t;
        }
        const auto &s = t->GetViewShape();
        const size_t ndim = s.GetDimNum();
        op::Shape rShape, zShape, outShape;
        for (size_t d = 0; d < ndim; ++d) {
            if (d == headAxis) {
                rShape.AppendDim(HK);
                rShape.AppendDim(1);
                zShape.AppendDim(1);
                zShape.AppendDim(group);
                outShape.AppendDim(HV);
            } else {
                rShape.AppendDim(s.GetDim(d));
                zShape.AppendDim(1);
                outShape.AppendDim(s.GetDim(d));
            }
        }
        std::vector<float> zeros(static_cast<size_t>(group), 0.0f);
        const aclTensor *zT = ex->ConvertToTensor(zeros.data(), zeros.size(), DataType::DT_FLOAT);
        if (!zT) {
            return nullptr;
        }
        zT = l0op::Reshape(zT, zShape, ex);
        if (zT && t->GetDataType() != DataType::DT_FLOAT) {
            zT = l0op::Cast(zT, t->GetDataType(), ex);
        }
        const aclTensor *rT = l0op::Reshape(t, rShape, ex);
        const aclTensor *expT = (rT && zT) ? l0op::Add(rT, zT, ex) : nullptr;
        return expT ? l0op::Reshape(expT, outShape, ex) : nullptr;
    };

    const aclTensor *gkF = toFp32(gk);
    const aclTensor *aqkF = toFp32(aqk);
    const aclTensor *akkF = toFp32(akk);
    const aclTensor *wF = toFp32(wOptional);
    const aclTensor *qgF = toFp32(qgOptional);
    const aclTensor *kgF = toFp32(kgOptional);
    const aclTensor *vNewF = toFp32(vNewOptional);
    const aclTensor *hF = toFp32(hOptional);
    const aclTensor *qBase = norm ? toFp32(q) : q;
    const aclTensor *kBase = norm ? toFp32(k) : k;
    const aclTensor *qRstdBase = norm ? toFp32(qRstdOptional) : nullptr;
    const aclTensor *kRstdBase = norm ? toFp32(kRstdOptional) : nullptr;
    const aclTensor *betaEffF = toFp32(betaEffOptional);

    const aclTensor *qIn = expandGva(qBase, qkHeadAxis);
    const aclTensor *kIn = expandGva(kBase, qkHeadAxis);
    const aclTensor *qRstdIn = expandGva(qRstdBase, base);
    const aclTensor *kRstdIn = expandGva(kRstdBase, base);
    if (!qIn || !kIn || !aqkF || !akkF || (norm && (!qRstdIn || !kRstdIn)) ||
        (gk && !gkF) || (wOptional && !wF) || (qgOptional && !qgF) ||
        (kgOptional && !kgF) || (vNewOptional && !vNewF) || (hOptional && !hF) ||
        (betaEffOptional && !betaEffF)) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclTensor *dqWork = dqOut;
    const aclTensor *dkWork = dkOut;
    if (group > 1) {
        op::Shape qkWorkShape = vs;
        qkWorkShape.SetDim(rank - 1, qs.GetDim(rank - 1));
        dqWork = ex->AllocTensor(qkWorkShape, v->GetDataType(), Format::FORMAT_ND);
        dkWork = ex->AllocTensor(qkWorkShape, v->GetDataType(), Format::FORMAT_ND);
        if (!dqWork || !dkWork) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    const aclTensor *cuDev64 = nullptr;
    if (cuSeqlensDevice != nullptr) {
        if (!IsContiguous(cuSeqlensDevice) ||
            cuSeqlensDevice->GetViewShape().GetDimNum() != 1 ||
            cuSeqlensDevice->GetViewShape().GetDim(0) < 2) {
            return invalid("cu_seqlens", "device cu_seqlens must be contiguous 1D [N+1] with N >= 1");
        }
        const auto cuType = cuSeqlensDevice->GetDataType();
        if (cuType == DataType::DT_INT64) {
            cuDev64 = cuSeqlensDevice;
        } else if (cuType == DataType::DT_INT32) {
            cuDev64 = l0op::Cast(cuSeqlensDevice, DataType::DT_INT64, ex);
            if (!cuDev64) {
                return ACLNN_ERR_INNER_NULLPTR;
            }
        } else {
            return invalid("cu_seqlens", "device cu_seqlens must be INT32 or INT64");
        }
    }

    l0op::KdaFused32Request r;
    r.inputs = {
        norm ? nullptr : qIn, norm ? nullptr : kIn, v,
        rawGOptional ? rawGOptional : gkF, beta, aLogOptional, dtBiasOptional,
        initialStateOptional, dhtOptional, dO, gkF, aqkF, akkF, wF, qgF, kgF,
        vNewF, hF, norm ? qIn : nullptr, norm ? kIn : nullptr,
        qRstdIn, kRstdIn, betaEffF, nullptr
    };
    r.outputs = {
        nullptr, nullptr, dqWork, dkWork, dvOut, dgOut, dbOut,
        dh0OutOptional, dAOutOptional, dBiasOutOptional
    };
    r.backward = true;
    r.cu = cuDev64 ? nullptr : cuSeqlensOptional;
    r.chunkIndices = cuDev64 ? nullptr : chunkIndicesOptional;
    r.cuDevice = cuDev64;
    r.layout = layout;
    auto &c = r.config;
    c.normalize = norm;
    c.betaMode = useBetaSigmoidInKernel ? (allowNegEigval ? 2 : 1) : 0;
    c.gateMode = useGateInKernel ? (safeGate ? 2 : 1) : 0;
    c.useExp2 = useExp2;
    c.recompute = !disableRecompute;
    c.stateVFirst = stateVFirst;
    c.scale = static_cast<float>(scale);
    c.epsilon = 1e-6F;
    c.lowerBound = static_cast<float>(lowerBound);

    auto status = l0op::KdaFused32(r, ex);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    if (group > 1) {
        auto reduceGva = [&](const aclTensor *src, const aclTensor *dst) -> bool {
            const aclTensor *f = l0op::Cast(src, DataType::DT_FLOAT, ex);
            if (!f) {
                return false;
            }
            const auto &s = f->GetViewShape();
            op::Shape rShape;
            for (size_t d = 0; d < s.GetDimNum(); ++d) {
                if (d == outHeadAxis) {
                    rShape.AppendDim(HK);
                    rShape.AppendDim(group);
                } else {
                    rShape.AppendDim(s.GetDim(d));
                }
            }
            const aclTensor *rT = l0op::Reshape(f, rShape, ex);
            int64_t reduceAxis = static_cast<int64_t>(outHeadAxis + 1);
            const aclIntArray *axes = ex->AllocIntArray(&reduceAxis, 1);
            const aclTensor *sum = (rT && axes) ? l0op::ReduceSumOp(rT, axes, false, ex) : nullptr;
            return CopyGradient(sum, dst, ex);
        };
        if (!reduceGva(dqWork, dqOut) || !reduceGva(dkWork, dkOut)) {
            return ACLNN_ERR_INNER_NULLPTR;
        }
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}
