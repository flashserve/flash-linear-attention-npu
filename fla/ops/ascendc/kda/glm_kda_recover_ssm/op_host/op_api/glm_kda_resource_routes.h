#pragma once
// Requires the separately approved 17+50+5 binary bundle; no artifact is selected here.
namespace glm_kda {
inline const Kernel *MainCaseKernel(int64_t batch, bool prepared)
{
    if (prepared) {
        switch (batch) {
        case 1: return &VerifyFloatFloatCheckpointSharedPreparedB01;
        case 2: return &VerifyFloatFloatCheckpointSharedPreparedB02;
        case 3: return &VerifyFloatFloatCheckpointSharedPreparedB03;
        case 4: return &VerifyFloatFloatCheckpointSharedPreparedB04;
        case 5: return &VerifyFloatFloatCheckpointSharedPreparedB05;
        default: return nullptr;
        }
    }
    switch (batch) {
    case 1: return &VerifyFloatFloatCheckpointSharedFamilyB01;
    case 2: return &VerifyFloatFloatCheckpointSharedFamilyB02;
    case 3: return &VerifyFloatFloatCheckpointSharedFamilyB03;
    case 4: return &VerifyFloatFloatCheckpointSharedFamilyB04;
    case 5: return &VerifyFloatFloatCheckpointSharedFamilyB05;
    case 6: return &VerifyFloatFloatCheckpointSharedFamilyB06;
    case 7: return &VerifyFloatFloatCheckpointSharedFamilyB07;
    case 8: return &VerifyFloatFloatCheckpointSharedFamilyB08;
    case 9: return &VerifyFloatFloatCheckpointSharedFamilyB09;
    case 10: return &VerifyFloatFloatCheckpointSharedFamilyB10;
    case 11: return &VerifyFloatFloatCheckpointSharedFamilyB11;
    case 12: return &VerifyFloatFloatCheckpointSharedFamilyB12;
    case 13: return &VerifyFloatFloatCheckpointSharedFamilyB13;
    case 14: return &VerifyFloatFloatCheckpointSharedFamilyB14;
    case 15: return &VerifyFloatFloatCheckpointSharedFamilyB15;
    case 16: return &VerifyFloatFloatCheckpointSharedFamilyB16;
    case 17: return &VerifyFloatFloatCheckpointSharedFamilyB17;
    case 18: return &VerifyFloatFloatCheckpointSharedFamilyB18;
    case 19: return &VerifyFloatFloatCheckpointSharedFamilyB19;
    case 20: return &VerifyFloatFloatCheckpointSharedFamilyB20;
    case 21: return &VerifyFloatFloatCheckpointSharedFamilyB21;
    case 22: return &VerifyFloatFloatCheckpointSharedFamilyB22;
    case 23: return &VerifyFloatFloatCheckpointSharedFamilyB23;
    case 24: return &VerifyFloatFloatCheckpointSharedFamilyB24;
    case 25: return &VerifyFloatFloatCheckpointSharedFamilyB25;
    case 26: return &VerifyFloatFloatCheckpointSharedFamilyB26;
    case 27: return &VerifyFloatFloatCheckpointSharedFamilyB27;
    case 28: return &VerifyFloatFloatCheckpointSharedFamilyB28;
    case 29: return &VerifyFloatFloatCheckpointSharedFamilyB29;
    case 30: return &VerifyFloatFloatCheckpointSharedFamilyB30;
    case 31: return &VerifyFloatFloatCheckpointSharedFamilyB31;
    case 32: return &VerifyFloatFloatCheckpointSharedFamilyB32;
    case 33: return &VerifyFloatFloatCheckpointSharedFamilyB33;
    case 34: return &VerifyFloatFloatCheckpointSharedFamilyB34;
    case 35: return &VerifyFloatFloatCheckpointSharedFamilyB35;
    case 36: return &VerifyFloatFloatCheckpointSharedFamilyB36;
    case 37: return &VerifyFloatFloatCheckpointSharedFamilyB37;
    case 38: return &VerifyFloatFloatCheckpointSharedFamilyB38;
    case 39: return &VerifyFloatFloatCheckpointSharedFamilyB39;
    case 40: return &VerifyFloatFloatCheckpointSharedFamilyB40;
    case 41: return &VerifyFloatFloatCheckpointSharedFamilyB41;
    case 42: return &VerifyFloatFloatCheckpointSharedFamilyB42;
    case 43: return &VerifyFloatFloatCheckpointSharedFamilyB43;
    case 44: return &VerifyFloatFloatCheckpointSharedFamilyB44;
    case 45: return &VerifyFloatFloatCheckpointSharedFamilyB45;
    case 46: return &VerifyFloatFloatCheckpointSharedFamilyB46;
    case 47: return &VerifyFloatFloatCheckpointSharedFamilyB47;
    case 48: return &VerifyFloatFloatCheckpointSharedFamilyB48;
    case 49: return &VerifyFloatFloatCheckpointSharedFamilyB49;
    case 50: return &VerifyFloatFloatCheckpointSharedFamilyB50;
    default: return nullptr;
    }
}
} // namespace glm_kda
