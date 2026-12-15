#pragma once
#include "../contract.h"
// Shared Host/Device discriminator without extending the serialized tiling.
// Old dispatch has blocks<=heads. Cooperative Host scheduling must also check
// A3, min(available AIC, available AIV/2), UB, checked workspace and batch mode.
#define KDA_C32_COOPERATIVE_ROUTE(config, groups) \
    ((config).keys==256 && (config).values==256 && (config).tokens>=64 && \
     (config).heads>0 && uint64_t(groups)==uint64_t((config).heads)*4)

// Non-packed tokens is the length of each original sequence. Packed total T
// does not prove a long sequence, so it keeps the validated four-group route.
#define KDA_C32_SIX_ROUTE(config, groups) \
    ((config).keys==256 && (config).values==256 && !(config).packed && \
     (config).tokens>=65 && (config).heads>0 && \
     uint64_t(groups)==uint64_t((config).heads)*6)

// Mode-specific resident column teams; short/tail/packed shapes keep existing
// routes until their team scheduling has independent precision/performance data.
#define KDA_C32_COLUMN_WORKERS(recompute) ((recompute)?8U:12U)
#define KDA_C32_COLUMN_DHU 4U
#define KDA_C32_COLUMN_GROUPS(config) (KDA_C32_COLUMN_WORKERS((config).recompute)+KDA_C32_COLUMN_DHU)
#define KDA_C32_COLUMN_ROUTE(config, groups) \
    ((config).keys==256 && (config).values==256 && !(config).packed && \
     (config).tokens>=256 && (config).tokens%32==0 && (config).heads==1 && \
     uint64_t(groups)==KDA_C32_COLUMN_GROUPS(config))
