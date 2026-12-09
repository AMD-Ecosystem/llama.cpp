#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

// ============================================================================
// HIP RDNA4_M (gfx117x) Optimization Configuration & Orthogonal Switches
//
// Three independent operator optimization groups, each controllable at BOTH
// compile time (CMake -D options) and runtime (environment variables):
//
//   Master switch:
//     - CMake  : -DGGML_HIP_RDNA4M_OPT=ON/OFF             (default ON)
//     - Runtime: GGML_HIP_RDNA4M_OPT=0/1                  (default 1 / ON)
//
//   [Group 1] Prefill (INT8 WMMA128 MMQ, Q6_K, SwiGLU/ResAdd fusion, GDN WMMA,
//             dual-pointer CONCAT + CPY + SSM_CONV fusion):
//     - CMake  : -DGGML_HIP_RDNA4M_OPT_PREFILL=ON/OFF     (default ON)
//     - Runtime: GGML_HIP_RDNA4M_OPT_PREFILL=0/1          (default 1 / ON)
//     - Sub-toggles (default 1 when Group 1 is ON):
//         GGML_HIP_RDNA4M_MMQ=0/1, GGML_HIP_RDNA4M_Q6K=0/1,
//         GGML_HIP_RDNA4M_FUSE=0/1, GGML_HIP_RDNA4M_RES_ADD=0/1,
//         GGML_HIP_RDNA4M_GDN_MMA=0/1, GGML_HIP_RDNA4M_GDN_MMA_MIN_TOK=64,
//         GGML_HIP_RDNA4M_GDN_MMA_SLICE=64|32, GGML_HIP_RDNA4M_SSM_CONV_FUSE=0/1
//
//   [Group 2] Single-Column (N=1) Decode MMVQ (2-stage VGPR double-buffered
//             Wave32 MMVQ for Q4_K/Q5_K VDR=4 & Q6_K VDR=2 + Bias/GLU fusion):
//     - CMake  : -DGGML_HIP_RDNA4M_OPT_MMVQ=ON/OFF        (default ON)
//     - Runtime: GGML_HIP_RDNA4M_OPT_MMVQ=0/1             (default 1 / ON)
//
//   [Group 3] Multi-Column (N=2..8) MMVQ & MMQ Crossover (LDS-staged multi-col
//             MMVQ, multi-col Gate+Up+GLU / ResAdd fusion, N=5 MMQ J=16 switch,
//             prefill n_tokens > K rollback snapshot trimming):
//     - CMake  : -DGGML_HIP_RDNA4M_OPT_MMVQ_MC=ON/OFF     (default ON)
//     - Runtime: GGML_HIP_RDNA4M_OPT_MMVQ_MC=0/1          (default 1 / ON)
//
//   [Group 4] Model-Free N-Gram Speculative Decode Policy (on-device GDN
//             n_rs_seq rollback for ngram-*, llama-server auto ngram-cache):
//     - CMake  : -DGGML_HIP_RDNA4M_OPT_SPEC=ON/OFF        (default ON)
//     - Runtime: GGML_HIP_RDNA4M_OPT_SPEC=0/1             (default 0 / OFF)
//     - Tuning : GGML_HIP_RDNA4M_NGRAM_MAX=N              (host ngram-cache cap,
//                                                          default 262144 / ~25 MiB)
//
//   Cross-GPU override (compatible non-gfx117x RDNA3/RDNA4 HIP GPUs):
//     - CMake  : -DGGML_HIP_RDNA4M_OPT_ALL_TARGETS=ON/OFF (default OFF)
//     - Runtime: GGML_HIP_RDNA4M_OPT_FORCE=0/1            (default 0)
// ============================================================================

#if defined(GGML_USE_HIP) && defined(GGML_HIP_RDNA4M_OPT)
#    ifndef GGML_HIP_RDNA4M_OPT_PREFILL
#        define GGML_HIP_RDNA4M_OPT_PREFILL 1
#    endif
#    ifndef GGML_HIP_RDNA4M_MMQ
#        define GGML_HIP_RDNA4M_MMQ GGML_HIP_RDNA4M_OPT_PREFILL
#    endif
#    ifndef GGML_HIP_RDNA4M_GDN_MMA
#        define GGML_HIP_RDNA4M_GDN_MMA GGML_HIP_RDNA4M_OPT_PREFILL
#    endif
#    ifndef GGML_HIP_RDNA4M_SSM_CONV
#        define GGML_HIP_RDNA4M_SSM_CONV GGML_HIP_RDNA4M_OPT_PREFILL
#    endif
#    ifndef GGML_HIP_RDNA4M_OPT_MMVQ
#        define GGML_HIP_RDNA4M_OPT_MMVQ 1
#    endif
#    ifndef GGML_HIP_RDNA4M_OPT_MMVQ_MC
#        define GGML_HIP_RDNA4M_OPT_MMVQ_MC 1
#    endif
#    ifndef GGML_HIP_RDNA4M_OPT_SPEC
#        define GGML_HIP_RDNA4M_OPT_SPEC 1
#    endif
#else
#    undef GGML_HIP_RDNA4M_OPT_PREFILL
#    undef GGML_HIP_RDNA4M_MMQ
#    undef GGML_HIP_RDNA4M_GDN_MMA
#    undef GGML_HIP_RDNA4M_SSM_CONV
#    undef GGML_HIP_RDNA4M_OPT_MMVQ
#    undef GGML_HIP_RDNA4M_OPT_MMVQ_MC
#    undef GGML_HIP_RDNA4M_OPT_SPEC
#    define GGML_HIP_RDNA4M_OPT_PREFILL  0
#    define GGML_HIP_RDNA4M_MMQ          0
#    define GGML_HIP_RDNA4M_GDN_MMA      0
#    define GGML_HIP_RDNA4M_SSM_CONV     0
#    define GGML_HIP_RDNA4M_OPT_MMVQ     0
#    define GGML_HIP_RDNA4M_OPT_MMVQ_MC  0
#    define GGML_HIP_RDNA4M_OPT_SPEC     0
#endif

static inline bool ggml_hip_rdna4m_env_enabled(const char * name, bool default_val = true) {
    const char * v = std::getenv(name);
    if (!v || v[0] == '\0') {
        return default_val;
    }
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "OFF") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0;
}

static inline bool ggml_hip_rdna4m_opt_enabled() {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_RDNA4M_OPT)
    static const bool enabled = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT", true);
    return enabled;
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_prefill_enabled() {
#if GGML_HIP_RDNA4M_OPT_PREFILL
    static const bool prefill_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_PREFILL", true);
    return prefill_on && ggml_hip_rdna4m_opt_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_all_targets_enabled() {
#if defined(GGML_HIP_RDNA4M_OPT_ALL_TARGETS)
    static const bool all_targets = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_FORCE", true);
    return all_targets;
#else
    static const bool force_all = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_FORCE", false);
    return force_all;
#endif
}

static inline bool ggml_hip_rdna4m_mmq_arch_enabled(const int cc) {
#if GGML_HIP_RDNA4M_MMQ
    if (!ggml_hip_rdna4m_prefill_enabled()) {
        return false;
    }
    static const bool mmq_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_MMQ", true);
    if (!mmq_on) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return true;
    }
    return ggml_hip_rdna4m_all_targets_enabled() && GGML_CUDA_CC_IS_RDNA4(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_mmvq_arch_enabled(const int cc) {
#if GGML_HIP_RDNA4M_OPT_MMVQ
    if (!ggml_hip_rdna4m_opt_enabled()) {
        return false;
    }
    static const bool mmvq_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_MMVQ", true);
    if (!mmvq_on) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return true;
    }
    return ggml_hip_rdna4m_all_targets_enabled() &&
           (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc));
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_mmvq_mc_enabled() {
#if GGML_HIP_RDNA4M_OPT_MMVQ_MC
    static const bool mc_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_MMVQ_MC", true);
    return mc_on && ggml_hip_rdna4m_opt_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_mmvq_mc_arch_enabled(const int cc) {
#if GGML_HIP_RDNA4M_OPT_MMVQ_MC
    if (!ggml_hip_rdna4m_mmvq_mc_enabled()) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return true;
    }
    return ggml_hip_rdna4m_all_targets_enabled() &&
           (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc));
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_spec_enabled() {
#if GGML_HIP_RDNA4M_OPT_SPEC
    static const bool spec_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_OPT_SPEC", false);
    return spec_on && ggml_hip_rdna4m_opt_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_q6k_enabled() {
#if GGML_HIP_RDNA4M_MMQ
    static const bool enabled = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_Q6K", true);
    return enabled && ggml_hip_rdna4m_prefill_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_fuse_enabled() {
#if GGML_HIP_RDNA4M_MMQ
    static const bool enabled = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_FUSE", true);
    return enabled && ggml_hip_rdna4m_prefill_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_res_add_enabled() {
#if GGML_HIP_RDNA4M_MMQ
    static const bool enabled = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_RES_ADD", true);
    return enabled && ggml_hip_rdna4m_prefill_enabled();
#else
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_gdn_arch_enabled(const int cc) {
#if GGML_HIP_RDNA4M_GDN_MMA
    if (!ggml_hip_rdna4m_prefill_enabled()) {
        return false;
    }
    static const bool gdn_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_GDN_MMA", true);
    if (!gdn_on) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return true;
    }
    return ggml_hip_rdna4m_all_targets_enabled() &&
           (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc));
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

static inline bool ggml_hip_rdna4m_ssm_conv_arch_enabled(const int cc) {
#if GGML_HIP_RDNA4M_SSM_CONV
    if (!ggml_hip_rdna4m_prefill_enabled()) {
        return false;
    }
    static const bool ssm_on = ggml_hip_rdna4m_env_enabled("GGML_HIP_RDNA4M_SSM_CONV_FUSE", true);
    if (!ssm_on) {
        return false;
    }
    if (GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return true;
    }
    static const bool explicit_ssm_env = []() {
        const char * v = std::getenv("GGML_HIP_RDNA4M_SSM_CONV_FUSE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return (ggml_hip_rdna4m_all_targets_enabled() || explicit_ssm_env) && GGML_CUDA_CC_IS_AMD(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}
