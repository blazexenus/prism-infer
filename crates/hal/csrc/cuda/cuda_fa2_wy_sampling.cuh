#pragma once
#ifndef PRISM_HAL_CUDA_FA2_WY_SAMPLING_CUH
#define PRISM_HAL_CUDA_FA2_WY_SAMPLING_CUH

#include "cuda_common.cuh"
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#include <mma.h>
#endif

#include "cuda_fa2_wy_sampling/fa2_attn.cuh"
#include "cuda_fa2_wy_sampling/gdn_wy.cuh"
#include "cuda_fa2_wy_sampling/sampling.cuh"

#endif /* PRISM_HAL_CUDA_FA2_WY_SAMPLING_CUH */
