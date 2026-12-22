/*
 * glibc >= 2.41 (Ubuntu 25.04/26.04, Fedora 42+) C23 rsqrt/rsqrtf compatibility shim for nvcc.
 *
 * glibc 2.41+ declares `rsqrt`/`rsqrtf` with `noexcept(true)` in <bits/mathcalls.h>, conflicting
 * with CUDA Toolkit's <crt/math_functions.h> declarations that omit `noexcept`. Guarded strictly
 * by `__CUDACC__ && __linux__ && __GLIBC__ >= 2.41` so older Linux distros and non-nvcc host
 * passes remain completely unaffected.
 */
#if defined(__CUDACC__) && defined(__linux__)
#include <features.h>
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 41))
#define __DECL_SIMD___prism_glibc_hide_rsqrt
#define __DECL_SIMD___prism_glibc_hide_rsqrtf
#define __DECL_SIMD___prism_glibc_hide_rsqrtl
#define __DECL_SIMD___prism_glibc_hide_rsqrtf32
#define __DECL_SIMD___prism_glibc_hide_rsqrtf64
#define __DECL_SIMD___prism_glibc_hide_rsqrtf128
#define __DECL_SIMD___prism_glibc_hide_rsqrtf32x
#define __DECL_SIMD___prism_glibc_hide_rsqrtf64x
#define rsqrt __prism_glibc_hide_rsqrt
#define rsqrtf __prism_glibc_hide_rsqrtf
#include <math.h>
#undef rsqrt
#undef rsqrtf
#endif
#endif
