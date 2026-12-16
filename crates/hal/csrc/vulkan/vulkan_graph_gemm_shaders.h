#ifndef PRISM_VULKAN_GRAPH_GEMM_SHADERS_H
#define PRISM_VULKAN_GRAPH_GEMM_SHADERS_H

/*
 * Deterministic zero-SDK SPIR-V 1.3 compute shader & capability gating for 16x16 tiled SGEMM_NT.
 *
 * Generator metadata:
 *   Kernel:      sgemm_nt (16x16 shared-memory tiled, +1 bank-conflict-free stride)
 *   SPIR-V ABI:  1.3 (0x00010300), OpCapability Shader, GLSL.std.450, Logical GLSL450
 *   Workgroup:   local_size_x = 16, local_size_y = 16, local_size_z = 1 (256 invocations)
 *   Bindings:    set=0 binding=0 X[M,K], binding=1 W[N,K], binding=2 Y[M,N], binding=3 R
 *   PushConst:   24 bytes (M, N, K, n_offset, flags, reserved)
 *   WordCount:   850u, FNV-1a: 0xF0FD3510u
 *
 * Reference GLSL compute source:
 *   #version 450
 *   layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
 *   layout(set = 0, binding = 0) readonly  buffer BufX { float X[]; };
 *   layout(set = 0, binding = 1) readonly  buffer BufW { float W[]; };
 *   layout(set = 0, binding = 2) writeonly buffer BufY { float Y[]; };
 *   layout(set = 0, binding = 3) readonly  buffer BufR { float R[]; };
 *   layout(push_constant) uniform PushConstants {
 *       uint M, N, K, n_offset, flags, reserved;
 *   } pc;
 *   shared float tile_x[16 * 17];
 *   shared float tile_w[16 * 17];
 *   void main() {
 *       uint lx = gl_LocalInvocationID.x, ly = gl_LocalInvocationID.y;
 *       uint wg_col = pc.n_offset + gl_WorkGroupID.x * 16u;
 *       uint col = wg_col + lx, row = gl_WorkGroupID.y * 16u + ly;
 *       uint w_load_row = wg_col + ly;
 *       float acc = 0.0;
 *       for (uint kb = 0u; kb < pc.K; kb += 16u) {
 *           uint k = kb + lx;
 *           tile_x[ly * 17u + lx] = (row < pc.M && k < pc.K) ? X[row * pc.K + k] : 0.0;
 *           tile_w[ly * 17u + lx] = (w_load_row < pc.N && k < pc.K) ? W[w_load_row * pc.K + k] : 0.0;
 *           barrier();
 *           for (uint t = 0u; t < 16u; ++t) acc += tile_x[ly * 17u + t] * tile_w[lx * 17u + t];
 *           barrier();
 *       }
 *       if (row < pc.M && col < pc.N) {
 *           uint out_idx = row * pc.N + col;
 *           if ((pc.flags & 1u) != 0u) acc += R[out_idx];
 *           else if ((pc.flags & 2u) != 0u) acc += R[col];
 *           Y[out_idx] = acc;
 *       }
 *   }
 */

#include <stddef.h>
#include <stdint.h>

#include "vulkan_loader.h"
#include "vulkan_spirv_shaders.h"

#define PRISM_VK_SPV_GRAPH_GEMM_MODULE_COUNT 1u
#define PRISM_VK_SPV_GRAPH_GEMM_TILE_M       16u
#define PRISM_VK_SPV_GRAPH_GEMM_TILE_N       16u
#define PRISM_VK_SPV_GRAPH_GEMM_TILE_K       16u
#define PRISM_VK_SPV_GRAPH_GEMM_SHARED_BYTES 2176u
#define PRISM_VK_SPV_GRAPH_GEMM_FLAG_RES2D   1u
#define PRISM_VK_SPV_GRAPH_GEMM_FLAG_RES1D   2u

#define PRISM_VK_SPV_GRAPH_SGEMM_NT_WORDS 850u
#define PRISM_VK_SPV_GRAPH_SGEMM_NT_FNV1A 0xF0FD3510u
static const uint32_t prism_vk_spv_graph_sgemm_nt[850] = {
    0x07230203u, 0x00010300u, 0x00000000u, 0x00000095u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000Bu,
    0x00000001u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u, 0x0003000Eu, 0x00000000u, 0x00000001u,
    0x0007000Fu, 0x00000005u, 0x0000000Du, 0x6E69616Du, 0x00000000u, 0x0000000Bu, 0x0000000Cu, 0x00060010u,
    0x0000000Du, 0x00000011u, 0x00000010u, 0x00000010u, 0x00000001u, 0x00040047u, 0x00000010u, 0x00000006u,
    0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00040047u, 0x00000014u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000021u,
    0x00000000u, 0x00040047u, 0x00000015u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000015u, 0x00000021u,
    0x00000001u, 0x00040047u, 0x00000016u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000016u, 0x00000021u,
    0x00000002u, 0x00040047u, 0x00000017u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000017u, 0x00000021u,
    0x00000003u, 0x00030047u, 0x00000018u, 0x00000002u, 0x00050048u, 0x00000018u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00050048u, 0x00000018u, 0x00000001u, 0x00000023u, 0x00000004u, 0x00050048u, 0x00000018u,
    0x00000002u, 0x00000023u, 0x00000008u, 0x00050048u, 0x00000018u, 0x00000003u, 0x00000023u, 0x0000000Cu,
    0x00050048u, 0x00000018u, 0x00000004u, 0x00000023u, 0x00000010u, 0x00050048u, 0x00000018u, 0x00000005u,
    0x00000023u, 0x00000014u, 0x00040047u, 0x0000000Bu, 0x0000000Bu, 0x0000001Bu, 0x00040047u, 0x0000000Cu,
    0x0000000Bu, 0x0000001Au, 0x00020013u, 0x00000002u, 0x00020014u, 0x00000003u, 0x00040015u, 0x00000004u,
    0x00000020u, 0x00000000u, 0x00040015u, 0x00000005u, 0x00000020u, 0x00000001u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040017u, 0x00000008u, 0x00000004u,
    0x00000003u, 0x00030021u, 0x00000009u, 0x00000002u, 0x0004002Bu, 0x00000004u, 0x0000000Fu, 0x00000110u,
    0x0003001Du, 0x00000010u, 0x00000006u, 0x0003001Eu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u,
    0x0000000Cu, 0x00000011u, 0x00040020u, 0x00000013u, 0x0000000Cu, 0x00000006u, 0x0004003Bu, 0x00000012u,
    0x00000014u, 0x0000000Cu, 0x0004003Bu, 0x00000012u, 0x00000015u, 0x0000000Cu, 0x0004003Bu, 0x00000012u,
    0x00000016u, 0x0000000Cu, 0x0004003Bu, 0x00000012u, 0x00000017u, 0x0000000Cu, 0x0008001Eu, 0x00000018u,
    0x00000004u, 0x00000004u, 0x00000004u, 0x00000004u, 0x00000004u, 0x00000004u, 0x00040020u, 0x00000019u,
    0x00000009u, 0x00000018u, 0x00040020u, 0x0000001Au, 0x00000009u, 0x00000004u, 0x0004003Bu, 0x00000019u,
    0x0000001Bu, 0x00000009u, 0x00040020u, 0x0000001Cu, 0x00000004u, 0x00000006u, 0x0004001Cu, 0x0000001Du,
    0x00000006u, 0x0000000Fu, 0x00040020u, 0x0000001Eu, 0x00000004u, 0x0000001Du, 0x0004003Bu, 0x0000001Eu,
    0x0000001Fu, 0x00000004u, 0x0004003Bu, 0x0000001Eu, 0x00000020u, 0x00000004u, 0x00040020u, 0x0000000Au,
    0x00000001u, 0x00000008u, 0x0004003Bu, 0x0000000Au, 0x0000000Bu, 0x00000001u, 0x0004003Bu, 0x0000000Au,
    0x0000000Cu, 0x00000001u, 0x00040020u, 0x00000021u, 0x00000007u, 0x00000004u, 0x00040020u, 0x00000022u,
    0x00000007u, 0x00000005u, 0x00040020u, 0x00000023u, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000024u,
    0x00000007u, 0x00000003u, 0x0004002Bu, 0x00000004u, 0x00000025u, 0x00000000u, 0x0004002Bu, 0x00000004u,
    0x00000026u, 0x00000001u, 0x0004002Bu, 0x00000004u, 0x00000027u, 0x00000002u, 0x0004002Bu, 0x00000004u,
    0x00000028u, 0x00000010u, 0x0004002Bu, 0x00000004u, 0x00000029u, 0x00000011u, 0x0004002Bu, 0x00000006u,
    0x0000002Au, 0x00000000u, 0x0004002Bu, 0x00000004u, 0x00000037u, 0x00000003u, 0x0004002Bu, 0x00000004u,
    0x0000003Au, 0x00000004u, 0x0004002Bu, 0x00000004u, 0x00000067u, 0x00000108u, 0x00050036u, 0x00000002u,
    0x0000000Du, 0x00000000u, 0x00000009u, 0x000200F8u, 0x0000000Eu, 0x0004003Bu, 0x00000023u, 0x0000004Bu,
    0x00000007u, 0x0004003Bu, 0x00000021u, 0x0000004Cu, 0x00000007u, 0x0004003Bu, 0x00000023u, 0x00000055u,
    0x00000007u, 0x0004003Bu, 0x00000023u, 0x0000005Eu, 0x00000007u, 0x0004003Bu, 0x00000021u, 0x00000068u,
    0x00000007u, 0x0004003Du, 0x00000008u, 0x0000002Bu, 0x0000000Bu, 0x00050051u, 0x00000004u, 0x0000002Cu,
    0x0000002Bu, 0x00000000u, 0x00050051u, 0x00000004u, 0x0000002Du, 0x0000002Bu, 0x00000001u, 0x0004003Du,
    0x00000008u, 0x0000002Eu, 0x0000000Cu, 0x00050051u, 0x00000004u, 0x0000002Fu, 0x0000002Eu, 0x00000000u,
    0x00050051u, 0x00000004u, 0x00000030u, 0x0000002Eu, 0x00000001u, 0x00050041u, 0x0000001Au, 0x00000031u,
    0x0000001Bu, 0x00000025u, 0x0004003Du, 0x00000004u, 0x00000032u, 0x00000031u, 0x00050041u, 0x0000001Au,
    0x00000033u, 0x0000001Bu, 0x00000026u, 0x0004003Du, 0x00000004u, 0x00000034u, 0x00000033u, 0x00050041u,
    0x0000001Au, 0x00000035u, 0x0000001Bu, 0x00000027u, 0x0004003Du, 0x00000004u, 0x00000036u, 0x00000035u,
    0x00050041u, 0x0000001Au, 0x00000038u, 0x0000001Bu, 0x00000037u, 0x0004003Du, 0x00000004u, 0x00000039u,
    0x00000038u, 0x00050041u, 0x0000001Au, 0x0000003Bu, 0x0000001Bu, 0x0000003Au, 0x0004003Du, 0x00000004u,
    0x0000003Cu, 0x0000003Bu, 0x00050084u, 0x00000004u, 0x0000003Du, 0x0000002Fu, 0x00000028u, 0x00050080u,
    0x00000004u, 0x0000003Eu, 0x00000039u, 0x0000003Du, 0x00050084u, 0x00000004u, 0x0000003Fu, 0x00000030u,
    0x00000028u, 0x00050080u, 0x00000004u, 0x00000040u, 0x0000003Eu, 0x0000002Cu, 0x00050080u, 0x00000004u,
    0x00000041u, 0x0000003Fu, 0x0000002Du, 0x00050080u, 0x00000004u, 0x00000042u, 0x0000003Eu, 0x0000002Du,
    0x000500B0u, 0x00000003u, 0x00000043u, 0x00000041u, 0x00000032u, 0x000500B0u, 0x00000003u, 0x00000044u,
    0x00000042u, 0x00000034u, 0x00050084u, 0x00000004u, 0x00000045u, 0x00000041u, 0x00000036u, 0x00050084u,
    0x00000004u, 0x00000046u, 0x00000042u, 0x00000036u, 0x00050084u, 0x00000004u, 0x00000047u, 0x0000002Du,
    0x00000029u, 0x00050080u, 0x00000004u, 0x00000048u, 0x00000047u, 0x0000002Cu, 0x00050084u, 0x00000004u,
    0x00000049u, 0x0000002Du, 0x00000029u, 0x00050084u, 0x00000004u, 0x0000004Au, 0x0000002Cu, 0x00000029u,
    0x0003003Eu, 0x0000004Bu, 0x0000002Au, 0x0003003Eu, 0x0000004Cu, 0x00000025u, 0x000200F9u, 0x0000004Du,
    0x000200F8u, 0x0000004Du, 0x0004003Du, 0x00000004u, 0x00000051u, 0x0000004Cu, 0x000500B0u, 0x00000003u,
    0x00000052u, 0x00000051u, 0x00000036u, 0x000400F6u, 0x00000050u, 0x0000004Fu, 0x00000000u, 0x000400FAu,
    0x00000052u, 0x0000004Eu, 0x00000050u, 0x000200F8u, 0x0000004Eu, 0x00050080u, 0x00000004u, 0x00000053u,
    0x00000051u, 0x0000002Cu, 0x000500B0u, 0x00000003u, 0x00000054u, 0x00000053u, 0x00000036u, 0x0003003Eu,
    0x00000055u, 0x0000002Au, 0x000500A7u, 0x00000003u, 0x00000056u, 0x00000043u, 0x00000054u, 0x000300F7u,
    0x00000058u, 0x00000000u, 0x000400FAu, 0x00000056u, 0x00000057u, 0x00000058u, 0x000200F8u, 0x00000057u,
    0x00050080u, 0x00000004u, 0x00000059u, 0x00000045u, 0x00000053u, 0x00060041u, 0x00000013u, 0x0000005Au,
    0x00000014u, 0x00000025u, 0x00000059u, 0x0004003Du, 0x00000006u, 0x0000005Bu, 0x0000005Au, 0x0003003Eu,
    0x00000055u, 0x0000005Bu, 0x000200F9u, 0x00000058u, 0x000200F8u, 0x00000058u, 0x0004003Du, 0x00000006u,
    0x0000005Cu, 0x00000055u, 0x00050041u, 0x0000001Cu, 0x0000005Du, 0x0000001Fu, 0x00000048u, 0x0003003Eu,
    0x0000005Du, 0x0000005Cu, 0x0003003Eu, 0x0000005Eu, 0x0000002Au, 0x000500A7u, 0x00000003u, 0x0000005Fu,
    0x00000044u, 0x00000054u, 0x000300F7u, 0x00000061u, 0x00000000u, 0x000400FAu, 0x0000005Fu, 0x00000060u,
    0x00000061u, 0x000200F8u, 0x00000060u, 0x00050080u, 0x00000004u, 0x00000062u, 0x00000046u, 0x00000053u,
    0x00060041u, 0x00000013u, 0x00000063u, 0x00000015u, 0x00000025u, 0x00000062u, 0x0004003Du, 0x00000006u,
    0x00000064u, 0x00000063u, 0x0003003Eu, 0x0000005Eu, 0x00000064u, 0x000200F9u, 0x00000061u, 0x000200F8u,
    0x00000061u, 0x0004003Du, 0x00000006u, 0x00000065u, 0x0000005Eu, 0x00050041u, 0x0000001Cu, 0x00000066u,
    0x00000020u, 0x00000048u, 0x0003003Eu, 0x00000066u, 0x00000065u, 0x000400E0u, 0x00000027u, 0x00000027u,
    0x00000067u, 0x0003003Eu, 0x00000068u, 0x00000025u, 0x000200F9u, 0x00000069u, 0x000200F8u, 0x00000069u,
    0x0004003Du, 0x00000004u, 0x0000006Du, 0x00000068u, 0x000500B0u, 0x00000003u, 0x0000006Eu, 0x0000006Du,
    0x00000028u, 0x000400F6u, 0x0000006Cu, 0x0000006Bu, 0x00000000u, 0x000400FAu, 0x0000006Eu, 0x0000006Au,
    0x0000006Cu, 0x000200F8u, 0x0000006Au, 0x00050080u, 0x00000004u, 0x0000006Fu, 0x00000049u, 0x0000006Du,
    0x00050041u, 0x0000001Cu, 0x00000070u, 0x0000001Fu, 0x0000006Fu, 0x0004003Du, 0x00000006u, 0x00000071u,
    0x00000070u, 0x00050080u, 0x00000004u, 0x00000072u, 0x0000004Au, 0x0000006Du, 0x00050041u, 0x0000001Cu,
    0x00000073u, 0x00000020u, 0x00000072u, 0x0004003Du, 0x00000006u, 0x00000074u, 0x00000073u, 0x0004003Du,
    0x00000006u, 0x00000075u, 0x0000004Bu, 0x00050085u, 0x00000006u, 0x00000076u, 0x00000071u, 0x00000074u,
    0x00050081u, 0x00000006u, 0x00000077u, 0x00000075u, 0x00000076u, 0x0003003Eu, 0x0000004Bu, 0x00000077u,
    0x000200F9u, 0x0000006Bu, 0x000200F8u, 0x0000006Bu, 0x0004003Du, 0x00000004u, 0x00000078u, 0x00000068u,
    0x00050080u, 0x00000004u, 0x00000079u, 0x00000078u, 0x00000026u, 0x0003003Eu, 0x00000068u, 0x00000079u,
    0x000200F9u, 0x00000069u, 0x000200F8u, 0x0000006Cu, 0x000400E0u, 0x00000027u, 0x00000027u, 0x00000067u,
    0x000200F9u, 0x0000004Fu, 0x000200F8u, 0x0000004Fu, 0x0004003Du, 0x00000004u, 0x0000007Au, 0x0000004Cu,
    0x00050080u, 0x00000004u, 0x0000007Bu, 0x0000007Au, 0x00000028u, 0x0003003Eu, 0x0000004Cu, 0x0000007Bu,
    0x000200F9u, 0x0000004Du, 0x000200F8u, 0x00000050u, 0x000500B0u, 0x00000003u, 0x0000007Cu, 0x00000040u,
    0x00000034u, 0x000500A7u, 0x00000003u, 0x0000007Du, 0x00000043u, 0x0000007Cu, 0x000300F7u, 0x0000007Fu,
    0x00000000u, 0x000400FAu, 0x0000007Du, 0x0000007Eu, 0x0000007Fu, 0x000200F8u, 0x0000007Eu, 0x00050084u,
    0x00000004u, 0x00000080u, 0x00000041u, 0x00000034u, 0x00050080u, 0x00000004u, 0x00000081u, 0x00000080u,
    0x00000040u, 0x000500C7u, 0x00000004u, 0x00000082u, 0x0000003Cu, 0x00000026u, 0x000500ABu, 0x00000003u,
    0x00000083u, 0x00000082u, 0x00000025u, 0x000500C7u, 0x00000004u, 0x00000084u, 0x0000003Cu, 0x00000027u,
    0x000500ABu, 0x00000003u, 0x00000085u, 0x00000084u, 0x00000025u, 0x000300F7u, 0x00000088u, 0x00000000u,
    0x000400FAu, 0x00000083u, 0x00000086u, 0x00000087u, 0x000200F8u, 0x00000086u, 0x0004003Du, 0x00000006u,
    0x00000089u, 0x0000004Bu, 0x00060041u, 0x00000013u, 0x0000008Au, 0x00000017u, 0x00000025u, 0x00000081u,
    0x0004003Du, 0x00000006u, 0x0000008Bu, 0x0000008Au, 0x00050081u, 0x00000006u, 0x0000008Cu, 0x00000089u,
    0x0000008Bu, 0x0003003Eu, 0x0000004Bu, 0x0000008Cu, 0x000200F9u, 0x00000088u, 0x000200F8u, 0x00000087u,
    0x000300F7u, 0x0000008Eu, 0x00000000u, 0x000400FAu, 0x00000085u, 0x0000008Du, 0x0000008Eu, 0x000200F8u,
    0x0000008Du, 0x0004003Du, 0x00000006u, 0x0000008Fu, 0x0000004Bu, 0x00060041u, 0x00000013u, 0x00000090u,
    0x00000017u, 0x00000025u, 0x00000040u, 0x0004003Du, 0x00000006u, 0x00000091u, 0x00000090u, 0x00050081u,
    0x00000006u, 0x00000092u, 0x0000008Fu, 0x00000091u, 0x0003003Eu, 0x0000004Bu, 0x00000092u, 0x000200F9u,
    0x0000008Eu, 0x000200F8u, 0x0000008Eu, 0x000200F9u, 0x00000088u, 0x000200F8u, 0x00000088u, 0x0004003Du,
    0x00000006u, 0x00000093u, 0x0000004Bu, 0x00060041u, 0x00000013u, 0x00000094u, 0x00000016u, 0x00000025u,
    0x00000081u, 0x0003003Eu, 0x00000094u, 0x00000093u, 0x000200F9u, 0x0000007Fu, 0x000200F8u, 0x0000007Fu,
    0x000100FDu, 0x00010038u,
};

static const PrismSpirvModuleDesc kPrismSpirvGraphGemmModules[PRISM_VK_SPV_GRAPH_GEMM_MODULE_COUNT] = {
    {
        "sgemm_nt",
        prism_vk_spv_graph_sgemm_nt,
        PRISM_VK_SPV_GRAPH_SGEMM_NT_WORDS,
        PRISM_SPIRV_VERSION_1_3,
        PRISM_VK_SPV_GRAPH_SGEMM_NT_FNV1A,
        PRISM_VK_SPV_GRAPH_GEMM_TILE_N, PRISM_VK_SPV_GRAPH_GEMM_TILE_M, 1u
    },
};

typedef enum PrismVkGemmPipelineKind {
    PRISM_VK_GEMM_PIPE_GEMV_FALLBACK = 0,
    PRISM_VK_GEMM_PIPE_TILED_16X16   = 1,
    PRISM_VK_GEMM_PIPE_COOPMAT_KHR   = 2
} PrismVkGemmPipelineKind;

typedef struct PrismVkGemmRuntimeCaps {
    uint32_t supports_cooperative_matrix;
    uint32_t supports_bda_64bit;
    uint32_t max_wg_invocations;
    uint32_t max_wg_size_x;
    uint32_t max_wg_size_y;
    uint32_t max_shared_mem_bytes;
} PrismVkGemmRuntimeCaps;

static inline int prism_vk_gemm_limits_supported(const PrismVkGemmRuntimeCaps* caps) {
    if (!caps) return 0;
    if (caps->max_wg_invocations < (PRISM_VK_SPV_GRAPH_GEMM_TILE_M * PRISM_VK_SPV_GRAPH_GEMM_TILE_N)) {
        return 0;
    }
    if (caps->max_wg_size_x < PRISM_VK_SPV_GRAPH_GEMM_TILE_N ||
        caps->max_wg_size_y < PRISM_VK_SPV_GRAPH_GEMM_TILE_M) {
        return 0;
    }
    return (caps->max_shared_mem_bytes >= PRISM_VK_SPV_GRAPH_GEMM_SHARED_BYTES) ? 1 : 0;
}

static inline int prism_vk_gemm_coopmat_eligible(
    const PrismVkGemmRuntimeCaps* caps,
    uint32_t m, uint32_t n, uint32_t k
) {
    if (!caps || !caps->supports_cooperative_matrix) return 0;
    if (m < PRISM_VK_SPV_GRAPH_GEMM_TILE_M || n < PRISM_VK_SPV_GRAPH_GEMM_TILE_N ||
        k < PRISM_VK_SPV_GRAPH_GEMM_TILE_K) {
        return 0;
    }
    return ((m % PRISM_VK_SPV_GRAPH_GEMM_TILE_M) == 0u &&
            (n % PRISM_VK_SPV_GRAPH_GEMM_TILE_N) == 0u &&
            (k % PRISM_VK_SPV_GRAPH_GEMM_TILE_K) == 0u) ? 1 : 0;
}

static inline PrismVkGemmPipelineKind prism_vk_select_gemm_pipeline(
    const PrismVkGemmRuntimeCaps* caps,
    VkPipeline tiled_pipe,
    VkPipeline coopmat_pipe,
    uint32_t m, uint32_t n, uint32_t k,
    VkPipeline* out_pipe
) {
    if (out_pipe) *out_pipe = VK_NULL_HANDLE;
    if (coopmat_pipe != VK_NULL_HANDLE && prism_vk_gemm_coopmat_eligible(caps, m, n, k)) {
        if (out_pipe) *out_pipe = coopmat_pipe;
        return PRISM_VK_GEMM_PIPE_COOPMAT_KHR;
    }
    if (tiled_pipe != VK_NULL_HANDLE && prism_vk_gemm_limits_supported(caps)) {
        if (out_pipe) *out_pipe = tiled_pipe;
        return PRISM_VK_GEMM_PIPE_TILED_16X16;
    }
    return PRISM_VK_GEMM_PIPE_GEMV_FALLBACK;
}

static inline int prism_vk_validate_gemm_spirv_module(const PrismSpirvModuleDesc* mod) {
    if (prism_spirv_validate_module_desc(mod) != 0) return -1;
    uint32_t bound = mod->words[3];
    uint32_t ls_ok = 0u, desc_mask = 0u, bind_mask = 0u;
    size_t pos = 5u;
    while (pos < mod->word_count) {
        uint32_t hdr = mod->words[pos];
        uint32_t wc = hdr >> 16;
        uint32_t op = hdr & 0xFFFFu;
        if (op == 16u && wc >= 6u && mod->words[pos + 2u] == 17u) {
            if (mod->words[pos + 3u] == mod->local_size_x &&
                mod->words[pos + 4u] == mod->local_size_y &&
                mod->words[pos + 5u] == mod->local_size_z) {
                ls_ok = 1u;
            }
        } else if (op == 71u && wc >= 4u) {
            uint32_t target_id = mod->words[pos + 1u];
            uint32_t dec = mod->words[pos + 2u];
            uint32_t val = mod->words[pos + 3u];
            if (target_id == 0u || target_id >= bound) return -2;
            if (dec == 34u && val == 0u && target_id < 32u) desc_mask |= (1u << target_id);
            if (dec == 33u && val < 4u && target_id < 32u) bind_mask |= (1u << val);
        }
        pos += wc;
    }
    return (ls_ok && desc_mask != 0u && bind_mask == 0x0Fu) ? 0 : -3;
}

#endif /* PRISM_VULKAN_GRAPH_GEMM_SHADERS_H */
