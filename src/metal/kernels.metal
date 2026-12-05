#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Kernels Metal FP16 (pesos/ativacoes half + acumulacao/norm/softmax/residual FP32)
// exclusivos da arquitetura atlantico-encoder (ModernBERT PT-BR, head_dim=64).
// ============================================================================

inline float exact_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f
        + t * (-0.284496736f
        + t * (1.421413741f
        + t * (-1.453152027f
        + t * 1.061405429f))));
    float y = 1.0f - poly * exp(-ax * ax);
    return copysign(y, x);
}

// ----------------------------------------------------------------------------
// 0) embed_lookup_f16: emb_f16[t, e] = embed_w[ids[t], e] (vetorizado half4)
// ----------------------------------------------------------------------------
struct EmbedParams {
    uint T;
    uint E;
};

kernel void embed_lookup_f16(
    device const half4 *embed_w [[buffer(0)]],
    device const uint *ids [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    constant EmbedParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint e4 = p.E >> 2;
    uint total = p.T * e4;
    if (gid >= total) return;
    uint t = gid / e4;
    uint c = gid - t * e4;
    uint tok = ids[t];
    out[gid] = embed_w[tok * e4 + c];
}

// ----------------------------------------------------------------------------
// 1) gemm_f16_f32: C_f32[M, N] = A_f16[M, K] @ B_f16[N, K]^T
//    Tile 32x64x32, 4 simdgroups (128 threads, 16x32 por simdgroup), hardware simdgroup_half8x8 -> float8x8.
//    Assume K multiplo de 32; M e N arbitrarios >= 1 (caminho de borda seguro).
// ----------------------------------------------------------------------------
struct GemmParams {
    uint M;
    uint N;
    uint K;
};

constant uint GEMM_BM = 32;
constant uint GEMM_BN = 64;
constant uint GEMM_BK = 32;
constant uint GEMM_STRIDE = 40; // +8 halfs de padding para eliminar conflito de banco

kernel void gemm_f16_f32(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[GEMM_BM * GEMM_STRIDE];
    threadgroup half Bs[GEMM_BN * GEMM_STRIDE];
    threadgroup float Cs[GEMM_BM * GEMM_BN];

    uint m_base = tgid.y * GEMM_BM;
    uint n_base = tgid.x * GEMM_BN;
    if (m_base >= p.M || n_base >= p.N) return;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1u) * 32;

    // 128 threads carregam As (32x32 = 256 half4 -> 2/thread) e Bs (64x32 = 512 half4 -> 4/thread)
    uint lr = tid >> 3;          // 0..15
    uint lc = (tid & 7u) << 2;   // 0, 4, ..., 28

    uint gm0 = m_base + lr;
    uint gm1 = m_base + lr + 16;
    uint gn0 = n_base + lr;
    uint gn1 = n_base + lr + 16;
    uint gn2 = n_base + lr + 32;
    uint gn3 = n_base + lr + 48;

    for (uint kb = 0; kb < p.K; kb += GEMM_BK) {
        *(threadgroup half4 *)(As + lr * GEMM_STRIDE + lc) =
            (gm0 < p.M) ? *(device const half4 *)(A + gm0 * p.K + kb + lc) : half4(0.0h);
        *(threadgroup half4 *)(As + (lr + 16) * GEMM_STRIDE + lc) =
            (gm1 < p.M) ? *(device const half4 *)(A + gm1 * p.K + kb + lc) : half4(0.0h);

        *(threadgroup half4 *)(Bs + lr * GEMM_STRIDE + lc) =
            (gn0 < p.N) ? *(device const half4 *)(B + gn0 * p.K + kb + lc) : half4(0.0h);
        *(threadgroup half4 *)(Bs + (lr + 16) * GEMM_STRIDE + lc) =
            (gn1 < p.N) ? *(device const half4 *)(B + gn1 * p.K + kb + lc) : half4(0.0h);
        *(threadgroup half4 *)(Bs + (lr + 32) * GEMM_STRIDE + lc) =
            (gn2 < p.N) ? *(device const half4 *)(B + gn2 * p.K + kb + lc) : half4(0.0h);
        *(threadgroup half4 *)(Bs + (lr + 48) * GEMM_STRIDE + lc) =
            (gn3 < p.N) ? *(device const half4 *)(B + gn3 * p.K + kb + lc) : half4(0.0h);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < GEMM_BK; ks += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1, mb2, mb3;
            simdgroup_load(ma0, As + (sg_m + 0) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), false);
            simdgroup_load(ma1, As + (sg_m + 8) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), false);
            simdgroup_load(mb0, Bs + (sg_n + 0) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), true);
            simdgroup_load(mb1, Bs + (sg_n + 8) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), true);
            simdgroup_load(mb2, Bs + (sg_n + 16) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), true);
            simdgroup_load(mb3, Bs + (sg_n + 24) * GEMM_STRIDE + ks, GEMM_STRIDE, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc02, ma0, mb2, acc02);
            simdgroup_multiply_accumulate(acc03, ma0, mb3, acc03);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            simdgroup_multiply_accumulate(acc12, ma1, mb2, acc12);
            simdgroup_multiply_accumulate(acc13, ma1, mb3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_base + GEMM_BM <= p.M && n_base + GEMM_BN <= p.N) {
        simdgroup_store(acc00, C + (m_base + sg_m + 0) * p.N + (n_base + sg_n + 0), p.N, ulong2(0, 0), false);
        simdgroup_store(acc01, C + (m_base + sg_m + 0) * p.N + (n_base + sg_n + 8), p.N, ulong2(0, 0), false);
        simdgroup_store(acc02, C + (m_base + sg_m + 0) * p.N + (n_base + sg_n + 16), p.N, ulong2(0, 0), false);
        simdgroup_store(acc03, C + (m_base + sg_m + 0) * p.N + (n_base + sg_n + 24), p.N, ulong2(0, 0), false);
        simdgroup_store(acc10, C + (m_base + sg_m + 8) * p.N + (n_base + sg_n + 0), p.N, ulong2(0, 0), false);
        simdgroup_store(acc11, C + (m_base + sg_m + 8) * p.N + (n_base + sg_n + 8), p.N, ulong2(0, 0), false);
        simdgroup_store(acc12, C + (m_base + sg_m + 8) * p.N + (n_base + sg_n + 16), p.N, ulong2(0, 0), false);
        simdgroup_store(acc13, C + (m_base + sg_m + 8) * p.N + (n_base + sg_n + 24), p.N, ulong2(0, 0), false);
    } else {
        simdgroup_store(acc00, Cs + (sg_m + 0) * GEMM_BN + (sg_n + 0), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc01, Cs + (sg_m + 0) * GEMM_BN + (sg_n + 8), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc02, Cs + (sg_m + 0) * GEMM_BN + (sg_n + 16), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc03, Cs + (sg_m + 0) * GEMM_BN + (sg_n + 24), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc10, Cs + (sg_m + 8) * GEMM_BN + (sg_n + 0), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc11, Cs + (sg_m + 8) * GEMM_BN + (sg_n + 8), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc12, Cs + (sg_m + 8) * GEMM_BN + (sg_n + 16), GEMM_BN, ulong2(0, 0), false);
        simdgroup_store(acc13, Cs + (sg_m + 8) * GEMM_BN + (sg_n + 24), GEMM_BN, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < GEMM_BM * GEMM_BN; idx += 128) {
            uint r = idx / GEMM_BN;
            uint c = idx - r * GEMM_BN;
            if (m_base + r < p.M && n_base + c < p.N) {
                C[(m_base + r) * p.N + (n_base + c)] = Cs[idx];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2) add_rms_norm_f16 & 3) add_rms_norm_f32
//    Fundido: h[t, j] += proj[t, j] (se has_proj != 0) + RMSNorm FP32 -> half ou float.
// ----------------------------------------------------------------------------
struct RmsParams {
    uint T;
    uint H;
    float eps;
    uint has_proj;
};

kernel void add_rms_norm_f16(
    device float *h [[buffer(0)]],
    device const float *proj [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant RmsParams &p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    threadgroup float inv_rms;
    if (t >= p.T) return;
    uint base = t * p.H;
    float ss = 0.0f;
    for (uint j = tid; j < p.H; j += 256) {
        float v = h[base + j];
        if (p.has_proj != 0u) {
            v += proj[base + j];
            h[base + j] = v;
        }
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += sg_sums[i];
        inv_rms = rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = inv_rms;
    for (uint j = tid; j < p.H; j += 256) {
        out[base + j] = half(h[base + j] * s * weight[j]);
    }
}

kernel void add_rms_norm_f32(
    device float *h [[buffer(0)]],
    device const float *proj [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RmsParams &p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    threadgroup float inv_rms;
    if (t >= p.T) return;
    uint base = t * p.H;
    float ss = 0.0f;
    for (uint j = tid; j < p.H; j += 256) {
        float v = h[base + j];
        if (p.has_proj != 0u) {
            v += proj[base + j];
            h[base + j] = v;
        }
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += sg_sums[i];
        inv_rms = rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = inv_rms;
    for (uint j = tid; j < p.H; j += 256) {
        out[base + j] = h[base + j] * s * weight[j];
    }
}

// ----------------------------------------------------------------------------
// 4) rope_qkv_to_hm_f16: RoPE split-half FP32 + transposicao (T, 3H) -> (heads, T, hd) em half
// ----------------------------------------------------------------------------
struct RopeParams {
    uint T;
    uint num_heads;
    uint head_dim;
};

kernel void rope_qkv_to_hm_f16(
    device const float *qkv [[buffer(0)]],
    device const uint *pos [[buffer(1)]],
    device const float *cos_tbl [[buffer(2)]],
    device const float *sin_tbl [[buffer(3)]],
    device half *q_hm [[buffer(4)]],
    device half *k_hm [[buffer(5)]],
    device half *v_hm [[buffer(6)]],
    constant RopeParams &p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_hd = p.head_dim >> 1;
    uint total = p.T * p.num_heads * half_hd;
    if (gid >= total) return;

    uint j = gid % half_hd;
    uint tmp = gid / half_hd;
    uint head = tmp % p.num_heads;
    uint t = tmp / p.num_heads;

    uint pos_t = pos[t];
    float c = cos_tbl[pos_t * half_hd + j];
    float s = sin_tbl[pos_t * half_hd + j];

    uint H = p.num_heads * p.head_dim;
    uint src = t * (3 * H) + head * p.head_dim;
    float qa = qkv[src + j];
    float qb = qkv[src + j + half_hd];
    float ka = qkv[src + H + j];
    float kb = qkv[src + H + j + half_hd];
    float va = qkv[src + 2 * H + j];
    float vb = qkv[src + 2 * H + j + half_hd];

    uint dst = (head * p.T + t) * p.head_dim;
    q_hm[dst + j] = half(qa * c - qb * s);
    q_hm[dst + j + half_hd] = half(qa * s + qb * c);
    k_hm[dst + j] = half(ka * c - kb * s);
    k_hm[dst + j + half_hd] = half(ka * s + kb * c);
    v_hm[dst + j] = half(va);
    v_hm[dst + j + half_hd] = half(vb);
}

// ----------------------------------------------------------------------------
// 5) attention_flash_hm: FlashAttention-2 varlen bidirecional (local w=128 + global 8k)
//    BQ=32 queries x BC=32 keys, head_dim=64 fixo, 4 simdgroups (128 threads, 8 queries/sg).
//    Q@K^T e P@V rodam em simdgroup_multiply_accumulate (FP16 -> FP32); softmax online FP32
//    por bloco de 32 chaves. Escreve direto em token-major out_f16 (T, H).
// ----------------------------------------------------------------------------
struct AttnParams {
    uint T;
    uint num_heads;
    uint half_window; // 64 para local (w=128), 0 para global
    float scale;
};

kernel void attention_flash_hm(
    device const half *q_hm [[buffer(0)]],
    device const half *k_hm [[buffer(1)]],
    device const half *v_hm [[buffer(2)]],
    device const uint *cu_seqlens [[buffer(3)]],
    device const uint *doc_of_tok [[buffer(4)]],
    device half *out_f16 [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32 * 64];        // 4 KiB
    threadgroup half KVs[32 * 64];       // 4 KiB (reutilizado K depois V)
    threadgroup half Ps[32 * 32];        // 2 KiB
    threadgroup float Scratch[32 * 64];  // 8 KiB (reutilizado Ss 32x32 depois PVs 32x64)
    threadgroup uint tg_los[32];
    threadgroup uint tg_his[32];

    uint head = tgid.y;
    uint q_base = tgid.x * 32u;
    uint head_off = head * p.T * 64u;

    // 1) Calcula [lo, hi) por query do bloco de 32 tokens (usando primeiras 32 threads)
    if (tid < 32u) {
        uint q_tok = q_base + tid;
        if (q_tok < p.T) {
            uint doc = doc_of_tok[q_tok];
            uint ds = cu_seqlens[doc];
            uint de = cu_seqlens[doc + 1];
            if (p.half_window > 0u) {
                tg_los[tid] = (q_tok > ds + p.half_window) ? (q_tok - p.half_window) : ds;
                tg_his[tid] = min(de, q_tok + p.half_window + 1u);
            } else {
                tg_los[tid] = ds;
                tg_his[tid] = de;
            }
        } else {
            tg_los[tid] = p.T;
            tg_his[tid] = 0u;
        }
    }

    // 2) Carrega Qs[32][64] cooperativamente (128 threads, 4 half4/thread)
    uint lr = tid >> 2;          // 0..31
    uint lc = (tid & 3u) << 4;   // 0, 16, 32, 48
    {
        uint qt = q_base + lr;
        uint dst = lr * 64u + lc;
        if (qt < p.T) {
            uint src = head_off + qt * 64u + lc;
            #pragma unroll
            for (uint u = 0; u < 16; u += 4) {
                *(threadgroup half4 *)(Qs + dst + u) = *(device const half4 *)(q_hm + src + u);
            }
        } else {
            #pragma unroll
            for (uint u = 0; u < 16; u += 4) {
                *(threadgroup half4 *)(Qs + dst + u) = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Uniao [tg_lo, tg_hi) dos 32 tokens do threadgroup
    uint tg_lo = tg_los[0];
    uint tg_hi = tg_his[0];
    for (uint i = 1; i < 32u; ++i) {
        tg_lo = min(tg_lo, tg_los[i]);
        tg_hi = max(tg_hi, tg_his[i]);
    }

    // Cada simdgroup possui 8 queries consecutivas: [sg_q .. sg_q + 8)
    uint sg_q = sg * 8u;
    float m_r[8];
    float l_r[8];
    float o0[8];
    float o1[8];
    uint my_lo[8];
    uint my_hi[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) {
        m_r[r] = -INFINITY;
        l_r[r] = 0.0f;
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        my_lo[r] = tg_los[sg_q + r];
        my_hi[r] = tg_his[sg_q + r];
    }

    for (uint k_start = tg_lo; k_start < tg_hi; k_start += 32u) {
        uint k_len = min(32u, tg_hi - k_start);

        // A) Carrega K_tile[32][64] em KVs
        {
            uint dst = lr * 64u + lc;
            if (lr < k_len) {
                uint src = head_off + (k_start + lr) * 64u + lc;
                #pragma unroll
                for (uint u = 0; u < 16; u += 4) {
                    *(threadgroup half4 *)(KVs + dst + u) = *(device const half4 *)(k_hm + src + u);
                }
            } else {
                #pragma unroll
                for (uint u = 0; u < 16; u += 4) {
                    *(threadgroup half4 *)(KVs + dst + u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // B) S_tile (8 x 32) = Qs[sg_q..+8][0..64] @ KVs[0..32][0..64]^T via simdgroup MMA
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 64u; d += 8u) {
            simdgroup_half8x8 mq, mk0, mk1, mk2, mk3;
            simdgroup_load(mq, Qs + sg_q * 64u + d, 64, ulong2(0, 0), false);
            simdgroup_load(mk0, KVs + 0u * 64u + d, 64, ulong2(0, 0), true);
            simdgroup_load(mk1, KVs + 8u * 64u + d, 64, ulong2(0, 0), true);
            simdgroup_load(mk2, KVs + 16u * 64u + d, 64, ulong2(0, 0), true);
            simdgroup_load(mk3, KVs + 24u * 64u + d, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, mq, mk0, s0);
            simdgroup_multiply_accumulate(s1, mq, mk1, s1);
            simdgroup_multiply_accumulate(s2, mq, mk2, s2);
            simdgroup_multiply_accumulate(s3, mq, mk3, s3);
        }
        // Grava Ss[sg_q..+8][0..32] em Scratch (stride 32)
        simdgroup_store(s0, Scratch + sg_q * 32u + 0u, 32, ulong2(0, 0), false);
        simdgroup_store(s1, Scratch + sg_q * 32u + 8u, 32, ulong2(0, 0), false);
        simdgroup_store(s2, Scratch + sg_q * 32u + 16u, 32, ulong2(0, 0), false);
        simdgroup_store(s3, Scratch + sg_q * 32u + 24u, 32, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // C) Softmax online FP32 por bloco de 32 chaves (1 lane = 1 chave) -> Ps[32][32] half
        uint k_idx = k_start + lane;
        float alpha_r[8];
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            bool valid_k = (lane < k_len) && (k_idx >= my_lo[r]) && (k_idx < my_hi[r]);
            float score = valid_k ? (Scratch[(sg_q + r) * 32u + lane] * p.scale) : -INFINITY;
            float tile_max = simd_max(score);
            if (tile_max > -INFINITY) {
                float m_new = max(m_r[r], tile_max);
                float alpha = (l_r[r] > 0.0f) ? exp(m_r[r] - m_new) : 0.0f;
                float prob = valid_k ? exp(score - m_new) : 0.0f;
                float tile_sum = simd_sum(prob);
                l_r[r] = l_r[r] * alpha + tile_sum;
                m_r[r] = m_new;
                alpha_r[r] = alpha;
                Ps[(sg_q + r) * 32u + lane] = half(prob);
            } else {
                alpha_r[r] = 1.0f;
                Ps[(sg_q + r) * 32u + lane] = half(0.0h);
            }
        }

        // D) Carrega V_tile[32][64] em KVs (apos todos simdgroups terminarem de ler K e Scratch)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint dst = lr * 64u + lc;
            if (lr < k_len) {
                uint src = head_off + (k_start + lr) * 64u + lc;
                #pragma unroll
                for (uint u = 0; u < 16; u += 4) {
                    *(threadgroup half4 *)(KVs + dst + u) = *(device const half4 *)(v_hm + src + u);
                }
            } else {
                #pragma unroll
                for (uint u = 0; u < 16; u += 4) {
                    *(threadgroup half4 *)(KVs + dst + u) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // E) PV_tile (8 x 64) = Ps[sg_q..+8][0..32] @ KVs[0..32][0..64] via simdgroup MMA
        simdgroup_float8x8 pv[8];
        #pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            pv[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, Ps + sg_q * 32u + kk, 32, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < 8u; ++c) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, KVs + kk * 64u + c * 8u, 64, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(pv[c], mp, mv, pv[c]);
            }
        }
        #pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            simdgroup_store(pv[c], Scratch + sg_q * 64u + c * 8u, 64, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // F) Acumula online em FP32 nos registradores (re-escala 1x por bloco de 32 chaves)
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            uint row = (sg_q + r) * 64u;
            o0[r] = o0[r] * alpha_r[r] + Scratch[row + lane];
            o1[r] = o1[r] * alpha_r[r] + Scratch[row + lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3) Normaliza e escreve direto em token-major out_f16 (T, H)
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) {
        uint q_tok = q_base + sg_q + r;
        if (q_tok < p.T && l_r[r] > 0.0f) {
            float inv_l = 1.0f / l_r[r];
            uint oo = q_tok * (p.num_heads * 64u) + head * 64u;
            out_f16[oo + lane] = half(o0[r] * inv_l);
            out_f16[oo + lane + 32u] = half(o1[r] * inv_l);
        }
    }
}

// ----------------------------------------------------------------------------
// 6) geglu_f16: gate_f16[t, c] = half(gelu_erf(wgu[t, c]) * wgu[t, FFN + c])
// ----------------------------------------------------------------------------
struct GegluParams {
    uint T;
    uint FFN;
};

kernel void geglu_f16(
    device const float *wgu [[buffer(0)]],
    device half *out_f16 [[buffer(1)]],
    constant GegluParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.T * p.FFN;
    if (gid >= total) return;
    uint t = gid / p.FFN;
    uint c = gid - t * p.FFN;
    uint base = t * (2u * p.FFN);
    float g = wgu[base + c];
    float u = wgu[base + p.FFN + c];
    float gelu = 0.5f * g * (1.0f + exact_erf(g * 0.7071067811865475f));
    out_f16[gid] = half(gelu * u);
}

// ----------------------------------------------------------------------------
// 7) pool_mean_l2_f32: pooling mean (ignora [CLS]/[SEP] se len > 2) + L2 + MRL
// ----------------------------------------------------------------------------
struct PoolParams {
    uint B;
    uint H;
    uint dim;
};

kernel void pool_mean_l2_f32(
    device const float *xn [[buffer(0)]],
    device const uint *cu_seqlens [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant PoolParams &p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float mean_buf[1024];
    threadgroup float sg_sums[8];
    threadgroup float inv_norm;
    if (b >= p.B) return;
    uint s = cu_seqlens[b];
    uint e = cu_seqlens[b + 1];
    if (e - s > 2u) {
        s += 1u;
        e -= 1u;
    }
    float inv = 1.0f / float(e - s);

    float ss = 0.0f;
    for (uint j = tid; j < p.H; j += 256) {
        float acc = 0.0f;
        for (uint t = s; t < e; ++t) {
            acc += xn[t * p.H + j];
        }
        float v = acc * inv;
        mean_buf[j] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += sg_sums[i];
        inv_norm = 1.0f / max(sqrt(total), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float nf = inv_norm;
    float ss_mrl = 0.0f;
    for (uint j = tid; j < p.H; j += 256) {
        float v = mean_buf[j] * nf;
        mean_buf[j] = v;
        if (j < p.dim) ss_mrl += v * v;
    }
    if (p.dim < p.H) {
        ss_mrl = simd_sum(ss_mrl);
        if (lane == 0) sg_sums[sg_id] = ss_mrl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint i = 0; i < 8; ++i) total += sg_sums[i];
            inv_norm = 1.0f / max(sqrt(total), 1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm = inv_norm;
        for (uint j = tid; j < p.dim; j += 256) {
            out[b * p.dim + j] = mean_buf[j] * nm;
        }
    } else {
        for (uint j = tid; j < p.dim; j += 256) {
            out[b * p.dim + j] = mean_buf[j];
        }
    }
}

// ----------------------------------------------------------------------------
// 8) rerank_head_f32: score[b] = dot(xn[cu_seqlens[b]], weight) + bias
// ----------------------------------------------------------------------------
struct RerankParams {
    uint B;
    uint H;
    float bias;
};

kernel void rerank_head_f32(
    device const float *xn [[buffer(0)]],
    device const uint *cu_seqlens [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant RerankParams &p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    if (b >= p.B) return;
    uint cls_tok = cu_seqlens[b];
    uint base = cls_tok * p.H;
    float acc = 0.0f;
    for (uint j = tid; j < p.H; j += 256) {
        acc += xn[base + j] * weight[j];
    }
    acc = simd_sum(acc);
    if (lane == 0) sg_sums[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8; ++i) total += sg_sums[i];
        out[b] = total + p.bias;
    }
}
