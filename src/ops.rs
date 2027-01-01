//! Operadores CPU otimizados e portateis (ARM64 NEON/sdot/i8mm + x86_64 AVX2/FMA):
//! - GEMM empacotada 4x4/4x8 com work-stealing dinamico (F32, F16, Q8_0)
//! - Operadores fundidos (`add_rms_norm_q8`, `geglu_q8`, `rope_qkv_to_hm`)
//! - `exp` e `gelu` vetoriais (NEON/AVX2)
//! - Atencao streaming head-major contigua 4x4 com online-softmax (local `w=128` e global ate 8.192)

use crate::cpu::ThreadPool;
use crate::weights::{f16_to_f32, F16Matrix, Q8Layout, Q8Matrix, WeightTensor, Q8_BLOCK};

/// Verifica em runtime se devemos empacotar ativacoes `ActQ8` tambem para `smmla` (`i8mm`).
#[inline]
pub fn use_i8mm() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("i8mm")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Ativacoes quantizadas dinamicamente em `Q8_0` (blocos de 32 com escala FP32).
/// Em CPUs ARM64 com `i8mm`, `quants_i8mm` guarda pares de linhas intercalados em fatias de 8 bytes
/// (`[x(2p)[s*8..+8], x(2p+1)[s*8..+8]]`) diretamente para `smmla`, pre-alocado no `Workspace`.
#[derive(Default)]
pub struct ActQ8 {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>,
    pub quants: Vec<i8>,
    pub quants_i8mm: Vec<i8>,
}

impl ActQ8 {
    pub fn ensure(&mut self, rows: usize, cols: usize) {
        debug_assert!(cols.is_multiple_of(Q8_BLOCK));
        let bpr = cols / Q8_BLOCK;
        self.rows = rows;
        self.cols = cols;
        self.blocks_per_row = bpr;
        let ns = rows * bpr;
        let nq = rows * cols;
        if self.scales.len() < ns {
            self.scales.resize(ns, 0.0);
        }
        if self.quants.len() < nq {
            self.quants.resize(nq, 0);
        }
        if use_i8mm() {
            let pairs = rows.div_ceil(2);
            let ni = pairs * 2 * cols;
            if self.quants_i8mm.len() < ni {
                self.quants_i8mm.resize(ni, 0);
            }
        }
    }
}

/// Empacota pares de linhas ja quantizadas em `quants[r0..r1]` para `quants_i8mm` (fatias de 8 bytes).
#[inline]
fn pack_act_pairs_i8mm(
    quants: &[i8],
    quants_i8mm: &mut [i8],
    rows: usize,
    cols: usize,
    bpr: usize,
    r0: usize,
    r1: usize,
) {
    debug_assert!(r0.is_multiple_of(2));
    let mut r = r0;
    while r < r1 {
        let p = r / 2;
        let has_b = r + 1 < rows;
        let a_row = &quants[r * cols..(r + 1) * cols];
        let b_row = if has_b {
            &quants[(r + 1) * cols..(r + 2) * cols]
        } else {
            &[]
        };
        let dst = &mut quants_i8mm[p * 2 * cols..(p + 1) * 2 * cols];
        for b in 0..bpr {
            for s in 0..4 {
                let k0 = b * Q8_BLOCK + s * 8;
                let off = b * 64 + s * 16;
                dst[off..off + 8].copy_from_slice(&a_row[k0..k0 + 8]);
                if has_b {
                    dst[off + 8..off + 16].copy_from_slice(&b_row[k0..k0 + 8]);
                } else {
                    dst[off + 8..off + 16].fill(0);
                }
            }
        }
        r += 2;
    }
}

/// Quantiza uma linha FP32 em blocos de 32 `i8` + escalas FP32.
#[inline]
fn quantize_row_q8(xr: &[f32], sr: &mut [f32], qr: &mut [i8]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON obrigatorio em aarch64.
        unsafe { quantize_row_q8_neon(xr, sr, qr) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 verificado em runtime.
            unsafe { quantize_row_q8_avx2(xr, sr, qr) };
        } else {
            quantize_row_q8_scalar(xr, sr, qr);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        quantize_row_q8_scalar(xr, sr, qr);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn quantize_row_q8_scalar(xr: &[f32], sr: &mut [f32], qr: &mut [i8]) {
    for (b, blk) in xr.as_chunks::<Q8_BLOCK>().0.iter().enumerate() {
        let max_abs = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = max_abs / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        sr[b] = d;
        let dst = &mut qr[b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
        for (o, &v) in dst.iter_mut().zip(blk) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_q8_avx2(xr: &[f32], sr: &mut [f32], qr: &mut [i8]) {
    use std::arch::x86_64::*;
    let bpr = sr.len();
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let vmin = _mm256_set1_ps(-127.0);
    let vmax = _mm256_set1_ps(127.0);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for b in 0..bpr {
        let base = xr.as_ptr().add(b * 32);
        let v0 = _mm256_loadu_ps(base);
        let v1 = _mm256_loadu_ps(base.add(8));
        let v2 = _mm256_loadu_ps(base.add(16));
        let v3 = _mm256_loadu_ps(base.add(24));

        let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let m8 = _mm256_max_ps(m01, m23);
        let lo = _mm256_castps256_ps128(m8);
        let hi = _mm256_extractf128_ps(m8, 1);
        let m4 = _mm_max_ps(lo, hi);
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let max_abs = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));

        let d = max_abs / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        *sr.get_unchecked_mut(b) = d;

        let vinv = _mm256_set1_ps(inv);
        let i0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v0, vinv), vmin),
            vmax,
        ));
        let i1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v1, vinv), vmin),
            vmax,
        ));
        let i2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v2, vinv), vmin),
            vmax,
        ));
        let i3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v3, vinv), vmin),
            vmax,
        ));
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(qr.as_mut_ptr().add(b * 32) as *mut __m256i, packed);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_neon(xr: &[f32], sr: &mut [f32], qr: &mut [i8]) {
    use std::arch::aarch64::*;
    let bpr = sr.len();
    for b in 0..bpr {
        let base = xr.as_ptr().add(b * 32);
        let mut vmax = vdupq_n_f32(0.0);
        for k in 0..8 {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(base.add(k * 4))));
        }
        let max_abs = vmaxvq_f32(vmax);
        let d = max_abs / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        *sr.get_unchecked_mut(b) = d;
        let vinv = vdupq_n_f32(inv);
        let dst = qr.as_mut_ptr().add(b * 32);
        for half in 0..2 {
            let p = base.add(half * 16);
            let i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), vinv));
            let i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), vinv));
            let i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), vinv));
            let i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), vinv));
            let s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            let s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(
                dst.add(half * 16),
                vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)),
            );
        }
    }
}

/// Quantiza ativacoes `x (m, k)` em `ActQ8` com work-stealing dinamico em pares de linhas.
pub fn quantize_activations_q8(x: &[f32], k: usize, act: &mut ActQ8, pool: &ThreadPool) {
    let m = x.len() / k;
    act.ensure(m, k);
    let bpr = act.blocks_per_row;
    let i8mm = use_i8mm();
    let x_ptr = x.as_ptr() as usize;
    let s_ptr = act.scales.as_mut_ptr() as usize;
    let q_ptr = act.quants.as_mut_ptr() as usize;
    let qi_ptr = act.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * k < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        // SAFETY: cada bloco [r0..r1) escreve em faixas disjuntas de linhas e pares.
        unsafe {
            for r in r0..r1 {
                let xr = std::slice::from_raw_parts((x_ptr as *const f32).add(r * k), k);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * k), k);
                quantize_row_q8(xr, sr, qr);
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * k);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * k);
                pack_act_pairs_i8mm(q_all, qi_all, m, k, bpr, r0, r1);
            }
        }
    });
}

// ============================================================================
// Primitivas SIMD basicas: dot, scale, axpy, exp_f32x4, gelu_f32x4
// ============================================================================

/// Produto escalar FP32 SIMD (NEON/AVX2/escalar).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON obrigatorio em aarch64.
        unsafe { dot_f32_neon(a, b) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            return unsafe { dot_f32_avx2(a, b) };
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

#[allow(dead_code)]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut s0, mut s1, mut s2, mut s3) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    let mut i = 0;
    while i + 16 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        s2 = vfmaq_f32(s2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        s3 = vfmaq_f32(s3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    while i + 4 <= n {
        s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let mut total = vaddvq_f32(s0);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
        s1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            s1,
        );
        i += 16;
    }
    s0 = _mm256_add_ps(s0, s1);
    while i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(s0);
    let hi = _mm256_extractf128_ps(s0, 1);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sum2, _mm_movehl_ps(shuf, sum2)));
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_f32_avx2(dst: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(scale);
    let p = dst.as_mut_ptr();
    let n = dst.len();
    let mut i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vs));
        i += 8;
    }
    while i < n {
        *p.add(i) *= scale;
        i += 1;
    }
}

/// `dst[i] *= scale` (SIMD).
#[inline]
fn scale_f32(dst: &mut [f32], scale: f32) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let vs = vdupq_n_f32(scale);
        let p = dst.as_mut_ptr();
        let n = dst.len();
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), vs));
            i += 4;
        }
        while i < n {
            *p.add(i) *= scale;
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 verificado em runtime.
            unsafe { scale_f32_avx2(dst, scale) };
        } else {
            dst.iter_mut().for_each(|v| *v *= scale);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    dst.iter_mut().for_each(|v| *v *= scale);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let (pd, ps) = (dst.as_mut_ptr(), src.as_ptr());
    let n = dst.len();
    let mut i = 0;
    while i + 16 <= n {
        let d0 = _mm256_fmadd_ps(_mm256_loadu_ps(ps.add(i)), va, _mm256_loadu_ps(pd.add(i)));
        let d1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ps.add(i + 8)),
            va,
            _mm256_loadu_ps(pd.add(i + 8)),
        );
        _mm256_storeu_ps(pd.add(i), d0);
        _mm256_storeu_ps(pd.add(i + 8), d1);
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_fmadd_ps(_mm256_loadu_ps(ps.add(i)), va, _mm256_loadu_ps(pd.add(i)));
        _mm256_storeu_ps(pd.add(i), d0);
        i += 8;
    }
    while i < n {
        *pd.add(i) += alpha * *ps.add(i);
        i += 1;
    }
}

/// `dst[i] += alpha * src[i]` (usado fora de aarch64 no fallback de `attention_streaming_hm`).
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn axpy_f32(dst: &mut [f32], alpha: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            unsafe { axpy_f32_avx2(dst, alpha, src) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

/// `exp` vetorial rapido (Cody-Waite + polinomio grau 5, erro relativo < 5e-7, seguro em [-88, 88]).
#[inline]
pub fn fast_exp_f32(x: f32) -> f32 {
    if x < -87.336_55 {
        return 0.0;
    }
    let x = x.min(88.376_26);
    let k = (x * std::f32::consts::LOG2_E).round();
    let r = (-k).mul_add(0.693_145_75, x);
    let r = (-k).mul_add(1.428_606_8e-6, r);
    let p = 0.001_388_889_f32
        .mul_add(r, 0.008_333_334)
        .mul_add(r, 0.041_666_668)
        .mul_add(r, 0.166_666_67)
        .mul_add(r, 0.5)
        .mul_add(r, 1.0)
        .mul_add(r, 1.0);
    let pow2 = f32::from_bits(((k as i32 + 127) as u32) << 23);
    p * pow2
}

/// `exp` em 4 floats simultaneos (NEON em aarch64, escalar/autovec no resto).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn fast_exp_f32x4_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let lo = vdupq_n_f32(-87.336_55);
    let hi = vdupq_n_f32(88.376_26);
    let underflow = vcltq_f32(x, lo);
    let xc = vminq_f32(vmaxq_f32(x, lo), hi);
    let kf = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(std::f32::consts::LOG2_E)));
    let r = vfmsq_f32(xc, kf, vdupq_n_f32(0.693_145_75));
    let r = vfmsq_f32(r, kf, vdupq_n_f32(1.428_606_8e-6));
    let mut p = vfmaq_f32(vdupq_n_f32(0.008_333_334), r, vdupq_n_f32(0.001_388_889));
    p = vfmaq_f32(vdupq_n_f32(0.041_666_668), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.166_666_67), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
    let ki = vaddq_s32(vcvtnq_s32_f32(kf), vdupq_n_s32(127));
    let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ki));
    vbslq_f32(underflow, vdupq_n_f32(0.0), vmulq_f32(p, pow2))
}

/// `erf` em `f32` (Abramowitz & Stegun 7.1.26, erro maximo < 2e-7).
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let r = 1.0 - poly * fast_exp_f32(-a * a);
    r.copysign(x)
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn gelu_f32x4_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let z = vmulq_f32(x, vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2));
    let a = vabsq_f32(z);
    let denom = vfmaq_f32(vdupq_n_f32(1.0), a, vdupq_n_f32(0.327_591_1));
    let t = vdivq_f32(vdupq_n_f32(1.0), denom);
    let mut poly = vfmaq_f32(vdupq_n_f32(-1.453_152_1), t, vdupq_n_f32(1.061_405_4));
    poly = vfmaq_f32(vdupq_n_f32(1.421_413_8), t, poly);
    poly = vfmaq_f32(vdupq_n_f32(-0.284_496_72), t, poly);
    poly = vfmaq_f32(vdupq_n_f32(0.254_829_6), t, poly);
    poly = vmulq_f32(poly, t);
    let e = fast_exp_f32x4_neon(vnegq_f32(vmulq_f32(a, a)));
    let erf_abs = vsubq_f32(vdupq_n_f32(1.0), vmulq_f32(poly, e));
    // copysign(erf_abs, z)
    let sign_mask = vdupq_n_u32(0x8000_0000);
    let erf_v = vreinterpretq_f32_u32(vbslq_u32(
        sign_mask,
        vreinterpretq_u32_f32(z),
        vreinterpretq_u32_f32(erf_abs),
    ));
    vmulq_f32(
        vmulq_f32(vdupq_n_f32(0.5), x),
        vaddq_f32(vdupq_n_f32(1.0), erf_v),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fast_exp_f32x8_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-87.336_55);
    let hi = _mm256_set1_ps(88.376_26);
    let underflow = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let kf = _mm256_round_ps(
        _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693_145_75), xc);
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428_606_8e-6), r);
    let mut p = _mm256_fmadd_ps(
        r,
        _mm256_set1_ps(0.001_388_889),
        _mm256_set1_ps(0.008_333_334),
    );
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.041_666_668));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.166_666_67));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    _mm256_andnot_ps(underflow, _mm256_mul_ps(p, pow2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn gelu_f32x8_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let z = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
    let a = _mm256_and_ps(z, abs_mask);
    let denom = _mm256_fmadd_ps(a, _mm256_set1_ps(0.327_591_1), one);
    let t = _mm256_div_ps(one, denom);
    let mut poly = _mm256_fmadd_ps(t, _mm256_set1_ps(1.061_405_4), _mm256_set1_ps(-1.453_152_1));
    poly = _mm256_fmadd_ps(t, poly, _mm256_set1_ps(1.421_413_8));
    poly = _mm256_fmadd_ps(t, poly, _mm256_set1_ps(-0.284_496_72));
    poly = _mm256_fmadd_ps(t, poly, _mm256_set1_ps(0.254_829_6));
    poly = _mm256_mul_ps(poly, t);
    let neg_a2 = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(a, a));
    let e = fast_exp_f32x8_avx2(neg_a2);
    let erf_abs = _mm256_fnmadd_ps(poly, e, one);
    let erf_v = _mm256_or_ps(_mm256_and_ps(z, sign_mask), erf_abs);
    _mm256_mul_ps(
        _mm256_mul_ps(_mm256_set1_ps(0.5), x),
        _mm256_add_ps(one, erf_v),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn geglu_row_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = gate.len();
    let (pg, pu, po) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let gv = gelu_f32x8_avx2(_mm256_loadu_ps(pg.add(i)));
        _mm256_storeu_ps(po.add(i), _mm256_mul_ps(gv, _mm256_loadu_ps(pu.add(i))));
        i += 8;
    }
    while i < n {
        *po.add(i) = gelu(*pg.add(i)) * *pu.add(i);
        i += 1;
    }
}

/// `out[i] = gelu(gate[i]) * up[i]` vetorizado (NEON, AVX2+FMA ou escalar).
#[inline]
fn geglu_row(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let (pg, pu, po) = (gate.as_ptr(), up.as_ptr(), out.as_mut_ptr());
        let mut i = 0;
        while i + 4 <= n {
            let gv = gelu_f32x4_neon(vld1q_f32(pg.add(i)));
            vst1q_f32(po.add(i), vmulq_f32(gv, vld1q_f32(pu.add(i))));
            i += 4;
        }
        while i < n {
            *po.add(i) = gelu(*pg.add(i)) * *pu.add(i);
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            unsafe { geglu_row_avx2(gate, up, out) };
        } else {
            for i in 0..n {
                out[i] = gelu(gate[i]) * up[i];
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..n {
        out[i] = gelu(gate[i]) * up[i];
    }
}

// ============================================================================
// GEMM F32 / F16 / Q8_0 com work-stealing dinamico e layouts empacotados
// ============================================================================

#[derive(Clone, Copy)]
struct Tile {
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn linear_weight(
    x: &[f32],
    act_q8: Option<&ActQ8>,
    w: WeightTensor<'_>,
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    match w {
        WeightTensor::F32(wf) => linear(x, wf, bias, k, n, out, pool),
        WeightTensor::F16(wf16) => linear_f16(x, wf16, bias, out, pool),
        WeightTensor::Q8(wq8) => {
            let aq = act_q8.expect("linear_weight(Q8_0) exige ActQ8 pre-quantizado");
            linear_q8(aq, wq8, bias, out, pool);
        }
    }
}

/// `out[m, n] = x[m, k] * w[n, k]^T` (+ `bias[n]` se houver) em FP32 com work-stealing em N.
pub fn linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    debug_assert_eq!(w.len(), n * k);
    let m = x.len() / k;
    debug_assert_eq!(m * n, out.len());
    if m == 0 || n == 0 {
        return;
    }
    if m * n * k < 65_536 || pool.num_threads() == 1 {
        gemm_f32_tile(
            x,
            w,
            bias,
            (k, n),
            out,
            Tile {
                r0: 0,
                r1: m,
                c0: 0,
                c1: n,
            },
        );
        return;
    }

    let x_ptr = x.as_ptr() as usize;
    let w_ptr = w.as_ptr() as usize;
    let b_ptr = bias.map_or(0usize, |b| b.as_ptr() as usize);
    let o_ptr = out.as_mut_ptr() as usize;

    // Particiona paineis de 4 colunas de saida dinamicamente: P-cores consomem mais paineis que E-cores.
    let panels_n = n.div_ceil(4);
    let chunk_p = (panels_n / (pool.num_threads() * 4)).clamp(1, 8);
    pool.parallel_chunks(panels_n, chunk_p, |p0, p1| {
        let c0 = p0 * 4;
        let c1 = (p1 * 4).min(n);
        // SAFETY: cada bloco [c0..c1) escreve em colunas disjuntas de `out`.
        unsafe {
            let xs = std::slice::from_raw_parts(x_ptr as *const f32, m * k);
            let ws = std::slice::from_raw_parts(w_ptr as *const f32, n * k);
            let bs = (b_ptr != 0).then(|| std::slice::from_raw_parts(b_ptr as *const f32, n));
            let os = std::slice::from_raw_parts_mut(o_ptr as *mut f32, m * n);
            gemm_f32_tile(
                xs,
                ws,
                bs,
                (k, n),
                os,
                Tile {
                    r0: 0,
                    r1: m,
                    c0,
                    c1,
                },
            );
        }
    });
}

fn gemm_f32_tile(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (k, n): (usize, usize),
    out: &mut [f32],
    tile: Tile,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON obrigatorio em aarch64.
        unsafe { gemm_f32_neon(x, w, bias, (k, n), out, tile) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma checados em runtime.
            unsafe { gemm_f32_avx2(x, w, bias, (k, n), out, tile) };
            return;
        }
    }
    #[allow(unreachable_code)]
    gemm_f32_scalar(x, w, bias, (k, n), out, tile);
}

#[allow(dead_code)]
fn gemm_f32_scalar(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (k, n): (usize, usize),
    out: &mut [f32],
    tile: Tile,
) {
    for r in tile.r0..tile.r1 {
        let xr = &x[r * k..(r + 1) * k];
        for j in tile.c0..tile.c1 {
            out[r * n + j] =
                dot_f32_scalar(xr, &w[j * k..(j + 1) * k]) + bias.map_or(0.0, |b| b[j]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gemm_f32_neon(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (k, n): (usize, usize),
    out: &mut [f32],
    tile: Tile,
) {
    use std::arch::aarch64::*;
    let Tile { r0, r1, c0, c1 } = tile;
    let (xp, wp, op) = (x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
    let k4 = k & !3;

    let mut j = c0;
    while j + 4 <= c1 {
        let wr = [
            wp.add(j * k),
            wp.add((j + 1) * k),
            wp.add((j + 2) * k),
            wp.add((j + 3) * k),
        ];
        let bv = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        let mut r = r0;
        while r + 4 <= r1 {
            let xr = [
                xp.add(r * k),
                xp.add((r + 1) * k),
                xp.add((r + 2) * k),
                xp.add((r + 3) * k),
            ];
            let mut a = [[vdupq_n_f32(0.0); 4]; 4];
            let mut c = 0;
            while c < k4 {
                let x0 = vld1q_f32(xr[0].add(c));
                let x1 = vld1q_f32(xr[1].add(c));
                let x2 = vld1q_f32(xr[2].add(c));
                let x3 = vld1q_f32(xr[3].add(c));

                let w0 = vld1q_f32(wr[0].add(c));
                a[0][0] = vfmaq_f32(a[0][0], x0, w0);
                a[1][0] = vfmaq_f32(a[1][0], x1, w0);
                a[2][0] = vfmaq_f32(a[2][0], x2, w0);
                a[3][0] = vfmaq_f32(a[3][0], x3, w0);

                let w1 = vld1q_f32(wr[1].add(c));
                a[0][1] = vfmaq_f32(a[0][1], x0, w1);
                a[1][1] = vfmaq_f32(a[1][1], x1, w1);
                a[2][1] = vfmaq_f32(a[2][1], x2, w1);
                a[3][1] = vfmaq_f32(a[3][1], x3, w1);

                let w2 = vld1q_f32(wr[2].add(c));
                a[0][2] = vfmaq_f32(a[0][2], x0, w2);
                a[1][2] = vfmaq_f32(a[1][2], x1, w2);
                a[2][2] = vfmaq_f32(a[2][2], x2, w2);
                a[3][2] = vfmaq_f32(a[3][2], x3, w2);

                let w3 = vld1q_f32(wr[3].add(c));
                a[0][3] = vfmaq_f32(a[0][3], x0, w3);
                a[1][3] = vfmaq_f32(a[1][3], x1, w3);
                a[2][3] = vfmaq_f32(a[2][3], x2, w3);
                a[3][3] = vfmaq_f32(a[3][3], x3, w3);
                c += 4;
            }
            for ri in 0..4 {
                let sum = vaddq_f32(
                    vpaddq_f32(
                        vpaddq_f32(a[ri][0], a[ri][1]),
                        vpaddq_f32(a[ri][2], a[ri][3]),
                    ),
                    bv,
                );
                let dst = op.add((r + ri) * n + j);
                vst1q_f32(dst, sum);
                if k4 < k {
                    for (ci, &wptr) in wr.iter().enumerate() {
                        let mut tail = 0.0f32;
                        for t in k4..k {
                            tail += *xr[ri].add(t) * *wptr.add(t);
                        }
                        *dst.add(ci) += tail;
                    }
                }
            }
            r += 4;
        }
        while r < r1 {
            let xr = xp.add(r * k);
            let (mut a0, mut a1, mut a2, mut a3) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            let mut c = 0;
            while c < k4 {
                let xv = vld1q_f32(xr.add(c));
                a0 = vfmaq_f32(a0, xv, vld1q_f32(wr[0].add(c)));
                a1 = vfmaq_f32(a1, xv, vld1q_f32(wr[1].add(c)));
                a2 = vfmaq_f32(a2, xv, vld1q_f32(wr[2].add(c)));
                a3 = vfmaq_f32(a3, xv, vld1q_f32(wr[3].add(c)));
                c += 4;
            }
            let sum = vaddq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), bv);
            let dst = op.add(r * n + j);
            vst1q_f32(dst, sum);
            if k4 < k {
                for (ci, &wptr) in wr.iter().enumerate() {
                    let mut tail = 0.0f32;
                    for t in k4..k {
                        tail += *xr.add(t) * *wptr.add(t);
                    }
                    *dst.add(ci) += tail;
                }
            }
            r += 1;
        }
        j += 4;
    }
    while j < c1 {
        let b = bias.map_or(0.0, |b| b[j]);
        let wj = &w[j * k..(j + 1) * k];
        for r in r0..r1 {
            *op.add(r * n + j) = dot_f32_neon(&x[r * k..(r + 1) * k], wj) + b;
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_f32_avx2(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    (k, n): (usize, usize),
    out: &mut [f32],
    tile: Tile,
) {
    use std::arch::x86_64::*;
    let Tile { r0, r1, c0, c1 } = tile;
    let hsum = |v: __m256| -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s4 = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, sh);
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)))
    };
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    let k8 = k & !7;

    let mut j = c0;
    while j + 4 <= c1 {
        let wr = [
            wp.add(j * k),
            wp.add((j + 1) * k),
            wp.add((j + 2) * k),
            wp.add((j + 3) * k),
        ];
        let mut r = r0;
        while r + 4 <= r1 {
            let xr = [
                xp.add(r * k),
                xp.add((r + 1) * k),
                xp.add((r + 2) * k),
                xp.add((r + 3) * k),
            ];
            let mut a = [[_mm256_setzero_ps(); 4]; 4];
            let mut c = 0;
            while c < k8 {
                let x0 = _mm256_loadu_ps(xr[0].add(c));
                let x1 = _mm256_loadu_ps(xr[1].add(c));
                let x2 = _mm256_loadu_ps(xr[2].add(c));
                let x3 = _mm256_loadu_ps(xr[3].add(c));
                for ci in 0..4 {
                    let wv = _mm256_loadu_ps(wr[ci].add(c));
                    a[0][ci] = _mm256_fmadd_ps(x0, wv, a[0][ci]);
                    a[1][ci] = _mm256_fmadd_ps(x1, wv, a[1][ci]);
                    a[2][ci] = _mm256_fmadd_ps(x2, wv, a[2][ci]);
                    a[3][ci] = _mm256_fmadd_ps(x3, wv, a[3][ci]);
                }
                c += 8;
            }
            for ri in 0..4 {
                for ci in 0..4 {
                    let mut s = hsum(a[ri][ci]) + bias.map_or(0.0, |b| b[j + ci]);
                    for t in k8..k {
                        s += *xr[ri].add(t) * *wr[ci].add(t);
                    }
                    out[(r + ri) * n + j + ci] = s;
                }
            }
            r += 4;
        }
        while r < r1 {
            for ci in 0..4 {
                out[r * n + j + ci] =
                    dot_f32_avx2(&x[r * k..(r + 1) * k], &w[(j + ci) * k..(j + ci + 1) * k])
                        + bias.map_or(0.0, |b| b[j + ci]);
            }
            r += 1;
        }
        j += 4;
    }
    while j < c1 {
        for r in r0..r1 {
            out[r * n + j] = dot_f32_avx2(&x[r * k..(r + 1) * k], &w[j * k..(j + 1) * k])
                + bias.map_or(0.0, |b| b[j]);
        }
        j += 1;
    }
}

pub fn linear_f16(
    x: &[f32],
    w: &F16Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    let (n, k) = (w.rows, w.cols);
    let m = x.len() / k;
    debug_assert_eq!(m * n, out.len());
    if m == 0 || n == 0 {
        return;
    }
    let x_ptr = x.as_ptr() as usize;
    let b_ptr = bias.map_or(0usize, |b| b.as_ptr() as usize);
    let o_ptr = out.as_mut_ptr() as usize;
    let panels_n = n.div_ceil(4);
    let chunk_p = (panels_n / (pool.num_threads() * 4)).clamp(1, 8);

    pool.parallel_chunks(panels_n, chunk_p, |p0, p1| {
        let c0 = p0 * 4;
        let c1 = (p1 * 4).min(n);
        let mut wtile = vec![0f32; 4 * k];
        // SAFETY: colunas [c0..c1) disjuntas por bloco.
        let xs = unsafe { std::slice::from_raw_parts(x_ptr as *const f32, m * k) };
        let bs =
            (b_ptr != 0).then(|| unsafe { std::slice::from_raw_parts(b_ptr as *const f32, n) });
        let os = unsafe { std::slice::from_raw_parts_mut(o_ptr as *mut f32, m * n) };

        let mut j = c0;
        while j < c1 {
            let take = (c1 - j).min(4);
            for t in 0..take {
                w.dequantize_row(j + t, &mut wtile[t * k..(t + 1) * k]);
            }
            let b_sub = bs.map(|b| &b[j..j + take]);
            for r in 0..m {
                let xr = &xs[r * k..(r + 1) * k];
                for t in 0..take {
                    os[r * n + j + t] =
                        dot_f32(xr, &wtile[t * k..(t + 1) * k]) + b_sub.map_or(0.0, |b| b[t]);
                }
            }
            j += take;
        }
    });
}

// ============================================================================
// GEMM Q8_0: ARM64 `smmla` (i8mm) 4x8 / `sdot` empacotado / AVX2 4x4 empacotado / escalar
// ============================================================================

/// `out[m, n] = act_q8[m, k] * w_q8[n, k]^T` (+ `bias[n]` se houver) com work-stealing dinamico.
pub fn linear_q8(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    linear_q8_cols(act, w, bias, w.rows, out, pool);
}

/// Computa apenas as primeiras `n_out` colunas de saida (`n_out <= w.rows`, para corte MRL sem copia),
/// escrevendo em `out[r * w.rows .. r * w.rows + n_out]`.
pub fn linear_q8_cols(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    n_out: usize,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    let (m, n, k) = (act.rows, w.rows, w.cols);
    debug_assert_eq!(act.cols, k);
    debug_assert_eq!(m * n, out.len());
    debug_assert!(n_out <= n);
    debug_assert!(n_out == n || n_out.is_multiple_of(4));
    if m == 0 || n_out == 0 {
        return;
    }

    let min_ops = if m == 1 { 262_144 } else { 65_536 };
    if m * n_out * k < min_ops || pool.num_threads() == 1 {
        gemm_q8_panels(act, w, bias, out, 0, n_out);
        return;
    }

    let b_ptr = bias.map_or(0usize, |b| b.as_ptr() as usize);
    let o_ptr = out.as_mut_ptr() as usize;
    let panels_n = n_out.div_ceil(4);
    let chunk_p = if m == 1 {
        // Multiplo de 4 paineis (16 colunas) para saturar o loop 4x4 do GEMV m=1
        let raw = (panels_n / (pool.num_threads() * 2)).clamp(4, 16);
        if panels_n >= 8 {
            (raw & !3).max(4)
        } else {
            raw
        }
    } else {
        let raw = (panels_n / (pool.num_threads() * 4)).clamp(2, 8);
        // Garante chunk par quando possivel para habilitar pares de paineis (4x8) no kernel i8mm
        if panels_n >= 4 && raw > 1 {
            raw & !1
        } else {
            raw
        }
    };

    pool.parallel_chunks(panels_n, chunk_p, |p0, p1| {
        let c0 = p0 * 4;
        let c1 = (p1 * 4).min(n_out);
        // SAFETY: colunas [c0..c1) sao disjuntas por bloco atomico.
        unsafe {
            let bs = (b_ptr != 0).then(|| std::slice::from_raw_parts(b_ptr as *const f32, n));
            let os = std::slice::from_raw_parts_mut(o_ptr as *mut f32, m * n);
            gemm_q8_panels(act, w, bs, os, c0, c1);
        }
    });
}

fn gemm_q8_panels(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    if let Some(rs) = w.row_scales.as_deref() {
        #[cfg(target_arch = "aarch64")]
        {
            if w.layout == Q8Layout::Packed4I8mm {
                if act.rows == 1 && std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: neon e dotprod verificados em runtime e layout Packed4I8mm validado.
                    unsafe { gemv_q8_neon_i8mm_per_row(act, w, rs, bias, out, c0, c1) };
                    return;
                }
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    // SAFETY: neon e i8mm verificados em runtime e layout Packed4I8mm validado.
                    unsafe { gemm_q8_neon_i8mm_per_row(act, w, rs, bias, out, c0, c1) };
                    return;
                }
            }
            if w.layout == Q8Layout::Packed4 && std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: neon e dotprod verificados em runtime.
                unsafe { gemm_q8_neon_packed4_dotprod_per_row(act, w, rs, bias, out, c0, c1) };
                return;
            }
            if w.layout == Q8Layout::RowMajor && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                // SAFETY: neon e dotprod verificados em runtime.
                unsafe { gemm_q8_neon_rowmajor_dotprod_per_row(act, w, rs, bias, out, c0, c1) };
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if w.layout == Q8Layout::Packed4
                && !w.neg_block_sums.is_empty()
                && crate::weights::use_avx512_vnni()
            {
                // SAFETY: avx512f/bw/vl/vnni/avx2/fma verificados em runtime e neg_block_sums populado.
                unsafe { gemm_q8_avx512_vnni_packed4_per_row(act, w, rs, bias, out, c0, c1) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: avx2 e fma verificados em runtime.
                match w.layout {
                    Q8Layout::Packed4 => {
                        unsafe { gemm_q8_avx2_packed4_per_row(act, w, rs, bias, out, c0, c1) };
                        return;
                    }
                    Q8Layout::RowMajor => {
                        unsafe { gemm_q8_avx2_rowmajor_per_row(act, w, rs, bias, out, c0, c1) };
                        return;
                    }
                    Q8Layout::Packed4I8mm => {}
                }
            }
        }
        gemm_q8_scalar(act, w, bias, out, c0, c1);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if w.layout == Q8Layout::Packed4I8mm && std::arch::is_aarch64_feature_detected!("i8mm") {
            // SAFETY: neon e i8mm verificados em runtime e layout Packed4I8mm validado.
            unsafe { gemm_q8_neon_i8mm(act, w, bias, out, c0, c1) };
            return;
        }
        if w.layout == Q8Layout::Packed4 && std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: neon e dotprod verificados em runtime.
            unsafe { gemm_q8_neon_packed4_dotprod(act, w, bias, out, c0, c1) };
            return;
        }
        if w.layout == Q8Layout::RowMajor && std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: neon e dotprod verificados em runtime.
            unsafe { gemm_q8_neon_rowmajor_dotprod(act, w, bias, out, c0, c1) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if w.layout == Q8Layout::Packed4
            && !w.neg_block_sums.is_empty()
            && crate::weights::use_avx512_vnni()
        {
            // SAFETY: avx512f/bw/vl/vnni/avx2/fma verificados em runtime e neg_block_sums populado.
            unsafe { gemm_q8_avx512_vnni_packed4(act, w, bias, out, c0, c1) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            match w.layout {
                Q8Layout::Packed4 => {
                    unsafe { gemm_q8_avx2_packed4(act, w, bias, out, c0, c1) };
                    return;
                }
                Q8Layout::RowMajor => {
                    unsafe { gemm_q8_avx2_rowmajor(act, w, bias, out, c0, c1) };
                    return;
                }
                // Packed4I8mm e layout ARM; no x86 cai no scalar.
                Q8Layout::Packed4I8mm => {}
            }
        }
    }
    gemm_q8_scalar(act, w, bias, out, c0, c1);
}

fn gemm_q8_scalar(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let row_scales = w.row_scales.as_deref();
    match w.layout {
        Q8Layout::RowMajor => {
            for r in 0..m {
                let xs = &act.scales[r * bpr..(r + 1) * bpr];
                let xq = &act.quants[r * k..(r + 1) * k];
                for j in c0..c1 {
                    let wq = &w.quants[j * k..(j + 1) * k];
                    let bj = bias.map_or(0.0, |b| b[j]);
                    if let Some(rs) = row_scales {
                        let mut acc = 0.0f32;
                        for b in 0..bpr {
                            let off = b * Q8_BLOCK;
                            let mut isum = 0i32;
                            for i in 0..Q8_BLOCK {
                                isum += i32::from(xq[off + i]) * i32::from(wq[off + i]);
                            }
                            acc = (isum as f32).mul_add(xs[b], acc);
                        }
                        out[r * n + j] = acc.mul_add(rs[j], bj);
                    } else {
                        let ws = &w.scales[j * bpr..(j + 1) * bpr];
                        let mut sum = bj;
                        for b in 0..bpr {
                            let off = b * Q8_BLOCK;
                            let mut isum = 0i32;
                            for i in 0..Q8_BLOCK {
                                isum += i32::from(xq[off + i]) * i32::from(wq[off + i]);
                            }
                            sum = (isum as f32).mul_add(xs[b] * f16_to_f32(ws[b]), sum);
                        }
                        out[r * n + j] = sum;
                    }
                }
            }
        }
        Q8Layout::Packed4 | Q8Layout::Packed4I8mm => {
            let mut wrow = vec![0i8; k];
            for j in c0..c1 {
                let (p, ri) = (j / 4, j % 4);
                let ps = p * bpr * 4;
                let pq = p * k * 4;
                let bj = bias.map_or(0.0, |b| b[j]);
                for b in 0..bpr {
                    if w.layout == Q8Layout::Packed4 {
                        let off = pq + b * 128 + ri * 32;
                        wrow[b * 32..(b + 1) * 32].copy_from_slice(&w.quants[off..off + 32]);
                    } else {
                        let pair_off = (ri / 2) * 16 + (ri % 2) * 8;
                        for s in 0..4 {
                            let off = pq + b * 128 + s * 32 + pair_off;
                            wrow[b * 32 + s * 8..b * 32 + s * 8 + 8]
                                .copy_from_slice(&w.quants[off..off + 8]);
                        }
                    }
                }
                for r in 0..m {
                    let xs = &act.scales[r * bpr..(r + 1) * bpr];
                    let xq = &act.quants[r * k..(r + 1) * k];
                    if let Some(rs) = row_scales {
                        let mut acc = 0.0f32;
                        for b in 0..bpr {
                            let off = b * Q8_BLOCK;
                            let mut isum = 0i32;
                            for i in 0..Q8_BLOCK {
                                isum += i32::from(xq[off + i]) * i32::from(wrow[off + i]);
                            }
                            acc = (isum as f32).mul_add(xs[b], acc);
                        }
                        out[r * n + j] = acc.mul_add(rs[j], bj);
                    } else {
                        let mut sum = bj;
                        for b in 0..bpr {
                            let off = b * Q8_BLOCK;
                            let mut isum = 0i32;
                            for i in 0..Q8_BLOCK {
                                isum += i32::from(xq[off + i]) * i32::from(wrow[off + i]);
                            }
                            sum = (isum as f32)
                                .mul_add(xs[b] * f16_to_f32(w.scales[ps + b * 4 + ri]), sum);
                        }
                        out[r * n + j] = sum;
                    }
                }
            }
        }
    }
}

/// Instrucao ARMv8.6-A `smmla` (2x8 * 8x2 -> 2x2 i32 = 32 MACs INT8 por instrucao, zero vpaddq).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn smmla(
    mut c: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!(
        "smmla {c:v}.4s, {a:v}.16b, {b:v}.16b",
        c = inout(vreg) c,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    c
}

/// Microkernel ARM64 `i8mm` (`smmla`) 4x8 e 4x4 sobre `Packed4I8mm`:
/// leitura 100% sequencial de `w` e `act.quants_i8mm`, 0 reducoes horizontais `vpaddq_s32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn gemm_q8_neon_i8mm(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(c0.is_multiple_of(4) && c1.is_multiple_of(4));
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let xip = act.quants_i8mm.as_ptr();
    let xsp = act.scales.as_ptr();
    let wqp = w.quants.as_ptr();
    let wsp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let zero_i32 = vdupq_n_s32(0);

    // Pre-converte escalas FP16 -> pares [d0, d1, d0, d1] e [d2, d3, d2, d3] uma vez por painel
    let mut dw_stack = [vdupq_n_f32(0.0); 384]; // suporta ate 4 paineis * 96 blocos (K=3072)
    let mut dw_heap = if bpr * 4 > 384 {
        vec![vdupq_n_f32(0.0); bpr * 4]
    } else {
        Vec::new()
    };

    let mut j = c0;
    // Caminho rapido 4x8: processa 2 paineis consecutivos (8 colunas de saida) por vez
    while j + 8 <= c1 {
        let p0 = j / 4;
        let p1 = p0 + 1;
        let wp0 = wqp.add(p0 * k * 4);
        let wp1 = wqp.add(p1 * k * 4);
        let ws0 = wsp.add(p0 * bpr * 4);
        let ws1 = wsp.add(p1 * bpr * 4);

        let dws: &mut [float32x4_t] = if bpr * 4 <= 384 {
            &mut dw_stack[..bpr * 4]
        } else {
            &mut dw_heap[..bpr * 4]
        };
        for b in 0..bpr {
            let (a0, a1, a2, a3) = (
                f16_to_f32(*ws0.add(b * 4)),
                f16_to_f32(*ws0.add(b * 4 + 1)),
                f16_to_f32(*ws0.add(b * 4 + 2)),
                f16_to_f32(*ws0.add(b * 4 + 3)),
            );
            let (b0, b1, b2, b3) = (
                f16_to_f32(*ws1.add(b * 4)),
                f16_to_f32(*ws1.add(b * 4 + 1)),
                f16_to_f32(*ws1.add(b * 4 + 2)),
                f16_to_f32(*ws1.add(b * 4 + 3)),
            );
            dws[b * 4] = vld1q_f32([a0, a1, a0, a1].as_ptr());
            dws[b * 4 + 1] = vld1q_f32([a2, a3, a2, a3].as_ptr());
            dws[b * 4 + 2] = vld1q_f32([b0, b1, b0, b1].as_ptr());
            dws[b * 4 + 3] = vld1q_f32([b2, b3, b2, b3].as_ptr());
        }
        let (bv0, bv1) = match bias {
            Some(b) => (
                vld1q_f32(b.as_ptr().add(j)),
                vld1q_f32(b.as_ptr().add(j + 4)),
            ),
            None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
        };

        let mut r = 0;
        while r + 4 <= m {
            let pair0 = r / 2;
            let xp0 = xip.add(pair0 * 2 * k);
            let xp1 = xip.add((pair0 + 1) * 2 * k);
            let xs0 = xsp.add(r * bpr);
            let xs1 = xsp.add((r + 1) * bpr);
            let xs2 = xsp.add((r + 2) * bpr);
            let xs3 = xsp.add((r + 3) * bpr);

            let (mut f00, mut f01, mut f02, mut f03) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            let (mut f10, mut f11, mut f12, mut f13) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );

            for b in 0..bpr {
                let (mut c00, mut c01, mut c02, mut c03) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let (mut c10, mut c11, mut c12, mut c13) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let xb = b * 64;
                let wb = b * 128;

                // 4 fatias de 8 bytes (32 elementos do bloco Q8_0)
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let a1 = vld1q_s8(xp1.add(xb + s * 16));
                    let woff = wb + s * 32;
                    let w0 = vld1q_s8(wp0.add(woff));
                    let w1 = vld1q_s8(wp0.add(woff + 16));
                    let w2 = vld1q_s8(wp1.add(woff));
                    let w3 = vld1q_s8(wp1.add(woff + 16));

                    c00 = smmla(c00, a0, w0);
                    c01 = smmla(c01, a0, w1);
                    c02 = smmla(c02, a0, w2);
                    c03 = smmla(c03, a0, w3);
                    c10 = smmla(c10, a1, w0);
                    c11 = smmla(c11, a1, w1);
                    c12 = smmla(c12, a1, w2);
                    c13 = smmla(c13, a1, w3);
                }

                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                let dx23 = vcombine_f32(vdup_n_f32(*xs2.add(b)), vdup_n_f32(*xs3.add(b)));
                let dw0 = dws[b * 4];
                let dw1 = dws[b * 4 + 1];
                let dw2 = dws[b * 4 + 2];
                let dw3 = dws[b * 4 + 3];

                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), vmulq_f32(dw0, dx01));
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(dw1, dx01));
                f02 = vfmaq_f32(f02, vcvtq_f32_s32(c02), vmulq_f32(dw2, dx01));
                f03 = vfmaq_f32(f03, vcvtq_f32_s32(c03), vmulq_f32(dw3, dx01));
                f10 = vfmaq_f32(f10, vcvtq_f32_s32(c10), vmulq_f32(dw0, dx23));
                f11 = vfmaq_f32(f11, vcvtq_f32_s32(c11), vmulq_f32(dw1, dx23));
                f12 = vfmaq_f32(f12, vcvtq_f32_s32(c12), vmulq_f32(dw2, dx23));
                f13 = vfmaq_f32(f13, vcvtq_f32_s32(c13), vmulq_f32(dw3, dx23));
            }

            // Desempacota 2x2 -> linhas contiguas de 8 floats
            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add(r * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f02), vget_low_f32(f03)), bv1),
            );
            vst1q_f32(
                op.add((r + 1) * n + j),
                vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add((r + 1) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_high_f32(f02), vget_high_f32(f03)), bv1),
            );
            vst1q_f32(
                op.add((r + 2) * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f10), vget_low_f32(f11)), bv0),
            );
            vst1q_f32(
                op.add((r + 2) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f12), vget_low_f32(f13)), bv1),
            );
            vst1q_f32(
                op.add((r + 3) * n + j),
                vaddq_f32(vcombine_f32(vget_high_f32(f10), vget_high_f32(f11)), bv0),
            );
            vst1q_f32(
                op.add((r + 3) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_high_f32(f12), vget_high_f32(f13)), bv1),
            );
            r += 4;
        }

        // Restante de linhas (1..3): processa 2 linhas por vez (2x8)
        while r < m {
            let pair = r / 2;
            let has_r1 = r + 1 < m;
            let xp0 = xip.add(pair * 2 * k);
            let xs0 = xsp.add(r * bpr);
            let xs1 = if has_r1 { xsp.add((r + 1) * bpr) } else { xs0 };

            let (mut f00, mut f01, mut f02, mut f03) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            for b in 0..bpr {
                let (mut c00, mut c01, mut c02, mut c03) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let (xb, wb) = (b * 64, b * 128);
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let woff = wb + s * 32;
                    c00 = smmla(c00, a0, vld1q_s8(wp0.add(woff)));
                    c01 = smmla(c01, a0, vld1q_s8(wp0.add(woff + 16)));
                    c02 = smmla(c02, a0, vld1q_s8(wp1.add(woff)));
                    c03 = smmla(c03, a0, vld1q_s8(wp1.add(woff + 16)));
                }
                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), vmulq_f32(dws[b * 4], dx01));
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(dws[b * 4 + 1], dx01));
                f02 = vfmaq_f32(f02, vcvtq_f32_s32(c02), vmulq_f32(dws[b * 4 + 2], dx01));
                f03 = vfmaq_f32(f03, vcvtq_f32_s32(c03), vmulq_f32(dws[b * 4 + 3], dx01));
            }
            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add(r * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f02), vget_low_f32(f03)), bv1),
            );
            if has_r1 {
                vst1q_f32(
                    op.add((r + 1) * n + j),
                    vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
                );
                vst1q_f32(
                    op.add((r + 1) * n + j + 4),
                    vaddq_f32(vcombine_f32(vget_high_f32(f02), vget_high_f32(f03)), bv1),
                );
            }
            r += 2;
        }
        j += 8;
    }

    // Painel impar restante (4 colunas): 4x4 / 2x4
    while j + 4 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * k * 4);
        let ws0 = wsp.add(p0 * bpr * 4);
        let dws: &mut [float32x4_t] = if bpr * 2 <= 384 {
            &mut dw_stack[..bpr * 2]
        } else {
            &mut dw_heap[..bpr * 2]
        };
        for b in 0..bpr {
            let (a0, a1, a2, a3) = (
                f16_to_f32(*ws0.add(b * 4)),
                f16_to_f32(*ws0.add(b * 4 + 1)),
                f16_to_f32(*ws0.add(b * 4 + 2)),
                f16_to_f32(*ws0.add(b * 4 + 3)),
            );
            dws[b * 2] = vld1q_f32([a0, a1, a0, a1].as_ptr());
            dws[b * 2 + 1] = vld1q_f32([a2, a3, a2, a3].as_ptr());
        }
        let bv0 = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        let mut r = 0;
        while r < m {
            let pair = r / 2;
            let has_r1 = r + 1 < m;
            let xp0 = xip.add(pair * 2 * k);
            let xs0 = xsp.add(r * bpr);
            let xs1 = if has_r1 { xsp.add((r + 1) * bpr) } else { xs0 };
            let (mut f00, mut f01) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for b in 0..bpr {
                let (mut c00, mut c01) = (zero_i32, zero_i32);
                let (xb, wb) = (b * 64, b * 128);
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let woff = wb + s * 32;
                    c00 = smmla(c00, a0, vld1q_s8(wp0.add(woff)));
                    c01 = smmla(c01, a0, vld1q_s8(wp0.add(woff + 16)));
                }
                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), vmulq_f32(dws[b * 2], dx01));
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(dws[b * 2 + 1], dx01));
            }
            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            if has_r1 {
                vst1q_f32(
                    op.add((r + 1) * n + j),
                    vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
                );
            }
            r += 2;
        }
        j += 4;
    }
}

/// Microkernel ARM64 `sdot` 4x4 sobre `Packed4` (Apple M1, Graviton2/3, Cortex-A76/A78).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_neon_packed4_dotprod(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, wsp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        w.scales.as_ptr(),
        out.as_mut_ptr(),
    );
    let zero_i32 = vdupq_n_s32(0);
    let mut dw_stack = [vdupq_n_f32(0.0); 64];
    let mut dw_heap = if bpr > 64 {
        vec![vdupq_n_f32(0.0); bpr]
    } else {
        Vec::new()
    };

    let mut j = c0;
    while j + 4 <= c1 {
        let p = j / 4;
        let wp = wqp.add(p * k * 4);
        let ws = wsp.add(p * bpr * 4);
        let dws: &mut [float32x4_t] = if bpr <= 64 {
            &mut dw_stack[..bpr]
        } else {
            &mut dw_heap[..bpr]
        };
        for (b, slot) in dws.iter_mut().enumerate() {
            let arr = [
                f16_to_f32(*ws.add(b * 4)),
                f16_to_f32(*ws.add(b * 4 + 1)),
                f16_to_f32(*ws.add(b * 4 + 2)),
                f16_to_f32(*ws.add(b * 4 + 3)),
            ];
            *slot = vld1q_f32(arr.as_ptr());
        }
        let bv = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        let mut r = 0;
        while r + 4 <= m {
            let xr_q = [
                xqp.add(r * k),
                xqp.add((r + 1) * k),
                xqp.add((r + 2) * k),
                xqp.add((r + 3) * k),
            ];
            let xr_s = [
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            ];
            let mut acc = [bv; 4];
            for (b, &dw) in dws.iter().enumerate() {
                let (off, woff) = (b * 32, b * 128);
                let w0l = vld1q_s8(wp.add(woff));
                let w0h = vld1q_s8(wp.add(woff + 16));
                let w1l = vld1q_s8(wp.add(woff + 32));
                let w1h = vld1q_s8(wp.add(woff + 48));
                let w2l = vld1q_s8(wp.add(woff + 64));
                let w2h = vld1q_s8(wp.add(woff + 80));
                let w3l = vld1q_s8(wp.add(woff + 96));
                let w3h = vld1q_s8(wp.add(woff + 112));
                for ri in 0..4 {
                    let xl = vld1q_s8(xr_q[ri].add(off));
                    let xh = vld1q_s8(xr_q[ri].add(off + 16));
                    let d0 = vdotq_s32(vdotq_s32(zero_i32, xl, w0l), xh, w0h);
                    let d1 = vdotq_s32(vdotq_s32(zero_i32, xl, w1l), xh, w1h);
                    let d2 = vdotq_s32(vdotq_s32(zero_i32, xl, w2l), xh, w2h);
                    let d3 = vdotq_s32(vdotq_s32(zero_i32, xl, w3l), xh, w3h);
                    let sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc[ri] = vfmaq_f32(
                        acc[ri],
                        vcvtq_f32_s32(sums),
                        vmulq_n_f32(dw, *xr_s[ri].add(b)),
                    );
                }
            }
            for (ri, &a) in acc.iter().enumerate() {
                vst1q_f32(op.add((r + ri) * n + j), a);
            }
            r += 4;
        }
        while r < m {
            let (xq, xs) = (xqp.add(r * k), xsp.add(r * bpr));
            let mut acc = bv;
            for (b, &dw) in dws.iter().enumerate() {
                let (off, woff) = (b * 32, b * 128);
                let xl = vld1q_s8(xq.add(off));
                let xh = vld1q_s8(xq.add(off + 16));
                let d0 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff))),
                    xh,
                    vld1q_s8(wp.add(woff + 16)),
                );
                let d1 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 32))),
                    xh,
                    vld1q_s8(wp.add(woff + 48)),
                );
                let d2 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 64))),
                    xh,
                    vld1q_s8(wp.add(woff + 80)),
                );
                let d3 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 96))),
                    xh,
                    vld1q_s8(wp.add(woff + 112)),
                );
                let sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(dw, *xs.add(b)));
            }
            vst1q_f32(op.add(r * n + j), acc);
            r += 1;
        }
        j += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_neon_rowmajor_dotprod(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let zero_i32 = vdupq_n_s32(0);
    for j in c0..c1 {
        let wq = w.quants.as_ptr().add(j * k);
        let ws = w.scales.as_ptr().add(j * bpr);
        let bj = bias.map_or(0.0, |b| b[j]);
        for r in 0..m {
            let xq = act.quants.as_ptr().add(r * k);
            let xs = act.scales.as_ptr().add(r * bpr);
            let mut sum = bj;
            for b in 0..bpr {
                let off = b * 32;
                let d = vdotq_s32(
                    vdotq_s32(zero_i32, vld1q_s8(xq.add(off)), vld1q_s8(wq.add(off))),
                    vld1q_s8(xq.add(off + 16)),
                    vld1q_s8(wq.add(off + 16)),
                );
                sum = (vaddvq_s32(d) as f32).mul_add(*xs.add(b) * f16_to_f32(*ws.add(b)), sum);
            }
            out[r * n + j] = sum;
        }
    }
}

/// Microkernel x86_64 AVX2+FMA sobre `Packed4` (Q8_0 por bloco): acumulacao vetorial `__m256`
/// (zero `hsum` no loop K, zero alocacao em heap para `K <= 3072`), GEMV 8 cols para `m == 1` e tile 2x4 para `m >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_avx2_packed4(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, wsp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        w.scales.as_ptr(),
        out.as_mut_ptr(),
    );
    let ones16 = _mm256_set1_epi16(1);
    let panel_stride = k * 4;

    if m == 1 {
        let mut dw8_stack = [[0f32; 8]; 96];
        let mut dw8_heap = if bpr > 96 {
            vec![[0f32; 8]; bpr]
        } else {
            Vec::new()
        };
        let mut j = c0;
        while j + 8 <= c1 {
            let p0 = j / 4;
            let wp0 = wqp.add(p0 * panel_stride);
            let wp1 = wp0.add(panel_stride);
            let ws0 = wsp.add(p0 * bpr * 4);
            let ws1 = ws0.add(bpr * 4);
            let dws: &mut [[f32; 8]] = if bpr <= 96 {
                &mut dw8_stack[..bpr]
            } else {
                &mut dw8_heap[..bpr]
            };
            for (b, slot) in dws.iter_mut().enumerate() {
                *slot = [
                    f16_to_f32(*ws0.add(b * 4)),
                    f16_to_f32(*ws0.add(b * 4 + 1)),
                    f16_to_f32(*ws0.add(b * 4 + 2)),
                    f16_to_f32(*ws0.add(b * 4 + 3)),
                    f16_to_f32(*ws1.add(b * 4)),
                    f16_to_f32(*ws1.add(b * 4 + 1)),
                    f16_to_f32(*ws1.add(b * 4 + 2)),
                    f16_to_f32(*ws1.add(b * 4 + 3)),
                ];
            }
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let (mut a4, mut a5, mut a6, mut a7) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            for (b, dw) in dws.iter().enumerate() {
                let (off, woff) = (b * 32, b * 128);
                let vx = _mm256_loadu_si256(xqp.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let dx = *xsp.add(b);
                macro_rules! step_col {
                    ($wp:expr, $boff:expr, $dwv:expr, $acc:ident) => {
                        let vw = _mm256_loadu_si256($wp.add(woff + $boff) as *const __m256i);
                        let p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $acc = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p32),
                            _mm256_set1_ps(dx * $dwv),
                            $acc,
                        );
                    };
                }
                step_col!(wp0, 0, dw[0], a0);
                step_col!(wp0, 32, dw[1], a1);
                step_col!(wp0, 64, dw[2], a2);
                step_col!(wp0, 96, dw[3], a3);
                step_col!(wp1, 0, dw[4], a4);
                step_col!(wp1, 32, dw[5], a5);
                step_col!(wp1, 64, dw[6], a6);
                step_col!(wp1, 96, dw[7], a7);
            }
            let s0 = hsum4_f32x8(a0, a1, a2, a3);
            let s1 = hsum4_f32x8(a4, a5, a6, a7);
            let (bv0, bv1) = match bias {
                Some(b) => (
                    _mm_loadu_ps(b.as_ptr().add(j)),
                    _mm_loadu_ps(b.as_ptr().add(j + 4)),
                ),
                None => (_mm_setzero_ps(), _mm_setzero_ps()),
            };
            _mm_storeu_ps(op.add(j), _mm_add_ps(s0, bv0));
            _mm_storeu_ps(op.add(j + 4), _mm_add_ps(s1, bv1));
            j += 8;
        }
        while j + 4 <= c1 {
            let p0 = j / 4;
            let wp0 = wqp.add(p0 * panel_stride);
            let ws0 = wsp.add(p0 * bpr * 4);
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx = _mm256_loadu_si256(xqp.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let dx = *xsp.add(b);
                for (ci, acc) in [&mut a0, &mut a1, &mut a2, &mut a3].into_iter().enumerate() {
                    let vw = _mm256_loadu_si256(wp0.add(woff + ci * 32) as *const __m256i);
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                        ones16,
                    );
                    *acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p32),
                        _mm256_set1_ps(dx * f16_to_f32(*ws0.add(b * 4 + ci))),
                        *acc,
                    );
                }
            }
            let s0 = hsum4_f32x8(a0, a1, a2, a3);
            let bv0 = match bias {
                Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
                None => _mm_setzero_ps(),
            };
            _mm_storeu_ps(op.add(j), _mm_add_ps(s0, bv0));
            j += 4;
        }
        return;
    }

    let mut dw_stack = [[0f32; 4]; 96];
    let mut dw_heap = if bpr > 96 {
        vec![[0f32; 4]; bpr]
    } else {
        Vec::new()
    };

    let mut j = c0;
    while j + 4 <= c1 {
        let p = j / 4;
        let wp = wqp.add(p * panel_stride);
        let ws = wsp.add(p * bpr * 4);
        let dws: &mut [[f32; 4]] = if bpr <= 96 {
            &mut dw_stack[..bpr]
        } else {
            &mut dw_heap[..bpr]
        };
        for (b, slot) in dws.iter_mut().enumerate() {
            *slot = [
                f16_to_f32(*ws.add(b * 4)),
                f16_to_f32(*ws.add(b * 4 + 1)),
                f16_to_f32(*ws.add(b * 4 + 2)),
                f16_to_f32(*ws.add(b * 4 + 3)),
            ];
        }
        let bv = match bias {
            Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
            None => _mm_setzero_ps(),
        };

        let mut r = 0;
        while r + 2 <= m {
            let (xq0, xq1) = (xqp.add(r * k), xqp.add((r + 1) * k));
            let (xs0, xs1) = (xsp.add(r * bpr), xsp.add((r + 1) * bpr));
            let (mut a00, mut a01, mut a02, mut a03) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let (mut a10, mut a11, mut a12, mut a13) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );

            for (b, dw) in dws.iter().enumerate() {
                let (off, woff) = (b * 32, b * 128);
                macro_rules! step_row {
                    ($xq:expr, $xs:expr, $c0:ident, $c1:ident, $c2:ident, $c3:ident) => {
                        let vx = _mm256_loadu_si256($xq.add(off) as *const __m256i);
                        let ax = _mm256_sign_epi8(vx, vx);
                        let dx = *$xs.add(b);
                        let mut vw = _mm256_loadu_si256(wp.add(woff) as *const __m256i);
                        let mut p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c0 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p32),
                            _mm256_set1_ps(dx * dw[0]),
                            $c0,
                        );
                        vw = _mm256_loadu_si256(wp.add(woff + 32) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p32),
                            _mm256_set1_ps(dx * dw[1]),
                            $c1,
                        );
                        vw = _mm256_loadu_si256(wp.add(woff + 64) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c2 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p32),
                            _mm256_set1_ps(dx * dw[2]),
                            $c2,
                        );
                        vw = _mm256_loadu_si256(wp.add(woff + 96) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c3 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(p32),
                            _mm256_set1_ps(dx * dw[3]),
                            $c3,
                        );
                    };
                }
                step_row!(xq0, xs0, a00, a01, a02, a03);
                step_row!(xq1, xs1, a10, a11, a12, a13);
            }

            let s0 = hsum4_f32x8(a00, a01, a02, a03);
            let s1 = hsum4_f32x8(a10, a11, a12, a13);
            _mm_storeu_ps(op.add(r * n + j), _mm_add_ps(s0, bv));
            _mm_storeu_ps(op.add((r + 1) * n + j), _mm_add_ps(s1, bv));
            r += 2;
        }
        if r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let (mut a00, mut a01, mut a02, mut a03) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            for (b, dw) in dws.iter().enumerate() {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = _mm256_loadu_si256(xq0.add(off) as *const __m256i);
                let ax0 = _mm256_sign_epi8(vx0, vx0);
                let dx0 = *xs0.add(b);
                for (ci, acc) in [&mut a00, &mut a01, &mut a02, &mut a03]
                    .into_iter()
                    .enumerate()
                {
                    let vw = _mm256_loadu_si256(wp.add(woff + ci * 32) as *const __m256i);
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(vw, vx0)),
                        ones16,
                    );
                    *acc = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p32),
                        _mm256_set1_ps(dx0 * dw[ci]),
                        *acc,
                    );
                }
            }
            let s0 = hsum4_f32x8(a00, a01, a02, a03);
            _mm_storeu_ps(op.add(r * n + j), _mm_add_ps(s0, bv));
        }
        j += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_avx2_rowmajor(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let ones16 = _mm256_set1_epi16(1);
    for r in 0..m {
        let xq = act.quants.as_ptr().add(r * k);
        let xs = &act.scales[r * bpr..(r + 1) * bpr];
        for j in c0..c1 {
            let wq = w.quants.as_ptr().add(j * k);
            let ws = &w.scales[j * bpr..(j + 1) * bpr];
            let bj = bias.map_or(0.0, |b| b[j]);
            let mut acc = _mm256_setzero_ps();
            for b in 0..bpr {
                let off = b * 32;
                let vx = _mm256_loadu_si256(xq.add(off) as *const __m256i);
                let vw = _mm256_loadu_si256(wq.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let sw = _mm256_sign_epi8(vw, vx);
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones16);
                acc = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p32),
                    _mm256_set1_ps(xs[b] * f16_to_f32(ws[b])),
                    acc,
                );
            }
            out[r * n + j] = hsum_f32x8(acc) + bj;
        }
    }
}

/// Carrega bloco de 32 ativacoes `i8`, replica nos dois lanes de 256 bits e desloca `+128` (`u8`) via XOR `0x80`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
#[inline]
unsafe fn load_x_u8_x2(
    ptr: *const i8,
    sign_bit: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let v256 = _mm256_loadu_si256(ptr as *const __m256i);
    _mm512_xor_si512(_mm512_broadcast_i64x4(v256), sign_bit)
}

/// Monta acumulador inicial `i32` de `vpdpbusd` com `[c0, 0..0, c1, 0..0]`
/// onde `c0 = -128*sum(w0)` e `c1 = -128*sum(w1)` ja pre-deslocados.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
#[inline]
unsafe fn make_corr_pair_i32(c0: i32, c1: i32) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let lo = _mm512_zextsi128_si512(_mm_cvtsi32_si128(c0));
    _mm512_inserti32x4(lo, _mm_cvtsi32_si128(c1), 2)
}

/// Monta acumulador inicial `i32` de `vpdpbusd` com `[-128*sum(w0), 0..0, -128*sum(w1), 0..0]`
/// a partir de `-sum(w)` em `i16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
#[inline]
unsafe fn make_corr_pair(c0: i16, c1: i16) -> std::arch::x86_64::__m512i {
    make_corr_pair_i32(i32::from(c0) << 7, i32::from(c1) << 7)
}

/// Constroi vetor FP32 com `d0` nos 8 lanes baixos e `d1` nos 8 lanes altos.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
#[inline]
unsafe fn make_dw_pair(d0: f32, d1: f32) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    _mm512_insertf32x8(_mm512_set1_ps(d0), _mm256_set1_ps(d1), 1)
}

/// Reduz par de acumuladores ZMM (`[c0|c1]` e `[c2|c3]`) para 4 somas contiguas em `__m128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
#[inline]
unsafe fn hsum2_zmm_pair(
    v01: std::arch::x86_64::__m512,
    v23: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    hsum4_f32x8(
        _mm512_castps512_ps256(v01),
        _mm512_extractf32x8_ps(v01, 1),
        _mm512_castps512_ps256(v23),
        _mm512_extractf32x8_ps(v23, 1),
    )
}

/// Microkernel x86_64 AVX-512 VNNI 3x8 / 2x8 / 1x8 sobre `Packed4` (`Q8_0` por bloco):
/// 2 linhas de peso por ZMM (64B contiguos), `vpdpbusd` com acumulador zerado (zero-idiom
/// no renamer, sem `abs/sign` e sem copias de `corr`), correcao `-128*sum(w)*dw` acumulada
/// em 1 FMA 256-bit por linha para todas as 8 colunas e zero register spill nos 32 ZMMs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
unsafe fn gemm_q8_avx512_vnni_packed4(
    act: &ActQ8,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(c0.is_multiple_of(4) && c1.is_multiple_of(4));
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, wsp, nbsp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        w.scales.as_ptr(),
        w.neg_block_sums.as_ptr(),
        out.as_mut_ptr(),
    );
    let sign_bit = _mm512_set1_epi8(-128i8);
    let zero_i32 = _mm512_setzero_si512();
    let panel_stride = k * 4;
    let scale_stride = bpr * 4;

    // Pre-converte escalas FP16 -> 4 ZMMs (`dw_pairs`) e correcao `(-128*sum(w))*dw` (1 `__m256`
    // cobrindo todas as 8 colunas) uma vez por painel de 8 colunas.
    let mut dw_stack = [[_mm512_setzero_ps(); 4]; 96];
    let mut dw_heap = if bpr > 96 {
        vec![[_mm512_setzero_ps(); 4]; bpr]
    } else {
        Vec::new()
    };
    let mut off_stack = [_mm256_setzero_ps(); 96];
    let mut off_heap = if bpr > 96 {
        vec![_mm256_setzero_ps(); bpr]
    } else {
        Vec::new()
    };

    let mut j = c0;
    while j + 8 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let wp1 = wp0.add(panel_stride);
        let ws0 = wsp.add(p0 * scale_stride);
        let ws1 = ws0.add(scale_stride);
        let nbs0 = nbsp.add(p0 * scale_stride);
        let nbs1 = nbs0.add(scale_stride);

        let dws: &mut [[__m512; 4]] = if bpr <= 96 {
            &mut dw_stack[..bpr]
        } else {
            &mut dw_heap[..bpr]
        };
        let offs: &mut [__m256] = if bpr <= 96 {
            &mut off_stack[..bpr]
        } else {
            &mut off_heap[..bpr]
        };
        for b in 0..bpr {
            let bo = b * 4;
            let s = [
                f16_to_f32(*ws0.add(bo)),
                f16_to_f32(*ws0.add(bo + 1)),
                f16_to_f32(*ws0.add(bo + 2)),
                f16_to_f32(*ws0.add(bo + 3)),
                f16_to_f32(*ws1.add(bo)),
                f16_to_f32(*ws1.add(bo + 1)),
                f16_to_f32(*ws1.add(bo + 2)),
                f16_to_f32(*ws1.add(bo + 3)),
            ];
            dws[b] = [
                make_dw_pair(s[0], s[1]),
                make_dw_pair(s[2], s[3]),
                make_dw_pair(s[4], s[5]),
                make_dw_pair(s[6], s[7]),
            ];
            let c_arr = [
                (i32::from(*nbs0.add(bo)) << 7) as f32 * s[0],
                (i32::from(*nbs0.add(bo + 1)) << 7) as f32 * s[1],
                (i32::from(*nbs0.add(bo + 2)) << 7) as f32 * s[2],
                (i32::from(*nbs0.add(bo + 3)) << 7) as f32 * s[3],
                (i32::from(*nbs1.add(bo)) << 7) as f32 * s[4],
                (i32::from(*nbs1.add(bo + 1)) << 7) as f32 * s[5],
                (i32::from(*nbs1.add(bo + 2)) << 7) as f32 * s[6],
                (i32::from(*nbs1.add(bo + 3)) << 7) as f32 * s[7],
            ];
            offs[b] = _mm256_loadu_ps(c_arr.as_ptr());
        }
        let bv8 = match bias {
            Some(b) => _mm256_loadu_ps(b.as_ptr().add(j)),
            None => _mm256_setzero_ps(),
        };

        let mut r = 0;
        while r + 3 <= m {
            let (xq0, xq1, xq2) = (xqp.add(r * k), xqp.add((r + 1) * k), xqp.add((r + 2) * k));
            let (xs0, xs1, xs2) = (
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
            );
            let mut acc = [[_mm512_setzero_ps(); 4]; 3];
            let (mut off0, mut off1, mut off2) = (bv8, bv8, bv8);

            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let vx2 = load_x_u8_x2(xq2.add(off), sign_bit);
                let dx0 = *xs0.add(b);
                let dx1 = *xs1.add(b);
                let dx2 = *xs2.add(b);
                let vdx0 = _mm512_set1_ps(dx0);
                let vdx1 = _mm512_set1_ps(dx1);
                let vdx2 = _mm512_set1_ps(dx2);
                let wob = offs[b];
                off0 = _mm256_fmadd_ps(wob, _mm256_set1_ps(dx0), off0);
                off1 = _mm256_fmadd_ps(wob, _mm256_set1_ps(dx1), off1);
                off2 = _mm256_fmadd_ps(wob, _mm256_set1_ps(dx2), off2);
                let dw = &dws[b];

                macro_rules! step_pair_3r {
                    ($wptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let dwv = dw[$ci];
                        let p0 = _mm512_dpbusd_epi32(zero_i32, vx0, wv);
                        acc[0][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p0),
                            _mm512_mul_ps(dwv, vdx0),
                            acc[0][$ci],
                        );
                        let p1 = _mm512_dpbusd_epi32(zero_i32, vx1, wv);
                        acc[1][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p1),
                            _mm512_mul_ps(dwv, vdx1),
                            acc[1][$ci],
                        );
                        let p2 = _mm512_dpbusd_epi32(zero_i32, vx2, wv);
                        acc[2][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p2),
                            _mm512_mul_ps(dwv, vdx2),
                            acc[2][$ci],
                        );
                    };
                }
                step_pair_3r!(wp0.add(woff), 0);
                step_pair_3r!(wp0.add(woff + 64), 1);
                step_pair_3r!(wp1.add(woff), 2);
                step_pair_3r!(wp1.add(woff + 64), 3);
            }

            for (ri, (row_acc, off_v)) in acc.iter().zip([off0, off1, off2]).enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                let s1 = hsum2_zmm_pair(row_acc[2], row_acc[3]);
                let s8 = _mm256_insertf128_ps(_mm256_castps128_ps256(s0), s1, 1);
                _mm256_storeu_ps(op.add((r + ri) * n + j), _mm256_add_ps(s8, off_v));
            }
            r += 3;
        }
        while r + 2 <= m {
            let (xq0, xq1) = (xqp.add(r * k), xqp.add((r + 1) * k));
            let (xs0, xs1) = (xsp.add(r * bpr), xsp.add((r + 1) * bpr));
            let mut acc = [[_mm512_setzero_ps(); 4]; 2];
            let (mut off0, mut off1) = (bv8, bv8);
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let dx0 = *xs0.add(b);
                let dx1 = *xs1.add(b);
                let vdx0 = _mm512_set1_ps(dx0);
                let vdx1 = _mm512_set1_ps(dx1);
                let wob = offs[b];
                off0 = _mm256_fmadd_ps(wob, _mm256_set1_ps(dx0), off0);
                off1 = _mm256_fmadd_ps(wob, _mm256_set1_ps(dx1), off1);
                let dw = &dws[b];
                macro_rules! step_pair_2r {
                    ($wptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let dwv = dw[$ci];
                        let p0 = _mm512_dpbusd_epi32(zero_i32, vx0, wv);
                        acc[0][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p0),
                            _mm512_mul_ps(dwv, vdx0),
                            acc[0][$ci],
                        );
                        let p1 = _mm512_dpbusd_epi32(zero_i32, vx1, wv);
                        acc[1][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p1),
                            _mm512_mul_ps(dwv, vdx1),
                            acc[1][$ci],
                        );
                    };
                }
                step_pair_2r!(wp0.add(woff), 0);
                step_pair_2r!(wp0.add(woff + 64), 1);
                step_pair_2r!(wp1.add(woff), 2);
                step_pair_2r!(wp1.add(woff + 64), 3);
            }
            for (ri, (row_acc, off_v)) in acc.iter().zip([off0, off1]).enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                let s1 = hsum2_zmm_pair(row_acc[2], row_acc[3]);
                let s8 = _mm256_insertf128_ps(_mm256_castps128_ps256(s0), s1, 1);
                _mm256_storeu_ps(op.add((r + ri) * n + j), _mm256_add_ps(s8, off_v));
            }
            r += 2;
        }
        if r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut off0 = bv8;
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let dx0 = *xs0.add(b);
                let vdx0 = _mm512_set1_ps(dx0);
                off0 = _mm256_fmadd_ps(offs[b], _mm256_set1_ps(dx0), off0);
                let dw = &dws[b];
                macro_rules! step_pair_1r {
                    ($wptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let p0 = _mm512_dpbusd_epi32(zero_i32, vx0, wv);
                        acc[$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(p0),
                            _mm512_mul_ps(dw[$ci], vdx0),
                            acc[$ci],
                        );
                    };
                }
                step_pair_1r!(wp0.add(woff), 0);
                step_pair_1r!(wp0.add(woff + 64), 1);
                step_pair_1r!(wp1.add(woff), 2);
                step_pair_1r!(wp1.add(woff + 64), 3);
            }
            let s0 = hsum2_zmm_pair(acc[0], acc[1]);
            let s1 = hsum2_zmm_pair(acc[2], acc[3]);
            let s8 = _mm256_insertf128_ps(_mm256_castps128_ps256(s0), s1, 1);
            _mm256_storeu_ps(op.add(r * n + j), _mm256_add_ps(s8, off0));
        }
        j += 8;
    }

    // Painel impar restante (4 colunas): 4x4 e 1x4
    while j + 4 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let ws0 = wsp.add(p0 * scale_stride);
        let nbs0 = nbsp.add(p0 * scale_stride);
        let dws: &mut [[__m512; 4]] = if bpr <= 96 {
            &mut dw_stack[..bpr]
        } else {
            &mut dw_heap[..bpr]
        };
        let offs: &mut [__m256] = if bpr <= 96 {
            &mut off_stack[..bpr]
        } else {
            &mut off_heap[..bpr]
        };
        for b in 0..bpr {
            let bo = b * 4;
            let s = [
                f16_to_f32(*ws0.add(bo)),
                f16_to_f32(*ws0.add(bo + 1)),
                f16_to_f32(*ws0.add(bo + 2)),
                f16_to_f32(*ws0.add(bo + 3)),
            ];
            dws[b][0] = make_dw_pair(s[0], s[1]);
            dws[b][1] = make_dw_pair(s[2], s[3]);
            let c_arr = [
                (i32::from(*nbs0.add(bo)) << 7) as f32 * s[0],
                (i32::from(*nbs0.add(bo + 1)) << 7) as f32 * s[1],
                (i32::from(*nbs0.add(bo + 2)) << 7) as f32 * s[2],
                (i32::from(*nbs0.add(bo + 3)) << 7) as f32 * s[3],
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            offs[b] = _mm256_loadu_ps(c_arr.as_ptr());
        }
        let bv0 = match bias {
            Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
            None => _mm_setzero_ps(),
        };
        let mut r = 0;
        while r + 4 <= m {
            let (xq0, xq1, xq2, xq3) = (
                xqp.add(r * k),
                xqp.add((r + 1) * k),
                xqp.add((r + 2) * k),
                xqp.add((r + 3) * k),
            );
            let (xs0, xs1, xs2, xs3) = (
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            );
            let mut acc = [[_mm512_setzero_ps(); 2]; 4];
            let (mut off0, mut off1, mut off2, mut off3) = (bv0, bv0, bv0, bv0);
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let vx2 = load_x_u8_x2(xq2.add(off), sign_bit);
                let vx3 = load_x_u8_x2(xq3.add(off), sign_bit);
                let (dx0, dx1, dx2, dx3) = (*xs0.add(b), *xs1.add(b), *xs2.add(b), *xs3.add(b));
                let vdx0 = _mm512_set1_ps(dx0);
                let vdx1 = _mm512_set1_ps(dx1);
                let vdx2 = _mm512_set1_ps(dx2);
                let vdx3 = _mm512_set1_ps(dx3);
                let wob = _mm256_castps256_ps128(offs[b]);
                off0 = _mm_fmadd_ps(wob, _mm_set1_ps(dx0), off0);
                off1 = _mm_fmadd_ps(wob, _mm_set1_ps(dx1), off1);
                off2 = _mm_fmadd_ps(wob, _mm_set1_ps(dx2), off2);
                off3 = _mm_fmadd_ps(wob, _mm_set1_ps(dx3), off3);
                let dw = &dws[b];
                for (ci, w_off) in [0usize, 64usize].into_iter().enumerate() {
                    let wv = _mm512_loadu_si512(wp0.add(woff + w_off) as *const _);
                    let dwv = dw[ci];
                    acc[0][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx0, wv)),
                        _mm512_mul_ps(dwv, vdx0),
                        acc[0][ci],
                    );
                    acc[1][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx1, wv)),
                        _mm512_mul_ps(dwv, vdx1),
                        acc[1][ci],
                    );
                    acc[2][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx2, wv)),
                        _mm512_mul_ps(dwv, vdx2),
                        acc[2][ci],
                    );
                    acc[3][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx3, wv)),
                        _mm512_mul_ps(dwv, vdx3),
                        acc[3][ci],
                    );
                }
            }
            for (ri, (row_acc, off_v)) in acc.iter().zip([off0, off1, off2, off3]).enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                _mm_storeu_ps(op.add((r + ri) * n + j), _mm_add_ps(s0, off_v));
            }
            r += 4;
        }
        while r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
            let mut off0 = bv0;
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let dx0 = *xs0.add(b);
                let vdx0 = _mm512_set1_ps(dx0);
                off0 = _mm_fmadd_ps(_mm256_castps256_ps128(offs[b]), _mm_set1_ps(dx0), off0);
                let dw = &dws[b];
                let w0 = _mm512_loadu_si512(wp0.add(woff) as *const _);
                a0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx0, w0)),
                    _mm512_mul_ps(dw[0], vdx0),
                    a0,
                );
                let w1 = _mm512_loadu_si512(wp0.add(woff + 64) as *const _);
                a1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero_i32, vx0, w1)),
                    _mm512_mul_ps(dw[1], vdx0),
                    a1,
                );
            }
            let s0 = hsum2_zmm_pair(a0, a1);
            _mm_storeu_ps(op.add(r * n + j), _mm_add_ps(s0, off0));
            r += 1;
        }
        j += 4;
    }
}

/// Microkernel x86_64 AVX-512 VNNI 4x8 / 2x8 / 1x8 sobre `Packed4` (`per_row`, escala F32 por linha):
/// sem multiplicacao de escala de peso no loop K, aplica `row_scales` uma vez no epilogo.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")]
unsafe fn gemm_q8_avx512_vnni_packed4_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(c0.is_multiple_of(4) && c1.is_multiple_of(4));
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, nbsp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        w.neg_block_sums.as_ptr(),
        out.as_mut_ptr(),
    );
    let sign_bit = _mm512_set1_epi8(-128i8);
    let panel_stride = k * 4;
    let scale_stride = bpr * 4;

    let mut j = c0;
    while j + 8 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let wp1 = wp0.add(panel_stride);
        let nbs0 = nbsp.add(p0 * scale_stride);
        let nbs1 = nbs0.add(scale_stride);
        let rw0 = _mm_loadu_ps(rs.as_ptr().add(j));
        let rw1 = _mm_loadu_ps(rs.as_ptr().add(j + 4));
        let (bv0, bv1) = match bias {
            Some(b) => (
                _mm_loadu_ps(b.as_ptr().add(j)),
                _mm_loadu_ps(b.as_ptr().add(j + 4)),
            ),
            None => (_mm_setzero_ps(), _mm_setzero_ps()),
        };

        let mut r = 0;
        while r + 4 <= m {
            let (xq0, xq1, xq2, xq3) = (
                xqp.add(r * k),
                xqp.add((r + 1) * k),
                xqp.add((r + 2) * k),
                xqp.add((r + 3) * k),
            );
            let (xs0, xs1, xs2, xs3) = (
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            );
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];

            for b in 0..bpr {
                let (off, woff, bo) = (b * 32, b * 128, b * 4);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let vx2 = load_x_u8_x2(xq2.add(off), sign_bit);
                let vx3 = load_x_u8_x2(xq3.add(off), sign_bit);
                let vdx0 = _mm512_set1_ps(*xs0.add(b));
                let vdx1 = _mm512_set1_ps(*xs1.add(b));
                let vdx2 = _mm512_set1_ps(*xs2.add(b));
                let vdx3 = _mm512_set1_ps(*xs3.add(b));

                macro_rules! step_pair_4r {
                    ($wptr:expr, $nptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let corr = make_corr_pair(*$nptr, *$nptr.add(1));
                        acc[0][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx0, wv)),
                            vdx0,
                            acc[0][$ci],
                        );
                        acc[1][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx1, wv)),
                            vdx1,
                            acc[1][$ci],
                        );
                        acc[2][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx2, wv)),
                            vdx2,
                            acc[2][$ci],
                        );
                        acc[3][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx3, wv)),
                            vdx3,
                            acc[3][$ci],
                        );
                    };
                }
                step_pair_4r!(wp0.add(woff), nbs0.add(bo), 0);
                step_pair_4r!(wp0.add(woff + 64), nbs0.add(bo + 2), 1);
                step_pair_4r!(wp1.add(woff), nbs1.add(bo), 2);
                step_pair_4r!(wp1.add(woff + 64), nbs1.add(bo + 2), 3);
            }
            for (ri, row_acc) in acc.iter().enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                let s1 = hsum2_zmm_pair(row_acc[2], row_acc[3]);
                _mm_storeu_ps(op.add((r + ri) * n + j), _mm_fmadd_ps(s0, rw0, bv0));
                _mm_storeu_ps(op.add((r + ri) * n + j + 4), _mm_fmadd_ps(s1, rw1, bv1));
            }
            r += 4;
        }
        while r + 2 <= m {
            let (xq0, xq1) = (xqp.add(r * k), xqp.add((r + 1) * k));
            let (xs0, xs1) = (xsp.add(r * bpr), xsp.add((r + 1) * bpr));
            let mut acc = [[_mm512_setzero_ps(); 4]; 2];
            for b in 0..bpr {
                let (off, woff, bo) = (b * 32, b * 128, b * 4);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let vdx0 = _mm512_set1_ps(*xs0.add(b));
                let vdx1 = _mm512_set1_ps(*xs1.add(b));
                macro_rules! step_pair_2r {
                    ($wptr:expr, $nptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let corr = make_corr_pair(*$nptr, *$nptr.add(1));
                        acc[0][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx0, wv)),
                            vdx0,
                            acc[0][$ci],
                        );
                        acc[1][$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx1, wv)),
                            vdx1,
                            acc[1][$ci],
                        );
                    };
                }
                step_pair_2r!(wp0.add(woff), nbs0.add(bo), 0);
                step_pair_2r!(wp0.add(woff + 64), nbs0.add(bo + 2), 1);
                step_pair_2r!(wp1.add(woff), nbs1.add(bo), 2);
                step_pair_2r!(wp1.add(woff + 64), nbs1.add(bo + 2), 3);
            }
            for (ri, row_acc) in acc.iter().enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                let s1 = hsum2_zmm_pair(row_acc[2], row_acc[3]);
                _mm_storeu_ps(op.add((r + ri) * n + j), _mm_fmadd_ps(s0, rw0, bv0));
                _mm_storeu_ps(op.add((r + ri) * n + j + 4), _mm_fmadd_ps(s1, rw1, bv1));
            }
            r += 2;
        }
        if r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let mut acc = [_mm512_setzero_ps(); 4];
            for b in 0..bpr {
                let (off, woff, bo) = (b * 32, b * 128, b * 4);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vdx0 = _mm512_set1_ps(*xs0.add(b));
                macro_rules! step_pair_1r {
                    ($wptr:expr, $nptr:expr, $ci:expr) => {
                        let wv = _mm512_loadu_si512($wptr as *const _);
                        let corr = make_corr_pair(*$nptr, *$nptr.add(1));
                        acc[$ci] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx0, wv)),
                            vdx0,
                            acc[$ci],
                        );
                    };
                }
                step_pair_1r!(wp0.add(woff), nbs0.add(bo), 0);
                step_pair_1r!(wp0.add(woff + 64), nbs0.add(bo + 2), 1);
                step_pair_1r!(wp1.add(woff), nbs1.add(bo), 2);
                step_pair_1r!(wp1.add(woff + 64), nbs1.add(bo + 2), 3);
            }
            let s0 = hsum2_zmm_pair(acc[0], acc[1]);
            let s1 = hsum2_zmm_pair(acc[2], acc[3]);
            _mm_storeu_ps(op.add(r * n + j), _mm_fmadd_ps(s0, rw0, bv0));
            _mm_storeu_ps(op.add(r * n + j + 4), _mm_fmadd_ps(s1, rw1, bv1));
        }
        j += 8;
    }

    while j + 4 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let nbs0 = nbsp.add(p0 * scale_stride);
        let rw0 = _mm_loadu_ps(rs.as_ptr().add(j));
        let bv0 = match bias {
            Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
            None => _mm_setzero_ps(),
        };
        let mut r = 0;
        while r + 4 <= m {
            let (xq0, xq1, xq2, xq3) = (
                xqp.add(r * k),
                xqp.add((r + 1) * k),
                xqp.add((r + 2) * k),
                xqp.add((r + 3) * k),
            );
            let (xs0, xs1, xs2, xs3) = (
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            );
            let mut acc = [[_mm512_setzero_ps(); 2]; 4];
            for b in 0..bpr {
                let (off, woff, bo) = (b * 32, b * 128, b * 4);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vx1 = load_x_u8_x2(xq1.add(off), sign_bit);
                let vx2 = load_x_u8_x2(xq2.add(off), sign_bit);
                let vx3 = load_x_u8_x2(xq3.add(off), sign_bit);
                let vdx0 = _mm512_set1_ps(*xs0.add(b));
                let vdx1 = _mm512_set1_ps(*xs1.add(b));
                let vdx2 = _mm512_set1_ps(*xs2.add(b));
                let vdx3 = _mm512_set1_ps(*xs3.add(b));
                for (ci, (w_off, n_off)) in [(0usize, 0usize), (64usize, 2usize)]
                    .into_iter()
                    .enumerate()
                {
                    let wv = _mm512_loadu_si512(wp0.add(woff + w_off) as *const _);
                    let corr = make_corr_pair(*nbs0.add(bo + n_off), *nbs0.add(bo + n_off + 1));
                    acc[0][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx0, wv)),
                        vdx0,
                        acc[0][ci],
                    );
                    acc[1][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx1, wv)),
                        vdx1,
                        acc[1][ci],
                    );
                    acc[2][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx2, wv)),
                        vdx2,
                        acc[2][ci],
                    );
                    acc[3][ci] = _mm512_fmadd_ps(
                        _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(corr, vx3, wv)),
                        vdx3,
                        acc[3][ci],
                    );
                }
            }
            for (ri, row_acc) in acc.iter().enumerate() {
                let s0 = hsum2_zmm_pair(row_acc[0], row_acc[1]);
                _mm_storeu_ps(op.add((r + ri) * n + j), _mm_fmadd_ps(s0, rw0, bv0));
            }
            r += 4;
        }
        while r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
            for b in 0..bpr {
                let (off, woff, bo) = (b * 32, b * 128, b * 4);
                let vx0 = load_x_u8_x2(xq0.add(off), sign_bit);
                let vdx0 = _mm512_set1_ps(*xs0.add(b));
                let w0 = _mm512_loadu_si512(wp0.add(woff) as *const _);
                let c0 = make_corr_pair(*nbs0.add(bo), *nbs0.add(bo + 1));
                a0 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(c0, vx0, w0)),
                    vdx0,
                    a0,
                );
                let w1 = _mm512_loadu_si512(wp0.add(woff + 64) as *const _);
                let c1 = make_corr_pair(*nbs0.add(bo + 2), *nbs0.add(bo + 3));
                a1 = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(c1, vx0, w1)),
                    vdx0,
                    a1,
                );
            }
            let s0 = hsum2_zmm_pair(a0, a1);
            _mm_storeu_ps(op.add(r * n + j), _mm_fmadd_ps(s0, rw0, bv0));
            r += 1;
        }
        j += 4;
    }
}

/// Microkernel ARM64 `i8mm` (`smmla`) 4x8 e 4x4 para matrizes com escala F32 por linha:
/// zero `f16_to_f32`, metade das ops de escala no loop em K, aplica `row_scales` uma vez no epilogo.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn gemm_q8_neon_i8mm_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(c0.is_multiple_of(4) && c1.is_multiple_of(4));
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xip, xsp, wqp, op) = (
        act.quants_i8mm.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        out.as_mut_ptr(),
    );
    let zero_i32 = vdupq_n_s32(0);

    let mut j = c0;
    while j + 8 <= c1 {
        let p0 = j / 4;
        let p1 = p0 + 1;
        let wp0 = wqp.add(p0 * k * 4);
        let wp1 = wqp.add(p1 * k * 4);
        let rw0 = vld1q_f32([rs[j], rs[j + 1], rs[j], rs[j + 1]].as_ptr());
        let rw1 = vld1q_f32([rs[j + 2], rs[j + 3], rs[j + 2], rs[j + 3]].as_ptr());
        let rw2 = vld1q_f32([rs[j + 4], rs[j + 5], rs[j + 4], rs[j + 5]].as_ptr());
        let rw3 = vld1q_f32([rs[j + 6], rs[j + 7], rs[j + 6], rs[j + 7]].as_ptr());
        let (bv0, bv1) = match bias {
            Some(b) => (
                vld1q_f32(b.as_ptr().add(j)),
                vld1q_f32(b.as_ptr().add(j + 4)),
            ),
            None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
        };

        let mut r = 0;
        while r + 4 <= m {
            let pair0 = r / 2;
            let xp0 = xip.add(pair0 * 2 * k);
            let xp1 = xip.add((pair0 + 1) * 2 * k);
            let (xs0, xs1, xs2, xs3) = (
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            );
            let (mut f00, mut f01, mut f02, mut f03) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            let (mut f10, mut f11, mut f12, mut f13) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );

            for b in 0..bpr {
                let (mut c00, mut c01, mut c02, mut c03) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let (mut c10, mut c11, mut c12, mut c13) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let (xb, wb) = (b * 64, b * 128);
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let a1 = vld1q_s8(xp1.add(xb + s * 16));
                    let woff = wb + s * 32;
                    let w0 = vld1q_s8(wp0.add(woff));
                    let w1 = vld1q_s8(wp0.add(woff + 16));
                    let w2 = vld1q_s8(wp1.add(woff));
                    let w3 = vld1q_s8(wp1.add(woff + 16));
                    c00 = smmla(c00, a0, w0);
                    c01 = smmla(c01, a0, w1);
                    c02 = smmla(c02, a0, w2);
                    c03 = smmla(c03, a0, w3);
                    c10 = smmla(c10, a1, w0);
                    c11 = smmla(c11, a1, w1);
                    c12 = smmla(c12, a1, w2);
                    c13 = smmla(c13, a1, w3);
                }
                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                let dx23 = vcombine_f32(vdup_n_f32(*xs2.add(b)), vdup_n_f32(*xs3.add(b)));
                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), dx01);
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), dx01);
                f02 = vfmaq_f32(f02, vcvtq_f32_s32(c02), dx01);
                f03 = vfmaq_f32(f03, vcvtq_f32_s32(c03), dx01);
                f10 = vfmaq_f32(f10, vcvtq_f32_s32(c10), dx23);
                f11 = vfmaq_f32(f11, vcvtq_f32_s32(c11), dx23);
                f12 = vfmaq_f32(f12, vcvtq_f32_s32(c12), dx23);
                f13 = vfmaq_f32(f13, vcvtq_f32_s32(c13), dx23);
            }
            f00 = vmulq_f32(f00, rw0);
            f01 = vmulq_f32(f01, rw1);
            f02 = vmulq_f32(f02, rw2);
            f03 = vmulq_f32(f03, rw3);
            f10 = vmulq_f32(f10, rw0);
            f11 = vmulq_f32(f11, rw1);
            f12 = vmulq_f32(f12, rw2);
            f13 = vmulq_f32(f13, rw3);

            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add(r * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f02), vget_low_f32(f03)), bv1),
            );
            vst1q_f32(
                op.add((r + 1) * n + j),
                vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add((r + 1) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_high_f32(f02), vget_high_f32(f03)), bv1),
            );
            vst1q_f32(
                op.add((r + 2) * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f10), vget_low_f32(f11)), bv0),
            );
            vst1q_f32(
                op.add((r + 2) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f12), vget_low_f32(f13)), bv1),
            );
            vst1q_f32(
                op.add((r + 3) * n + j),
                vaddq_f32(vcombine_f32(vget_high_f32(f10), vget_high_f32(f11)), bv0),
            );
            vst1q_f32(
                op.add((r + 3) * n + j + 4),
                vaddq_f32(vcombine_f32(vget_high_f32(f12), vget_high_f32(f13)), bv1),
            );
            r += 4;
        }
        while r < m {
            let pair = r / 2;
            let has_r1 = r + 1 < m;
            let xp0 = xip.add(pair * 2 * k);
            let xs0 = xsp.add(r * bpr);
            let xs1 = if has_r1 { xsp.add((r + 1) * bpr) } else { xs0 };
            let (mut f00, mut f01, mut f02, mut f03) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            for b in 0..bpr {
                let (mut c00, mut c01, mut c02, mut c03) = (zero_i32, zero_i32, zero_i32, zero_i32);
                let (xb, wb) = (b * 64, b * 128);
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let woff = wb + s * 32;
                    c00 = smmla(c00, a0, vld1q_s8(wp0.add(woff)));
                    c01 = smmla(c01, a0, vld1q_s8(wp0.add(woff + 16)));
                    c02 = smmla(c02, a0, vld1q_s8(wp1.add(woff)));
                    c03 = smmla(c03, a0, vld1q_s8(wp1.add(woff + 16)));
                }
                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), dx01);
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), dx01);
                f02 = vfmaq_f32(f02, vcvtq_f32_s32(c02), dx01);
                f03 = vfmaq_f32(f03, vcvtq_f32_s32(c03), dx01);
            }
            f00 = vmulq_f32(f00, rw0);
            f01 = vmulq_f32(f01, rw1);
            f02 = vmulq_f32(f02, rw2);
            f03 = vmulq_f32(f03, rw3);
            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            vst1q_f32(
                op.add(r * n + j + 4),
                vaddq_f32(vcombine_f32(vget_low_f32(f02), vget_low_f32(f03)), bv1),
            );
            if has_r1 {
                vst1q_f32(
                    op.add((r + 1) * n + j),
                    vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
                );
                vst1q_f32(
                    op.add((r + 1) * n + j + 4),
                    vaddq_f32(vcombine_f32(vget_high_f32(f02), vget_high_f32(f03)), bv1),
                );
            }
            r += 2;
        }
        j += 8;
    }

    while j + 4 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * k * 4);
        let rw0 = vld1q_f32([rs[j], rs[j + 1], rs[j], rs[j + 1]].as_ptr());
        let rw1 = vld1q_f32([rs[j + 2], rs[j + 3], rs[j + 2], rs[j + 3]].as_ptr());
        let bv0 = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        let mut r = 0;
        while r < m {
            let pair = r / 2;
            let has_r1 = r + 1 < m;
            let xp0 = xip.add(pair * 2 * k);
            let xs0 = xsp.add(r * bpr);
            let xs1 = if has_r1 { xsp.add((r + 1) * bpr) } else { xs0 };
            let (mut f00, mut f01) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for b in 0..bpr {
                let (mut c00, mut c01) = (zero_i32, zero_i32);
                let (xb, wb) = (b * 64, b * 128);
                for s in 0..4 {
                    let a0 = vld1q_s8(xp0.add(xb + s * 16));
                    let woff = wb + s * 32;
                    c00 = smmla(c00, a0, vld1q_s8(wp0.add(woff)));
                    c01 = smmla(c01, a0, vld1q_s8(wp0.add(woff + 16)));
                }
                let dx01 = vcombine_f32(vdup_n_f32(*xs0.add(b)), vdup_n_f32(*xs1.add(b)));
                f00 = vfmaq_f32(f00, vcvtq_f32_s32(c00), dx01);
                f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), dx01);
            }
            f00 = vmulq_f32(f00, rw0);
            f01 = vmulq_f32(f01, rw1);
            vst1q_f32(
                op.add(r * n + j),
                vaddq_f32(vcombine_f32(vget_low_f32(f00), vget_low_f32(f01)), bv0),
            );
            if has_r1 {
                vst1q_f32(
                    op.add((r + 1) * n + j),
                    vaddq_f32(vcombine_f32(vget_high_f32(f00), vget_high_f32(f01)), bv0),
                );
            }
            r += 2;
        }
        j += 4;
    }
}

/// Microkernel GEMV ARM64 (`m == 1`) operando direto sobre o layout `Packed4I8mm` via `vdotq_s32`:
/// 100% das lanes uteis (sem linha dummy do `smmla`), 16 colunas/iteracao, le `act.quants` direto.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemv_q8_neon_i8mm_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    debug_assert_eq!(act.rows, 1);
    debug_assert!(c0.is_multiple_of(4) && c1.is_multiple_of(4));
    let (k, bpr) = (w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        out.as_mut_ptr(),
    );
    let zero_i32 = vdupq_n_s32(0);
    let panel_stride = k * 4;

    let mut j = c0;
    while j + 16 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let wp1 = wp0.add(panel_stride);
        let wp2 = wp1.add(panel_stride);
        let wp3 = wp2.add(panel_stride);

        let mut f0 = vdupq_n_f32(0.0);
        let mut f1 = vdupq_n_f32(0.0);
        let mut f2 = vdupq_n_f32(0.0);
        let mut f3 = vdupq_n_f32(0.0);

        for b in 0..bpr {
            let (mut c00, mut c01) = (zero_i32, zero_i32);
            let (mut c10, mut c11) = (zero_i32, zero_i32);
            let (mut c20, mut c21) = (zero_i32, zero_i32);
            let (mut c30, mut c31) = (zero_i32, zero_i32);
            let (kb, wb) = (b * 32, b * 128);
            for s in 0..4 {
                let x8 = vld1_s8(xqp.add(kb + s * 8));
                let ax = vcombine_s8(x8, x8);
                let woff = wb + s * 32;
                c00 = vdotq_s32(c00, ax, vld1q_s8(wp0.add(woff)));
                c01 = vdotq_s32(c01, ax, vld1q_s8(wp0.add(woff + 16)));
                c10 = vdotq_s32(c10, ax, vld1q_s8(wp1.add(woff)));
                c11 = vdotq_s32(c11, ax, vld1q_s8(wp1.add(woff + 16)));
                c20 = vdotq_s32(c20, ax, vld1q_s8(wp2.add(woff)));
                c21 = vdotq_s32(c21, ax, vld1q_s8(wp2.add(woff + 16)));
                c30 = vdotq_s32(c30, ax, vld1q_s8(wp3.add(woff)));
                c31 = vdotq_s32(c31, ax, vld1q_s8(wp3.add(woff + 16)));
            }
            let dx = *xsp.add(b);
            f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(vpaddq_s32(c00, c01)), dx);
            f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(vpaddq_s32(c10, c11)), dx);
            f2 = vfmaq_n_f32(f2, vcvtq_f32_s32(vpaddq_s32(c20, c21)), dx);
            f3 = vfmaq_n_f32(f3, vcvtq_f32_s32(vpaddq_s32(c30, c31)), dx);
        }

        let rsp = rs.as_ptr().add(j);
        let (bv0, bv1, bv2, bv3) = match bias {
            Some(b) => {
                let bp = b.as_ptr().add(j);
                (
                    vld1q_f32(bp),
                    vld1q_f32(bp.add(4)),
                    vld1q_f32(bp.add(8)),
                    vld1q_f32(bp.add(12)),
                )
            }
            None => (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            ),
        };
        vst1q_f32(op.add(j), vfmaq_f32(bv0, f0, vld1q_f32(rsp)));
        vst1q_f32(op.add(j + 4), vfmaq_f32(bv1, f1, vld1q_f32(rsp.add(4))));
        vst1q_f32(op.add(j + 8), vfmaq_f32(bv2, f2, vld1q_f32(rsp.add(8))));
        vst1q_f32(op.add(j + 12), vfmaq_f32(bv3, f3, vld1q_f32(rsp.add(12))));
        j += 16;
    }

    while j + 8 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let wp1 = wp0.add(panel_stride);
        let mut f0 = vdupq_n_f32(0.0);
        let mut f1 = vdupq_n_f32(0.0);

        for b in 0..bpr {
            let (mut c00, mut c01) = (zero_i32, zero_i32);
            let (mut c10, mut c11) = (zero_i32, zero_i32);
            let (kb, wb) = (b * 32, b * 128);
            for s in 0..4 {
                let x8 = vld1_s8(xqp.add(kb + s * 8));
                let ax = vcombine_s8(x8, x8);
                let woff = wb + s * 32;
                c00 = vdotq_s32(c00, ax, vld1q_s8(wp0.add(woff)));
                c01 = vdotq_s32(c01, ax, vld1q_s8(wp0.add(woff + 16)));
                c10 = vdotq_s32(c10, ax, vld1q_s8(wp1.add(woff)));
                c11 = vdotq_s32(c11, ax, vld1q_s8(wp1.add(woff + 16)));
            }
            let dx = *xsp.add(b);
            f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(vpaddq_s32(c00, c01)), dx);
            f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(vpaddq_s32(c10, c11)), dx);
        }

        let rsp = rs.as_ptr().add(j);
        let (bv0, bv1) = match bias {
            Some(b) => (
                vld1q_f32(b.as_ptr().add(j)),
                vld1q_f32(b.as_ptr().add(j + 4)),
            ),
            None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
        };
        vst1q_f32(op.add(j), vfmaq_f32(bv0, f0, vld1q_f32(rsp)));
        vst1q_f32(op.add(j + 4), vfmaq_f32(bv1, f1, vld1q_f32(rsp.add(4))));
        j += 8;
    }

    while j + 4 <= c1 {
        let p0 = j / 4;
        let wp0 = wqp.add(p0 * panel_stride);
        let mut f0 = vdupq_n_f32(0.0);

        for b in 0..bpr {
            let (mut c00, mut c01) = (zero_i32, zero_i32);
            let (kb, wb) = (b * 32, b * 128);
            for s in 0..4 {
                let x8 = vld1_s8(xqp.add(kb + s * 8));
                let ax = vcombine_s8(x8, x8);
                let woff = wb + s * 32;
                c00 = vdotq_s32(c00, ax, vld1q_s8(wp0.add(woff)));
                c01 = vdotq_s32(c01, ax, vld1q_s8(wp0.add(woff + 16)));
            }
            let dx = *xsp.add(b);
            f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(vpaddq_s32(c00, c01)), dx);
        }

        let bv0 = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        vst1q_f32(op.add(j), vfmaq_f32(bv0, f0, vld1q_f32(rs.as_ptr().add(j))));
        j += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_neon_packed4_dotprod_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        out.as_mut_ptr(),
    );
    let zero_i32 = vdupq_n_s32(0);

    let mut j = c0;
    while j + 4 <= c1 {
        let p = j / 4;
        let wp = wqp.add(p * k * 4);
        let rw = vld1q_f32(rs.as_ptr().add(j));
        let bv = match bias {
            Some(b) => vld1q_f32(b.as_ptr().add(j)),
            None => vdupq_n_f32(0.0),
        };
        let mut r = 0;
        while r + 4 <= m {
            let xr_q = [
                xqp.add(r * k),
                xqp.add((r + 1) * k),
                xqp.add((r + 2) * k),
                xqp.add((r + 3) * k),
            ];
            let xr_s = [
                xsp.add(r * bpr),
                xsp.add((r + 1) * bpr),
                xsp.add((r + 2) * bpr),
                xsp.add((r + 3) * bpr),
            ];
            let mut acc = [vdupq_n_f32(0.0); 4];
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let w0l = vld1q_s8(wp.add(woff));
                let w0h = vld1q_s8(wp.add(woff + 16));
                let w1l = vld1q_s8(wp.add(woff + 32));
                let w1h = vld1q_s8(wp.add(woff + 48));
                let w2l = vld1q_s8(wp.add(woff + 64));
                let w2h = vld1q_s8(wp.add(woff + 80));
                let w3l = vld1q_s8(wp.add(woff + 96));
                let w3h = vld1q_s8(wp.add(woff + 112));
                for ri in 0..4 {
                    let xl = vld1q_s8(xr_q[ri].add(off));
                    let xh = vld1q_s8(xr_q[ri].add(off + 16));
                    let d0 = vdotq_s32(vdotq_s32(zero_i32, xl, w0l), xh, w0h);
                    let d1 = vdotq_s32(vdotq_s32(zero_i32, xl, w1l), xh, w1h);
                    let d2 = vdotq_s32(vdotq_s32(zero_i32, xl, w2l), xh, w2h);
                    let d3 = vdotq_s32(vdotq_s32(zero_i32, xl, w3l), xh, w3h);
                    let sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc[ri] = vfmaq_n_f32(acc[ri], vcvtq_f32_s32(sums), *xr_s[ri].add(b));
                }
            }
            for (ri, &a) in acc.iter().enumerate() {
                vst1q_f32(op.add((r + ri) * n + j), vfmaq_f32(bv, a, rw));
            }
            r += 4;
        }
        while r < m {
            let (xq, xs) = (xqp.add(r * k), xsp.add(r * bpr));
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let xl = vld1q_s8(xq.add(off));
                let xh = vld1q_s8(xq.add(off + 16));
                let d0 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff))),
                    xh,
                    vld1q_s8(wp.add(woff + 16)),
                );
                let d1 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 32))),
                    xh,
                    vld1q_s8(wp.add(woff + 48)),
                );
                let d2 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 64))),
                    xh,
                    vld1q_s8(wp.add(woff + 80)),
                );
                let d3 = vdotq_s32(
                    vdotq_s32(zero_i32, xl, vld1q_s8(wp.add(woff + 96))),
                    xh,
                    vld1q_s8(wp.add(woff + 112)),
                );
                let sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                acc = vfmaq_n_f32(acc, vcvtq_f32_s32(sums), *xs.add(b));
            }
            vst1q_f32(op.add(r * n + j), vfmaq_f32(bv, acc, rw));
            r += 1;
        }
        j += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8_neon_rowmajor_dotprod_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::aarch64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let zero_i32 = vdupq_n_s32(0);
    for j in c0..c1 {
        let wq = w.quants.as_ptr().add(j * k);
        let rw = rs[j];
        let bj = bias.map_or(0.0, |b| b[j]);
        for r in 0..m {
            let xq = act.quants.as_ptr().add(r * k);
            let xs = act.scales.as_ptr().add(r * bpr);
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let off = b * 32;
                let d = vdotq_s32(
                    vdotq_s32(zero_i32, vld1q_s8(xq.add(off)), vld1q_s8(wq.add(off))),
                    vld1q_s8(xq.add(off + 16)),
                    vld1q_s8(wq.add(off + 16)),
                );
                acc = (vaddvq_s32(d) as f32).mul_add(*xs.add(b), acc);
            }
            out[r * n + j] = acc.mul_add(rw, bj);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4_f32x8(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let s01 = _mm256_hadd_ps(v0, v1);
    let s23 = _mm256_hadd_ps(v2, v3);
    let sum4 = _mm256_hadd_ps(s01, s23);
    _mm_add_ps(_mm256_castps256_ps128(sum4), _mm256_extractf128_ps(sum4, 1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum_f32x8(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

/// Microkernel AVX2+FMA `per_row` com acumulacao vetorial `__m256` (zero reducao horizontal no loop K
/// e zero register spill nos 16 YMMs): GEMV 8 colunas para `m == 1`, tile 2x4 para `m >= 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_avx2_packed4_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let (xqp, xsp, wqp, op) = (
        act.quants.as_ptr(),
        act.scales.as_ptr(),
        w.quants.as_ptr(),
        out.as_mut_ptr(),
    );
    let ones16 = _mm256_set1_epi16(1);
    let panel_stride = k * 4;

    if m == 1 {
        let mut j = c0;
        while j + 8 <= c1 {
            let p0 = j / 4;
            let wp0 = wqp.add(p0 * panel_stride);
            let wp1 = wp0.add(panel_stride);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();

            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx = _mm256_loadu_si256(xqp.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let vdx = _mm256_set1_ps(*xsp.add(b));

                macro_rules! step_col {
                    ($wp:expr, $boff:expr, $acc:ident) => {
                        let vw = _mm256_loadu_si256($wp.add(woff + $boff) as *const __m256i);
                        let sw = _mm256_sign_epi8(vw, vx);
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones16);
                        $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, $acc);
                    };
                }
                step_col!(wp0, 0, a0);
                step_col!(wp0, 32, a1);
                step_col!(wp0, 64, a2);
                step_col!(wp0, 96, a3);
                step_col!(wp1, 0, a4);
                step_col!(wp1, 32, a5);
                step_col!(wp1, 64, a6);
                step_col!(wp1, 96, a7);
            }

            let s0 = hsum4_f32x8(a0, a1, a2, a3);
            let s1 = hsum4_f32x8(a4, a5, a6, a7);
            let rw0 = _mm_loadu_ps(rs.as_ptr().add(j));
            let rw1 = _mm_loadu_ps(rs.as_ptr().add(j + 4));
            let (bv0, bv1) = match bias {
                Some(b) => (
                    _mm_loadu_ps(b.as_ptr().add(j)),
                    _mm_loadu_ps(b.as_ptr().add(j + 4)),
                ),
                None => (_mm_setzero_ps(), _mm_setzero_ps()),
            };
            _mm_storeu_ps(op.add(j), _mm_fmadd_ps(s0, rw0, bv0));
            _mm_storeu_ps(op.add(j + 4), _mm_fmadd_ps(s1, rw1, bv1));
            j += 8;
        }
        while j + 4 <= c1 {
            let p0 = j / 4;
            let wp0 = wqp.add(p0 * panel_stride);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx = _mm256_loadu_si256(xqp.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let vdx = _mm256_set1_ps(*xsp.add(b));
                for (ci, acc) in [&mut a0, &mut a1, &mut a2, &mut a3].into_iter().enumerate() {
                    let vw = _mm256_loadu_si256(wp0.add(woff + ci * 32) as *const __m256i);
                    let sw = _mm256_sign_epi8(vw, vx);
                    let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones16);
                    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, *acc);
                }
            }
            let s0 = hsum4_f32x8(a0, a1, a2, a3);
            let rw0 = _mm_loadu_ps(rs.as_ptr().add(j));
            let bv0 = match bias {
                Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
                None => _mm_setzero_ps(),
            };
            _mm_storeu_ps(op.add(j), _mm_fmadd_ps(s0, rw0, bv0));
            j += 4;
        }
        return;
    }

    let mut j = c0;
    while j + 4 <= c1 {
        let p = j / 4;
        let wp = wqp.add(p * panel_stride);
        let rw = _mm_loadu_ps(rs.as_ptr().add(j));
        let bv = match bias {
            Some(b) => _mm_loadu_ps(b.as_ptr().add(j)),
            None => _mm_setzero_ps(),
        };

        let mut r = 0;
        while r + 2 <= m {
            let (xq0, xq1) = (xqp.add(r * k), xqp.add((r + 1) * k));
            let (xs0, xs1) = (xsp.add(r * bpr), xsp.add((r + 1) * bpr));
            let (mut a00, mut a01, mut a02, mut a03) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            let (mut a10, mut a11, mut a12, mut a13) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );

            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                macro_rules! step_row {
                    ($xq:expr, $xs:expr, $c0:ident, $c1:ident, $c2:ident, $c3:ident) => {
                        let vx = _mm256_loadu_si256($xq.add(off) as *const __m256i);
                        let ax = _mm256_sign_epi8(vx, vx);
                        let vdx = _mm256_set1_ps(*$xs.add(b));
                        let mut vw = _mm256_loadu_si256(wp.add(woff) as *const __m256i);
                        let mut p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, $c0);
                        vw = _mm256_loadu_si256(wp.add(woff + 32) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, $c1);
                        vw = _mm256_loadu_si256(wp.add(woff + 64) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, $c2);
                        vw = _mm256_loadu_si256(wp.add(woff + 96) as *const __m256i);
                        p32 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(ax, _mm256_sign_epi8(vw, vx)),
                            ones16,
                        );
                        $c3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx, $c3);
                    };
                }
                step_row!(xq0, xs0, a00, a01, a02, a03);
                step_row!(xq1, xs1, a10, a11, a12, a13);
            }

            let s0 = hsum4_f32x8(a00, a01, a02, a03);
            let s1 = hsum4_f32x8(a10, a11, a12, a13);
            _mm_storeu_ps(op.add(r * n + j), _mm_fmadd_ps(s0, rw, bv));
            _mm_storeu_ps(op.add((r + 1) * n + j), _mm_fmadd_ps(s1, rw, bv));
            r += 2;
        }
        if r < m {
            let (xq0, xs0) = (xqp.add(r * k), xsp.add(r * bpr));
            let (mut a00, mut a01, mut a02, mut a03) = (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            );
            for b in 0..bpr {
                let (off, woff) = (b * 32, b * 128);
                let vx0 = _mm256_loadu_si256(xq0.add(off) as *const __m256i);
                let ax0 = _mm256_sign_epi8(vx0, vx0);
                let vdx0 = _mm256_set1_ps(*xs0.add(b));
                for (ci, acc) in [&mut a00, &mut a01, &mut a02, &mut a03]
                    .into_iter()
                    .enumerate()
                {
                    let vw = _mm256_loadu_si256(wp.add(woff + ci * 32) as *const __m256i);
                    let p32 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(vw, vx0)),
                        ones16,
                    );
                    *acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), vdx0, *acc);
                }
            }
            let s0 = hsum4_f32x8(a00, a01, a02, a03);
            _mm_storeu_ps(op.add(r * n + j), _mm_fmadd_ps(s0, rw, bv));
        }
        j += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_q8_avx2_rowmajor_per_row(
    act: &ActQ8,
    w: &Q8Matrix,
    rs: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    c0: usize,
    c1: usize,
) {
    use std::arch::x86_64::*;
    let (m, n, k, bpr) = (act.rows, w.rows, w.cols, w.blocks_per_row);
    let ones16 = _mm256_set1_epi16(1);
    for r in 0..m {
        let xq = act.quants.as_ptr().add(r * k);
        let xs = &act.scales[r * bpr..(r + 1) * bpr];
        for j in c0..c1 {
            let wq = w.quants.as_ptr().add(j * k);
            let bj = bias.map_or(0.0, |b| b[j]);
            let mut acc = _mm256_setzero_ps();
            for b in 0..bpr {
                let off = b * 32;
                let vx = _mm256_loadu_si256(xq.add(off) as *const __m256i);
                let vw = _mm256_loadu_si256(wq.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(vx, vx);
                let sw = _mm256_sign_epi8(vw, vx);
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), ones16);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(xs[b]), acc);
            }
            out[r * n + j] = hsum_f32x8(acc).mul_add(rs[j], bj);
        }
    }
}

// ============================================================================
// Operadores fundidos: RMSNorm (+residual +Q8), GeGLU (+Q8), RoPE + transpose head-major
// ============================================================================

/// RMSNorm por linha, opcionalmente fundido com residual (`h += proj`) e quantizacao `ActQ8`.
/// Em modo `Q8_0`, 1 unica passada e 1 unica barreira substituem `add` + `rms_norm` + `quantize_q8`.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_q8(
    h: &mut [f32],
    proj: Option<&[f32]>,
    weight: &[f32],
    eps: f32,
    out_f32: &mut [f32],
    mut act_q8: Option<&mut ActQ8>,
    pool: &ThreadPool,
) {
    let d = weight.len();
    let m = h.len() / d;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    let (mut s_ptr, mut q_ptr, mut qi_ptr, mut bpr) = (0usize, 0usize, 0usize, 0usize);
    if let Some(ref mut aq) = act_q8 {
        aq.ensure(m, d);
        s_ptr = aq.scales.as_mut_ptr() as usize;
        q_ptr = aq.quants.as_mut_ptr() as usize;
        qi_ptr = aq.quants_i8mm.as_mut_ptr() as usize;
        bpr = aq.blocks_per_row;
    }
    let h_ptr = h.as_mut_ptr() as usize;
    let p_ptr = proj.map_or(0usize, |p| p.as_ptr() as usize);
    let o_ptr = out_f32.as_mut_ptr() as usize;
    let w_ptr = weight.as_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        // SAFETY: faixas de linhas [r0..r1) e pares [p0..p1) sao disjuntas por bloco.
        unsafe {
            let wt = std::slice::from_raw_parts(w_ptr as *const f32, d);
            for r in r0..r1 {
                let hr = std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r * d), d);
                if p_ptr != 0 {
                    let pr = std::slice::from_raw_parts((p_ptr as *const f32).add(r * d), d);
                    for (a, &b) in hr.iter_mut().zip(pr) {
                        *a += b;
                    }
                }
                let inv = 1.0 / (dot_f32(hr, hr) / d as f32 + eps).sqrt();
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                for ((o, &v), &w) in orow.iter_mut().zip(hr.iter()).zip(wt) {
                    *o = v * inv * w;
                }
                if s_ptr != 0 {
                    let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                    let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                    quantize_row_q8(orow, sr, qr);
                }
            }
            if s_ptr != 0 && i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// RMSNorm simples (mantido para testes unitarios e `final_norm`).
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32], pool: &ThreadPool) {
    let d = weight.len();
    let m = x.len() / d;
    let x_ptr = x.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    let w_ptr = weight.as_ptr() as usize;
    let chunk = if m * d < 16_384 { m.max(1) } else { 8 };
    pool.parallel_chunks(m, chunk, |r0, r1| {
        // SAFETY: linhas [r0..r1) disjuntas.
        unsafe {
            let wt = std::slice::from_raw_parts(w_ptr as *const f32, d);
            for r in r0..r1 {
                let xr = std::slice::from_raw_parts((x_ptr as *const f32).add(r * d), d);
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                let inv = 1.0 / (dot_f32(xr, xr) / d as f32 + eps).sqrt();
                for ((o, &v), &w) in orow.iter_mut().zip(xr).zip(wt) {
                    *o = v * inv * w;
                }
            }
        }
    });
}

/// GeGLU fundido a partir da saida de `wgu` (`[T, 2*FFN]`, cada linha = `[gate[0..FFN], up[0..FFN]]`):
/// calcula `gelu_simd(gate) * up` em `gate_out` e, em `Q8_0`, quantiza direto para `ActQ8` na mesma passada.
pub fn geglu_q8(
    wgu_out: &[f32],
    ffn: usize,
    gate_out: &mut [f32],
    mut act_q8: Option<&mut ActQ8>,
    pool: &ThreadPool,
) {
    let stride = 2 * ffn;
    let m = wgu_out.len() / stride;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    let (mut s_ptr, mut q_ptr, mut qi_ptr, mut bpr) = (0usize, 0usize, 0usize, 0usize);
    if let Some(ref mut aq) = act_q8 {
        aq.ensure(m, ffn);
        s_ptr = aq.scales.as_mut_ptr() as usize;
        q_ptr = aq.quants.as_mut_ptr() as usize;
        qi_ptr = aq.quants_i8mm.as_mut_ptr() as usize;
        bpr = aq.blocks_per_row;
    }
    let gu_ptr = wgu_out.as_ptr() as usize;
    let g_ptr = gate_out.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * ffn < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        // SAFETY: linhas [r0..r1) e pares [p0..p1) sao disjuntos por bloco.
        unsafe {
            for r in r0..r1 {
                let base = (gu_ptr as *const f32).add(r * stride);
                let gate = std::slice::from_raw_parts(base, ffn);
                let up = std::slice::from_raw_parts(base.add(ffn), ffn);
                let dst = std::slice::from_raw_parts_mut((g_ptr as *mut f32).add(r * ffn), ffn);
                geglu_row(gate, up, dst);
                if s_ptr != 0 {
                    let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                    let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * ffn), ffn);
                    quantize_row_q8(dst, sr, qr);
                }
            }
            if s_ptr != 0 && i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * ffn);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * ffn);
                pack_act_pairs_i8mm(q_all, qi_all, m, ffn, bpr, r0, r1);
            }
        }
    });
}

// ============================================================================
// Operadores fundidos para Static-DAN (LayerNorm / GELU / residual -> ActQ8)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_row_avx2(src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(pd.add(i), gelu_f32x8_avx2(_mm256_loadu_ps(ps.add(i))));
        i += 8;
    }
    while i < n {
        *pd.add(i) = gelu(*ps.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_add_row_avx2(lin: &[f32], res: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = lin.len();
    let (pl, pr, pd) = (lin.as_ptr(), res.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        let gv = gelu_f32x8_avx2(_mm256_loadu_ps(pl.add(i)));
        _mm256_storeu_ps(pd.add(i), _mm256_add_ps(gv, _mm256_loadu_ps(pr.add(i))));
        i += 8;
    }
    while i < n {
        *pd.add(i) = gelu(*pl.add(i)) + *pr.add(i);
        i += 1;
    }
}

#[inline]
fn gelu_row(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let (ps, pd) = (src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(pd.add(i), gelu_f32x4_neon(vld1q_f32(ps.add(i))));
            i += 4;
        }
        while i < n {
            *pd.add(i) = gelu(*ps.add(i));
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            unsafe { gelu_row_avx2(src, dst) };
        } else {
            for i in 0..n {
                dst[i] = gelu(src[i]);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..n {
        dst[i] = gelu(src[i]);
    }
}

#[inline]
fn gelu_add_row(lin: &[f32], res: &[f32], dst: &mut [f32]) {
    let n = lin.len();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let (pl, pr, pd) = (lin.as_ptr(), res.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i + 4 <= n {
            let gv = gelu_f32x4_neon(vld1q_f32(pl.add(i)));
            vst1q_f32(pd.add(i), vaddq_f32(gv, vld1q_f32(pr.add(i))));
            i += 4;
        }
        while i < n {
            *pd.add(i) = gelu(*pl.add(i)) + *pr.add(i);
            i += 1;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            unsafe { gelu_add_row_avx2(lin, res, dst) };
        } else {
            for i in 0..n {
                dst[i] = gelu(lin[i]) + res[i];
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for i in 0..n {
        dst[i] = gelu(lin[i]) + res[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn layer_norm_row_inplace_neon(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    use std::arch::aarch64::*;
    let d = row.len();
    let inv_d = 1.0 / d as f32;
    let rp = row.as_mut_ptr();
    let gp = gamma.as_ptr();
    let bp = beta.as_ptr();

    let (mut s0, mut s1, mut s2, mut s3) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    let mut i = 0;
    while i + 16 <= d {
        s0 = vaddq_f32(s0, vld1q_f32(rp.add(i)));
        s1 = vaddq_f32(s1, vld1q_f32(rp.add(i + 4)));
        s2 = vaddq_f32(s2, vld1q_f32(rp.add(i + 8)));
        s3 = vaddq_f32(s3, vld1q_f32(rp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= d {
        s0 = vaddq_f32(s0, vld1q_f32(rp.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    while i < d {
        sum += *rp.add(i);
        i += 1;
    }
    let mean = sum * inv_d;
    let vmean = vdupq_n_f32(mean);

    let (mut v0, mut v1, mut v2, mut v3) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    i = 0;
    while i + 16 <= d {
        let d0 = vsubq_f32(vld1q_f32(rp.add(i)), vmean);
        let d1 = vsubq_f32(vld1q_f32(rp.add(i + 4)), vmean);
        let d2 = vsubq_f32(vld1q_f32(rp.add(i + 8)), vmean);
        let d3 = vsubq_f32(vld1q_f32(rp.add(i + 12)), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
        i += 16;
    }
    while i + 4 <= d {
        let d0 = vsubq_f32(vld1q_f32(rp.add(i)), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        i += 4;
    }
    let mut var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    while i < d {
        let diff = *rp.add(i) - mean;
        var = diff.mul_add(diff, var);
        i += 1;
    }
    let inv_std = 1.0 / (var * inv_d + eps).sqrt();
    let vinv = vdupq_n_f32(inv_std);

    i = 0;
    while i + 16 <= d {
        for off in [0usize, 4, 8, 12] {
            let p = i + off;
            let norm = vmulq_f32(vsubq_f32(vld1q_f32(rp.add(p)), vmean), vinv);
            let out = vfmaq_f32(vld1q_f32(bp.add(p)), norm, vld1q_f32(gp.add(p)));
            vst1q_f32(rp.add(p), out);
        }
        i += 16;
    }
    while i + 4 <= d {
        let norm = vmulq_f32(vsubq_f32(vld1q_f32(rp.add(i)), vmean), vinv);
        let out = vfmaq_f32(vld1q_f32(bp.add(i)), norm, vld1q_f32(gp.add(i)));
        vst1q_f32(rp.add(i), out);
        i += 4;
    }
    while i < d {
        *rp.add(i) = ((*rp.add(i) - mean) * inv_std).mul_add(*gp.add(i), *bp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_row_inplace_avx2(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let d = row.len();
    let inv_d = 1.0 / d as f32;
    let rp = row.as_mut_ptr();
    let gp = gamma.as_ptr();
    let bp = beta.as_ptr();
    let hsum256 = |v: __m256| -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };

    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 16 <= d {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(rp.add(i)));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(rp.add(i + 8)));
        i += 16;
    }
    while i + 8 <= d {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(rp.add(i)));
        i += 8;
    }
    let mut sum = hsum256(_mm256_add_ps(s0, s1));
    while i < d {
        sum += *rp.add(i);
        i += 1;
    }
    let mean = sum * inv_d;
    let vmean = _mm256_set1_ps(mean);

    let (mut v0, mut v1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    i = 0;
    while i + 16 <= d {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(rp.add(i)), vmean);
        let d1 = _mm256_sub_ps(_mm256_loadu_ps(rp.add(i + 8)), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        v1 = _mm256_fmadd_ps(d1, d1, v1);
        i += 16;
    }
    while i + 8 <= d {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(rp.add(i)), vmean);
        v0 = _mm256_fmadd_ps(d0, d0, v0);
        i += 8;
    }
    let mut var = hsum256(_mm256_add_ps(v0, v1));
    while i < d {
        let diff = *rp.add(i) - mean;
        var = diff.mul_add(diff, var);
        i += 1;
    }
    let inv_std = 1.0 / (var * inv_d + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    i = 0;
    while i + 8 <= d {
        let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(rp.add(i)), vmean), vinv);
        let out = _mm256_fmadd_ps(norm, _mm256_loadu_ps(gp.add(i)), _mm256_loadu_ps(bp.add(i)));
        _mm256_storeu_ps(rp.add(i), out);
        i += 8;
    }
    while i < d {
        *rp.add(i) = ((*rp.add(i) - mean) * inv_std).mul_add(*gp.add(i), *bp.add(i));
        i += 1;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn layer_norm_row_inplace_scalar(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    let d = row.len();
    let inv_d = 1.0 / d as f32;
    let mut sum = 0.0f32;
    for &v in row.iter() {
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var = 0.0f32;
    for &v in row.iter() {
        let diff = v - mean;
        var = diff.mul_add(diff, var);
    }
    let inv_std = 1.0 / (var * inv_d + eps).sqrt();
    for ((v, &g), &b) in row.iter_mut().zip(gamma).zip(beta) {
        *v = ((*v - mean) * inv_std).mul_add(g, b);
    }
}

/// LayerNorm in-place vetorizado em 2 passadas sobre L1: `x[i] = (x[i] - mean) / sqrt(var + eps) * gamma[i] + beta[i]`.
#[inline]
fn layer_norm_row_inplace(row: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64; slices tem mesmo comprimento.
    unsafe {
        layer_norm_row_inplace_neon(row, gamma, beta, eps);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            unsafe { layer_norm_row_inplace_avx2(row, gamma, beta, eps) };
        } else {
            layer_norm_row_inplace_scalar(row, gamma, beta, eps);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        layer_norm_row_inplace_scalar(row, gamma, beta, eps);
    }
}

/// `out[r] = LayerNorm(lin[r] (+ res[r]))` e quantiza direto para `ActQ8` na mesma barreira.
#[allow(clippy::too_many_arguments)]
pub fn add_layer_norm_q8(
    lin: &[f32],
    residual: Option<&[f32]>,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
    act_q8: &mut ActQ8,
    pool: &ThreadPool,
) {
    let d = gamma.len();
    let m = lin.len() / d;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    act_q8.ensure(m, d);
    let bpr = act_q8.blocks_per_row;
    let l_ptr = lin.as_ptr() as usize;
    let res_ptr = residual.map_or(0usize, |r| r.as_ptr() as usize);
    let g_ptr = gamma.as_ptr() as usize;
    let b_ptr = beta.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    let s_ptr = act_q8.scales.as_mut_ptr() as usize;
    let q_ptr = act_q8.quants.as_mut_ptr() as usize;
    let qi_ptr = act_q8.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        // SAFETY: linhas [r0..r1) e pares [p0..p1) sao disjuntos por bloco.
        unsafe {
            let gm = std::slice::from_raw_parts(g_ptr as *const f32, d);
            let bt = std::slice::from_raw_parts(b_ptr as *const f32, d);
            for r in r0..r1 {
                let lr = std::slice::from_raw_parts((l_ptr as *const f32).add(r * d), d);
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                if res_ptr != 0 {
                    let rr = std::slice::from_raw_parts((res_ptr as *const f32).add(r * d), d);
                    for ((o, &l), &rv) in orow.iter_mut().zip(lr).zip(rr) {
                        *o = l + rv;
                    }
                } else {
                    orow.copy_from_slice(lr);
                }
                layer_norm_row_inplace(orow, gm, bt, eps);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                quantize_row_q8(orow, sr, qr);
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// `out[r] = LayerNorm(x[r])` + quantizacao direta para `ActQ8`.
pub fn layer_norm_q8(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
    act_q8: &mut ActQ8,
    pool: &ThreadPool,
) {
    add_layer_norm_q8(x, None, gamma, beta, eps, out, act_q8, pool);
}

/// Aplica `GELU` em blocos de 32 floats na stack/L1 e quantiza direto para `ActQ8`,
/// evitando escrever um buffer intermediario `f32` em memoria.
pub fn gelu_to_q8(x: &[f32], d: usize, act_q8: &mut ActQ8, pool: &ThreadPool) {
    let m = x.len() / d;
    if m == 0 {
        return;
    }
    debug_assert!(d.is_multiple_of(Q8_BLOCK));
    let i8mm = use_i8mm();
    act_q8.ensure(m, d);
    let bpr = act_q8.blocks_per_row;
    let x_ptr = x.as_ptr() as usize;
    let s_ptr = act_q8.scales.as_mut_ptr() as usize;
    let q_ptr = act_q8.quants.as_mut_ptr() as usize;
    let qi_ptr = act_q8.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        // SAFETY: linhas [r0..r1) e pares [p0..p1) sao disjuntos por bloco.
        unsafe {
            let mut tmp = [0.0f32; Q8_BLOCK];
            for r in r0..r1 {
                let xr = std::slice::from_raw_parts((x_ptr as *const f32).add(r * d), d);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                for b in 0..bpr {
                    let off = b * Q8_BLOCK;
                    gelu_row(&xr[off..off + Q8_BLOCK], &mut tmp);
                    quantize_row_q8(&tmp, &mut sr[b..b + 1], &mut qr[off..off + Q8_BLOCK]);
                }
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// `out[r] = GELU(x[r])` + quantizacao direta para `ActQ8` na mesma barreira.
pub fn gelu_q8(x: &[f32], d: usize, out: &mut [f32], act_q8: &mut ActQ8, pool: &ThreadPool) {
    let m = x.len() / d;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    act_q8.ensure(m, d);
    let bpr = act_q8.blocks_per_row;
    let x_ptr = x.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    let s_ptr = act_q8.scales.as_mut_ptr() as usize;
    let q_ptr = act_q8.quants.as_mut_ptr() as usize;
    let qi_ptr = act_q8.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        unsafe {
            for r in r0..r1 {
                let xr = std::slice::from_raw_parts((x_ptr as *const f32).add(r * d), d);
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                gelu_row(xr, orow);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                quantize_row_q8(orow, sr, qr);
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// `out[r] = GELU(lin[r]) + residual[r]` + quantizacao direta para `ActQ8`.
pub fn gelu_add_q8(
    lin: &[f32],
    residual: &[f32],
    d: usize,
    out: &mut [f32],
    act_q8: &mut ActQ8,
    pool: &ThreadPool,
) {
    let m = lin.len() / d;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    act_q8.ensure(m, d);
    let bpr = act_q8.blocks_per_row;
    let l_ptr = lin.as_ptr() as usize;
    let r_ptr = residual.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    let s_ptr = act_q8.scales.as_mut_ptr() as usize;
    let q_ptr = act_q8.quants.as_mut_ptr() as usize;
    let qi_ptr = act_q8.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        unsafe {
            for r in r0..r1 {
                let lr = std::slice::from_raw_parts((l_ptr as *const f32).add(r * d), d);
                let rr = std::slice::from_raw_parts((r_ptr as *const f32).add(r * d), d);
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                gelu_add_row(lr, rr, orow);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                quantize_row_q8(orow, sr, qr);
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// `out[r] = LayerNorm(GELU(lin[r]) + residual[r])` + quantizacao direta para `ActQ8` (4 ops em 1 barreira).
#[allow(clippy::too_many_arguments)]
pub fn gelu_add_layer_norm_q8(
    lin: &[f32],
    residual: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
    act_q8: &mut ActQ8,
    pool: &ThreadPool,
) {
    let d = gamma.len();
    let m = lin.len() / d;
    if m == 0 {
        return;
    }
    let i8mm = use_i8mm();
    act_q8.ensure(m, d);
    let bpr = act_q8.blocks_per_row;
    let l_ptr = lin.as_ptr() as usize;
    let r_ptr = residual.as_ptr() as usize;
    let g_ptr = gamma.as_ptr() as usize;
    let b_ptr = beta.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    let s_ptr = act_q8.scales.as_mut_ptr() as usize;
    let q_ptr = act_q8.quants.as_mut_ptr() as usize;
    let qi_ptr = act_q8.quants_i8mm.as_mut_ptr() as usize;
    let pairs = m.div_ceil(2);
    let chunk = if m * d < 16_384 { pairs.max(1) } else { 4 };

    pool.parallel_chunks(pairs, chunk, |p0, p1| {
        let r0 = p0 * 2;
        let r1 = (p1 * 2).min(m);
        unsafe {
            let gm = std::slice::from_raw_parts(g_ptr as *const f32, d);
            let bt = std::slice::from_raw_parts(b_ptr as *const f32, d);
            for r in r0..r1 {
                let lr = std::slice::from_raw_parts((l_ptr as *const f32).add(r * d), d);
                let rr = std::slice::from_raw_parts((r_ptr as *const f32).add(r * d), d);
                let orow = std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(r * d), d);
                gelu_add_row(lr, rr, orow);
                layer_norm_row_inplace(orow, gm, bt, eps);
                let sr = std::slice::from_raw_parts_mut((s_ptr as *mut f32).add(r * bpr), bpr);
                let qr = std::slice::from_raw_parts_mut((q_ptr as *mut i8).add(r * d), d);
                quantize_row_q8(orow, sr, qr);
            }
            if i8mm {
                let q_all = std::slice::from_raw_parts(q_ptr as *const i8, m * d);
                let qi_all = std::slice::from_raw_parts_mut(qi_ptr as *mut i8, pairs * 2 * d);
                pack_act_pairs_i8mm(q_all, qi_all, m, d, bpr, r0, r1);
            }
        }
    });
}

/// Tabelas RoPE `(max_len, head_dim/2)`: `cos/sin(pos * theta^(-2i/head_dim))`, calculadas em f64.
pub struct Rope {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
}

impl Rope {
    pub fn new(max_len: usize, head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let inv: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64))
            .collect();
        let angles = (0..max_len).flat_map(|p| inv.iter().map(move |f| p as f64 * f));
        let (cos, sin): (Vec<f32>, Vec<f32>) =
            angles.map(|a| (a.cos() as f32, a.sin() as f32)).unzip();
        Self { cos, sin, half }
    }

    /// Aplica RoPE a `Q` e `K` e transpoe `qkv (T, 3*H)` -> `q_hm, k_hm, v_hm (heads, T, hd)`
    /// contiguos por cabeca em 1 unica passada e 1 unica barreira.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_qkv_to_head_major(
        &self,
        qkv: &[f32],
        pos: &[u32],
        heads: usize,
        q_hm: &mut [f32],
        k_hm: &mut [f32],
        v_hm: &mut [f32],
        pool: &ThreadPool,
    ) {
        let hd = 2 * self.half;
        let dim = heads * hd;
        let stride = 3 * dim;
        let t = pos.len();
        let half = self.half;

        let qkv_ptr = qkv.as_ptr() as usize;
        let q_ptr = q_hm.as_mut_ptr() as usize;
        let k_ptr = k_hm.as_mut_ptr() as usize;
        let v_ptr = v_hm.as_mut_ptr() as usize;
        let chunk = if t * dim < 16_384 { t.max(1) } else { 16 };

        pool.parallel_chunks(t, chunk, |r0, r1| {
            // SAFETY: cada token `r` em [r0..r1) escreve em posicoes disjuntas `h*t*hd + r*hd`.
            unsafe {
                for (r, &pos_r) in pos.iter().enumerate().take(r1).skip(r0) {
                    let p = pos_r as usize;
                    let c = &self.cos[p * half..p * half + half];
                    let s = &self.sin[p * half..p * half + half];
                    let row = (qkv_ptr as *const f32).add(r * stride);
                    for h in 0..heads {
                        let dst_off = (h * t + r) * hd;
                        let q_src = std::slice::from_raw_parts(row.add(h * hd), hd);
                        let k_src = std::slice::from_raw_parts(row.add(dim + h * hd), hd);
                        let v_src = std::slice::from_raw_parts(row.add(2 * dim + h * hd), hd);

                        let q_dst =
                            std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(dst_off), hd);
                        let k_dst =
                            std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(dst_off), hd);
                        let v_dst =
                            std::slice::from_raw_parts_mut((v_ptr as *mut f32).add(dst_off), hd);

                        for j in 0..half {
                            let (qa, qb) = (q_src[j], q_src[j + half]);
                            q_dst[j] = qa * c[j] - qb * s[j];
                            q_dst[j + half] = qa * s[j] + qb * c[j];
                            let (ka, kb) = (k_src[j], k_src[j + half]);
                            k_dst[j] = ka * c[j] - kb * s[j];
                            k_dst[j + half] = ka * s[j] + kb * c[j];
                        }
                        v_dst.copy_from_slice(v_src);
                    }
                }
            }
        });
    }
}

// ============================================================================
// Atencao streaming head-major contigua 4x4 + exp vetorial (T-R3.2 / T-R3.4)
// ============================================================================

const ATTN_TILE_KV: usize = 64;

/// Calcula 4x4 produtos escalares `scores[0..4][t..t+4]` para 4 queries x 4 chaves contiguas (`hd` floats).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn qk_4x4_neon(
    q: [*const f32; 4],
    k: [*const f32; 4],
    hd: usize,
    scale: f32,
    scores: &mut [[f32; ATTN_TILE_KV]; 4],
    t_off: usize,
) {
    use std::arch::aarch64::*;
    let vscale = vdupq_n_f32(scale);
    let mut a = [[vdupq_n_f32(0.0); 4]; 4];
    let mut c = 0;
    while c + 4 <= hd {
        let q0 = vld1q_f32(q[0].add(c));
        let q1 = vld1q_f32(q[1].add(c));
        let q2 = vld1q_f32(q[2].add(c));
        let q3 = vld1q_f32(q[3].add(c));

        let k0 = vld1q_f32(k[0].add(c));
        a[0][0] = vfmaq_f32(a[0][0], q0, k0);
        a[1][0] = vfmaq_f32(a[1][0], q1, k0);
        a[2][0] = vfmaq_f32(a[2][0], q2, k0);
        a[3][0] = vfmaq_f32(a[3][0], q3, k0);

        let k1 = vld1q_f32(k[1].add(c));
        a[0][1] = vfmaq_f32(a[0][1], q0, k1);
        a[1][1] = vfmaq_f32(a[1][1], q1, k1);
        a[2][1] = vfmaq_f32(a[2][1], q2, k1);
        a[3][1] = vfmaq_f32(a[3][1], q3, k1);

        let k2 = vld1q_f32(k[2].add(c));
        a[0][2] = vfmaq_f32(a[0][2], q0, k2);
        a[1][2] = vfmaq_f32(a[1][2], q1, k2);
        a[2][2] = vfmaq_f32(a[2][2], q2, k2);
        a[3][2] = vfmaq_f32(a[3][2], q3, k2);

        let k3 = vld1q_f32(k[3].add(c));
        a[0][3] = vfmaq_f32(a[0][3], q0, k3);
        a[1][3] = vfmaq_f32(a[1][3], q1, k3);
        a[2][3] = vfmaq_f32(a[2][3], q2, k3);
        a[3][3] = vfmaq_f32(a[3][3], q3, k3);
        c += 4;
    }
    for ri in 0..4 {
        let s = vmulq_f32(
            vpaddq_f32(
                vpaddq_f32(a[ri][0], a[ri][1]),
                vpaddq_f32(a[ri][2], a[ri][3]),
            ),
            vscale,
        );
        vst1q_f32(scores[ri].as_mut_ptr().add(t_off), s);
    }
}

/// Calcula 2x4 produtos escalares `scores` em AVX2+FMA (8 acumuladores YMM, zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn qk_2x4_avx2(
    q0: *const f32,
    q1: *const f32,
    k: [*const f32; 4],
    hd: usize,
    scale: f32,
    s0: *mut f32,
    s1: *mut f32,
) {
    use std::arch::x86_64::*;
    let (mut a00, mut a01, mut a02, mut a03) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let (mut a10, mut a11, mut a12, mut a13) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut c = 0;
    while c + 8 <= hd {
        let vq0 = _mm256_loadu_ps(q0.add(c));
        let vq1 = _mm256_loadu_ps(q1.add(c));
        let vk0 = _mm256_loadu_ps(k[0].add(c));
        a00 = _mm256_fmadd_ps(vq0, vk0, a00);
        a10 = _mm256_fmadd_ps(vq1, vk0, a10);
        let vk1 = _mm256_loadu_ps(k[1].add(c));
        a01 = _mm256_fmadd_ps(vq0, vk1, a01);
        a11 = _mm256_fmadd_ps(vq1, vk1, a11);
        let vk2 = _mm256_loadu_ps(k[2].add(c));
        a02 = _mm256_fmadd_ps(vq0, vk2, a02);
        a12 = _mm256_fmadd_ps(vq1, vk2, a12);
        let vk3 = _mm256_loadu_ps(k[3].add(c));
        a03 = _mm256_fmadd_ps(vq0, vk3, a03);
        a13 = _mm256_fmadd_ps(vq1, vk3, a13);
        c += 8;
    }
    let vscale = _mm_set1_ps(scale);
    _mm_storeu_ps(s0, _mm_mul_ps(hsum4_f32x8(a00, a01, a02, a03), vscale));
    _mm_storeu_ps(s1, _mm_mul_ps(hsum4_f32x8(a10, a11, a12, a13), vscale));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sub_max_inplace_avx2(scores: &mut [f32], m: f32) -> f32 {
    use std::arch::x86_64::*;
    let len = scores.len();
    let vm = _mm256_set1_ps(m);
    let mut vsum = _mm256_setzero_ps();
    let p = scores.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= len {
        let e = fast_exp_f32x8_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vm));
        _mm256_storeu_ps(p.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = hsum_f32x8(vsum);
    while i < len {
        let e = fast_exp_f32(*p.add(i) - m);
        *p.add(i) = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Acumula `acc[0..nr][0..hd] += p[0..nr] * vh[0..hd]` em AVX2+FMA carregando `vh` uma unica vez.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn pv_4x_avx2(
    acc: &mut [[f32; 128]; 4],
    nr: usize,
    ps: [f32; 4],
    vh: *const f32,
    hd: usize,
) {
    use std::arch::x86_64::*;
    let (p0, p1, p2, p3) = (
        _mm256_set1_ps(ps[0]),
        _mm256_set1_ps(ps[1]),
        _mm256_set1_ps(ps[2]),
        _mm256_set1_ps(ps[3]),
    );
    let mut c = 0;
    if nr == 4 {
        let (a0, a1, a2, a3) = (
            acc[0].as_mut_ptr(),
            acc[1].as_mut_ptr(),
            acc[2].as_mut_ptr(),
            acc[3].as_mut_ptr(),
        );
        while c + 8 <= hd {
            let v = _mm256_loadu_ps(vh.add(c));
            _mm256_storeu_ps(
                a0.add(c),
                _mm256_fmadd_ps(v, p0, _mm256_loadu_ps(a0.add(c))),
            );
            _mm256_storeu_ps(
                a1.add(c),
                _mm256_fmadd_ps(v, p1, _mm256_loadu_ps(a1.add(c))),
            );
            _mm256_storeu_ps(
                a2.add(c),
                _mm256_fmadd_ps(v, p2, _mm256_loadu_ps(a2.add(c))),
            );
            _mm256_storeu_ps(
                a3.add(c),
                _mm256_fmadd_ps(v, p3, _mm256_loadu_ps(a3.add(c))),
            );
            c += 8;
        }
    } else {
        while c + 8 <= hd {
            let v = _mm256_loadu_ps(vh.add(c));
            for (ri, &p) in ps.iter().enumerate().take(nr) {
                let ap = acc[ri].as_mut_ptr().add(c);
                _mm256_storeu_ps(
                    ap,
                    _mm256_fmadd_ps(v, _mm256_set1_ps(p), _mm256_loadu_ps(ap)),
                );
            }
            c += 8;
        }
    }
    while c < hd {
        let v = *vh.add(c);
        for ri in 0..nr {
            acc[ri][c] += ps[ri] * v;
        }
        c += 1;
    }
}

/// Aplica `exp(scores[0..len] - m)` in-place (vetorizado em NEON ou AVX2+FMA) e retorna a soma `sum_p`.
#[inline]
fn exp_sub_max_inplace(scores: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON obrigatorio em aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let len = scores.len();
        let vm = vdupq_n_f32(m);
        let mut vsum = vdupq_n_f32(0.0);
        let p = scores.as_mut_ptr();
        let mut i = 0;
        while i + 4 <= len {
            let e = fast_exp_f32x4_neon(vsubq_f32(vld1q_f32(p.add(i)), vm));
            vst1q_f32(p.add(i), e);
            vsum = vaddq_f32(vsum, e);
            i += 4;
        }
        let mut sum = vaddvq_f32(vsum);
        while i < len {
            let e = fast_exp_f32(*p.add(i) - m);
            *p.add(i) = e;
            sum += e;
            i += 1;
        }
        sum
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2 e fma verificados em runtime.
            return unsafe { exp_sub_max_inplace_avx2(scores, m) };
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            let e = fast_exp_f32(*s - m);
            *s = e;
            sum += e;
        }
        sum
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            let e = fast_exp_f32(*s - m);
            *s = e;
            sum += e;
        }
        sum
    }
}

/// Acumula `acc[0..nr][0..hd] += p[0..nr] * vh[0..hd]` carregando `vh` uma unica vez em registradores.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn pv_4x_neon(
    acc: &mut [[f32; 128]; 4],
    nr: usize,
    ps: [f32; 4],
    vh: *const f32,
    hd: usize,
) {
    use std::arch::aarch64::*;
    let (p0, p1, p2, p3) = (
        vdupq_n_f32(ps[0]),
        vdupq_n_f32(ps[1]),
        vdupq_n_f32(ps[2]),
        vdupq_n_f32(ps[3]),
    );
    let mut c = 0;
    if nr == 4 {
        let (a0, a1, a2, a3) = (
            acc[0].as_mut_ptr(),
            acc[1].as_mut_ptr(),
            acc[2].as_mut_ptr(),
            acc[3].as_mut_ptr(),
        );
        while c + 4 <= hd {
            let v = vld1q_f32(vh.add(c));
            vst1q_f32(a0.add(c), vfmaq_f32(vld1q_f32(a0.add(c)), v, p0));
            vst1q_f32(a1.add(c), vfmaq_f32(vld1q_f32(a1.add(c)), v, p1));
            vst1q_f32(a2.add(c), vfmaq_f32(vld1q_f32(a2.add(c)), v, p2));
            vst1q_f32(a3.add(c), vfmaq_f32(vld1q_f32(a3.add(c)), v, p3));
            c += 4;
        }
    } else {
        while c + 4 <= hd {
            let v = vld1q_f32(vh.add(c));
            for (ri, &p) in ps.iter().enumerate().take(nr) {
                let ap = acc[ri].as_mut_ptr().add(c);
                vst1q_f32(ap, vfmaq_f32(vld1q_f32(ap), v, vdupq_n_f32(p)));
            }
            c += 4;
        }
    }
    while c < hd {
        let v = *vh.add(c);
        for ri in 0..nr {
            acc[ri][c] += ps[ri] * v;
        }
        c += 1;
    }
}

/// Atencao bidirecional varlen streaming sobre `q_hm, k_hm, v_hm (heads, T, hd)` contiguos:
/// - Zero alocacao, memoria `O(1)` por thread mesmo em `8.192` tokens.
/// - Escalonamento dinamico por blocos de 4 queries; unifica local (`w=128`) e global.
/// - Escreve saida diretamente em `out (T, heads * hd)` pronta para `wo`.
pub fn attention_streaming_hm(
    (q_hm, k_hm, v_hm): (&[f32], &[f32], &[f32]),
    cu: &[u32],
    heads: usize,
    half_window: Option<usize>,
    out: &mut [f32],
    pool: &ThreadPool,
) {
    let t = cu[cu.len() - 1] as usize;
    if t == 0 {
        return;
    }
    let dim = out.len() / t;
    let hd = dim / heads;
    assert!(hd <= 128, "attention_streaming_hm suporta head_dim <= 128");
    let scale = 1.0 / (hd as f32).sqrt();

    let total_doc_blocks: usize = cu
        .windows(2)
        .map(|w| ((w[1] - w[0]) as usize).div_ceil(4))
        .sum();
    let n_jobs = total_doc_blocks * heads;
    let chunk_jobs = (n_jobs / (pool.num_threads() * 8)).clamp(1, 8);
    let o_ptr = out.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    pool.parallel_chunks(n_jobs, chunk_jobs, |j0, j1| {
        let mut scores = [[0f32; ATTN_TILE_KV]; 4];
        let mut acc = [[0f32; 128]; 4];

        for job in j0..j1 {
            let h = job / total_doc_blocks;
            let mut blk = job % total_doc_blocks;
            let (mut s, mut e) = (0usize, 0usize);
            for w in cu.windows(2) {
                let (ds, de) = (w[0] as usize, w[1] as usize);
                let db = (de - ds).div_ceil(4);
                if blk < db {
                    s = ds;
                    e = de;
                    break;
                }
                blk -= db;
            }
            let r0 = s + blk * 4;
            let r1 = (r0 + 4).min(e);
            let nr = r1 - r0;

            let q_head = &q_hm[h * t * hd..(h + 1) * t * hd];
            let k_head = &k_hm[h * t * hd..(h + 1) * t * hd];
            let v_head = &v_hm[h * t * hd..(h + 1) * t * hd];

            let (kv_lo, kv_hi) = half_window.map_or((s, e), |w| {
                (s.max(r0.saturating_sub(w)), e.min((r1 - 1) + w + 1))
            });
            let (inner_lo, inner_hi) = half_window.map_or((s, e), |w| {
                (s.max((r1 - 1).saturating_sub(w)), e.min(r0 + w + 1))
            });

            let mut m = [f32::NEG_INFINITY; 4];
            let mut l = [0.0f32; 4];
            for a in acc.iter_mut().take(nr) {
                a[..hd].fill(0.0);
            }

            let mut jb = kv_lo;
            while jb < kv_hi {
                let je = (jb + ATTN_TILE_KV).min(kv_hi);
                let len = je - jb;

                // 1) Q @ K^T (4x4 NEON ou 2x4 AVX2+FMA; fallback dot_f32)
                let mut ti = 0;
                #[cfg(target_arch = "aarch64")]
                if nr == 4 && hd.is_multiple_of(4) {
                    let q_ptrs = [
                        q_head[r0 * hd..].as_ptr(),
                        q_head[(r0 + 1) * hd..].as_ptr(),
                        q_head[(r0 + 2) * hd..].as_ptr(),
                        q_head[(r0 + 3) * hd..].as_ptr(),
                    ];
                    while ti + 4 <= len {
                        let j = jb + ti;
                        let k_ptrs = [
                            k_head[j * hd..].as_ptr(),
                            k_head[(j + 1) * hd..].as_ptr(),
                            k_head[(j + 2) * hd..].as_ptr(),
                            k_head[(j + 3) * hd..].as_ptr(),
                        ];
                        // SAFETY: NEON obrigatorio em aarch64 e ponteiros validos em q_head/k_head.
                        unsafe { qk_4x4_neon(q_ptrs, k_ptrs, hd, scale, &mut scores, ti) };
                        ti += 4;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if has_avx2_fma && nr >= 2 && hd.is_multiple_of(8) {
                    let q0 = q_head[r0 * hd..].as_ptr();
                    let q1 = q_head[(r0 + 1) * hd..].as_ptr();
                    let q2 = if nr >= 3 {
                        q_head[(r0 + 2) * hd..].as_ptr()
                    } else {
                        q0
                    };
                    let q3 = if nr == 4 {
                        q_head[(r0 + 3) * hd..].as_ptr()
                    } else {
                        q0
                    };
                    while ti + 4 <= len {
                        let j = jb + ti;
                        let k_ptrs = [
                            k_head[j * hd..].as_ptr(),
                            k_head[(j + 1) * hd..].as_ptr(),
                            k_head[(j + 2) * hd..].as_ptr(),
                            k_head[(j + 3) * hd..].as_ptr(),
                        ];
                        // SAFETY: avx2 e fma verificados em runtime e ponteiros validos em q_head/k_head.
                        unsafe {
                            qk_2x4_avx2(
                                q0,
                                q1,
                                k_ptrs,
                                hd,
                                scale,
                                scores[0].as_mut_ptr().add(ti),
                                scores[1].as_mut_ptr().add(ti),
                            );
                            if nr == 4 {
                                qk_2x4_avx2(
                                    q2,
                                    q3,
                                    k_ptrs,
                                    hd,
                                    scale,
                                    scores[2].as_mut_ptr().add(ti),
                                    scores[3].as_mut_ptr().add(ti),
                                );
                            } else if nr == 3 {
                                let q2s = &q_head[(r0 + 2) * hd..(r0 + 3) * hd];
                                for ki in 0..4 {
                                    let ks = &k_head[(j + ki) * hd..(j + ki + 1) * hd];
                                    scores[2][ti + ki] = dot_f32_avx2(q2s, ks) * scale;
                                }
                            }
                        }
                        ti += 4;
                    }
                }
                while ti < len {
                    let j = jb + ti;
                    let kh = &k_head[j * hd..(j + 1) * hd];
                    for ri in 0..nr {
                        let qh = &q_head[(r0 + ri) * hd..(r0 + ri + 1) * hd];
                        scores[ri][ti] = dot_f32(qh, kh) * scale;
                    }
                    ti += 1;
                }

                // Mascara apenas nas bordas de janela local (3 chaves no maximo)
                if let Some(w) = half_window {
                    if jb < inner_lo || je > inner_hi {
                        for (t_i, j) in (jb..je).enumerate() {
                            for (ri, srow) in scores.iter_mut().enumerate().take(nr) {
                                if (r0 + ri).abs_diff(j) > w {
                                    srow[t_i] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                }

                // 2) Online-softmax vetorizado (exp_f32x4 / exp_f32x8)
                for ri in 0..nr {
                    let sc = &mut scores[ri][..len];
                    let tile_max = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let new_m = m[ri].max(tile_max);
                    if m[ri].is_finite() && new_m > m[ri] {
                        let alpha = fast_exp_f32(m[ri] - new_m);
                        l[ri] *= alpha;
                        scale_f32(&mut acc[ri][..hd], alpha);
                    }
                    m[ri] = new_m;
                    l[ri] += exp_sub_max_inplace(sc, new_m);
                }

                // 3) P @ V: carrega cada linha contigua de V uma vez para as 4 queries
                for (t_i, j) in (jb..je).enumerate() {
                    let ps = [
                        scores[0][t_i],
                        scores[1][t_i],
                        scores[2][t_i],
                        scores[3][t_i],
                    ];
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON obrigatorio em aarch64.
                    unsafe {
                        pv_4x_neon(&mut acc, nr, ps, v_head[j * hd..].as_ptr(), hd);
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        if has_avx2_fma {
                            // SAFETY: avx2 e fma verificados em runtime.
                            unsafe {
                                pv_4x_avx2(&mut acc, nr, ps, v_head[j * hd..].as_ptr(), hd);
                            }
                        } else {
                            let vh = &v_head[j * hd..(j + 1) * hd];
                            for ri in 0..nr {
                                axpy_f32(&mut acc[ri][..hd], ps[ri], vh);
                            }
                        }
                    }
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    {
                        let vh = &v_head[j * hd..(j + 1) * hd];
                        for ri in 0..nr {
                            axpy_f32(&mut acc[ri][..hd], ps[ri], vh);
                        }
                    }
                }
                jb = je;
            }

            // 4) Normaliza e escreve em layout token-major `out[r * dim + h * hd .. +hd]`
            for ri in 0..nr {
                let inv_l = 1.0 / l[ri];
                // SAFETY: cada job cobre `(r0..r1, h)` exclusivos em `out`.
                let oh = unsafe {
                    std::slice::from_raw_parts_mut(
                        (o_ptr as *mut f32).add((r0 + ri) * dim + h * hd),
                        hd,
                    )
                };
                for (o, &a) in oh.iter_mut().zip(&acc[ri][..hd]) {
                    *o = a * inv_l;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_and_gelu_match_reference() {
        for &x in &[
            -80.0f32, -20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 20.0, 80.0,
        ] {
            let got = fast_exp_f32(x);
            let want = f64::from(x).exp() as f32;
            let rel = (got - want).abs() / want.max(1e-30);
            assert!(rel < 1e-6, "fast_exp({x}): got={got} want={want} rel={rel}");
        }
        assert_eq!(fast_exp_f32(-100.0), 0.0);
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((gelu(-1.0) + 0.158_655_25).abs() < 1e-6);

        let g_in = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 5.0];
        let u_in = [1.0f32; 8];
        let mut out = [0.0f32; 8];
        geglu_row(&g_in, &u_in, &mut out);
        for i in 0..8 {
            assert!((out[i] - gelu(g_in[i])).abs() < 2e-6, "geglu_row[{i}]");
        }

        // Cobre gelu_row e gelu_add_row SIMD (NEON/AVX2) com cauda nao multipla de 8
        let v_in: Vec<f32> = (0..19).map(|i| (i as f32 - 9.0) * 0.65).collect();
        let v_res: Vec<f32> = (0..19).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let mut v_out = vec![0.0f32; 19];
        gelu_row(&v_in, &mut v_out);
        for i in 0..19 {
            assert!((v_out[i] - gelu(v_in[i])).abs() < 2e-6, "gelu_row[{i}]");
        }
        gelu_add_row(&v_in, &v_res, &mut v_out);
        for i in 0..19 {
            assert!(
                (v_out[i] - (gelu(v_in[i]) + v_res[i])).abs() < 2e-6,
                "gelu_add_row[{i}]"
            );
        }
    }

    #[test]
    fn linear_f32_matches_naive_across_shapes_and_tails() {
        let pool = ThreadPool::new(4);
        for (m, k, n) in [(1, 19, 7), (3, 32, 12), (13, 19, 7), (37, 64, 35)] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) / 5.0)
                .collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i * 5 % 11) as f32 - 5.0) / 4.0)
                .collect();
            let b: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
            let mut out = vec![0.0; m * n];
            linear(&x, &w, Some(&b), k, n, &mut out, &pool);
            for r in 0..m {
                for j in 0..n {
                    let want: f32 = (0..k).map(|c| x[r * k + c] * w[j * k + c]).sum::<f32>() + b[j];
                    assert!((out[r * n + j] - want).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn linear_q8_all_layouts_match_scalar_and_f32() {
        let pool = ThreadPool::new(4);
        for (m, k, n) in [(1, 64, 16), (3, 128, 36), (17, 128, 64), (33, 256, 72)] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                .collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.02).collect();

            let mut ref_out = vec![0.0; m * n];
            linear(&x, &w, Some(&b), k, n, &mut ref_out, &pool);

            let mut aq = ActQ8::default();
            quantize_activations_q8(&x, k, &mut aq, &pool);

            for layout in [Q8Layout::RowMajor, Q8Layout::Packed4, Q8Layout::Packed4I8mm] {
                let wq8 = Q8Matrix::from_f32_with_layout(&w, n, k, layout);
                let mut got = vec![0.0; m * n];
                linear_q8(&aq, &wq8, Some(&b), &mut got, &pool);
                let mut want_sc = vec![0.0; m * n];
                gemm_q8_scalar(&aq, &wq8, Some(&b), &mut want_sc, 0, n);
                let diff = got
                    .iter()
                    .zip(&want_sc)
                    .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                assert!(
                    diff < 1e-4,
                    "layout {layout:?} ({m},{k},{n}) SIMD != scalar: {diff}"
                );
                let dot: f32 = got.iter().zip(&ref_out).map(|(a, b)| a * b).sum();
                let n1 = got.iter().map(|a| a * a).sum::<f32>().sqrt();
                let n2 = ref_out.iter().map(|a| a * a).sum::<f32>().sqrt();
                assert!(dot / (n1 * n2) > 0.999_5);
            }
        }
    }

    #[test]
    fn fused_norm_and_geglu_match_unfused() {
        let pool = ThreadPool::new(4);
        let (m, d) = (11, 64);
        let mut h: Vec<f32> = (0..m * d).map(|i| ((i as f32) * 0.17).sin()).collect();
        let proj: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.23).cos() * 0.3)
            .collect();
        let wt: Vec<f32> = (0..d).map(|i| 0.8 + 0.01 * i as f32).collect();

        let mut h_ref: Vec<f32> = h.iter().zip(&proj).map(|(a, b)| a + b).collect();
        let mut xn_ref = vec![0f32; m * d];
        rms_norm(&h_ref, &wt, 1e-6, &mut xn_ref, &pool);

        let mut xn_fused = vec![0f32; m * d];
        let mut aq_fused = ActQ8::default();
        add_rms_norm_q8(
            &mut h,
            Some(&proj),
            &wt,
            1e-6,
            &mut xn_fused,
            Some(&mut aq_fused),
            &pool,
        );

        assert_eq!(h, h_ref);
        for (a, b) in xn_fused.iter().zip(&xn_ref) {
            assert!((a - b).abs() < 1e-6);
        }
        let mut aq_ref = ActQ8::default();
        quantize_activations_q8(&xn_ref, d, &mut aq_ref, &pool);
        assert_eq!(aq_fused.quants[..m * d], aq_ref.quants[..m * d]);
        h_ref.clear();
    }

    #[test]
    fn attention_streaming_hm_matches_dense_reference_local_and_global() {
        let pool = ThreadPool::new(4);
        let (t, heads, hd) = (145, 2, 16);
        let dim = heads * hd;
        let cu = [0u32, 73, 145];
        let g = |s: usize| -> Vec<f32> {
            (0..t * dim)
                .map(|i| (((i * s) % 19) as f32 - 9.0) / 5.0)
                .collect()
        };
        let (q_tm, k_tm, v_tm) = (g(3), g(5), g(7));
        // Converte para head-major (heads, T, hd)
        let to_hm = |src: &[f32]| -> Vec<f32> {
            let mut dst = vec![0f32; t * dim];
            for r in 0..t {
                for h in 0..heads {
                    dst[(h * t + r) * hd..(h * t + r + 1) * hd]
                        .copy_from_slice(&src[r * dim + h * hd..r * dim + (h + 1) * hd]);
                }
            }
            dst
        };
        let (q_hm, k_hm, v_hm) = (to_hm(&q_tm), to_hm(&k_tm), to_hm(&v_tm));
        for hw in [None, Some(1), Some(64)] {
            let mut out = vec![0.0; t * dim];
            attention_streaming_hm((&q_hm, &k_hm, &v_hm), &cu, heads, hw, &mut out, &pool);
            for r in [0usize, 35, 64, 72, 73, 100, 144] {
                let d = usize::from(r >= 73);
                let (s, e) = (cu[d] as usize, cu[d + 1] as usize);
                for h in 0..heads {
                    let ok =
                        |j: usize| (s..e).contains(&j) && hw.is_none_or(|w| r.abs_diff(j) <= w);
                    let sc: Vec<f64> = (0..t)
                        .map(|j| {
                            (0..hd)
                                .map(|c| {
                                    f64::from(q_tm[r * dim + h * hd + c])
                                        * f64::from(k_tm[j * dim + h * hd + c])
                                })
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let m = (0..t)
                        .filter(|&j| ok(j))
                        .map(|j| sc[j])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = (0..t).filter(|&j| ok(j)).map(|j| (sc[j] - m).exp()).sum();
                    for c in 0..hd {
                        let want: f64 = (0..t)
                            .filter(|&j| ok(j))
                            .map(|j| (sc[j] - m).exp() / z * f64::from(v_tm[j * dim + h * hd + c]))
                            .sum();
                        assert!(
                            (f64::from(out[r * dim + h * hd + c]) - want).abs() < 1e-5,
                            "hw={hw:?} r={r} h={h} c={c}: got {} want {want}",
                            out[r * dim + h * hd + c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn linear_q8_per_row_and_mrl_cols_match_scalar_and_f32() {
        use crate::weights::f32_to_f16;
        let pool = ThreadPool::new(4);
        for (m, k, n, n_out) in [
            (1, 64, 28, 28),
            (1, 64, 28, 20),
            (1, 64, 12, 12),
            (1, 640, 768, 768),
            (1, 768, 768, 256),
            (1, 2560, 768, 768),
            (2, 2560, 768, 384),
            (7, 768, 768, 512),
            (16, 640, 256, 256),
        ] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).sin()).collect();
            let w_q: Vec<i8> = (0..n * k)
                .map(|i| ((i as i32 * 37 + 13) % 255 - 127) as i8)
                .collect();
            let w_sc: Vec<u16> = (0..n)
                .map(|r| f32_to_f16(0.004 + (r % 19) as f32 * 0.0005))
                .collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 - 30.0) * 0.01).collect();

            // Referencia F32 a partir do peso desquantizado exato
            let w_f32: Vec<f32> = (0..n)
                .flat_map(|r| {
                    let s = f16_to_f32(w_sc[r]);
                    w_q[r * k..(r + 1) * k]
                        .iter()
                        .map(move |&q| f32::from(q) * s)
                })
                .collect();
            let mut ref_full = vec![0.0; m * n];
            linear(&x, &w_f32, Some(&b), k, n, &mut ref_full, &pool);

            let mut aq = ActQ8::default();
            quantize_activations_q8(&x, k, &mut aq, &pool);

            for layout in [Q8Layout::RowMajor, Q8Layout::Packed4, Q8Layout::Packed4I8mm] {
                let wq8 = Q8Matrix::from_per_row_i8_with_layout(&w_q, &w_sc, n, k, layout);
                let mut got = vec![-999.0f32; m * n];
                linear_q8_cols(&aq, &wq8, Some(&b), n_out, &mut got, &pool);
                let mut want_sc = vec![-999.0f32; m * n];
                gemm_q8_scalar(&aq, &wq8, Some(&b), &mut want_sc, 0, n_out);

                let mut dot = 0.0f32;
                let mut n1 = 0.0f32;
                let mut n2 = 0.0f32;
                for r in 0..m {
                    for j in 0..n_out {
                        let g = got[r * n + j];
                        let s = want_sc[r * n + j];
                        let rf = ref_full[r * n + j];
                        assert!(
                            (g - s).abs() < 1e-3,
                            "per_row {layout:?} ({m},{k},{n},n_out={n_out}) SIMD != scalar: {g} vs {s}"
                        );
                        dot += g * rf;
                        n1 += g * g;
                        n2 += rf * rf;
                    }
                    // Colunas fora do corte MRL nao devem ter sido tocadas
                    for j in n_out..n {
                        assert_eq!(got[r * n + j], -999.0);
                    }
                }
                let cos = dot / (n1.sqrt() * n2.sqrt());
                assert!(
                    cos > 0.999_5,
                    "per_row {layout:?} ({m},{k},{n},n_out={n_out}) cos={cos}"
                );
            }
        }
    }

    #[test]
    fn fused_dan_ops_match_unfused_reference() {
        let pool = ThreadPool::new(4);
        let (m, d) = (9, 64);
        let lin: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.19).sin() * 2.0)
            .collect();
        let res: Vec<f32> = (0..m * d)
            .map(|i| ((i as f32) * 0.27).cos() * 0.7)
            .collect();
        let gamma: Vec<f32> = (0..d).map(|i| 0.9 + 0.005 * i as f32).collect();
        let beta: Vec<f32> = (0..d).map(|i| -0.1 + 0.003 * i as f32).collect();
        let eps = 1e-5f32;

        let ln_ref = |src: &[f32]| -> Vec<f32> {
            let mut o = src.to_vec();
            for row in o.chunks_exact_mut(d) {
                let mean = row.iter().sum::<f32>() / d as f32;
                let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for ((v, &g), &b) in row.iter_mut().zip(&gamma).zip(&beta) {
                    *v = (*v - mean) * inv * g + b;
                }
            }
            o
        };

        // 1) layer_norm_q8
        let mut out = vec![0.0; m * d];
        let mut aq = ActQ8::default();
        layer_norm_q8(&lin, &gamma, &beta, eps, &mut out, &mut aq, &pool);
        let want = ln_ref(&lin);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
        let mut aq_ref = ActQ8::default();
        quantize_activations_q8(&want, d, &mut aq_ref, &pool);
        assert_eq!(aq.quants[..m * d], aq_ref.quants[..m * d]);

        // 2) add_layer_norm_q8
        add_layer_norm_q8(
            &lin,
            Some(&res),
            &gamma,
            &beta,
            eps,
            &mut out,
            &mut aq,
            &pool,
        );
        let added: Vec<f32> = lin.iter().zip(&res).map(|(a, b)| a + b).collect();
        let want = ln_ref(&added);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }

        // 3) gelu_q8 e gelu_to_q8 (sem buffer f32 intermediario)
        gelu_q8(&lin, d, &mut out, &mut aq, &pool);
        let want: Vec<f32> = lin.iter().map(|&v| gelu(v)).collect();
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
        let mut aq_direct = ActQ8::default();
        gelu_to_q8(&lin, d, &mut aq_direct, &pool);
        assert_eq!(aq_direct.quants[..m * d], aq.quants[..m * d]);
        assert_eq!(
            aq_direct.scales[..m * aq.blocks_per_row],
            aq.scales[..m * aq.blocks_per_row]
        );

        // 4) gelu_add_q8
        gelu_add_q8(&lin, &res, d, &mut out, &mut aq, &pool);
        let ga: Vec<f32> = lin.iter().zip(&res).map(|(&a, &b)| gelu(a) + b).collect();
        for (a, b) in out.iter().zip(&ga) {
            assert!((a - b).abs() < 1e-5);
        }

        // 5) gelu_add_layer_norm_q8
        gelu_add_layer_norm_q8(&lin, &res, &gamma, &beta, eps, &mut out, &mut aq, &pool);
        let want = ln_ref(&ga);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5);
        }
        quantize_activations_q8(&want, d, &mut aq_ref, &pool);
        assert_eq!(aq.quants[..m * d], aq_ref.quants[..m * d]);

        // 6) layer_norm_row_inplace SIMD em dim real (768) e cauda nao multipla de 16 (37)
        for dim_t in [37usize, 768] {
            let mut row: Vec<f32> = (0..dim_t)
                .map(|i| ((i as f32) * 0.17).sin() * 3.0)
                .collect();
            let g: Vec<f32> = (0..dim_t).map(|i| 0.8 + 0.002 * i as f32).collect();
            let b: Vec<f32> = (0..dim_t).map(|i| -0.2 + 0.001 * i as f32).collect();
            let mean = row.iter().sum::<f32>() / dim_t as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim_t as f32;
            let inv = 1.0 / (var + eps).sqrt();
            let want_r: Vec<f32> = row
                .iter()
                .zip(&g)
                .zip(&b)
                .map(|((&v, &gv), &bv)| (v - mean) * inv * gv + bv)
                .collect();
            layer_norm_row_inplace(&mut row, &g, &b, eps);
            for (got_v, want_v) in row.iter().zip(&want_r) {
                assert!(
                    (got_v - want_v).abs() < 1e-5,
                    "ln dim={dim_t}: {got_v} vs {want_v}"
                );
            }
        }
    }

    #[test]
    fn quantize_scale_and_exp_simd_match_reference() {
        // 3 blocos de 32: misto, todo-zero e extremos negativos/positivos
        let mut x = vec![0.0f32; 96];
        for i in 0..32 {
            x[i] = ((i as f32) - 15.5) * 0.13;
        }
        // bloco 1 fica 0.0
        for i in 64..96 {
            x[i] = if i % 2 == 0 { -7.5 } else { 7.5 };
        }
        let mut s = vec![0.0f32; 3];
        let mut q = vec![0i8; 96];
        quantize_row_q8(&x, &mut s, &mut q);
        for b in 0..3 {
            let blk = &x[b * 32..(b + 1) * 32];
            let max_abs = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let want_d = max_abs / 127.0;
            assert!((s[b] - want_d).abs() < 1e-6, "scale[{b}]");
            let inv = if want_d > 0.0 { 1.0 / want_d } else { 0.0 };
            for i in 0..32 {
                let want_q = (blk[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                assert!(
                    (i32::from(q[b * 32 + i]) - i32::from(want_q)).abs() <= 1,
                    "q[{b}][{i}]: got {} want {want_q}",
                    q[b * 32 + i]
                );
            }
        }
        assert!(q[32..64].iter().all(|&v| v == 0));

        // scale_f32 com cauda nao multipla de 8
        let mut v: Vec<f32> = (0..21).map(|i| i as f32 - 10.0).collect();
        scale_f32(&mut v, 0.35);
        for (i, &got) in v.iter().enumerate() {
            assert!((got - (i as f32 - 10.0) * 0.35).abs() < 1e-6);
        }

        // exp_sub_max_inplace com cauda nao multipla de 8 e -inf mascarado
        let mut sc = vec![
            -1.0f32,
            0.0,
            -2.5,
            f32::NEG_INFINITY,
            -0.25,
            -10.0,
            -0.5,
            -3.0,
            -0.1,
            -50.0,
            f32::NEG_INFINITY,
        ];
        let orig = sc.clone();
        let sum = exp_sub_max_inplace(&mut sc, 0.0);
        let mut want_sum = 0.0f32;
        for (got, o) in sc.iter().zip(&orig) {
            let want = if o.is_finite() { o.exp() } else { 0.0 };
            assert!((got - want).abs() < 1e-5, "exp({o}): got {got} want {want}");
            want_sum += want;
        }
        assert!((sum - want_sum).abs() < 1e-5);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_q8_avx2_and_avx512_vnni_kernels_match_scalar() {
        use crate::weights::{f32_to_f16, use_avx512_vnni};
        let pool = ThreadPool::new(2);
        let has_avx2_fma = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        let has_vnni = use_avx512_vnni();

        for (m, k, n) in [
            (1, 32, 4),
            (1, 64, 12),
            (2, 64, 8),
            (3, 96, 12),
            (4, 128, 16),
            (5, 128, 20),
            (7, 256, 36),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32 * 0.29).sin() - 0.35) * 3.0)
                .collect();
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32 * 0.17).cos() + 0.4) * 0.6)
                .collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 - 5.0) * 0.05).collect();

            let mut aq = ActQ8::default();
            quantize_activations_q8(&x, k, &mut aq, &pool);

            // 1) Q8_0 por bloco (Packed4) com e sem bias
            let w_blk = Q8Matrix::from_f32_with_layout(&w_f32, n, k, Q8Layout::Packed4);
            for bias in [None, Some(b.as_slice())] {
                let mut want = vec![0.0f32; m * n];
                gemm_q8_scalar(&aq, &w_blk, bias, &mut want, 0, n);

                if has_avx2_fma {
                    let mut got = vec![0.0f32; m * n];
                    unsafe { gemm_q8_avx2_packed4(&aq, &w_blk, bias, &mut got, 0, n) };
                    let diff = got
                        .iter()
                        .zip(&want)
                        .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                    assert!(diff < 1e-4, "avx2_packed4 ({m},{k},{n}) diff={diff}");
                }
                if has_vnni {
                    let mut got = vec![0.0f32; m * n];
                    unsafe { gemm_q8_avx512_vnni_packed4(&aq, &w_blk, bias, &mut got, 0, n) };
                    let diff = got
                        .iter()
                        .zip(&want)
                        .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                    assert!(diff < 1e-4, "avx512_vnni_packed4 ({m},{k},{n}) diff={diff}");
                }
            }

            // 2) per_row (incluindo extremos -128..127)
            let w_q: Vec<i8> = (0..n * k)
                .map(|i| ((i as i32 * 53 + 7) % 256 - 128) as i8)
                .collect();
            let w_sc: Vec<u16> = (0..n)
                .map(|r| f32_to_f16(0.003 + (r % 13) as f32 * 0.0006))
                .collect();
            let w_pr = Q8Matrix::from_per_row_i8_with_layout(&w_q, &w_sc, n, k, Q8Layout::Packed4);
            let rs = w_pr.row_scales.as_deref().unwrap();
            for bias in [None, Some(b.as_slice())] {
                let mut want = vec![0.0f32; m * n];
                gemm_q8_scalar(&aq, &w_pr, bias, &mut want, 0, n);
                if has_vnni {
                    let mut got = vec![0.0f32; m * n];
                    unsafe {
                        gemm_q8_avx512_vnni_packed4_per_row(&aq, &w_pr, rs, bias, &mut got, 0, n)
                    };
                    let diff = got
                        .iter()
                        .zip(&want)
                        .fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                    assert!(diff < 1e-3, "avx512_vnni_per_row ({m},{k},{n}) diff={diff}");
                }
            }
        }
    }
}
