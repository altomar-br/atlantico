//! Manifesto de tensores esperados em `model.safetensors`, carregador (mmap zero-copy em F32),
//! fusao de projecoes (`wqkv` e `wgu`) e representacoes compactas (`F16` e `Q8_0` empacotado em
//! paineis de 4 linhas com escala FP16 para leitura sequencial em SIMD).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::config::{ModelConfig, ModelMode};
use crate::json::{self, Value};

#[cfg(not(target_endian = "little"))]
compile_error!("atlantico assume host little-endian (formato safetensors)");

pub const Q8_BLOCK: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q8_0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Lista ordenada e exata das chaves de `model.safetensors` geradas por `exportador do encoder`.
pub fn expected_tensor_specs(cfg: &ModelConfig) -> Vec<TensorSpec> {
    let h = cfg.hidden_size;
    let e = cfg.e_dim;
    let ffn = cfg.ffn_size;
    let mut specs = Vec::with_capacity(3 + cfg.num_layers * 9 + 2);

    specs.push(TensorSpec {
        name: "embed.weight".to_string(),
        shape: vec![cfg.vocab_matrix, e],
    });
    specs.push(TensorSpec {
        name: "in_proj.weight".to_string(),
        shape: vec![h, e],
    });

    for i in 0..cfg.num_layers {
        specs.push(TensorSpec {
            name: format!("layers.{i}.norm_attn.weight"),
            shape: vec![h],
        });
        for proj in ["wq", "wk", "wv", "wo"] {
            specs.push(TensorSpec {
                name: format!("layers.{i}.attn.{proj}.weight"),
                shape: vec![h, h],
            });
        }
        specs.push(TensorSpec {
            name: format!("layers.{i}.norm_ffn.weight"),
            shape: vec![h],
        });
        specs.push(TensorSpec {
            name: format!("layers.{i}.ffn.gate.weight"),
            shape: vec![ffn, h],
        });
        specs.push(TensorSpec {
            name: format!("layers.{i}.ffn.up.weight"),
            shape: vec![ffn, h],
        });
        specs.push(TensorSpec {
            name: format!("layers.{i}.ffn.down.weight"),
            shape: vec![h, ffn],
        });
    }

    specs.push(TensorSpec {
        name: "final_norm.weight".to_string(),
        shape: vec![h],
    });

    if cfg.mode == ModelMode::Reranker {
        specs.push(TensorSpec {
            name: "rerank_head.weight".to_string(),
            shape: vec![1, h],
        });
        specs.push(TensorSpec {
            name: "rerank_head.bias".to_string(),
            shape: vec![1],
        });
    }

    specs
}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;
    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2; // igual em Linux e macOS
}

/// Arquivo mapeado em memoria, somente leitura (fora de unix: leitura integral).
struct Mmap {
    ptr: *const u8,
    len: usize,
    #[cfg(not(unix))]
    _buf: Vec<u8>,
}

// SAFETY: a regiao e imutavel (PROT_READ / buffer nunca alterado) durante toda a vida de `Mmap`.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len == 0 {
            return Err(format!("{}: arquivo vazio", path.display()));
        }
        // SAFETY: fd valido, len > 0, mapeamento privado somente leitura; o fd pode fechar apos o mmap.
        let ptr = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len,
                sys::PROT_READ,
                sys::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(format!("{}: mmap falhou", path.display()));
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[cfg(not(unix))]
    fn open(path: &Path) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            ptr: buf.as_ptr(),
            len: buf.len(),
            _buf: buf,
        })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr..ptr+len` e uma regiao valida e imutavel enquanto `self` existir.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`len` vieram de um mmap bem-sucedido e nao ha referencias vivas.
        unsafe { sys::munmap(self.ptr as *mut std::ffi::c_void, self.len) };
    }
}

/// Converte IEEE 754 binary16 -> binary32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = (
        u32::from(h >> 15) << 31,
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((m << shift) & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// Converte IEEE 754 binary32 -> binary16 (arredondamento round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;

    if exp == 0xff {
        return if man == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((man >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let sig = man | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut q = sig >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let rem = man & 0x1fff;
    let mut h = h_exp | (man >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | (h as u16)
}

/// Matriz compacta em FP16 (`rows x cols`, 2 bytes/param).
pub struct F16Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
}

impl F16Matrix {
    pub fn from_f32(src: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(src.len(), rows * cols);
        let data = src.iter().map(|&v| f32_to_f16(v)).collect();
        Self { rows, cols, data }
    }

    pub fn from_raw_f16(raw: &[u8], rows: usize, cols: usize) -> Self {
        assert_eq!(raw.len(), rows * cols * 2);
        let data = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Self { rows, cols, data }
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        let src = &self.data[row * self.cols..(row + 1) * self.cols];
        for (o, &h) in out.iter_mut().zip(src) {
            *o = f16_to_f32(h);
        }
    }

    pub fn byte_len(&self) -> usize {
        self.data.len() * 2
    }
}

/// Layout de memoria de `Q8Matrix` (todos com exatamente 34 bytes por bloco de 32 parametros):
/// - `RowMajor`: linha a linha (usado por `embed.weight` e matrizes cujo `rows % 4 != 0`).
/// - `Packed4`: paineis de 4 linhas contiguas (`[w0[0..32], w1[0..32], w2[0..32], w3[0..32]]` por bloco).
///   Ideal para AVX2 (32B = 1 `__m256i`) e ARM64 `sdot`.
/// - `Packed4I8mm`: paineis de 4 linhas com pares de 8 bytes intercalados para `smmla` (`2x8 x 8x2`):
///   para cada fatia `s in 0..4`: `[w0[s*8..+8], w1[s*8..+8], w2[s*8..+8], w3[s*8..+8]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Layout {
    RowMajor,
    Packed4,
    Packed4I8mm,
}

/// Seleciona o melhor layout empacotado nativo da CPU atual para matrizes de GEMM.
pub fn preferred_q8_layout(rows: usize) -> Q8Layout {
    if !rows.is_multiple_of(4) {
        return Q8Layout::RowMajor;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            return Q8Layout::Packed4I8mm;
        }
    }
    Q8Layout::Packed4
}

/// Verifica em runtime se a CPU x86_64 suporta AVX-512 VNNI (`vpdpbusd` 512-bit + VL/BW + AVX2/FMA).
#[inline]
pub fn use_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Calcula `-sum(w_block)` (`i16`) por bloco contiguo de 32 pesos em `quants` quando
/// AVX-512 VNNI esta disponivel (para compensar o deslocamento `x_u8 = x_i8 + 128` no `vpdpbusd`).
fn compute_neg_block_sums(quants: &[i8], layout: Q8Layout) -> Vec<i16> {
    if !use_avx512_vnni() || layout == Q8Layout::Packed4I8mm {
        return Vec::new();
    }
    quants
        .as_chunks::<Q8_BLOCK>()
        .0
        .iter()
        .map(|blk| {
            let sum: i32 = blk.iter().map(|&v| i32::from(v)).sum();
            (-sum) as i16
        })
        .collect()
}

/// Matriz quantizada em `Q8_0`: blocos de 32 pesos (`i8`) com escala FP16 (`u16`),
/// ou quantizacao simetrica por linha (`row_scales: Some(Vec<f32>)`, sem escalas por bloco).
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub layout: Q8Layout,
    pub scales: Vec<u16>,
    pub row_scales: Option<Vec<f32>>,
    pub quants: Vec<i8>,
    /// Em x86_64 com AVX-512 VNNI: `-sum(w_block)` por bloco de 32 pesos (mesma ordem de blocos de `quants`).
    /// Vazio em ARM64 e em x86_64 sem VNNI (zero overhead de memoria).
    pub neg_block_sums: Vec<i16>,
}

impl Q8Matrix {
    /// Empacota pesos `i8` ja quantizados por linha com escala FP16 no layout otimo da CPU.
    pub fn from_per_row_i8_packed(
        src_q: &[i8],
        row_scales_f16: &[u16],
        rows: usize,
        cols: usize,
    ) -> Self {
        Self::from_per_row_i8_with_layout(
            src_q,
            row_scales_f16,
            rows,
            cols,
            preferred_q8_layout(rows),
        )
    }

    pub fn from_per_row_i8_with_layout(
        src_q: &[i8],
        row_scales_f16: &[u16],
        rows: usize,
        cols: usize,
        layout: Q8Layout,
    ) -> Self {
        assert_eq!(src_q.len(), rows * cols);
        assert_eq!(row_scales_f16.len(), rows);
        assert!(
            cols.is_multiple_of(Q8_BLOCK),
            "Q8_0 exige cols multiplo de {Q8_BLOCK} (recebido {cols})"
        );
        let layout = if !rows.is_multiple_of(4) {
            Q8Layout::RowMajor
        } else {
            layout
        };
        let bpr = cols / Q8_BLOCK;
        let row_scales: Vec<f32> = row_scales_f16.iter().map(|&h| f16_to_f32(h)).collect();

        let quants = match layout {
            Q8Layout::RowMajor => src_q.to_vec(),
            Q8Layout::Packed4 | Q8Layout::Packed4I8mm => {
                let mut packed = Vec::with_capacity(src_q.len());
                for p in 0..(rows / 4) {
                    let r0 = p * 4;
                    for b in 0..bpr {
                        if layout == Q8Layout::Packed4 {
                            for ri in 0..4 {
                                let off = (r0 + ri) * cols + b * Q8_BLOCK;
                                packed.extend_from_slice(&src_q[off..off + Q8_BLOCK]);
                            }
                        } else {
                            for s in 0..4 {
                                let k0 = b * Q8_BLOCK + s * 8;
                                for pair in [0usize, 2] {
                                    let a = (r0 + pair) * cols + k0;
                                    let c = (r0 + pair + 1) * cols + k0;
                                    packed.extend_from_slice(&src_q[a..a + 8]);
                                    packed.extend_from_slice(&src_q[c..c + 8]);
                                }
                            }
                        }
                    }
                }
                packed
            }
        };

        let neg_block_sums = compute_neg_block_sums(&quants, layout);
        Self {
            rows,
            cols,
            blocks_per_row: bpr,
            layout,
            scales: Vec::new(),
            row_scales: Some(row_scales),
            quants,
            neg_block_sums,
        }
    }

    /// Empacota blocos de 32 pesos `i8` ja quantizados (com escala FP16 por bloco)
    /// no layout otimo da CPU (`Packed4I8mm` em M2+/Graviton4, `Packed4` em x86_64/M1).
    pub fn from_blocks_i8_packed(
        rm_quants: &[i8],
        rm_scales_f16: &[u16],
        rows: usize,
        cols: usize,
    ) -> Self {
        Self::from_blocks_i8_with_layout(
            rm_quants,
            rm_scales_f16,
            rows,
            cols,
            preferred_q8_layout(rows),
        )
    }

    pub fn from_blocks_i8_with_layout(
        rm_quants: &[i8],
        rm_scales_f16: &[u16],
        rows: usize,
        cols: usize,
        layout: Q8Layout,
    ) -> Self {
        assert_eq!(rm_quants.len(), rows * cols);
        assert!(
            cols.is_multiple_of(Q8_BLOCK),
            "Q8_0 exige cols multiplo de {Q8_BLOCK} (recebido {cols})"
        );
        let bpr = cols / Q8_BLOCK;
        assert_eq!(rm_scales_f16.len(), rows * bpr);
        let layout = if !rows.is_multiple_of(4) {
            Q8Layout::RowMajor
        } else {
            layout
        };

        match layout {
            Q8Layout::RowMajor => {
                let quants = rm_quants.to_vec();
                let neg_block_sums = compute_neg_block_sums(&quants, layout);
                Self {
                    rows,
                    cols,
                    blocks_per_row: bpr,
                    layout,
                    scales: rm_scales_f16.to_vec(),
                    row_scales: None,
                    quants,
                    neg_block_sums,
                }
            }
            Q8Layout::Packed4 | Q8Layout::Packed4I8mm => {
                let mut scales = Vec::with_capacity(rm_scales_f16.len());
                let mut quants = Vec::with_capacity(rm_quants.len());
                for p in 0..(rows / 4) {
                    let r0 = p * 4;
                    for b in 0..bpr {
                        for ri in 0..4 {
                            scales.push(rm_scales_f16[(r0 + ri) * bpr + b]);
                        }
                        if layout == Q8Layout::Packed4 {
                            for ri in 0..4 {
                                let off = (r0 + ri) * cols + b * Q8_BLOCK;
                                quants.extend_from_slice(&rm_quants[off..off + Q8_BLOCK]);
                            }
                        } else {
                            for s in 0..4 {
                                let k0 = b * Q8_BLOCK + s * 8;
                                for pair in [0usize, 2] {
                                    let a = (r0 + pair) * cols + k0;
                                    let c = (r0 + pair + 1) * cols + k0;
                                    quants.extend_from_slice(&rm_quants[a..a + 8]);
                                    quants.extend_from_slice(&rm_quants[c..c + 8]);
                                }
                            }
                        }
                    }
                }
                let neg_block_sums = compute_neg_block_sums(&quants, layout);
                Self {
                    rows,
                    cols,
                    blocks_per_row: bpr,
                    layout,
                    scales,
                    row_scales: None,
                    quants,
                    neg_block_sums,
                }
            }
        }
    }

    /// Quantiza em layout `RowMajor` (ideal para lookup de embeddings e matrizes genericas).
    pub fn from_f32(src: &[f32], rows: usize, cols: usize) -> Self {
        Self::from_f32_with_layout(src, rows, cols, Q8Layout::RowMajor)
    }

    /// Quantiza no layout otimo da CPU atual (`Packed4I8mm` em M2/M3/M4/Graviton4, `Packed4` em x86_64/M1).
    pub fn from_f32_packed(src: &[f32], rows: usize, cols: usize) -> Self {
        Self::from_f32_with_layout(src, rows, cols, preferred_q8_layout(rows))
    }

    pub fn from_f32_with_layout(src: &[f32], rows: usize, cols: usize, layout: Q8Layout) -> Self {
        assert_eq!(src.len(), rows * cols);
        assert!(
            cols.is_multiple_of(Q8_BLOCK),
            "Q8_0 exige cols multiplo de {Q8_BLOCK} (recebido {cols})"
        );
        let layout = if !rows.is_multiple_of(4) {
            Q8Layout::RowMajor
        } else {
            layout
        };
        let bpr = cols / Q8_BLOCK;
        let total_blocks = rows * bpr;

        // Quantizacao canonica por bloco de 32 elementos
        let mut rm_scales = Vec::with_capacity(total_blocks);
        let mut rm_quants = Vec::with_capacity(src.len());
        for blk in src.as_chunks::<Q8_BLOCK>().0 {
            let max_abs = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let d_f16 = f32_to_f16(max_abs / 127.0);
            let d = f16_to_f32(d_f16);
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            rm_scales.push(d_f16);
            for &v in blk {
                rm_quants.push((v * inv).round().clamp(-127.0, 127.0) as i8);
            }
        }

        match layout {
            Q8Layout::RowMajor => {
                let neg_block_sums = compute_neg_block_sums(&rm_quants, layout);
                Self {
                    rows,
                    cols,
                    blocks_per_row: bpr,
                    layout,
                    scales: rm_scales,
                    row_scales: None,
                    quants: rm_quants,
                    neg_block_sums,
                }
            }
            Q8Layout::Packed4 | Q8Layout::Packed4I8mm => {
                let mut scales = Vec::with_capacity(total_blocks);
                let mut quants = Vec::with_capacity(src.len());
                for p in 0..(rows / 4) {
                    let r0 = p * 4;
                    for b in 0..bpr {
                        for ri in 0..4 {
                            scales.push(rm_scales[(r0 + ri) * bpr + b]);
                        }
                        if layout == Q8Layout::Packed4 {
                            for ri in 0..4 {
                                let off = (r0 + ri) * cols + b * Q8_BLOCK;
                                quants.extend_from_slice(&rm_quants[off..off + Q8_BLOCK]);
                            }
                        } else {
                            // Packed4I8mm: 4 fatias de 8 bytes, pares (r0, r0+1) e (r0+2, r0+3)
                            for s in 0..4 {
                                let k0 = b * Q8_BLOCK + s * 8;
                                for pair in [0usize, 2] {
                                    let a = (r0 + pair) * cols + k0;
                                    let c = (r0 + pair + 1) * cols + k0;
                                    quants.extend_from_slice(&rm_quants[a..a + 8]);
                                    quants.extend_from_slice(&rm_quants[c..c + 8]);
                                }
                            }
                        }
                    }
                }
                let neg_block_sums = compute_neg_block_sums(&quants, layout);
                Self {
                    rows,
                    cols,
                    blocks_per_row: bpr,
                    layout,
                    scales,
                    row_scales: None,
                    quants,
                    neg_block_sums,
                }
            }
        }
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        let row_d = self.row_scales.as_ref().map(|rs| rs[row]);
        match self.layout {
            Q8Layout::RowMajor => {
                let sb = row * self.blocks_per_row;
                let qb = row * self.cols;
                for b in 0..self.blocks_per_row {
                    let d = row_d.unwrap_or_else(|| f16_to_f32(self.scales[sb + b]));
                    let src = &self.quants[qb + b * Q8_BLOCK..qb + (b + 1) * Q8_BLOCK];
                    let dst = &mut out[b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
                    for (o, &q) in dst.iter_mut().zip(src) {
                        *o = f32::from(q) * d;
                    }
                }
            }
            Q8Layout::Packed4 => {
                let (p, ri) = (row / 4, row % 4);
                let panel_s = p * self.blocks_per_row * 4;
                let panel_q = p * self.cols * 4;
                for b in 0..self.blocks_per_row {
                    let d = row_d.unwrap_or_else(|| f16_to_f32(self.scales[panel_s + b * 4 + ri]));
                    let off = panel_q + b * 128 + ri * 32;
                    for i in 0..Q8_BLOCK {
                        out[b * Q8_BLOCK + i] = f32::from(self.quants[off + i]) * d;
                    }
                }
            }
            Q8Layout::Packed4I8mm => {
                let (p, ri) = (row / 4, row % 4);
                let panel_s = p * self.blocks_per_row * 4;
                let panel_q = p * self.cols * 4;
                let pair_off = (ri / 2) * 16 + (ri % 2) * 8;
                for b in 0..self.blocks_per_row {
                    let d = row_d.unwrap_or_else(|| f16_to_f32(self.scales[panel_s + b * 4 + ri]));
                    for s in 0..4 {
                        let off = panel_q + b * 128 + s * 32 + pair_off;
                        for i in 0..8 {
                            out[b * Q8_BLOCK + s * 8 + i] = f32::from(self.quants[off + i]) * d;
                        }
                    }
                }
            }
        }
    }

    pub fn byte_len(&self) -> usize {
        self.scales.len() * 2
            + self.row_scales.as_ref().map_or(0, |v| v.len() * 4)
            + self.quants.len()
    }
}

/// Visao emprestada de um tensor carregado (permite despacho F32 / F16 / Q8_0 no forward).
pub enum WeightTensor<'a> {
    F32(&'a [f32]),
    F16(&'a F16Matrix),
    Q8(&'a Q8Matrix),
}

enum Slot {
    Mapped(usize, usize),
    OwnedF32(Vec<f32>),
    F16(F16Matrix),
    Q8(Q8Matrix),
}

fn keep_f32(name: &str) -> bool {
    name.contains("norm") || name.starts_with("rerank_head.")
}

/// Pesos de um `model.safetensors`, validados contra o manifesto do `ModelConfig`, com fusao
/// automatica de `wq+wk+wv -> wqkv` e `gate+up -> wgu` na carga.
pub struct Weights {
    map: Option<Mmap>,
    dtype: DType,
    slots: HashMap<String, Slot>,
}

impl Weights {
    pub fn load(path: &Path, cfg: &ModelConfig) -> Result<Self, String> {
        Self::load_with_dtype(path, cfg, DType::F32)
    }

    pub fn load_with_dtype(path: &Path, cfg: &ModelConfig, target: DType) -> Result<Self, String> {
        use std::io::{Read, Seek, SeekFrom};
        if target == DType::BF16 {
            return Err(
                "DType::BF16 de armazenamento nao suportado em CPU; use F32, F16 ou Q8_0".into(),
            );
        }

        let (map, mut file_opt, file_len, header_bytes, data_start) = if target == DType::F32 {
            let map = Mmap::open(path)?;
            let bytes = map.bytes();
            let head: [u8; 8] = bytes
                .get(..8)
                .and_then(|b| b.try_into().ok())
                .ok_or("safetensors: arquivo truncado")?;
            let hlen = u64::from_le_bytes(head) as usize;
            let data_start = hlen
                .checked_add(8)
                .filter(|&e| e <= bytes.len())
                .ok_or("safetensors: cabecalho excede o arquivo")?;
            let hb = bytes[8..data_start].to_vec();
            let flen = bytes.len();
            (Some(map), None, flen, hb, data_start)
        } else {
            let mut f =
                std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let flen = f.metadata().map_err(|e| e.to_string())?.len() as usize;
            if flen < 8 {
                return Err("safetensors: arquivo truncado".into());
            }
            let mut head = [0u8; 8];
            f.read_exact(&mut head).map_err(|e| e.to_string())?;
            let hlen = u64::from_le_bytes(head) as usize;
            let data_start = hlen
                .checked_add(8)
                .filter(|&e| e <= flen)
                .ok_or("safetensors: cabecalho excede o arquivo")?;
            let mut hb = vec![0u8; hlen];
            f.read_exact(&mut hb).map_err(|e| e.to_string())?;
            (None, Some(f), flen, hb, data_start)
        };

        let header = json::parse(
            std::str::from_utf8(&header_bytes).map_err(|_| "safetensors: cabecalho nao e UTF-8")?,
        )?;
        let data_len = file_len - data_start;

        let mut raw_entries: HashMap<String, (Vec<usize>, String, usize, usize)> = HashMap::new();
        let mut spans = Vec::new();
        for (name, t) in header
            .as_object()
            .ok_or("safetensors: cabecalho nao e objeto")?
        {
            if name == "__metadata__" {
                continue;
            }
            let shape: Vec<usize> = t
                .get("shape")
                .and_then(Value::as_array)
                .ok_or("safetensors: shape ausente")?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).ok_or("shape invalido"))
                .collect::<Result<_, _>>()?;
            let [a, b] = t
                .get("data_offsets")
                .and_then(Value::as_array)
                .map(|o| o.iter().map(Value::as_u64).collect::<Vec<_>>())
                .and_then(|o| <[Option<u64>; 2]>::try_from(o).ok())
                .ok_or("safetensors: data_offsets invalido")?
                .map(|o| o.unwrap_or(u64::MAX) as usize);
            let dtype = t
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or("safetensors: dtype ausente")?;
            let size = match dtype {
                "F32" => 4,
                "F16" | "BF16" => 2,
                d => return Err(format!("{name}: dtype {d} nao suportado")),
            };
            let n: usize = shape.iter().product();
            if a > b || b > data_len || b - a != n * size {
                return Err(format!(
                    "{name}: data_offsets [{a}, {b}] incoerentes com shape {shape:?} e dtype {dtype}"
                ));
            }
            spans.push((a, b));
            if raw_entries
                .insert(name.clone(), (shape, dtype.to_string(), a, b))
                .is_some()
            {
                return Err(format!("{name}: tensor duplicado"));
            }
        }
        spans.sort_unstable();
        if spans.first().map_or(0, |s| s.0) != 0
            || spans.windows(2).any(|w| w[0].1 != w[1].0)
            || spans.last().map_or(0, |s| s.1) != data_len
        {
            return Err(
                "safetensors: dados nao contiguos (lacuna, sobreposicao ou bytes sobrando)".into(),
            );
        }

        let expected = expected_tensor_specs(cfg);
        let want: HashSet<&str> = expected.iter().map(|s| s.name.as_str()).collect();
        if let Some(extra) = raw_entries.keys().find(|k| !want.contains(k.as_str())) {
            return Err(format!("safetensors: tensor inesperado `{extra}`"));
        }
        for spec in &expected {
            match raw_entries.get(&spec.name) {
                None => return Err(format!("safetensors: tensor `{}` ausente", spec.name)),
                Some((shape, _, _, _)) if *shape != spec.shape => {
                    return Err(format!(
                        "{}: shape {shape:?}, esperado {:?}",
                        spec.name, spec.shape
                    ));
                }
                _ => {}
            }
        }

        let decode_f32 = |raw: &[u8], dtype: &str| -> Vec<f32> {
            match dtype {
                "F32" => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect(),
                "F16" => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect(),
                _ => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                    .collect(),
            }
        };

        // Le um tensor em f32 (para fusao de wqkv/wgu ou quantizacao)
        let mut raw_buf = Vec::new();
        let mut read_tensor_f32 = |name: &str| -> Result<Vec<f32>, String> {
            let (_, dtype, a, b) = &raw_entries[name];
            if let Some(ref m) = map {
                let raw = &m.bytes()[data_start + *a..data_start + *b];
                Ok(decode_f32(raw, dtype))
            } else {
                let f = file_opt.as_mut().unwrap();
                raw_buf.resize(b - a, 0);
                f.seek(SeekFrom::Start((data_start + *a) as u64))
                    .map_err(|e| e.to_string())?;
                f.read_exact(&mut raw_buf).map_err(|e| e.to_string())?;
                Ok(decode_f32(&raw_buf, dtype))
            }
        };

        let make_linear_slot = |f32s: Vec<f32>, rows: usize, cols: usize| -> Slot {
            match target {
                DType::F32 => Slot::OwnedF32(f32s),
                DType::F16 => Slot::F16(F16Matrix::from_f32(&f32s, rows, cols)),
                DType::Q8_0 => Slot::Q8(Q8Matrix::from_f32_packed(&f32s, rows, cols)),
                DType::BF16 => unreachable!(),
            }
        };

        // Chaves que serao fundidas em `wqkv` e `wgu` (nao carregadas separadamente)
        let is_fused_part = |name: &str| -> bool {
            name.ends_with(".attn.wq.weight")
                || name.ends_with(".attn.wk.weight")
                || name.ends_with(".attn.wv.weight")
                || name.ends_with(".ffn.gate.weight")
                || name.ends_with(".ffn.up.weight")
        };

        let mut slots = HashMap::with_capacity(expected.len());
        let mut uses_mmap = false;

        for spec in &expected {
            if is_fused_part(&spec.name) {
                continue;
            }
            let (shape, dtype, a, b) = &raw_entries[&spec.name];
            let n = spec.numel();
            let slot = if target == DType::F32 {
                let m = map.as_ref().unwrap();
                let raw = &m.bytes()[data_start + *a..data_start + *b];
                let aligned = (raw.as_ptr() as usize).is_multiple_of(4);
                if dtype == "F32" && aligned {
                    uses_mmap = true;
                    Slot::Mapped(data_start + *a, n)
                } else {
                    Slot::OwnedF32(decode_f32(raw, dtype))
                }
            } else if keep_f32(&spec.name) || shape.len() != 2 {
                Slot::OwnedF32(read_tensor_f32(&spec.name)?)
            } else if spec.name == "embed.weight" {
                let (rows, cols) = (shape[0], shape[1]);
                let f32s = read_tensor_f32(&spec.name)?;
                match target {
                    DType::F16 => Slot::F16(F16Matrix::from_f32(&f32s, rows, cols)),
                    DType::Q8_0 => Slot::Q8(Q8Matrix::from_f32(&f32s, rows, cols)),
                    _ => unreachable!(),
                }
            } else {
                let (rows, cols) = (shape[0], shape[1]);
                let f32s = read_tensor_f32(&spec.name)?;
                make_linear_slot(f32s, rows, cols)
            };
            slots.insert(spec.name.clone(), slot);
        }

        // Fusao por camada: wqkv = [wq; wk; wv] (3H x H) e wgu = [gate; up] (2*FFN x H)
        let (hs, ffn) = (cfg.hidden_size, cfg.ffn_size);
        for i in 0..cfg.num_layers {
            let mut qkv = Vec::with_capacity(3 * hs * hs);
            for p in ["wq", "wk", "wv"] {
                qkv.extend(read_tensor_f32(&format!("layers.{i}.attn.{p}.weight"))?);
            }
            slots.insert(
                format!("layers.{i}.attn.wqkv.weight"),
                make_linear_slot(qkv, 3 * hs, hs),
            );

            let mut gu = Vec::with_capacity(2 * ffn * hs);
            for p in ["gate", "up"] {
                gu.extend(read_tensor_f32(&format!("layers.{i}.ffn.{p}.weight"))?);
            }
            slots.insert(
                format!("layers.{i}.ffn.wgu.weight"),
                make_linear_slot(gu, 2 * ffn, hs),
            );
        }

        Ok(Self {
            map: if uses_mmap { map } else { None },
            dtype: target,
            slots,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Memoria efetiva (em bytes) ocupada pelos tensores carregados.
    pub fn memory_bytes(&self) -> usize {
        self.slots
            .values()
            .map(|s| match s {
                Slot::Mapped(_, n) => n * 4,
                Slot::OwnedF32(v) => v.len() * 4,
                Slot::F16(m) => m.byte_len(),
                Slot::Q8(m) => m.byte_len(),
            })
            .sum()
    }

    pub fn get(&self, name: &str) -> &[f32] {
        match self.tensor(name) {
            WeightTensor::F32(s) => s,
            _ => panic!("tensor `{name}` nao esta em F32 (use `tensor()`)"),
        }
    }

    pub fn tensor(&self, name: &str) -> WeightTensor<'_> {
        match self
            .slots
            .get(name)
            .unwrap_or_else(|| panic!("tensor `{name}` fora do manifesto"))
        {
            Slot::OwnedF32(v) => WeightTensor::F32(v),
            Slot::Mapped(off, n) => {
                let map = self.map.as_ref().expect("mmap ausente para Slot::Mapped");
                // SAFETY: `off` alinhado a 4, `off + 4n` dentro do mmap imutavel.
                let slice =
                    unsafe { std::slice::from_raw_parts(map.ptr.add(*off) as *const f32, *n) };
                WeightTensor::F32(slice)
            }
            Slot::F16(m) => WeightTensor::F16(m),
            Slot::Q8(m) => WeightTensor::Q8(m),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_manifest_numel_matches_config_exactly() {
        for (cfg, exp_tensors) in [
            (ModelConfig::small(ModelMode::Backbone), 147),
            (ModelConfig::small(ModelMode::BiEncoder), 147),
            (ModelConfig::small(ModelMode::Reranker), 149),
            (ModelConfig::large(ModelMode::Backbone), 147),
            (ModelConfig::large(ModelMode::BiEncoder), 147),
            (ModelConfig::large(ModelMode::Reranker), 149),
        ] {
            let specs = expected_tensor_specs(&cfg);
            assert_eq!(specs.len(), exp_tensors);
            let sum: usize = specs.iter().map(TensorSpec::numel).sum();
            assert_eq!(sum, cfg.total_param_count());
        }
    }

    #[test]
    fn f16_conversion_covers_normal_subnormal_and_special() {
        for (bits, want) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0000, 0.0),
            (0x3555, 0.333_251_95),
            (0x7bff, 65_504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0x7c00, f32::INFINITY),
        ] {
            assert_eq!(f16_to_f32(bits), want, "{bits:#06x}");
            assert_eq!(f32_to_f16(want), bits, "roundtrip {want}");
        }
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
        assert_eq!(f32_to_f16(1e-12), 0x0000);
    }

    #[test]
    fn q8_matrix_all_layouts_match_bit_identically() {
        let (rows, cols) = (12, 64);
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let rm = Q8Matrix::from_f32_with_layout(&src, rows, cols, Q8Layout::RowMajor);
        let p4 = Q8Matrix::from_f32_with_layout(&src, rows, cols, Q8Layout::Packed4);
        let i8 = Q8Matrix::from_f32_with_layout(&src, rows, cols, Q8Layout::Packed4I8mm);

        assert_eq!(rm.byte_len(), rows * (cols / 32) * 34);
        assert_eq!(p4.byte_len(), rm.byte_len());
        assert_eq!(i8.byte_len(), rm.byte_len());

        let (mut o_rm, mut o_p4, mut o_i8) = (vec![0f32; cols], vec![0f32; cols], vec![0f32; cols]);
        for r in 0..rows {
            rm.dequantize_row(r, &mut o_rm);
            p4.dequantize_row(r, &mut o_p4);
            i8.dequantize_row(r, &mut o_i8);
            assert_eq!(o_rm, o_p4, "Packed4 divergiu na linha {r}");
            assert_eq!(o_rm, o_i8, "Packed4I8mm divergiu na linha {r}");
            for c in 0..cols {
                assert!((o_rm[c] - src[r * cols + c]).abs() < 2.5e-3);
            }
        }
    }

    #[test]
    fn per_row_i8_all_layouts_match_bit_identically() {
        let (rows, cols) = (16, 96);
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| ((i as i32 * 29 + 11) % 255 - 127) as i8)
            .collect();
        let sc: Vec<u16> = (0..rows)
            .map(|r| f32_to_f16(0.003 + r as f32 * 0.0007))
            .collect();
        let rm = Q8Matrix::from_per_row_i8_with_layout(&q, &sc, rows, cols, Q8Layout::RowMajor);
        let p4 = Q8Matrix::from_per_row_i8_with_layout(&q, &sc, rows, cols, Q8Layout::Packed4);
        let i8 = Q8Matrix::from_per_row_i8_with_layout(&q, &sc, rows, cols, Q8Layout::Packed4I8mm);

        assert!(rm.scales.is_empty() && rm.row_scales.is_some());
        assert_eq!(rm.byte_len(), rows * cols + rows * 4);
        assert_eq!(p4.byte_len(), rm.byte_len());
        assert_eq!(i8.byte_len(), rm.byte_len());

        let (mut o_rm, mut o_p4, mut o_i8) = (vec![0f32; cols], vec![0f32; cols], vec![0f32; cols]);
        for r in 0..rows {
            rm.dequantize_row(r, &mut o_rm);
            p4.dequantize_row(r, &mut o_p4);
            i8.dequantize_row(r, &mut o_i8);
            assert_eq!(o_rm, o_p4, "Packed4 divergiu na linha {r}");
            assert_eq!(o_rm, o_i8, "Packed4I8mm divergiu na linha {r}");
        }
        if use_avx512_vnni() {
            assert_eq!(rm.neg_block_sums.len(), rows * (cols / 32));
            assert_eq!(p4.neg_block_sums.len(), rows * (cols / 32));
            assert!(i8.neg_block_sums.is_empty());
            for (b, blk) in p4.quants.as_chunks::<32>().0.iter().enumerate() {
                let s: i32 = blk.iter().map(|&v| i32::from(v)).sum();
                assert_eq!(p4.neg_block_sums[b], (-s) as i16);
            }
        } else {
            assert!(rm.neg_block_sums.is_empty());
            assert!(p4.neg_block_sums.is_empty());
        }
    }
}
