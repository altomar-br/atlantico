//! Runtime neural unificado do Atlantico Redact (`mmBERT-small` ModernBERT + BIOES+CRF)
//! no Atlantico — compila para CPU nativa (SIMD NEON `i8mm`/`sdot` + AVX2 + ThreadPool)
//! e WebAssembly (`wasm32-unknown-unknown`) com zero dependencias externas.
//!
//! Formatos suportados em `model.safetensors`:
//!   - `f32`: referencia exata FP32 (paridade `< 1e-4` contra PyTorch)
//!   - `q8_0`: blocos de 32 `i8` + escala FP16 (`~61.5 MB` pesos + `2.15 MB` tokenizer)
//!   - `q4_0`: blocos de 32 `i4` (nibbles `u4 = q + 8`, 2 por byte) + escala FP16 (`~32.6 MB` pesos)

use std::collections::HashMap;

use crate::json::{self, Value};
use crate::redact::det::Perfil;
use crate::redact::post::{
    decodificar_spans_bioes_com_texto, redigir, viterbi_bioes, SaidaContrato, SpanNeural,
};
use crate::redact::tokenizer_bpe::RedactBpeTokenizer;

#[cfg(not(target_arch = "wasm32"))]
use crate::cpu::{CpuInfo, ThreadPool};
#[cfg(not(target_arch = "wasm32"))]
use crate::ops::{self, ActQ8, Rope};
#[cfg(not(target_arch = "wasm32"))]
use crate::weights::Q8Matrix;

pub const BLOCK_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RedactWeightsDType {
    F32,
    Q8_0,
    Q4_0,
}

impl RedactWeightsDType {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "f32" => Ok(Self::F32),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            other => Err(format!(
                "weights_dtype invalido `{other}` (use f32, q8_0 ou q4_0)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RedactConfig {
    pub weights_dtype: RedactWeightsDType,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub global_attn_every_n_layers: usize,
    pub local_attention: usize,
    pub global_rope_theta: f64,
    pub local_rope_theta: f64,
    pub norm_eps: f32,
    pub max_len: usize,
    pub stride: usize,
    pub tags_bioes: Vec<String>,
    pub temperatura: f32,
    pub bias_strict: Vec<f32>,
    pub bias_balanced: Vec<f32>,
}

impl RedactConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn num_tags(&self) -> usize {
        self.tags_bioes.len()
    }

    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        layer_idx.is_multiple_of(self.global_attn_every_n_layers)
    }

    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let get = |k: &str| {
            root.get(k)
                .ok_or_else(|| format!("atlantico.json: campo `{k}` ausente"))
        };
        let uint = |k: &str| -> Result<usize, String> {
            get(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser inteiro"))
        };
        let float = |k: &str| -> Result<f64, String> {
            match get(k)? {
                Value::Num(n) => Ok(*n),
                _ => Err(format!("atlantico.json: `{k}` deve ser numero")),
            }
        };
        let text = |k: &str| -> Result<&str, String> {
            get(k)?
                .as_str()
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser string"))
        };
        let arch = text("arch")?;
        if uint("format_version")? != 1 || (arch != "pii-modernbert-crf-v1") {
            return Err("atlantico.json: arch/format_version nao suportado".to_string());
        }
        let weights_dtype = RedactWeightsDType::parse(text("weights_dtype")?)?;
        let tags_bioes: Vec<String> = get("tags_bioes")?
            .as_array()
            .ok_or("atlantico.json: `tags_bioes` deve ser array")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| "atlantico.json: tag invalida".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let parse_f32_vec = |k: &str| -> Result<Vec<f32>, String> {
            get(k)?
                .as_array()
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser array"))?
                .iter()
                .map(|v| match v {
                    Value::Num(n) => Ok(*n as f32),
                    _ => Err(format!("atlantico.json: valor nao numerico em `{k}`")),
                })
                .collect()
        };
        let bias_strict = parse_f32_vec("bias_strict")?;
        let bias_balanced = parse_f32_vec("bias_balanced")?;
        if bias_strict.len() != tags_bioes.len() || bias_balanced.len() != tags_bioes.len() {
            return Err("atlantico.json: tamanho de bias != num_tags".to_string());
        }

        let cfg = Self {
            weights_dtype,
            vocab_size: uint("vocab_size")?,
            hidden_size: uint("hidden_size")?,
            num_layers: uint("num_layers")?,
            num_heads: uint("num_heads")?,
            intermediate_size: uint("intermediate_size")?,
            global_attn_every_n_layers: uint("global_attn_every_n_layers")?,
            local_attention: uint("local_attention")?,
            global_rope_theta: float("global_rope_theta")?,
            local_rope_theta: float("local_rope_theta")?,
            norm_eps: float("norm_eps")? as f32,
            max_len: uint("max_len")?,
            stride: uint("stride")?,
            tags_bioes,
            temperatura: float("temperatura")? as f32,
            bias_strict,
            bias_balanced,
        };
        if cfg.hidden_size == 0
            || !cfg.hidden_size.is_multiple_of(cfg.num_heads)
            || !cfg.hidden_size.is_multiple_of(BLOCK_SIZE)
            || !cfg.intermediate_size.is_multiple_of(BLOCK_SIZE)
            || !cfg.head_dim().is_multiple_of(2)
            || cfg.max_len < 4
        {
            return Err("atlantico.json: dimensoes incoerentes".to_string());
        }
        Ok(cfg)
    }
}

// ===========================================================================
// Utilitarios FP16 / Safetensors parser portavel (CPU + WASM)
// ===========================================================================

#[inline]
fn f16_to_f32_local(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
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

#[derive(Debug, Clone)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafetensorsView<'a> {
    data: &'a [u8],
    entries: HashMap<String, StEntry>,
}

impl<'a> SafetensorsView<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors: arquivo menor que 8 bytes".to_string());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > bytes.len() {
            return Err("safetensors: header truncado".to_string());
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|_| "safetensors: header nao e UTF-8 valido".to_string())?;
        let root = json::parse(header_str)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "safetensors: header deve ser objeto JSON".to_string())?;
        let data = &bytes[8 + header_len..];
        let mut entries = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("safetensors: `{name}` sem dtype"))?
                .to_string();
            let shape = val
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("safetensors: `{name}` sem shape"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| format!("safetensors: shape invalido em `{name}`"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offs = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("safetensors: `{name}` sem data_offsets"))?;
            if offs.len() != 2 {
                return Err(format!("safetensors: data_offsets invalido em `{name}`"));
            }
            let start = offs[0]
                .as_u64()
                .ok_or_else(|| format!("safetensors: offset[0] invalido em `{name}`"))?
                as usize;
            let end = offs[1]
                .as_u64()
                .ok_or_else(|| format!("safetensors: offset[1] invalido em `{name}`"))?
                as usize;
            if end < start || end > data.len() {
                return Err(format!("safetensors: offsets fora do arquivo em `{name}`"));
            }
            entries.insert(
                name.clone(),
                StEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self { data, entries })
    }

    fn get_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("safetensors: tensor `{name}` ausente"))?;
        if e.dtype != "F32" {
            return Err(format!(
                "safetensors: `{name}` esperado F32, obtido {}",
                e.dtype
            ));
        }
        if e.shape != expected_shape {
            return Err(format!(
                "safetensors: `{name}` shape {:?} != {:?}",
                e.shape, expected_shape
            ));
        }
        let raw = &self.data[e.start..e.end];
        let n = expected_shape.iter().product::<usize>();
        if raw.len() != n * 4 {
            return Err(format!("safetensors: `{name}` tamanho invalido"));
        }
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn get_i8(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<i8>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("safetensors: tensor `{name}` ausente"))?;
        if e.dtype != "I8" {
            return Err(format!(
                "safetensors: `{name}` esperado I8, obtido {}",
                e.dtype
            ));
        }
        if e.shape != expected_shape {
            return Err(format!(
                "safetensors: `{name}` shape {:?} != {:?}",
                e.shape, expected_shape
            ));
        }
        let raw = &self.data[e.start..e.end];
        Ok(raw.iter().map(|&b| b as i8).collect())
    }

    fn get_u8(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("safetensors: tensor `{name}` ausente"))?;
        if e.dtype != "U8" {
            return Err(format!(
                "safetensors: `{name}` esperado U8, obtido {}",
                e.dtype
            ));
        }
        if e.shape != expected_shape {
            return Err(format!(
                "safetensors: `{name}` shape {:?} != {:?}",
                e.shape, expected_shape
            ));
        }
        Ok(self.data[e.start..e.end].to_vec())
    }

    fn get_f16_u16(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("safetensors: tensor `{name}` ausente"))?;
        if e.dtype != "F16" {
            return Err(format!(
                "safetensors: `{name}` esperado F16, obtido {}",
                e.dtype
            ));
        }
        if e.shape != expected_shape {
            return Err(format!(
                "safetensors: `{name}` shape {:?} != {:?}",
                e.shape, expected_shape
            ));
        }
        let raw = &self.data[e.start..e.end];
        let n = expected_shape.iter().product::<usize>();
        if raw.len() != n * 2 {
            return Err(format!("safetensors: `{name}` tamanho invalido"));
        }
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok(out)
    }
}

// ===========================================================================
// Representacao de Embeddings e Matrizes Lineares (F32 / Q8_0 / Q4_0)
// ===========================================================================

enum EmbTable {
    F32 {
        data: Vec<f32>,
        cols: usize,
    },
    Q8 {
        quants: Vec<i8>,
        scales: Vec<u16>,
        cols: usize,
    },
    Q4 {
        packed: Vec<u8>,
        scales: Vec<u16>,
        cols: usize,
    },
}

impl EmbTable {
    fn load(
        st: &SafetensorsView<'_>,
        name: &str,
        rows: usize,
        cols: usize,
        dt: RedactWeightsDType,
    ) -> Result<Self, String> {
        let bpr = cols / BLOCK_SIZE;
        match dt {
            RedactWeightsDType::F32 => Ok(Self::F32 {
                data: st.get_f32(name, &[rows, cols])?,
                cols,
            }),
            RedactWeightsDType::Q8_0 => Ok(Self::Q8 {
                quants: st.get_i8(&format!("{name}.q"), &[rows, cols])?,
                scales: st.get_f16_u16(&format!("{name}.s"), &[rows, bpr])?,
                cols,
            }),
            RedactWeightsDType::Q4_0 => Ok(Self::Q4 {
                packed: st.get_u8(&format!("{name}.q"), &[rows, cols / 2])?,
                scales: st.get_f16_u16(&format!("{name}.s"), &[rows, bpr])?,
                cols,
            }),
        }
    }

    fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::F32 { data, cols } => {
                let off = row * *cols;
                out.copy_from_slice(&data[off..off + *cols]);
            }
            Self::Q8 {
                quants,
                scales,
                cols,
            } => {
                let bpr = *cols / BLOCK_SIZE;
                let sb = row * bpr;
                let qb = row * *cols;
                for b in 0..bpr {
                    let s = f16_to_f32_local(scales[sb + b]);
                    let q = &quants[qb + b * BLOCK_SIZE..qb + (b + 1) * BLOCK_SIZE];
                    let dst = &mut out[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    for (o, &qv) in dst.iter_mut().zip(q) {
                        *o = f32::from(qv) * s;
                    }
                }
            }
            Self::Q4 {
                packed,
                scales,
                cols,
            } => {
                let bpr = *cols / BLOCK_SIZE;
                let sb = row * bpr;
                let pb = row * (*cols / 2);
                for b in 0..bpr {
                    let s = f16_to_f32_local(scales[sb + b]);
                    let p = &packed[pb + b * (BLOCK_SIZE / 2)..pb + (b + 1) * (BLOCK_SIZE / 2)];
                    let dst = &mut out[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                    for (i, &byte) in p.iter().enumerate() {
                        let lo = (byte & 0x0f) as i32 - 8;
                        let hi = ((byte >> 4) & 0x0f) as i32 - 8;
                        dst[2 * i] = (lo as f32) * s;
                        dst[2 * i + 1] = (hi as f32) * s;
                    }
                }
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * 4,
            Self::Q8 { quants, scales, .. } => quants.len() + scales.len() * 2,
            Self::Q4 { packed, scales, .. } => packed.len() + scales.len() * 2,
        }
    }
}

enum LinearMat {
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Q8Cpu(Q8Matrix),
    #[cfg(target_arch = "wasm32")]
    Q8Wasm {
        quants: Vec<i8>,
        scales: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    #[cfg(target_arch = "wasm32")]
    Q4Wasm {
        packed: Vec<u8>,
        scales: Vec<u16>,
        rows: usize,
        cols: usize,
    },
}

impl LinearMat {
    fn load(
        st: &SafetensorsView<'_>,
        name: &str,
        rows: usize,
        cols: usize,
        dt: RedactWeightsDType,
    ) -> Result<Self, String> {
        let bpr = cols / BLOCK_SIZE;
        match dt {
            RedactWeightsDType::F32 => Ok(Self::F32 {
                data: st.get_f32(name, &[rows, cols])?,
                rows,
                cols,
            }),
            RedactWeightsDType::Q8_0 => {
                let quants = st.get_i8(&format!("{name}.q"), &[rows, cols])?;
                let scales = st.get_f16_u16(&format!("{name}.s"), &[rows, bpr])?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    Ok(Self::Q8Cpu(Q8Matrix::from_blocks_i8_packed(
                        &quants, &scales, rows, cols,
                    )))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    Ok(Self::Q8Wasm {
                        quants,
                        scales,
                        rows,
                        cols,
                    })
                }
            }
            RedactWeightsDType::Q4_0 => {
                let packed = st.get_u8(&format!("{name}.q"), &[rows, cols / 2])?;
                let scales = st.get_f16_u16(&format!("{name}.s"), &[rows, bpr])?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    // Em CPU nativa, cada nibble signed [-8..+7] cabe exatamente em i8 sem perda
                    // com a mesma escala FP16 por bloco de 32 -> usa kernels SIMD Q8_0 (i8mm/sdot/AVX2)
                    // com resultado matematicamente identico ao Q4_0!
                    let mut quants = Vec::with_capacity(rows * cols);
                    for &byte in &packed {
                        quants.push(((byte & 0x0f) as i8) - 8);
                        quants.push((((byte >> 4) & 0x0f) as i8) - 8);
                    }
                    Ok(Self::Q8Cpu(Q8Matrix::from_blocks_i8_packed(
                        &quants, &scales, rows, cols,
                    )))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    Ok(Self::Q4Wasm {
                        packed,
                        scales,
                        rows,
                        cols,
                    })
                }
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * 4,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Q8Cpu(m) => m.quants.len() + m.scales.len() * 2 + m.neg_block_sums.len() * 2,
            #[cfg(target_arch = "wasm32")]
            Self::Q8Wasm { quants, scales, .. } => quants.len() + scales.len() * 2,
            #[cfg(target_arch = "wasm32")]
            Self::Q4Wasm { packed, scales, .. } => packed.len() + scales.len() * 2,
        }
    }
}

struct ModernBertLayer {
    attn_norm: Option<Vec<f32>>, // None na camada 0 (Identity no ModernBertModel)
    wqkv: LinearMat,             // [3*H, H]
    wo_attn: LinearMat,          // [H, H]
    mlp_norm: Vec<f32>,          // [H]
    wi_mlp: LinearMat,           // [2*FFN, H]
    wo_mlp: LinearMat,           // [H, FFN]
}

// ===========================================================================
// Operadores portaveis (LayerNorm sem bias, GELU exato, RoPE/Atencao WASM)
// ===========================================================================

#[cfg(target_arch = "wasm32")]
#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max_err < 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT_2: f32 = 0.7071067811865476;
    0.5 * x * (1.0 + erf_approx(x * INV_SQRT_2))
}

#[inline]
fn layer_norm_no_bias_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let h = w.len();
    let m = x.len() / h;
    for r in 0..m {
        let xr = &x[r * h..(r + 1) * h];
        let or = &mut out[r * h..(r + 1) * h];
        let mut sum = 0.0f32;
        for &v in xr {
            sum += v;
        }
        let mean = sum / (h as f32);
        let mut var = 0.0f32;
        for &v in xr {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / (h as f32) + eps).sqrt();
        for j in 0..h {
            or[j] = (xr[j] - mean) * inv * w[j];
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn linear_wasm(x: &[f32], mat: &LinearMat, out: &mut [f32]) {
    match mat {
        LinearMat::F32 { data, rows, cols } => {
            let m = x.len() / *cols;
            for r in 0..m {
                let xr = &x[r * *cols..(r + 1) * *cols];
                let or = &mut out[r * *rows..(r + 1) * *rows];
                for o in 0..*rows {
                    let wr = &data[o * *cols..(o + 1) * *cols];
                    let mut acc = 0.0f32;
                    for k in 0..*cols {
                        acc += xr[k] * wr[k];
                    }
                    or[o] = acc;
                }
            }
        }
        LinearMat::Q8Wasm {
            quants,
            scales,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            for r in 0..m {
                let xr = &x[r * *cols..(r + 1) * *cols];
                let or = &mut out[r * *rows..(r + 1) * *rows];
                for o in 0..*rows {
                    let sb = o * bpr;
                    let qb = o * *cols;
                    let mut acc = 0.0f32;
                    for b in 0..bpr {
                        let s = f16_to_f32_local(scales[sb + b]);
                        let xb = &xr[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                        let wb = &quants[qb + b * BLOCK_SIZE..qb + (b + 1) * BLOCK_SIZE];
                        let mut sub = 0.0f32;
                        for k in 0..BLOCK_SIZE {
                            sub += xb[k] * f32::from(wb[k]);
                        }
                        acc += sub * s;
                    }
                    or[o] = acc;
                }
            }
        }
        LinearMat::Q4Wasm {
            packed,
            scales,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            let half_cols = *cols / 2;
            for r in 0..m {
                let xr = &x[r * *cols..(r + 1) * *cols];
                let or = &mut out[r * *rows..(r + 1) * *rows];
                for o in 0..*rows {
                    let sb = o * bpr;
                    let pb = o * half_cols;
                    let mut acc = 0.0f32;
                    for b in 0..bpr {
                        let s = f16_to_f32_local(scales[sb + b]);
                        let xb = &xr[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                        let wb =
                            &packed[pb + b * (BLOCK_SIZE / 2)..pb + (b + 1) * (BLOCK_SIZE / 2)];
                        let mut sub = 0.0f32;
                        for k in 0..(BLOCK_SIZE / 2) {
                            let byte = wb[k];
                            let lo = ((byte & 0x0f) as i32 - 8) as f32;
                            let hi = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                            sub += xb[2 * k] * lo + xb[2 * k + 1] * hi;
                        }
                        acc += sub * s;
                    }
                    or[o] = acc;
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
struct RopeWasm {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

#[cfg(target_arch = "wasm32")]
impl RopeWasm {
    fn new(max_len: usize, head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let inv: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64))
            .collect();
        let mut cos = Vec::with_capacity(max_len * half);
        let mut sin = Vec::with_capacity(max_len * half);
        for p in 0..max_len {
            for &f in &inv {
                let a = (p as f64) * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        Self { cos, sin }
    }
}

// ===========================================================================
// RedactModel: Modelo completo (Tokenizer + ModernBERT + CRF + Atlantico det/post)
// ===========================================================================

pub struct RedactModel {
    pub cfg: RedactConfig,
    pub tokenizer: RedactBpeTokenizer,
    emb: EmbTable,
    emb_norm: Vec<f32>,
    layers: Vec<ModernBertLayer>,
    final_norm: Vec<f32>,
    cls_weight: Vec<f32>,      // [num_tags, hidden_size]
    cls_bias: Vec<f32>,        // [num_tags]
    crf_transitions: Vec<f32>, // [num_tags, num_tags]
    #[cfg(not(target_arch = "wasm32"))]
    zero_beta: Vec<f32>,
    #[cfg(not(target_arch = "wasm32"))]
    rope_local: Rope,
    #[cfg(not(target_arch = "wasm32"))]
    rope_global: Rope,
    #[cfg(not(target_arch = "wasm32"))]
    pool: ThreadPool,
    #[cfg(target_arch = "wasm32")]
    rope_local: RopeWasm,
    #[cfg(target_arch = "wasm32")]
    rope_global: RopeWasm,
}

impl RedactModel {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(dir: &std::path::Path, threads: usize) -> Result<Self, String> {
        let cfg_path = dir.join("atlantico.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
        let tok_str = std::fs::read_to_string(dir.join("tokenizer.json"))
            .map_err(|e| format!("{}/tokenizer.json: {e}", dir.display()))?;
        let weights_bytes = std::fs::read(dir.join("model.safetensors"))
            .map_err(|e| format!("{}/model.safetensors: {e}", dir.display()))?;
        Self::from_bytes(&cfg_str, &tok_str, &weights_bytes, threads)
    }

    pub fn from_bytes(
        cfg_json: &str,
        tok_json: &str,
        weights_bytes: &[u8],
        threads: usize,
    ) -> Result<Self, String> {
        let cfg = RedactConfig::from_json(cfg_json)?;
        let tokenizer = RedactBpeTokenizer::from_json(tok_json)?;
        let st = SafetensorsView::parse(weights_bytes)?;
        let dt = cfg.weights_dtype;
        let h = cfg.hidden_size;
        let ffn = cfg.intermediate_size;
        let nt = cfg.num_tags();

        let emb = EmbTable::load(
            &st,
            "embeddings.tok_embeddings.weight",
            cfg.vocab_size,
            h,
            dt,
        )?;
        let emb_norm = st.get_f32("embeddings.norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let attn_norm = if i == 0 {
                None
            } else {
                Some(st.get_f32(&format!("layers.{i}.attn_norm.weight"), &[h])?)
            };
            let wqkv = LinearMat::load(&st, &format!("layers.{i}.attn.Wqkv.weight"), 3 * h, h, dt)?;
            let wo_attn = LinearMat::load(&st, &format!("layers.{i}.attn.Wo.weight"), h, h, dt)?;
            let mlp_norm = st.get_f32(&format!("layers.{i}.mlp_norm.weight"), &[h])?;
            let wi_mlp =
                LinearMat::load(&st, &format!("layers.{i}.mlp.Wi.weight"), 2 * ffn, h, dt)?;
            let wo_mlp = LinearMat::load(&st, &format!("layers.{i}.mlp.Wo.weight"), h, ffn, dt)?;
            layers.push(ModernBertLayer {
                attn_norm,
                wqkv,
                wo_attn,
                mlp_norm,
                wi_mlp,
                wo_mlp,
            });
        }

        let final_norm = st.get_f32("final_norm.weight", &[h])?;
        let cls_weight = st.get_f32("classifier.weight", &[nt, h])?;
        let cls_bias = st.get_f32("classifier.bias", &[nt])?;
        let crf_transitions = st.get_f32("crf.transitions", &[nt, nt])?;

        let hd = cfg.head_dim();

        #[cfg(not(target_arch = "wasm32"))]
        let (zero_beta, rope_local, rope_global, pool) = {
            let n_threads = if threads == 0 {
                CpuInfo::detect().threads
            } else {
                threads
            };
            (
                vec![0.0f32; h],
                Rope::new(cfg.max_len, hd, cfg.local_rope_theta),
                Rope::new(cfg.max_len, hd, cfg.global_rope_theta),
                ThreadPool::new(n_threads),
            )
        };

        #[cfg(target_arch = "wasm32")]
        let (rope_local, rope_global) = {
            let _ = threads;
            (
                RopeWasm::new(cfg.max_len, hd, cfg.local_rope_theta),
                RopeWasm::new(cfg.max_len, hd, cfg.global_rope_theta),
            )
        };

        Ok(Self {
            cfg,
            tokenizer,
            emb,
            emb_norm,
            layers,
            final_norm,
            cls_weight,
            cls_bias,
            crf_transitions,
            #[cfg(not(target_arch = "wasm32"))]
            zero_beta,
            rope_local,
            rope_global,
            #[cfg(not(target_arch = "wasm32"))]
            pool,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = self.emb.memory_bytes()
            + (self.emb_norm.len()
                + self.final_norm.len()
                + self.cls_weight.len()
                + self.cls_bias.len()
                + self.crf_transitions.len())
                * 4;
        for l in &self.layers {
            total += l.wqkv.memory_bytes()
                + l.wo_attn.memory_bytes()
                + l.wi_mlp.memory_bytes()
                + l.wo_mlp.memory_bytes()
                + l.mlp_norm.len() * 4
                + l.attn_norm.as_ref().map_or(0, |v| v.len() * 4);
        }
        total
    }

    /// Executa o forward completo (embeddings + 22 camadas ModernBERT + final_norm + classifier)
    /// para uma sequencia `input_ids` (incluindo `<bos>` e `<eos>`) e retorna emissoes `[L * num_tags]`.
    pub fn forward_emissions(&self, input_ids: &[u32]) -> Result<Vec<f32>, String> {
        let t = input_ids.len();
        if t == 0 || t > self.cfg.max_len {
            return Err(format!(
                "sequencia de tamanho {t} fora de 1..={}",
                self.cfg.max_len
            ));
        }
        for &id in input_ids {
            if (id as usize) >= self.cfg.vocab_size {
                return Err(format!(
                    "token id {id} >= vocab_size {}",
                    self.cfg.vocab_size
                ));
            }
        }
        let h_dim = self.cfg.hidden_size;
        let ffn = self.cfg.intermediate_size;
        let heads = self.cfg.num_heads;
        let nt = self.cfg.num_tags();
        let half_w = self.cfg.local_attention / 2;

        // 1) Embeddings + emb_norm (LayerNorm sem bias)
        let mut h = vec![0.0f32; t * h_dim];
        let mut xn = vec![0.0f32; t * h_dim];
        for (i, &id) in input_ids.iter().enumerate() {
            self.emb
                .dequantize_row(id as usize, &mut xn[i * h_dim..(i + 1) * h_dim]);
        }
        layer_norm_no_bias_rows(&xn, &self.emb_norm, self.cfg.norm_eps, &mut h);

        // Scratchpads reutilizados pelas 22 camadas
        let mut qkv = vec![0.0f32; t * 3 * h_dim];
        let mut q_hm = vec![0.0f32; t * h_dim];
        let mut k_hm = vec![0.0f32; t * h_dim];
        let mut v_hm = vec![0.0f32; t * h_dim];
        let mut attn_out = vec![0.0f32; t * h_dim];
        let mut proj = vec![0.0f32; t * h_dim];
        let mut wgu = vec![0.0f32; t * 2 * ffn];
        let mut gate = vec![0.0f32; t * ffn];

        #[cfg(not(target_arch = "wasm32"))]
        {
            let is_q8 = self.cfg.weights_dtype != RedactWeightsDType::F32;
            let mut act_q8 = ActQ8::default();
            if is_q8 {
                act_q8.ensure(t, ffn.max(h_dim));
            }
            let pos: Vec<u32> = (0..t as u32).collect();
            let cu_seqlens: [u32; 2] = [0, t as u32];

            for (i, layer) in self.layers.iter().enumerate() {
                // Attn norm (Identity na camada 0, LayerNorm sem bias nas demais)
                let attn_in: &[f32] = if let Some(ref norm_w) = layer.attn_norm {
                    if is_q8 {
                        ops::layer_norm_q8(
                            &h,
                            norm_w,
                            &self.zero_beta,
                            self.cfg.norm_eps,
                            &mut xn,
                            &mut act_q8,
                            &self.pool,
                        );
                    } else {
                        layer_norm_no_bias_rows(&h, norm_w, self.cfg.norm_eps, &mut xn);
                    }
                    &xn
                } else {
                    if is_q8 {
                        ops::quantize_activations_q8(&h, h_dim, &mut act_q8, &self.pool);
                    }
                    &h
                };

                Self::apply_linear_cpu(
                    attn_in,
                    is_q8.then_some(&act_q8),
                    &layer.wqkv,
                    &mut qkv,
                    &self.pool,
                );

                let global = self.cfg.is_global_layer(i);
                let rope = if global {
                    &self.rope_global
                } else {
                    &self.rope_local
                };
                rope.apply_qkv_to_head_major(
                    &qkv, &pos, heads, &mut q_hm, &mut k_hm, &mut v_hm, &self.pool,
                );

                let hw = (!global).then_some(half_w);
                ops::attention_streaming_hm(
                    (&q_hm, &k_hm, &v_hm),
                    &cu_seqlens,
                    heads,
                    hw,
                    &mut attn_out,
                    &self.pool,
                );

                if is_q8 {
                    ops::quantize_activations_q8(&attn_out, h_dim, &mut act_q8, &self.pool);
                }
                Self::apply_linear_cpu(
                    &attn_out,
                    is_q8.then_some(&act_q8),
                    &layer.wo_attn,
                    &mut proj,
                    &self.pool,
                );
                for (hv, &pv) in h.iter_mut().zip(&proj) {
                    *hv += pv;
                }

                // MLP norm + GeGLU + Wo + residual
                if is_q8 {
                    ops::layer_norm_q8(
                        &h,
                        &layer.mlp_norm,
                        &self.zero_beta,
                        self.cfg.norm_eps,
                        &mut xn,
                        &mut act_q8,
                        &self.pool,
                    );
                } else {
                    layer_norm_no_bias_rows(&h, &layer.mlp_norm, self.cfg.norm_eps, &mut xn);
                }
                Self::apply_linear_cpu(
                    &xn,
                    is_q8.then_some(&act_q8),
                    &layer.wi_mlp,
                    &mut wgu,
                    &self.pool,
                );
                ops::geglu_q8(
                    &wgu,
                    ffn,
                    &mut gate,
                    is_q8.then_some(&mut act_q8),
                    &self.pool,
                );
                Self::apply_linear_cpu(
                    &gate,
                    is_q8.then_some(&act_q8),
                    &layer.wo_mlp,
                    &mut proj,
                    &self.pool,
                );
                for (hv, &pv) in h.iter_mut().zip(&proj) {
                    *hv += pv;
                }
            }

            // Final LayerNorm + classifier Linear(H -> 25, bias)
            layer_norm_no_bias_rows(&h, &self.final_norm, self.cfg.norm_eps, &mut xn);
            let mut emissions = vec![0.0f32; t * nt];
            ops::linear(
                &xn,
                &self.cls_weight,
                Some(&self.cls_bias),
                h_dim,
                nt,
                &mut emissions,
                &self.pool,
            );
            return Ok(emissions);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let hd = self.cfg.head_dim();
            let half = hd / 2;
            let scale = (hd as f32).sqrt().recip();
            let mut scores = vec![0.0f32; t];

            for (i, layer) in self.layers.iter().enumerate() {
                let attn_in: &[f32] = if let Some(ref norm_w) = layer.attn_norm {
                    layer_norm_no_bias_rows(&h, norm_w, self.cfg.norm_eps, &mut xn);
                    &xn
                } else {
                    &h
                };
                linear_wasm(attn_in, &layer.wqkv, &mut qkv);

                // RoPE + transposicao head-major
                let global = self.cfg.is_global_layer(i);
                let rope = if global {
                    &self.rope_global
                } else {
                    &self.rope_local
                };
                for r in 0..t {
                    let c = &rope.cos[r * half..(r + 1) * half];
                    let s = &rope.sin[r * half..(r + 1) * half];
                    let row = &qkv[r * 3 * h_dim..(r + 1) * 3 * h_dim];
                    for hd_i in 0..heads {
                        let dst_off = (hd_i * t + r) * hd;
                        let qs = &row[hd_i * hd..(hd_i + 1) * hd];
                        let ks = &row[h_dim + hd_i * hd..h_dim + (hd_i + 1) * hd];
                        let vs = &row[2 * h_dim + hd_i * hd..2 * h_dim + (hd_i + 1) * hd];
                        let qd = &mut q_hm[dst_off..dst_off + hd];
                        let kd = &mut k_hm[dst_off..dst_off + hd];
                        let vd = &mut v_hm[dst_off..dst_off + hd];
                        for k in 0..half {
                            qd[k] = qs[k] * c[k] - qs[k + half] * s[k];
                            qd[k + half] = qs[k + half] * c[k] + qs[k] * s[k];
                            kd[k] = ks[k] * c[k] - ks[k + half] * s[k];
                            kd[k + half] = ks[k + half] * c[k] + ks[k] * s[k];
                        }
                        vd.copy_from_slice(vs);
                    }
                }

                // Atencao multi-head (global ou janela local |r - j| <= half_w)
                attn_out.fill(0.0);
                for hd_i in 0..heads {
                    let hbase = hd_i * t * hd;
                    for r in 0..t {
                        let j0 = if global { 0 } else { r.saturating_sub(half_w) };
                        let j1 = if global { t } else { (r + half_w + 1).min(t) };
                        let qr = &q_hm[hbase + r * hd..hbase + (r + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for j in j0..j1 {
                            let kj = &k_hm[hbase + j * hd..hbase + (j + 1) * hd];
                            let mut dot = 0.0f32;
                            for k in 0..hd {
                                dot += qr[k] * kj[k];
                            }
                            let sc = dot * scale;
                            scores[j] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut denom = 0.0f32;
                        for j in j0..j1 {
                            let ex = (scores[j] - mx).exp();
                            scores[j] = ex;
                            denom += ex;
                        }
                        let inv_d = 1.0 / denom;
                        let dst = &mut attn_out[r * h_dim + hd_i * hd..r * h_dim + (hd_i + 1) * hd];
                        for j in j0..j1 {
                            let w = scores[j] * inv_d;
                            let vj = &v_hm[hbase + j * hd..hbase + (j + 1) * hd];
                            for k in 0..hd {
                                dst[k] += w * vj[k];
                            }
                        }
                    }
                }

                linear_wasm(&attn_out, &layer.wo_attn, &mut proj);
                for (hv, &pv) in h.iter_mut().zip(&proj) {
                    *hv += pv;
                }

                layer_norm_no_bias_rows(&h, &layer.mlp_norm, self.cfg.norm_eps, &mut xn);
                linear_wasm(&xn, &layer.wi_mlp, &mut wgu);
                for r in 0..t {
                    let row = &wgu[r * 2 * ffn..(r + 1) * 2 * ffn];
                    let dst = &mut gate[r * ffn..(r + 1) * ffn];
                    for k in 0..ffn {
                        dst[k] = gelu_exact(row[k]) * row[ffn + k];
                    }
                }
                linear_wasm(&gate, &layer.wo_mlp, &mut proj);
                for (hv, &pv) in h.iter_mut().zip(&proj) {
                    *hv += pv;
                }
            }

            layer_norm_no_bias_rows(&h, &self.final_norm, self.cfg.norm_eps, &mut xn);
            let mut emissions = vec![0.0f32; t * nt];
            for r in 0..t {
                let xr = &xn[r * h_dim..(r + 1) * h_dim];
                let er = &mut emissions[r * nt..(r + 1) * nt];
                for o in 0..nt {
                    let wr = &self.cls_weight[o * h_dim..(o + 1) * h_dim];
                    let mut acc = self.cls_bias[o];
                    for k in 0..h_dim {
                        acc += xr[k] * wr[k];
                    }
                    er[o] = acc;
                }
            }
            Ok(emissions)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_linear_cpu(
        x: &[f32],
        act_q8: Option<&ActQ8>,
        mat: &LinearMat,
        out: &mut [f32],
        pool: &ThreadPool,
    ) {
        match mat {
            LinearMat::F32 { data, rows, cols } => {
                ops::linear(x, data, None, *cols, *rows, out, pool);
            }
            LinearMat::Q8Cpu(q8) => {
                if let Some(aq) = act_q8 {
                    ops::linear_q8(aq, q8, None, out, pool);
                } else {
                    let mut tmp = ActQ8::default();
                    ops::quantize_activations_q8(x, q8.cols, &mut tmp, pool);
                    ops::linear_q8(&tmp, q8, None, out, pool);
                }
            }
        }
    }

    /// Inferencia neural completa em `texto` (com janelamento 4096/3072 se necessario),
    /// retornando spans neurais prontos para reconciliacao no `redigir()`.
    pub fn extrair_spans_neurais(
        &self,
        texto: &str,
        perfil: Perfil,
        usar_calibracao: bool,
    ) -> Result<Vec<SpanNeural>, String> {
        let (ids_c, offs_c) = self.tokenizer.encode_with_byte_offsets(texto);
        if ids_c.is_empty() {
            return Ok(Vec::new());
        }
        let n = ids_c.len();
        let max_c = self.cfg.max_len - 2;
        let stride_c = self.cfg.stride.min(max_c);
        let nt = self.cfg.num_tags();

        let (inv_t, bias): (f32, &[f32]) = if usar_calibracao {
            let b = match perfil {
                Perfil::Strict => &self.cfg.bias_strict,
                Perfil::Balanced => &self.cfg.bias_balanced,
            };
            (1.0 / self.cfg.temperatura, b.as_slice())
        } else {
            (1.0, &[])
        };
        let label_refs: Vec<&str> = self.cfg.tags_bioes.iter().map(String::as_str).collect();

        // Monta janelas com posse central identica a `preparar_janelas_dataset`
        let mut starts: Vec<usize> = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            starts.push(pos);
            if pos + max_c >= n {
                break;
            }
            pos += stride_c;
        }

        let mut tags_full: Vec<usize> = Vec::with_capacity(n);
        let mut offs_full: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut probs_full: Vec<f32> = Vec::with_capacity(n);

        for (w_i, &st) in starts.iter().enumerate() {
            let en = (st + max_c).min(n);
            let lc = en - st;
            let mut input_ids = Vec::with_capacity(lc + 2);
            input_ids.push(self.tokenizer.bos_id);
            input_ids.extend_from_slice(&ids_c[st..en]);
            input_ids.push(self.tokenizer.eos_id);

            let em_full = self.forward_emissions(&input_ids)?;
            // Fatiar conteudo (sem <bos> e <eos>) e aplicar calibracao (em / T + bias)
            let mut em_c = vec![0.0f32; lc * nt];
            for r in 0..lc {
                let src = &em_full[(r + 1) * nt..(r + 2) * nt];
                let dst = &mut em_c[r * nt..(r + 1) * nt];
                if !bias.is_empty() {
                    for k in 0..nt {
                        dst[k] = src[k] * inv_t + bias[k];
                    }
                } else {
                    dst.copy_from_slice(src);
                }
            }

            let path = viterbi_bioes(&em_c, Some(&self.crf_transitions), lc, &label_refs)?;

            let ks = if w_i == 0 {
                0
            } else {
                let prev_en = (starts[w_i - 1] + max_c).min(n);
                prev_en.saturating_sub(st) / 2
            };
            let ke = if w_i == starts.len() - 1 {
                lc
            } else {
                let next_st = starts[w_i + 1];
                let ov_next = en.saturating_sub(next_st);
                lc - (ov_next - ov_next / 2)
            };

            tags_full.extend_from_slice(&path[ks..ke]);
            offs_full.extend_from_slice(&offs_c[st + ks..st + ke]);
            probs_full.resize(tags_full.len(), 0.99);
        }

        Ok(decodificar_spans_bioes_com_texto(
            texto,
            &tags_full,
            &probs_full,
            &offs_full,
            &label_refs,
        ))
    }

    /// Executa a pilha completa do Atlantico Redact (tokenizer + ModernBERT + CRF +
    /// validadores deterministicos Rust + reconciliacao + coreferencia + mascaramento).
    pub fn redigir_completo(
        &self,
        texto: &str,
        perfil: Perfil,
        regions: u32,
        incluir_nao_mascarados: bool,
        usar_calibracao: bool,
    ) -> Result<SaidaContrato, String> {
        let neurais = self.extrair_spans_neurais(texto, perfil, usar_calibracao)?;
        Ok(redigir(
            texto,
            perfil,
            regions,
            neurais,
            incluir_nao_mascarados,
        ))
    }
}
