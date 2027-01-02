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
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    Q8Wasm {
        quants: Vec<i8>,
        scales: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    Q4Wasm {
        packed: Vec<u8>,
        scales: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    Q8Wasm {
        quants_p4: Vec<i8>,
        scales_p4: Vec<f32>,
        neg64_wsum_p4: Vec<i32>,
        quants_tail: Vec<i8>,
        scales_tail: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    Q4Wasm {
        // Nibbles unsigned [0..15] empacotados em paineis de 4 linhas:
        // como w_u4 <= 15 <= 127 (bit 7 == 0), entra como operando `i7x16` enquanto
        // a ativacao entra em 8 bits completos `i8 [-127..+127]` (exato ao CPU nativo!).
        w_u4_p4: Vec<u8>,
        scales_p4: Vec<f32>,
        packed_tail: Vec<u8>,
        scales_tail: Vec<u16>,
        rows: usize,
        cols: usize,
    },
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
fn pack_q4_relaxed_p4(packed: &[u8], scales: &[u16], rows: usize, cols: usize) -> LinearMat {
    let bpr = cols / BLOCK_SIZE;
    let half_cols = cols / 2;
    let n_panels = rows / 4;
    let rem = rows % 4;
    let mut w_u4_p4 = vec![0u8; n_panels * bpr * 4 * BLOCK_SIZE];
    let mut scales_p4 = vec![0.0f32; n_panels * bpr * 4];
    for p in 0..n_panels {
        let o0 = p * 4;
        for b in 0..bpr {
            let s_dst = (p * bpr + b) * 4;
            let q_dst = (p * bpr + b) * (4 * BLOCK_SIZE);
            for ri in 0..4 {
                let o = o0 + ri;
                scales_p4[s_dst + ri] = f16_to_f32_local(scales[o * bpr + b]);
                let src = &packed[o * half_cols + b * (BLOCK_SIZE / 2)
                    ..o * half_cols + (b + 1) * (BLOCK_SIZE / 2)];
                let dst = &mut w_u4_p4[q_dst + ri * BLOCK_SIZE..q_dst + (ri + 1) * BLOCK_SIZE];
                for (j, &byte) in src.iter().enumerate() {
                    dst[2 * j] = byte & 0x0f;
                    dst[2 * j + 1] = (byte >> 4) & 0x0f;
                }
            }
        }
    }
    let packed_tail = if rem > 0 {
        packed[(n_panels * 4) * half_cols..].to_vec()
    } else {
        Vec::new()
    };
    let scales_tail = if rem > 0 {
        scales[(n_panels * 4) * bpr..].to_vec()
    } else {
        Vec::new()
    };
    LinearMat::Q4Wasm {
        w_u4_p4,
        scales_p4,
        packed_tail,
        scales_tail,
        rows,
        cols,
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
fn pack_q8_relaxed_p4(quants: &[i8], scales: &[u16], rows: usize, cols: usize) -> LinearMat {
    let bpr = cols / BLOCK_SIZE;
    let n_panels = rows / 4;
    let rem = rows % 4;
    let mut quants_p4 = vec![0i8; n_panels * bpr * 4 * BLOCK_SIZE];
    let mut scales_p4 = vec![0.0f32; n_panels * bpr * 4];
    let mut neg64_wsum_p4 = vec![0i32; n_panels * bpr * 4];
    for p in 0..n_panels {
        let o0 = p * 4;
        for b in 0..bpr {
            let s_dst = (p * bpr + b) * 4;
            let q_dst = (p * bpr + b) * (4 * BLOCK_SIZE);
            for ri in 0..4 {
                let o = o0 + ri;
                scales_p4[s_dst + ri] = f16_to_f32_local(scales[o * bpr + b]);
                let src = &quants[o * cols + b * BLOCK_SIZE..o * cols + (b + 1) * BLOCK_SIZE];
                let dst = &mut quants_p4[q_dst + ri * BLOCK_SIZE..q_dst + (ri + 1) * BLOCK_SIZE];
                dst.copy_from_slice(src);
                let mut wsum = 0i32;
                for &qv in src {
                    wsum += i32::from(qv);
                }
                neg64_wsum_p4[s_dst + ri] = -64 * wsum;
            }
        }
    }
    let quants_tail = if rem > 0 {
        quants[(n_panels * 4) * cols..].to_vec()
    } else {
        Vec::new()
    };
    let scales_tail = if rem > 0 {
        scales[(n_panels * 4) * bpr..].to_vec()
    } else {
        Vec::new()
    };
    LinearMat::Q8Wasm {
        quants_p4,
        scales_p4,
        neg64_wsum_p4,
        quants_tail,
        scales_tail,
        rows,
        cols,
    }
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
                #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
                {
                    Ok(Self::Q8Wasm {
                        quants,
                        scales,
                        rows,
                        cols,
                    })
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
                {
                    Ok(pack_q8_relaxed_p4(&quants, &scales, rows, cols))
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
                #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
                {
                    Ok(Self::Q4Wasm {
                        packed,
                        scales,
                        rows,
                        cols,
                    })
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
                {
                    Ok(pack_q4_relaxed_p4(&packed, &scales, rows, cols))
                }
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * 4,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Q8Cpu(m) => m.quants.len() + m.scales.len() * 2 + m.neg_block_sums.len() * 2,
            #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
            Self::Q8Wasm { quants, scales, .. } => quants.len() + scales.len() * 2,
            #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
            Self::Q4Wasm { packed, scales, .. } => packed.len() + scales.len() * 2,
            #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
            Self::Q8Wasm {
                quants_p4,
                scales_p4,
                neg64_wsum_p4,
                quants_tail,
                scales_tail,
                ..
            } => {
                quants_p4.len()
                    + scales_p4.len() * 4
                    + neg64_wsum_p4.len() * 4
                    + quants_tail.len()
                    + scales_tail.len() * 2
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
            Self::Q4Wasm {
                w_u4_p4,
                scales_p4,
                packed_tail,
                scales_tail,
                ..
            } => w_u4_p4.len() + scales_p4.len() * 4 + packed_tail.len() + scales_tail.len() * 2,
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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let inv_h = 1.0 / (h as f32);
        let wp = w.as_ptr();
        for r in 0..m {
            let xr = unsafe { x.as_ptr().add(r * h) };
            let or = unsafe { out.as_mut_ptr().add(r * h) };
            let mut vs = f32x4_splat(0.0);
            let mut j = 0usize;
            while j + 4 <= h {
                vs = f32x4_add(vs, unsafe { v128_load(xr.add(j) as *const v128) });
                j += 4;
            }
            let mut sum = f32x4_extract_lane::<0>(vs)
                + f32x4_extract_lane::<1>(vs)
                + f32x4_extract_lane::<2>(vs)
                + f32x4_extract_lane::<3>(vs);
            while j < h {
                sum += unsafe { *xr.add(j) };
                j += 1;
            }
            let mean = sum * inv_h;
            let vmean = f32x4_splat(mean);
            let mut vv = f32x4_splat(0.0);
            j = 0;
            while j + 4 <= h {
                let d = f32x4_sub(unsafe { v128_load(xr.add(j) as *const v128) }, vmean);
                vv = f32x4_add(vv, f32x4_mul(d, d));
                j += 4;
            }
            let mut var = f32x4_extract_lane::<0>(vv)
                + f32x4_extract_lane::<1>(vv)
                + f32x4_extract_lane::<2>(vv)
                + f32x4_extract_lane::<3>(vv);
            while j < h {
                let d = unsafe { *xr.add(j) } - mean;
                var += d * d;
                j += 1;
            }
            let inv = 1.0 / (var * inv_h + eps).sqrt();
            let vinv = f32x4_splat(inv);
            j = 0;
            while j + 4 <= h {
                let xv = unsafe { v128_load(xr.add(j) as *const v128) };
                let wv = unsafe { v128_load(wp.add(j) as *const v128) };
                let y = f32x4_mul(f32x4_mul(f32x4_sub(xv, vmean), vinv), wv);
                unsafe { v128_store(or.add(j) as *mut v128, y) };
                j += 4;
            }
            while j < h {
                unsafe { *or.add(j) = (*xr.add(j) - mean) * inv * *wp.add(j) };
                j += 1;
            }
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
struct WasmLinearScratch {
    w_panel_a: Vec<f32>,
    w_panel_b: Vec<f32>,
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
struct WasmLinearScratch {
    tile_u7: Vec<u8>,
    tile_s: Vec<f32>,
    tile_neg8_xsum: Vec<i32>,
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
struct WasmLinearScratch;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const WASM_MR_TILE: usize = 256;

#[cfg(target_arch = "wasm32")]
impl WasmLinearScratch {
    fn new(max_k: usize) -> Self {
        #[cfg(target_feature = "relaxed-simd")]
        {
            let max_bpr = max_k / BLOCK_SIZE;
            Self {
                tile_u7: vec![0u8; WASM_MR_TILE * max_k],
                tile_s: vec![0.0f32; WASM_MR_TILE * max_bpr],
                tile_neg8_xsum: vec![0i32; WASM_MR_TILE * max_bpr],
            }
        }
        #[cfg(all(target_feature = "simd128", not(target_feature = "relaxed-simd")))]
        {
            Self {
                w_panel_a: vec![0.0f32; max_k * 4],
                w_panel_b: vec![0.0f32; max_k * 4],
            }
        }
        #[cfg(not(target_feature = "simd128"))]
        {
            let _ = max_k;
            Self
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn fast_exp_f32x4_wasm(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let lo = f32x4_splat(-87.336_55);
    let hi = f32x4_splat(88.376_26);
    let underflow = f32x4_lt(x, lo);
    let xc = f32x4_min(f32x4_max(x, lo), hi);
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(std::f32::consts::LOG2_E)));
    let r = f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_145_75)));
    let r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(1.428_606_8e-6)));
    let mut p = f32x4_add(
        f32x4_splat(0.008_333_334),
        f32x4_mul(r, f32x4_splat(0.001_388_889)),
    );
    p = f32x4_add(f32x4_splat(0.041_666_668), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(0.166_666_67), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(0.5), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    p = f32x4_add(f32x4_splat(1.0), f32x4_mul(r, p));
    let ki = i32x4_add(i32x4_trunc_sat_f32x4(kf), i32x4_splat(127));
    let pow2 = i32x4_shl(ki, 23);
    v128_bitselect(f32x4_splat(0.0), f32x4_mul(p, pow2), underflow)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn gelu_f32x4_wasm(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let z = f32x4_mul(x, f32x4_splat(std::f32::consts::FRAC_1_SQRT_2));
    let a = f32x4_abs(z);
    let denom = f32x4_add(f32x4_splat(1.0), f32x4_mul(a, f32x4_splat(0.327_591_1)));
    let t = f32x4_div(f32x4_splat(1.0), denom);
    let mut poly = f32x4_add(
        f32x4_splat(-1.453_152_1),
        f32x4_mul(t, f32x4_splat(1.061_405_4)),
    );
    poly = f32x4_add(f32x4_splat(1.421_413_8), f32x4_mul(t, poly));
    poly = f32x4_add(f32x4_splat(-0.284_496_72), f32x4_mul(t, poly));
    poly = f32x4_add(f32x4_splat(0.254_829_6), f32x4_mul(t, poly));
    poly = f32x4_mul(poly, t);
    let e = fast_exp_f32x4_wasm(f32x4_neg(f32x4_mul(a, a)));
    let erf_abs = f32x4_sub(f32x4_splat(1.0), f32x4_mul(poly, e));
    let sign_mask = u32x4_splat(0x8000_0000);
    let erf_v = v128_bitselect(z, erf_abs, sign_mask);
    f32x4_mul(
        f32x4_mul(f32x4_splat(0.5), x),
        f32x4_add(f32x4_splat(1.0), erf_v),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn geglu_row_wasm(gate_in: &[f32], up_in: &[f32], dst: &mut [f32]) {
    use core::arch::wasm32::*;
    let n = dst.len();
    let gp = gate_in.as_ptr();
    let up = up_in.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut k = 0usize;
    while k + 4 <= n {
        let g = gelu_f32x4_wasm(v128_load(gp.add(k) as *const v128));
        let u = v128_load(up.add(k) as *const v128);
        v128_store(dp.add(k) as *mut v128, f32x4_mul(g, u));
        k += 4;
    }
    while k < n {
        *dp.add(k) = gelu_exact(*gp.add(k)) * *up.add(k);
        k += 1;
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[inline]
unsafe fn geglu_row_wasm(gate_in: &[f32], up_in: &[f32], dst: &mut [f32]) {
    for k in 0..dst.len() {
        *dst.get_unchecked_mut(k) = gelu_exact(*gate_in.get_unchecked(k)) * *up_in.get_unchecked(k);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn softmax_inplace_wasm(scores: &mut [f32], mx: f32) {
    use core::arch::wasm32::*;
    let n = scores.len();
    let sp = scores.as_mut_ptr();
    let vmx = f32x4_splat(mx);
    let mut vsum = f32x4_splat(0.0);
    let mut j = 0usize;
    while j + 4 <= n {
        let ex = fast_exp_f32x4_wasm(f32x4_sub(v128_load(sp.add(j) as *const v128), vmx));
        v128_store(sp.add(j) as *mut v128, ex);
        vsum = f32x4_add(vsum, ex);
        j += 4;
    }
    let mut denom = f32x4_extract_lane::<0>(vsum)
        + f32x4_extract_lane::<1>(vsum)
        + f32x4_extract_lane::<2>(vsum)
        + f32x4_extract_lane::<3>(vsum);
    while j < n {
        let ex = (*sp.add(j) - mx).exp();
        *sp.add(j) = ex;
        denom += ex;
        j += 1;
    }
    let inv = 1.0 / denom;
    let vinv = f32x4_splat(inv);
    j = 0;
    while j + 4 <= n {
        let v = v128_load(sp.add(j) as *const v128);
        v128_store(sp.add(j) as *mut v128, f32x4_mul(v, vinv));
        j += 4;
    }
    while j < n {
        *sp.add(j) *= inv;
        j += 1;
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[inline]
unsafe fn softmax_inplace_wasm(scores: &mut [f32], mx: f32) {
    let mut denom = 0.0f32;
    for s in scores.iter_mut() {
        let ex = (*s - mx).exp();
        *s = ex;
        denom += ex;
    }
    let inv = 1.0 / denom;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn dot_f32_wasm(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = f32x4_splat(0.0);
    let mut s1 = f32x4_splat(0.0);
    let mut s2 = f32x4_splat(0.0);
    let mut s3 = f32x4_splat(0.0);
    let mut k = 0usize;
    while k + 16 <= n {
        s0 = f32x4_add(
            s0,
            f32x4_mul(
                v128_load(ap.add(k) as *const v128),
                v128_load(bp.add(k) as *const v128),
            ),
        );
        s1 = f32x4_add(
            s1,
            f32x4_mul(
                v128_load(ap.add(k + 4) as *const v128),
                v128_load(bp.add(k + 4) as *const v128),
            ),
        );
        s2 = f32x4_add(
            s2,
            f32x4_mul(
                v128_load(ap.add(k + 8) as *const v128),
                v128_load(bp.add(k + 8) as *const v128),
            ),
        );
        s3 = f32x4_add(
            s3,
            f32x4_mul(
                v128_load(ap.add(k + 12) as *const v128),
                v128_load(bp.add(k + 12) as *const v128),
            ),
        );
        k += 16;
    }
    let mut s = f32x4_add(f32x4_add(s0, s1), f32x4_add(s2, s3));
    while k + 4 <= n {
        s = f32x4_add(
            s,
            f32x4_mul(
                v128_load(ap.add(k) as *const v128),
                v128_load(bp.add(k) as *const v128),
            ),
        );
        k += 4;
    }
    let mut acc = f32x4_extract_lane::<0>(s)
        + f32x4_extract_lane::<1>(s)
        + f32x4_extract_lane::<2>(s)
        + f32x4_extract_lane::<3>(s);
    while k < n {
        acc += *ap.add(k) * *bp.add(k);
        k += 1;
    }
    acc
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[inline]
unsafe fn dot_f32_wasm(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..a.len() {
        acc += *a.get_unchecked(k) * *b.get_unchecked(k);
    }
    acc
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn axpy_f32_wasm(dst: &mut [f32], src: &[f32], w: f32) {
    use core::arch::wasm32::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vw = f32x4_splat(w);
    let mut k = 0usize;
    while k + 16 <= n {
        let d0 = v128_load(dp.add(k) as *const v128);
        let d1 = v128_load(dp.add(k + 4) as *const v128);
        let d2 = v128_load(dp.add(k + 8) as *const v128);
        let d3 = v128_load(dp.add(k + 12) as *const v128);
        v128_store(
            dp.add(k) as *mut v128,
            f32x4_add(d0, f32x4_mul(vw, v128_load(sp.add(k) as *const v128))),
        );
        v128_store(
            dp.add(k + 4) as *mut v128,
            f32x4_add(d1, f32x4_mul(vw, v128_load(sp.add(k + 4) as *const v128))),
        );
        v128_store(
            dp.add(k + 8) as *mut v128,
            f32x4_add(d2, f32x4_mul(vw, v128_load(sp.add(k + 8) as *const v128))),
        );
        v128_store(
            dp.add(k + 12) as *mut v128,
            f32x4_add(d3, f32x4_mul(vw, v128_load(sp.add(k + 12) as *const v128))),
        );
        k += 16;
    }
    while k + 4 <= n {
        let d0 = v128_load(dp.add(k) as *const v128);
        v128_store(
            dp.add(k) as *mut v128,
            f32x4_add(d0, f32x4_mul(vw, v128_load(sp.add(k) as *const v128))),
        );
        k += 4;
    }
    while k < n {
        *dp.add(k) += w * *sp.add(k);
        k += 1;
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[inline]
unsafe fn axpy_f32_wasm(dst: &mut [f32], src: &[f32], w: f32) {
    for k in 0..dst.len() {
        *dst.get_unchecked_mut(k) += w * *src.get_unchecked(k);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn add_inplace_wasm(dst: &mut [f32], src: &[f32]) {
    use core::arch::wasm32::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut k = 0usize;
    while k + 16 <= n {
        v128_store(
            dp.add(k) as *mut v128,
            f32x4_add(
                v128_load(dp.add(k) as *const v128),
                v128_load(sp.add(k) as *const v128),
            ),
        );
        v128_store(
            dp.add(k + 4) as *mut v128,
            f32x4_add(
                v128_load(dp.add(k + 4) as *const v128),
                v128_load(sp.add(k + 4) as *const v128),
            ),
        );
        v128_store(
            dp.add(k + 8) as *mut v128,
            f32x4_add(
                v128_load(dp.add(k + 8) as *const v128),
                v128_load(sp.add(k + 8) as *const v128),
            ),
        );
        v128_store(
            dp.add(k + 12) as *mut v128,
            f32x4_add(
                v128_load(dp.add(k + 12) as *const v128),
                v128_load(sp.add(k + 12) as *const v128),
            ),
        );
        k += 16;
    }
    while k + 4 <= n {
        v128_store(
            dp.add(k) as *mut v128,
            f32x4_add(
                v128_load(dp.add(k) as *const v128),
                v128_load(sp.add(k) as *const v128),
            ),
        );
        k += 4;
    }
    while k < n {
        *dp.add(k) += *sp.add(k);
        k += 1;
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
#[inline]
unsafe fn add_inplace_wasm(dst: &mut [f32], src: &[f32]) {
    for (hv, &pv) in dst.iter_mut().zip(src) {
        *hv += pv;
    }
}

/// Transpoe 4 linhas Q8_0 (`o0..o0+4`) ja dequantizadas em FP32 no layout `[k][4]`
/// (4 floats contiguos por passo `k`) para o microkernel outer-product 4x8 em L1.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline]
unsafe fn unpack_4rows_q8_f32_panel_simd128(
    quants: &[i8],
    scales: &[u16],
    o0: usize,
    cols: usize,
    bpr: usize,
    panel: &mut [f32],
) {
    use core::arch::wasm32::*;
    let q0 = quants.as_ptr().add(o0 * cols);
    let q1 = q0.add(cols);
    let q2 = q1.add(cols);
    let q3 = q2.add(cols);
    let s0 = scales.as_ptr().add(o0 * bpr);
    let s1 = s0.add(bpr);
    let s2 = s1.add(bpr);
    let s3 = s2.add(bpr);
    let dst = panel.as_mut_ptr();

    for b in 0..bpr {
        let vs0 = f32x4_splat(f16_to_f32_local(*s0.add(b)));
        let vs1 = f32x4_splat(f16_to_f32_local(*s1.add(b)));
        let vs2 = f32x4_splat(f16_to_f32_local(*s2.add(b)));
        let vs3 = f32x4_splat(f16_to_f32_local(*s3.add(b)));
        let off = b * BLOCK_SIZE;

        for half in 0..2 {
            let h_off = off + half * 16;
            let b0 = v128_load(q0.add(h_off) as *const v128);
            let b1 = v128_load(q1.add(h_off) as *const v128);
            let b2 = v128_load(q2.add(h_off) as *const v128);
            let b3 = v128_load(q3.add(h_off) as *const v128);

            let h0 = [i16x8_extend_low_i8x16(b0), i16x8_extend_high_i8x16(b0)];
            let h1 = [i16x8_extend_low_i8x16(b1), i16x8_extend_high_i8x16(b1)];
            let h2 = [i16x8_extend_low_i8x16(b2), i16x8_extend_high_i8x16(b2)];
            let h3 = [i16x8_extend_low_i8x16(b3), i16x8_extend_high_i8x16(b3)];

            for q_idx in 0..2 {
                let r0_lo = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(h0[q_idx])), vs0);
                let r1_lo = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(h1[q_idx])), vs1);
                let r2_lo = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(h2[q_idx])), vs2);
                let r3_lo = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(h3[q_idx])), vs3);
                // Transpoe 4x4 (r0..r3) -> 4 vetores [k+0..k+3] com [o0, o1, o2, o3]
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0_lo, r1_lo);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0_lo, r1_lo);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2_lo, r3_lo);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2_lo, r3_lo);
                let k_base = (h_off + q_idx * 8) * 4;
                v128_store(
                    dst.add(k_base) as *mut v128,
                    i32x4_shuffle::<0, 1, 4, 5>(t0, t2),
                );
                v128_store(
                    dst.add(k_base + 4) as *mut v128,
                    i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                );
                v128_store(
                    dst.add(k_base + 8) as *mut v128,
                    i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                );
                v128_store(
                    dst.add(k_base + 12) as *mut v128,
                    i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                );

                let r0_hi = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(h0[q_idx])), vs0);
                let r1_hi = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(h1[q_idx])), vs1);
                let r2_hi = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(h2[q_idx])), vs2);
                let r3_hi = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(h3[q_idx])), vs3);
                let u0 = i32x4_shuffle::<0, 4, 1, 5>(r0_hi, r1_hi);
                let u1 = i32x4_shuffle::<2, 6, 3, 7>(r0_hi, r1_hi);
                let u2 = i32x4_shuffle::<0, 4, 1, 5>(r2_hi, r3_hi);
                let u3 = i32x4_shuffle::<2, 6, 3, 7>(r2_hi, r3_hi);
                let k_base2 = k_base + 16;
                v128_store(
                    dst.add(k_base2) as *mut v128,
                    i32x4_shuffle::<0, 1, 4, 5>(u0, u2),
                );
                v128_store(
                    dst.add(k_base2 + 4) as *mut v128,
                    i32x4_shuffle::<2, 3, 6, 7>(u0, u2),
                );
                v128_store(
                    dst.add(k_base2 + 8) as *mut v128,
                    i32x4_shuffle::<0, 1, 4, 5>(u1, u3),
                );
                v128_store(
                    dst.add(k_base2 + 12) as *mut v128,
                    i32x4_shuffle::<2, 3, 6, 7>(u1, u3),
                );
            }
        }
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline]
unsafe fn unpack_4rows_q4_f32_panel_simd128(
    packed: &[u8],
    scales: &[u16],
    o0: usize,
    cols: usize,
    bpr: usize,
    panel: &mut [f32],
) {
    let half_cols = cols / 2;
    let dst = panel.as_mut_ptr();
    for b in 0..bpr {
        let s = [
            f16_to_f32_local(*scales.get_unchecked(o0 * bpr + b)),
            f16_to_f32_local(*scales.get_unchecked((o0 + 1) * bpr + b)),
            f16_to_f32_local(*scales.get_unchecked((o0 + 2) * bpr + b)),
            f16_to_f32_local(*scales.get_unchecked((o0 + 3) * bpr + b)),
        ];
        let p_off = b * (BLOCK_SIZE / 2);
        let k_off = b * BLOCK_SIZE;
        for ri in 0..4 {
            let rp = packed.as_ptr().add((o0 + ri) * half_cols + p_off);
            let sr = s[ri];
            for j in 0..(BLOCK_SIZE / 2) {
                let byte = *rp.add(j);
                let lo = ((byte & 0x0f) as i32 - 8) as f32 * sr;
                let hi = (((byte >> 4) & 0x0f) as i32 - 8) as f32 * sr;
                *dst.add((k_off + 2 * j) * 4 + ri) = lo;
                *dst.add((k_off + 2 * j + 1) * 4 + ri) = hi;
            }
        }
    }
}

/// Microkernel outer-product 4 tokens x 8 linhas de saida em f32x4:
/// zero shuffle, zero reducao por bloco, zero quantizacao de ativacoes,
/// 12 registradores v128 ativos (zero spill em x86-64 e ARM64).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline]
unsafe fn gemm_f32_4x8_panel_simd128(
    x: &[f32],
    panel_a: &[f32],
    panel_b: &[f32],
    r0: usize,
    tm: usize,
    rows: usize,
    cols: usize,
    o0: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;
    let xp_base = x.as_ptr().add(r0 * cols);
    let wpa_base = panel_a.as_ptr();
    let wpb_base = panel_b.as_ptr();
    let op = out.as_mut_ptr();

    let mut r = 0usize;
    while r + 4 <= tm {
        let x0 = xp_base.add(r * cols);
        let x1 = x0.add(cols);
        let x2 = x1.add(cols);
        let x3 = x2.add(cols);
        let mut a0 = f32x4_splat(0.0);
        let mut b0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut b1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut b2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        let mut b3 = f32x4_splat(0.0);

        let mut k = 0usize;
        let mut wpa = wpa_base;
        let mut wpb = wpb_base;
        while k + 4 <= cols {
            for u in 0..4 {
                let vwa = v128_load(wpa.add(u * 4) as *const v128);
                let vwb = v128_load(wpb.add(u * 4) as *const v128);
                let s0 = f32x4_splat(*x0.add(k + u));
                let s1 = f32x4_splat(*x1.add(k + u));
                let s2 = f32x4_splat(*x2.add(k + u));
                let s3 = f32x4_splat(*x3.add(k + u));
                a0 = f32x4_add(a0, f32x4_mul(s0, vwa));
                b0 = f32x4_add(b0, f32x4_mul(s0, vwb));
                a1 = f32x4_add(a1, f32x4_mul(s1, vwa));
                b1 = f32x4_add(b1, f32x4_mul(s1, vwb));
                a2 = f32x4_add(a2, f32x4_mul(s2, vwa));
                b2 = f32x4_add(b2, f32x4_mul(s2, vwb));
                a3 = f32x4_add(a3, f32x4_mul(s3, vwa));
                b3 = f32x4_add(b3, f32x4_mul(s3, vwb));
            }
            wpa = wpa.add(16);
            wpb = wpb.add(16);
            k += 4;
        }
        while k < cols {
            let vwa = v128_load(wpa as *const v128);
            let vwb = v128_load(wpb as *const v128);
            let s0 = f32x4_splat(*x0.add(k));
            let s1 = f32x4_splat(*x1.add(k));
            let s2 = f32x4_splat(*x2.add(k));
            let s3 = f32x4_splat(*x3.add(k));
            a0 = f32x4_add(a0, f32x4_mul(s0, vwa));
            b0 = f32x4_add(b0, f32x4_mul(s0, vwb));
            a1 = f32x4_add(a1, f32x4_mul(s1, vwa));
            b1 = f32x4_add(b1, f32x4_mul(s1, vwb));
            a2 = f32x4_add(a2, f32x4_mul(s2, vwa));
            b2 = f32x4_add(b2, f32x4_mul(s2, vwb));
            a3 = f32x4_add(a3, f32x4_mul(s3, vwa));
            b3 = f32x4_add(b3, f32x4_mul(s3, vwb));
            wpa = wpa.add(4);
            wpb = wpb.add(4);
            k += 1;
        }

        let ob = (r0 + r) * rows + o0;
        v128_store(op.add(ob) as *mut v128, a0);
        v128_store(op.add(ob + 4) as *mut v128, b0);
        v128_store(op.add(ob + rows) as *mut v128, a1);
        v128_store(op.add(ob + rows + 4) as *mut v128, b1);
        v128_store(op.add(ob + 2 * rows) as *mut v128, a2);
        v128_store(op.add(ob + 2 * rows + 4) as *mut v128, b2);
        v128_store(op.add(ob + 3 * rows) as *mut v128, a3);
        v128_store(op.add(ob + 3 * rows + 4) as *mut v128, b3);
        r += 4;
    }

    while r < tm {
        let xr = xp_base.add(r * cols);
        let mut a0 = f32x4_splat(0.0);
        let mut b0 = f32x4_splat(0.0);
        let mut k = 0usize;
        let mut wpa = wpa_base;
        let mut wpb = wpb_base;
        while k < cols {
            let s0 = f32x4_splat(*xr.add(k));
            a0 = f32x4_add(a0, f32x4_mul(s0, v128_load(wpa as *const v128)));
            b0 = f32x4_add(b0, f32x4_mul(s0, v128_load(wpb as *const v128)));
            wpa = wpa.add(4);
            wpb = wpb.add(4);
            k += 1;
        }
        let ob = (r0 + r) * rows + o0;
        v128_store(op.add(ob) as *mut v128, a0);
        v128_store(op.add(ob + 4) as *mut v128, b0);
        r += 1;
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline]
unsafe fn gemm_f32_4x4_panel_simd128(
    x: &[f32],
    panel_a: &[f32],
    r0: usize,
    tm: usize,
    rows: usize,
    cols: usize,
    o0: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;
    let xp_base = x.as_ptr().add(r0 * cols);
    let wpa_base = panel_a.as_ptr();
    let op = out.as_mut_ptr();

    for r in 0..tm {
        let xr = xp_base.add(r * cols);
        let mut a0 = f32x4_splat(0.0);
        let mut k = 0usize;
        let mut wpa = wpa_base;
        while k < cols {
            let s0 = f32x4_splat(*xr.add(k));
            a0 = f32x4_add(a0, f32x4_mul(s0, v128_load(wpa as *const v128)));
            wpa = wpa.add(4);
            k += 1;
        }
        v128_store(op.add((r0 + r) * rows + o0) as *mut v128, a0);
    }
}

/// Quantiza um tile de ativacoes FP32 por bloco de 32 elementos em inteiros nao-negativos
/// de 7 bits `x_u7 = clamp(round(x / d), -63, 63) + 64` em `[1..127]` (`bit 7 == 0`).
/// A restricao estrita `[1..127]` garante semantica bit-identica entre ARM64 (`sdot`) e
/// x86-64 (`vpdpbusd`) no opcode `i32x4.relaxed_dot_i8x16_i7x16_add_s`.
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline]
unsafe fn quantize_tile_u7_relaxed(
    x: &[f32],
    tile_r0: usize,
    tm: usize,
    cols: usize,
    bpr: usize,
    tile_u7: &mut [u8],
    tile_s: &mut [f32],
) {
    use core::arch::wasm32::*;
    let vmin = f32x4_splat(-63.0);
    let vmax = f32x4_splat(63.0);
    let voff = i32x4_splat(64);
    let xp_base = x.as_ptr().add(tile_r0 * cols);
    let qp_base = tile_u7.as_mut_ptr();
    let sp_base = tile_s.as_mut_ptr();

    for r in 0..tm {
        let xr = xp_base.add(r * cols);
        let qr = qp_base.add(r * cols);
        let sr = sp_base.add(r * bpr);
        for b in 0..bpr {
            let off = b * BLOCK_SIZE;
            let xb = xr.add(off);
            let v0 = v128_load(xb as *const v128);
            let v1 = v128_load(xb.add(4) as *const v128);
            let v2 = v128_load(xb.add(8) as *const v128);
            let v3 = v128_load(xb.add(12) as *const v128);
            let v4 = v128_load(xb.add(16) as *const v128);
            let v5 = v128_load(xb.add(20) as *const v128);
            let v6 = v128_load(xb.add(24) as *const v128);
            let v7 = v128_load(xb.add(28) as *const v128);

            let m01 = f32x4_max(f32x4_abs(v0), f32x4_abs(v1));
            let m23 = f32x4_max(f32x4_abs(v2), f32x4_abs(v3));
            let m45 = f32x4_max(f32x4_abs(v4), f32x4_abs(v5));
            let m67 = f32x4_max(f32x4_abs(v6), f32x4_abs(v7));
            let m = f32x4_max(f32x4_max(m01, m23), f32x4_max(m45, m67));
            let max_abs = f32x4_extract_lane::<0>(m)
                .max(f32x4_extract_lane::<1>(m))
                .max(f32x4_extract_lane::<2>(m))
                .max(f32x4_extract_lane::<3>(m));

            let d = max_abs * (1.0 / 63.0);
            let (d_safe, inv) = if d.is_finite() && d > 1e-30 {
                (d, 1.0 / d)
            } else {
                (0.0, 0.0)
            };
            *sr.add(b) = d_safe;
            let vinv = f32x4_splat(inv);

            let q0 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v0, vinv)),
                ))),
                voff,
            );
            let q1 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v1, vinv)),
                ))),
                voff,
            );
            let q2 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v2, vinv)),
                ))),
                voff,
            );
            let q3 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v3, vinv)),
                ))),
                voff,
            );
            let q4 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v4, vinv)),
                ))),
                voff,
            );
            let q5 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v5, vinv)),
                ))),
                voff,
            );
            let q6 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v6, vinv)),
                ))),
                voff,
            );
            let q7 = i32x4_add(
                i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                    vmin,
                    f32x4_min(vmax, f32x4_mul(v7, vinv)),
                ))),
                voff,
            );

            let p0 = u8x16_narrow_i16x8(i16x8_narrow_i32x4(q0, q1), i16x8_narrow_i32x4(q2, q3));
            let p1 = u8x16_narrow_i16x8(i16x8_narrow_i32x4(q4, q5), i16x8_narrow_i32x4(q6, q7));
            let qb = qr.add(off);
            v128_store(qb as *mut v128, p0);
            v128_store(qb.add(16) as *mut v128, p1);
        }
    }
}

/// Microkernel 2 tokens x 4 linhas de saida usando instrucao de hardware
/// `i32x4_relaxed_dot_i8x16_i7x16_add` (`sdot` ARM64 / `vpdpbusd` x86-64: 16 MACs INT8/instr)
/// + `f32x4_relaxed_madd` (FMA), mantendo 16 registradores v128 ativos sem spill.
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline]
unsafe fn gemm_q8_u7_2x4_relaxed_simd(
    tile_u7: &[u8],
    tile_s: &[f32],
    quants_p4: &[i8],
    scales_p4: &[f32],
    neg64_wsum_p4: &[i32],
    tile_r0: usize,
    tm: usize,
    rows: usize,
    cols: usize,
    bpr: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;
    let n_panels = rows / 4;
    let qp = tile_u7.as_ptr();
    let sp = tile_s.as_ptr();
    let wp_all = quants_p4.as_ptr();
    let ws_all = scales_p4.as_ptr();
    let wsum_all = neg64_wsum_p4.as_ptr();
    let op = out.as_mut_ptr();
    let zero_i32 = i32x4_splat(0);

    for p in 0..n_panels {
        let o0 = p * 4;
        let wp_panel = wp_all.add(p * bpr * 128);
        let ws_panel = ws_all.add(p * bpr * 4);
        let wsum_panel = wsum_all.add(p * bpr * 4);

        let mut r = 0usize;
        while r + 2 <= tm {
            let mut x0 = qp.add(r * cols);
            let mut x1 = x0.add(cols);
            let s0_row = sp.add(r * bpr);
            let s1_row = s0_row.add(bpr);
            let mut wp = wp_panel;
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);

            for b in 0..bpr {
                let x0a = v128_load(x0 as *const v128);
                let x0b = v128_load(x0.add(16) as *const v128);
                let x1a = v128_load(x1 as *const v128);
                let x1b = v128_load(x1.add(16) as *const v128);

                let w0a = v128_load(wp as *const v128);
                let w0b = v128_load(wp.add(16) as *const v128);
                let a0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w0b,
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w0a, x0a, zero_i32),
                );
                let b0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w0b,
                    x1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w0a, x1a, zero_i32),
                );

                let w1a = v128_load(wp.add(32) as *const v128);
                let w1b = v128_load(wp.add(48) as *const v128);
                let a1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w1b,
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w1a, x0a, zero_i32),
                );
                let b1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w1b,
                    x1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w1a, x1a, zero_i32),
                );

                let w2a = v128_load(wp.add(64) as *const v128);
                let w2b = v128_load(wp.add(80) as *const v128);
                let a2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w2b,
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w2a, x0a, zero_i32),
                );
                let b2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w2b,
                    x1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w2a, x1a, zero_i32),
                );

                let w3a = v128_load(wp.add(96) as *const v128);
                let w3b = v128_load(wp.add(112) as *const v128);
                let a3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w3b,
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w3a, x0a, zero_i32),
                );
                let b3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    w3b,
                    x1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(w3a, x1a, zero_i32),
                );

                x0 = x0.add(BLOCK_SIZE);
                x1 = x1.add(BLOCK_SIZE);
                wp = wp.add(128);

                let vws = v128_load(ws_panel.add(b * 4) as *const v128);
                let vneg = v128_load(wsum_panel.add(b * 4) as *const v128);

                let ta0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a0, a1),
                    i32x4_shuffle::<2, 3, 6, 7>(a0, a1),
                );
                let ta1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a2, a3),
                    i32x4_shuffle::<2, 3, 6, 7>(a2, a3),
                );
                let da = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(ta0, ta1),
                        i32x4_shuffle::<1, 3, 5, 7>(ta0, ta1),
                    ),
                    vneg,
                );
                acc0 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(da),
                    f32x4_mul(vws, f32x4_splat(*s0_row.add(b))),
                    acc0,
                );

                let tb0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(b0, b1),
                    i32x4_shuffle::<2, 3, 6, 7>(b0, b1),
                );
                let tb1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(b2, b3),
                    i32x4_shuffle::<2, 3, 6, 7>(b2, b3),
                );
                let db = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(tb0, tb1),
                        i32x4_shuffle::<1, 3, 5, 7>(tb0, tb1),
                    ),
                    vneg,
                );
                acc1 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(db),
                    f32x4_mul(vws, f32x4_splat(*s1_row.add(b))),
                    acc1,
                );
            }

            let ob = (tile_r0 + r) * rows + o0;
            v128_store(op.add(ob) as *mut v128, acc0);
            v128_store(op.add(ob + rows) as *mut v128, acc1);
            r += 2;
        }

        if r < tm {
            let mut x0 = qp.add(r * cols);
            let s0_row = sp.add(r * bpr);
            let mut wp = wp_panel;
            let mut acc0 = f32x4_splat(0.0);
            for b in 0..bpr {
                let x0a = v128_load(x0 as *const v128);
                let x0b = v128_load(x0.add(16) as *const v128);
                let a0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    v128_load(wp.add(16) as *const v128),
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp as *const v128), x0a, zero_i32),
                );
                let a1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    v128_load(wp.add(48) as *const v128),
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        v128_load(wp.add(32) as *const v128),
                        x0a,
                        zero_i32,
                    ),
                );
                let a2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    v128_load(wp.add(80) as *const v128),
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        v128_load(wp.add(64) as *const v128),
                        x0a,
                        zero_i32,
                    ),
                );
                let a3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    v128_load(wp.add(112) as *const v128),
                    x0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        v128_load(wp.add(96) as *const v128),
                        x0a,
                        zero_i32,
                    ),
                );
                x0 = x0.add(BLOCK_SIZE);
                wp = wp.add(128);
                let vws = v128_load(ws_panel.add(b * 4) as *const v128);
                let vneg = v128_load(wsum_panel.add(b * 4) as *const v128);
                let ta0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a0, a1),
                    i32x4_shuffle::<2, 3, 6, 7>(a0, a1),
                );
                let ta1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a2, a3),
                    i32x4_shuffle::<2, 3, 6, 7>(a2, a3),
                );
                let da = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(ta0, ta1),
                        i32x4_shuffle::<1, 3, 5, 7>(ta0, ta1),
                    ),
                    vneg,
                );
                acc0 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(da),
                    f32x4_mul(vws, f32x4_splat(*s0_row.add(b))),
                    acc0,
                );
            }
            v128_store(op.add((tile_r0 + r) * rows + o0) as *mut v128, acc0);
        }
    }
}

/// Quantiza ativacoes FP32 em 8 bits completos signed `i8 [-127..+127]` (identico ao
/// `ActQ8` do runtime nativo CPU) e pre-calcula `-8 * sum(x_i8)` por bloco de 32 elementos
/// para o microkernel Q4_0 (`w_u4 in [0..15]`, zero perda de precisao de ativacao!).
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline]
unsafe fn quantize_tile_i8_relaxed(
    x: &[f32],
    tile_r0: usize,
    tm: usize,
    cols: usize,
    bpr: usize,
    tile_i8: &mut [u8],
    tile_s: &mut [f32],
    tile_neg8_xsum: &mut [i32],
) {
    use core::arch::wasm32::*;
    let vmin = f32x4_splat(-127.0);
    let vmax = f32x4_splat(127.0);
    let xp_base = x.as_ptr().add(tile_r0 * cols);
    let qp_base = tile_i8.as_mut_ptr();
    let sp_base = tile_s.as_mut_ptr();
    let np_base = tile_neg8_xsum.as_mut_ptr();

    for r in 0..tm {
        let xr = xp_base.add(r * cols);
        let qr = qp_base.add(r * cols);
        let sr = sp_base.add(r * bpr);
        let nr = np_base.add(r * bpr);
        for b in 0..bpr {
            let off = b * BLOCK_SIZE;
            let xb = xr.add(off);
            let v0 = v128_load(xb as *const v128);
            let v1 = v128_load(xb.add(4) as *const v128);
            let v2 = v128_load(xb.add(8) as *const v128);
            let v3 = v128_load(xb.add(12) as *const v128);
            let v4 = v128_load(xb.add(16) as *const v128);
            let v5 = v128_load(xb.add(20) as *const v128);
            let v6 = v128_load(xb.add(24) as *const v128);
            let v7 = v128_load(xb.add(28) as *const v128);

            let m01 = f32x4_max(f32x4_abs(v0), f32x4_abs(v1));
            let m23 = f32x4_max(f32x4_abs(v2), f32x4_abs(v3));
            let m45 = f32x4_max(f32x4_abs(v4), f32x4_abs(v5));
            let m67 = f32x4_max(f32x4_abs(v6), f32x4_abs(v7));
            let m = f32x4_max(f32x4_max(m01, m23), f32x4_max(m45, m67));
            let max_abs = f32x4_extract_lane::<0>(m)
                .max(f32x4_extract_lane::<1>(m))
                .max(f32x4_extract_lane::<2>(m))
                .max(f32x4_extract_lane::<3>(m));

            let d = max_abs * (1.0 / 127.0);
            let (d_safe, inv) = if d.is_finite() && d > 1e-30 {
                (d, 1.0 / d)
            } else {
                (0.0, 0.0)
            };
            *sr.add(b) = d_safe;
            let vinv = f32x4_splat(inv);

            let q0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v0, vinv)),
            )));
            let q1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v1, vinv)),
            )));
            let q2 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v2, vinv)),
            )));
            let q3 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v3, vinv)),
            )));
            let q4 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v4, vinv)),
            )));
            let q5 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v5, vinv)),
            )));
            let q6 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v6, vinv)),
            )));
            let q7 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_max(
                vmin,
                f32x4_min(vmax, f32x4_mul(v7, vinv)),
            )));

            let s01 = i32x4_add(q0, q1);
            let s23 = i32x4_add(q2, q3);
            let s45 = i32x4_add(q4, q5);
            let s67 = i32x4_add(q6, q7);
            let sv = i32x4_add(i32x4_add(s01, s23), i32x4_add(s45, s67));
            let xsum = i32x4_extract_lane::<0>(sv)
                + i32x4_extract_lane::<1>(sv)
                + i32x4_extract_lane::<2>(sv)
                + i32x4_extract_lane::<3>(sv);
            *nr.add(b) = -8 * xsum;

            let p0 = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q0, q1), i16x8_narrow_i32x4(q2, q3));
            let p1 = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q4, q5), i16x8_narrow_i32x4(q6, q7));
            let qb = qr.add(off);
            v128_store(qb as *mut v128, p0);
            v128_store(qb.add(16) as *mut v128, p1);
        }
    }
}

/// Microkernel 2x4 hardware `sdot`/`vpdpbusd` para Q4_0 com ativacoes 8 bits completas
/// (`x_i8` em `[-127..+127]` como operando `i8x16`, pesos `w_u4` em `[0..15]` como `i7x16`).
#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
#[inline]
unsafe fn gemm_q4_i8_2x4_relaxed_simd(
    tile_i8: &[u8],
    tile_s: &[f32],
    tile_neg8_xsum: &[i32],
    w_u4_p4: &[u8],
    scales_p4: &[f32],
    tile_r0: usize,
    tm: usize,
    rows: usize,
    cols: usize,
    bpr: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;
    let n_panels = rows / 4;
    let qp = tile_i8.as_ptr();
    let sp = tile_s.as_ptr();
    let np = tile_neg8_xsum.as_ptr();
    let wp_all = w_u4_p4.as_ptr();
    let ws_all = scales_p4.as_ptr();
    let op = out.as_mut_ptr();
    let zero_i32 = i32x4_splat(0);

    for p in 0..n_panels {
        let o0 = p * 4;
        let wp_panel = wp_all.add(p * bpr * 128);
        let ws_panel = ws_all.add(p * bpr * 4);

        let mut r = 0usize;
        while r + 2 <= tm {
            let mut x0 = qp.add(r * cols);
            let mut x1 = x0.add(cols);
            let s0_row = sp.add(r * bpr);
            let s1_row = s0_row.add(bpr);
            let n0_row = np.add(r * bpr);
            let n1_row = n0_row.add(bpr);
            let mut wp = wp_panel;
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);

            for b in 0..bpr {
                let x0a = v128_load(x0 as *const v128);
                let x0b = v128_load(x0.add(16) as *const v128);
                let x1a = v128_load(x1 as *const v128);
                let x1b = v128_load(x1.add(16) as *const v128);

                let w0a = v128_load(wp as *const v128);
                let w0b = v128_load(wp.add(16) as *const v128);
                let a0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    w0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x0a, w0a, zero_i32),
                );
                let b0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x1b,
                    w0b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x1a, w0a, zero_i32),
                );

                let w1a = v128_load(wp.add(32) as *const v128);
                let w1b = v128_load(wp.add(48) as *const v128);
                let a1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    w1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x0a, w1a, zero_i32),
                );
                let b1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x1b,
                    w1b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x1a, w1a, zero_i32),
                );

                let w2a = v128_load(wp.add(64) as *const v128);
                let w2b = v128_load(wp.add(80) as *const v128);
                let a2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    w2b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x0a, w2a, zero_i32),
                );
                let b2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x1b,
                    w2b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x1a, w2a, zero_i32),
                );

                let w3a = v128_load(wp.add(96) as *const v128);
                let w3b = v128_load(wp.add(112) as *const v128);
                let a3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    w3b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x0a, w3a, zero_i32),
                );
                let b3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x1b,
                    w3b,
                    i32x4_relaxed_dot_i8x16_i7x16_add(x1a, w3a, zero_i32),
                );

                x0 = x0.add(BLOCK_SIZE);
                x1 = x1.add(BLOCK_SIZE);
                wp = wp.add(128);

                let vws = v128_load(ws_panel.add(b * 4) as *const v128);

                let ta0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a0, a1),
                    i32x4_shuffle::<2, 3, 6, 7>(a0, a1),
                );
                let ta1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a2, a3),
                    i32x4_shuffle::<2, 3, 6, 7>(a2, a3),
                );
                let da = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(ta0, ta1),
                        i32x4_shuffle::<1, 3, 5, 7>(ta0, ta1),
                    ),
                    i32x4_splat(*n0_row.add(b)),
                );
                acc0 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(da),
                    f32x4_mul(vws, f32x4_splat(*s0_row.add(b))),
                    acc0,
                );

                let tb0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(b0, b1),
                    i32x4_shuffle::<2, 3, 6, 7>(b0, b1),
                );
                let tb1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(b2, b3),
                    i32x4_shuffle::<2, 3, 6, 7>(b2, b3),
                );
                let db = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(tb0, tb1),
                        i32x4_shuffle::<1, 3, 5, 7>(tb0, tb1),
                    ),
                    i32x4_splat(*n1_row.add(b)),
                );
                acc1 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(db),
                    f32x4_mul(vws, f32x4_splat(*s1_row.add(b))),
                    acc1,
                );
            }

            let ob = (tile_r0 + r) * rows + o0;
            v128_store(op.add(ob) as *mut v128, acc0);
            v128_store(op.add(ob + rows) as *mut v128, acc1);
            r += 2;
        }

        if r < tm {
            let mut x0 = qp.add(r * cols);
            let s0_row = sp.add(r * bpr);
            let n0_row = np.add(r * bpr);
            let mut wp = wp_panel;
            let mut acc0 = f32x4_splat(0.0);
            for b in 0..bpr {
                let x0a = v128_load(x0 as *const v128);
                let x0b = v128_load(x0.add(16) as *const v128);
                let a0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    v128_load(wp.add(16) as *const v128),
                    i32x4_relaxed_dot_i8x16_i7x16_add(x0a, v128_load(wp as *const v128), zero_i32),
                );
                let a1 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    v128_load(wp.add(48) as *const v128),
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        x0a,
                        v128_load(wp.add(32) as *const v128),
                        zero_i32,
                    ),
                );
                let a2 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    v128_load(wp.add(80) as *const v128),
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        x0a,
                        v128_load(wp.add(64) as *const v128),
                        zero_i32,
                    ),
                );
                let a3 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    x0b,
                    v128_load(wp.add(112) as *const v128),
                    i32x4_relaxed_dot_i8x16_i7x16_add(
                        x0a,
                        v128_load(wp.add(96) as *const v128),
                        zero_i32,
                    ),
                );
                x0 = x0.add(BLOCK_SIZE);
                wp = wp.add(128);
                let vws = v128_load(ws_panel.add(b * 4) as *const v128);
                let ta0 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a0, a1),
                    i32x4_shuffle::<2, 3, 6, 7>(a0, a1),
                );
                let ta1 = i32x4_add(
                    i32x4_shuffle::<0, 1, 4, 5>(a2, a3),
                    i32x4_shuffle::<2, 3, 6, 7>(a2, a3),
                );
                let da = i32x4_add(
                    i32x4_add(
                        i32x4_shuffle::<0, 2, 4, 6>(ta0, ta1),
                        i32x4_shuffle::<1, 3, 5, 7>(ta0, ta1),
                    ),
                    i32x4_splat(*n0_row.add(b)),
                );
                acc0 = f32x4_relaxed_madd(
                    f32x4_convert_i32x4(da),
                    f32x4_mul(vws, f32x4_splat(*s0_row.add(b))),
                    acc0,
                );
            }
            v128_store(op.add((tile_r0 + r) * rows + o0) as *mut v128, acc0);
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn linear_wasm(x: &[f32], mat: &LinearMat, out: &mut [f32], scratch: &mut WasmLinearScratch) {
    match mat {
        LinearMat::F32 { data, rows, cols } => {
            let m = x.len() / *cols;
            for r in 0..m {
                let xr = &x[r * *cols..(r + 1) * *cols];
                let or = &mut out[r * *rows..(r + 1) * *rows];
                for o in 0..*rows {
                    let wr = &data[o * *cols..(o + 1) * *cols];
                    // SAFETY: xr e wr tem exatamente `cols` elementos.
                    or[o] = unsafe { dot_f32_wasm(xr, wr) };
                }
            }
        }
        #[cfg(target_feature = "relaxed-simd")]
        LinearMat::Q8Wasm {
            quants_p4,
            scales_p4,
            neg64_wsum_p4,
            quants_tail,
            scales_tail,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            let mut tile_r0 = 0usize;
            while tile_r0 < m {
                let tm = (m - tile_r0).min(WASM_MR_TILE);
                // SAFETY: `scratch.tile_u7/tile_s` suportam `WASM_MR_TILE * cols` e `quants_p4`
                // contem `(rows / 4) * bpr` blocos completos de 128 bytes.
                unsafe {
                    quantize_tile_u7_relaxed(
                        x,
                        tile_r0,
                        tm,
                        *cols,
                        bpr,
                        &mut scratch.tile_u7,
                        &mut scratch.tile_s,
                    );
                    gemm_q8_u7_2x4_relaxed_simd(
                        &scratch.tile_u7,
                        &scratch.tile_s,
                        quants_p4,
                        scales_p4,
                        neg64_wsum_p4,
                        tile_r0,
                        tm,
                        *rows,
                        *cols,
                        bpr,
                        out,
                    );
                }
                tile_r0 += WASM_MR_TILE;
            }
            let base_o = (*rows / 4) * 4;
            for (ti, o) in (base_o..*rows).enumerate() {
                let sb = ti * bpr;
                let qb = ti * *cols;
                for r in 0..m {
                    let xr = &x[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for b in 0..bpr {
                        let s = f16_to_f32_local(scales_tail[sb + b]);
                        let xb = &xr[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                        let wb = &quants_tail[qb + b * BLOCK_SIZE..qb + (b + 1) * BLOCK_SIZE];
                        let mut sub = 0.0f32;
                        for k in 0..BLOCK_SIZE {
                            sub += xb[k] * f32::from(wb[k]);
                        }
                        acc += sub * s;
                    }
                    out[r * *rows + o] = acc;
                }
            }
        }
        #[cfg(target_feature = "relaxed-simd")]
        LinearMat::Q4Wasm {
            w_u4_p4,
            scales_p4,
            packed_tail,
            scales_tail,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            let mut tile_r0 = 0usize;
            while tile_r0 < m {
                let tm = (m - tile_r0).min(WASM_MR_TILE);
                unsafe {
                    quantize_tile_i8_relaxed(
                        x,
                        tile_r0,
                        tm,
                        *cols,
                        bpr,
                        &mut scratch.tile_u7,
                        &mut scratch.tile_s,
                        &mut scratch.tile_neg8_xsum,
                    );
                    gemm_q4_i8_2x4_relaxed_simd(
                        &scratch.tile_u7,
                        &scratch.tile_s,
                        &scratch.tile_neg8_xsum,
                        w_u4_p4,
                        scales_p4,
                        tile_r0,
                        tm,
                        *rows,
                        *cols,
                        bpr,
                        out,
                    );
                }
                tile_r0 += WASM_MR_TILE;
            }
            let base_o = (*rows / 4) * 4;
            let half_cols = *cols / 2;
            for (ti, o) in (base_o..*rows).enumerate() {
                let sb = ti * bpr;
                let pb = ti * half_cols;
                for r in 0..m {
                    let xr = &x[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for b in 0..bpr {
                        let s = f16_to_f32_local(scales_tail[sb + b]);
                        let xb = &xr[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                        let wb = &packed_tail
                            [pb + b * (BLOCK_SIZE / 2)..pb + (b + 1) * (BLOCK_SIZE / 2)];
                        let mut sub = 0.0f32;
                        for k in 0..(BLOCK_SIZE / 2) {
                            let byte = wb[k];
                            let lo = ((byte & 0x0f) as i32 - 8) as f32;
                            let hi = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                            sub += xb[2 * k] * lo + xb[2 * k + 1] * hi;
                        }
                        acc += sub * s;
                    }
                    out[r * *rows + o] = acc;
                }
            }
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        LinearMat::Q8Wasm {
            quants,
            scales,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            #[cfg(target_feature = "simd128")]
            {
                let mut o = 0usize;
                while o + 8 <= *rows {
                    // SAFETY: `scratch.w_panel_a/b` tem tamanho >= cols * 4 e o + 8 <= rows.
                    unsafe {
                        unpack_4rows_q8_f32_panel_simd128(
                            quants,
                            scales,
                            o,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_a,
                        );
                        unpack_4rows_q8_f32_panel_simd128(
                            quants,
                            scales,
                            o + 4,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_b,
                        );
                        let mut r0 = 0usize;
                        while r0 < m {
                            let tm = (m - r0).min(WASM_MR_TILE);
                            gemm_f32_4x8_panel_simd128(
                                x,
                                &scratch.w_panel_a,
                                &scratch.w_panel_b,
                                r0,
                                tm,
                                *rows,
                                *cols,
                                o,
                                out,
                            );
                            r0 += WASM_MR_TILE;
                        }
                    }
                    o += 8;
                }
                while o + 4 <= *rows {
                    unsafe {
                        unpack_4rows_q8_f32_panel_simd128(
                            quants,
                            scales,
                            o,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_a,
                        );
                        gemm_f32_4x4_panel_simd128(
                            x,
                            &scratch.w_panel_a,
                            0,
                            m,
                            *rows,
                            *cols,
                            o,
                            out,
                        );
                    }
                    o += 4;
                }
                while o < *rows {
                    let sb = o * bpr;
                    let qb = o * *cols;
                    for r in 0..m {
                        let xr = &x[r * *cols..(r + 1) * *cols];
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
                        out[r * *rows + o] = acc;
                    }
                    o += 1;
                }
            }
            #[cfg(not(target_feature = "simd128"))]
            {
                let _ = scratch;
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
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        LinearMat::Q4Wasm {
            packed,
            scales,
            rows,
            cols,
        } => {
            let m = x.len() / *cols;
            let bpr = *cols / BLOCK_SIZE;
            #[cfg(target_feature = "simd128")]
            {
                let mut o = 0usize;
                while o + 8 <= *rows {
                    unsafe {
                        unpack_4rows_q4_f32_panel_simd128(
                            packed,
                            scales,
                            o,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_a,
                        );
                        unpack_4rows_q4_f32_panel_simd128(
                            packed,
                            scales,
                            o + 4,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_b,
                        );
                        let mut r0 = 0usize;
                        while r0 < m {
                            let tm = (m - r0).min(WASM_MR_TILE);
                            gemm_f32_4x8_panel_simd128(
                                x,
                                &scratch.w_panel_a,
                                &scratch.w_panel_b,
                                r0,
                                tm,
                                *rows,
                                *cols,
                                o,
                                out,
                            );
                            r0 += WASM_MR_TILE;
                        }
                    }
                    o += 8;
                }
                while o + 4 <= *rows {
                    unsafe {
                        unpack_4rows_q4_f32_panel_simd128(
                            packed,
                            scales,
                            o,
                            *cols,
                            bpr,
                            &mut scratch.w_panel_a,
                        );
                        gemm_f32_4x4_panel_simd128(
                            x,
                            &scratch.w_panel_a,
                            0,
                            m,
                            *rows,
                            *cols,
                            o,
                            out,
                        );
                    }
                    o += 4;
                }
                while o < *rows {
                    let sb = o * bpr;
                    let pb = o * (*cols / 2);
                    for r in 0..m {
                        let xr = &x[r * *cols..(r + 1) * *cols];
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
                        out[r * *rows + o] = acc;
                    }
                    o += 1;
                }
            }
            #[cfg(not(target_feature = "simd128"))]
            {
                let _ = scratch;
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
            let mut linear_scratch = WasmLinearScratch::new(ffn.max(h_dim));

            for (i, layer) in self.layers.iter().enumerate() {
                let attn_in: &[f32] = if let Some(ref norm_w) = layer.attn_norm {
                    layer_norm_no_bias_rows(&h, norm_w, self.cfg.norm_eps, &mut xn);
                    &xn
                } else {
                    &h
                };
                linear_wasm(attn_in, &layer.wqkv, &mut qkv, &mut linear_scratch);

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
                            // SAFETY: qr e kj tem exatamente `hd` elementos.
                            let sc = unsafe { dot_f32_wasm(qr, kj) } * scale;
                            scores[j] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        // SAFETY: faixa [j0..j1] esta dentro de `scores` (`len == t`).
                        unsafe { softmax_inplace_wasm(&mut scores[j0..j1], mx) };
                        let dst = &mut attn_out[r * h_dim + hd_i * hd..r * h_dim + (hd_i + 1) * hd];
                        for j in j0..j1 {
                            let w = scores[j];
                            let vj = &v_hm[hbase + j * hd..hbase + (j + 1) * hd];
                            // SAFETY: dst e vj tem exatamente `hd` elementos.
                            unsafe { axpy_f32_wasm(dst, vj, w) };
                        }
                    }
                }

                linear_wasm(&attn_out, &layer.wo_attn, &mut proj, &mut linear_scratch);
                // SAFETY: h e proj tem o mesmo comprimento `t * h_dim`.
                unsafe { add_inplace_wasm(&mut h, &proj) };

                layer_norm_no_bias_rows(&h, &layer.mlp_norm, self.cfg.norm_eps, &mut xn);
                linear_wasm(&xn, &layer.wi_mlp, &mut wgu, &mut linear_scratch);
                for r in 0..t {
                    let row = &wgu[r * 2 * ffn..(r + 1) * 2 * ffn];
                    let dst = &mut gate[r * ffn..(r + 1) * ffn];
                    // SAFETY: fatias tem exatamente `ffn` elementos.
                    unsafe { geglu_row_wasm(&row[..ffn], &row[ffn..], dst) };
                }
                linear_wasm(&gate, &layer.wo_mlp, &mut proj, &mut linear_scratch);
                // SAFETY: h e proj tem o mesmo comprimento `t * h_dim`.
                unsafe { add_inplace_wasm(&mut h, &proj) };
            }

            layer_norm_no_bias_rows(&h, &self.final_norm, self.cfg.norm_eps, &mut xn);
            let mut emissions = vec![0.0f32; t * nt];
            for r in 0..t {
                let xr = &xn[r * h_dim..(r + 1) * h_dim];
                let er = &mut emissions[r * nt..(r + 1) * nt];
                for o in 0..nt {
                    let wr = &self.cls_weight[o * h_dim..(o + 1) * h_dim];
                    // SAFETY: xr e wr tem exatamente `h_dim` elementos.
                    er[o] = self.cls_bias[o] + unsafe { dot_f32_wasm(xr, wr) };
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
