//! Loader e forward do modo `static-embedding-v1` (Pititinga-1).
//!
//! Pesos: `model.safetensors` (F32) ou `model_int8.safetensors` (int8 por linha + escalas).
//! Forward: tokenizer Sururu-32k -> mean pooling (sem pad) -> L2.

use std::collections::HashMap;
use std::path::Path;

use crate::config::StaticConfig;
use crate::json::{self, Value};
use crate::tokenizer::{Tokenizer, TokenizerKind};

enum StaticWeights {
    F32(Vec<f32>),
    I8 { q: Vec<i8>, scales: Vec<f32> },
    I4 { q: Vec<u8>, scales: Vec<f32> },
    I2 { q: Vec<u8>, codebooks: Vec<f32> },
}

impl StaticWeights {
    fn rows(&self, dim: usize) -> usize {
        match self {
            Self::F32(w) => w.len() / dim,
            Self::I8 { q, .. } => q.len() / dim,
            Self::I4 { q, .. } => q.len() / (dim / 2),
            Self::I2 { q, .. } => q.len() / (dim / 4),
        }
    }
}

pub struct StaticModel {
    cfg: StaticConfig,
    tokenizer: Tokenizer,
    weights: StaticWeights,
}

impl StaticModel {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("atlantico.json");
        let cfg = StaticConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let tokenizer =
            Tokenizer::from_file_kind(&dir.join("tokenizer.json"), TokenizerKind::Static32k)?;
        if tokenizer.vocab_real() != cfg.vocab_size {
            return Err(format!(
                "atlantico.json: vocab_size {} diverge do tokenizer {}",
                cfg.vocab_size,
                tokenizer.vocab_real()
            ));
        }
        if tokenizer.pad_id() != Some(cfg.pad_id as u32) {
            return Err(format!(
                "atlantico.json: pad_id {} diverge do tokenizer {:?}",
                cfg.pad_id,
                tokenizer.pad_id()
            ));
        }
        let weights = match cfg.weights_format.as_str() {
            "f32" => StaticWeights::F32(read_f32(&dir.join("model.safetensors"), &cfg)?),
            "int8" => {
                let (q, scales) = read_int8(&dir.join("model_int8.safetensors"), &cfg)?;
                StaticWeights::I8 { q, scales }
            }
            "int4" => {
                let (q, scales) = read_int4(&dir.join("model_int4.safetensors"), &cfg)?;
                StaticWeights::I4 { q, scales }
            }
            "int2" => {
                let (q, codebooks) = read_int2(&dir.join("model_int2.safetensors"), &cfg)?;
                StaticWeights::I2 { q, codebooks }
            }
            other => return Err(format!("atlantico.json: weights_format `{other}` invalido")),
        };
        Ok(Self {
            cfg,
            tokenizer,
            weights,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.cfg.model_id
    }

    pub fn dim(&self) -> usize {
        self.cfg.dim
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }

    pub fn weights_format(&self) -> &str {
        &self.cfg.weights_format
    }

    pub fn weight_bytes(&self) -> usize {
        match &self.weights {
            StaticWeights::F32(w) => w.len() * 4,
            StaticWeights::I8 { q, scales } => q.len() + scales.len() * 4,
            StaticWeights::I4 { q, scales } => q.len() + scales.len() * 4,
            StaticWeights::I2 { q, codebooks } => q.len() + codebooks.len() * 4,
        }
    }

    /// Embeddings achatados em `texts.len() * dim` e total de tokens processados.
    pub fn embed(&self, texts: &[&str], max_len: usize) -> Result<(Vec<f32>, usize), String> {
        let cap = if max_len == 0 {
            self.cfg.max_seq_len
        } else {
            max_len.min(self.cfg.max_seq_len)
        };
        if cap == 0 {
            return Err("max_len deve ser > 0".into());
        }
        let dim = self.cfg.dim;
        let mut out = Vec::with_capacity(texts.len() * dim);
        let mut total_tokens = 0;
        for text in texts {
            let ids = self.tokenizer.encode_single(text, cap);
            total_tokens += ids.len();
            out.extend(pool_mean_l2(
                &self.weights,
                &ids,
                dim,
                self.cfg.pad_id as u32,
            )?);
        }
        Ok((out, total_tokens))
    }
}

struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    a: usize,
    b: usize,
}

fn parse_safetensors(bytes: &[u8]) -> Result<(usize, HashMap<String, TensorEntry>), String> {
    if bytes.len() < 8 {
        return Err("safetensors: arquivo truncado".into());
    }
    let hlen = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap()))
        .map_err(|_| "safetensors: cabecalho grande demais")?;
    let data_start = 8usize
        .checked_add(hlen)
        .filter(|&end| end <= bytes.len())
        .ok_or("safetensors: cabecalho excede o arquivo")?;
    let header = json::parse(
        std::str::from_utf8(&bytes[8..data_start])
            .map_err(|_| "safetensors: cabecalho nao e UTF-8")?,
    )?;
    let entries = header
        .as_object()
        .ok_or("safetensors: cabecalho nao e objeto")?;
    let data_len = bytes.len() - data_start;
    let mut map = HashMap::new();
    let mut spans = Vec::new();
    for (name, t) in entries {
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
        let dtype = t
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or("safetensors: dtype ausente")?
            .to_string();
        let offsets: Vec<usize> = t
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or("safetensors: data_offsets ausente")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|x| x as usize)
                    .ok_or("data_offsets invalido")
            })
            .collect::<Result<_, _>>()?;
        let [a, b] = offsets.as_slice() else {
            return Err("safetensors: data_offsets deve ter 2 valores".into());
        };
        if a > b || *b > data_len {
            return Err(format!("safetensors: offsets [{a}, {b}] fora dos dados"));
        }
        spans.push((*a, *b));
        if map
            .insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    a: *a,
                    b: *b,
                },
            )
            .is_some()
        {
            return Err(format!("safetensors: tensor `{name}` duplicado"));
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
    Ok((data_start, map))
}

fn read_f32(path: &Path, cfg: &StaticConfig) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (data_start, map) = parse_safetensors(&bytes)?;
    if map.len() != 1 {
        return Err(format!(
            "model.safetensors: esperado 1 tensor, encontrado {}",
            map.len()
        ));
    }
    let t = map
        .get("embeddings")
        .ok_or("model.safetensors: tensor `embeddings` ausente")?;
    if t.dtype != "F32" {
        return Err("model.safetensors: `embeddings` deve ser F32".into());
    }
    if t.shape != [cfg.vocab_size, cfg.dim] {
        return Err(format!(
            "model.safetensors: shape {:?}, esperado [{}, {}]",
            t.shape, cfg.vocab_size, cfg.dim
        ));
    }
    let raw = &bytes[data_start + t.a..data_start + t.b];
    let n = cfg.vocab_size * cfg.dim;
    if raw.len() != n * 4 {
        return Err("model.safetensors: bytes de `embeddings` incoerentes".into());
    }
    let weights: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    if weights.iter().any(|v| !v.is_finite()) {
        return Err("model.safetensors: `embeddings` contem NaN/Inf".into());
    }
    Ok(weights)
}

fn read_int8(path: &Path, cfg: &StaticConfig) -> Result<(Vec<i8>, Vec<f32>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (data_start, map) = parse_safetensors(&bytes)?;
    if map.len() != 2 {
        return Err(format!(
            "model_int8.safetensors: esperado 2 tensores, encontrado {}",
            map.len()
        ));
    }
    let emb = map
        .get("embeddings")
        .ok_or("model_int8.safetensors: tensor `embeddings` ausente")?;
    let scales = map
        .get("scales")
        .ok_or("model_int8.safetensors: tensor `scales` ausente")?;
    if emb.dtype != "I8" || emb.shape != [cfg.vocab_size, cfg.dim] {
        return Err(format!(
            "model_int8.safetensors: `embeddings` deve ser I8 [{} , {}], veio {:?} {:?}",
            cfg.vocab_size, cfg.dim, emb.dtype, emb.shape
        ));
    }
    if scales.dtype != "F32" || scales.shape != [cfg.vocab_size] {
        return Err(format!(
            "model_int8.safetensors: `scales` deve ser F32 [{}], veio {:?} {:?}",
            cfg.vocab_size, scales.dtype, scales.shape
        ));
    }
    let n = cfg.vocab_size * cfg.dim;
    let raw_q = &bytes[data_start + emb.a..data_start + emb.b];
    let raw_s = &bytes[data_start + scales.a..data_start + scales.b];
    if raw_q.len() != n || raw_s.len() != cfg.vocab_size * 4 {
        return Err("model_int8.safetensors: bytes incoerentes com shape".into());
    }
    let q: Vec<i8> = raw_q.iter().map(|&b| b as i8).collect();
    let scales: Vec<f32> = raw_s
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    if scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err("model_int8.safetensors: escala invalida".into());
    }
    Ok((q, scales))
}

fn read_int4(path: &Path, cfg: &StaticConfig) -> Result<(Vec<u8>, Vec<f32>), String> {
    if !cfg.dim.is_multiple_of(2) {
        return Err(format!(
            "model_int4.safetensors: dim {} deve ser par para int4",
            cfg.dim
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (data_start, map) = parse_safetensors(&bytes)?;
    if map.len() != 2 {
        return Err(format!(
            "model_int4.safetensors: esperado 2 tensores, encontrado {}",
            map.len()
        ));
    }
    let emb = map
        .get("embeddings")
        .ok_or("model_int4.safetensors: tensor `embeddings` ausente")?;
    let scales = map
        .get("scales")
        .ok_or("model_int4.safetensors: tensor `scales` ausente")?;
    let packed_dim = cfg.dim / 2;
    if emb.dtype != "U8" || emb.shape != [cfg.vocab_size, packed_dim] {
        return Err(format!(
            "model_int4.safetensors: `embeddings` deve ser U8 [{}, {}], veio {:?} {:?}",
            cfg.vocab_size, packed_dim, emb.dtype, emb.shape
        ));
    }
    if scales.dtype != "F32" || scales.shape != [cfg.vocab_size] {
        return Err(format!(
            "model_int4.safetensors: `scales` deve ser F32 [{}], veio {:?} {:?}",
            cfg.vocab_size, scales.dtype, scales.shape
        ));
    }
    let n = cfg.vocab_size * packed_dim;
    let raw_q = &bytes[data_start + emb.a..data_start + emb.b];
    let raw_s = &bytes[data_start + scales.a..data_start + scales.b];
    if raw_q.len() != n || raw_s.len() != cfg.vocab_size * 4 {
        return Err("model_int4.safetensors: bytes incoerentes com shape".into());
    }
    let q = raw_q.to_vec();
    let scales: Vec<f32> = raw_s
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    if scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err("model_int4.safetensors: escala invalida".into());
    }
    Ok((q, scales))
}

fn read_int2(path: &Path, cfg: &StaticConfig) -> Result<(Vec<u8>, Vec<f32>), String> {
    if !cfg.dim.is_multiple_of(4) {
        return Err(format!(
            "model_int2.safetensors: dim {} deve ser multiplo de 4 para int2",
            cfg.dim
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (data_start, map) = parse_safetensors(&bytes)?;
    if map.len() != 2 {
        return Err(format!(
            "model_int2.safetensors: esperado 2 tensores, encontrado {}",
            map.len()
        ));
    }
    let emb = map
        .get("embeddings")
        .ok_or("model_int2.safetensors: tensor `embeddings` ausente")?;
    let cbs = map
        .get("codebooks")
        .ok_or("model_int2.safetensors: tensor `codebooks` ausente")?;
    let packed_dim = cfg.dim / 4;
    if emb.dtype != "U8" || emb.shape != [cfg.vocab_size, packed_dim] {
        return Err(format!(
            "model_int2.safetensors: `embeddings` deve ser U8 [{}, {}], veio {:?} {:?}",
            cfg.vocab_size, packed_dim, emb.dtype, emb.shape
        ));
    }
    if cbs.dtype != "F32" || cbs.shape != [cfg.vocab_size, 4] {
        return Err(format!(
            "model_int2.safetensors: `codebooks` deve ser F32 [{}, 4], veio {:?} {:?}",
            cfg.vocab_size, cbs.dtype, cbs.shape
        ));
    }
    let n = cfg.vocab_size * packed_dim;
    let raw_q = &bytes[data_start + emb.a..data_start + emb.b];
    let raw_c = &bytes[data_start + cbs.a..data_start + cbs.b];
    if raw_q.len() != n || raw_c.len() != cfg.vocab_size * 4 * 4 {
        return Err("model_int2.safetensors: bytes incoerentes com shape".into());
    }
    let q = raw_q.to_vec();
    let codebooks: Vec<f32> = raw_c
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    if codebooks.iter().any(|v| !v.is_finite()) {
        return Err("model_int2.safetensors: codebook com NaN/Inf".into());
    }
    Ok((q, codebooks))
}

fn sign4(n: u8) -> i8 {
    let v = (n & 0x0F) as i8;
    if v >= 8 {
        v - 16
    } else {
        v
    }
}

fn pool_mean_l2(
    weights: &StaticWeights,
    ids: &[u32],
    dim: usize,
    pad_id: u32,
) -> Result<Vec<f32>, String> {
    if matches!(weights, StaticWeights::I4 { .. }) && !dim.is_multiple_of(2) {
        return Err(format!("dim {dim} deve ser par para int4"));
    }
    if matches!(weights, StaticWeights::I2 { .. }) && !dim.is_multiple_of(4) {
        return Err(format!("dim {dim} deve ser multiplo de 4 para int2"));
    }
    let rows = weights.rows(dim);
    let mut mean = vec![0f32; dim];
    let mut count = 0usize;
    for &id in ids {
        if id == pad_id {
            continue;
        }
        let row = id as usize;
        if row >= rows {
            return Err(format!("token id {id} fora das embeddings ({rows} linhas)"));
        }
        match weights {
            StaticWeights::F32(w) => {
                let base = row * dim;
                for (m, w) in mean.iter_mut().zip(&w[base..base + dim]) {
                    *m += *w;
                }
            }
            StaticWeights::I8 { q, scales } => {
                let base = row * dim;
                let scale = scales[row];
                for (m, q) in mean.iter_mut().zip(&q[base..base + dim]) {
                    *m += *q as f32 * scale;
                }
            }
            StaticWeights::I4 { q, scales } => {
                let base = row * (dim / 2);
                let scale = scales[row];
                for (j, &byte) in q[base..base + dim / 2].iter().enumerate() {
                    mean[2 * j] += sign4(byte) as f32 * scale;
                    mean[2 * j + 1] += sign4(byte >> 4) as f32 * scale;
                }
            }
            StaticWeights::I2 { q, codebooks } => {
                let base = row * (dim / 4);
                let cb = &codebooks[row * 4..row * 4 + 4];
                for (j, &byte) in q[base..base + dim / 4].iter().enumerate() {
                    for k in 0..4 {
                        let code = ((byte >> (2 * k)) & 0x03) as usize;
                        mean[4 * j + k] += cb[code];
                    }
                }
            }
        }
        count += 1;
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        mean.iter_mut().for_each(|v| *v *= inv);
        l2_normalize(&mut mean);
    }
    Ok(mean)
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        v.iter_mut().for_each(|x| *x *= inv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_weights() -> StaticWeights {
        StaticWeights::F32(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    }

    #[test]
    fn mean_pool_and_l2_are_correct() {
        let out = pool_mean_l2(&f32_weights(), &[0, 2], 2, 1).unwrap();
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((out[0] - 0.894_427_2).abs() < 1e-6);
        assert!((out[1] - 0.447_213_6).abs() < 1e-6);
    }

    #[test]
    fn pad_is_ignored_and_empty_is_zero() {
        assert_eq!(
            pool_mean_l2(&f32_weights(), &[1], 2, 1).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(
            pool_mean_l2(&f32_weights(), &[], 2, 1).unwrap(),
            vec![0.0, 0.0]
        );
        assert_eq!(
            pool_mean_l2(&f32_weights(), &[0, 1, 2], 2, 1).unwrap(),
            pool_mean_l2(&f32_weights(), &[0, 2], 2, 1).unwrap()
        );
    }

    #[test]
    fn int8_matches_dequantized_f32() {
        let q = StaticWeights::I8 {
            q: vec![127, 0, 0, 127, 127, 127, 0, 0],
            scales: vec![1.0 / 127.0, 1.0 / 127.0, 1.0 / 127.0, 0.0],
        };
        let out = pool_mean_l2(&q, &[0, 2], 2, 1).unwrap();
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((out[0] - 0.894_427_2).abs() < 1e-6);
        assert!((out[1] - 0.447_213_6).abs() < 1e-6);
    }

    #[test]
    fn int4_matches_dequantized_f32() {
        let q = StaticWeights::I4 {
            q: vec![0x07, 0x70, 0x77, 0x00],
            scales: vec![1.0 / 7.0, 1.0 / 7.0, 1.0 / 7.0, 0.0],
        };
        let out = pool_mean_l2(&q, &[0, 2], 2, 1).unwrap();
        let norm = (out[0] * out[0] + out[1] * out[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((out[0] - 0.894_427_2).abs() < 1e-6);
        assert!((out[1] - 0.447_213_6).abs() < 1e-6);
        assert_eq!(sign4(0x0F), -1);
        assert_eq!(sign4(0x08), -8);
        assert_eq!(sign4(0x07), 7);
    }

    #[test]
    fn int2_codebook_matches_dequantized_f32() {
        let q = StaticWeights::I2 {
            q: vec![0xE4, 0xE4],
            codebooks: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        };
        let out = pool_mean_l2(&q, &[0, 1], 4, 2).unwrap();
        assert!((out[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((out[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(&out[2..], &[0.0, 0.0]);
    }

    #[test]
    fn rejects_id_outside_vocab() {
        assert!(pool_mean_l2(&f32_weights(), &[4], 2, 1).is_err());
    }
}
