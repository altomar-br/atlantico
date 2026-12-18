//! Loader e forward do modo `static-embedding-v1` (Pititinga-1).
//!
//! Pesos: `model.safetensors` (F32), `model_int8.safetensors`, `model_int4.safetensors` ou `model_int2.safetensors`.
//! Forward: tokenizer Sururu-32k -> pooling SIMD (com deduplicacao em textos medios/longos) -> L2.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::config::StaticConfig;
use crate::cpu::{CpuInfo, ThreadPool};
use crate::json::{self, Value};
#[cfg(not(target_arch = "wasm32"))]
use crate::ops;
use crate::tokenizer::{Tokenizer, TokenizerKind};

pub(crate) const DEDUP_THRESHOLD: usize = 64;
pub(crate) const PREFETCH_DIST: usize = 4;
pub(crate) const PARALLEL_MIN_DOCS: usize = 4;
pub(crate) const PARALLEL_MIN_BYTES: usize = 4_096;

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

pub(crate) struct WorkerScratch {
    pub(crate) ids: Vec<u32>,
    pub(crate) dedup: DedupScratch,
}

impl WorkerScratch {
    pub(crate) fn new() -> Self {
        Self {
            ids: Vec::with_capacity(512),
            dedup: DedupScratch::new(),
        }
    }
}

pub struct StaticModel {
    cfg: StaticConfig,
    tokenizer: Tokenizer,
    weights: StaticWeights,
    pool: ThreadPool,
    scratches: Vec<Mutex<WorkerScratch>>,
}

impl StaticModel {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_threads(dir, 0)
    }

    pub fn load_with_threads(dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg_path = dir.join("atlantico.json");
        let cfg = StaticConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let tokenizer =
            Tokenizer::from_file_kind(&dir.join("tokenizer.json"), TokenizerKind::Static32k)?;
        validate_static_tokenizer(&cfg, &tokenizer)?;
        let weights_file = match cfg.weights_format.as_str() {
            "f32" => "model.safetensors",
            "int8" => "model_int8.safetensors",
            "int4" => "model_int4.safetensors",
            "int2" => "model_int2.safetensors",
            other => return Err(format!("atlantico.json: weights_format `{other}` invalido")),
        };
        let weights_path = dir.join(weights_file);
        let (file, file_len) = open_file_with_len(&weights_path)?;
        let weights =
            read_weights_reader(file, file_len, &weights_path.display().to_string(), &cfg)?;
        Ok(Self::finish_build(cfg, tokenizer, weights, threads))
    }

    /// Carrega o modelo diretamente de buffers em memoria (usado por WASM e testes).
    pub fn from_bytes(
        cfg_json: &str,
        tok_json: &str,
        weights_bytes: &[u8],
        threads: usize,
    ) -> Result<Self, String> {
        Self::from_bytes_with_format(cfg_json, tok_json, weights_bytes, None, threads)
    }

    /// Carrega o modelo de memoria permitindo sobrescrever `weights_format` (ex.: `int4` sobre
    /// um `atlantico.json` cujo padrao seja `int8`).
    pub fn from_bytes_with_format(
        cfg_json: &str,
        tok_json: &str,
        weights_bytes: &[u8],
        format_override: Option<&str>,
        threads: usize,
    ) -> Result<Self, String> {
        let mut cfg = StaticConfig::from_json(cfg_json)?;
        if let Some(fmt) = format_override {
            if !fmt.is_empty() {
                cfg.weights_format = fmt.to_string();
                cfg.validate()?;
            }
        }
        let tokenizer = Tokenizer::from_json_kind(tok_json, TokenizerKind::Static32k)?;
        validate_static_tokenizer(&cfg, &tokenizer)?;
        let weights = read_weights_reader(
            Cursor::new(weights_bytes),
            weights_bytes.len(),
            "safetensors",
            &cfg,
        )?;
        Ok(Self::finish_build(cfg, tokenizer, weights, threads))
    }

    fn finish_build(
        cfg: StaticConfig,
        tokenizer: Tokenizer,
        weights: StaticWeights,
        threads: usize,
    ) -> Self {
        let n_threads = if threads == 0 {
            CpuInfo::detect().threads
        } else {
            threads
        };
        let pool = ThreadPool::new(n_threads);
        let scratches = (0..pool.num_threads())
            .map(|_| Mutex::new(WorkerScratch::new()))
            .collect();
        Self {
            cfg,
            tokenizer,
            weights,
            pool,
            scratches,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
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
        let mut out = vec![0f32; texts.len() * self.cfg.dim];
        let total_tokens = self.embed_into(texts, max_len, &mut out)?;
        Ok((out, total_tokens))
    }

    /// Escreve os embeddings diretamente em `out` (`out.len() >= texts.len() * dim`), sem alocacao extra.
    pub fn embed_into(
        &self,
        texts: &[&str],
        max_len: usize,
        out: &mut [f32],
    ) -> Result<usize, String> {
        let cap = if max_len == 0 {
            self.cfg.max_seq_len
        } else {
            max_len.min(self.cfg.max_seq_len)
        };
        if cap == 0 {
            return Err("max_len deve ser > 0".into());
        }
        let dim = self.cfg.dim;
        let pad_id = self.cfg.pad_id as u32;
        let need = texts
            .len()
            .checked_mul(dim)
            .ok_or("overflow em texts.len() * dim")?;
        if out.len() < need {
            return Err(format!(
                "buffer de saida insuficiente: {} < {need}",
                out.len()
            ));
        }
        if texts.is_empty() {
            return Ok(0);
        }
        let out = &mut out[..need];

        let total_bytes: usize = texts.iter().map(|t| t.len()).sum();
        if texts.len() < PARALLEL_MIN_DOCS
            || self.pool.num_threads() <= 1
            || total_bytes < PARALLEL_MIN_BYTES
        {
            let mut local_fallback;
            let mut guard = self.scratches[0].try_lock().ok();
            let ws: &mut WorkerScratch = match guard.as_deref_mut() {
                Some(ws) => ws,
                None => {
                    local_fallback = WorkerScratch::new();
                    &mut local_fallback
                }
            };
            let mut total_tokens = 0usize;
            for (text, dst) in texts.iter().zip(out.chunks_exact_mut(dim)) {
                let norm = normalize_all_caps(text);
                self.tokenizer
                    .encode_single_into(norm.as_ref(), cap, &mut ws.ids);
                total_tokens += ws.ids.len();
                pool_l2_into(&self.weights, &ws.ids, dim, pad_id, dst, &mut ws.dedup)?;
            }
            return Ok(total_tokens);
        }

        let active = (total_bytes / 2_048)
            .clamp(2, self.pool.num_threads())
            .min(texts.len());
        let chunk = if texts.len() >= active * 8 {
            4
        } else {
            (texts.len() / (active * 2)).max(1)
        };

        let out_base = out.as_mut_ptr() as usize;
        let next = AtomicUsize::new(0);
        let total_tokens = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let n_texts = texts.len();

        self.pool.parallel(active, |tid, _| {
            let mut guard = self.scratches[tid].lock().unwrap();
            let WorkerScratch { ids, dedup } = &mut *guard;
            let mut local_tokens = 0usize;
            loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= n_texts {
                    break;
                }
                let end = (start + chunk).min(n_texts);
                for idx in start..end {
                    let norm = normalize_all_caps(texts[idx]);
                    self.tokenizer.encode_single_into(norm.as_ref(), cap, ids);
                    local_tokens += ids.len();
                    // SAFETY: cada `idx` e unico via `fetch_add`, entao as fatias em `out` sao disjuntas.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((out_base as *mut f32).add(idx * dim), dim)
                    };
                    if let Err(e) = pool_l2_into(&self.weights, ids, dim, pad_id, dst, dedup) {
                        let mut slot = first_err.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                        failed.store(true, Ordering::Release);
                        return;
                    }
                }
            }
            total_tokens.fetch_add(local_tokens, Ordering::Relaxed);
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(total_tokens.into_inner())
    }
}

/// Normaliza frases inteiramente em CAIXA ALTA (comuns em notas fiscais, ERPs e cabeçalhos
/// legados) para minúsculas antes da tokenização no `Sururu-32k`, driblando a ausência de
/// normalizador condicional no schema `tokenizer.json` do Hugging Face (`model2vec` /
/// `SentenceTransformers`).
///
/// Regras:
/// - Qualquer texto com ao menos uma letra minúscula retorna intacto sem alocação (`Cow::Borrowed`).
/// - Siglas e códigos curtos (`"STF"`, `"LGPD"`, `"CFOP 5102"`, `"CID-10 E11"`, `"ICMS SP"`)
///   permanecem inalterados.
/// - Dispara apenas com 0 minúsculas e (`upper_words >= 3` ou `upper_words >= 2 && upper_chars >= 10`).
pub fn normalize_all_caps(text: &str) -> Cow<'_, str> {
    if text.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut upper_words = 0usize;
    let mut upper_chars = 0usize;
    let mut in_word = false;
    let mut word_has_upper = false;

    for ch in text.chars() {
        if ch.is_lowercase() {
            return Cow::Borrowed(text);
        }
        if ch.is_alphabetic() {
            if !in_word {
                in_word = true;
                word_has_upper = false;
            }
            if ch.is_uppercase() {
                upper_chars += 1;
                if !word_has_upper {
                    word_has_upper = true;
                    upper_words += 1;
                }
            }
        } else {
            in_word = false;
            word_has_upper = false;
        }
    }

    if upper_words >= 3 || (upper_words >= 2 && upper_chars >= 10) {
        Cow::Owned(text.to_lowercase())
    } else {
        Cow::Borrowed(text)
    }
}

fn validate_static_tokenizer(cfg: &StaticConfig, tokenizer: &Tokenizer) -> Result<(), String> {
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
    Ok(())
}

fn open_file_with_len(path: &Path) -> Result<(File, usize), String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = usize::try_from(
        file.metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len(),
    )
    .map_err(|_| "safetensors: arquivo grande demais")?;
    Ok((file, file_len))
}

pub(crate) struct TensorEntry {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) a: usize,
    pub(crate) b: usize,
}

const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Le e valida apenas o cabecalho JSON de um stream `.safetensors` (arquivo ou `Cursor<&[u8]>`).
pub(crate) fn open_safetensors_reader<R: Read + Seek>(
    mut reader: R,
    total_len: usize,
    label: &str,
) -> Result<(R, usize, HashMap<String, TensorEntry>), String> {
    if total_len < 8 {
        return Err("safetensors: arquivo truncado".into());
    }
    let mut len_buf = [0u8; 8];
    reader
        .read_exact(&mut len_buf)
        .map_err(|e| format!("{label}: {e}"))?;
    let hlen = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| "safetensors: cabecalho grande demais")?;
    if hlen > MAX_HEADER_BYTES {
        return Err("safetensors: cabecalho excede limite de seguranca".into());
    }
    let data_start = 8usize
        .checked_add(hlen)
        .filter(|&end| end <= total_len)
        .ok_or("safetensors: cabecalho excede o arquivo")?;
    let mut hbuf = vec![0u8; hlen];
    reader
        .read_exact(&mut hbuf)
        .map_err(|e| format!("{label}: {e}"))?;
    let header =
        json::parse(std::str::from_utf8(&hbuf).map_err(|_| "safetensors: cabecalho nao e UTF-8")?)?;
    let entries = header
        .as_object()
        .ok_or("safetensors: cabecalho nao e objeto")?;
    let data_len = total_len - data_start;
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
    Ok((reader, data_start, map))
}

/// Abre o `.safetensors`, le e valida apenas o cabecalho JSON (sem carregar os pesos em um buffer extra).
pub(crate) fn open_safetensors(
    path: &Path,
) -> Result<(File, usize, HashMap<String, TensorEntry>), String> {
    let (file, file_len) = open_file_with_len(path)?;
    open_safetensors_reader(file, file_len, &path.display().to_string())
}

pub(crate) fn read_u8_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: usize,
    entry: &TensorEntry,
    expected_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    if entry.b - entry.a != expected_bytes {
        return Err(format!("{label}: bytes incoerentes com shape"));
    }
    reader
        .seek(SeekFrom::Start((data_start + entry.a) as u64))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut buf = vec![0u8; expected_bytes];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("{label}: {e}"))?;
    Ok(buf)
}

/// Reinterpreta `Vec<u8>` como `Vec<i8>` sem copia (mesmo tamanho, alinhamento e layout).
pub(crate) fn vec_u8_to_i8(v: Vec<u8>) -> Vec<i8> {
    let mut v = std::mem::ManuallyDrop::new(v);
    // SAFETY: u8 e i8 possuem tamanho 1, alinhamento 1 e todos os padroes de bits validos;
    // `ManuallyDrop` evita double-free e preserva ptr/len/cap exatos do alocador global.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut i8, v.len(), v.capacity()) }
}

#[allow(dead_code)]
pub(crate) fn read_u16_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: usize,
    entry: &TensorEntry,
    expected_elems: usize,
    label: &str,
) -> Result<Vec<u16>, String> {
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| format!("{label}: overflow de tamanho"))?;
    if entry.b - entry.a != expected_bytes {
        return Err(format!("{label}: bytes incoerentes com shape"));
    }
    reader
        .seek(SeekFrom::Start((data_start + entry.a) as u64))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut out = vec![0u16; expected_elems];
    // SAFETY: `out` e valido para escrita de `expected_bytes` bytes contiguos.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, expected_bytes) };
    reader
        .read_exact(dst)
        .map_err(|e| format!("{label}: {e}"))?;
    #[cfg(target_endian = "big")]
    for v in &mut out {
        *v = u16::from_le_bytes(v.to_ne_bytes());
    }
    Ok(out)
}

pub(crate) fn read_f32_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: usize,
    entry: &TensorEntry,
    expected_elems: usize,
    label: &str,
) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| format!("{label}: overflow de tamanho"))?;
    if entry.b - entry.a != expected_bytes {
        return Err(format!("{label}: bytes incoerentes com shape"));
    }
    reader
        .seek(SeekFrom::Start((data_start + entry.a) as u64))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut out = vec![0f32; expected_elems];
    // SAFETY: `out` e valido para escrita de `expected_bytes` bytes contiguos;
    // todos os valores lidos sao validados contra NaN/Inf pelos chamadores.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, expected_bytes) };
    reader
        .read_exact(dst)
        .map_err(|e| format!("{label}: {e}"))?;
    #[cfg(target_endian = "big")]
    for v in &mut out {
        *v = f32::from_le_bytes(v.to_ne_bytes());
    }
    Ok(out)
}

fn read_weights_reader<R: Read + Seek>(
    reader: R,
    total_len: usize,
    label: &str,
    cfg: &StaticConfig,
) -> Result<StaticWeights, String> {
    match cfg.weights_format.as_str() {
        "f32" => Ok(StaticWeights::F32(read_f32_reader(
            reader, total_len, label, cfg,
        )?)),
        "int8" => {
            let (q, scales) = read_int8_reader(reader, total_len, label, cfg)?;
            Ok(StaticWeights::I8 { q, scales })
        }
        "int4" => {
            let (q, scales) = read_int4_reader(reader, total_len, label, cfg)?;
            Ok(StaticWeights::I4 { q, scales })
        }
        "int2" => {
            let (q, codebooks) = read_int2_reader(reader, total_len, label, cfg)?;
            Ok(StaticWeights::I2 { q, codebooks })
        }
        other => Err(format!("atlantico.json: weights_format `{other}` invalido")),
    }
}

fn read_f32_reader<R: Read + Seek>(
    reader: R,
    total_len: usize,
    label: &str,
    cfg: &StaticConfig,
) -> Result<Vec<f32>, String> {
    let (mut reader, data_start, map) = open_safetensors_reader(reader, total_len, label)?;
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
    let n = cfg.vocab_size * cfg.dim;
    let weights = read_f32_tensor(&mut reader, data_start, t, n, "model.safetensors")?;
    if weights.iter().any(|v| !v.is_finite()) {
        return Err("model.safetensors: `embeddings` contem NaN/Inf".into());
    }
    Ok(weights)
}

fn read_int8_reader<R: Read + Seek>(
    reader: R,
    total_len: usize,
    label: &str,
    cfg: &StaticConfig,
) -> Result<(Vec<i8>, Vec<f32>), String> {
    let (mut reader, data_start, map) = open_safetensors_reader(reader, total_len, label)?;
    if map.len() != 2 {
        return Err(format!(
            "model_int8.safetensors: esperado 2 tensores, encontrado {}",
            map.len()
        ));
    }
    let emb = map
        .get("embeddings")
        .ok_or("model_int8.safetensors: tensor `embeddings` ausente")?;
    let scales_entry = map
        .get("scales")
        .ok_or("model_int8.safetensors: tensor `scales` ausente")?;
    if emb.dtype != "I8" || emb.shape != [cfg.vocab_size, cfg.dim] {
        return Err(format!(
            "model_int8.safetensors: `embeddings` deve ser I8 [{} , {}], veio {:?} {:?}",
            cfg.vocab_size, cfg.dim, emb.dtype, emb.shape
        ));
    }
    if scales_entry.dtype != "F32" || scales_entry.shape != [cfg.vocab_size] {
        return Err(format!(
            "model_int8.safetensors: `scales` deve ser F32 [{}], veio {:?} {:?}",
            cfg.vocab_size, scales_entry.dtype, scales_entry.shape
        ));
    }
    let n = cfg.vocab_size * cfg.dim;
    let q = vec_u8_to_i8(read_u8_tensor(
        &mut reader,
        data_start,
        emb,
        n,
        "model_int8.safetensors",
    )?);
    let scales = read_f32_tensor(
        &mut reader,
        data_start,
        scales_entry,
        cfg.vocab_size,
        "model_int8.safetensors",
    )?;
    if scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err("model_int8.safetensors: escala invalida".into());
    }
    Ok((q, scales))
}

fn read_int4_reader<R: Read + Seek>(
    reader: R,
    total_len: usize,
    label: &str,
    cfg: &StaticConfig,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    if !cfg.dim.is_multiple_of(2) {
        return Err(format!(
            "model_int4.safetensors: dim {} deve ser par para int4",
            cfg.dim
        ));
    }
    let (mut reader, data_start, map) = open_safetensors_reader(reader, total_len, label)?;
    if map.len() != 2 {
        return Err(format!(
            "model_int4.safetensors: esperado 2 tensores, encontrado {}",
            map.len()
        ));
    }
    let emb = map
        .get("embeddings")
        .ok_or("model_int4.safetensors: tensor `embeddings` ausente")?;
    let scales_entry = map
        .get("scales")
        .ok_or("model_int4.safetensors: tensor `scales` ausente")?;
    let packed_dim = cfg.dim / 2;
    if emb.dtype != "U8" || emb.shape != [cfg.vocab_size, packed_dim] {
        return Err(format!(
            "model_int4.safetensors: `embeddings` deve ser U8 [{}, {}], veio {:?} {:?}",
            cfg.vocab_size, packed_dim, emb.dtype, emb.shape
        ));
    }
    if scales_entry.dtype != "F32" || scales_entry.shape != [cfg.vocab_size] {
        return Err(format!(
            "model_int4.safetensors: `scales` deve ser F32 [{}], veio {:?} {:?}",
            cfg.vocab_size, scales_entry.dtype, scales_entry.shape
        ));
    }
    let n = cfg.vocab_size * packed_dim;
    let q = read_u8_tensor(&mut reader, data_start, emb, n, "model_int4.safetensors")?;
    let scales = read_f32_tensor(
        &mut reader,
        data_start,
        scales_entry,
        cfg.vocab_size,
        "model_int4.safetensors",
    )?;
    if scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err("model_int4.safetensors: escala invalida".into());
    }
    Ok((q, scales))
}

fn read_int2_reader<R: Read + Seek>(
    reader: R,
    total_len: usize,
    label: &str,
    cfg: &StaticConfig,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    if !cfg.dim.is_multiple_of(4) {
        return Err(format!(
            "model_int2.safetensors: dim {} deve ser multiplo de 4 para int2",
            cfg.dim
        ));
    }
    let (mut reader, data_start, map) = open_safetensors_reader(reader, total_len, label)?;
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
    let q = read_u8_tensor(&mut reader, data_start, emb, n, "model_int2.safetensors")?;
    let codebooks = read_f32_tensor(
        &mut reader,
        data_start,
        cbs,
        cfg.vocab_size * 4,
        "model_int2.safetensors",
    )?;
    if codebooks.iter().any(|v| !v.is_finite()) {
        return Err("model_int2.safetensors: codebook com NaN/Inf".into());
    }
    Ok((q, codebooks))
}

#[inline(always)]
fn sign4(n: u8) -> i8 {
    let v = (n & 0x0F) as i8;
    if v >= 8 {
        v - 16
    } else {
        v
    }
}

#[inline(always)]
pub(crate) fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` e uma dica somente-leitura que nunca gera fault.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` e uma dica somente-leitura que nunca gera fault.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

// =========================================================================
// Microkernels SIMD para acumulacao `dst[i] += scale * row[i]` (F32 / I8 / I4)
// =========================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn accum_i8x16_neon(
    dp: *mut f32,
    q: std::arch::aarch64::int8x16_t,
    vs: std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    let lo16 = vmovl_s8(vget_low_s8(q));
    let hi16 = vmovl_high_s8(q);
    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let f1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let f3 = vcvtq_f32_s32(vmovl_high_s16(hi16));
    vst1q_f32(dp, vfmaq_f32(vld1q_f32(dp), f0, vs));
    vst1q_f32(dp.add(4), vfmaq_f32(vld1q_f32(dp.add(4)), f1, vs));
    vst1q_f32(dp.add(8), vfmaq_f32(vld1q_f32(dp.add(8)), f2, vs));
    vst1q_f32(dp.add(12), vfmaq_f32(vld1q_f32(dp.add(12)), f3, vs));
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_scaled_f32_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        vst1q_f32(
            dp.add(i),
            vfmaq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i)), vs),
        );
        vst1q_f32(
            dp.add(i + 4),
            vfmaq_f32(vld1q_f32(dp.add(i + 4)), vld1q_f32(sp.add(i + 4)), vs),
        );
        vst1q_f32(
            dp.add(i + 8),
            vfmaq_f32(vld1q_f32(dp.add(i + 8)), vld1q_f32(sp.add(i + 8)), vs),
        );
        vst1q_f32(
            dp.add(i + 12),
            vfmaq_f32(vld1q_f32(dp.add(i + 12)), vld1q_f32(sp.add(i + 12)), vs),
        );
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(
            dp.add(i),
            vfmaq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i)), vs),
        );
        i += 4;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) * scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_scaled_i8_neon(dst: &mut [f32], src: &[i8], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        accum_i8x16_neon(dp.add(i), vld1q_s8(sp.add(i)), vs);
        i += 16;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) as f32 * scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_scaled_i4_neon(dst: &mut [f32], packed: &[u8], scale: f32) {
    use std::arch::aarch64::*;
    let n_bytes = packed.len();
    let dp = dst.as_mut_ptr();
    let sp = packed.as_ptr();
    let vs = vdupq_n_f32(scale);
    let mut j = 0usize;
    while j + 16 <= n_bytes {
        let raw = vreinterpretq_s8_u8(vld1q_u8(sp.add(j)));
        let lo_i8 = vshrq_n_s8::<4>(vshlq_n_s8::<4>(raw));
        let hi_i8 = vshrq_n_s8::<4>(raw);
        let q0 = vzip1q_s8(lo_i8, hi_i8);
        let q1 = vzip2q_s8(lo_i8, hi_i8);
        accum_i8x16_neon(dp.add(2 * j), q0, vs);
        accum_i8x16_neon(dp.add(2 * j + 16), q1, vs);
        j += 16;
    }
    while j < n_bytes {
        let b = *sp.add(j);
        *dp.add(2 * j) += sign4(b) as f32 * scale;
        *dp.add(2 * j + 1) += sign4(b >> 4) as f32 * scale;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn accum_i8x16_avx2(
    dp: *mut f32,
    q: std::arch::x86_64::__m128i,
    vs: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q)));
    _mm256_storeu_ps(dp, _mm256_fmadd_ps(f0, vs, _mm256_loadu_ps(dp)));
    _mm256_storeu_ps(
        dp.add(8),
        _mm256_fmadd_ps(f1, vs, _mm256_loadu_ps(dp.add(8))),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_scaled_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), vs, _mm256_loadu_ps(dp.add(i))),
        );
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(sp.add(i + 8)),
                vs,
                _mm256_loadu_ps(dp.add(i + 8)),
            ),
        );
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), vs, _mm256_loadu_ps(dp.add(i))),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) * scale;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_scaled_i8_avx2(dst: &mut [f32], src: &[i8], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        accum_i8x16_avx2(dp.add(i), _mm_loadu_si128(sp.add(i) as *const __m128i), vs);
        i += 16;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) as f32 * scale;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_scaled_i4_avx2(dst: &mut [f32], packed: &[u8], scale: f32) {
    use std::arch::x86_64::*;
    let n_bytes = packed.len();
    let dp = dst.as_mut_ptr();
    let sp = packed.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let mut j = 0usize;
    while j + 16 <= n_bytes {
        let raw = _mm_loadu_si128(sp.add(j) as *const __m128i);
        let lo_u = _mm_and_si128(raw, mask0f);
        let hi_u = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
        let lo_i8 = _mm_sub_epi8(_mm_xor_si128(lo_u, eight), eight);
        let hi_i8 = _mm_sub_epi8(_mm_xor_si128(hi_u, eight), eight);
        let q0 = _mm_unpacklo_epi8(lo_i8, hi_i8);
        let q1 = _mm_unpackhi_epi8(lo_i8, hi_i8);
        accum_i8x16_avx2(dp.add(2 * j), q0, vs);
        accum_i8x16_avx2(dp.add(2 * j + 16), q1, vs);
        j += 16;
    }
    while j < n_bytes {
        let b = *sp.add(j);
        *dp.add(2 * j) += sign4(b) as f32 * scale;
        *dp.add(2 * j + 1) += sign4(b >> 4) as f32 * scale;
        j += 1;
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn add_scaled_f32_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s * scale;
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn add_scaled_i8_scalar(dst: &mut [f32], src: &[i8], scale: f32) {
    for (d, &q) in dst.iter_mut().zip(src) {
        *d += q as f32 * scale;
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn add_scaled_i4_scalar(dst: &mut [f32], packed: &[u8], scale: f32) {
    for (j, &byte) in packed.iter().enumerate() {
        dst[2 * j] += sign4(byte) as f32 * scale;
        dst[2 * j + 1] += sign4(byte >> 4) as f32 * scale;
    }
}

#[inline(always)]
fn add_scaled_f32(dst: &mut [f32], src: &[f32], scale: f32, avx2: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = avx2;
        // SAFETY: NEON e obrigatorio em aarch64; slices tem mesmo comprimento.
        unsafe { add_scaled_f32_neon(dst, src, scale) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2 {
            // SAFETY: avx2 e fma verificados pelo chamador.
            unsafe { add_scaled_f32_avx2(dst, src, scale) };
        } else {
            add_scaled_f32_scalar(dst, src, scale);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = avx2;
        add_scaled_f32_scalar(dst, src, scale);
    }
}

#[inline(always)]
pub(crate) fn add_scaled_i8(dst: &mut [f32], src: &[i8], scale: f32, avx2: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = avx2;
        // SAFETY: NEON e obrigatorio em aarch64; slices tem mesmo comprimento.
        unsafe { add_scaled_i8_neon(dst, src, scale) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2 {
            // SAFETY: avx2 e fma verificados pelo chamador.
            unsafe { add_scaled_i8_avx2(dst, src, scale) };
        } else {
            add_scaled_i8_scalar(dst, src, scale);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = avx2;
        add_scaled_i8_scalar(dst, src, scale);
    }
}

#[inline(always)]
fn add_scaled_i4(dst: &mut [f32], packed: &[u8], scale: f32, avx2: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = avx2;
        // SAFETY: NEON e obrigatorio em aarch64; `dst.len() == packed.len() * 2`.
        unsafe { add_scaled_i4_neon(dst, packed, scale) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2 {
            // SAFETY: avx2 e fma verificados pelo chamador.
            unsafe { add_scaled_i4_avx2(dst, packed, scale) };
        } else {
            add_scaled_i4_scalar(dst, packed, scale);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = avx2;
        add_scaled_i4_scalar(dst, packed, scale);
    }
}

#[inline(always)]
pub(crate) fn detect_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// =========================================================================
// Deduplicacao intra-documento O(n) com limpeza O(n_unique) e zero heap por doc
// =========================================================================

pub(crate) struct DedupScratch {
    slots: Vec<(u32, u32)>,
    touched: Vec<u32>,
    pub(crate) unique: Vec<(u32, u32)>,
}

impl DedupScratch {
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            touched: Vec::new(),
            unique: Vec::new(),
        }
    }

    /// Agrega `(row_id, count)` em `self.unique`, validando `pad_id` e `row < rows`.
    pub(crate) fn build(&mut self, ids: &[u32], pad_id: u32, rows: usize) -> Result<usize, String> {
        let cap = (ids.len().saturating_mul(2)).next_power_of_two().max(256);
        if self.slots.len() < cap {
            self.slots.resize(cap, (u32::MAX, 0));
        }
        let table_len = self.slots.len();
        let shift = 32 - table_len.trailing_zeros();
        let mask = table_len - 1;

        self.unique.clear();
        self.touched.clear();
        let mut count = 0usize;

        for &id in ids {
            if id == pad_id {
                continue;
            }
            if (id as usize) >= rows {
                self.reset_slots();
                return Err(format!("token id {id} fora das embeddings ({rows} linhas)"));
            }
            count += 1;
            let mut idx = (id.wrapping_mul(0x9E37_79B1) >> shift) as usize;
            loop {
                let (slot_id, u_idx) = self.slots[idx];
                if slot_id == id {
                    self.unique[u_idx as usize].1 += 1;
                    break;
                }
                if slot_id == u32::MAX {
                    let pos = self.unique.len() as u32;
                    self.slots[idx] = (id, pos);
                    self.touched.push(idx as u32);
                    self.unique.push((id, 1));
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        self.reset_slots();
        Ok(count)
    }

    #[inline]
    fn reset_slots(&mut self) {
        for &idx in &self.touched {
            self.slots[idx as usize].0 = u32::MAX;
        }
        self.touched.clear();
    }
}

#[inline]
fn accum_row(
    weights: &StaticWeights,
    row: usize,
    mult: f32,
    dim: usize,
    mean: &mut [f32],
    avx2: bool,
) {
    match weights {
        StaticWeights::F32(w) => {
            let base = row * dim;
            add_scaled_f32(mean, &w[base..base + dim], mult, avx2);
        }
        StaticWeights::I8 { q, scales } => {
            let base = row * dim;
            add_scaled_i8(mean, &q[base..base + dim], mult * scales[row], avx2);
        }
        StaticWeights::I4 { q, scales } => {
            let half = dim / 2;
            let base = row * half;
            add_scaled_i4(mean, &q[base..base + half], mult * scales[row], avx2);
        }
        StaticWeights::I2 { q, codebooks } => {
            let qdim = dim / 4;
            let base = row * qdim;
            let cb_base = row * 4;
            let cb = [
                codebooks[cb_base] * mult,
                codebooks[cb_base + 1] * mult,
                codebooks[cb_base + 2] * mult,
                codebooks[cb_base + 3] * mult,
            ];
            for (j, &byte) in q[base..base + qdim].iter().enumerate() {
                mean[4 * j] += cb[(byte & 0x03) as usize];
                mean[4 * j + 1] += cb[((byte >> 2) & 0x03) as usize];
                mean[4 * j + 2] += cb[((byte >> 4) & 0x03) as usize];
                mean[4 * j + 3] += cb[((byte >> 6) & 0x03) as usize];
            }
        }
    }
}

#[inline(always)]
fn prefetch_row(weights: &StaticWeights, row: usize, dim: usize) {
    match weights {
        StaticWeights::F32(w) => {
            let p = unsafe { w.as_ptr().add(row * dim) as *const u8 };
            prefetch_read(p);
            if dim * 4 > 128 {
                prefetch_read(unsafe { p.add(128) });
            }
        }
        StaticWeights::I8 { q, .. } => {
            let p = unsafe { q.as_ptr().add(row * dim) as *const u8 };
            prefetch_read(p);
            if dim > 128 {
                prefetch_read(unsafe { p.add(128) });
            }
        }
        StaticWeights::I4 { q, .. } => {
            let half = dim / 2;
            let p = unsafe { q.as_ptr().add(row * half) };
            prefetch_read(p);
            if half > 128 {
                prefetch_read(unsafe { p.add(128) });
            }
        }
        StaticWeights::I2 { q, .. } => {
            let p = unsafe { q.as_ptr().add(row * (dim / 4)) };
            prefetch_read(p);
        }
    }
}

fn pool_l2_into(
    weights: &StaticWeights,
    ids: &[u32],
    dim: usize,
    pad_id: u32,
    mean: &mut [f32],
    scratch: &mut DedupScratch,
) -> Result<(), String> {
    if matches!(weights, StaticWeights::I4 { .. }) && !dim.is_multiple_of(2) {
        return Err(format!("dim {dim} deve ser par para int4"));
    }
    if matches!(weights, StaticWeights::I2 { .. }) && !dim.is_multiple_of(4) {
        return Err(format!("dim {dim} deve ser multiplo de 4 para int2"));
    }
    debug_assert_eq!(mean.len(), dim);
    mean.fill(0.0);
    let rows = weights.rows(dim);
    let avx2 = detect_avx2_fma();

    let count = if ids.len() >= DEDUP_THRESHOLD {
        let count = scratch.build(ids, pad_id, rows)?;
        let uniq = &scratch.unique;
        let n_uniq = uniq.len();
        for (i, &(id, cnt)) in uniq.iter().enumerate() {
            if i + PREFETCH_DIST < n_uniq {
                prefetch_row(weights, uniq[i + PREFETCH_DIST].0 as usize, dim);
            }
            accum_row(weights, id as usize, cnt as f32, dim, mean, avx2);
        }
        count
    } else {
        let mut count = 0usize;
        for (i, &id) in ids.iter().enumerate() {
            if id == pad_id {
                continue;
            }
            let row = id as usize;
            if row >= rows {
                return Err(format!("token id {id} fora das embeddings ({rows} linhas)"));
            }
            if let Some(&next_id) = ids.get(i + PREFETCH_DIST) {
                let nr = next_id as usize;
                if next_id != pad_id && nr < rows {
                    prefetch_row(weights, nr, dim);
                }
            }
            accum_row(weights, row, 1.0, dim, mean, avx2);
            count += 1;
        }
        count
    };

    // No linear puro, `L2(sum / count) == L2(sum)`: pula a passada extra de divisao.
    if count > 0 {
        l2_normalize(mean);
    }
    Ok(())
}

pub(crate) fn l2_normalize(v: &mut [f32]) {
    #[cfg(not(target_arch = "wasm32"))]
    let sq = ops::dot_f32(v, v);
    #[cfg(target_arch = "wasm32")]
    let sq = {
        let mut acc = [0f32; 8];
        let (chunks, rem) = v.as_chunks::<8>();
        for c in chunks {
            for l in 0..8 {
                acc[l] += c[l] * c[l];
            }
        }
        let tail: f32 = rem.iter().map(|&x| x * x).sum();
        acc.iter().sum::<f32>() + tail
    };
    let norm = sq.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        v.iter_mut().for_each(|x| *x *= inv);
    }
}

#[cfg(test)]
fn pool_mean_l2(
    weights: &StaticWeights,
    ids: &[u32],
    dim: usize,
    pad_id: u32,
) -> Result<Vec<f32>, String> {
    let mut mean = vec![0f32; dim];
    let mut scratch = DedupScratch::new();
    pool_l2_into(weights, ids, dim, pad_id, &mut mean, &mut scratch)?;
    Ok(mean)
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

    #[test]
    fn pool_into_clears_previous_buffer_contents() {
        let mut scratch = DedupScratch::new();
        let mut buf = vec![99.0, -42.0];
        pool_l2_into(&f32_weights(), &[], 2, 1, &mut buf, &mut scratch).unwrap();
        assert_eq!(buf, vec![0.0, 0.0]);
        buf = vec![99.0, -42.0];
        pool_l2_into(&f32_weights(), &[0, 2], 2, 1, &mut buf, &mut scratch).unwrap();
        assert_eq!(buf, pool_mean_l2(&f32_weights(), &[0, 2], 2, 1).unwrap());
    }

    #[test]
    fn simd_kernels_match_scalar_across_aligned_and_tail_dims() {
        let avx2 = detect_avx2_fma();
        for dim in [18usize, 64, 384, 390] {
            let src_f32: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin()).collect();
            let src_i8: Vec<i8> = (0..dim)
                .map(|i| ((i as i32 * 37) % 255 - 127) as i8)
                .collect();
            let src_i4: Vec<u8> = (0..dim / 2).map(|i| ((i * 53 + 17) & 0xFF) as u8).collect();
            let scale = 0.0173f32;

            let mut d_simd = vec![0.25f32; dim];
            let mut d_ref = vec![0.25f32; dim];
            add_scaled_f32(&mut d_simd, &src_f32, scale, avx2);
            add_scaled_f32_scalar(&mut d_ref, &src_f32, scale);
            for (a, b) in d_simd.iter().zip(&d_ref) {
                assert!((a - b).abs() < 1e-6, "f32 dim={dim}: {a} != {b}");
            }

            d_simd.fill(-0.15);
            d_ref.fill(-0.15);
            add_scaled_i8(&mut d_simd, &src_i8, scale, avx2);
            add_scaled_i8_scalar(&mut d_ref, &src_i8, scale);
            for (a, b) in d_simd.iter().zip(&d_ref) {
                assert!((a - b).abs() < 1e-6, "i8 dim={dim}: {a} != {b}");
            }

            d_simd.fill(0.4);
            d_ref.fill(0.4);
            add_scaled_i4(&mut d_simd, &src_i4, scale, avx2);
            add_scaled_i4_scalar(&mut d_ref, &src_i4, scale);
            for (a, b) in d_simd.iter().zip(&d_ref) {
                assert!((a - b).abs() < 1e-6, "i4 dim={dim}: {a} != {b}");
            }
        }
    }

    #[test]
    fn dedup_pooling_matches_direct_sum_with_repeats_and_pad() {
        let dim = 384usize;
        let rows = 128usize;
        let q: Vec<i8> = (0..rows * dim)
            .map(|i| ((i as i32 * 19 + 7) % 255 - 127) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.005 + (r as f32) * 0.0002).collect();
        let weights = StaticWeights::I8 {
            q: q.clone(),
            scales: scales.clone(),
        };

        // 512 tokens com muitas repeticoes e pad_id=1 misturado (> DEDUP_THRESHOLD)
        let ids: Vec<u32> = (0..512).map(|i| ((i * 13) % 40) as u32).collect();
        let got = pool_mean_l2(&weights, &ids, dim, 1).unwrap();

        let mut naive = vec![0f32; dim];
        for &id in &ids {
            if id == 1 {
                continue;
            }
            let r = id as usize;
            let sc = scales[r];
            for j in 0..dim {
                naive[j] += q[r * dim + j] as f32 * sc;
            }
        }
        l2_normalize(&mut naive);

        let max_abs = got
            .iter()
            .zip(&naive)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos = ops::dot_f32(&got, &naive);
        assert!(max_abs < 1e-5, "max_abs={max_abs}");
        assert!(cos > 0.999_999, "cos={cos}");
    }

    #[test]
    fn parallel_embed_matches_single_thread_exactly() {
        let tok_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sururu-ptbr-32k/tokenizer.json");
        let tok1 = Tokenizer::from_file_kind(&tok_path, TokenizerKind::Static32k).unwrap();
        let tok4 = Tokenizer::from_file_kind(&tok_path, TokenizerKind::Static32k).unwrap();
        let dim = 64usize;
        let vocab = tok1.vocab_real();
        let q: Vec<i8> = (0..vocab * dim)
            .map(|i| ((i.wrapping_mul(31) + 7) % 255) as i8)
            .collect();
        let scales: Vec<f32> = (0..vocab)
            .map(|r| 0.004 + (r % 17) as f32 * 0.001)
            .collect();
        let cfg = StaticConfig {
            format_version: 1,
            model_id: "test-static".into(),
            arch: "static-embedding-v1".into(),
            vocab_size: vocab,
            dim,
            pooling: "mean".into(),
            normalize: "l2".into(),
            pad_id: 1,
            tokenizer_id: "test-tok".into(),
            weights_format: "int8".into(),
            max_seq_len: 512,
        };
        let make = |tok, n_threads| StaticModel {
            cfg: cfg.clone(),
            tokenizer: tok,
            weights: StaticWeights::I8 {
                q: q.clone(),
                scales: scales.clone(),
            },
            pool: ThreadPool::new(n_threads),
            scratches: (0..n_threads)
                .map(|_| Mutex::new(WorkerScratch::new()))
                .collect(),
        };
        let m1 = make(tok1, 1);
        let m4 = make(tok4, 4);

        let long_doc =
            "O Tribunal Regional Federal decidiu manter a regra de correção monetária. ".repeat(20);
        let samples: Vec<String> = (0..64)
            .map(|i| match i % 4 {
                0 => String::new(),
                1 => "<|pad|>".into(),
                2 => format!("Contrato número {i}: cláusula de rescisão e LGPD em 2026."),
                _ => long_doc.clone(),
            })
            .collect();
        let refs: Vec<&str> = samples.iter().map(String::as_str).collect();

        let (e1, t1) = m1.embed(&refs, 512).unwrap();
        let (e4, t4) = m4.embed(&refs, 512).unwrap();
        assert_eq!(t1, t4);
        assert_eq!(e1, e4);
    }

    #[test]
    fn from_bytes_matches_disk_and_supports_format_override() {
        let tok_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sururu-ptbr-32k/tokenizer.json");
        let tok_json = std::fs::read_to_string(&tok_path).unwrap();
        let vocab = 32_768usize;
        let dim = 8usize;
        let packed_dim = dim / 2;
        let mut q = vec![0u8; vocab * packed_dim];
        for (i, b) in q.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29) + 11) & 0xFF) as u8;
        }
        let scales: Vec<f32> = (0..vocab).map(|r| 0.01 + (r % 13) as f32 * 0.002).collect();
        let q_bytes = q.len();
        let s_bytes = scales.len() * 4;
        let hdr = format!(
            r#"{{"embeddings":{{"dtype":"U8","shape":[{vocab},{packed_dim}],"data_offsets":[0,{q_bytes}]}},"scales":{{"dtype":"F32","shape":[{vocab}],"data_offsets":[{q_bytes},{}]}}}}"#,
            q_bytes + s_bytes
        );
        let hbytes = hdr.as_bytes();
        let mut st = Vec::with_capacity(8 + hbytes.len() + q_bytes + s_bytes);
        st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        st.extend_from_slice(hbytes);
        st.extend_from_slice(&q);
        for &s in &scales {
            st.extend_from_slice(&s.to_le_bytes());
        }
        let cfg_int8 = format!(
            r#"{{"format_version":1,"model_id":"test-int4","arch":"static-embedding-v1","vocab_size":{vocab},"dim":{dim},"pooling":"mean","normalize":"l2","pad_id":1,"tokenizer_id":"altomar-br/sururu-ptbr-32k","weights_format":"int8","max_seq_len":512}}"#
        );
        // Com override para int4, carrega mesmo com weights_format="int8" no JSON.
        let m = StaticModel::from_bytes_with_format(&cfg_int8, &tok_json, &st, Some("int4"), 1)
            .unwrap();
        assert_eq!(m.weights_format(), "int4");
        assert_eq!(m.dim(), dim);
        let (emb, toks) = m
            .embed(&["Busca semântica em português brasileiro."], 0)
            .unwrap();
        assert!(toks > 0);
        let norm = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");

        // Se o diretorio real do Pititinga-1 estiver presente, valida paridade exata disco vs memoria.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/pititinga-1");
        if dir.join("atlantico.json").exists() && dir.join("model_int8.safetensors").exists() {
            let disk = StaticModel::load_with_threads(&dir, 1).unwrap();
            let cfg_src = std::fs::read_to_string(dir.join("atlantico.json")).unwrap();
            let tok_src = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
            let w8 = std::fs::read(dir.join("model_int8.safetensors")).unwrap();
            let mem = StaticModel::from_bytes(&cfg_src, &tok_src, &w8, 1).unwrap();
            let sample = [
                "",
                "Resolução do Banco Central sobre Pix.",
                "Ação judicial.",
            ];
            assert_eq!(
                disk.embed(&sample, 0).unwrap(),
                mem.embed(&sample, 0).unwrap()
            );
        }
    }

    #[test]
    fn all_caps_guard_preserves_mixed_case_and_short_acronyms() {
        for kept in [
            "",
            "1234567",
            "STF",
            "LGPD",
            "PIX",
            "CFOP 5102",
            "CID-10 E11",
            "ICMS SP",
            "NF-E",
            "O STF julgou a LGPD em 2026.",
            "Contrato de Prestação de Serviços",
        ] {
            let out = normalize_all_caps(kept);
            assert!(
                matches!(out, Cow::Borrowed(_)),
                "nao deveria normalizar `{kept}`, virou `{out}`"
            );
            assert_eq!(out.as_ref(), kept);
        }

        for (src, want) in [
            ("NOTA FISCAL", "nota fiscal"),
            ("DISPENSA DE LICITAÇÃO", "dispensa de licitação"),
            (
                "CONTRATO DE PRESTAÇÃO DE SERVIÇOS EM NUVEM",
                "contrato de prestação de serviços em nuvem",
            ),
            (
                "ACÓRDÃO DO STF SOBRE RESPONSABILIDADE CIVIL BANCÁRIA",
                "acórdão do stf sobre responsabilidade civil bancária",
            ),
        ] {
            let out = normalize_all_caps(src);
            assert!(
                matches!(out, Cow::Owned(_)),
                "deveria normalizar `{src}` para minusculas"
            );
            assert_eq!(out.as_ref(), want);
        }
    }
}
