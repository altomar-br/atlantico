//! Loader e forward do modo `static-sparse-v1` (recuperacao esparsa estatica CSR sem IDF).
//!
//! Pesos: `model.safetensors` contendo CSR canonica (`embeddings.indptr` I64 `[V+1]`,
//! `embeddings.indices` I32 `[nnz]`, `embeddings.data` F32 `[nnz]`).
//! Forward:
//! - Documento: Sururu-32k -> bag(d) -> L(d) = bag . diag -> p(d) = bag . M
//!              -> u = p^pool_exp / max(L, 1)^len_exp -> w = u*(k1+1)/(u+k1).
//! - Query:     Sururu-32k -> bag(q) -> q_j = sqrt(tf_q(j)) * diag[j]^norm_coef.

use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::config::StaticSparseConfig;
use crate::cpu::{CpuInfo, ThreadPool};
use crate::static_model::{
    open_safetensors, open_safetensors_reader, read_f32_tensor, DedupScratch, TensorEntry,
    PARALLEL_MIN_BYTES, PARALLEL_MIN_DOCS,
};
use crate::tokenizer::{Tokenizer, TokenizerKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseRoute {
    Document,
    Query,
}

impl SparseRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Query => "query",
        }
    }
}

/// Vetor esparso canonico: `indices` estritamente crescentes e mesmo comprimento de `values`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseVec {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

impl SparseVec {
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Produto escalar esparso em dois ponteiros sobre indices ordenados (`O(nnz_a + nnz_b)`).
pub fn dot_sparse(a: &SparseVec, b: &SparseVec) -> f32 {
    dot_sparse_slices(&a.indices, &a.values, &b.indices, &b.values)
}

pub fn dot_sparse_slices(a_idx: &[u32], a_val: &[f32], b_idx: &[u32], b_val: &[f32]) -> f32 {
    debug_assert_eq!(a_idx.len(), a_val.len());
    debug_assert_eq!(b_idx.len(), b_val.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut acc = 0.0f32;
    while i < a_idx.len() && j < b_idx.len() {
        let ai = a_idx[i];
        let bj = b_idx[j];
        if ai == bj {
            acc += a_val[i] * b_val[j];
            i += 1;
            j += 1;
        } else if ai < bj {
            i += 1;
        } else {
            j += 1;
        }
    }
    acc
}

struct SparseScratch {
    lower: String,
    ids: Vec<u32>,
    dedup: DedupScratch,
    acc: Vec<f32>,
    touched: Vec<u32>,
    q_pairs: Vec<(u32, u32)>,
}

impl SparseScratch {
    fn new(vocab_size: usize) -> Self {
        Self {
            lower: String::with_capacity(256),
            ids: Vec::with_capacity(512),
            dedup: DedupScratch::new(),
            acc: vec![0.0f32; vocab_size],
            touched: Vec::with_capacity(256),
            q_pairs: Vec::with_capacity(64),
        }
    }
}

pub struct StaticSparseModel {
    cfg: StaticSparseConfig,
    tokenizer: Tokenizer,
    indptr: Vec<u32>,
    indices: Vec<u32>,
    data: Vec<f32>,
    diag: Vec<f32>,
    query_weights: Vec<f32>,
    pool: ThreadPool,
    scratches: Vec<Mutex<SparseScratch>>,
}

impl StaticSparseModel {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_threads(dir, 0)
    }

    pub fn load_with_threads(dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg_path = dir.join("atlantico.json");
        let cfg = StaticSparseConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let tokenizer =
            Tokenizer::from_file_kind(&dir.join("tokenizer.json"), TokenizerKind::Static32k)?;
        validate_sparse_tokenizer(&cfg, &tokenizer)?;
        let (indptr, indices, data, diag) =
            read_csr(&dir.join("model.safetensors"), cfg.vocab_size)?;
        Ok(Self::finish_build(
            cfg, tokenizer, indptr, indices, data, diag, threads,
        ))
    }

    /// Carrega o modelo esparso diretamente de buffers em memoria (usado por WASM e testes).
    pub fn from_bytes(
        cfg_json: &str,
        tok_json: &str,
        safetensors_bytes: &[u8],
        threads: usize,
    ) -> Result<Self, String> {
        let cfg = StaticSparseConfig::from_json(cfg_json)?;
        let tokenizer = Tokenizer::from_json_kind(tok_json, TokenizerKind::Static32k)?;
        validate_sparse_tokenizer(&cfg, &tokenizer)?;
        let (indptr, indices, data, diag) = read_csr_bytes(safetensors_bytes, cfg.vocab_size)?;
        Ok(Self::finish_build(
            cfg, tokenizer, indptr, indices, data, diag, threads,
        ))
    }

    fn finish_build(
        cfg: StaticSparseConfig,
        tokenizer: Tokenizer,
        indptr: Vec<u32>,
        indices: Vec<u32>,
        data: Vec<f32>,
        diag: Vec<f32>,
        threads: usize,
    ) -> Self {
        let query_weights: Vec<f32> = diag
            .iter()
            .map(|&d| {
                if d > 0.0 {
                    d.powf(cfg.norm_coefficient)
                } else {
                    0.0
                }
            })
            .collect();

        let n_threads = if threads == 0 {
            CpuInfo::detect().threads
        } else {
            threads
        };
        let pool = ThreadPool::new(n_threads);
        let scratches = (0..pool.num_threads())
            .map(|_| Mutex::new(SparseScratch::new(cfg.vocab_size)))
            .collect();

        Self {
            cfg,
            tokenizer,
            indptr,
            indices,
            data,
            diag,
            query_weights,
            pool,
            scratches,
        }
    }

    pub fn config(&self) -> &StaticSparseConfig {
        &self.cfg
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn model_id(&self) -> &str {
        &self.cfg.model_id
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    pub fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn weight_bytes(&self) -> usize {
        self.indptr.len() * 4
            + self.indices.len() * 4
            + self.data.len() * 4
            + self.diag.len() * 4
            + self.query_weights.len() * 4
    }

    /// Codifica um unico texto devolvendo `(SparseVec, tokens_processados)`.
    pub fn encode_one(
        &self,
        text: &str,
        route: SparseRoute,
        max_len: usize,
    ) -> Result<(SparseVec, usize), String> {
        let cap = resolve_cap(max_len, self.cfg.max_seq_len)?;
        let mut local_fallback;
        let mut guard = self.scratches[0].try_lock().ok();
        let ws: &mut SparseScratch = match guard.as_deref_mut() {
            Some(ws) => ws,
            None => {
                local_fallback = SparseScratch::new(self.cfg.vocab_size);
                &mut local_fallback
            }
        };
        let mut out = SparseVec::default();
        let toks = self.encode_single_with_scratch(text, route, cap, ws, &mut out)?;
        Ok((out, toks))
    }

    /// Codifica um lote de textos devolvendo `(Vec<SparseVec>, total_tokens)`.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        route: SparseRoute,
        max_len: usize,
    ) -> Result<(Vec<SparseVec>, usize), String> {
        let cap = resolve_cap(max_len, self.cfg.max_seq_len)?;
        if texts.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut out: Vec<SparseVec> = (0..texts.len()).map(|_| SparseVec::default()).collect();
        let total_bytes: usize = texts.iter().map(|t| t.len()).sum();

        if texts.len() < PARALLEL_MIN_DOCS
            || self.pool.num_threads() <= 1
            || total_bytes < PARALLEL_MIN_BYTES
        {
            let mut local_fallback;
            let mut guard = self.scratches[0].try_lock().ok();
            let ws: &mut SparseScratch = match guard.as_deref_mut() {
                Some(ws) => ws,
                None => {
                    local_fallback = SparseScratch::new(self.cfg.vocab_size);
                    &mut local_fallback
                }
            };
            let mut total_tokens = 0usize;
            for (text, slot) in texts.iter().zip(out.iter_mut()) {
                total_tokens += self.encode_single_with_scratch(text, route, cap, ws, slot)?;
            }
            return Ok((out, total_tokens));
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

        self.pool.parallel(active, |tid, _| {
            let mut local_fallback;
            let mut guard = self.scratches[tid].try_lock().ok();
            let ws: &mut SparseScratch = match guard.as_deref_mut() {
                Some(ws) => ws,
                None => {
                    local_fallback = SparseScratch::new(self.cfg.vocab_size);
                    &mut local_fallback
                }
            };
            let mut local_tokens = 0usize;
            loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= texts.len() {
                    break;
                }
                let end = (start + chunk).min(texts.len());
                for (offset, &text) in texts[start..end].iter().enumerate() {
                    let i = start + offset;
                    // SAFETY: cada indice `i` pertence a um unico bloco `[start, end)` entregue por `fetch_add`.
                    let slot = unsafe { &mut *(out_base as *mut SparseVec).add(i) };
                    match self.encode_single_with_scratch(text, route, cap, ws, slot) {
                        Ok(n) => local_tokens += n,
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            let mut err = first_err.lock().unwrap();
                            if err.is_none() {
                                *err = Some(e);
                            }
                            return;
                        }
                    }
                }
            }
            total_tokens.fetch_add(local_tokens, Ordering::Relaxed);
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok((out, total_tokens.load(Ordering::Relaxed)))
    }

    fn encode_single_with_scratch(
        &self,
        text: &str,
        route: SparseRoute,
        cap: usize,
        ws: &mut SparseScratch,
        out: &mut SparseVec,
    ) -> Result<usize, String> {
        out.indices.clear();
        out.values.clear();

        let input: &str = if self.cfg.lowercase {
            ws.lower.clear();
            for ch in text.chars() {
                for lc in ch.to_lowercase() {
                    ws.lower.push(lc);
                }
            }
            ws.lower.as_str()
        } else {
            text
        };

        self.tokenizer.encode_single_into(input, cap, &mut ws.ids);
        let n_toks = ws.ids.len();
        if n_toks == 0 {
            return Ok(0);
        }

        let valid = ws
            .dedup
            .build(&ws.ids, self.cfg.pad_id as u32, self.cfg.vocab_size)?;
        if valid == 0 {
            return Ok(n_toks);
        }

        match route {
            SparseRoute::Document => {
                let mut eff_len = 0.0f32;
                ws.touched.clear();
                for &(tok, tf) in &ws.dedup.unique {
                    let tf_f = tf as f32;
                    let ti = tok as usize;
                    eff_len += tf_f * self.diag[ti];
                    let start = self.indptr[ti] as usize;
                    let end = self.indptr[ti + 1] as usize;
                    for k in start..end {
                        let col = self.indices[k] as usize;
                        let val = self.data[k];
                        if ws.acc[col] == 0.0 {
                            ws.touched.push(col as u32);
                        }
                        ws.acc[col] += tf_f * val;
                    }
                }
                ws.touched.sort_unstable();
                let inv_len_norm = eff_len.max(1.0).powf(-self.cfg.length_exponent);
                let pexp = self.cfg.pool_exponent;
                let k1 = self.cfg.k1;
                let k1p1 = k1 + 1.0;

                out.indices.reserve(ws.touched.len());
                out.values.reserve(ws.touched.len());
                for &col_u32 in &ws.touched {
                    let col = col_u32 as usize;
                    let raw = ws.acc[col];
                    ws.acc[col] = 0.0;
                    if raw > 0.0 {
                        let u = raw.powf(pexp) * inv_len_norm;
                        let w = u * k1p1 / (u + k1);
                        if w > 0.0 {
                            out.indices.push(col_u32);
                            out.values.push(w);
                        }
                    }
                }
                ws.touched.clear();
            }
            SparseRoute::Query => {
                ws.q_pairs.clear();
                ws.q_pairs.extend_from_slice(&ws.dedup.unique);
                ws.q_pairs.sort_unstable_by_key(|&(tok, _)| tok);
                out.indices.reserve(ws.q_pairs.len());
                out.values.reserve(ws.q_pairs.len());
                for &(tok, tf) in &ws.q_pairs {
                    let qw = self.query_weights[tok as usize];
                    if qw > 0.0 {
                        let w = (tf as f32).sqrt() * qw;
                        if w > 0.0 {
                            out.indices.push(tok);
                            out.values.push(w);
                        }
                    }
                }
            }
        }
        Ok(n_toks)
    }
}

fn validate_sparse_tokenizer(
    cfg: &StaticSparseConfig,
    tokenizer: &Tokenizer,
) -> Result<(), String> {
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

fn resolve_cap(max_len: usize, model_max: usize) -> Result<usize, String> {
    let cap = if max_len == 0 {
        model_max
    } else {
        max_len.min(model_max)
    };
    if cap == 0 {
        return Err("max_len deve ser > 0".into());
    }
    Ok(cap)
}

fn read_i64_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: usize,
    entry: &TensorEntry,
    expected_elems: usize,
    label: &str,
) -> Result<Vec<i64>, String> {
    let expected_bytes = expected_elems
        .checked_mul(8)
        .ok_or_else(|| format!("{label}: overflow de tamanho"))?;
    if entry.b - entry.a != expected_bytes {
        return Err(format!("{label}: bytes incoerentes com shape"));
    }
    reader
        .seek(SeekFrom::Start((data_start + entry.a) as u64))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut out = vec![0i64; expected_elems];
    // SAFETY: `out` e valido para escrita de `expected_bytes` bytes contiguos.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, expected_bytes) };
    reader
        .read_exact(dst)
        .map_err(|e| format!("{label}: {e}"))?;
    #[cfg(target_endian = "big")]
    for v in &mut out {
        *v = i64::from_le_bytes(v.to_ne_bytes());
    }
    Ok(out)
}

fn read_i32_tensor<R: Read + Seek>(
    reader: &mut R,
    data_start: usize,
    entry: &TensorEntry,
    expected_elems: usize,
    label: &str,
) -> Result<Vec<i32>, String> {
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| format!("{label}: overflow de tamanho"))?;
    if entry.b - entry.a != expected_bytes {
        return Err(format!("{label}: bytes incoerentes com shape"));
    }
    reader
        .seek(SeekFrom::Start((data_start + entry.a) as u64))
        .map_err(|e| format!("{label}: {e}"))?;
    let mut out = vec![0i32; expected_elems];
    // SAFETY: `out` e valido para escrita de `expected_bytes` bytes contiguos.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, expected_bytes) };
    reader
        .read_exact(dst)
        .map_err(|e| format!("{label}: {e}"))?;
    #[cfg(target_endian = "big")]
    for v in &mut out {
        *v = i32::from_le_bytes(v.to_ne_bytes());
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
fn read_csr(
    path: &Path,
    vocab_size: usize,
) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>), String> {
    let (file, data_start, map) = open_safetensors(path)?;
    read_csr_opened(file, data_start, map, vocab_size)
}

#[allow(clippy::type_complexity)]
fn read_csr_bytes(
    bytes: &[u8],
    vocab_size: usize,
) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>), String> {
    let (cursor, data_start, map) =
        open_safetensors_reader(Cursor::new(bytes), bytes.len(), "safetensors")?;
    read_csr_opened(cursor, data_start, map, vocab_size)
}

#[allow(clippy::type_complexity)]
fn read_csr_opened<R: Read + Seek>(
    mut reader: R,
    data_start: usize,
    map: std::collections::HashMap<String, TensorEntry>,
    vocab_size: usize,
) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>), String> {
    let ep = map
        .get("embeddings.indptr")
        .ok_or("model.safetensors: tensor `embeddings.indptr` ausente")?;
    let ei = map
        .get("embeddings.indices")
        .ok_or("model.safetensors: tensor `embeddings.indices` ausente")?;
    let ed = map
        .get("embeddings.data")
        .ok_or("model.safetensors: tensor `embeddings.data` ausente")?;

    if ep.dtype != "I64" || ep.shape != [vocab_size + 1] {
        return Err(format!(
            "embeddings.indptr: esperado I64 [{}], obtido {} {:?}",
            vocab_size + 1,
            ep.dtype,
            ep.shape
        ));
    }
    if ei.dtype != "I32" || ei.shape.len() != 1 {
        return Err(format!(
            "embeddings.indices: esperado I32 [nnz], obtido {} {:?}",
            ei.dtype, ei.shape
        ));
    }
    let nnz = ei.shape[0];
    if ed.dtype != "F32" || ed.shape != [nnz] {
        return Err(format!(
            "embeddings.data: esperado F32 [{nnz}], obtido {} {:?}",
            ed.dtype, ed.shape
        ));
    }

    let raw_indptr = read_i64_tensor(&mut reader, data_start, ep, vocab_size + 1, "indptr")?;
    let raw_indices = read_i32_tensor(&mut reader, data_start, ei, nnz, "indices")?;
    let data = read_f32_tensor(&mut reader, data_start, ed, nnz, "data")?;

    if raw_indptr[0] != 0 {
        return Err(format!(
            "embeddings.indptr: indptr[0] deve ser 0 (obtido {})",
            raw_indptr[0]
        ));
    }
    if raw_indptr[vocab_size] as usize != nnz {
        return Err(format!(
            "embeddings.indptr: indptr[{vocab_size}]={} diverge de nnz={nnz}",
            raw_indptr[vocab_size]
        ));
    }

    let mut indptr = Vec::with_capacity(vocab_size + 1);
    let mut prev = 0i64;
    for (i, &v) in raw_indptr.iter().enumerate() {
        if v < prev {
            return Err(format!(
                "embeddings.indptr: nao monotonico na linha {i} ({v} < {prev})"
            ));
        }
        let u = u32::try_from(v).map_err(|_| "embeddings.indptr: excede u32::MAX")?;
        indptr.push(u);
        prev = v;
    }

    let mut indices = Vec::with_capacity(nnz);
    for (k, (&col, &val)) in raw_indices.iter().zip(data.iter()).enumerate() {
        if col < 0 || (col as usize) >= vocab_size {
            return Err(format!(
                "embeddings.indices[{k}]={col} fora do vocabulario {vocab_size}"
            ));
        }
        if !val.is_finite() || val < 0.0 {
            return Err(format!(
                "embeddings.data[{k}]={val} invalido (deve ser finito e >= 0)"
            ));
        }
        indices.push(col as u32);
    }

    let mut diag = vec![0.0f32; vocab_size];
    for row in 0..vocab_size {
        let start = indptr[row] as usize;
        let end = indptr[row + 1] as usize;
        let mut last_col: Option<u32> = None;
        for k in start..end {
            let col = indices[k];
            if let Some(p) = last_col {
                if col <= p {
                    return Err(format!(
                        "embeddings.indices: linha {row} nao estritamente crescente ({col} <= {p})"
                    ));
                }
            }
            last_col = Some(col);
            if col as usize == row {
                diag[row] = data[k];
            }
        }
    }

    Ok((indptr, indices, data, diag))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_test_safetensors(
        path: &Path,
        indptr: &[i64],
        indices: &[i32],
        data: &[f32],
        vocab_size: usize,
    ) {
        let b_p = indptr.len() * 8;
        let b_i = indices.len() * 4;
        let b_d = data.len() * 4;
        let hdr = format!(
            r#"{{"__metadata__":{{"embeddings.shape":"[{vocab_size}, {vocab_size}]"}},"embeddings.indptr":{{"dtype":"I64","shape":[{}],"data_offsets":[0,{}]}},"embeddings.indices":{{"dtype":"I32","shape":[{}],"data_offsets":[{},{}]}},"embeddings.data":{{"dtype":"F32","shape":[{}],"data_offsets":[{},{}]}}}}"#,
            indptr.len(),
            b_p,
            indices.len(),
            b_p,
            b_p + b_i,
            data.len(),
            b_p + b_i,
            b_p + b_i + b_d
        );
        let hbytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hbytes.len() + b_p + b_i + b_d);
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hbytes);
        for &v in indptr {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in indices {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn dot_sparse_computes_exact_intersection() {
        let a = SparseVec {
            indices: vec![1, 4, 10, 20],
            values: vec![0.5, 2.0, 3.0, 1.5],
        };
        let b = SparseVec {
            indices: vec![2, 4, 15, 20],
            values: vec![10.0, 0.25, 9.0, 2.0],
        };
        assert!((dot_sparse(&a, &b) - (2.0 * 0.25 + 1.5 * 2.0)).abs() < 1e-6);
        assert_eq!(dot_sparse(&SparseVec::default(), &b), 0.0);
    }

    #[test]
    fn read_csr_validates_strict_invariants() {
        let dir = std::env::temp_dir().join(format!("atlantico_csr_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.safetensors");

        // Valido: V=4, linha 0 -> (0:0.5, 2:0.2), linha 1 -> vazia, linha 2 -> (2:1.5), linha 3 -> (3:0.8)
        write_test_safetensors(
            &p,
            &[0, 2, 2, 3, 4],
            &[0, 2, 2, 3],
            &[0.5, 0.2, 1.5, 0.8],
            4,
        );
        let (indptr, indices, data, diag) = read_csr(&p, 4).unwrap();
        assert_eq!(indptr, vec![0, 2, 2, 3, 4]);
        assert_eq!(indices, vec![0, 2, 2, 3]);
        assert_eq!(data, vec![0.5, 0.2, 1.5, 0.8]);
        assert_eq!(diag, vec![0.5, 0.0, 1.5, 0.8]);

        // Rejeita valor negativo
        write_test_safetensors(&p, &[0, 1, 1, 1, 1], &[0], &[-0.1], 4);
        assert!(read_csr(&p, 4).is_err());

        // Rejeita indice fora do vocabulario
        write_test_safetensors(&p, &[0, 1, 1, 1, 1], &[4], &[0.5], 4);
        assert!(read_csr(&p, 4).is_err());

        // Rejeita indptr nao monotonico
        write_test_safetensors(&p, &[0, 2, 1, 2, 2], &[0, 1], &[0.5, 0.5], 4);
        assert!(read_csr(&p, 4).is_err());

        // Rejeita colunas nao ordenadas na linha
        write_test_safetensors(&p, &[0, 2, 2, 2, 2], &[2, 1], &[0.5, 0.5], 4);
        assert!(read_csr(&p, 4).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sparse_model_loads_and_matches_batch_vs_single_when_present() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/ambore-1");
        if !dir.join("atlantico.json").exists() {
            return;
        }
        let m1 = StaticSparseModel::load_with_threads(&dir, 1).unwrap();
        let m4 = StaticSparseModel::load_with_threads(&dir, 4).unwrap();
        assert_eq!(m1.vocab_size(), 32_768);
        assert_eq!(m1.nnz(), 136_062);

        let docs = [
            "Acórdão do TCU sobre dispensa de licitação na Lei 14.133/2021.",
            "Resolução BCB sobre regras do Pix e instituições financeiras.",
            "Diagnóstico de câncer de pulmão e tratamento oncológico.",
            "Contrato administrativo e reequilíbrio econômico-financeiro.",
        ];
        let (v1, t1) = m1.encode_batch(&docs, SparseRoute::Document, 0).unwrap();
        let (v4, t4) = m4.encode_batch(&docs, SparseRoute::Document, 0).unwrap();
        assert_eq!(t1, t4);
        assert_eq!(v1, v4);

        let (q_tcu, _) = m1
            .encode_one("licitação dispensa TCU", SparseRoute::Query, 0)
            .unwrap();
        let s0 = dot_sparse(&q_tcu, &v1[0]);
        let s2 = dot_sparse(&q_tcu, &v1[2]);
        assert!(s0 > s2 && s0 > 0.0, "esperado s0 ({s0}) > s2 ({s2})");

        let cfg_src = std::fs::read_to_string(dir.join("atlantico.json")).unwrap();
        let tok_src = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
        let st_bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
        let mem = StaticSparseModel::from_bytes(&cfg_src, &tok_src, &st_bytes, 1).unwrap();
        assert_eq!(
            mem.encode_batch(&docs, SparseRoute::Document, 0).unwrap(),
            (v1, t1)
        );
        assert_eq!(
            mem.encode_one("licitação dispensa TCU", SparseRoute::Query, 0)
                .unwrap()
                .0,
            q_tcu
        );
    }

    #[test]
    fn read_csr_bytes_matches_disk() {
        let dir = std::env::temp_dir().join(format!("atlantico_csr_mem_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.safetensors");
        write_test_safetensors(
            &p,
            &[0, 2, 2, 3, 4],
            &[0, 2, 2, 3],
            &[0.5, 0.2, 1.5, 0.8],
            4,
        );
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(read_csr(&p, 4).unwrap(), read_csr_bytes(&bytes, 4).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
