//! Loader e forward do modo `static-dan-v1` (Sardinha-1: Static-DAN assimetrico).
//!
//! Pesos: `model_int8.safetensors` (embeddings e projeções lineares I8 + escalas F16 por linha,
//! LayerNorm e biases F32).
//! Forward: Sururu-32k -> mean-pool 640d SIMD/dedup -> Trunk (LN + MLP GELU + N blocos residuais + LN)
//! -> Router assimetrico (`document` ou `query`, com corte MRL na camada final) -> L2.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::config::StaticDanConfig;
use crate::cpu::{CpuInfo, ThreadPool};
use crate::ops::{self, ActQ8};
use crate::static_model::{
    add_scaled_i8, detect_avx2_fma, l2_normalize, open_safetensors, prefetch_read, read_f32_tensor,
    read_u16_tensor, read_u8_tensor, vec_u8_to_i8, DedupScratch, TensorEntry, WorkerScratch,
    DEDUP_THRESHOLD, PARALLEL_MIN_BYTES, PARALLEL_MIN_DOCS, PREFETCH_DIST,
};
use crate::tokenizer::{Tokenizer, TokenizerKind};
use crate::weights::{f16_to_f32, Q8Matrix};

const B_TILE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DanRoute {
    Document,
    Query,
}

impl DanRoute {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "document" | "doc" => Ok(Self::Document),
            "query" | "q" => Ok(Self::Query),
            other => Err(format!(
                "rota `{other}` invalida (use `document` ou `query`)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Query => "query",
        }
    }
}

struct LayerNormWeights {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNormWeights {
    fn byte_len(&self) -> usize {
        (self.w.len() + self.b.len()) * 4
    }
}

struct LinearQ8 {
    w: Q8Matrix,
    b: Vec<f32>,
}

impl LinearQ8 {
    fn byte_len(&self) -> usize {
        self.w.byte_len() + self.b.len() * 4
    }
}

#[derive(Default)]
struct DanWorkspace {
    buf_emb: Vec<f32>,
    buf_hid: Vec<f32>,
    buf_hid2: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    buf_res: Vec<f32>,
    act_q8: ActQ8,
}

impl DanWorkspace {
    fn ensure(&mut self, m: usize, d_emb: usize, d_hid: usize, d_out: usize) {
        let need_emb = m * d_emb;
        let need_hid = m * d_hid.max(d_emb);
        let need_out = m * d_out;
        if self.buf_emb.len() < need_emb {
            self.buf_emb.resize(need_emb, 0.0);
        }
        if self.buf_hid.len() < need_hid {
            self.buf_hid.resize(need_hid, 0.0);
        }
        if self.buf_hid2.len() < m * d_hid {
            self.buf_hid2.resize(m * d_hid, 0.0);
        }
        if self.buf_a.len() < need_out {
            self.buf_a.resize(need_out, 0.0);
        }
        if self.buf_b.len() < need_out {
            self.buf_b.resize(need_out, 0.0);
        }
        if self.buf_res.len() < need_out {
            self.buf_res.resize(need_out, 0.0);
        }
    }
}

pub struct StaticDanModel {
    cfg: StaticDanConfig,
    default_route: DanRoute,
    tokenizer: Tokenizer,
    emb_q: Vec<i8>,
    emb_scales: Vec<f32>,
    ln0: LayerNormWeights,
    d_up: LinearQ8,
    d_dn: LinearQ8,
    res_lns: Vec<LayerNormWeights>,
    res_lins: Vec<LinearQ8>,
    ln_out: LayerNormWeights,
    doc_lin: LinearQ8,
    q_lin1: LinearQ8,
    q_mid: Option<(LayerNormWeights, LinearQ8)>,
    q_lin2: LinearQ8,
    pool: ThreadPool,
    tok_scratches: Vec<Mutex<WorkerScratch>>,
    ws: Mutex<DanWorkspace>,
}

impl StaticDanModel {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_threads(dir, 0)
    }

    pub fn load_with_threads(dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg_path = dir.join("atlantico.json");
        let cfg = StaticDanConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let default_route = DanRoute::parse(&cfg.default_route)?;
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

        let weights_path = dir.join("model_int8.safetensors");
        let (mut file, data_start, map) = open_safetensors(&weights_path)?;
        let expected_tensors = 15 + 5 * cfg.n_res + if cfg.q_layers == 3 { 11 } else { 6 };
        if map.len() != expected_tensors {
            return Err(format!(
                "model_int8.safetensors: esperado {expected_tensors} tensores, encontrado {}",
                map.len()
            ));
        }

        let (emb_q, emb_scales) = load_emb_i8(
            &mut file,
            data_start,
            &map,
            "0.embedding.weight",
            cfg.vocab_size,
            cfg.d_emb,
        )?;
        let ln0 = load_ln(&mut file, data_start, &map, "1.norm", cfg.d_emb)?;
        let d_up = load_linear(
            &mut file, data_start, &map, "2.linear", cfg.d_hid, cfg.d_emb,
        )?;
        let d_dn = load_linear(
            &mut file, data_start, &map, "3.linear", cfg.d_out, cfg.d_hid,
        )?;

        let mut res_lns = Vec::with_capacity(cfg.n_res);
        let mut res_lins = Vec::with_capacity(cfg.n_res);
        for i in 0..cfg.n_res {
            let ln_prefix = format!("{}.norm", 4 + 2 * i);
            let lin_prefix = format!("{}.linear", 5 + 2 * i);
            res_lns.push(load_ln(&mut file, data_start, &map, &ln_prefix, cfg.d_out)?);
            res_lins.push(load_linear(
                &mut file,
                data_start,
                &map,
                &lin_prefix,
                cfg.d_out,
                cfg.d_out,
            )?);
        }

        let ln_out_prefix = format!("{}.norm", 4 + 2 * cfg.n_res);
        let ln_out = load_ln(&mut file, data_start, &map, &ln_out_prefix, cfg.d_out)?;

        let r_idx = 5 + 2 * cfg.n_res;
        let doc_lin = load_linear(
            &mut file,
            data_start,
            &map,
            &format!("{r_idx}.sub_modules.document.0.linear"),
            cfg.d_out,
            cfg.d_out,
        )?;
        let q_lin1 = load_linear(
            &mut file,
            data_start,
            &map,
            &format!("{r_idx}.sub_modules.query.0.linear"),
            cfg.d_out,
            cfg.d_out,
        )?;
        let (q_mid, q_lin2) = if cfg.q_layers == 3 {
            let q_ln = load_ln(
                &mut file,
                data_start,
                &map,
                &format!("{r_idx}.sub_modules.query.1.norm"),
                cfg.d_out,
            )?;
            let q_dm = load_linear(
                &mut file,
                data_start,
                &map,
                &format!("{r_idx}.sub_modules.query.2.linear"),
                cfg.d_out,
                cfg.d_out,
            )?;
            let q_d2 = load_linear(
                &mut file,
                data_start,
                &map,
                &format!("{r_idx}.sub_modules.query.3.linear"),
                cfg.d_out,
                cfg.d_out,
            )?;
            (Some((q_ln, q_dm)), q_d2)
        } else {
            let q_d2 = load_linear(
                &mut file,
                data_start,
                &map,
                &format!("{r_idx}.sub_modules.query.1.linear"),
                cfg.d_out,
                cfg.d_out,
            )?;
            (None, q_d2)
        };

        let n_threads = if threads == 0 {
            CpuInfo::detect().threads
        } else {
            threads
        };
        let pool = ThreadPool::new(n_threads);
        let tok_scratches = (0..pool.num_threads())
            .map(|_| Mutex::new(WorkerScratch::new()))
            .collect();

        Ok(Self {
            cfg,
            default_route,
            tokenizer,
            emb_q,
            emb_scales,
            ln0,
            d_up,
            d_dn,
            res_lns,
            res_lins,
            ln_out,
            doc_lin,
            q_lin1,
            q_mid,
            q_lin2,
            pool,
            tok_scratches,
            ws: Mutex::new(DanWorkspace::default()),
        })
    }

    pub fn config(&self) -> &StaticDanConfig {
        &self.cfg
    }

    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn model_id(&self) -> &str {
        &self.cfg.model_id
    }

    pub fn dim(&self) -> usize {
        self.cfg.d_out
    }

    pub fn mrl_dims(&self) -> &[usize] {
        &self.cfg.mrl_dims
    }

    pub fn default_route(&self) -> DanRoute {
        self.default_route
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
        let mut total = self.emb_q.len()
            + self.emb_scales.len() * 4
            + self.ln0.byte_len()
            + self.d_up.byte_len()
            + self.d_dn.byte_len()
            + self.ln_out.byte_len()
            + self.doc_lin.byte_len()
            + self.q_lin1.byte_len()
            + self.q_lin2.byte_len();
        for ln in &self.res_lns {
            total += ln.byte_len();
        }
        for lin in &self.res_lins {
            total += lin.byte_len();
        }
        if let Some((ln, lin)) = &self.q_mid {
            total += ln.byte_len() + lin.byte_len();
        }
        total
    }

    /// Embeddings achatados em `texts.len() * out_dim` e total de tokens processados.
    pub fn embed(
        &self,
        texts: &[&str],
        route: DanRoute,
        mrl_dim: Option<usize>,
        max_len: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        let out_dim = match mrl_dim {
            Some(d) => self.cfg.validate_mrl_dim(d)?,
            None => self.cfg.d_out,
        };
        let mut out = vec![0f32; texts.len() * out_dim];
        let total_tokens = self.embed_into(texts, route, mrl_dim, max_len, &mut out)?;
        Ok((out, total_tokens))
    }

    /// Escreve os embeddings diretamente em `out` (`out.len() >= texts.len() * out_dim`), sem alocacao extra.
    pub fn embed_into(
        &self,
        texts: &[&str],
        route: DanRoute,
        mrl_dim: Option<usize>,
        max_len: usize,
        out: &mut [f32],
    ) -> Result<usize, String> {
        let out_dim = match mrl_dim {
            Some(d) => self.cfg.validate_mrl_dim(d)?,
            None => self.cfg.d_out,
        };
        let cap = if max_len == 0 {
            self.cfg.max_seq_len
        } else {
            max_len.min(self.cfg.max_seq_len)
        };
        if cap == 0 {
            return Err("max_len deve ser > 0".into());
        }
        let need = texts
            .len()
            .checked_mul(out_dim)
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

        let mut local_ws;
        let mut guard = self.ws.try_lock().ok();
        let ws: &mut DanWorkspace = match guard.as_deref_mut() {
            Some(ws) => ws,
            None => {
                local_ws = DanWorkspace::default();
                &mut local_ws
            }
        };

        let mut total_tokens = 0usize;
        for (tile_idx, tile_texts) in texts.chunks(B_TILE).enumerate() {
            let start = tile_idx * B_TILE;
            let m = tile_texts.len();
            let tile_out = &mut out[start * out_dim..(start + m) * out_dim];
            total_tokens += self.embed_tile(tile_texts, route, out_dim, cap, tile_out, ws)?;
        }
        Ok(total_tokens)
    }

    fn embed_tile(
        &self,
        texts: &[&str],
        route: DanRoute,
        out_dim: usize,
        cap: usize,
        tile_out: &mut [f32],
        ws: &mut DanWorkspace,
    ) -> Result<usize, String> {
        let m = texts.len();
        let (d_emb, d_hid, d_out) = (self.cfg.d_emb, self.cfg.d_hid, self.cfg.d_out);
        let eps = self.cfg.norm_eps;
        ws.ensure(m, d_emb, d_hid, d_out);

        // Fase A: tokenizacao + pooling mean 640d (com 1/count fundido na escala)
        let tile_tokens = self.tokenize_and_pool_tile(texts, cap, &mut ws.buf_emb[..m * d_emb])?;

        // Fase B: Trunk compartilhado
        let n_emb = m * d_emb;
        let n_hid = m * d_hid;
        let n_out = m * d_out;

        // Reusa `buf_hid[..n_emb]` como destino de `ln0` (descartado logo apos `d_up`).
        ops::layer_norm_q8(
            &ws.buf_emb[..n_emb],
            &self.ln0.w,
            &self.ln0.b,
            eps,
            &mut ws.buf_hid[..n_emb],
            &mut ws.act_q8,
            &self.pool,
        );
        ops::linear_q8(
            &ws.act_q8,
            &self.d_up.w,
            Some(&self.d_up.b),
            &mut ws.buf_hid[..n_hid],
            &self.pool,
        );
        ops::gelu_q8(
            &ws.buf_hid[..n_hid],
            d_hid,
            &mut ws.buf_hid2[..n_hid],
            &mut ws.act_q8,
            &self.pool,
        );
        ops::linear_q8(
            &ws.act_q8,
            &self.d_dn.w,
            Some(&self.d_dn.b),
            &mut ws.buf_a[..n_out],
            &self.pool,
        );

        // Entrada do primeiro bloco residual: `buf_res = res_lns[0](x)` e `act_q8 = q8(buf_res)`.
        ops::layer_norm_q8(
            &ws.buf_a[..n_out],
            &self.res_lns[0].w,
            &self.res_lns[0].b,
            eps,
            &mut ws.buf_res[..n_out],
            &mut ws.act_q8,
            &self.pool,
        );

        // Blocos 0 .. n_res - 1 (GELU + residual + proximo LayerNorm + Q8 em 1 barreira)
        let last = self.cfg.n_res - 1;
        for i in 0..last {
            ops::linear_q8(
                &ws.act_q8,
                &self.res_lins[i].w,
                Some(&self.res_lins[i].b),
                &mut ws.buf_a[..n_out],
                &self.pool,
            );
            ops::gelu_add_layer_norm_q8(
                &ws.buf_a[..n_out],
                &ws.buf_res[..n_out],
                &self.res_lns[i + 1].w,
                &self.res_lns[i + 1].b,
                eps,
                &mut ws.buf_b[..n_out],
                &mut ws.act_q8,
                &self.pool,
            );
            std::mem::swap(&mut ws.buf_res, &mut ws.buf_b);
        }

        // Ultimo bloco residual (Identity + residual + ln_out + Q8 em 1 barreira)
        ops::linear_q8(
            &ws.act_q8,
            &self.res_lins[last].w,
            Some(&self.res_lins[last].b),
            &mut ws.buf_a[..n_out],
            &self.pool,
        );
        ops::add_layer_norm_q8(
            &ws.buf_a[..n_out],
            Some(&ws.buf_res[..n_out]),
            &self.ln_out.w,
            &self.ln_out.b,
            eps,
            &mut ws.buf_b[..n_out],
            &mut ws.act_q8,
            &self.pool,
        );
        std::mem::swap(&mut ws.buf_res, &mut ws.buf_b);

        // Fase C: Router assimetrico + corte MRL na ultima projecao + L2
        let n_cols = if out_dim == d_out || out_dim.is_multiple_of(4) {
            out_dim
        } else {
            out_dim.next_multiple_of(4).min(d_out)
        };

        match route {
            DanRoute::Document => {
                ops::linear_q8_cols(
                    &ws.act_q8,
                    &self.doc_lin.w,
                    Some(&self.doc_lin.b),
                    n_cols,
                    &mut ws.buf_a[..n_out],
                    &self.pool,
                );
            }
            DanRoute::Query => {
                ops::linear_q8(
                    &ws.act_q8,
                    &self.q_lin1.w,
                    Some(&self.q_lin1.b),
                    &mut ws.buf_a[..n_out],
                    &self.pool,
                );
                if let Some((q_ln_mid, q_lin_mid)) = &self.q_mid {
                    ops::gelu_add_layer_norm_q8(
                        &ws.buf_a[..n_out],
                        &ws.buf_res[..n_out],
                        &q_ln_mid.w,
                        &q_ln_mid.b,
                        eps,
                        &mut ws.buf_b[..n_out],
                        &mut ws.act_q8,
                        &self.pool,
                    );
                    std::mem::swap(&mut ws.buf_res, &mut ws.buf_b);

                    ops::linear_q8(
                        &ws.act_q8,
                        &q_lin_mid.w,
                        Some(&q_lin_mid.b),
                        &mut ws.buf_a[..n_out],
                        &self.pool,
                    );
                    ops::gelu_add_q8(
                        &ws.buf_a[..n_out],
                        &ws.buf_res[..n_out],
                        d_out,
                        &mut ws.buf_b[..n_out],
                        &mut ws.act_q8,
                        &self.pool,
                    );
                    std::mem::swap(&mut ws.buf_res, &mut ws.buf_b);
                } else {
                    ops::gelu_add_q8(
                        &ws.buf_a[..n_out],
                        &ws.buf_res[..n_out],
                        d_out,
                        &mut ws.buf_b[..n_out],
                        &mut ws.act_q8,
                        &self.pool,
                    );
                    std::mem::swap(&mut ws.buf_res, &mut ws.buf_b);
                }

                ops::linear_q8_cols(
                    &ws.act_q8,
                    &self.q_lin2.w,
                    Some(&self.q_lin2.b),
                    n_cols,
                    &mut ws.buf_a[..n_out],
                    &self.pool,
                );
            }
        }

        // Epilogo: residual + L2 nas `out_dim` colunas MRL
        for r in 0..m {
            let dst = &mut tile_out[r * out_dim..(r + 1) * out_dim];
            let lin = &ws.buf_a[r * d_out..r * d_out + out_dim];
            let res = &ws.buf_res[r * d_out..r * d_out + out_dim];
            for ((d, &l), &rv) in dst.iter_mut().zip(lin).zip(res) {
                *d = l + rv;
            }
            l2_normalize(dst);
        }

        Ok(tile_tokens)
    }

    fn tokenize_and_pool_tile(
        &self,
        texts: &[&str],
        cap: usize,
        pooled_out: &mut [f32],
    ) -> Result<usize, String> {
        let d_emb = self.cfg.d_emb;
        let pad_id = self.cfg.pad_id as u32;
        let avx2 = detect_avx2_fma();
        let total_bytes: usize = texts.iter().map(|t| t.len()).sum();

        if texts.len() < PARALLEL_MIN_DOCS
            || self.pool.num_threads() <= 1
            || total_bytes < PARALLEL_MIN_BYTES
        {
            let mut local_fallback;
            let mut guard = self.tok_scratches[0].try_lock().ok();
            let sc: &mut WorkerScratch = match guard.as_deref_mut() {
                Some(s) => s,
                None => {
                    local_fallback = WorkerScratch::new();
                    &mut local_fallback
                }
            };
            let mut total_tokens = 0usize;
            for (text, dst) in texts.iter().zip(pooled_out.chunks_exact_mut(d_emb)) {
                self.tokenizer.encode_single_into(text, cap, &mut sc.ids);
                total_tokens += sc.ids.len();
                pool_mean_i8_into(
                    &self.emb_q,
                    &self.emb_scales,
                    &sc.ids,
                    d_emb,
                    pad_id,
                    dst,
                    &mut sc.dedup,
                    avx2,
                )?;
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

        let out_base = pooled_out.as_mut_ptr() as usize;
        let next = AtomicUsize::new(0);
        let total_tokens = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let n_texts = texts.len();

        self.pool.parallel(active, |tid, _| {
            let mut local_fallback;
            let mut guard = self.tok_scratches[tid].try_lock().ok();
            let WorkerScratch { ids, dedup } = match guard.as_deref_mut() {
                Some(s) => s,
                None => {
                    local_fallback = WorkerScratch::new();
                    &mut local_fallback
                }
            };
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
                    self.tokenizer.encode_single_into(texts[idx], cap, ids);
                    local_tokens += ids.len();
                    // SAFETY: cada `idx` e unico via `fetch_add`, entao as fatias sao disjuntas.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_base as *mut f32).add(idx * d_emb),
                            d_emb,
                        )
                    };
                    if let Err(e) = pool_mean_i8_into(
                        &self.emb_q,
                        &self.emb_scales,
                        ids,
                        d_emb,
                        pad_id,
                        dst,
                        dedup,
                        avx2,
                    ) {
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

#[inline(always)]
fn prefetch_emb_row(emb_q: &[i8], row: usize, d_emb: usize) {
    // SAFETY: chamador garante `row * d_emb + d_emb <= emb_q.len()`.
    unsafe {
        let p = emb_q.as_ptr().add(row * d_emb) as *const u8;
        prefetch_read(p);
        if d_emb > 128 {
            prefetch_read(p.add(128));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pool_mean_i8_into(
    emb_q: &[i8],
    emb_scales: &[f32],
    ids: &[u32],
    d_emb: usize,
    pad_id: u32,
    dst: &mut [f32],
    scratch: &mut DedupScratch,
    avx2: bool,
) -> Result<(), String> {
    debug_assert_eq!(dst.len(), d_emb);
    dst.fill(0.0);
    let rows = emb_scales.len();
    if ids.len() >= DEDUP_THRESHOLD {
        let count = scratch.build(ids, pad_id, rows)?;
        if count == 0 {
            return Ok(());
        }
        let inv_count = 1.0 / count as f32;
        let uniq = &scratch.unique;
        let n_uniq = uniq.len();
        for (i, &(id, cnt)) in uniq.iter().enumerate() {
            if i + PREFETCH_DIST < n_uniq {
                prefetch_emb_row(emb_q, uniq[i + PREFETCH_DIST].0 as usize, d_emb);
            }
            let r = id as usize;
            let base = r * d_emb;
            let scale = (cnt as f32) * inv_count * emb_scales[r];
            add_scaled_i8(dst, &emb_q[base..base + d_emb], scale, avx2);
        }
    } else {
        let mut count = 0usize;
        for &id in ids {
            if id == pad_id {
                continue;
            }
            if (id as usize) >= rows {
                return Err(format!("token id {id} fora das embeddings ({rows} linhas)"));
            }
            count += 1;
        }
        if count == 0 {
            return Ok(());
        }
        let inv_count = 1.0 / count as f32;
        for (i, &id) in ids.iter().enumerate() {
            if id == pad_id {
                continue;
            }
            let r = id as usize;
            if let Some(&next_id) = ids.get(i + PREFETCH_DIST) {
                let nr = next_id as usize;
                if next_id != pad_id && nr < rows {
                    prefetch_emb_row(emb_q, nr, d_emb);
                }
            }
            let base = r * d_emb;
            add_scaled_i8(
                dst,
                &emb_q[base..base + d_emb],
                inv_count * emb_scales[r],
                avx2,
            );
        }
    }
    Ok(())
}

// =========================================================================
// Leitura validada dos tensores de `model_int8.safetensors`
// =========================================================================

fn get_entry<'a>(
    map: &'a HashMap<String, TensorEntry>,
    name: &str,
) -> Result<&'a TensorEntry, String> {
    map.get(name)
        .ok_or_else(|| format!("model_int8.safetensors: tensor `{name}` ausente"))
}

fn load_f32_1d(
    file: &mut File,
    data_start: usize,
    map: &HashMap<String, TensorEntry>,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, String> {
    let e = get_entry(map, name)?;
    if e.dtype != "F32" || e.shape != [len] {
        return Err(format!(
            "model_int8.safetensors: `{name}` deve ser F32 [{len}], veio {} {:?}",
            e.dtype, e.shape
        ));
    }
    let vals = read_f32_tensor(file, data_start, e, len, name)?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(format!("model_int8.safetensors: `{name}` contem NaN/Inf"));
    }
    Ok(vals)
}

fn load_ln(
    file: &mut File,
    data_start: usize,
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    dim: usize,
) -> Result<LayerNormWeights, String> {
    let w = load_f32_1d(file, data_start, map, &format!("{prefix}.weight"), dim)?;
    let b = load_f32_1d(file, data_start, map, &format!("{prefix}.bias"), dim)?;
    Ok(LayerNormWeights { w, b })
}

fn load_i8_and_f16_scales(
    file: &mut File,
    data_start: usize,
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<u16>), String> {
    let q_name = format!("{prefix}.int8");
    let s_name = format!("{prefix}.scale");
    let eq = get_entry(map, &q_name)?;
    let es = get_entry(map, &s_name)?;
    if eq.dtype != "I8" || eq.shape != [rows, cols] {
        return Err(format!(
            "model_int8.safetensors: `{q_name}` deve ser I8 [{rows}, {cols}], veio {} {:?}",
            eq.dtype, eq.shape
        ));
    }
    if es.dtype != "F16" || es.shape != [rows] {
        return Err(format!(
            "model_int8.safetensors: `{s_name}` deve ser F16 [{rows}], veio {} {:?}",
            es.dtype, es.shape
        ));
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("{q_name}: overflow de dimensoes"))?;
    let q = vec_u8_to_i8(read_u8_tensor(file, data_start, eq, expected, &q_name)?);
    let sc = read_u16_tensor(file, data_start, es, rows, &s_name)?;
    if sc.iter().any(|&h| {
        let v = f16_to_f32(h);
        !v.is_finite() || v < 0.0
    }) {
        return Err(format!(
            "model_int8.safetensors: `{s_name}` tem escala invalida"
        ));
    }
    Ok((q, sc))
}

fn load_emb_i8(
    file: &mut File,
    data_start: usize,
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<i8>, Vec<f32>), String> {
    let (q, sc_f16) = load_i8_and_f16_scales(file, data_start, map, prefix, rows, cols)?;
    let scales: Vec<f32> = sc_f16.into_iter().map(f16_to_f32).collect();
    Ok((q, scales))
}

fn load_linear(
    file: &mut File,
    data_start: usize,
    map: &HashMap<String, TensorEntry>,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearQ8, String> {
    let (q, sc_f16) = load_i8_and_f16_scales(
        file,
        data_start,
        map,
        &format!("{prefix}.weight"),
        rows,
        cols,
    )?;
    let w = Q8Matrix::from_per_row_i8_packed(&q, &sc_f16, rows, cols);
    let b = load_f32_1d(file, data_start, map, &format!("{prefix}.bias"), rows)?;
    Ok(LinearQ8 { w, b })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::f32_to_f16;

    fn synth_ln(d: usize, seed: usize) -> LayerNormWeights {
        let w = (0..d)
            .map(|i| 0.85 + 0.004 * ((i + seed) % 37) as f32)
            .collect();
        let b = (0..d)
            .map(|i| -0.05 + 0.003 * ((i * 3 + seed) % 29) as f32)
            .collect();
        LayerNormWeights { w, b }
    }

    fn synth_linear(rows: usize, cols: usize, seed: usize) -> (LinearQ8, Vec<f32>) {
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| (((i.wrapping_mul(37 + seed) + seed * 13 + 5) % 255) as i32 - 127) as i8)
            .collect();
        let sc_f16: Vec<u16> = (0..rows)
            .map(|r| f32_to_f16(0.002 + ((r + seed) % 13) as f32 * 0.0003))
            .collect();
        let b: Vec<f32> = (0..rows)
            .map(|r| -0.04 + ((r * 7 + seed) % 19) as f32 * 0.005)
            .collect();
        let w_f32: Vec<f32> = (0..rows)
            .flat_map(|r| {
                let s = f16_to_f32(sc_f16[r]);
                q[r * cols..(r + 1) * cols]
                    .iter()
                    .map(move |&qv| f32::from(qv) * s)
            })
            .collect();
        let w = Q8Matrix::from_per_row_i8_packed(&q, &sc_f16, rows, cols);
        (LinearQ8 { w, b }, w_f32)
    }

    fn ln_f32(x: &[f32], ln: &LayerNormWeights, eps: f32) -> Vec<f32> {
        let d = ln.w.len();
        let mean = x.iter().sum::<f32>() / d as f32;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &v)| (v - mean) * inv * ln.w[i] + ln.b[i])
            .collect()
    }

    fn lin_f32(x: &[f32], w: &[f32], b: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..rows)
            .map(|r| {
                let mut acc = b[r];
                for c in 0..cols {
                    acc += x[c] * w[r * cols + c];
                }
                acc
            })
            .collect()
    }

    struct SynthRef {
        d_emb: usize,
        d_hid: usize,
        d_out: usize,
        eps: f32,
        emb_q: Vec<i8>,
        emb_scales: Vec<f32>,
        ln0: LayerNormWeights,
        d_up_w: Vec<f32>,
        d_up_b: Vec<f32>,
        d_dn_w: Vec<f32>,
        d_dn_b: Vec<f32>,
        res_lns: Vec<LayerNormWeights>,
        res_ws: Vec<(Vec<f32>, Vec<f32>)>,
        ln_out: LayerNormWeights,
        doc_w: Vec<f32>,
        doc_b: Vec<f32>,
        q1_w: Vec<f32>,
        q1_b: Vec<f32>,
        q_mid: Option<(LayerNormWeights, Vec<f32>, Vec<f32>)>,
        q2_w: Vec<f32>,
        q2_b: Vec<f32>,
    }

    impl SynthRef {
        fn forward_one(
            &self,
            ids: &[u32],
            pad_id: u32,
            route: DanRoute,
            out_dim: usize,
        ) -> Vec<f32> {
            let mut pooled = vec![0.0f32; self.d_emb];
            let mut count = 0usize;
            for &id in ids {
                if id == pad_id {
                    continue;
                }
                let r = id as usize;
                let s = self.emb_scales[r];
                for j in 0..self.d_emb {
                    pooled[j] += f32::from(self.emb_q[r * self.d_emb + j]) * s;
                }
                count += 1;
            }
            if count > 0 {
                let inv = 1.0 / count as f32;
                pooled.iter_mut().for_each(|v| *v *= inv);
            }

            let mut x = ln_f32(&pooled, &self.ln0, self.eps);
            x = lin_f32(&x, &self.d_up_w, &self.d_up_b, self.d_hid, self.d_emb);
            x.iter_mut().for_each(|v| *v = ops::gelu(*v));
            x = lin_f32(&x, &self.d_dn_w, &self.d_dn_b, self.d_out, self.d_hid);

            let n_res = self.res_lns.len();
            for i in 0..n_res {
                x = ln_f32(&x, &self.res_lns[i], self.eps);
                let mut h = lin_f32(
                    &x,
                    &self.res_ws[i].0,
                    &self.res_ws[i].1,
                    self.d_out,
                    self.d_out,
                );
                if i < n_res - 1 {
                    h.iter_mut().for_each(|v| *v = ops::gelu(*v));
                }
                for (xi, hi) in x.iter_mut().zip(&h) {
                    *xi += *hi;
                }
            }
            let x_trunk = ln_f32(&x, &self.ln_out, self.eps);

            let y = match route {
                DanRoute::Document => {
                    let h = lin_f32(&x_trunk, &self.doc_w, &self.doc_b, self.d_out, self.d_out);
                    h.iter()
                        .zip(&x_trunk)
                        .map(|(a, b)| a + b)
                        .collect::<Vec<_>>()
                }
                DanRoute::Query => {
                    let h1 = lin_f32(&x_trunk, &self.q1_w, &self.q1_b, self.d_out, self.d_out);
                    let mut xq: Vec<f32> = h1
                        .iter()
                        .zip(&x_trunk)
                        .map(|(&a, &b)| ops::gelu(a) + b)
                        .collect();
                    if let Some((ln_m, wm, bm)) = &self.q_mid {
                        xq = ln_f32(&xq, ln_m, self.eps);
                        let hm = lin_f32(&xq, wm, bm, self.d_out, self.d_out);
                        xq = hm
                            .iter()
                            .zip(&xq)
                            .map(|(&a, &b)| ops::gelu(a) + b)
                            .collect();
                    }
                    let h2 = lin_f32(&xq, &self.q2_w, &self.q2_b, self.d_out, self.d_out);
                    h2.iter().zip(&xq).map(|(a, b)| a + b).collect()
                }
            };
            let mut trunc = y[..out_dim].to_vec();
            l2_normalize(&mut trunc);
            trunc
        }
    }

    fn build_synth(n_res: usize, q_layers: usize, n_threads: usize) -> (StaticDanModel, SynthRef) {
        let tok_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sururu-ptbr-32k/tokenizer.json");
        let tokenizer = Tokenizer::from_file_kind(&tok_path, TokenizerKind::Static32k).unwrap();
        let vocab = tokenizer.vocab_real();
        let (d_emb, d_hid, d_out) = (64usize, 128usize, 64usize);
        let eps = 1e-5f32;
        let cfg = StaticDanConfig {
            format_version: 1,
            model_id: "test-dan".into(),
            arch: StaticDanConfig::ARCH.into(),
            vocab_size: vocab,
            d_emb,
            d_hid,
            d_out,
            n_res,
            q_layers,
            norm_eps: eps,
            pooling: "mean".into(),
            normalize: "l2".into(),
            pad_id: 1,
            tokenizer_id: "test-tok".into(),
            weights_format: "int8".into(),
            max_seq_len: 512,
            default_route: "document".into(),
            routes: vec!["document".into(), "query".into()],
            mrl_dims: vec![64, 48, 32, 16],
        };
        let mut emb_q: Vec<i8> = (0..vocab * d_emb)
            .map(|i| (((i.wrapping_mul(31) + 17) % 255) as i32 - 127) as i8)
            .collect();
        let mut emb_scales: Vec<f32> = (0..vocab)
            .map(|r| f16_to_f32(f32_to_f16(0.004 + (r % 17) as f32 * 0.0007)))
            .collect();
        // Zera a linha pad_id=1 como no modelo real
        emb_q[d_emb..2 * d_emb].fill(0);
        emb_scales[1] = 0.0;

        let ln0 = synth_ln(d_emb, 1);
        let (d_up, d_up_w) = synth_linear(d_hid, d_emb, 2);
        let (d_dn, d_dn_w) = synth_linear(d_out, d_hid, 3);
        let mut res_lns = Vec::with_capacity(n_res);
        let mut res_lins = Vec::with_capacity(n_res);
        let mut res_lns_ref = Vec::with_capacity(n_res);
        let mut res_ws_ref = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let l = synth_ln(d_out, 10 + i);
            res_lns_ref.push(LayerNormWeights {
                w: l.w.clone(),
                b: l.b.clone(),
            });
            res_lns.push(l);
            let (lin, wf) = synth_linear(d_out, d_out, 20 + i);
            res_ws_ref.push((wf, lin.b.clone()));
            res_lins.push(lin);
        }
        let ln_out = synth_ln(d_out, 30);
        let (doc_lin, doc_w) = synth_linear(d_out, d_out, 31);
        let (q_lin1, q1_w) = synth_linear(d_out, d_out, 32);
        let (q_mid, q_mid_ref) = if q_layers == 3 {
            let lm = synth_ln(d_out, 33);
            let (dm, wm) = synth_linear(d_out, d_out, 34);
            let rf = (
                LayerNormWeights {
                    w: lm.w.clone(),
                    b: lm.b.clone(),
                },
                wm,
                dm.b.clone(),
            );
            (Some((lm, dm)), Some(rf))
        } else {
            (None, None)
        };
        let (q_lin2, q2_w) = synth_linear(d_out, d_out, 35);

        let reference = SynthRef {
            d_emb,
            d_hid,
            d_out,
            eps,
            emb_q: emb_q.clone(),
            emb_scales: emb_scales.clone(),
            ln0: LayerNormWeights {
                w: ln0.w.clone(),
                b: ln0.b.clone(),
            },
            d_up_w,
            d_up_b: d_up.b.clone(),
            d_dn_w,
            d_dn_b: d_dn.b.clone(),
            res_lns: res_lns_ref,
            res_ws: res_ws_ref,
            ln_out: LayerNormWeights {
                w: ln_out.w.clone(),
                b: ln_out.b.clone(),
            },
            doc_w,
            doc_b: doc_lin.b.clone(),
            q1_w,
            q1_b: q_lin1.b.clone(),
            q_mid: q_mid_ref,
            q2_w,
            q2_b: q_lin2.b.clone(),
        };

        let pool = ThreadPool::new(n_threads);
        let tok_scratches = (0..pool.num_threads())
            .map(|_| Mutex::new(WorkerScratch::new()))
            .collect();
        let model = StaticDanModel {
            cfg,
            default_route: DanRoute::Document,
            tokenizer,
            emb_q,
            emb_scales,
            ln0,
            d_up,
            d_dn,
            res_lns,
            res_lins,
            ln_out,
            doc_lin,
            q_lin1,
            q_mid,
            q_lin2,
            pool,
            tok_scratches,
            ws: Mutex::new(DanWorkspace::default()),
        };
        (model, reference)
    }

    #[test]
    fn dan_route_parse_accepts_aliases_and_rejects_unknown() {
        assert_eq!(DanRoute::parse("document").unwrap(), DanRoute::Document);
        assert_eq!(DanRoute::parse("DOC").unwrap(), DanRoute::Document);
        assert_eq!(DanRoute::parse("query").unwrap(), DanRoute::Query);
        assert_eq!(DanRoute::parse("q").unwrap(), DanRoute::Query);
        assert!(DanRoute::parse("passage").is_err());
    }

    #[test]
    fn synthetic_static_dan_matches_f32_reference_across_routes_mrl_and_threads() {
        let long_doc =
            "O Tribunal Regional Federal decidiu manter a regra de correção monetária. ".repeat(12);
        let samples: Vec<String> = (0..12)
            .map(|i| match i % 4 {
                0 => String::new(),
                1 => "<|pad|>".into(),
                2 => format!("Qual a taxa Selic e a jurisprudência do TCU no processo {i}?"),
                _ => long_doc.clone(),
            })
            .collect();
        let refs: Vec<&str> = samples.iter().map(String::as_str).collect();

        for (n_res, q_layers) in [(4, 3), (2, 2)] {
            let (m1, f32_ref) = build_synth(n_res, q_layers, 1);
            let (m4, _) = build_synth(n_res, q_layers, 4);

            assert!(m1.embed(&refs, DanRoute::Document, Some(24), 512).is_err());

            for dim in [64usize, 48, 32, 16] {
                let (d1, td1) = m1.embed(&refs, DanRoute::Document, Some(dim), 512).unwrap();
                let (d4, td4) = m4.embed(&refs, DanRoute::Document, Some(dim), 512).unwrap();
                let (q1, tq1) = m1.embed(&refs, DanRoute::Query, Some(dim), 512).unwrap();
                let (q4, tq4) = m4.embed(&refs, DanRoute::Query, Some(dim), 512).unwrap();

                assert_eq!(td1, td4);
                assert_eq!(td1, tq1);
                assert_eq!(tq1, tq4);

                // Equivalencia 1t vs 4t
                for (a, b) in d1.iter().zip(&d4) {
                    assert!((a - b).abs() < 1e-5, "doc 1t!=4t: {a} vs {b}");
                }
                for (a, b) in q1.iter().zip(&q4) {
                    assert!((a - b).abs() < 1e-5, "query 1t!=4t: {a} vs {b}");
                }

                // Rotas document e query devem divergir
                let diff_doc_query = d1
                    .iter()
                    .zip(&q1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff_doc_query > 1e-2, "document == query em dim={dim}");

                // Paridade contra forward F32 ingenuo + norma L2 == 1.0
                for (idx, text) in refs.iter().enumerate() {
                    let ids = m1.tokenizer.encode_single(text, 512);
                    for (route, got_all) in [(DanRoute::Document, &d1), (DanRoute::Query, &q1)] {
                        let got = &got_all[idx * dim..(idx + 1) * dim];
                        let want = f32_ref.forward_one(&ids, 1, route, dim);
                        let norm = ops::dot_f32(got, got).sqrt();
                        assert!(
                            (norm - 1.0).abs() < 1e-5,
                            "norma L2 fora de 1.0: {norm} (route={route:?}, dim={dim})"
                        );
                        let cos = ops::dot_f32(got, &want);
                        assert!(
                            cos > 0.999,
                            "n_res={n_res} q_layers={q_layers} route={route:?} dim={dim} idx={idx} cos={cos}"
                        );
                    }
                }
            }
        }
    }
}
