//! Forward do `ATLANTICOEncoder` (espelho de `model/encoder.py`, caminho eval/varlen) com pesos `F32`,
//! `F16` e `Q8_0` empacotados, projecoes fundidas (`wqkv`, `wgu`), operadores fundidos
//! (`add_rms_norm_q8`, `geglu_q8`, `rope + transpose head-major`), pool com work-stealing e
//! `Workspace` pre-alocado (zero alocacao por chamada).

use std::path::Path;
use std::sync::Mutex;

use crate::config::{ModelConfig, ModelMode};
use crate::cpu::{CpuInfo, ThreadPool};
use crate::metal::{self, MetalEncoder};
use crate::ops::{self, ActQ8, Rope};
use crate::tokenizer::PackedBatch;
use crate::vulkan::{self, VulkanEncoder};
use crate::weights::{DType, WeightTensor, Weights};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cpu,
    Metal,
    Vulkan,
}

impl Device {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" | "mps" => Ok(Self::Metal),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            other => Err(format!(
                "device invalido `{other}` (use auto, cpu, metal ou vulkan)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pooling {
    MeanL2 { mrl_dim: Option<usize> },
    ClsRerank,
    TokenLevel,
}

/// Valida dimensao de truncamento MRL contra `hidden_size` e `cfg.mrl_dims`.
pub fn validate_mrl_dim(cfg: &ModelConfig, dim: usize) -> Result<usize, String> {
    if dim == 0 || dim > cfg.hidden_size {
        return Err(format!(
            "dimensao MRL invalida: {dim} (esperado 1..={})",
            cfg.hidden_size
        ));
    }
    if !cfg.mrl_dims.is_empty() && !cfg.mrl_dims.contains(&dim) {
        return Err(format!(
            "dimensao MRL {dim} nao suportada pelo modelo (suportadas: {:?})",
            cfg.mrl_dims
        ));
    }
    Ok(dim)
}

/// Scratchpads reutilizaveis de um forward: zero alocacao de heap por chamada enquanto `T <= cap_tokens`.
/// `big` e compartilhado entre `qkv (T, 3*H)` e `wgu (T, 2*FFN)` (nunca vivos ao mesmo tempo).
#[derive(Default)]
pub struct Workspace {
    cap_tokens: usize,
    emb: Vec<f32>,
    h: Vec<f32>,
    xn: Vec<f32>,
    q_hm: Vec<f32>,
    k_hm: Vec<f32>,
    v_hm: Vec<f32>,
    o: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    big: Vec<f32>,
    act_q8: ActQ8,
}

impl Workspace {
    pub fn new(cfg: &ModelConfig, max_tokens: usize, dtype: DType) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(max_tokens, cfg, dtype);
        ws
    }

    pub fn capacity_tokens(&self) -> usize {
        self.cap_tokens
    }

    /// Garante capacidade para `t` tokens sem realocar se `t <= cap_tokens`.
    pub fn ensure_capacity(&mut self, t: usize, cfg: &ModelConfig, dtype: DType) {
        if t <= self.cap_tokens {
            return;
        }
        let (e, hs, ffn) = (cfg.e_dim, cfg.hidden_size, cfg.ffn_size);
        let big_w = (2 * ffn).max(3 * hs);
        self.emb.resize(t * e, 0.0);
        self.h.resize(t * hs, 0.0);
        self.xn.resize(t * hs, 0.0);
        self.q_hm.resize(t * hs, 0.0);
        self.k_hm.resize(t * hs, 0.0);
        self.v_hm.resize(t * hs, 0.0);
        self.o.resize(t * hs, 0.0);
        self.proj.resize(t * hs, 0.0);
        self.gate.resize(t * ffn, 0.0);
        self.big.resize(t * big_w, 0.0);
        if dtype == DType::Q8_0 {
            self.act_q8.ensure(t, ffn.max(hs).max(e));
        }
        self.cap_tokens = t;
    }

    /// Ponteiro do buffer de saida `xn` (util para provar zero realocacao em testes).
    pub fn output_ptr(&self) -> *const f32 {
        self.xn.as_ptr()
    }
}

struct CpuBackend {
    w: Weights,
    pool: ThreadPool,
    rope_local: Rope,
    rope_global: Rope,
    default_ws: Mutex<Workspace>,
}

enum Backend {
    Cpu(Box<CpuBackend>),
    Metal(Box<MetalEncoder>),
    Vulkan(Box<VulkanEncoder>),
}

pub struct Encoder {
    pub cfg: ModelConfig,
    backend: Backend,
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12); // F.normalize(eps=1e-12)
    v.iter_mut().for_each(|x| *x /= norm);
}

impl Encoder {
    pub fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_dtype(dir, DType::F32)
    }

    pub fn load_with_dtype(dir: &Path, dtype: DType) -> Result<Self, String> {
        Self::load_with_options(dir, dtype, CpuInfo::detect().threads)
    }

    pub fn load_with_options(dir: &Path, dtype: DType, threads: usize) -> Result<Self, String> {
        Self::load_with_device(dir, dtype, threads, Device::Cpu)
    }

    pub fn load_with_device(
        dir: &Path,
        dtype: DType,
        threads: usize,
        device: Device,
    ) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let cfg = ModelConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let resolved = match device {
            Device::Auto => {
                if metal::is_available() {
                    Device::Metal
                } else if vulkan::is_available() {
                    Device::Vulkan
                } else {
                    Device::Cpu
                }
            }
            other => other,
        };
        match resolved {
            Device::Cpu => {
                let w = Weights::load_with_dtype(&dir.join("model.safetensors"), &cfg, dtype)?;
                let (hd, n) = (cfg.head_dim(), cfg.max_seq_len);
                let global_theta = if cfg.phase_long {
                    cfg.rope_base_global
                } else {
                    cfg.rope_base
                };
                Ok(Self {
                    backend: Backend::Cpu(Box::new(CpuBackend {
                        rope_local: Rope::new(n, hd, f64::from(cfg.rope_base)),
                        rope_global: Rope::new(n, hd, f64::from(global_theta)),
                        pool: ThreadPool::new(threads),
                        default_ws: Mutex::new(Workspace::default()),
                        w,
                    })),
                    cfg,
                })
            }
            Device::Metal => {
                if device == Device::Metal && dtype == DType::Q8_0 {
                    return Err("backend Metal opera em FP16 (use --dtype f16)".into());
                }
                let w = Weights::load_with_dtype(&dir.join("model.safetensors"), &cfg, DType::F16)?;
                let mtl = MetalEncoder::from_weights(cfg.clone(), &w)?;
                Ok(Self {
                    cfg,
                    backend: Backend::Metal(Box::new(mtl)),
                })
            }
            Device::Vulkan => {
                if device == Device::Vulkan && dtype == DType::Q8_0 {
                    return Err("backend Vulkan opera em FP16 (use --dtype f16)".into());
                }
                let w = Weights::load_with_dtype(&dir.join("model.safetensors"), &cfg, DType::F16)?;
                let vk = VulkanEncoder::from_weights(cfg.clone(), &w)?;
                Ok(Self {
                    cfg,
                    backend: Backend::Vulkan(Box::new(vk)),
                })
            }
            Device::Auto => unreachable!(),
        }
    }

    pub fn dtype(&self) -> DType {
        match &self.backend {
            Backend::Cpu(c) => c.w.dtype(),
            Backend::Metal(_) | Backend::Vulkan(_) => DType::F16,
        }
    }

    pub fn device(&self) -> Device {
        match &self.backend {
            Backend::Cpu(_) => Device::Cpu,
            Backend::Metal(_) => Device::Metal,
            Backend::Vulkan(_) => Device::Vulkan,
        }
    }

    pub fn device_name(&self) -> &str {
        match &self.backend {
            Backend::Cpu(_) => "cpu",
            Backend::Metal(m) => m.device_name(),
            Backend::Vulkan(v) => v.device_name(),
        }
    }

    pub fn weight_bytes(&self) -> usize {
        match &self.backend {
            Backend::Cpu(c) => c.w.memory_bytes(),
            Backend::Metal(m) => m.weight_bytes(),
            Backend::Vulkan(v) => v.weight_bytes(),
        }
    }

    pub fn num_threads(&self) -> usize {
        match &self.backend {
            Backend::Cpu(c) => c.pool.num_threads(),
            Backend::Metal(_) | Backend::Vulkan(_) => 1,
        }
    }

    pub fn new_workspace(&self, max_tokens: usize) -> Workspace {
        Workspace::new(&self.cfg, max_tokens, self.dtype())
    }

    fn check(&self, b: &PackedBatch) -> Result<(), String> {
        let (cu, t) = (&b.cu_seqlens, b.flat_ids.len());
        if cu.len() < 2 || cu[0] != 0 || cu[cu.len() - 1] as usize != t || b.pos.len() != t {
            return Err(
                "lote invalido: cu_seqlens deve cobrir flat_ids e pos ter o mesmo tamanho".into(),
            );
        }
        for (d, w) in cu.windows(2).enumerate() {
            let (s, e) = (w[0] as usize, w[1] as usize);
            if e <= s || e - s > self.cfg.max_seq_len {
                return Err(format!(
                    "documento {d}: tamanho {} fora de 1..={}",
                    e.saturating_sub(s),
                    self.cfg.max_seq_len
                ));
            }
            if b.pos[s..e]
                .iter()
                .enumerate()
                .any(|(i, &p)| p as usize != i)
            {
                return Err(format!("documento {d}: pos deve ser 0..len"));
            }
        }
        match b
            .flat_ids
            .iter()
            .find(|&&id| id as usize >= self.cfg.vocab_matrix)
        {
            Some(id) => Err(format!(
                "token id {id} fora da tabela ({})",
                self.cfg.vocab_matrix
            )),
            None => Ok(()),
        }
    }

    /// Executa o forward completo em CPU usando `ws` (zero alocacao se `T <= ws.capacity_tokens()`).
    pub fn forward_in_workspace<'w>(
        &self,
        b: &PackedBatch,
        ws: &'w mut Workspace,
    ) -> Result<&'w [f32], String> {
        self.check(b)?;
        let cpu = match &self.backend {
            Backend::Cpu(c) => c,
            Backend::Metal(_) | Backend::Vulkan(_) => {
                return Err(
                    "forward_in_workspace requer backend CPU (use hidden/embed/rerank)".into(),
                );
            }
        };
        let c = &self.cfg;
        let (t, hs, ffn, e) = (b.flat_ids.len(), c.hidden_size, c.ffn_size, c.e_dim);
        let is_q8 = cpu.w.dtype() == DType::Q8_0;
        ws.ensure_capacity(t, c, cpu.w.dtype());

        // Lookup fatorado `embed.weight` -> `ws.emb[0..t*e]`
        let emb = &mut ws.emb[..t * e];
        match cpu.w.tensor("embed.weight") {
            WeightTensor::F32(table) => {
                for (i, &id) in b.flat_ids.iter().enumerate() {
                    let row = id as usize;
                    emb[i * e..(i + 1) * e].copy_from_slice(&table[row * e..(row + 1) * e]);
                }
            }
            WeightTensor::F16(mat) => {
                for (i, &id) in b.flat_ids.iter().enumerate() {
                    mat.dequantize_row(id as usize, &mut emb[i * e..(i + 1) * e]);
                }
            }
            WeightTensor::Q8(mat) => {
                for (i, &id) in b.flat_ids.iter().enumerate() {
                    mat.dequantize_row(id as usize, &mut emb[i * e..(i + 1) * e]);
                }
            }
        }

        let h = &mut ws.h[..t * hs];
        let xn = &mut ws.xn[..t * hs];
        let q_hm = &mut ws.q_hm[..t * hs];
        let k_hm = &mut ws.k_hm[..t * hs];
        let v_hm = &mut ws.v_hm[..t * hs];
        let o = &mut ws.o[..t * hs];
        let proj = &mut ws.proj[..t * hs];
        let gate = &mut ws.gate[..t * ffn];
        let big = &mut ws.big;
        let act_q8 = &mut ws.act_q8;

        if is_q8 {
            ops::quantize_activations_q8(emb, e, act_q8, &cpu.pool);
        }
        ops::linear_weight(
            emb,
            is_q8.then_some(&*act_q8),
            cpu.w.tensor("in_proj.weight"),
            None,
            e,
            hs,
            h,
            &cpu.pool,
        );

        for i in 0..c.num_layers {
            let norm_attn = cpu.w.get(&format!("layers.{i}.norm_attn.weight"));
            let norm_ffn = cpu.w.get(&format!("layers.{i}.norm_ffn.weight"));
            let global = c.is_global_layer(i);

            // 1) Fundido: residual (camada i-1) + norm_attn + quantize_q8
            ops::add_rms_norm_q8(
                h,
                (i > 0).then_some(&*proj),
                norm_attn,
                c.norm_eps,
                xn,
                is_q8.then_some(&mut *act_q8),
                &cpu.pool,
            );

            // 2) GEMM fundida wqkv: (T, H) -> (T, 3*H)
            let qkv = &mut big[..t * 3 * hs];
            ops::linear_weight(
                xn,
                is_q8.then_some(&*act_q8),
                cpu.w.tensor(&format!("layers.{i}.attn.wqkv.weight")),
                None,
                hs,
                3 * hs,
                qkv,
                &cpu.pool,
            );

            // 3) Fundido: RoPE(Q, K) + transposicao para head-major contiguo (heads, T, hd)
            let rope = if global {
                &cpu.rope_global
            } else {
                &cpu.rope_local
            };
            rope.apply_qkv_to_head_major(qkv, &b.pos, c.num_heads, q_hm, k_hm, v_hm, &cpu.pool);

            // 4) Atencao streaming head-major 4x4 + exp vetorial -> `o (T, H)`
            let half_window = (!global).then_some(c.window / 2);
            ops::attention_streaming_hm(
                (q_hm, k_hm, v_hm),
                &b.cu_seqlens,
                c.num_heads,
                half_window,
                o,
                &cpu.pool,
            );

            // 5) Proj de saida da atencao (`wo`)
            if is_q8 {
                ops::quantize_activations_q8(o, hs, act_q8, &cpu.pool);
            }
            ops::linear_weight(
                o,
                is_q8.then_some(&*act_q8),
                cpu.w.tensor(&format!("layers.{i}.attn.wo.weight")),
                None,
                hs,
                hs,
                proj,
                &cpu.pool,
            );

            // 6) Fundido: residual (h += proj) + norm_ffn + quantize_q8
            ops::add_rms_norm_q8(
                h,
                Some(proj),
                norm_ffn,
                c.norm_eps,
                xn,
                is_q8.then_some(&mut *act_q8),
                &cpu.pool,
            );

            // 7) GEMM fundida wgu: (T, H) -> (T, 2*FFN)
            let wgu_out = &mut big[..t * 2 * ffn];
            ops::linear_weight(
                xn,
                is_q8.then_some(&*act_q8),
                cpu.w.tensor(&format!("layers.{i}.ffn.wgu.weight")),
                None,
                hs,
                2 * ffn,
                wgu_out,
                &cpu.pool,
            );

            // 8) Fundido: GeGLU vetorial (gelu_f32x4 * up) + quantize_q8
            ops::geglu_q8(wgu_out, ffn, gate, is_q8.then_some(&mut *act_q8), &cpu.pool);

            // 9) FFN down: (T, FFN) -> (T, H) (residual somado na proxima iteracao ou no final_norm)
            ops::linear_weight(
                gate,
                is_q8.then_some(&*act_q8),
                cpu.w.tensor(&format!("layers.{i}.ffn.down.weight")),
                None,
                ffn,
                hs,
                proj,
                &cpu.pool,
            );
        }

        // Residual da ultima camada + final_norm fundidos
        ops::add_rms_norm_q8(
            h,
            (c.num_layers > 0).then_some(&*proj),
            cpu.w.get("final_norm.weight"),
            c.norm_eps,
            xn,
            None,
            &cpu.pool,
        );
        Ok(&ws.xn[..t * hs])
    }

    pub fn hidden(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
        self.check(b)?;
        match &self.backend {
            Backend::Cpu(cpu) => {
                let mut ws = cpu.default_ws.lock().unwrap();
                let out = self.forward_in_workspace(b, &mut ws)?;
                Ok(out.to_vec())
            }
            Backend::Metal(m) => m.hidden(b),
            Backend::Vulkan(v) => v.hidden(b),
        }
    }

    pub fn pool_mean_l2(
        &self,
        h: &[f32],
        b: &PackedBatch,
        mrl_dim: Option<usize>,
    ) -> Result<Vec<f32>, String> {
        let hs = self.cfg.hidden_size;
        if h.len() != b.flat_ids.len() * hs {
            return Err("hidden com tamanho incompativel com PackedBatch".into());
        }
        let d = mrl_dim
            .map(|d| validate_mrl_dim(&self.cfg, d))
            .transpose()?
            .unwrap_or(hs);
        let mut out = Vec::with_capacity(b.num_sequences() * d);
        let mut mean = vec![0f32; hs];
        for w in b.cu_seqlens.windows(2) {
            let (s, e) = (w[0] as usize, w[1] as usize);
            let (s, e) = if e - s > 2 { (s + 1, e - 1) } else { (s, e) };
            mean.fill(0.0);
            for row in h[s * hs..e * hs].chunks_exact(hs) {
                mean.iter_mut().zip(row).for_each(|(m, x)| *m += x);
            }
            let inv = 1.0 / (e - s) as f32;
            mean.iter_mut().for_each(|m| *m *= inv);
            l2_normalize(&mut mean);
            if d < hs {
                l2_normalize(&mut mean[..d]);
            }
            out.extend_from_slice(&mean[..d]);
        }
        Ok(out)
    }

    pub fn embed(&self, b: &PackedBatch, mrl_dim: Option<usize>) -> Result<Vec<f32>, String> {
        self.check(b)?;
        if let Some(d) = mrl_dim {
            validate_mrl_dim(&self.cfg, d)?;
        }
        match &self.backend {
            Backend::Cpu(cpu) => {
                let mut ws = cpu.default_ws.lock().unwrap();
                let h = self.forward_in_workspace(b, &mut ws)?;
                self.pool_mean_l2(h, b, mrl_dim)
            }
            Backend::Metal(m) => m.embed(b, mrl_dim),
            Backend::Vulkan(v) => v.embed(b, mrl_dim),
        }
    }

    pub fn embed_with_workspace(
        &self,
        b: &PackedBatch,
        mrl_dim: Option<usize>,
        ws: &mut Workspace,
    ) -> Result<Vec<f32>, String> {
        if let Some(d) = mrl_dim {
            validate_mrl_dim(&self.cfg, d)?;
        }
        let h = self.forward_in_workspace(b, ws)?;
        self.pool_mean_l2(h, b, mrl_dim)
    }

    pub fn rerank(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
        self.check(b)?;
        match &self.backend {
            Backend::Cpu(cpu) => {
                let mut ws = cpu.default_ws.lock().unwrap();
                self.rerank_with_workspace(b, &mut ws)
            }
            Backend::Metal(m) => m.rerank(b),
            Backend::Vulkan(v) => v.rerank(b),
        }
    }

    pub fn rerank_with_workspace(
        &self,
        b: &PackedBatch,
        ws: &mut Workspace,
    ) -> Result<Vec<f32>, String> {
        if self.cfg.mode != ModelMode::Reranker {
            return Err("modelo sem rerank_head (exporte com --mode reranker)".into());
        }
        let cpu = match &self.backend {
            Backend::Cpu(c) => c,
            Backend::Metal(_) | Backend::Vulkan(_) => {
                return Err("rerank_with_workspace requer backend CPU (use rerank)".into());
            }
        };
        let hs = self.cfg.hidden_size;
        let h = self.forward_in_workspace(b, ws)?;
        let (wt, bias) = (
            cpu.w.get("rerank_head.weight"),
            cpu.w.get("rerank_head.bias")[0],
        );
        Ok(b.cu_seqlens[..b.num_sequences()]
            .iter()
            .map(|&s| ops::dot_f32(&h[s as usize * hs..(s as usize + 1) * hs], wt) + bias)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_mrl_dims_for_biencoder() {
        let cfg = ModelConfig::small(ModelMode::BiEncoder);
        assert_eq!(validate_mrl_dim(&cfg, 512), Ok(512));
        assert_eq!(validate_mrl_dim(&cfg, 256), Ok(256));
        assert_eq!(validate_mrl_dim(&cfg, 128), Ok(128));
        assert!(validate_mrl_dim(&cfg, 0).is_err());
        assert!(validate_mrl_dim(&cfg, 64).is_err());
        assert!(validate_mrl_dim(&cfg, 1024).is_err());
    }

    #[test]
    fn l2_normalize_unit_norm_and_zero_safe() {
        let mut v = [3.0, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        let mut z = [0.0, 0.0];
        l2_normalize(&mut z);
        assert_eq!(z, [0.0, 0.0]);
    }

    #[test]
    fn workspace_reuses_buffers_without_reallocation() {
        let cfg = ModelConfig::small(ModelMode::BiEncoder);
        let mut ws = Workspace::new(&cfg, 64, DType::Q8_0);
        let ptr0 = ws.output_ptr();
        let cap0 = ws.capacity_tokens();
        ws.ensure_capacity(32, &cfg, DType::Q8_0);
        ws.ensure_capacity(64, &cfg, DType::Q8_0);
        assert_eq!(ws.output_ptr(), ptr0);
        assert_eq!(ws.capacity_tokens(), cap0);
    }
}
