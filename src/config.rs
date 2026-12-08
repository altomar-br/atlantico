//! Arquitetura e presets oficiais do atlantico-encoder (espelho exato de model/encoder.py).

use crate::json::{self, Value};
#[cfg(not(target_arch = "wasm32"))]
use crate::weights::expected_tensor_specs;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelMode {
    Backbone,
    BiEncoder,
    Reranker,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub vocab_matrix: usize,
    pub vocab_real: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_size: usize,
    pub e_dim: usize,
    pub rope_base: f32,
    pub rope_base_global: f32,
    pub window: usize,
    pub global_every: usize,
    pub global_offset: usize,
    pub max_seq_len: usize,
    pub phase_long: bool,
    pub norm_eps: f32,
    pub mode: ModelMode,
    pub mrl_dims: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ModelConfig {
    /// Preset `small` (16L x 512, E=128): 60.916.224 parametros de backbone (+513 se reranker).
    pub fn small(mode: ModelMode) -> Self {
        let mrl_dims = if mode == ModelMode::BiEncoder {
            vec![512, 256, 128]
        } else {
            Vec::new()
        };
        Self {
            vocab_matrix: 49_280,
            vocab_real: 49_155,
            hidden_size: 512,
            num_layers: 16,
            num_heads: 8,
            ffn_size: 1_536,
            e_dim: 128,
            rope_base: 10_000.0,
            rope_base_global: 160_000.0,
            window: 128,
            global_every: 3,
            global_offset: 2,
            max_seq_len: 8_192,
            phase_long: true,
            norm_eps: 1e-6,
            mode,
            mrl_dims,
        }
    }

    /// Preset `large` (16L x 768, E=256): 126.083.840 parametros de backbone (+769 se reranker).
    pub fn large(mode: ModelMode) -> Self {
        let mrl_dims = if mode == ModelMode::BiEncoder {
            vec![768, 512, 256]
        } else {
            Vec::new()
        };
        Self {
            vocab_matrix: 49_280,
            vocab_real: 49_155,
            hidden_size: 768,
            num_layers: 16,
            num_heads: 12,
            ffn_size: 2_048,
            e_dim: 256,
            rope_base: 10_000.0,
            rope_base_global: 160_000.0,
            window: 128,
            global_every: 3,
            global_offset: 2,
            max_seq_len: 8_192,
            phase_long: true,
            norm_eps: 1e-6,
            mode,
            mrl_dims,
        }
    }

    /// Le o `config.json` exportado por `exportador do encoder` e valida a coerencia interna
    /// (dimensoes, contagem de parametros e de tensores contra o manifesto).
    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let get = |k: &str| {
            root.get(k)
                .ok_or_else(|| format!("config.json: campo `{k}` ausente"))
        };
        let uint = |k: &str| -> Result<usize, String> {
            get(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: `{k}` deve ser inteiro"))
        };
        let float = |k: &str| match get(k)? {
            Value::Num(n) => Ok(*n as f32),
            _ => Err(format!("config.json: `{k}` deve ser numero")),
        };
        let text = |k: &str| {
            get(k)?
                .as_str()
                .ok_or_else(|| format!("config.json: `{k}` deve ser texto"))
        };
        if uint("format_version")? != 1 || text("arch")? != "atlantico-encoder-v1" {
            return Err(
                "config.json: formato nao suportado (esperado atlantico-encoder-v1, versao 1)"
                    .into(),
            );
        }
        let mode = match text("mode")? {
            "backbone" => ModelMode::Backbone,
            "biencoder" => ModelMode::BiEncoder,
            "reranker" => ModelMode::Reranker,
            m => return Err(format!("config.json: mode invalido `{m}`")),
        };
        if get("has_rerank_head")? != &Value::Bool(mode == ModelMode::Reranker) {
            return Err("config.json: has_rerank_head incoerente com mode".into());
        }
        let mrl_dims = get("mrl_dims")?
            .as_array()
            .ok_or("config.json: `mrl_dims` deve ser lista")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|d| d as usize)
                    .ok_or("config.json: mrl_dims invalido")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cfg = Self {
            vocab_matrix: uint("vocab_matrix")?,
            vocab_real: uint("vocab_real")?,
            hidden_size: uint("hidden_size")?,
            num_layers: uint("num_layers")?,
            num_heads: uint("num_heads")?,
            ffn_size: uint("ffn_size")?,
            e_dim: uint("e_dim")?,
            rope_base: float("rope_base")?,
            rope_base_global: float("rope_base_global")?,
            window: uint("window")?,
            global_every: uint("global_every")?,
            global_offset: uint("global_offset")?,
            max_seq_len: uint("max_seq_len")?,
            phase_long: get("phase_long")? == &Value::Bool(true),
            norm_eps: float("norm_eps")?,
            mode,
            mrl_dims,
        };
        cfg.validate()?;
        for (key, want) in [
            ("param_count_backbone", cfg.backbone_param_count()),
            ("param_count_total", cfg.total_param_count()),
            ("tensor_count", expected_tensor_specs(&cfg).len()),
        ] {
            if uint(key)? != want {
                return Err(format!(
                    "config.json: `{key}` = {} diverge do esperado {want}",
                    uint(key)?
                ));
            }
        }
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        let ok = self.num_heads > 0
            && self.hidden_size.is_multiple_of(self.num_heads)
            && self.head_dim().is_multiple_of(2)
            && self.global_every > 0
            && self.window.is_multiple_of(2)
            && self.vocab_real <= self.vocab_matrix
            && self
                .mrl_dims
                .iter()
                .all(|&d| (1..=self.hidden_size).contains(&d))
            && [
                self.hidden_size,
                self.num_layers,
                self.ffn_size,
                self.e_dim,
                self.max_seq_len,
            ]
            .iter()
            .all(|&v| v > 0);
        if ok {
            Ok(())
        } else {
            Err("config.json: dimensoes incoerentes".into())
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Atencao alternada 1:3: global em i % 3 == 2 ({2, 5, 8, 11, 14} em 16 camadas).
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        layer_idx % self.global_every == self.global_offset
    }

    /// Contagem exata de parametros do backbone release (sem cabeças MLM de treino).
    pub fn backbone_param_count(&self) -> usize {
        let emb = self.vocab_matrix * self.e_dim + self.hidden_size * self.e_dim;
        let per_layer = 2 * self.hidden_size
            + 4 * self.hidden_size * self.hidden_size
            + 3 * self.hidden_size * self.ffn_size;
        emb + self.num_layers * per_layer + self.hidden_size
    }

    /// Contagem total incluindo `rerank_head` (Linear(H, 1) com bias) quando em modo Reranker.
    pub fn total_param_count(&self) -> usize {
        let rr = if self.mode == ModelMode::Reranker {
            self.hidden_size + 1
        } else {
            0
        };
        self.backbone_param_count() + rr
    }
}

/// Configuração do modo `static-embedding-v1` (Pititinga-1).
/// Separada do `config.json` do HF, que descreve o `SentenceTransformer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticConfig {
    pub format_version: u32,
    pub model_id: String,
    pub arch: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub pooling: String,
    pub normalize: String,
    pub pad_id: usize,
    pub tokenizer_id: String,
    pub weights_format: String,
    pub max_seq_len: usize,
}

impl StaticConfig {
    pub const ARCH: &'static str = "static-embedding-v1";
    pub const FORMAT_VERSION: u32 = 1;

    /// Le e valida o `atlantico.json`. Rejeita campo desconhecido, chave duplicada
    /// e qualquer combinacao que o loader static nao consiga executar.
    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let obj = root
            .as_object()
            .ok_or("atlantico.json: raiz deve ser objeto")?;
        let mut seen = std::collections::HashSet::new();
        for (k, _) in obj {
            if !seen.insert(k.as_str()) {
                return Err(format!("atlantico.json: chave duplicada `{k}`"));
            }
            if !matches!(
                k.as_str(),
                "format_version"
                    | "model_id"
                    | "arch"
                    | "vocab_size"
                    | "dim"
                    | "pooling"
                    | "normalize"
                    | "pad_id"
                    | "tokenizer_id"
                    | "weights_format"
                    | "max_seq_len"
            ) {
                return Err(format!("atlantico.json: campo desconhecido `{k}`"));
            }
        }
        let get = |k: &str| {
            root.get(k)
                .ok_or_else(|| format!("atlantico.json: campo `{k}` ausente"))
        };
        let uint = |k: &str| -> Result<usize, String> {
            get(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser inteiro >= 0"))
        };
        let text = |k: &str| -> Result<String, String> {
            get(k)?
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser texto"))
        };
        let format_version = u32::try_from(uint("format_version")?)
            .map_err(|_| "atlantico.json: `format_version` fora de u32")?;
        let cfg = Self {
            format_version,
            model_id: text("model_id")?,
            arch: text("arch")?,
            vocab_size: uint("vocab_size")?,
            dim: uint("dim")?,
            pooling: text("pooling")?,
            normalize: text("normalize")?,
            pad_id: uint("pad_id")?,
            tokenizer_id: text("tokenizer_id")?,
            weights_format: text("weights_format")?,
            max_seq_len: uint("max_seq_len")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != Self::FORMAT_VERSION {
            return Err(format!(
                "atlantico.json: format_version {} nao suportado (esperado {})",
                self.format_version,
                Self::FORMAT_VERSION
            ));
        }
        if self.arch != Self::ARCH {
            return Err(format!(
                "atlantico.json: arch `{}` nao suportado (esperado `{}`)",
                self.arch,
                Self::ARCH
            ));
        }
        if self.model_id.trim().is_empty() {
            return Err("atlantico.json: model_id vazio".into());
        }
        if self.tokenizer_id.trim().is_empty() {
            return Err("atlantico.json: tokenizer_id vazio".into());
        }
        if self.vocab_size == 0 {
            return Err("atlantico.json: vocab_size deve ser > 0".into());
        }
        if self.dim == 0 {
            return Err("atlantico.json: dim deve ser > 0".into());
        }
        if self.pad_id >= self.vocab_size {
            return Err(format!(
                "atlantico.json: pad_id {} fora do vocabulario {}",
                self.pad_id, self.vocab_size
            ));
        }
        if self.max_seq_len == 0 {
            return Err("atlantico.json: max_seq_len deve ser > 0".into());
        }
        if self.pooling != "mean" {
            return Err(format!(
                "atlantico.json: pooling `{}` nao suportado (use `mean`)",
                self.pooling
            ));
        }
        if self.normalize != "l2" {
            return Err(format!(
                "atlantico.json: normalize `{}` nao suportado (use `l2`)",
                self.normalize
            ));
        }
        if !matches!(
            self.weights_format.as_str(),
            "f32" | "int8" | "int4" | "int2"
        ) {
            return Err(format!(
                "atlantico.json: weights_format `{}` nao suportado (use `f32`, `int8`, `int4` ou `int2`)",
                self.weights_format
            ));
        }
        Ok(())
    }
}

/// Contrato do `atlantico.json` para modelos `static-dan-v1` (Sardinha-1: Static-DAN assimetrico).
#[derive(Debug, Clone, PartialEq)]
pub struct StaticDanConfig {
    pub format_version: u32,
    pub model_id: String,
    pub arch: String,
    pub vocab_size: usize,
    pub d_emb: usize,
    pub d_hid: usize,
    pub d_out: usize,
    pub n_res: usize,
    pub q_layers: usize,
    pub norm_eps: f32,
    pub pooling: String,
    pub normalize: String,
    pub pad_id: usize,
    pub tokenizer_id: String,
    pub weights_format: String,
    pub max_seq_len: usize,
    pub default_route: String,
    pub routes: Vec<String>,
    pub mrl_dims: Vec<usize>,
}

impl StaticDanConfig {
    pub const FORMAT_VERSION: u32 = 1;
    pub const ARCH: &'static str = "static-dan-v1";

    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let obj = root
            .as_object()
            .ok_or("atlantico.json: raiz deve ser objeto")?;
        let mut seen = std::collections::HashSet::new();
        for (k, _) in obj {
            if !seen.insert(k.as_str()) {
                return Err(format!("atlantico.json: chave duplicada `{k}`"));
            }
            if !matches!(
                k.as_str(),
                "format_version"
                    | "model_id"
                    | "arch"
                    | "vocab_size"
                    | "d_emb"
                    | "d_hid"
                    | "d_out"
                    | "n_res"
                    | "q_layers"
                    | "norm_eps"
                    | "pooling"
                    | "normalize"
                    | "pad_id"
                    | "tokenizer_id"
                    | "weights_format"
                    | "max_seq_len"
                    | "default_route"
                    | "routes"
                    | "mrl_dims"
            ) {
                return Err(format!("atlantico.json: campo desconhecido `{k}`"));
            }
        }
        let get = |k: &str| {
            root.get(k)
                .ok_or_else(|| format!("atlantico.json: campo `{k}` ausente"))
        };
        let uint = |k: &str| -> Result<usize, String> {
            get(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser inteiro >= 0"))
        };
        let float = |k: &str| match get(k)? {
            Value::Num(n) => Ok(*n as f32),
            _ => Err(format!("atlantico.json: `{k}` deve ser numero")),
        };
        let text = |k: &str| -> Result<String, String> {
            get(k)?
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser texto"))
        };
        let routes: Vec<String> = get("routes")?
            .as_array()
            .ok_or("atlantico.json: `routes` deve ser lista")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "atlantico.json: item de `routes` deve ser texto".to_string())
            })
            .collect::<Result<_, _>>()?;
        let mrl_dims: Vec<usize> = get("mrl_dims")?
            .as_array()
            .ok_or("atlantico.json: `mrl_dims` deve ser lista")?
            .iter()
            .map(|v| {
                v.as_u64().map(|x| x as usize).ok_or_else(|| {
                    "atlantico.json: item de `mrl_dims` deve ser inteiro".to_string()
                })
            })
            .collect::<Result<_, _>>()?;
        let format_version = u32::try_from(uint("format_version")?)
            .map_err(|_| "atlantico.json: `format_version` fora de u32")?;
        let cfg = Self {
            format_version,
            model_id: text("model_id")?,
            arch: text("arch")?,
            vocab_size: uint("vocab_size")?,
            d_emb: uint("d_emb")?,
            d_hid: uint("d_hid")?,
            d_out: uint("d_out")?,
            n_res: uint("n_res")?,
            q_layers: uint("q_layers")?,
            norm_eps: float("norm_eps")?,
            pooling: text("pooling")?,
            normalize: text("normalize")?,
            pad_id: uint("pad_id")?,
            tokenizer_id: text("tokenizer_id")?,
            weights_format: text("weights_format")?,
            max_seq_len: uint("max_seq_len")?,
            default_route: text("default_route")?,
            routes,
            mrl_dims,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != Self::FORMAT_VERSION {
            return Err(format!(
                "atlantico.json: format_version {} nao suportado (esperado {})",
                self.format_version,
                Self::FORMAT_VERSION
            ));
        }
        if self.arch != Self::ARCH {
            return Err(format!(
                "atlantico.json: arch `{}` nao suportado (esperado `{}`)",
                self.arch,
                Self::ARCH
            ));
        }
        if self.model_id.trim().is_empty() || self.tokenizer_id.trim().is_empty() {
            return Err("atlantico.json: model_id e tokenizer_id obrigatorios".into());
        }
        if self.vocab_size == 0 || self.d_emb == 0 || self.d_hid == 0 || self.d_out == 0 {
            return Err("atlantico.json: dimensoes devem ser > 0".into());
        }
        if !self.d_emb.is_multiple_of(32)
            || !self.d_hid.is_multiple_of(32)
            || !self.d_out.is_multiple_of(32)
        {
            return Err("atlantico.json: d_emb, d_hid e d_out devem ser multiplos de 32".into());
        }
        if self.n_res == 0 {
            return Err("atlantico.json: n_res deve ser >= 1".into());
        }
        if !matches!(self.q_layers, 2 | 3) {
            return Err(format!(
                "atlantico.json: q_layers {} invalido (use 2 ou 3)",
                self.q_layers
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err("atlantico.json: norm_eps deve ser finito e > 0".into());
        }
        if self.pad_id >= self.vocab_size {
            return Err(format!(
                "atlantico.json: pad_id {} fora do vocabulario {}",
                self.pad_id, self.vocab_size
            ));
        }
        if self.max_seq_len == 0 {
            return Err("atlantico.json: max_seq_len deve ser > 0".into());
        }
        if self.pooling != "mean" || self.normalize != "l2" {
            return Err(
                "atlantico.json: static-dan-v1 requer pooling=`mean` e normalize=`l2`".into(),
            );
        }
        if self.weights_format != "int8" {
            return Err(format!(
                "atlantico.json: weights_format `{}` nao suportado em static-dan-v1 (use `int8`)",
                self.weights_format
            ));
        }
        if self.routes.is_empty()
            || !self
                .routes
                .iter()
                .all(|r| matches!(r.as_str(), "document" | "query"))
            || !self.routes.contains(&self.default_route)
        {
            return Err(
                "atlantico.json: routes/default_route invalidos (use `document` e `query`)".into(),
            );
        }
        if self.mrl_dims.is_empty()
            || self.mrl_dims.iter().any(|&d| d == 0 || d > self.d_out)
            || !self.mrl_dims.contains(&self.d_out)
        {
            return Err(format!(
                "atlantico.json: mrl_dims invalidos para d_out={}",
                self.d_out
            ));
        }
        Ok(())
    }

    pub fn validate_mrl_dim(&self, dim: usize) -> Result<usize, String> {
        if self.mrl_dims.contains(&dim) {
            Ok(dim)
        } else {
            Err(format!(
                "dimensao MRL {dim} invalida para {} (aceitas: {:?})",
                self.model_id, self.mrl_dims
            ))
        }
    }
}

/// Contrato do `atlantico.json` para modelos `static-sparse-v1` (recuperacao esparsa estatica CSR).
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSparseConfig {
    pub format_version: u32,
    pub model_id: String,
    pub arch: String,
    pub vocab_size: usize,
    pub pad_id: usize,
    pub tokenizer_id: String,
    pub max_seq_len: usize,
    pub lowercase: bool,
    pub pool_exponent: f32,
    pub k1: f32,
    pub norm_coefficient: f32,
    pub length_exponent: f32,
    pub min_similarity: f32,
    pub n_neighbours: usize,
    pub min_diag_expand: f32,
    pub norm_scale: f32,
}

impl StaticSparseConfig {
    pub const FORMAT_VERSION: u32 = 1;
    pub const ARCH: &'static str = "static-sparse-v1";

    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let obj = root
            .as_object()
            .ok_or("atlantico.json: raiz deve ser objeto")?;
        let mut seen = std::collections::HashSet::new();
        for (k, _) in obj {
            if !seen.insert(k.as_str()) {
                return Err(format!("atlantico.json: chave duplicada `{k}`"));
            }
            if !matches!(
                k.as_str(),
                "format_version"
                    | "model_id"
                    | "arch"
                    | "vocab_size"
                    | "pad_id"
                    | "tokenizer_id"
                    | "max_seq_len"
                    | "lowercase"
                    | "pool_exponent"
                    | "k1"
                    | "norm_coefficient"
                    | "length_exponent"
                    | "min_similarity"
                    | "n_neighbours"
                    | "min_diag_expand"
                    | "norm_scale"
            ) {
                return Err(format!("atlantico.json: campo desconhecido `{k}`"));
            }
        }
        let get = |k: &str| {
            root.get(k)
                .ok_or_else(|| format!("atlantico.json: campo `{k}` ausente"))
        };
        let uint = |k: &str| -> Result<usize, String> {
            get(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser inteiro >= 0"))
        };
        let float = |k: &str| -> Result<f32, String> {
            match get(k)? {
                Value::Num(n) => Ok(*n as f32),
                _ => Err(format!("atlantico.json: `{k}` deve ser numero")),
            }
        };
        let flag = |k: &str| -> Result<bool, String> {
            match get(k)? {
                Value::Bool(b) => Ok(*b),
                _ => Err(format!("atlantico.json: `{k}` deve ser booleano")),
            }
        };
        let text = |k: &str| -> Result<String, String> {
            get(k)?
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("atlantico.json: `{k}` deve ser texto"))
        };
        let format_version = u32::try_from(uint("format_version")?)
            .map_err(|_| "atlantico.json: `format_version` fora de u32")?;
        let cfg = Self {
            format_version,
            model_id: text("model_id")?,
            arch: text("arch")?,
            vocab_size: uint("vocab_size")?,
            pad_id: uint("pad_id")?,
            tokenizer_id: text("tokenizer_id")?,
            max_seq_len: uint("max_seq_len")?,
            lowercase: flag("lowercase")?,
            pool_exponent: float("pool_exponent")?,
            k1: float("k1")?,
            norm_coefficient: float("norm_coefficient")?,
            length_exponent: float("length_exponent")?,
            min_similarity: float("min_similarity")?,
            n_neighbours: uint("n_neighbours")?,
            min_diag_expand: float("min_diag_expand")?,
            norm_scale: float("norm_scale")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format_version != Self::FORMAT_VERSION {
            return Err(format!(
                "atlantico.json: format_version {} nao suportado (esperado {})",
                self.format_version,
                Self::FORMAT_VERSION
            ));
        }
        if self.arch != Self::ARCH {
            return Err(format!(
                "atlantico.json: arch `{}` nao suportado (esperado `{}`)",
                self.arch,
                Self::ARCH
            ));
        }
        if self.model_id.trim().is_empty() {
            return Err("atlantico.json: model_id vazio".into());
        }
        if self.tokenizer_id.trim().is_empty() {
            return Err("atlantico.json: tokenizer_id vazio".into());
        }
        if self.vocab_size == 0 {
            return Err("atlantico.json: vocab_size deve ser > 0".into());
        }
        if self.pad_id >= self.vocab_size {
            return Err(format!(
                "atlantico.json: pad_id {} fora do vocabulario {}",
                self.pad_id, self.vocab_size
            ));
        }
        if self.max_seq_len == 0 {
            return Err("atlantico.json: max_seq_len deve ser > 0".into());
        }
        if !self.pool_exponent.is_finite() || self.pool_exponent <= 0.0 {
            return Err("atlantico.json: pool_exponent deve ser finito e > 0".into());
        }
        if !self.k1.is_finite() || self.k1 <= 0.0 {
            return Err("atlantico.json: k1 deve ser finito e > 0".into());
        }
        if !self.norm_coefficient.is_finite() {
            return Err("atlantico.json: norm_coefficient deve ser finito".into());
        }
        if !self.length_exponent.is_finite() {
            return Err("atlantico.json: length_exponent deve ser finito".into());
        }
        if !self.min_similarity.is_finite() {
            return Err("atlantico.json: min_similarity deve ser finito".into());
        }
        if !self.min_diag_expand.is_finite() || self.min_diag_expand < 0.0 {
            return Err("atlantico.json: min_diag_expand deve ser finito e >= 0".into());
        }
        if !self.norm_scale.is_finite() || self.norm_scale <= 0.0 {
            return Err("atlantico.json: norm_scale deve ser finito e > 0".into());
        }
        Ok(())
    }
}

/// Despacho unificado de `atlantico.json` para modelos da familia static.
#[derive(Debug, Clone, PartialEq)]
pub enum AtlanticoConfig {
    Static(StaticConfig),
    StaticDan(StaticDanConfig),
    StaticSparse(StaticSparseConfig),
}

impl AtlanticoConfig {
    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let arch = root
            .get("arch")
            .and_then(Value::as_str)
            .ok_or("atlantico.json: campo `arch` ausente ou invalido")?;
        match arch {
            StaticConfig::ARCH => Ok(Self::Static(StaticConfig::from_json(src)?)),
            StaticDanConfig::ARCH => Ok(Self::StaticDan(StaticDanConfig::from_json(src)?)),
            StaticSparseConfig::ARCH => Ok(Self::StaticSparse(StaticSparseConfig::from_json(src)?)),
            other => Err(format!("atlantico.json: arch `{other}` nao suportado")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_param_counts_match_python() {
        let s_bb = ModelConfig::small(ModelMode::Backbone);
        assert_eq!(s_bb.backbone_param_count(), 60_916_224);
        assert_eq!(s_bb.total_param_count(), 60_916_224);
        assert_eq!(s_bb.head_dim(), 64);

        let s_rr = ModelConfig::small(ModelMode::Reranker);
        assert_eq!(s_rr.total_param_count(), 60_916_224 + 513);

        let l_bb = ModelConfig::large(ModelMode::Backbone);
        assert_eq!(l_bb.backbone_param_count(), 126_083_840);
        assert_eq!(l_bb.total_param_count(), 126_083_840);
        assert_eq!(l_bb.head_dim(), 64);

        let l_rr = ModelConfig::large(ModelMode::Reranker);
        assert_eq!(l_rr.total_param_count(), 126_083_840 + 769);
    }

    #[test]
    fn from_json_roundtrips_exported_config() {
        let src = r#"{"format_version":1,"arch":"atlantico-encoder-v1","mode":"reranker","has_rerank_head":true,
          "vocab_matrix":49280,"vocab_real":49155,"hidden_size":512,"num_layers":16,"num_heads":8,
          "ffn_size":1536,"e_dim":128,"rope_base":10000.0,"rope_base_global":160000.0,"window":128,
          "global_every":3,"global_offset":2,"max_seq_len":8192,"phase_long":true,"norm_eps":1e-06,
          "mrl_dims":[],"param_count_backbone":60916224,"param_count_total":60916737,"tensor_count":149}"#;
        assert_eq!(
            ModelConfig::from_json(src).unwrap(),
            ModelConfig::small(ModelMode::Reranker)
        );
        assert!(ModelConfig::from_json(&src.replace("60916737", "1")).is_err());
        assert!(ModelConfig::from_json(&src.replace("\"reranker\"", "\"backbone\"")).is_err());
        assert!(
            ModelConfig::from_json(&src.replace("\"num_heads\":8", "\"num_heads\":7")).is_err()
        );
        assert!(ModelConfig::from_json("{}").is_err());
    }

    #[test]
    fn global_layer_schedule_matches_v1() {
        let cfg = ModelConfig::small(ModelMode::Backbone);
        let globals: Vec<usize> = (0..cfg.num_layers)
            .filter(|&i| cfg.is_global_layer(i))
            .collect();
        assert_eq!(globals, vec![2, 5, 8, 11, 14]);
    }

    const STATIC_JSON: &str = r#"{"format_version":1,"model_id":"altomar-br/pititinga-1","arch":"static-embedding-v1","vocab_size":32768,"dim":384,"pooling":"mean","normalize":"l2","pad_id":1,"tokenizer_id":"altomar-br/sururu-ptbr-32k","weights_format":"int8","max_seq_len":8192}"#;

    #[test]
    fn static_config_accepts_pititinga() {
        let cfg = StaticConfig::from_json(STATIC_JSON).unwrap();
        assert_eq!(cfg.format_version, 1);
        assert_eq!(cfg.model_id, "altomar-br/pititinga-1");
        assert_eq!(cfg.arch, "static-embedding-v1");
        assert_eq!(cfg.vocab_size, 32_768);
        assert_eq!(cfg.dim, 384);
        assert_eq!(cfg.pooling, "mean");
        assert_eq!(cfg.normalize, "l2");
        assert_eq!(cfg.pad_id, 1);
        assert_eq!(cfg.tokenizer_id, "altomar-br/sururu-ptbr-32k");
        assert_eq!(cfg.weights_format, "int8");
        assert_eq!(cfg.max_seq_len, 8_192);

        let int4 = StaticConfig::from_json(
            &STATIC_JSON.replace(r#""weights_format":"int8""#, r#""weights_format":"int4""#),
        )
        .unwrap();
        assert_eq!(int4.weights_format, "int4");

        let int2 = StaticConfig::from_json(
            &STATIC_JSON.replace(r#""weights_format":"int8""#, r#""weights_format":"int2""#),
        )
        .unwrap();
        assert_eq!(int2.weights_format, "int2");
    }

    #[test]
    fn static_config_rejects_invalid_fields() {
        for bad in [
            STATIC_JSON.replace(r#""format_version":1"#, r#""format_version":2"#),
            STATIC_JSON.replace(
                r#""arch":"static-embedding-v1""#,
                r#""arch":"atlantico-encoder-v1""#,
            ),
            STATIC_JSON.replace(r#""dim":384"#, r#""dim":0"#),
            STATIC_JSON.replace(r#""pad_id":1"#, r#""pad_id":32768"#),
            STATIC_JSON.replace(r#""pooling":"mean""#, r#""pooling":"max""#),
            STATIC_JSON.replace(r#""normalize":"l2""#, r#""normalize":"none""#),
            STATIC_JSON.replace(r#""model_id":"altomar-br/pititinga-1""#, r#""model_id":"""#),
            STATIC_JSON.replace(
                r#""tokenizer_id":"altomar-br/sururu-ptbr-32k""#,
                r#""tokenizer_id":"""#,
            ),
            STATIC_JSON.replace(r#""max_seq_len":8192"#, r#""max_seq_len":0"#),
            STATIC_JSON.replace(r#""weights_format":"int8""#, r#""weights_format":"q4""#),
            STATIC_JSON.replace(r#""weights_format":"int8""#, r#""weights_format":"q2""#),
            STATIC_JSON.replace(r#""max_seq_len":8192"#, r#""max_seq_len":8192,"extra":1"#),
            STATIC_JSON.replace(
                r#""format_version":1"#,
                r#""format_version":1,"format_version":1"#,
            ),
        ] {
            assert!(StaticConfig::from_json(&bad).is_err(), "aceitou {bad}");
        }
    }

    const STATIC_DAN_JSON: &str = r#"{"format_version":1,"model_id":"altomar-br/sardinha-1","arch":"static-dan-v1","vocab_size":32768,"d_emb":640,"d_hid":2560,"d_out":768,"n_res":4,"q_layers":3,"norm_eps":1e-5,"pooling":"mean","normalize":"l2","pad_id":1,"tokenizer_id":"altomar-br/sururu-ptbr-32k","weights_format":"int8","max_seq_len":8192,"default_route":"document","routes":["document","query"],"mrl_dims":[768,512,384,256]}"#;

    #[test]
    fn static_dan_config_accepts_sardinha_and_dispatches() {
        let cfg = StaticDanConfig::from_json(STATIC_DAN_JSON).unwrap();
        assert_eq!(cfg.model_id, "altomar-br/sardinha-1");
        assert_eq!((cfg.d_emb, cfg.d_hid, cfg.d_out), (640, 2_560, 768));
        assert_eq!((cfg.n_res, cfg.q_layers), (4, 3));
        assert_eq!(cfg.default_route, "document");
        assert_eq!(cfg.validate_mrl_dim(384).unwrap(), 384);
        assert!(cfg.validate_mrl_dim(128).is_err());

        assert!(matches!(
            AtlanticoConfig::from_json(STATIC_JSON).unwrap(),
            AtlanticoConfig::Static(_)
        ));
        assert!(matches!(
            AtlanticoConfig::from_json(STATIC_DAN_JSON).unwrap(),
            AtlanticoConfig::StaticDan(_)
        ));
    }

    #[test]
    fn static_dan_config_rejects_invalid_fields() {
        for bad in [
            STATIC_DAN_JSON.replace(r#""q_layers":3"#, r#""q_layers":4"#),
            STATIC_DAN_JSON.replace(r#""d_emb":640"#, r#""d_emb":641"#),
            STATIC_DAN_JSON.replace(r#""n_res":4"#, r#""n_res":0"#),
            STATIC_DAN_JSON.replace(r#""norm_eps":1e-5"#, r#""norm_eps":0.0"#),
            STATIC_DAN_JSON.replace(r#""weights_format":"int8""#, r#""weights_format":"int4""#),
            STATIC_DAN_JSON.replace(
                r#""default_route":"document""#,
                r#""default_route":"other""#,
            ),
            STATIC_DAN_JSON.replace(r#"[768,512,384,256]"#, r#"[512,384]"#),
            STATIC_DAN_JSON.replace(r#""max_seq_len":8192"#, r#""max_seq_len":8192,"x":1"#),
        ] {
            assert!(StaticDanConfig::from_json(&bad).is_err(), "aceitou {bad}");
        }
    }

    const STATIC_SPARSE_JSON: &str = r#"{"format_version":1,"model_id":"altomar-br/ambore-1","arch":"static-sparse-v1","vocab_size":32768,"pad_id":1,"tokenizer_id":"altomar-br/sururu-ptbr-32k","max_seq_len":2048,"lowercase":true,"pool_exponent":0.7,"k1":0.2,"norm_coefficient":1.0,"length_exponent":0.45,"min_similarity":0.48,"n_neighbours":8,"min_diag_expand":0.25,"norm_scale":8.936}"#;

    #[test]
    fn static_sparse_config_accepts_valid_and_dispatches() {
        let cfg = StaticSparseConfig::from_json(STATIC_SPARSE_JSON).unwrap();
        assert_eq!(cfg.model_id, "altomar-br/ambore-1");
        assert_eq!(cfg.vocab_size, 32_768);
        assert!(cfg.lowercase);
        assert!((cfg.k1 - 0.2).abs() < 1e-6);
        assert!(matches!(
            AtlanticoConfig::from_json(STATIC_SPARSE_JSON).unwrap(),
            AtlanticoConfig::StaticSparse(_)
        ));
    }

    #[test]
    fn static_sparse_config_rejects_invalid_fields() {
        for bad in [
            STATIC_SPARSE_JSON.replace(r#""format_version":1"#, r#""format_version":2"#),
            STATIC_SPARSE_JSON.replace(r#""vocab_size":32768"#, r#""vocab_size":0"#),
            STATIC_SPARSE_JSON.replace(r#""pad_id":1"#, r#""pad_id":32768"#),
            STATIC_SPARSE_JSON.replace(r#""max_seq_len":2048"#, r#""max_seq_len":0"#),
            STATIC_SPARSE_JSON.replace(r#""k1":0.2"#, r#""k1":0.0"#),
            STATIC_SPARSE_JSON.replace(r#""pool_exponent":0.7"#, r#""pool_exponent":0.0"#),
            STATIC_SPARSE_JSON.replace(r#""norm_scale":8.936"#, r#""norm_scale":0.0"#),
            STATIC_SPARSE_JSON.replace(r#""lowercase":true"#, r#""lowercase":1"#),
            STATIC_SPARSE_JSON.replace(r#""k1":0.2"#, r#""k1":0.2,"extra":1"#),
            STATIC_SPARSE_JSON.replace(r#""k1":0.2"#, r#""k1":0.2,"k1":0.2"#),
        ] {
            assert!(
                StaticSparseConfig::from_json(&bad).is_err(),
                "aceitou {bad}"
            );
        }
    }
}
