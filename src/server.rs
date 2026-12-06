//! Servidor HTTP/1.1 embutido (zero dependencias externas) para `atlantico`.
//!
//! Endpoints:
//! - `GET  /health`         status, versao, dtype, threads e modelos carregados
//! - `GET  /v1/models`      lista de modelos carregados (formato OpenAI)
//! - `POST /v1/embeddings`  compativel com OpenAI (`input`, `dimensions: 512|256|128`, `encoding_format: float|base64`)
//! - `POST /v1/rerank`      cross-encoder (`query`, `documents`, `top_n`, `return_documents`)

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::capi::ABI_VERSION;
use crate::config::{AtlanticoConfig, ModelConfig, ModelMode};
use crate::cpu::CpuInfo;
use crate::json::{self, quote_str, Value};
use crate::model::{validate_mrl_dim, Device, Encoder};
use crate::static_dan::{DanRoute, StaticDanModel};
use crate::static_model::StaticModel;
use crate::tokenizer::Tokenizer;
use crate::weights::DType;
use crate::VERSION;

pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub embed_model: Option<String>,
    pub rerank_model: Option<String>,
    pub dtype: DType,
    pub device: Device,
    pub threads: usize,
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            embed_model: None,
            rerank_model: None,
            dtype: DType::Q8_0,
            device: Device::Cpu,
            threads: 0,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

impl ServerConfig {
    pub fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

pub fn parse_dtype_str(s: &str) -> Result<DType, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => Ok(DType::F32),
        "f16" | "fp16" => Ok(DType::F16),
        "q8" | "q8_0" | "int8" => Ok(DType::Q8_0),
        other => Err(format!("dtype invalido `{other}` (use q8, f16 ou f32)")),
    }
}

pub fn dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::Q8_0 => "q8_0",
    }
}

fn default_model_id(cfg: &ModelConfig, role: &str) -> String {
    match cfg.hidden_size {
        512 => format!("altomar-61m-{role}"),
        768 => format!("altomar-126m-{role}"),
        _ => format!("altomar-{role}"),
    }
}

struct LoadedEncoder {
    id: String,
    enc: Encoder,
}

struct LoadedStatic {
    id: String,
    model: StaticModel,
}

struct LoadedStaticDan {
    id: String,
    model: StaticDanModel,
}

enum EmbedModel {
    Encoder(LoadedEncoder),
    Static(LoadedStatic),
    StaticDan(LoadedStaticDan),
}

impl EmbedModel {
    fn id(&self) -> &str {
        match self {
            Self::Encoder(m) => &m.id,
            Self::Static(m) => &m.id,
            Self::StaticDan(m) => &m.id,
        }
    }

    fn is_static(&self) -> bool {
        matches!(self, Self::Static(_) | Self::StaticDan(_))
    }
}

struct LoadedRerank {
    id: String,
    enc: Encoder,
}

pub struct ServerState {
    tok: Option<Tokenizer>,
    embed: Option<EmbedModel>,
    rerank: Option<LoadedRerank>,
    dtype: String,
    device: Device,
    device_name: String,
    threads: usize,
    max_body_bytes: usize,
}

impl ServerState {
    pub fn from_config(cfg: &ServerConfig) -> Result<Self, String> {
        if cfg.embed_model.is_none() && cfg.rerank_model.is_none() {
            return Err("informe ao menos --embed-model <dir> ou --rerank-model <dir>".to_string());
        }
        let threads = if cfg.threads == 0 {
            CpuInfo::detect().threads
        } else {
            cfg.threads
        };
        let embed_dir = cfg.embed_model.as_deref();
        let embed_is_static = embed_dir
            .map(|dir| Path::new(dir).join("atlantico.json").exists())
            .unwrap_or(false);
        if embed_is_static && cfg.rerank_model.is_some() {
            return Err("modelo static nao suporta rerank; nao informe --rerank-model".into());
        }
        if embed_is_static && !matches!(cfg.device, Device::Cpu | Device::Auto) {
            return Err("modelo static opera em CPU; use --device cpu ou auto".into());
        }

        let mut tok = None;
        let embed = match embed_dir {
            Some(dir) if embed_is_static => {
                let cfg_path = Path::new(dir).join("atlantico.json");
                let raw = std::fs::read_to_string(&cfg_path)
                    .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
                match AtlanticoConfig::from_json(&raw)? {
                    AtlanticoConfig::Static(_) => {
                        let model = StaticModel::load_with_threads(Path::new(dir), threads)?;
                        let id = model.model_id().to_string();
                        Some(EmbedModel::Static(LoadedStatic { id, model }))
                    }
                    AtlanticoConfig::StaticDan(_) => {
                        let model = StaticDanModel::load_with_threads(Path::new(dir), threads)?;
                        let id = model.model_id().to_string();
                        Some(EmbedModel::StaticDan(LoadedStaticDan { id, model }))
                    }
                }
            }
            Some(dir) => {
                let enc =
                    Encoder::load_with_device(Path::new(dir), cfg.dtype, threads, cfg.device)?;
                let id = default_model_id(&enc.cfg, "embed");
                tok = Some(Tokenizer::embedded()?);
                Some(EmbedModel::Encoder(LoadedEncoder { id, enc }))
            }
            None => None,
        };
        let rerank = match &cfg.rerank_model {
            Some(dir) => {
                let enc =
                    Encoder::load_with_device(Path::new(dir), cfg.dtype, threads, cfg.device)?;
                if enc.cfg.mode != ModelMode::Reranker {
                    return Err(format!(
                        "`{dir}` nao possui rerank_head (exporte com --mode reranker)"
                    ));
                }
                if tok.is_none() {
                    tok = Some(Tokenizer::embedded()?);
                }
                let id = default_model_id(&enc.cfg, "rerank");
                Some(LoadedRerank { id, enc })
            }
            None => None,
        };
        let (dtype, device, device_name) = match (&embed, &rerank) {
            (Some(EmbedModel::Encoder(m)), _) => (
                dtype_name(m.enc.dtype()).to_string(),
                m.enc.device(),
                m.enc.device_name().to_string(),
            ),
            (Some(EmbedModel::Static(m)), _) => (
                m.model.weights_format().to_string(),
                Device::Cpu,
                "cpu".to_string(),
            ),
            (Some(EmbedModel::StaticDan(m)), _) => (
                m.model.weights_format().to_string(),
                Device::Cpu,
                "cpu".to_string(),
            ),
            (None, Some(r)) => (
                dtype_name(r.enc.dtype()).to_string(),
                r.enc.device(),
                r.enc.device_name().to_string(),
            ),
            (None, None) => unreachable!(),
        };

        Ok(Self {
            tok,
            embed,
            rerank,
            dtype,
            device,
            device_name,
            threads,
            max_body_bytes: cfg.max_body_bytes,
        })
    }

    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(m) = &self.embed {
            match m {
                EmbedModel::Encoder(m) => lines.push(format!(
                    "  embed : {} (H={}, max_len={}, mrl={:?}, {:.2} MiB)",
                    m.id,
                    m.enc.cfg.hidden_size,
                    m.enc.cfg.max_seq_len,
                    m.enc.cfg.mrl_dims,
                    m.enc.weight_bytes() as f64 / (1024.0 * 1024.0),
                )),
                EmbedModel::Static(m) => lines.push(format!(
                    "  embed : {} (static, dim={}, max_len={}, format={}, {:.2} MiB)",
                    m.id,
                    m.model.dim(),
                    m.model.max_seq_len(),
                    m.model.weights_format(),
                    m.model.weight_bytes() as f64 / (1024.0 * 1024.0),
                )),
                EmbedModel::StaticDan(m) => lines.push(format!(
                    "  embed : {} (static-dan, dim={}, mrl={:?}, routes=[document,query], max_len={}, format={}, {:.2} MiB)",
                    m.id,
                    m.model.dim(),
                    m.model.mrl_dims(),
                    m.model.max_seq_len(),
                    m.model.weights_format(),
                    m.model.weight_bytes() as f64 / (1024.0 * 1024.0),
                )),
            }
        }
        if let Some(m) = &self.rerank {
            lines.push(format!(
                "  rerank: {} (H={}, max_len={}, {:.2} MiB)",
                m.id,
                m.enc.cfg.hidden_size,
                m.enc.cfg.max_seq_len,
                m.enc.weight_bytes() as f64 / (1024.0 * 1024.0),
            ));
        }
        lines
    }

    pub fn dispatch(&self, method: &str, path: &str, body: &[u8]) -> HttpResponse {
        if method == "OPTIONS" {
            return HttpResponse::empty(204, "No Content");
        }
        match (method, path) {
            ("GET", "/health") => self.handle_health(),
            ("GET", "/v1/models") => self.handle_models(),
            ("POST", "/v1/embeddings") => self.handle_embeddings(body),
            ("POST", "/v1/rerank") => self.handle_rerank(body),
            (_, "/health" | "/v1/models" | "/v1/embeddings" | "/v1/rerank") => HttpResponse::error(
                405,
                "Method Not Allowed",
                "method_not_allowed",
                "metodo HTTP nao suportado nesta rota",
            ),
            _ => HttpResponse::error(
                404,
                "Not Found",
                "not_found",
                &format!("rota desconhecida: {path}"),
            ),
        }
    }

    fn handle_health(&self) -> HttpResponse {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            r#"{{"status":"ok","version":{},"abi_version":{ABI_VERSION},"device":{},"device_name":{},"dtype":{},"threads":{},"models":{{"embed":"#,
            quote_str(VERSION),
            quote_str(self.device.as_str()),
            quote_str(&self.device_name),
            quote_str(&self.dtype),
            self.threads,
        );
        match &self.embed {
            Some(EmbedModel::Encoder(m)) => {
                let dims = m
                    .enc
                    .cfg
                    .mrl_dims
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write!(
                    out,
                    r#"{{"id":{},"mode":"encoder","hidden_size":{},"max_seq_len":{},"mrl_dims":[{dims}],"weight_bytes":{}}}"#,
                    quote_str(&m.id),
                    m.enc.cfg.hidden_size,
                    m.enc.cfg.max_seq_len,
                    m.enc.weight_bytes(),
                );
            }
            Some(EmbedModel::Static(m)) => {
                let _ = write!(
                    out,
                    r#"{{"id":{},"mode":"static","hidden_size":{},"max_seq_len":{},"mrl_dims":[],"weights_format":{},"weight_bytes":{}}}"#,
                    quote_str(&m.id),
                    m.model.dim(),
                    m.model.max_seq_len(),
                    quote_str(m.model.weights_format()),
                    m.model.weight_bytes(),
                );
            }
            Some(EmbedModel::StaticDan(m)) => {
                let dims = m
                    .model
                    .mrl_dims()
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let routes = m
                    .model
                    .config()
                    .routes
                    .iter()
                    .map(|r| quote_str(r))
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write!(
                    out,
                    r#"{{"id":{},"mode":"static-dan","hidden_size":{},"max_seq_len":{},"mrl_dims":[{dims}],"routes":[{routes}],"default_route":{},"weights_format":{},"weight_bytes":{}}}"#,
                    quote_str(&m.id),
                    m.model.dim(),
                    m.model.max_seq_len(),
                    quote_str(m.model.default_route().as_str()),
                    quote_str(m.model.weights_format()),
                    m.model.weight_bytes(),
                );
            }
            None => out.push_str("null"),
        }
        out.push_str(r#","rerank":"#);
        match &self.rerank {
            Some(m) => {
                let _ = write!(
                    out,
                    r#"{{"id":{},"hidden_size":{},"max_seq_len":{},"has_rerank_head":true,"weight_bytes":{}}}"#,
                    quote_str(&m.id),
                    m.enc.cfg.hidden_size,
                    m.enc.cfg.max_seq_len,
                    m.enc.weight_bytes(),
                );
            }
            None => out.push_str("null"),
        }
        out.push_str("}}");
        HttpResponse::ok(out)
    }

    fn handle_models(&self) -> HttpResponse {
        let mut items = Vec::new();
        if let Some(m) = &self.embed {
            items.push(format!(
                r#"{{"id":{},"object":"model","created":0,"owned_by":"altomar"}}"#,
                quote_str(m.id())
            ));
        }
        if let Some(m) = &self.rerank {
            items.push(format!(
                r#"{{"id":{},"object":"model","created":0,"owned_by":"altomar"}}"#,
                quote_str(&m.id)
            ));
        }
        HttpResponse::ok(format!(
            r#"{{"object":"list","data":[{}]}}"#,
            items.join(",")
        ))
    }

    fn handle_embeddings(&self, body: &[u8]) -> HttpResponse {
        let Some(model) = &self.embed else {
            return HttpResponse::error(
                404,
                "Not Found",
                "model_not_loaded",
                "modelo de embeddings nao carregado (inicie com --embed-model)",
            );
        };
        let root = match parse_json_body(body) {
            Ok(v) => v,
            Err(resp) => return resp,
        };

        let texts = match root.get("input") {
            Some(Value::Str(s)) => vec![s.as_str()],
            Some(Value::Arr(arr)) => {
                if arr.is_empty() {
                    return HttpResponse::bad_request("campo `input` nao pode ser lista vazia");
                }
                let mut v = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    match item.as_str() {
                        Some(s) => v.push(s),
                        None => {
                            return HttpResponse::bad_request(&format!(
                                "`input[{i}]` deve ser string"
                            ));
                        }
                    }
                }
                v
            }
            _ => {
                return HttpResponse::bad_request(
                    "campo `input` obrigatorio (string ou lista de strings)",
                )
            }
        };

        let dim_req = match root.get("dimensions") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_u64() {
                Some(d) => Some(d as usize),
                None => return HttpResponse::bad_request("`dimensions` deve ser inteiro positivo"),
            },
        };

        let as_base64 = match root.get("encoding_format") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_str() {
                Some("float") => false,
                Some("base64") => true,
                _ => {
                    return HttpResponse::bad_request(
                        "`encoding_format` deve ser \"float\" ou \"base64\"",
                    );
                }
            },
        };

        let route_req = match root.get("route") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_str() {
                Some(s) => match DanRoute::parse(s) {
                    Ok(r) => Some(r),
                    Err(e) => return HttpResponse::bad_request(&e),
                },
                None => return HttpResponse::bad_request("`route` deve ser string"),
            },
        };

        let (dim, embs, total_tokens) = match model {
            EmbedModel::Encoder(m) => {
                if route_req.is_some() {
                    return HttpResponse::bad_request(
                        "campo `route` suportado apenas em modelos static-dan",
                    );
                }
                let mrl_dim = match dim_req {
                    None => None,
                    Some(d) => match validate_mrl_dim(&m.enc.cfg, d) {
                        Ok(valid) => Some(valid),
                        Err(e) => return HttpResponse::bad_request(&e),
                    },
                };
                let max_len = match parse_optional_max_len(&root, m.enc.cfg.max_seq_len) {
                    Ok(v) => v,
                    Err(resp) => return resp,
                };
                let Some(tok) = &self.tok else {
                    return HttpResponse::internal_error("tokenizer do encoder ausente");
                };
                let batch = match tok.pack_singles(&texts, max_len) {
                    Ok(b) => b,
                    Err(e) => return HttpResponse::internal_error(&e),
                };
                let total_tokens = batch.flat_ids.len();
                let embs = match m.enc.embed(&batch, mrl_dim) {
                    Ok(v) => v,
                    Err(e) => return HttpResponse::internal_error(&e),
                };
                (mrl_dim.unwrap_or(m.enc.cfg.hidden_size), embs, total_tokens)
            }
            EmbedModel::Static(m) => {
                if route_req.is_some() {
                    return HttpResponse::bad_request(
                        "campo `route` suportado apenas em modelos static-dan",
                    );
                }
                if let Some(d) = dim_req {
                    if d != m.model.dim() {
                        return HttpResponse::bad_request(&format!(
                            "modelo static tem dim {}; `dimensions` deve ser {}",
                            m.model.dim(),
                            m.model.dim()
                        ));
                    }
                }
                let max_len = match parse_optional_max_len(&root, m.model.max_seq_len()) {
                    Ok(v) => v,
                    Err(resp) => return resp,
                };
                match m.model.embed(&texts, max_len) {
                    Ok((embs, total_tokens)) => (m.model.dim(), embs, total_tokens),
                    Err(e) => return HttpResponse::internal_error(&e),
                }
            }
            EmbedModel::StaticDan(m) => {
                let dim = match dim_req {
                    None => m.model.dim(),
                    Some(d) => match m.model.config().validate_mrl_dim(d) {
                        Ok(valid) => valid,
                        Err(e) => return HttpResponse::bad_request(&e),
                    },
                };
                let route = route_req.unwrap_or_else(|| m.model.default_route());
                let max_len = match parse_optional_max_len(&root, m.model.max_seq_len()) {
                    Ok(v) => v,
                    Err(resp) => return resp,
                };
                match m.model.embed(&texts, route, dim_req, max_len) {
                    Ok((embs, total_tokens)) => (dim, embs, total_tokens),
                    Err(e) => return HttpResponse::internal_error(&e),
                }
            }
        };

        embeddings_response(model.id(), dim, &embs, total_tokens, as_base64)
    }

    fn handle_rerank(&self, body: &[u8]) -> HttpResponse {
        if self.embed.as_ref().is_some_and(EmbedModel::is_static) {
            return HttpResponse::error(
                400,
                "Bad Request",
                "static_rerank_unsupported",
                "modelo static nao suporta rerank",
            );
        }
        let Some(model) = &self.rerank else {
            return HttpResponse::error(
                404,
                "Not Found",
                "model_not_loaded",
                "modelo de rerank nao carregado (inicie com --rerank-model)",
            );
        };
        let root = match parse_json_body(body) {
            Ok(v) => v,
            Err(resp) => return resp,
        };

        let Some(query) = root.get("query").and_then(Value::as_str) else {
            return HttpResponse::bad_request("campo `query` obrigatorio (string)");
        };
        let Some(docs_val) = root.get("documents").and_then(Value::as_array) else {
            return HttpResponse::bad_request("campo `documents` obrigatorio (lista)");
        };
        if docs_val.is_empty() {
            return HttpResponse::bad_request("campo `documents` nao pode ser vazio");
        }
        let mut docs = Vec::with_capacity(docs_val.len());
        for (i, item) in docs_val.iter().enumerate() {
            let txt = item
                .as_str()
                .or_else(|| item.get("text").and_then(Value::as_str));
            match txt {
                Some(s) => docs.push(s),
                None => {
                    return HttpResponse::bad_request(&format!(
                        "`documents[{i}]` deve ser string ou objeto {{\"text\": string}}"
                    ));
                }
            }
        }

        let top_n = match root.get("top_n") {
            None | Some(Value::Null) => docs.len(),
            Some(v) => match v.as_u64() {
                Some(n) if n >= 1 => (n as usize).min(docs.len()),
                _ => return HttpResponse::bad_request("`top_n` deve ser inteiro >= 1"),
            },
        };

        let return_documents = match root.get("return_documents") {
            None | Some(Value::Null) => false,
            Some(v) => match v.as_bool() {
                Some(b) => b,
                None => return HttpResponse::bad_request("`return_documents` deve ser booleano"),
            },
        };

        let max_len = match parse_optional_max_len(&root, model.enc.cfg.max_seq_len) {
            Ok(v) => v,
            Err(resp) => return resp,
        };

        let pairs: Vec<(&str, &str)> = docs.iter().map(|&d| (query, d)).collect();
        let Some(tok) = &self.tok else {
            return HttpResponse::internal_error("tokenizer do encoder ausente");
        };
        let batch = match tok.pack_pairs(&pairs, max_len) {
            Ok(b) => b,
            Err(e) => return HttpResponse::internal_error(&e),
        };
        let total_tokens = batch.flat_ids.len();
        let scores = match model.enc.rerank(&batch) {
            Ok(s) => s,
            Err(e) => return HttpResponse::internal_error(&e),
        };

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_n);

        let mut out = String::with_capacity(256 + ranked.len() * 64);
        let _ = write!(out, r#"{{"model":{},"results":["#, quote_str(&model.id));
        for (pos, (idx, score)) in ranked.iter().enumerate() {
            if !score.is_finite() {
                return HttpResponse::internal_error("score nao finito gerado pelo modelo");
            }
            if pos > 0 {
                out.push(',');
            }
            let _ = write!(out, r#"{{"index":{idx},"relevance_score":{score}"#);
            if return_documents {
                let _ = write!(out, r#","document":{{"text":{}}}"#, quote_str(docs[*idx]));
            }
            out.push('}');
        }
        let _ = write!(out, r#"],"usage":{{"total_tokens":{total_tokens}}}}}"#);
        HttpResponse::ok(out)
    }
}

fn embeddings_response(
    model_id: &str,
    dim: usize,
    embs: &[f32],
    total_tokens: usize,
    as_base64: bool,
) -> HttpResponse {
    let mut out = String::with_capacity(256 + embs.len() * if as_base64 { 6 } else { 12 });
    out.push_str(r#"{"object":"list","data":["#);
    for (i, chunk) in embs.chunks_exact(dim).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"object":"embedding","index":{i},"embedding":"#);
        if as_base64 {
            out.push('"');
            out.push_str(&base64_encode_f32_le(chunk));
            out.push('"');
        } else if let Err(e) = write_f32_array(&mut out, chunk) {
            return HttpResponse::internal_error(&e);
        }
        out.push('}');
    }
    let _ = write!(
        out,
        r#"],"model":{},"usage":{{"prompt_tokens":{total_tokens},"total_tokens":{total_tokens}}}}}"#,
        quote_str(model_id)
    );
    HttpResponse::ok(out)
}

fn parse_json_body(body: &[u8]) -> Result<Value, HttpResponse> {
    let text = std::str::from_utf8(body)
        .map_err(|_| HttpResponse::bad_request("corpo da requisicao nao e UTF-8 valido"))?;
    let val =
        json::parse(text).map_err(|e| HttpResponse::bad_request(&format!("JSON invalido: {e}")))?;
    if val.as_object().is_none() {
        return Err(HttpResponse::bad_request("corpo JSON deve ser um objeto"));
    }
    Ok(val)
}

fn parse_optional_max_len(root: &Value, model_max: usize) -> Result<usize, HttpResponse> {
    match root.get("max_len") {
        None | Some(Value::Null) => Ok(model_max),
        Some(v) => match v.as_u64() {
            Some(0) => Ok(model_max),
            Some(n) => Ok((n as usize).min(model_max)),
            None => Err(HttpResponse::bad_request("`max_len` deve ser inteiro >= 0")),
        },
    }
}

fn write_f32_array(out: &mut String, vals: &[f32]) -> Result<(), String> {
    out.push('[');
    for (i, &x) in vals.iter().enumerate() {
        if !x.is_finite() {
            return Err("valor nao finito gerado pelo modelo".to_string());
        }
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
    Ok(())
}

/// Codifica slice `f32` em little-endian base64 padrao (RFC 4648), compativel com `openai` SDK.
pub fn base64_encode_f32_le(vals: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &x in vals {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub body: String,
}

impl HttpResponse {
    pub fn ok(body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            body,
        }
    }

    pub fn empty(status: u16, reason: &'static str) -> Self {
        Self {
            status,
            reason,
            body: String::new(),
        }
    }

    pub fn error(status: u16, reason: &'static str, err_type: &str, message: &str) -> Self {
        let body = format!(
            r#"{{"error":{{"message":{},"type":{}}}}}"#,
            quote_str(message),
            quote_str(err_type),
        );
        Self {
            status,
            reason,
            body,
        }
    }

    pub fn bad_request(message: &str) -> Self {
        Self::error(400, "Bad Request", "invalid_request_error", message)
    }

    pub fn internal_error(message: &str) -> Self {
        Self::error(500, "Internal Server Error", "server_error", message)
    }

    pub fn write_to(&self, stream: &mut impl Write) -> std::io::Result<()> {
        let head = if self.body.is_empty() {
            format!(
                "HTTP/1.1 {} {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                self.status, self.reason
            )
        } else {
            format!(
                "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.status,
                self.reason,
                self.body.len()
            )
        };
        stream.write_all(head.as_bytes())?;
        if !self.body.is_empty() {
            stream.write_all(self.body.as_bytes())?;
        }
        stream.flush()
    }
}

struct ParsedRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, HttpResponse> {
    let mut out = Vec::new();
    let mut i = 0;
    loop {
        let Some(rel_crlf) = raw[i..].windows(2).position(|w| w == b"\r\n") else {
            return Err(HttpResponse::bad_request("chunk HTTP incompleto"));
        };
        let size_line = std::str::from_utf8(&raw[i..i + rel_crlf])
            .map_err(|_| HttpResponse::bad_request("tamanho de chunk invalido"))?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16)
            .map_err(|_| HttpResponse::bad_request("tamanho de chunk invalido"))?;
        i += rel_crlf + 2;
        if size == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(size) > max_bytes {
            return Err(HttpResponse::error(
                413,
                "Payload Too Large",
                "payload_too_large",
                "corpo excede limite maximo",
            ));
        }
        if i + size + 2 > raw.len() {
            return Err(HttpResponse::bad_request("chunk HTTP truncado"));
        }
        out.extend_from_slice(&raw[i..i + size]);
        i += size + 2;
    }
}

fn read_http_request(
    stream: &mut (impl Read + Write),
    max_body_bytes: usize,
) -> Result<Option<ParsedRequest>, HttpResponse> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(HttpResponse::error(
                431,
                "Request Header Fields Too Large",
                "header_too_large",
                "cabecalhos HTTP excedem limite",
            ));
        }
        let n = stream
            .read(&mut tmp)
            .map_err(|_| HttpResponse::bad_request("erro ao ler requisicao"))?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(HttpResponse::bad_request("requisicao HTTP incompleta"));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| HttpResponse::bad_request("cabecalho HTTP nao e UTF-8 valido"))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| HttpResponse::bad_request("linha de requisicao ausente"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpResponse::bad_request("metodo HTTP ausente"))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| HttpResponse::bad_request("caminho HTTP ausente"))?;
    let path = target.split('?').next().unwrap_or(target).to_string();

    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    let mut is_chunked = false;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let v = val.trim();
            if key == "content-length" {
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| HttpResponse::bad_request("Content-Length invalido"))?;
                content_length = Some(parsed);
            } else if key == "expect" && v.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            } else if key == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        }
    }

    if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(HttpResponse::error(
                413,
                "Payload Too Large",
                "payload_too_large",
                &format!("corpo ({len} bytes) excede limite ({max_body_bytes} bytes)"),
            ));
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = buf[header_end + 4..].to_vec();
    if is_chunked {
        while !body.ends_with(b"\r\n0\r\n\r\n") && body != b"0\r\n\r\n" {
            if body.len() > max_body_bytes + 4096 {
                return Err(HttpResponse::error(
                    413,
                    "Payload Too Large",
                    "payload_too_large",
                    "corpo chunked excede limite maximo",
                ));
            }
            let n = stream
                .read(&mut tmp)
                .map_err(|_| HttpResponse::bad_request("erro ao ler corpo chunked"))?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body = decode_chunked(&body, max_body_bytes)?;
    } else if let Some(len) = content_length {
        if body.len() < len {
            let mut rest = vec![0u8; len - body.len()];
            stream
                .read_exact(&mut rest)
                .map_err(|_| HttpResponse::bad_request("corpo HTTP truncado"))?;
            body.extend_from_slice(&rest);
        }
        body.truncate(len);
    }

    Ok(Some(ParsedRequest { method, path, body }))
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);

    let t0 = Instant::now();
    match read_http_request(&mut stream, state.max_body_bytes) {
        Ok(Some(req)) => {
            let resp = state.dispatch(&req.method, &req.path, &req.body);
            let _ = resp.write_to(&mut stream);
            eprintln!(
                "[http] {} {} -> {} ({:.1} ms)",
                req.method,
                req.path,
                resp.status,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(None) => {}
        Err(resp) => {
            let _ = resp.write_to(&mut stream);
        }
    }
}

/// Carrega os modelos configurados, abre a porta TCP e serve requisicoes HTTP/1.1.
pub fn serve(cfg: &ServerConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let state = Arc::new(ServerState::from_config(cfg)?);
    let addr = cfg.bind_addr();
    let listener = TcpListener::bind(&addr).map_err(|e| format!("falha ao abrir {addr}: {e}"))?;
    let local = listener.local_addr().map(|a| a.to_string()).unwrap_or(addr);

    eprintln!(
        "atlantico v{VERSION} (C ABI v{ABI_VERSION}) escutando em http://{local} (device={} [{}], dtype={}, threads={}, load={:.2}s)",
        state.device.as_str(),
        state.device_name,
        state.dtype,
        state.threads,
        t0.elapsed().as_secs_f64()
    );
    for line in state.summary_lines() {
        eprintln!("{line}");
    }
    eprintln!("rotas: GET /health | GET /v1/models | POST /v1/embeddings | POST /v1/rerank");

    serve_listener(listener, state)
}

pub fn serve_listener(listener: TcpListener, state: Arc<ServerState>) -> Result<(), String> {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_connection(stream, &st));
            }
            Err(e) => {
                eprintln!("[http] erro accept: {e}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct FakeStream {
        reader: Cursor<Vec<u8>>,
        written: Vec<u8>,
    }

    impl FakeStream {
        fn new(raw: &[u8]) -> Self {
            Self {
                reader: Cursor::new(raw.to_vec()),
                written: Vec::new(),
            }
        }
    }

    impl Read for FakeStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reader.read(buf)
        }
    }

    impl Write for FakeStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn default_server_bind_addr() {
        let cfg = ServerConfig::default();
        assert_eq!(cfg.bind_addr(), "127.0.0.1:8080");
        assert_eq!(cfg.dtype, DType::Q8_0);
    }

    #[test]
    fn parses_dtype_aliases() {
        assert_eq!(parse_dtype_str("q8").unwrap(), DType::Q8_0);
        assert_eq!(parse_dtype_str("Q8_0").unwrap(), DType::Q8_0);
        assert_eq!(parse_dtype_str("f16").unwrap(), DType::F16);
        assert_eq!(parse_dtype_str("fp32").unwrap(), DType::F32);
        assert!(parse_dtype_str("int4").is_err());
    }

    #[test]
    fn base64_encodes_little_endian_f32_exactly() {
        // 1.0f32 LE = [0x00, 0x00, 0x80, 0x3f] -> "AACAPw=="
        assert_eq!(base64_encode_f32_le(&[1.0f32]), "AACAPw==");
        // [1.0f32, -2.5f32] LE = [00 00 80 3f 00 00 20 c0] -> "AACAPwAAIMA="
        assert_eq!(base64_encode_f32_le(&[1.0f32, -2.5f32]), "AACAPwAAIMA=");
    }

    #[test]
    fn reads_post_with_content_length_and_expect_continue() {
        let raw = concat!(
            "POST /v1/embeddings?foo=1 HTTP/1.1\r\n",
            "Host: localhost\r\n",
            "Expect: 100-continue\r\n",
            "Content-Length: 17\r\n",
            "\r\n",
            "{\"input\":\"teste\"}"
        );
        let mut s = FakeStream::new(raw.as_bytes());
        let req = read_http_request(&mut s, 1024).unwrap().unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/embeddings");
        assert_eq!(req.body, br#"{"input":"teste"}"#);
        assert_eq!(s.written, b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    #[test]
    fn rejects_oversized_payload_with_413() {
        let raw = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 2048\r\n\r\n";
        let mut s = FakeStream::new(raw.as_bytes());
        let err = read_http_request(&mut s, 1024).err().unwrap();
        assert_eq!(err.status, 413);
    }

    #[test]
    fn decodes_chunked_request_body() {
        let raw = concat!(
            "POST /v1/rerank HTTP/1.1\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "6\r\n{\"a\": \r\n",
            "2\r\n1}\r\n",
            "0\r\n\r\n"
        );
        let mut s = FakeStream::new(raw.as_bytes());
        let req = read_http_request(&mut s, 1024).unwrap().unwrap();
        assert_eq!(req.body, br#"{"a": 1}"#);
    }
}
