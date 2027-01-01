//! C ABI minima do runtime `atlantico` (`include/atlantico.h`, ABI v1).
//!
//! Todos os pontos de entrada capturam panics (`catch_unwind`), validam ponteiros/capacidades
//! e registram erros detalhados em buffer thread-local consultavel via `atlantico_last_error()`.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;

use crate::config::{AtlanticoConfig, ModelMode};
use crate::cpu::CpuInfo;
use crate::model::{validate_mrl_dim, Device, Encoder};
use crate::static_dan::{DanRoute, StaticDanModel};
use crate::static_model::StaticModel;
use crate::static_sparse::{SparseRoute, StaticSparseModel};
use crate::tokenizer::Tokenizer;
use crate::weights::DType;

pub const ABI_VERSION: u32 = 1;

pub const ATLANTICO_OK: i32 = 0;
pub const ATLANTICO_ERR_NULL: i32 = 1;
pub const ATLANTICO_ERR_INVALID_ARG: i32 = 2;
pub const ATLANTICO_ERR_LOAD: i32 = 3;
pub const ATLANTICO_ERR_RUNTIME: i32 = 4;
pub const ATLANTICO_ERR_BUFFER_TOO_SMALL: i32 = 5;
pub const ATLANTICO_ERR_PANIC: i32 = 6;

pub const ATLANTICO_DTYPE_F32: u32 = 0;
pub const ATLANTICO_DTYPE_F16: u32 = 1;
pub const ATLANTICO_DTYPE_Q8_0: u32 = 2;

pub const ATLANTICO_DEVICE_AUTO: u32 = 0;
pub const ATLANTICO_DEVICE_CPU: u32 = 1;
pub const ATLANTICO_DEVICE_METAL: u32 = 2;
pub const ATLANTICO_DEVICE_VULKAN: u32 = 3;

pub const ATLANTICO_ROUTE_DEFAULT: u32 = 0;
pub const ATLANTICO_ROUTE_DOCUMENT: u32 = 1;
pub const ATLANTICO_ROUTE_QUERY: u32 = 2;

pub const ATLANTICO_MODE_ENCODER: u32 = 0;
pub const ATLANTICO_MODE_STATIC: u32 = 1;
pub const ATLANTICO_MODE_STATIC_DAN: u32 = 2;
pub const ATLANTICO_MODE_STATIC_SPARSE: u32 = 3;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("erro interno").unwrap());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cs);
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = CString::new("").unwrap());
}

fn fail(code: i32, msg: &str) -> i32 {
    set_last_error(msg);
    code
}

enum LoadedModel {
    Encoder { tok: Tokenizer, enc: Encoder },
    Static(StaticModel),
    StaticDan(StaticDanModel),
    StaticSparse(StaticSparseModel),
}

/// Handle opaco exposto pela C ABI (`atlantico_handle_t`).
pub struct AtlanticoHandle {
    model: LoadedModel,
    device_name: CString,
}

fn parse_dtype(code: u32) -> Result<DType, String> {
    match code {
        ATLANTICO_DTYPE_F32 => Ok(DType::F32),
        ATLANTICO_DTYPE_F16 => Ok(DType::F16),
        ATLANTICO_DTYPE_Q8_0 => Ok(DType::Q8_0),
        other => Err(format!(
            "dtype invalido: {other} (esperado 0=F32, 1=F16, 2=Q8_0)"
        )),
    }
}

fn parse_device(code: u32) -> Result<Device, String> {
    match code {
        ATLANTICO_DEVICE_AUTO => Ok(Device::Auto),
        ATLANTICO_DEVICE_CPU => Ok(Device::Cpu),
        ATLANTICO_DEVICE_METAL => Ok(Device::Metal),
        ATLANTICO_DEVICE_VULKAN => Ok(Device::Vulkan),
        other => Err(format!(
            "device invalido: {other} (esperado 0=AUTO, 1=CPU, 2=METAL, 3=VULKAN)"
        )),
    }
}

fn parse_route(code: u32) -> Result<Option<DanRoute>, String> {
    match code {
        ATLANTICO_ROUTE_DEFAULT => Ok(None),
        ATLANTICO_ROUTE_DOCUMENT => Ok(Some(DanRoute::Document)),
        ATLANTICO_ROUTE_QUERY => Ok(Some(DanRoute::Query)),
        other => Err(format!(
            "route invalida: {other} (esperado 0=DEFAULT, 1=DOCUMENT, 2=QUERY)"
        )),
    }
}

unsafe fn read_c_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, (i32, String)> {
    if ptr.is_null() {
        return Err((ATLANTICO_ERR_NULL, format!("ponteiro `{name}` nulo")));
    }
    CStr::from_ptr(ptr).to_str().map_err(|e| {
        (
            ATLANTICO_ERR_INVALID_ARG,
            format!("`{name}` nao e UTF-8 valido: {e}"),
        )
    })
}

unsafe fn read_c_str_indexed<'a>(
    ptr: *const c_char,
    label: &str,
    idx: usize,
) -> Result<&'a str, (i32, String)> {
    if ptr.is_null() {
        return Err((
            ATLANTICO_ERR_NULL,
            format!("ponteiro `{label}[{idx}]` nulo"),
        ));
    }
    CStr::from_ptr(ptr).to_str().map_err(|e| {
        (
            ATLANTICO_ERR_INVALID_ARG,
            format!("`{label}[{idx}]` nao e UTF-8 valido: {e}"),
        )
    })
}

#[no_mangle]
pub extern "C" fn atlantico_abi_version() -> u32 {
    ABI_VERSION
}

/// Retorna a ultima mensagem de erro da thread atual (valida ate a proxima chamada FFI nesta thread).
#[no_mangle]
pub extern "C" fn atlantico_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Carrega um diretorio exportado (encoder, static ou static-dan) em CPU.
/// Retorna ponteiro nulo em caso de falha (detalhe em `atlantico_last_error()`).
///
/// # Safety
/// `model_dir` deve ser um ponteiro valido para uma string C UTF-8 terminada em `\0`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_load(
    model_dir: *const c_char,
    dtype: u32,
    threads: u32,
) -> *mut AtlanticoHandle {
    atlantico_load_ex(model_dir, dtype, threads, ATLANTICO_DEVICE_CPU)
}

/// Carrega um diretorio exportado selecionando o backend (`ATLANTICO_DEVICE_*`).
///
/// # Safety
/// `model_dir` deve ser um ponteiro valido para uma string C UTF-8 terminada em `\0`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_load_ex(
    model_dir: *const c_char,
    dtype: u32,
    threads: u32,
    device: u32,
) -> *mut AtlanticoHandle {
    clear_last_error();
    let res = std::panic::catch_unwind(|| {
        let dir = match read_c_str(model_dir, "model_dir") {
            Ok(s) => s,
            Err((_, msg)) => {
                set_last_error(&msg);
                return std::ptr::null_mut();
            }
        };
        let dt = match parse_dtype(dtype) {
            Ok(d) => d,
            Err(msg) => {
                set_last_error(&msg);
                return std::ptr::null_mut();
            }
        };
        let dev = match parse_device(device) {
            Ok(d) => d,
            Err(msg) => {
                set_last_error(&msg);
                return std::ptr::null_mut();
            }
        };
        let n_threads = if threads == 0 {
            CpuInfo::detect().threads
        } else {
            threads as usize
        };

        let dir_path = Path::new(dir);
        let static_cfg_path = dir_path.join("atlantico.json");
        if static_cfg_path.exists() {
            if !matches!(dev, Device::Cpu | Device::Auto) {
                set_last_error(
                    "modelo static opera em CPU; use ATLANTICO_DEVICE_CPU ou ATLANTICO_DEVICE_AUTO",
                );
                return std::ptr::null_mut();
            }
            let raw = match std::fs::read_to_string(&static_cfg_path) {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(&format!("{}: {e}", static_cfg_path.display()));
                    return std::ptr::null_mut();
                }
            };
            let cfg = match AtlanticoConfig::from_json(&raw) {
                Ok(c) => c,
                Err(e) => {
                    set_last_error(&e);
                    return std::ptr::null_mut();
                }
            };
            let loaded = match cfg {
                AtlanticoConfig::Static(_) => {
                    StaticModel::load_with_threads(dir_path, n_threads).map(LoadedModel::Static)
                }
                AtlanticoConfig::StaticDan(_) => {
                    StaticDanModel::load_with_threads(dir_path, n_threads)
                        .map(LoadedModel::StaticDan)
                }
                AtlanticoConfig::StaticSparse(_) => {
                    StaticSparseModel::load_with_threads(dir_path, n_threads)
                        .map(LoadedModel::StaticSparse)
                }
            };
            return match loaded {
                Ok(model) => Box::into_raw(Box::new(AtlanticoHandle {
                    model,
                    device_name: CString::new("cpu").unwrap(),
                })),
                Err(e) => {
                    set_last_error(&e);
                    std::ptr::null_mut()
                }
            };
        }

        let tok = match Tokenizer::embedded() {
            Ok(t) => t,
            Err(e) => {
                set_last_error(&format!("falha ao carregar tokenizer embutido: {e}"));
                return std::ptr::null_mut();
            }
        };
        match Encoder::load_with_device(dir_path, dt, n_threads, dev) {
            Ok(enc) => {
                let device_name = CString::new(enc.device_name().replace('\0', " "))
                    .unwrap_or_else(|_| CString::new("cpu").unwrap());
                Box::into_raw(Box::new(AtlanticoHandle {
                    model: LoadedModel::Encoder { tok, enc },
                    device_name,
                }))
            }
            Err(e) => {
                set_last_error(&e);
                std::ptr::null_mut()
            }
        }
    });
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic interno em atlantico_load_ex");
            std::ptr::null_mut()
        }
    }
}

/// Libera um `AtlanticoHandle` alocado por `atlantico_load`. Aceita ponteiro nulo.
///
/// # Safety
/// `handle` deve ser nulo ou ter sido retornado por `atlantico_load` e nao liberado antes.
#[no_mangle]
pub unsafe extern "C" fn atlantico_free(handle: *mut AtlanticoHandle) {
    if !handle.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

/// Retorna o modo do modelo (`ATLANTICO_MODE_ENCODER`, `STATIC` ou `STATIC_DAN`).
///
/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_model_mode(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    match &(*handle).model {
        LoadedModel::Encoder { .. } => ATLANTICO_MODE_ENCODER,
        LoadedModel::Static(_) => ATLANTICO_MODE_STATIC,
        LoadedModel::StaticDan(_) => ATLANTICO_MODE_STATIC_DAN,
        LoadedModel::StaticSparse(_) => ATLANTICO_MODE_STATIC_SPARSE,
    }
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_hidden_size(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    match &(*handle).model {
        LoadedModel::Encoder { enc, .. } => enc.cfg.hidden_size as u32,
        LoadedModel::Static(m) => m.dim() as u32,
        LoadedModel::StaticDan(m) => m.dim() as u32,
        LoadedModel::StaticSparse(m) => m.vocab_size() as u32,
    }
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_max_seq_len(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    match &(*handle).model {
        LoadedModel::Encoder { enc, .. } => enc.cfg.max_seq_len as u32,
        LoadedModel::Static(m) => m.max_seq_len() as u32,
        LoadedModel::StaticDan(m) => m.max_seq_len() as u32,
        LoadedModel::StaticSparse(m) => m.max_seq_len() as u32,
    }
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_has_rerank_head(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    match &(*handle).model {
        LoadedModel::Encoder { enc, .. } => u32::from(enc.cfg.mode == ModelMode::Reranker),
        LoadedModel::Static(_) | LoadedModel::StaticDan(_) | LoadedModel::StaticSparse(_) => 0,
    }
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_weight_bytes(handle: *const AtlanticoHandle) -> u64 {
    if handle.is_null() {
        return 0;
    }
    match &(*handle).model {
        LoadedModel::Encoder { enc, .. } => enc.weight_bytes() as u64,
        LoadedModel::Static(m) => m.weight_bytes() as u64,
        LoadedModel::StaticDan(m) => m.weight_bytes() as u64,
        LoadedModel::StaticSparse(m) => m.weight_bytes() as u64,
    }
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_device_name(handle: *const AtlanticoHandle) -> *const c_char {
    if handle.is_null() {
        return c"".as_ptr();
    }
    (*handle).device_name.as_ptr()
}

/// Gera embeddings `mean + L2` (com truncamento MRL opcional) usando a rota padrao do modelo.
///
/// # Safety
/// `handle`, `texts` (`n_texts` strings C validas) e `out_buf` (`out_cap` floats gravaveis)
/// devem ser ponteiros validos. `out_total_tokens` pode ser nulo.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn atlantico_embed_batch(
    handle: *const AtlanticoHandle,
    texts: *const *const c_char,
    n_texts: usize,
    mrl_dim: u32,
    max_len: u32,
    out_buf: *mut f32,
    out_cap: usize,
    out_total_tokens: *mut u64,
) -> i32 {
    atlantico_embed_batch_routed(
        handle,
        texts,
        n_texts,
        ATLANTICO_ROUTE_DEFAULT,
        mrl_dim,
        max_len,
        out_buf,
        out_cap,
        out_total_tokens,
    )
}

/// Gera embeddings `mean + L2` com selecao explicita de rota (`ATLANTICO_ROUTE_*`) e corte MRL.
/// Em modelos static/static-dan escreve diretamente em `out_buf`, sem alocacao extra de saida.
///
/// # Safety
/// `handle`, `texts` (`n_texts` strings C validas) e `out_buf` (`out_cap` floats gravaveis)
/// devem ser ponteiros validos. `out_total_tokens` pode ser nulo.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn atlantico_embed_batch_routed(
    handle: *const AtlanticoHandle,
    texts: *const *const c_char,
    n_texts: usize,
    route: u32,
    mrl_dim: u32,
    max_len: u32,
    out_buf: *mut f32,
    out_cap: usize,
    out_total_tokens: *mut u64,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle.is_null() || texts.is_null() || out_buf.is_null() {
            return fail(
                ATLANTICO_ERR_NULL,
                "ponteiro nulo em atlantico_embed_batch_routed",
            );
        }
        if n_texts == 0 {
            return fail(ATLANTICO_ERR_INVALID_ARG, "n_texts deve ser >= 1");
        }
        let route_opt = match parse_route(route) {
            Ok(r) => r,
            Err(e) => return fail(ATLANTICO_ERR_INVALID_ARG, &e),
        };
        let h = &*handle;

        let dim = match &h.model {
            LoadedModel::Encoder { enc, .. } => {
                if route_opt.is_some() {
                    return fail(
                        ATLANTICO_ERR_INVALID_ARG,
                        "route explicita suportada apenas em modelos static-dan",
                    );
                }
                if mrl_dim == 0 {
                    enc.cfg.hidden_size
                } else {
                    match validate_mrl_dim(&enc.cfg, mrl_dim as usize) {
                        Ok(d) => d,
                        Err(e) => return fail(ATLANTICO_ERR_INVALID_ARG, &e),
                    }
                }
            }
            LoadedModel::Static(m) => {
                if route_opt.is_some() {
                    return fail(
                        ATLANTICO_ERR_INVALID_ARG,
                        "route explicita suportada apenas em modelos static-dan",
                    );
                }
                if mrl_dim == 0 || mrl_dim as usize == m.dim() {
                    m.dim()
                } else {
                    return fail(
                        ATLANTICO_ERR_INVALID_ARG,
                        &format!(
                            "modelo static tem dim {}; mrl_dim={mrl_dim} invalido",
                            m.dim()
                        ),
                    );
                }
            }
            LoadedModel::StaticDan(m) => {
                if mrl_dim == 0 {
                    m.dim()
                } else {
                    match m.config().validate_mrl_dim(mrl_dim as usize) {
                        Ok(d) => d,
                        Err(e) => return fail(ATLANTICO_ERR_INVALID_ARG, &e),
                    }
                }
            }
            LoadedModel::StaticSparse(_) => {
                return fail(
                    ATLANTICO_ERR_INVALID_ARG,
                    "modelo static-sparse requer atlantico_embed_sparse",
                );
            }
        };

        let need = match n_texts.checked_mul(dim) {
            Some(v) => v,
            None => return fail(ATLANTICO_ERR_INVALID_ARG, "overflow em n_texts * dim"),
        };
        if out_cap < need {
            return fail(
                ATLANTICO_ERR_BUFFER_TOO_SMALL,
                &format!("out_cap={out_cap} insuficiente (necessario {need})"),
            );
        }

        // Evita alocacao heap para lotes ate 64 documentos na fronteira FFI.
        let ptrs = std::slice::from_raw_parts(texts, n_texts);
        let mut stack_strs = [""; 64];
        let mut heap_strs: Vec<&str> = Vec::new();
        let strs: &[&str] = if n_texts <= stack_strs.len() {
            for (i, &p) in ptrs.iter().enumerate() {
                match read_c_str_indexed(p, "texts", i) {
                    Ok(s) => stack_strs[i] = s,
                    Err((code, msg)) => return fail(code, &msg),
                }
            }
            &stack_strs[..n_texts]
        } else {
            heap_strs.reserve(n_texts);
            for (i, &p) in ptrs.iter().enumerate() {
                match read_c_str_indexed(p, "texts", i) {
                    Ok(s) => heap_strs.push(s),
                    Err((code, msg)) => return fail(code, &msg),
                }
            }
            &heap_strs
        };

        let dst = std::slice::from_raw_parts_mut(out_buf, need);
        let total_tokens = match &h.model {
            LoadedModel::Encoder { tok, enc } => {
                let cap_len = if max_len == 0 {
                    enc.cfg.max_seq_len
                } else {
                    (max_len as usize).min(enc.cfg.max_seq_len)
                };
                let batch = match tok.pack_singles(strs, cap_len) {
                    Ok(b) => b,
                    Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
                };
                let mrl_opt = (mrl_dim != 0).then_some(dim);
                let embs = match enc.embed(&batch, mrl_opt) {
                    Ok(v) => v,
                    Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
                };
                dst.copy_from_slice(&embs);
                batch.flat_ids.len()
            }
            LoadedModel::Static(m) => {
                let cap_len = if max_len == 0 {
                    m.max_seq_len()
                } else {
                    (max_len as usize).min(m.max_seq_len())
                };
                match m.embed_into(strs, cap_len, dst) {
                    Ok(toks) => toks,
                    Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
                }
            }
            LoadedModel::StaticDan(m) => {
                let cap_len = if max_len == 0 {
                    m.max_seq_len()
                } else {
                    (max_len as usize).min(m.max_seq_len())
                };
                let eff_route = route_opt.unwrap_or_else(|| m.default_route());
                let mrl_opt = (mrl_dim != 0).then_some(dim);
                match m.embed_into(strs, eff_route, mrl_opt, cap_len, dst) {
                    Ok(toks) => toks,
                    Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
                }
            }
            LoadedModel::StaticSparse(_) => unreachable!("validado antes"),
        };

        if !out_total_tokens.is_null() {
            *out_total_tokens = total_tokens as u64;
        }
        ATLANTICO_OK
    }));
    res.unwrap_or_else(|_| {
        fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_embed_batch_routed",
        )
    })
}

/// Gera embedding esparso canonico (`indices` ordenados + `values`) para um texto UTF-8.
///
/// Escreve sempre `*out_nnz = nnz`. Se `out_cap < nnz`, retorna `ATLANTICO_ERR_BUFFER_TOO_SMALL`
/// sem escrever em `out_indices`/`out_values` (permite sondagem com `out_cap = 0` e ponteiros nulos).
///
/// # Safety
/// `handle`, `text` e `out_nnz` devem ser ponteiros validos. Quando `out_cap > 0` e `nnz > 0`,
/// `out_indices` e `out_values` devem apontar para buffers com pelo menos `out_cap` elementos.
/// `out_total_tokens` pode ser nulo.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn atlantico_embed_sparse(
    handle: *const AtlanticoHandle,
    text: *const c_char,
    route: u32,
    max_len: u32,
    out_indices: *mut u32,
    out_values: *mut f32,
    out_cap: usize,
    out_nnz: *mut usize,
    out_total_tokens: *mut u64,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle.is_null() || text.is_null() || out_nnz.is_null() {
            return fail(
                ATLANTICO_ERR_NULL,
                "ponteiro nulo em atlantico_embed_sparse",
            );
        }
        let s = match read_c_str(text, "text") {
            Ok(s) => s,
            Err((code, msg)) => return fail(code, &msg),
        };
        let sp_route = match route {
            ATLANTICO_ROUTE_DEFAULT | ATLANTICO_ROUTE_DOCUMENT => SparseRoute::Document,
            ATLANTICO_ROUTE_QUERY => SparseRoute::Query,
            other => {
                return fail(
                    ATLANTICO_ERR_INVALID_ARG,
                    &format!("route invalida: {other} (esperado 0=DEFAULT, 1=DOCUMENT, 2=QUERY)"),
                )
            }
        };
        let h = &*handle;
        let LoadedModel::StaticSparse(m) = &h.model else {
            return fail(
                ATLANTICO_ERR_INVALID_ARG,
                "atlantico_embed_sparse suportado apenas em modelos static-sparse",
            );
        };
        let (vec, toks) = match m.encode_one(s, sp_route, max_len as usize) {
            Ok(v) => v,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let nnz = vec.nnz();
        *out_nnz = nnz;
        if !out_total_tokens.is_null() {
            *out_total_tokens = toks as u64;
        }
        if out_cap < nnz {
            return fail(
                ATLANTICO_ERR_BUFFER_TOO_SMALL,
                &format!("out_cap={out_cap} insuficiente (necessario {nnz})"),
            );
        }
        if nnz > 0 {
            if out_indices.is_null() || out_values.is_null() {
                return fail(
                    ATLANTICO_ERR_NULL,
                    "out_indices/out_values nulos com nnz > 0",
                );
            }
            std::slice::from_raw_parts_mut(out_indices, nnz).copy_from_slice(&vec.indices);
            std::slice::from_raw_parts_mut(out_values, nnz).copy_from_slice(&vec.values);
        }
        ATLANTICO_OK
    }));
    res.unwrap_or_else(|_| {
        fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_embed_sparse",
        )
    })
}

/// Calcula scores de rerank para `n_docs` documentos em relacao a `query`.
///
/// # Safety
/// `handle`, `query`, `docs` (`n_docs` strings C validas) e `out_scores` (`out_cap` floats)
/// devem ser ponteiros validos. `out_total_tokens` pode ser nulo.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn atlantico_rerank(
    handle: *const AtlanticoHandle,
    query: *const c_char,
    docs: *const *const c_char,
    n_docs: usize,
    max_len: u32,
    out_scores: *mut f32,
    out_cap: usize,
    out_total_tokens: *mut u64,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle.is_null() || query.is_null() || docs.is_null() || out_scores.is_null() {
            return fail(ATLANTICO_ERR_NULL, "ponteiro nulo em atlantico_rerank");
        }
        if n_docs == 0 {
            return fail(ATLANTICO_ERR_INVALID_ARG, "n_docs deve ser >= 1");
        }
        if out_cap < n_docs {
            return fail(
                ATLANTICO_ERR_BUFFER_TOO_SMALL,
                &format!("out_cap={out_cap} insuficiente (necessario {n_docs})"),
            );
        }
        let h = &*handle;
        let LoadedModel::Encoder { tok, enc } = &h.model else {
            return fail(
                ATLANTICO_ERR_INVALID_ARG,
                "modelo static nao suporta rerank",
            );
        };
        let q = match read_c_str(query, "query") {
            Ok(s) => s,
            Err((code, msg)) => return fail(code, &msg),
        };
        let ptrs = std::slice::from_raw_parts(docs, n_docs);
        let mut pairs = Vec::with_capacity(n_docs);
        for (i, &p) in ptrs.iter().enumerate() {
            match read_c_str_indexed(p, "docs", i) {
                Ok(d) => pairs.push((q, d)),
                Err((code, msg)) => return fail(code, &msg),
            }
        }
        let cap_len = if max_len == 0 {
            enc.cfg.max_seq_len
        } else {
            (max_len as usize).min(enc.cfg.max_seq_len)
        };
        let batch = match tok.pack_pairs(&pairs, cap_len) {
            Ok(b) => b,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let scores = match enc.rerank(&batch) {
            Ok(v) => v,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let dst = std::slice::from_raw_parts_mut(out_scores, n_docs);
        dst.copy_from_slice(&scores);
        if !out_total_tokens.is_null() {
            *out_total_tokens = batch.flat_ids.len() as u64;
        }
        ATLANTICO_OK
    }));
    res.unwrap_or_else(|_| fail(ATLANTICO_ERR_PANIC, "panic interno em atlantico_rerank"))
}

unsafe fn read_u32s<'a>(
    ptr: *const u32,
    len: usize,
    name: &str,
) -> Result<&'a [u32], (i32, String)> {
    if ptr.is_null() {
        return Err((ATLANTICO_ERR_NULL, format!("ponteiro `{name}` nulo")));
    }
    if len == 0 {
        return Err((ATLANTICO_ERR_INVALID_ARG, format!("`{name}` vazio")));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

/// Executa redacao deterministica + reconciliacao opcional com spans neurais
/// e grava o JSON `atlantico-redact/1.0` (UTF-8, sem NUL final) em `out_buf`.
///
/// Convencao de sonda: passe `out_cap = 0` e `out_buf = NULL` para obter `out_len` exato
/// com retorno `ATLANTICO_ERR_BUFFER_TOO_SMALL`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_det_json(
    text: *const c_char,
    profile: u32,
    regions: u32,
    neural_spans_json: *const c_char,
    include_unmasked: u32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<i32, (i32, String)> {
            let texto = read_c_str(text, "text")?;
            let perfil = crate::redact::Perfil::from_u32(profile)
                .map_err(|e| (ATLANTICO_ERR_INVALID_ARG, e))?;
            let neurais = if neural_spans_json.is_null() {
                Vec::new()
            } else {
                let raw = read_c_str(neural_spans_json, "neural_spans_json")?;
                crate::redact::parsear_neurais_json(raw)
                    .map_err(|e| (ATLANTICO_ERR_INVALID_ARG, e))?
            };
            let saida =
                crate::redact::redigir(texto, perfil, regions, neurais, include_unmasked != 0);
            let json_str = crate::redact::serializar_json(&saida);
            let bytes = json_str.as_bytes();
            if !out_len.is_null() {
                *out_len = bytes.len();
            }
            if out_cap < bytes.len() {
                return Err((
                    ATLANTICO_ERR_BUFFER_TOO_SMALL,
                    format!(
                        "buffer insuficiente: necessario {} > cap {}",
                        bytes.len(),
                        out_cap
                    ),
                ));
            }
            if !bytes.is_empty() {
                if out_buf.is_null() {
                    return Err((ATLANTICO_ERR_NULL, "ponteiro `out_buf` nulo".to_string()));
                }
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
            }
            Ok(ATLANTICO_OK)
        },
    ));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => fail(code, &msg),
        Err(_) => fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_redact_det_json",
        ),
    }
}

/// Handle opaco de um modelo de redacao PII (`pii-modernbert-crf-v1`, ex.: Tatui-1).
pub struct AtlanticoRedactHandle {
    model: crate::redact::RedactModel,
}

/// Carrega um pacote de redacao PII (`atlantico.json`, `tokenizer.json`,
/// `model.safetensors` em `f32`, `q8_0` ou `q4_0`). `threads == 0` usa todos os nucleos.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_load(
    model_dir: *const c_char,
    threads: u32,
) -> *mut AtlanticoRedactHandle {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let dir_s = match read_c_str(model_dir, "model_dir") {
            Ok(s) => s,
            Err((_, msg)) => {
                set_last_error(&msg);
                return std::ptr::null_mut();
            }
        };
        match crate::redact::RedactModel::load(Path::new(dir_s), threads as usize) {
            Ok(model) => Box::into_raw(Box::new(AtlanticoRedactHandle { model })),
            Err(e) => {
                set_last_error(&e);
                std::ptr::null_mut()
            }
        }
    }));
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic interno em atlantico_redact_load");
            std::ptr::null_mut()
        }
    }
}

/// Libera um handle retornado por `atlantico_redact_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_free(handle: *mut AtlanticoRedactHandle) {
    if !handle.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(handle));
        }));
    }
}

/// Retorna o tamanho em bytes ocupado pelos pesos do modelo de redacao em memoria.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_weight_bytes(
    handle: *const AtlanticoRedactHandle,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    (*handle).model.weight_bytes()
}

/// Executa a pilha completa de redacao PII (tokenizer BPE + ModernBERT + CRF +
/// validadores deterministicos Rust + reconciliacao) e grava JSON `atlantico-redact/1.0`.
/// `use_calibration`: `1` aplica calibracao (`strict`/`balanced`), `0` usa `raw` (`T=1, bias=0`).
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_json(
    handle: *const AtlanticoRedactHandle,
    text: *const c_char,
    profile: u32,
    regions: u32,
    include_unmasked: u32,
    use_calibration: u32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<i32, (i32, String)> {
            if handle.is_null() {
                return Err((ATLANTICO_ERR_NULL, "handle redact nulo".to_string()));
            }
            let texto = read_c_str(text, "text")?;
            let perfil = crate::redact::Perfil::from_u32(profile)
                .map_err(|e| (ATLANTICO_ERR_INVALID_ARG, e))?;
            let saida = (*handle)
                .model
                .redigir_completo(
                    texto,
                    perfil,
                    regions,
                    include_unmasked != 0,
                    use_calibration != 0,
                )
                .map_err(|e| (ATLANTICO_ERR_RUNTIME, e))?;
            let json_str = crate::redact::serializar_json(&saida);
            let bytes = json_str.as_bytes();
            if !out_len.is_null() {
                *out_len = bytes.len();
            }
            if out_cap < bytes.len() {
                return Err((
                    ATLANTICO_ERR_BUFFER_TOO_SMALL,
                    format!(
                        "buffer insuficiente: necessario {} > cap {}",
                        bytes.len(),
                        out_cap
                    ),
                ));
            }
            if !bytes.is_empty() {
                if out_buf.is_null() {
                    return Err((ATLANTICO_ERR_NULL, "ponteiro `out_buf` nulo".to_string()));
                }
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
            }
            Ok(ATLANTICO_OK)
        },
    ));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => fail(code, &msg),
        Err(_) => fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_redact_json",
        ),
    }
}

/// Diagnostico/paridade: tokeniza `text` (sem `<bos>`/`<eos>`) e escreve `(ids, byte_starts, byte_ends)`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_tokenize(
    handle: *const AtlanticoRedactHandle,
    text: *const c_char,
    out_ids: *mut u32,
    out_starts: *mut usize,
    out_ends: *mut usize,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<i32, (i32, String)> {
            if handle.is_null() {
                return Err((ATLANTICO_ERR_NULL, "handle redact nulo".to_string()));
            }
            let texto = read_c_str(text, "text")?;
            let (ids, offs) = (*handle).model.tokenizer.encode_with_byte_offsets(texto);
            if !out_len.is_null() {
                *out_len = ids.len();
            }
            if out_cap < ids.len() {
                return Err((
                    ATLANTICO_ERR_BUFFER_TOO_SMALL,
                    format!("cap {} < {}", out_cap, ids.len()),
                ));
            }
            if !ids.is_empty() {
                if out_ids.is_null() || out_starts.is_null() || out_ends.is_null() {
                    return Err((ATLANTICO_ERR_NULL, "buffer de saida nulo".to_string()));
                }
                std::ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, ids.len());
                for (i, &(a, b)) in offs.iter().enumerate() {
                    *out_starts.add(i) = a;
                    *out_ends.add(i) = b;
                }
            }
            Ok(ATLANTICO_OK)
        },
    ));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => fail(code, &msg),
        Err(_) => fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_redact_tokenize",
        ),
    }
}

/// Diagnostico/paridade: executa forward sobre `input_ids` (ja com `<bos>`/`<eos>`)
/// e escreve as emissoes brutas `[L * num_tags]` em `out_emissions`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_redact_forward(
    handle: *const AtlanticoRedactHandle,
    input_ids: *const u32,
    seq_len: usize,
    out_emissions: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<i32, (i32, String)> {
            if handle.is_null() {
                return Err((ATLANTICO_ERR_NULL, "handle redact nulo".to_string()));
            }
            let ids = read_u32s(input_ids, seq_len, "input_ids")?;
            let em = (*handle)
                .model
                .forward_emissions(ids)
                .map_err(|e| (ATLANTICO_ERR_RUNTIME, e))?;
            if !out_len.is_null() {
                *out_len = em.len();
            }
            if out_cap < em.len() {
                return Err((
                    ATLANTICO_ERR_BUFFER_TOO_SMALL,
                    format!("cap {} < {}", out_cap, em.len()),
                ));
            }
            if !em.is_empty() {
                if out_emissions.is_null() {
                    return Err((
                        ATLANTICO_ERR_NULL,
                        "ponteiro `out_emissions` nulo".to_string(),
                    ));
                }
                std::ptr::copy_nonoverlapping(em.as_ptr(), out_emissions, em.len());
            }
            Ok(ATLANTICO_OK)
        },
    ));
    match res {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => fail(code, &msg),
        Err(_) => fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_redact_forward",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_v1() {
        assert_eq!(atlantico_abi_version(), 1);
    }

    #[test]
    fn null_and_invalid_arguments_report_errors_cleanly() {
        unsafe {
            assert!(atlantico_load(std::ptr::null(), ATLANTICO_DTYPE_Q8_0, 0).is_null());
            let err = CStr::from_ptr(atlantico_last_error()).to_str().unwrap();
            assert!(!err.is_empty());

            let bad = CString::new("/caminho/inexistente/atlantico").unwrap();
            assert!(atlantico_load(bad.as_ptr(), ATLANTICO_DTYPE_Q8_0, 0).is_null());
            assert_eq!(atlantico_model_mode(std::ptr::null()), 0);
            assert_eq!(atlantico_hidden_size(std::ptr::null()), 0);
            assert_eq!(atlantico_max_seq_len(std::ptr::null()), 0);
            assert_eq!(atlantico_has_rerank_head(std::ptr::null()), 0);
            assert_eq!(atlantico_weight_bytes(std::ptr::null()), 0);
            atlantico_free(std::ptr::null_mut());

            assert_eq!(
                atlantico_embed_batch(
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    0,
                    0,
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null_mut()
                ),
                ATLANTICO_ERR_NULL
            );
            assert_eq!(
                atlantico_embed_batch_routed(
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    ATLANTICO_ROUTE_QUERY,
                    0,
                    0,
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null_mut()
                ),
                ATLANTICO_ERR_NULL
            );
            assert_eq!(
                atlantico_rerank(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    0,
                    std::ptr::null_mut(),
                    1,
                    std::ptr::null_mut()
                ),
                ATLANTICO_ERR_NULL
            );
        }
    }

    #[test]
    fn capi_loads_and_embeds_static_models_when_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let t1 = CString::new("O Copom manteve a taxa Selic.").unwrap();
        let t2 = CString::new("Qual a jurisprudência do TCU?").unwrap();
        let ptrs = [t1.as_ptr(), t2.as_ptr()];

        let pit_dir = root.join("../dist/pititinga-1");
        if pit_dir.join("atlantico.json").exists() {
            unsafe {
                let cdir = CString::new(pit_dir.to_str().unwrap()).unwrap();
                assert!(atlantico_load_ex(
                    cdir.as_ptr(),
                    ATLANTICO_DTYPE_Q8_0,
                    2,
                    ATLANTICO_DEVICE_METAL
                )
                .is_null());

                let h =
                    atlantico_load_ex(cdir.as_ptr(), ATLANTICO_DTYPE_Q8_0, 2, ATLANTICO_DEVICE_CPU);
                assert!(!h.is_null(), "falha ao carregar pititinga-1");
                assert_eq!(atlantico_model_mode(h), ATLANTICO_MODE_STATIC);
                assert_eq!(atlantico_hidden_size(h), 384);
                assert_eq!(atlantico_has_rerank_head(h), 0);
                assert!(atlantico_weight_bytes(h) > 0);

                let mut buf = vec![-99.0f32; 2 * 384];
                let mut toks = 0u64;
                assert_eq!(
                    atlantico_embed_batch(
                        h,
                        ptrs.as_ptr(),
                        2,
                        0,
                        0,
                        buf.as_mut_ptr(),
                        buf.len(),
                        &mut toks
                    ),
                    ATLANTICO_OK
                );
                assert!(toks > 0);
                for chunk in buf.chunks_exact(384) {
                    let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
                }

                // Rota explicita e rerank devem falhar em static
                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_QUERY,
                        0,
                        0,
                        buf.as_mut_ptr(),
                        buf.len(),
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_ERR_INVALID_ARG
                );
                let mut scores = [0.0f32; 2];
                assert_eq!(
                    atlantico_rerank(
                        h,
                        t2.as_ptr(),
                        ptrs.as_ptr(),
                        2,
                        0,
                        scores.as_mut_ptr(),
                        scores.len(),
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_ERR_INVALID_ARG
                );
                atlantico_free(h);
            }
        }

        let sar_dir = root.join("../dist/sardinha-1");
        if sar_dir.join("atlantico.json").exists() {
            unsafe {
                let cdir = CString::new(sar_dir.to_str().unwrap()).unwrap();
                let h = atlantico_load(cdir.as_ptr(), ATLANTICO_DTYPE_Q8_0, 2);
                assert!(!h.is_null(), "falha ao carregar sardinha-1");
                assert_eq!(atlantico_model_mode(h), ATLANTICO_MODE_STATIC_DAN);
                assert_eq!(atlantico_hidden_size(h), 768);
                assert_eq!(atlantico_max_seq_len(h), 8192);
                assert_eq!(atlantico_has_rerank_head(h), 0);

                let mut doc = vec![0.0f32; 2 * 768];
                let mut qry = vec![0.0f32; 2 * 768];
                let mut qry_mrl = vec![0.0f32; 2 * 256];
                let mut toks_d = 0u64;
                let mut toks_q = 0u64;
                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_DOCUMENT,
                        0,
                        0,
                        doc.as_mut_ptr(),
                        doc.len(),
                        &mut toks_d
                    ),
                    ATLANTICO_OK
                );
                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_QUERY,
                        768,
                        0,
                        qry.as_mut_ptr(),
                        qry.len(),
                        &mut toks_q
                    ),
                    ATLANTICO_OK
                );
                assert_eq!(toks_d, toks_q);
                let diff = doc
                    .iter()
                    .zip(&qry)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff > 1e-2, "document == query via C ABI");

                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_QUERY,
                        256,
                        0,
                        qry_mrl.as_mut_ptr(),
                        qry_mrl.len(),
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_OK
                );
                for chunk in qry_mrl.chunks_exact(256) {
                    let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
                }

                // Buffer pequeno e MRL invalido
                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_QUERY,
                        256,
                        0,
                        qry_mrl.as_mut_ptr(),
                        100,
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_ERR_BUFFER_TOO_SMALL
                );
                assert_eq!(
                    atlantico_embed_batch_routed(
                        h,
                        ptrs.as_ptr(),
                        2,
                        ATLANTICO_ROUTE_QUERY,
                        128,
                        0,
                        qry_mrl.as_mut_ptr(),
                        qry_mrl.len(),
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_ERR_INVALID_ARG
                );
                atlantico_free(h);
            }
        }

        let sp_dir = root.join("../dist/ambore-1");
        if sp_dir.join("atlantico.json").exists() {
            unsafe {
                let cdir = CString::new(sp_dir.to_str().unwrap()).unwrap();
                let h = atlantico_load(cdir.as_ptr(), ATLANTICO_DTYPE_F32, 2);
                assert!(!h.is_null(), "falha ao carregar ambore-1");
                assert_eq!(atlantico_model_mode(h), ATLANTICO_MODE_STATIC_SPARSE);
                assert_eq!(atlantico_hidden_size(h), 32_768);
                assert_eq!(atlantico_max_seq_len(h), 2048);
                assert_eq!(atlantico_has_rerank_head(h), 0);
                assert!(atlantico_weight_bytes(h) > 0);

                // Sonda com out_cap=0 retorna BUFFER_TOO_SMALL e preenche nnz real
                let mut nnz = 0usize;
                let mut toks = 0u64;
                assert_eq!(
                    atlantico_embed_sparse(
                        h,
                        t1.as_ptr(),
                        ATLANTICO_ROUTE_DOCUMENT,
                        0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                        &mut nnz,
                        &mut toks
                    ),
                    ATLANTICO_ERR_BUFFER_TOO_SMALL
                );
                assert!(nnz > 0 && toks > 0);

                let mut idx = vec![0u32; nnz];
                let mut val = vec![0.0f32; nnz];
                let mut nnz2 = 0usize;
                assert_eq!(
                    atlantico_embed_sparse(
                        h,
                        t1.as_ptr(),
                        ATLANTICO_ROUTE_DOCUMENT,
                        0,
                        idx.as_mut_ptr(),
                        val.as_mut_ptr(),
                        nnz,
                        &mut nnz2,
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_OK
                );
                assert_eq!(nnz2, nnz);
                assert!(idx.windows(2).all(|w| w[0] < w[1]));
                assert!(val.iter().all(|&v| v.is_finite() && v > 0.0));

                // Query route e rejeicao em embed denso
                let mut q_idx = vec![0u32; 64];
                let mut q_val = vec![0.0f32; 64];
                let mut q_nnz = 0usize;
                assert_eq!(
                    atlantico_embed_sparse(
                        h,
                        t2.as_ptr(),
                        ATLANTICO_ROUTE_QUERY,
                        0,
                        q_idx.as_mut_ptr(),
                        q_val.as_mut_ptr(),
                        q_idx.len(),
                        &mut q_nnz,
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_OK
                );
                assert!(q_nnz > 0);

                let mut dummy = [0.0f32; 16];
                assert_eq!(
                    atlantico_embed_batch(
                        h,
                        ptrs.as_ptr(),
                        1,
                        0,
                        0,
                        dummy.as_mut_ptr(),
                        dummy.len(),
                        std::ptr::null_mut()
                    ),
                    ATLANTICO_ERR_INVALID_ARG
                );
                atlantico_free(h);
            }
        }
    }
}
