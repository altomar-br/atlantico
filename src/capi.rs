//! C ABI minima do runtime `atlantico` (`include/atlantico.h`, ABI v1).
//!
//! Todos os pontos de entrada capturam panics (`catch_unwind`), validam ponteiros/capacidades
//! e registram erros detalhados em buffer thread-local consultavel via `atlantico_last_error()`.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;

use crate::config::ModelMode;
use crate::cpu::CpuInfo;
use crate::model::{validate_mrl_dim, Device, Encoder};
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

/// Handle opaco exposto pela C ABI (`atlantico_handle_t`).
pub struct AtlanticoHandle {
    tok: Tokenizer,
    enc: Encoder,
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

#[no_mangle]
pub extern "C" fn atlantico_abi_version() -> u32 {
    ABI_VERSION
}

/// Retorna a ultima mensagem de erro da thread atual (valida ate a proxima chamada FFI nesta thread).
#[no_mangle]
pub extern "C" fn atlantico_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Carrega um diretorio exportado (`config.json` + `model.safetensors`) em CPU.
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
        let tok = match Tokenizer::embedded() {
            Ok(t) => t,
            Err(e) => {
                set_last_error(&format!("falha ao carregar tokenizer embutido: {e}"));
                return std::ptr::null_mut();
            }
        };
        match Encoder::load_with_device(Path::new(dir), dt, n_threads, dev) {
            Ok(enc) => {
                let device_name = CString::new(enc.device_name().replace('\0', " "))
                    .unwrap_or_else(|_| CString::new("cpu").unwrap());
                Box::into_raw(Box::new(AtlanticoHandle {
                    tok,
                    enc,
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

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_hidden_size(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).enc.cfg.hidden_size as u32
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_max_seq_len(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    (*handle).enc.cfg.max_seq_len as u32
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_has_rerank_head(handle: *const AtlanticoHandle) -> u32 {
    if handle.is_null() {
        return 0;
    }
    u32::from((*handle).enc.cfg.mode == ModelMode::Reranker)
}

/// # Safety
/// `handle` deve ser nulo ou um ponteiro valido de `atlantico_load`.
#[no_mangle]
pub unsafe extern "C" fn atlantico_weight_bytes(handle: *const AtlanticoHandle) -> u64 {
    if handle.is_null() {
        return 0;
    }
    (*handle).enc.weight_bytes() as u64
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

/// Gera embeddings `mean + L2` (com truncamento MRL opcional) para `n_texts` textos UTF-8.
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
    clear_last_error();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle.is_null() || texts.is_null() || out_buf.is_null() {
            return fail(ATLANTICO_ERR_NULL, "ponteiro nulo em atlantico_embed_batch");
        }
        if n_texts == 0 {
            return fail(ATLANTICO_ERR_INVALID_ARG, "n_texts deve ser >= 1");
        }
        let h = &*handle;
        let dim = if mrl_dim == 0 {
            h.enc.cfg.hidden_size
        } else {
            match validate_mrl_dim(&h.enc.cfg, mrl_dim as usize) {
                Ok(d) => d,
                Err(e) => return fail(ATLANTICO_ERR_INVALID_ARG, &e),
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

        let ptrs = std::slice::from_raw_parts(texts, n_texts);
        let mut strs = Vec::with_capacity(n_texts);
        for (i, &p) in ptrs.iter().enumerate() {
            match read_c_str(p, &format!("texts[{i}]")) {
                Ok(s) => strs.push(s),
                Err((code, msg)) => return fail(code, &msg),
            }
        }
        let cap_len = if max_len == 0 {
            h.enc.cfg.max_seq_len
        } else {
            (max_len as usize).min(h.enc.cfg.max_seq_len)
        };
        let batch = match h.tok.pack_singles(&strs, cap_len) {
            Ok(b) => b,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let mrl_opt = (mrl_dim != 0).then_some(dim);
        let embs = match h.enc.embed(&batch, mrl_opt) {
            Ok(v) => v,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let dst = std::slice::from_raw_parts_mut(out_buf, need);
        dst.copy_from_slice(&embs);
        if !out_total_tokens.is_null() {
            *out_total_tokens = batch.flat_ids.len() as u64;
        }
        ATLANTICO_OK
    }));
    res.unwrap_or_else(|_| {
        fail(
            ATLANTICO_ERR_PANIC,
            "panic interno em atlantico_embed_batch",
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
        let q = match read_c_str(query, "query") {
            Ok(s) => s,
            Err((code, msg)) => return fail(code, &msg),
        };
        let ptrs = std::slice::from_raw_parts(docs, n_docs);
        let mut pairs = Vec::with_capacity(n_docs);
        for (i, &p) in ptrs.iter().enumerate() {
            match read_c_str(p, &format!("docs[{i}]")) {
                Ok(d) => pairs.push((q, d)),
                Err((code, msg)) => return fail(code, &msg),
            }
        }
        let cap_len = if max_len == 0 {
            h.enc.cfg.max_seq_len
        } else {
            (max_len as usize).min(h.enc.cfg.max_seq_len)
        };
        let batch = match h.tok.pack_pairs(&pairs, cap_len) {
            Ok(b) => b,
            Err(e) => return fail(ATLANTICO_ERR_RUNTIME, &e),
        };
        let scores = match h.enc.rerank(&batch) {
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
}
