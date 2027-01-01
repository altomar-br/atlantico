//! Interface C ABI minima para WebAssembly (`wasm32-unknown-unknown`), sem crates externos.
//!
//! Convencao de retorno:
//! - `load_*`: retorna handle opaco nao-nulo em caso de sucesso, ou `0` em erro (consulte `last_error_*`).
//! - `embed_*`: retorna `>= 0` (nnz no esparso, dim no denso), `-2` se o buffer de saida for menor
//!   que o necessario, ou `-1` em erro geral.

use std::alloc::{self, Layout};
use std::mem::align_of;
use std::ptr;
use std::sync::Mutex;

use crate::static_model::StaticModel;
use crate::static_sparse::{SparseRoute, StaticSparseModel};

const WASM_ALIGN: usize = 8;
const ERR_GENERAL: i32 = -1;
const ERR_BUFFER_TOO_SMALL: i32 = -2;

static LAST_ERROR: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn set_error(msg: impl AsRef<str>) {
    if let Ok(mut buf) = LAST_ERROR.lock() {
        buf.clear();
        buf.extend_from_slice(msg.as_ref().as_bytes());
    }
}

fn clear_error() {
    if let Ok(mut buf) = LAST_ERROR.lock() {
        buf.clear();
    }
}

unsafe fn read_bytes<'a>(ptr: *const u8, len: usize, label: &str) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("{label}: ponteiro nulo com tamanho {len}"));
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

unsafe fn read_str<'a>(ptr: *const u8, len: usize, label: &str) -> Result<&'a str, String> {
    let bytes = read_bytes(ptr, len, label)?;
    std::str::from_utf8(bytes).map_err(|_| format!("{label}: texto nao e UTF-8 valido"))
}

unsafe fn write_slice_mut<'a, T>(
    ptr: *mut T,
    len: usize,
    label: &str,
) -> Result<&'a mut [T], String> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(format!("{label}: buffer de saida nulo"));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(format!("{label}: buffer de saida desalinhado"));
    }
    Ok(std::slice::from_raw_parts_mut(ptr, len))
}

/// Aloca `len` bytes alinhados em 8 bytes na memoria linear WASM. Retorna null se `len == 0` ou OOM.
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, WASM_ALIGN) else {
        set_error("alloc: tamanho invalido");
        return ptr::null_mut();
    };
    // SAFETY: `layout.size() > 0` e alinhamento e potencia de 2.
    let p = unsafe { alloc::alloc(layout) };
    if p.is_null() {
        set_error("alloc: memoria insuficiente");
    }
    p
}

/// Libera um bloco previamente alocado por `alloc(len)`.
///
/// # Safety
/// `ptr` e `len` devem corresponder a uma alocacao ativa produzida por `alloc(len)`.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, WASM_ALIGN) {
        // SAFETY: contrato exige que `ptr` e `len` tenham vindo de `alloc(len)`.
        unsafe { alloc::dealloc(ptr, layout) };
    }
}

/// Tamanho em bytes da ultima mensagem de erro UTF-8.
#[no_mangle]
pub extern "C" fn last_error_len() -> usize {
    LAST_ERROR.lock().map(|b| b.len()).unwrap_or(0)
}

/// Copia ate `out_cap` bytes da ultima mensagem de erro UTF-8 para `out_ptr`.
///
/// # Safety
/// `out_ptr` deve apontar para uma regiao gravavel de pelo menos `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn last_error_copy(out_ptr: *mut u8, out_cap: usize) -> usize {
    if out_ptr.is_null() || out_cap == 0 {
        return 0;
    }
    let Ok(buf) = LAST_ERROR.lock() else {
        return 0;
    };
    let n = buf.len().min(out_cap);
    // SAFETY: `out_ptr` valido para escrita de `n <= out_cap` bytes pelo contrato do chamador.
    unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), out_ptr, n) };
    n
}

/// Carrega um modelo esparso (`static-sparse-v1`, ex.: Amborê-1) a partir de buffers em memoria.
///
/// # Safety
/// Os ponteiros de entrada devem ser validos pelos respectivos tamanhos durante a chamada.
#[no_mangle]
pub unsafe extern "C" fn load_sparse(
    cfg_ptr: *const u8,
    cfg_len: usize,
    tok_ptr: *const u8,
    tok_len: usize,
    weights_ptr: *const u8,
    weights_len: usize,
) -> usize {
    clear_error();
    let res = (|| -> Result<StaticSparseModel, String> {
        // SAFETY: chamador garante fatias validas durante a chamada `load_sparse`.
        let cfg = unsafe { read_str(cfg_ptr, cfg_len, "cfg")? };
        let tok = unsafe { read_str(tok_ptr, tok_len, "tokenizer")? };
        let weights = unsafe { read_bytes(weights_ptr, weights_len, "weights")? };
        StaticSparseModel::from_bytes(cfg, tok, weights, 1)
    })();
    match res {
        Ok(model) => Box::into_raw(Box::new(model)) as usize,
        Err(e) => {
            set_error(e);
            0
        }
    }
}

/// Libera um modelo esparso criado por `load_sparse`.
///
/// # Safety
/// `handle` deve ser `0` ou um ponteiro ativo retornado por `load_sparse` ainda nao liberado.
#[no_mangle]
pub unsafe extern "C" fn free_sparse(handle: usize) {
    if handle != 0 {
        // SAFETY: `handle` deve ter sido produzido por `load_sparse` e ainda nao liberado.
        unsafe { drop(Box::from_raw(handle as *mut StaticSparseModel)) };
    }
}

/// Retorna o tamanho do vocabulario do modelo esparso (`0` se handle nulo).
///
/// # Safety
/// `handle` deve ser `0` ou um ponteiro ativo retornado por `load_sparse`.
#[no_mangle]
pub unsafe extern "C" fn sparse_vocab_size(handle: usize) -> usize {
    if handle == 0 {
        return 0;
    }
    // SAFETY: `handle` e um ponteiro valido para `StaticSparseModel`.
    unsafe { (*(handle as *const StaticSparseModel)).vocab_size() }
}

/// Codifica um texto no modelo esparso (`route`: `0` = document, `1` = query).
/// Escreve pares ordenados `(indices, values)` nos buffers de saida e retorna `nnz`.
///
/// # Safety
/// `handle` deve ser valido; `text_ptr` valido por `text_len` bytes; `out_idx_ptr` e `out_val_ptr`
/// alinhados e gravaveis para pelo menos `out_cap` elementos.
#[no_mangle]
pub unsafe extern "C" fn embed_sparse(
    handle: usize,
    route: u32,
    text_ptr: *const u8,
    text_len: usize,
    max_len: usize,
    out_idx_ptr: *mut u32,
    out_val_ptr: *mut f32,
    out_cap: usize,
) -> i32 {
    clear_error();
    if handle == 0 {
        set_error("embed_sparse: handle nulo");
        return ERR_GENERAL;
    }
    let route = match route {
        0 => SparseRoute::Document,
        1 => SparseRoute::Query,
        other => {
            set_error(format!(
                "embed_sparse: route {other} invalido (use 0=document ou 1=query)"
            ));
            return ERR_GENERAL;
        }
    };
    // SAFETY: `handle` aponta para `StaticSparseModel` vivo; `text_ptr` e valido por `text_len`.
    let model = unsafe { &*(handle as *const StaticSparseModel) };
    let text = match unsafe { read_str(text_ptr, text_len, "text") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let (vec, _) = match model.encode_one(text, route, max_len) {
        Ok(v) => v,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let nnz = vec.nnz();
    if nnz > out_cap {
        set_error(format!(
            "embed_sparse: buffer insuficiente (nnz={nnz} > cap={out_cap})"
        ));
        return ERR_BUFFER_TOO_SMALL;
    }
    if nnz == 0 {
        return 0;
    }
    // SAFETY: chamador garante buffers alinhados de ao menos `out_cap >= nnz` elementos.
    let out_idx = match unsafe { write_slice_mut(out_idx_ptr, nnz, "out_idx") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let out_val = match unsafe { write_slice_mut(out_val_ptr, nnz, "out_val") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    out_idx.copy_from_slice(&vec.indices);
    out_val.copy_from_slice(&vec.values);
    nnz as i32
}

/// Carrega um modelo denso estatico (`static-embedding-v1`, ex.: Pititinga-1) de memoria.
/// `fmt_len == 0` usa `weights_format` do `atlantico.json`; caso contrario sobrescreve (`int4`, `int8`, `f32`, `int2`).
///
/// # Safety
/// Todos os ponteiros de entrada devem ser validos pelos respectivos tamanhos durante a chamada.
#[no_mangle]
pub unsafe extern "C" fn load_dense(
    cfg_ptr: *const u8,
    cfg_len: usize,
    tok_ptr: *const u8,
    tok_len: usize,
    weights_ptr: *const u8,
    weights_len: usize,
    fmt_ptr: *const u8,
    fmt_len: usize,
) -> usize {
    clear_error();
    let res = (|| -> Result<StaticModel, String> {
        // SAFETY: chamador garante fatias validas durante a chamada `load_dense`.
        let cfg = unsafe { read_str(cfg_ptr, cfg_len, "cfg")? };
        let tok = unsafe { read_str(tok_ptr, tok_len, "tokenizer")? };
        let weights = unsafe { read_bytes(weights_ptr, weights_len, "weights")? };
        let fmt = if fmt_len == 0 || fmt_ptr.is_null() {
            None
        } else {
            Some(unsafe { read_str(fmt_ptr, fmt_len, "format")? })
        };
        StaticModel::from_bytes_with_format(cfg, tok, weights, fmt, 1)
    })();
    match res {
        Ok(model) => Box::into_raw(Box::new(model)) as usize,
        Err(e) => {
            set_error(e);
            0
        }
    }
}

/// Libera um modelo denso criado por `load_dense`.
///
/// # Safety
/// `handle` deve ser `0` ou um ponteiro ativo retornado por `load_dense` ainda nao liberado.
#[no_mangle]
pub unsafe extern "C" fn free_dense(handle: usize) {
    if handle != 0 {
        // SAFETY: `handle` deve ter sido produzido por `load_dense` e ainda nao liberado.
        unsafe { drop(Box::from_raw(handle as *mut StaticModel)) };
    }
}

/// Retorna a dimensao de saida do modelo denso (`0` se handle nulo).
///
/// # Safety
/// `handle` deve ser `0` ou um ponteiro ativo retornado por `load_dense`.
#[no_mangle]
pub unsafe extern "C" fn dense_dim(handle: usize) -> usize {
    if handle == 0 {
        return 0;
    }
    // SAFETY: `handle` e um ponteiro valido para `StaticModel`.
    unsafe { (*(handle as *const StaticModel)).dim() }
}

/// Codifica um texto no modelo denso e escreve `dim` floats L2-normalizados em `out_ptr`.
///
/// # Safety
/// `handle` deve ser valido; `text_ptr` valido por `text_len` bytes; `out_ptr` alinhado e
/// gravavel para pelo menos `out_cap` floats.
#[no_mangle]
pub unsafe extern "C" fn embed_dense(
    handle: usize,
    text_ptr: *const u8,
    text_len: usize,
    max_len: usize,
    out_ptr: *mut f32,
    out_cap: usize,
) -> i32 {
    clear_error();
    if handle == 0 {
        set_error("embed_dense: handle nulo");
        return ERR_GENERAL;
    }
    // SAFETY: `handle` aponta para `StaticModel` vivo.
    let model = unsafe { &*(handle as *const StaticModel) };
    let dim = model.dim();
    if out_cap < dim {
        set_error(format!(
            "embed_dense: buffer insuficiente (dim={dim} > cap={out_cap})"
        ));
        return ERR_BUFFER_TOO_SMALL;
    }
    let text = match unsafe { read_str(text_ptr, text_len, "text") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let out = match unsafe { write_slice_mut(out_ptr, dim, "out") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    if let Err(e) = model.embed_into(&[text], max_len, out) {
        set_error(e);
        return ERR_GENERAL;
    }
    dim as i32
}

/// Redacao PII em WebAssembly (`atlantico-redact/1.0`):
/// retorna tamanho em bytes do JSON gravado em `out_ptr`,
/// `-2` se `out_cap` for insuficiente (consulte `redact_last_out_len()`), ou `-1` em erro.
static REDACT_LAST_LEN: Mutex<usize> = Mutex::new(0);

#[no_mangle]
pub extern "C" fn redact_last_out_len() -> usize {
    REDACT_LAST_LEN.lock().map(|v| *v).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn redact_det_json(
    text_ptr: *const u8,
    text_len: usize,
    profile: u32,
    regions: u32,
    neural_ptr: *const u8,
    neural_len: usize,
    include_unmasked: u32,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    clear_error();
    let text = match unsafe { read_str(text_ptr, text_len, "text") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let perfil = match crate::redact::Perfil::from_u32(profile) {
        Ok(p) => p,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let neurais = if neural_len == 0 || neural_ptr.is_null() {
        Vec::new()
    } else {
        match unsafe { read_str(neural_ptr, neural_len, "neural_spans_json") }
            .and_then(crate::redact::parsear_neurais_json)
        {
            Ok(v) => v,
            Err(e) => {
                set_error(e);
                return ERR_GENERAL;
            }
        }
    };
    let saida = crate::redact::redigir(text, perfil, regions, neurais, include_unmasked != 0);
    let json_str = crate::redact::serializar_json(&saida);
    let bytes = json_str.as_bytes();
    if let Ok(mut slot) = REDACT_LAST_LEN.lock() {
        *slot = bytes.len();
    }
    if out_cap < bytes.len() {
        set_error(format!(
            "redact_det_json: buffer insuficiente ({} > {})",
            bytes.len(),
            out_cap
        ));
        return ERR_BUFFER_TOO_SMALL;
    }
    let out = match unsafe { write_slice_mut(out_ptr, bytes.len(), "out") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    out.copy_from_slice(bytes);
    bytes.len() as i32
}

/// Carrega um modelo neural de redacao PII (`atlantico.json`, `tokenizer.json`,
/// `model.safetensors`, ex.: Tatui-1) a partir de buffers em memoria linear WASM.
/// Retorna handle opaco nao-nulo em sucesso ou `0` em erro.
#[no_mangle]
pub unsafe extern "C" fn load_redact(
    cfg_ptr: *const u8,
    cfg_len: usize,
    tok_ptr: *const u8,
    tok_len: usize,
    weights_ptr: *const u8,
    weights_len: usize,
) -> usize {
    clear_error();
    let res = (|| -> Result<crate::redact::RedactModel, String> {
        let cfg = unsafe { read_str(cfg_ptr, cfg_len, "cfg")? };
        let tok = unsafe { read_str(tok_ptr, tok_len, "tokenizer")? };
        let weights = unsafe { read_bytes(weights_ptr, weights_len, "weights")? };
        crate::redact::RedactModel::from_bytes(cfg, tok, weights, 1)
    })();
    match res {
        Ok(model) => Box::into_raw(Box::new(model)) as usize,
        Err(e) => {
            set_error(e);
            0
        }
    }
}

/// Libera um modelo criado por `load_redact`.
#[no_mangle]
pub unsafe extern "C" fn free_redact(handle: usize) {
    if handle != 0 {
        unsafe { drop(Box::from_raw(handle as *mut crate::redact::RedactModel)) };
    }
}

/// Executa a pilha completa de redacao PII (tokenizer + ModernBERT + CRF +
/// validadores deterministicos + reconciliacao) em WebAssembly e grava JSON `atlantico-redact/1.0`.
#[no_mangle]
pub unsafe extern "C" fn redact_json(
    handle: usize,
    text_ptr: *const u8,
    text_len: usize,
    profile: u32,
    regions: u32,
    include_unmasked: u32,
    use_calibration: u32,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    clear_error();
    if handle == 0 {
        set_error("redact_json: handle nulo");
        return ERR_GENERAL;
    }
    let model = unsafe { &*(handle as *const crate::redact::RedactModel) };
    let text = match unsafe { read_str(text_ptr, text_len, "text") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let perfil = match crate::redact::Perfil::from_u32(profile) {
        Ok(p) => p,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let saida = match model.redigir_completo(
        text,
        perfil,
        regions,
        include_unmasked != 0,
        use_calibration != 0,
    ) {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    let json_str = crate::redact::serializar_json(&saida);
    let bytes = json_str.as_bytes();
    if let Ok(mut slot) = REDACT_LAST_LEN.lock() {
        *slot = bytes.len();
    }
    if out_cap < bytes.len() {
        set_error(format!(
            "redact_json: buffer insuficiente ({} > {})",
            bytes.len(),
            out_cap
        ));
        return ERR_BUFFER_TOO_SMALL;
    }
    let out = match unsafe { write_slice_mut(out_ptr, bytes.len(), "out") } {
        Ok(s) => s,
        Err(e) => {
            set_error(e);
            return ERR_GENERAL;
        }
    };
    out.copy_from_slice(bytes);
    bytes.len() as i32
}
