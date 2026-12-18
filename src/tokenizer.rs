//! Tokenizers BPE da família: Aratu-49k no encoder e Sururu-32k no static.
//! ByteLevel, NFC e empacotamento varlen 1D sem padding.
//!
//! Reproduz `tokenizers` (HF): added tokens (match leftmost-longest no texto cru)
//! -> NFC -> `pretok::split` -> ByteLevel -> BPE.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use unicode_normalization::{is_nfc, UnicodeNormalization};

use crate::json::{self, Value};
use crate::pretok;

pub const CLS_ID: u32 = 49_152;
pub const SEP_ID: u32 = 49_153;
pub const MASK_ID: u32 = 49_154;
pub const VOCAB_REAL: usize = 49_155;
pub const VOCAB_MATRIX: usize = 49_280;
pub const MAX_SEQ_LEN: usize = 8_192;

const ENCODER_SPECIALS: &[(&str, u32)] =
    &[("[CLS]", CLS_ID), ("[SEP]", SEP_ID), ("[MASK]", MASK_ID)];
const STATIC_SPECIALS: &[(&str, u32)] = &[("<|pad|>", 1)];

/// Contrato do tokenizador: vocabulário e especiais obrigatórios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// `altomar-br/aratu-ptbr-49k`: `[CLS]/[SEP]/[MASK]` e wrap de especiais.
    Encoder49k,
    /// `altomar-br/sururu-ptbr-32k`: `<|pad|>=1` e sem wrap de `[CLS]/[SEP]`.
    Static32k,
}

impl TokenizerKind {
    fn vocab_real(self) -> usize {
        match self {
            Self::Encoder49k => VOCAB_REAL,
            Self::Static32k => 32_768,
        }
    }

    fn required_specials(self) -> &'static [(&'static str, u32)] {
        match self {
            Self::Encoder49k => ENCODER_SPECIALS,
            Self::Static32k => STATIC_SPECIALS,
        }
    }

    fn wraps_specials(self) -> bool {
        match self {
            Self::Encoder49k => true,
            Self::Static32k => false,
        }
    }

    /// Valida vocabulário observado e especiais obrigatórios.
    fn validate(self, vocab_size: usize, added: &[(String, u32)]) -> Result<(), String> {
        if vocab_size != self.vocab_real() {
            return Err(format!(
                "vocabulario {vocab_size} != {} esperado para {self:?}",
                self.vocab_real()
            ));
        }
        for (content, id) in self.required_specials() {
            if !added.iter().any(|(c, i)| c == content && *i == *id) {
                return Err(format!("added token `{content}` com id {id} ausente"));
            }
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
const EMBEDDED_JSON: &str = include_str!("../assets/aratu-49k-tokenizer.json");

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBatch {
    pub flat_ids: Vec<u32>,
    pub cu_seqlens: Vec<u32>,
    pub pos: Vec<u32>,
}

impl PackedBatch {
    /// Empacota sequencias ja tokenizadas em 1D contiguo + `cu_seqlens` + `pos` (0..L_i).
    pub fn from_sequences(seqs: &[Vec<u32>], max_seq_len: usize) -> Result<Self, String> {
        if seqs.is_empty() {
            return Err("lote vazio: informe ao menos 1 sequencia".to_string());
        }
        let total_len: usize = seqs.iter().map(Vec::len).sum();
        let mut flat_ids = Vec::with_capacity(total_len);
        let mut cu_seqlens = Vec::with_capacity(seqs.len() + 1);
        let mut pos = Vec::with_capacity(total_len);
        cu_seqlens.push(0);

        for (idx, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                return Err(format!("sequencia {idx} vazia"));
            }
            if seq.len() > max_seq_len {
                return Err(format!(
                    "sequencia {idx} excede max_seq_len ({} > {max_seq_len})",
                    seq.len()
                ));
            }
            flat_ids.extend_from_slice(seq);
            pos.extend(0..seq.len() as u32);
            cu_seqlens.push(flat_ids.len() as u32);
        }

        Ok(Self {
            flat_ids,
            cu_seqlens,
            pos,
        })
    }

    pub fn num_sequences(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }
}

/// Par de ids adjacentes -> (rank da merge, id resultante) em tabela aberta FxHash.
#[derive(Clone, Copy, Debug)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged: u32,
}

#[derive(Debug)]
struct MergeTable {
    slots: Vec<MergeSlot>,
    shift: u32,
    mask: usize,
}

impl MergeTable {
    fn with_capacity(entries: usize) -> Self {
        let cap = (entries.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![
                MergeSlot {
                    key: u64::MAX,
                    rank: 0,
                    merged: 0,
                };
                cap
            ],
            shift: 64 - cap.trailing_zeros(),
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn pack(a: u32, b: u32) -> u64 {
        ((a as u64) << 32) | (b as u64)
    }

    #[inline(always)]
    fn slot_index(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    fn insert(&mut self, a: u32, b: u32, rank: u32, merged: u32) {
        let key = Self::pack(a, b);
        let mut idx = self.slot_index(key);
        loop {
            let s = &mut self.slots[idx];
            if s.key == u64::MAX || s.key == key {
                s.key = key;
                s.rank = rank;
                s.merged = merged;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = Self::pack(a, b);
        let mut idx = self.slot_index(key);
        loop {
            let s = self.slots[idx];
            if s.key == key {
                return Some((s.rank, s.merged));
            }
            if s.key == u64::MAX {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Hash rapido de bytes (word-at-a-time + avalancha final) para a tabela direta do vocabulario.
#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0x517c_c1b7_2722_0a95;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    for &b in chunks.remainder() {
        h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[derive(Clone, Copy, Debug)]
struct PieceSlot {
    hash: u32,
    off: u32,
    id: u32,
    len: u16,
    _pad: u16,
}

/// Tabela read-only de pecas cujo BPE exato produz um unico token `[id]`.
#[derive(Debug)]
struct PieceTable {
    slots: Vec<PieceSlot>,
    bytes: Vec<u8>,
    mask: usize,
    count: usize,
}

impl PieceTable {
    fn with_capacity(entries: usize, est_bytes: usize) -> Self {
        let cap = (entries.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![
                PieceSlot {
                    hash: 0,
                    off: 0,
                    id: 0,
                    len: 0,
                    _pad: 0,
                };
                cap
            ],
            bytes: Vec::with_capacity(est_bytes),
            mask: cap - 1,
            count: 0,
        }
    }

    fn insert(&mut self, piece: &[u8], id: u32) {
        let plen = piece.len();
        if plen < 2 || plen > u16::MAX as usize {
            return;
        }
        let h = hash_bytes(piece);
        let tag = (h >> 32) as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s.len == 0 {
                let off = self.bytes.len() as u32;
                self.bytes.extend_from_slice(piece);
                self.slots[idx] = PieceSlot {
                    hash: tag,
                    off,
                    id,
                    len: plen as u16,
                    _pad: 0,
                };
                self.count += 1;
                return;
            }
            if s.len as usize == plen && s.hash == tag {
                let off = s.off as usize;
                if &self.bytes[off..off + plen] == piece {
                    self.slots[idx].id = id;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, piece: &[u8]) -> Option<u32> {
        let plen = piece.len();
        if plen > u16::MAX as usize {
            return None;
        }
        let h = hash_bytes(piece);
        let tag = (h >> 32) as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let s = self.slots[idx];
            if s.len == 0 {
                return None;
            }
            if s.len as usize == plen && s.hash == tag {
                let off = s.off as usize;
                if &self.bytes[off..off + plen] == piece {
                    return Some(s.id);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

const STACK_BPE_CAP: usize = 64;

/// BPE exato em stack para pecas curtas (`len <= 64`, sem alocacoes de heap).
#[inline]
fn bpe_stack(byte_ids: &[u32; 256], merges: &MergeTable, bytes: &[u8], out: &mut Vec<u32>) {
    let mut ids = [0u32; STACK_BPE_CAP];
    let mut pairs = [(u32::MAX, 0u32); STACK_BPE_CAP];
    let mut len = bytes.len();
    for (i, &b) in bytes.iter().enumerate() {
        ids[i] = byte_ids[b as usize];
    }
    for i in 0..len - 1 {
        if let Some(rm) = merges.get(ids[i], ids[i + 1]) {
            pairs[i] = rm;
        }
    }
    while len >= 2 {
        let mut best_rank = u32::MAX;
        let mut best_i = 0usize;
        for (i, &(rank, _)) in pairs[..len - 1].iter().enumerate() {
            if rank < best_rank {
                best_rank = rank;
                best_i = i;
            }
        }
        if best_rank == u32::MAX {
            break;
        }
        ids[best_i] = pairs[best_i].1;
        ids.copy_within(best_i + 2..len, best_i + 1);
        if best_i + 2 < len - 1 {
            pairs.copy_within(best_i + 2..len - 1, best_i + 1);
        }
        len -= 1;
        if best_i > 0 {
            pairs[best_i - 1] = merges
                .get(ids[best_i - 1], ids[best_i])
                .unwrap_or((u32::MAX, 0));
        }
        if best_i + 1 < len {
            pairs[best_i] = merges
                .get(ids[best_i], ids[best_i + 1])
                .unwrap_or((u32::MAX, 0));
        }
    }
    out.extend_from_slice(&ids[..len]);
}

/// BPE exato `O(n log n)` com `BinaryHeap` para pecas longas (`len > 64`).
fn bpe_heap(byte_ids: &[u32; 256], merges: &MergeTable, bytes: &[u8], out: &mut Vec<u32>) {
    let mut ids: Vec<u32> = bytes.iter().map(|&b| byte_ids[b as usize]).collect();
    let n = ids.len();
    if n < 2 {
        out.extend(ids);
        return;
    }
    const NIL: usize = usize::MAX;
    let mut next: Vec<usize> = (1..=n).collect();
    next[n - 1] = NIL;
    let mut dead = vec![false; n];
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<Reverse<(u32, usize)>>, ids: &[u32], i: usize, j: usize| {
        if let Some((rank, _)) = merges.get(ids[i], ids[j]) {
            heap.push(Reverse((rank, i)));
        }
    };
    for i in 0..n - 1 {
        push(&mut heap, &ids, i, i + 1);
    }
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    while let Some(Reverse((rank, i))) = heap.pop() {
        let j = next[i];
        if dead[i] || j == NIL {
            continue;
        }
        let Some((r, merged)) = merges.get(ids[i], ids[j]) else {
            continue;
        };
        if r != rank {
            continue;
        }
        ids[i] = merged;
        dead[j] = true;
        next[i] = next[j];
        if next[i] != NIL {
            prev[next[i]] = i;
            push(&mut heap, &ids, i, next[i]);
        }
        if prev[i] != NIL {
            push(&mut heap, &ids, prev[i], i);
        }
    }
    let mut i = 0;
    while i != NIL {
        out.push(ids[i]);
        i = next[i];
    }
}

#[inline]
fn bpe_compute(byte_ids: &[u32; 256], merges: &MergeTable, bytes: &[u8], out: &mut Vec<u32>) {
    let n = bytes.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out.push(byte_ids[bytes[0] as usize]);
        return;
    }
    if n <= STACK_BPE_CAP {
        bpe_stack(byte_ids, merges, bytes, out);
    } else {
        bpe_heap(byte_ids, merges, bytes, out);
    }
}

#[derive(Debug)]
pub struct Tokenizer {
    kind: TokenizerKind,
    vocab_real: usize,
    byte_ids: [u32; 256],
    merges: MergeTable,
    pieces: PieceTable,
    /// Added tokens (conteudo, id), todos `normalized=false`: casados no texto cru.
    added: Vec<(String, u32)>,
    added_first_byte: [bool; 256],
    added_single_byte: Option<u8>,
    lowercase_norm: bool,
}

/// Mapa inverso ByteLevel char -> byte original (`u16::MAX` se fora do alfabeto ByteLevel).
fn build_char_to_byte() -> [u16; 384] {
    let mut inv = [u16::MAX; 384];
    for b in 0..=255u8 {
        let cp = byte_to_char(b) as usize;
        inv[cp] = b as u16;
    }
    inv
}

/// Mapa GPT-2 byte -> char imprimivel (ByteLevel).
fn byte_to_char(b: u8) -> char {
    let printable = |x: u8| matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable(b) {
        return b as char;
    }
    let n = (0..b).filter(|&x| !printable(x)).count() as u32;
    char::from_u32(256 + n).expect("codepoint valido")
}

fn field<'a>(v: &'a Value, path: &[&str]) -> Result<&'a Value, String> {
    path.iter().try_fold(v, |cur, k| {
        cur.get(k)
            .ok_or_else(|| format!("tokenizer.json: campo `{}` ausente", path.join(".")))
    })
}

fn expect_eq(v: &Value, path: &[&str], want: &Value) -> Result<(), String> {
    let got = field(v, path)?;
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "tokenizer.json: `{}` = {got:?}, esperado {want:?}",
            path.join(".")
        ))
    }
}

fn validate_normalizer(v: &Value) -> Result<bool, String> {
    let ty = field(v, &["type"])?
        .as_str()
        .ok_or("tokenizer.json: normalizer.type nao e string")?;
    if ty == "NFC" {
        return Ok(false);
    }
    if ty == "Sequence" {
        let items = field(v, &["normalizers"])?
            .as_array()
            .ok_or("tokenizer.json: normalizer.normalizers nao e lista")?;
        if items.len() == 2
            && expect_eq(&items[0], &["type"], &Value::Str("NFC".into())).is_ok()
            && expect_eq(&items[1], &["type"], &Value::Str("Lowercase".into())).is_ok()
        {
            return Ok(true);
        }
    }
    Err(format!(
        "tokenizer.json: normalizer nao suportado ({ty:?}); esperado NFC ou Sequence([NFC, Lowercase])"
    ))
}

fn validate_post_processor(v: &Value) -> Result<(), String> {
    if v == &Value::Null {
        return Ok(());
    }
    expect_eq(v, &["type"], &Value::Str("TemplateProcessing".into()))?;
    let specials = field(v, &["special_tokens"])?;
    match specials.as_object() {
        Some(o) if o.is_empty() => Ok(()),
        _ => Err("tokenizer.json: post_processor com special_tokens nao suportado".into()),
    }
}

/// Todo segmento UTF-8 valido cujos bytes sao `< 0xC4` contem apenas `U+0000..=U+00FF`
/// (ASCII + Latin-1), faixa em que todo codepoint e combinacao ja estao em NFC.
#[inline]
fn is_guaranteed_nfc(s: &str) -> bool {
    s.as_bytes().iter().all(|&b| b < 0xC4)
}

impl Tokenizer {
    /// Tokenizer embutido no binario (copia exata de `assets/aratu-49k-tokenizer.json`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn embedded() -> Result<Self, String> {
        Self::from_json_kind(EMBEDDED_JSON, TokenizerKind::Encoder49k)
    }

    /// Carrega o tokenizer do arquivo e detecta o contrato pelo vocabulário/especiais.
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&src)
    }

    /// Carrega o arquivo exigindo um contrato específico.
    pub fn from_file_kind(path: &std::path::Path, kind: TokenizerKind) -> Result<Self, String> {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json_kind(&src, kind)
    }

    pub fn from_json_kind(src: &str, expected: TokenizerKind) -> Result<Self, String> {
        let tok = Self::from_json(src)?;
        if tok.kind != expected {
            return Err(format!(
                "tokenizer.json: esperado {expected:?}, encontrado {:?}",
                tok.kind
            ));
        }
        Ok(tok)
    }

    /// Carrega e valida o `tokenizer.json`; detecta encoder 49k ou static 32k.
    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let s = |x: &str| Value::Str(x.to_string());

        let lowercase_norm = validate_normalizer(field(&root, &["normalizer"])?)?;
        validate_post_processor(field(&root, &["post_processor"])?)?;
        let pre = field(&root, &["pre_tokenizer", "pretokenizers"])?
            .as_array()
            .ok_or("tokenizer.json: pretokenizers nao e lista")?;
        let [split, byte_level] = pre else {
            return Err("tokenizer.json: pre_tokenizer deve ter Split + ByteLevel".into());
        };
        expect_eq(split, &["type"], &s("Split"))?;
        expect_eq(split, &["behavior"], &s("Isolated"))?;
        expect_eq(split, &["invert"], &Value::Bool(false))?;
        expect_eq(split, &["pattern", "Regex"], &s(pretok::PATTERN))?;
        expect_eq(byte_level, &["type"], &s("ByteLevel"))?;
        expect_eq(byte_level, &["add_prefix_space"], &Value::Bool(false))?;
        expect_eq(byte_level, &["use_regex"], &Value::Bool(false))?;
        for (key, want) in [
            ("type", s("BPE")),
            ("dropout", Value::Null),
            ("unk_token", Value::Null),
            ("continuing_subword_prefix", Value::Null),
            ("end_of_word_suffix", Value::Null),
            ("fuse_unk", Value::Bool(false)),
            ("byte_fallback", Value::Bool(false)),
            ("ignore_merges", Value::Bool(false)),
        ] {
            expect_eq(&root, &["model", key], &want)?;
        }

        let vocab_obj = field(&root, &["model", "vocab"])?
            .as_object()
            .ok_or("tokenizer.json: vocab nao e objeto")?;
        let vocab: HashMap<&str, u32> = vocab_obj
            .iter()
            .map(|(k, v)| {
                v.as_u64()
                    .map(|id| (k.as_str(), id as u32))
                    .ok_or("id de vocab invalido")
            })
            .collect::<Result<_, _>>()?;

        let mut byte_ids = [0u32; 256];
        let mut ch_buf = [0u8; 4];
        for b in 0..=255u8 {
            let ch = byte_to_char(b).encode_utf8(&mut ch_buf);
            byte_ids[b as usize] = *vocab
                .get(ch)
                .ok_or_else(|| format!("byte {b:#x} ausente no vocab"))?;
        }

        let raw_merges = field(&root, &["model", "merges"])?
            .as_array()
            .ok_or("tokenizer.json: merges nao e lista")?;
        let mut merges = MergeTable::with_capacity(raw_merges.len());
        let mut joined = String::with_capacity(64);
        for (rank, m) in raw_merges.iter().enumerate() {
            let (a, b) = match m {
                Value::Arr(p) => match p.as_slice() {
                    [Value::Str(a), Value::Str(b)] => (a.as_str(), b.as_str()),
                    _ => return Err(format!("merge {rank} invalida")),
                },
                Value::Str(p) => p
                    .split_once(' ')
                    .ok_or_else(|| format!("merge {rank} invalida"))?,
                _ => return Err(format!("merge {rank} invalida")),
            };
            let id = |t: &str| {
                vocab
                    .get(t)
                    .copied()
                    .ok_or_else(|| format!("merge {rank}: token {t:?} fora do vocab"))
            };
            joined.clear();
            joined.push_str(a);
            joined.push_str(b);
            let merged = id(&joined)?;
            merges.insert(id(a)?, id(b)?, rank as u32, merged); // duplicata: a ultima vence, como no HF
        }

        // Tabela direta do vocabulario: indexa toda peca cujo BPE exato produz `[id]`.
        let inv_byte = build_char_to_byte();
        let mut pieces = PieceTable::with_capacity(vocab.len(), vocab.len() * 8);
        let mut raw = Vec::with_capacity(64);
        let mut tmp = Vec::with_capacity(64);
        for (tok_str, v) in vocab_obj {
            let id = v.as_u64().expect("vocab validado acima") as u32;
            raw.clear();
            let mut valid = true;
            for ch in tok_str.chars() {
                let cp = ch as usize;
                if cp < inv_byte.len() && inv_byte[cp] != u16::MAX {
                    raw.push(inv_byte[cp] as u8);
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || raw.len() < 2 {
                continue;
            }
            tmp.clear();
            bpe_compute(&byte_ids, &merges, &raw, &mut tmp);
            if tmp.len() == 1 && tmp[0] == id {
                pieces.insert(&raw, id);
            }
        }

        let mut added = Vec::new();
        let mut added_first_byte = [false; 256];
        for t in field(&root, &["added_tokens"])?
            .as_array()
            .ok_or("added_tokens nao e lista")?
        {
            for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                expect_eq(t, &[flag], &Value::Bool(false))?;
            }
            let content = field(t, &["content"])?
                .as_str()
                .ok_or("added token sem content")?;
            let id = field(t, &["id"])?.as_u64().ok_or("added token sem id")? as u32;
            added_first_byte[*content.as_bytes().first().ok_or("added token vazio")? as usize] =
                true;
            added.push((content.to_string(), id));
        }
        let mut first_bytes = (0..=255u8).filter(|&b| added_first_byte[b as usize]);
        let added_single_byte = match (first_bytes.next(), first_bytes.next()) {
            (Some(b), None) => Some(b),
            _ => None,
        };
        let max_added = added
            .iter()
            .map(|(_, id)| *id as usize + 1)
            .max()
            .unwrap_or(0);
        let observed_vocab = vocab.len().max(max_added);
        let kind = [TokenizerKind::Encoder49k, TokenizerKind::Static32k]
            .into_iter()
            .find(|kind| kind.validate(observed_vocab, &added).is_ok())
            .ok_or_else(|| {
                format!(
                    "tokenizer.json: vocabulario {observed_vocab} nao reconhecido \
                     (esperado 49155 encoder ou 32768 static)"
                )
            })?;

        Ok(Self {
            kind,
            vocab_real: observed_vocab,
            byte_ids,
            merges,
            pieces,
            added,
            added_first_byte,
            added_single_byte,
            lowercase_norm,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_real(&self) -> usize {
        self.vocab_real
    }

    pub fn pad_id(&self) -> Option<u32> {
        self.added
            .iter()
            .find(|(content, _)| content == "<|pad|>")
            .map(|(_, id)| *id)
    }

    pub fn supports_pairs(&self) -> bool {
        self.kind.wraps_specials()
    }

    #[inline]
    fn match_added_at(&self, bytes: &[u8], i: usize) -> Option<(usize, usize, u32)> {
        self.added
            .iter()
            .filter(|(c, _)| bytes[i..].starts_with(c.as_bytes()))
            .max_by_key(|(c, _)| c.len())
            .map(|(c, id)| (i, i + c.len(), *id))
    }

    /// Proximo added token em `text[from..]` (leftmost-longest): (inicio, fim, id).
    fn next_added(&self, text: &str, from: usize) -> Option<(usize, usize, u32)> {
        if self.added.is_empty() {
            return None;
        }
        let bytes = text.as_bytes();
        if let Some(first) = self.added_single_byte {
            let mut pos = from;
            while let Some(rel) = bytes[pos..].iter().position(|&b| b == first) {
                let i = pos + rel;
                if let Some(found) = self.match_added_at(bytes, i) {
                    return Some(found);
                }
                pos = i + 1;
            }
            return None;
        }
        (from..bytes.len())
            .filter(|&i| self.added_first_byte[bytes[i] as usize])
            .find_map(|i| self.match_added_at(bytes, i))
    }

    /// BPE de um pedaco pre-tokenizado (ByteLevel): fast-path 1 byte / vocab direto -> Stack-BPE.
    #[inline(always)]
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        match bytes.len() {
            0 => return,
            1 => {
                out.push(self.byte_ids[bytes[0] as usize]);
                return;
            }
            _ => {}
        }
        if let Some(id) = self.pieces.get(bytes) {
            out.push(id);
            return;
        }
        bpe_compute(&self.byte_ids, &self.merges, bytes, out);
    }

    /// Ids do texto sem especiais de modelo, acrescentando em `out` ate `limit` novos ids.
    fn encode_ids_into(&self, text: &str, limit: usize, out: &mut Vec<u32>) {
        let target = out.len().saturating_add(limit);
        let mut at = 0;
        while out.len() < target {
            let found = self.next_added(text, at);
            let seg = &text[at..found.map_or(text.len(), |(s, _, _)| s)];
            let seg: Cow<str> = if is_guaranteed_nfc(seg) || is_nfc(seg) {
                seg.into()
            } else {
                seg.nfc().collect::<String>().into()
            };
            let seg: Cow<str> = if self.lowercase_norm && seg.chars().any(char::is_uppercase) {
                seg.to_lowercase().into()
            } else {
                seg
            };
            for piece in pretok::split_iter(&seg) {
                self.bpe(piece, out);
                if out.len() >= target {
                    break;
                }
            }
            let Some((_, end, id)) = found else { break };
            out.push(id);
            at = end;
        }
        out.truncate(target);
    }

    /// Ids do texto sem especiais de modelo, parando assim que houver >= `limit` ids (prefixo exato).
    fn encode_ids(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity((text.len() / 3 + 4).min(limit));
        self.encode_ids_into(text, limit, &mut out);
        out
    }

    /// Reutiliza `out` para tokenizar uma sequencia sem realocar a cada documento.
    pub fn encode_single_into(&self, text: &str, max_len: usize, out: &mut Vec<u32>) {
        out.clear();
        let cap = max_len.min(MAX_SEQ_LEN);
        if !self.kind.wraps_specials() {
            self.encode_ids_into(text, cap, out);
            return;
        }
        out.push(CLS_ID);
        self.encode_ids_into(text, cap.saturating_sub(2).max(1), out);
        out.push(SEP_ID);
    }

    /// `[CLS] doc [SEP]` no encoder; texto puro (sem especiais) no static.
    pub fn encode_single(&self, text: &str, max_len: usize) -> Vec<u32> {
        let cap = max_len.min(MAX_SEQ_LEN);
        if !self.kind.wraps_specials() {
            return self.encode_ids(text, cap);
        }
        let mut ids = Vec::with_capacity((text.len() / 3 + 6).min(cap));
        ids.push(CLS_ID);
        self.encode_ids_into(text, cap.saturating_sub(2).max(1), &mut ids);
        ids.push(SEP_ID);
        ids
    }

    /// `[CLS] a [SEP] b [SEP]` com truncamento `longest_first` (encoder only).
    pub fn encode_pair(&self, a: &str, b: &str, max_len: usize) -> Vec<u32> {
        assert!(
            self.supports_pairs(),
            "encode_pair requer tokenizer de encoder"
        );
        let budget = max_len.min(MAX_SEQ_LEN).saturating_sub(3).max(2);
        let (ids_a, ids_b) = (self.encode_ids(a, budget), self.encode_ids(b, budget));
        let (mut la, mut lb) = (ids_a.len(), ids_b.len());
        while la + lb > budget {
            if la >= lb && la > 1 {
                la -= 1;
            } else if lb > 1 {
                lb -= 1;
            } else {
                break;
            }
        }
        let mut ids = Vec::with_capacity(la + lb + 3);
        ids.push(CLS_ID);
        ids.extend_from_slice(&ids_a[..la]);
        ids.push(SEP_ID);
        ids.extend_from_slice(&ids_b[..lb]);
        ids.push(SEP_ID);
        ids
    }

    pub fn pack_singles(&self, texts: &[&str], max_len: usize) -> Result<PackedBatch, String> {
        let seqs: Vec<_> = texts
            .iter()
            .map(|t| self.encode_single(t, max_len))
            .collect();
        PackedBatch::from_sequences(&seqs, MAX_SEQ_LEN)
    }

    pub fn pack_pairs(
        &self,
        pairs: &[(&str, &str)],
        max_len: usize,
    ) -> Result<PackedBatch, String> {
        if !self.supports_pairs() {
            return Err("pack_pairs requer tokenizer de encoder".into());
        }
        let seqs: Vec<_> = pairs
            .iter()
            .map(|(a, b)| self.encode_pair(a, b, max_len))
            .collect();
        PackedBatch::from_sequences(&seqs, MAX_SEQ_LEN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_two_sequences_with_exact_cu_and_pos() {
        let seqs = vec![vec![CLS_ID, 10, 20, SEP_ID], vec![CLS_ID, 30, SEP_ID]];
        let batch = PackedBatch::from_sequences(&seqs, 8_192).unwrap();
        assert_eq!(batch.num_sequences(), 2);
        assert_eq!(
            batch.flat_ids,
            vec![CLS_ID, 10, 20, SEP_ID, CLS_ID, 30, SEP_ID]
        );
        assert_eq!(batch.cu_seqlens, vec![0, 4, 7]);
        assert_eq!(batch.pos, vec![0, 1, 2, 3, 0, 1, 2]);
    }

    #[test]
    fn rejects_empty_or_overlong_sequence() {
        assert!(PackedBatch::from_sequences(&[], 128).is_err());
        assert!(PackedBatch::from_sequences(&[vec![]], 128).is_err());
        assert!(PackedBatch::from_sequences(&[vec![1, 2, 3]], 2).is_err());
    }

    #[test]
    fn byte_level_map_matches_gpt2() {
        assert_eq!(byte_to_char(b'A'), 'A');
        assert_eq!(byte_to_char(b' '), 'Ġ');
        assert_eq!(byte_to_char(b'\n'), 'Ċ');
        assert_eq!(byte_to_char(0), 'Ā');
        assert_eq!(byte_to_char(0xAD), 'Ń');
        let all: std::collections::HashSet<_> = (0..=255u8).map(byte_to_char).collect();
        assert_eq!(all.len(), 256);
    }

    #[test]
    fn embedded_tokenizer_loads_and_wraps_specials() {
        let tok = Tokenizer::embedded().unwrap();
        let ids = tok.encode_single("O banco anunciou a regra.", 64);
        assert_eq!((ids[0], *ids.last().unwrap()), (CLS_ID, SEP_ID));
        assert!(ids.len() > 4 && ids.iter().all(|&i| (i as usize) < VOCAB_REAL));
        let b = tok.encode_ids("b", 9);
        assert_eq!(b.len(), 1);
        assert_eq!(
            tok.encode_ids("[MASK]b[CLS]<|user|>", 99),
            [MASK_ID, b[0], CLS_ID, 3]
        );
    }

    #[test]
    fn rejects_unsupported_configuration() {
        assert!(Tokenizer::from_json("{}").is_err());
        let altered = EMBEDDED_JSON.replacen("\"NFC\"", "\"NFD\"", 1);
        assert!(Tokenizer::from_json(&altered).is_err());
    }

    #[test]
    fn truncation_limits_and_pair_budget() {
        let tok = Tokenizer::embedded().unwrap();
        let long = "palavra ".repeat(100);
        assert_eq!(tok.encode_single(&long, 16).len(), 16);
        assert_eq!(tok.encode_single("", 16), vec![CLS_ID, SEP_ID]);
        let pair = tok.encode_pair(&long, &long, 32);
        assert_eq!(pair.len(), 32);
        assert_eq!(pair.iter().filter(|&&i| i == SEP_ID).count(), 2);
        let batch = tok.pack_pairs(&[("a", "b"), (&long, "c")], 32).unwrap();
        assert_eq!(batch.num_sequences(), 2);
        assert_eq!(batch.pos.len(), batch.flat_ids.len());
    }

    #[test]
    fn tokenizer_kinds_validate_vocab_and_specials() {
        let encoder_added = vec![
            ("[CLS]".to_string(), CLS_ID),
            ("[SEP]".to_string(), SEP_ID),
            ("[MASK]".to_string(), MASK_ID),
        ];
        assert!(TokenizerKind::Encoder49k
            .validate(VOCAB_REAL, &encoder_added)
            .is_ok());
        assert!(TokenizerKind::Encoder49k
            .validate(32_768, &encoder_added)
            .is_err());
        assert!(TokenizerKind::Encoder49k
            .validate(VOCAB_REAL, &encoder_added[..2])
            .is_err());

        let static_added = vec![("<|pad|>".to_string(), 1)];
        assert!(TokenizerKind::Static32k
            .validate(32_768, &static_added)
            .is_ok());
        assert!(TokenizerKind::Static32k
            .validate(VOCAB_REAL, &static_added)
            .is_err());
        assert!(TokenizerKind::Static32k.validate(32_768, &[]).is_err());
    }

    #[test]
    fn fast_nfc_matches_unicode_normalization_exhaustively() {
        let mut buf = String::with_capacity(4);
        for a in 0u32..=255 {
            let ca = char::from_u32(a).unwrap();
            buf.clear();
            buf.push(ca);
            assert!(is_guaranteed_nfc(&buf));
            assert!(is_nfc(&buf));
            for b in 0u32..=255 {
                buf.truncate(ca.len_utf8());
                buf.push(char::from_u32(b).unwrap());
                assert!(is_guaranteed_nfc(&buf));
                assert!(is_nfc(&buf), "par U+{a:04X} U+{b:04X} nao e NFC");
            }
        }
        for nfd in ["e\u{0301}", "a\u{0303}", "c\u{0327}", "A\u{0302}"] {
            assert!(!is_guaranteed_nfc(nfd));
            assert!(!is_nfc(nfd));
        }
    }

    #[test]
    fn fast_bpe_matches_heap_reference_across_hits_misses_and_long_pieces() {
        let tok = Tokenizer::embedded().unwrap();
        assert!(
            tok.pieces.count > 40_000,
            "PieceTable esperada > 40k no Aratu-49k, veio {}",
            tok.pieces.count
        );
        let long_word = "anticonstitucionalissimamente".repeat(4); // > 64 bytes
        let samples = [
            "O Tribunal Regional Federal decidiu manter a regra de correção monetária em 2026.",
            "Cláusula de rescisão, multa proporcional, LGPD, R$ 1.234,56 e CNPJ 12.345.678/0001-99.",
            "aaaaaaaaaaaa bbbbbbbbbbbb xyzqwerty1234567890",
            "it's I'M WE'LL they're'ſ 😀🚀 café\u{0301} — § 2º",
            long_word.as_str(),
        ];
        for text in samples {
            for piece in pretok::split_iter(text) {
                let mut fast = Vec::new();
                let mut ref_ids = Vec::new();
                tok.bpe(piece, &mut fast);
                bpe_heap(&tok.byte_ids, &tok.merges, piece.as_bytes(), &mut ref_ids);
                assert_eq!(fast, ref_ids, "divergencia BPE na peca {piece:?}");
            }
        }
    }

    #[test]
    fn next_added_handles_single_byte_false_positives_and_matches() {
        let mut tok = Tokenizer::embedded().unwrap();
        tok.added = vec![("<|pad|>".to_string(), 1)];
        tok.added_first_byte = [false; 256];
        tok.added_first_byte[b'<' as usize] = true;
        tok.added_single_byte = Some(b'<');

        assert_eq!(tok.next_added("texto sem especial", 0), None);
        assert_eq!(tok.next_added("a < b e c < d", 0), None);
        assert_eq!(tok.next_added("a < b <|pad|> fim", 0), Some((6, 13, 1)));
        assert_eq!(tok.next_added("a < b <|pad|> fim", 13), None);
    }

    #[test]
    fn encode_single_into_reuses_buffer_identically() {
        let tok = Tokenizer::embedded().unwrap();
        let mut buf = Vec::with_capacity(128);
        let cap0 = buf.capacity();
        for text in [
            "O banco anunciou a regra.",
            "",
            "Ação, coração e LGPD em 2026.",
        ] {
            tok.encode_single_into(text, 64, &mut buf);
            assert_eq!(buf, tok.encode_single(text, 64));
        }
        assert_eq!(buf.capacity(), cap0);
    }
}
