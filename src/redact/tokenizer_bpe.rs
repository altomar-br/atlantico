//! Tokenizer BPE `Metaspace` + `ByteFallback` para `Atlantico Redact` (`mmBERT-small`).
//!
//! Zero dependencias externas (`std` apenas), compila igualmente em CPU nativa e `wasm32`.
//! Reproduz bit-a-bit o `AutoTokenizer` (Hugging Face `tokenizers`) do `mmBERT-small`:
//!   1. Match leftmost-longest de `added_tokens` no texto cru (com suporte a `lstrip`/`rstrip`)
//!   2. Normalizer: `Replace(" " -> "▁")`
//!   3. PreTokenizer: `Metaspace(replacement="▁", prepend_scheme="always", split=True)`
//!   4. BPE por merges (rank minimo) + `ByteFallback` (`<0x00>..<0xFF>`)
//!   5. Rastreamento exato de offsets em bytes UTF-8 no texto original.

use std::collections::HashMap;

use crate::json::{self, Value};

const METASPACE: char = '\u{2581}'; // '▁'

#[derive(Debug, Clone)]
struct AddedToken {
    id: u32,
    content: String,
    lstrip: bool,
    rstrip: bool,
}

#[derive(Debug, Clone)]
pub struct RedactBpeTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_tokens: [Option<u32>; 256],
    added: Vec<AddedToken>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub unk_id: u32,
    pub vocab_size: usize,
}

impl RedactBpeTokenizer {
    pub fn from_json(src: &str) -> Result<Self, String> {
        let root = json::parse(src)?;
        let model = root
            .get("model")
            .ok_or_else(|| "tokenizer.json: campo `model` ausente".to_string())?;
        let model_type = model
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "tokenizer.json: `model.type` ausente".to_string())?;
        if model_type != "BPE" {
            return Err(format!(
                "tokenizer.json: esperado model.type=BPE, obtido `{model_type}`"
            ));
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| "tokenizer.json: `model.vocab` ausente".to_string())?;
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0u32;
        for (tok, v) in vocab_obj {
            let id = v
                .as_u64()
                .ok_or_else(|| format!("tokenizer.json: id invalido para `{tok}`"))?
                as u32;
            max_id = max_id.max(id);
            vocab.insert(tok.clone(), id);
        }

        let mut added: Vec<AddedToken> = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for item in arr {
                let id = item
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "tokenizer.json: added_token sem `id`".to_string())?
                    as u32;
                let content = item
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "tokenizer.json: added_token sem `content`".to_string())?
                    .to_string();
                let lstrip = item.get("lstrip") == Some(&Value::Bool(true));
                let rstrip = item.get("rstrip") == Some(&Value::Bool(true));
                max_id = max_id.max(id);
                vocab.entry(content.clone()).or_insert(id);
                added.push(AddedToken {
                    id,
                    content,
                    lstrip,
                    rstrip,
                });
            }
        }
        // Ordena por comprimento decrescente para match leftmost-longest deterministico.
        added.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        let merges_arr = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| "tokenizer.json: `model.merges` ausente".to_string())?;
        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (a_str, b_str) = match entry {
                Value::Arr(pair) if pair.len() == 2 => {
                    let a = pair[0]
                        .as_str()
                        .ok_or_else(|| "tokenizer.json: merge[0] nao e string".to_string())?;
                    let b = pair[1]
                        .as_str()
                        .ok_or_else(|| "tokenizer.json: merge[1] nao e string".to_string())?;
                    (a, b)
                }
                Value::Str(s) => s
                    .split_once(' ')
                    .ok_or_else(|| format!("tokenizer.json: merge invalido `{s}`"))?,
                _ => return Err("tokenizer.json: formato de merge nao suportado".to_string()),
            };
            let (Some(&a_id), Some(&b_id)) = (vocab.get(a_str), vocab.get(b_str)) else {
                continue;
            };
            let mut joined = String::with_capacity(a_str.len() + b_str.len());
            joined.push_str(a_str);
            joined.push_str(b_str);
            if let Some(&m_id) = vocab.get(&joined) {
                merges.entry((a_id, b_id)).or_insert((rank as u32, m_id));
            }
        }

        let mut byte_tokens = [None; 256];
        for (b, slot) in byte_tokens.iter_mut().enumerate() {
            let key = format!("<0x{b:02X}>");
            if let Some(&id) = vocab.get(&key) {
                *slot = Some(id);
            }
        }

        let bos_id = vocab.get("<bos>").copied().unwrap_or(2);
        let eos_id = vocab.get("<eos>").copied().unwrap_or(1);
        let pad_id = vocab.get("<pad>").copied().unwrap_or(0);
        let unk_id = vocab.get("<unk>").copied().unwrap_or(3);
        let vocab_size = (max_id as usize) + 1;

        Ok(Self {
            vocab,
            merges,
            byte_tokens,
            added,
            bos_id,
            eos_id,
            pad_id,
            unk_id,
            vocab_size,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Tokeniza `texto` sem especiais (`<bos>`/`<eos>`), retornando `(ids, byte_offsets)`
    /// com offsets exatos no slice UTF-8 original.
    pub fn encode_with_byte_offsets(&self, texto: &str) -> (Vec<u32>, Vec<(usize, usize)>) {
        if texto.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut ids: Vec<u32> = Vec::with_capacity(texto.len() / 3 + 8);
        let mut offs: Vec<(usize, usize)> = Vec::with_capacity(texto.len() / 3 + 8);

        let segs = self.split_added_tokens(texto);
        for seg in segs {
            match seg {
                Segment::Added { id, start, end } => {
                    if end > start {
                        ids.push(id);
                        offs.push((start, end));
                    }
                }
                Segment::Plain { start, end } => {
                    if end > start {
                        self.encode_plain_segment(texto, start, end, &mut ids, &mut offs);
                    }
                }
            }
        }
        (ids, offs)
    }

    fn split_added_tokens(&self, texto: &str) -> Vec<Segment> {
        if self.added.is_empty() {
            return vec![Segment::Plain {
                start: 0,
                end: texto.len(),
            }];
        }
        let bytes = texto.as_bytes();
        let n = bytes.len();
        let mut out: Vec<Segment> = Vec::new();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;

        while cursor < n {
            let mut matched: Option<&AddedToken> = None;
            for tok in &self.added {
                let tb = tok.content.as_bytes();
                if !tb.is_empty()
                    && cursor + tb.len() <= n
                    && &bytes[cursor..cursor + tb.len()] == tb
                {
                    matched = Some(tok);
                    break;
                }
            }
            if let Some(tok) = matched {
                let mut m_start = cursor;
                let mut m_end = cursor + tok.content.len();
                if tok.lstrip {
                    while m_start > plain_start {
                        let Some(ch) = texto[plain_start..m_start].chars().next_back() else {
                            break;
                        };
                        if ch.is_whitespace() {
                            m_start -= ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                if tok.rstrip {
                    while m_end < n {
                        let Some(ch) = texto[m_end..n].chars().next() else {
                            break;
                        };
                        if ch.is_whitespace() {
                            m_end += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                if m_start > plain_start {
                    out.push(Segment::Plain {
                        start: plain_start,
                        end: m_start,
                    });
                }
                out.push(Segment::Added {
                    id: tok.id,
                    start: m_start,
                    end: m_end,
                });
                cursor = m_end;
                plain_start = m_end;
            } else {
                let ch = texto[cursor..].chars().next().unwrap();
                cursor += ch.len_utf8();
            }
        }
        if plain_start < n {
            out.push(Segment::Plain {
                start: plain_start,
                end: n,
            });
        }
        out
    }

    fn encode_plain_segment(
        &self,
        texto: &str,
        seg_start: usize,
        seg_end: usize,
        out_ids: &mut Vec<u32>,
        out_offs: &mut Vec<(usize, usize)>,
    ) {
        let slice = &texto[seg_start..seg_end];
        // Constroi lista de chars normalizados (' ' -> '▁') com seus spans originais em bytes.
        let mut norm_chars: Vec<(char, usize, usize)> = Vec::with_capacity(slice.len() + 1);
        for (rel, ch) in slice.char_indices() {
            let b0 = seg_start + rel;
            let b1 = b0 + ch.len_utf8();
            let nch = if ch == ' ' { METASPACE } else { ch };
            norm_chars.push((nch, b0, b1));
        }
        if norm_chars.is_empty() {
            return;
        }
        // Metaspace(prepend_scheme="always"): se nao comeca com '▁', insere '▁' sintetico
        // herdando o span do primeiro caractere (identico ao HF `tokenizers`).
        if norm_chars[0].0 != METASPACE {
            let (_, b0, b1) = norm_chars[0];
            norm_chars.insert(0, (METASPACE, b0, b1));
        }

        // Metaspace(split=True): divide ANTES de cada '▁' (exceto indice 0).
        let mut piece_start = 0usize;
        for i in 1..norm_chars.len() {
            if norm_chars[i].0 == METASPACE {
                self.encode_bpe_piece(&norm_chars[piece_start..i], out_ids, out_offs);
                piece_start = i;
            }
        }
        self.encode_bpe_piece(&norm_chars[piece_start..], out_ids, out_offs);
    }

    fn encode_bpe_piece(
        &self,
        piece: &[(char, usize, usize)],
        out_ids: &mut Vec<u32>,
        out_offs: &mut Vec<(usize, usize)>,
    ) {
        if piece.is_empty() {
            return;
        }
        // Inicializa simbolos (id, byte_start, byte_end) com byte fallback quando necessario.
        let mut syms: Vec<(u32, usize, usize)> = Vec::with_capacity(piece.len() * 2);
        let mut char_buf = [0u8; 4];
        for &(ch, b0, b1) in piece {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.vocab.get(s) {
                syms.push((id, b0, b1));
            } else {
                // ByteFallback: cada byte UTF-8 vira `<0xXX>` com o offset do caractere inteiro.
                for &byte in s.as_bytes() {
                    let bid = self.byte_tokens[byte as usize].unwrap_or(self.unk_id);
                    syms.push((bid, b0, b1));
                }
            }
        }

        if syms.len() > 1 {
            // BPE iterativo por menor rank (identico ao algoritmo padrao HF tokenizers).
            loop {
                let mut best_rank = u32::MAX;
                let mut best_merged = 0u32;
                let mut best_pair = (0u32, 0u32);
                for w in syms.windows(2) {
                    if let Some(&(rank, merged)) = self.merges.get(&(w[0].0, w[1].0)) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_merged = merged;
                            best_pair = (w[0].0, w[1].0);
                        }
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                let mut i = 0usize;
                let mut write = 0usize;
                while i < syms.len() {
                    if i + 1 < syms.len()
                        && syms[i].0 == best_pair.0
                        && syms[i + 1].0 == best_pair.1
                    {
                        let a = syms[i];
                        let b = syms[i + 1];
                        syms[write] = (best_merged, a.1.min(b.1), a.2.max(b.2));
                        write += 1;
                        i += 2;
                    } else {
                        syms[write] = syms[i];
                        write += 1;
                        i += 1;
                    }
                }
                syms.truncate(write);
                if syms.len() <= 1 {
                    break;
                }
            }
        }

        for (id, b0, b1) in syms {
            if b1 > b0 {
                out_ids.push(id);
                out_offs.push((b0, b1));
            }
        }
    }
}

enum Segment {
    Added { id: u32, start: usize, end: usize },
    Plain { start: usize, end: usize },
}
