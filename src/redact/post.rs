//! F2.3: Pos-processamento unico em Rust (BIOES+CRF Viterbi, reconciliacao,
//! coreferencia local, mascaramento/restauracao e serializacao JSON canonica).
//!
//! Produz JSON 100% compativel com `contrato `atlantico-redact/1.0`` (`atlantico-redact/1.0`)
//! e ``taxonomy.json`` (`taxonomia/5.0`).

use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

use crate::redact::det::{extrair_deterministicos, Perfil};
use crate::redact::offsets::{byte_para_char, tabela_char_para_byte};

pub const VERSAO_CONTRATO: &str = "atlantico-redact/1.0";
pub const VERSAO_TAXONOMIA: &str = "taxonomia/5.0";

const PARTICULAS_NOME: [&str; 12] = [
    "da", "de", "do", "das", "dos", "e", "del", "la", "las", "los", "el", "y",
];

#[derive(Debug, Clone)]
pub struct SpanNeural {
    pub rotulo: String,
    pub inicio_byte: usize,
    pub fim_byte: usize,
    pub confianca: f32,
}

#[derive(Debug, Clone)]
pub struct ItemContrato {
    pub rotulo: String,
    pub inicio: usize,
    pub fim: usize,
    pub inicio_byte: usize,
    pub fim_byte: usize,
    pub valor: String,
    pub placeholder: Option<String>,
    pub entidade_id: String,
    pub confianca: f32,
    pub origem: &'static str,
    pub mascarado: bool,
}

#[derive(Debug, Clone)]
pub struct SaidaContrato {
    pub perfil: Perfil,
    pub texto_sha256: String,
    pub texto_mascarado: String,
    pub itens: Vec<ItemContrato>,
    pub mapa_restauracao: Vec<(String, String)>,
}

// ===========================================================================
// SHA-256 puro em Rust (zero dependencias externas)
// ===========================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

// ===========================================================================
// BIOES + CRF linear (Viterbi)
// ===========================================================================

fn transicao_bioes_valida(prev: &str, curr: &str) -> bool {
    if curr == "O" || curr.starts_with("B-") || curr.starts_with("S-") {
        // prev nao pode ficar aberto em B- ou I-
        return !(prev.starts_with("B-") || prev.starts_with("I-"));
    }
    // curr e I-X ou E-X: exige prev B-X ou I-X com mesmo X
    if let Some(lbl) = curr.strip_prefix("I-").or_else(|| curr.strip_prefix("E-")) {
        if let Some(plbl) = prev.strip_prefix("B-").or_else(|| prev.strip_prefix("I-")) {
            return plbl == lbl;
        }
    }
    false
}

/// Decodifica emissoes `[L][T]` (row-major) com matriz de transicao opcional `[T][T]`
/// via Viterbi estritamente valido em BIOES (nunca emite I-/E- orfao nem B-/I- aberto).
pub fn viterbi_bioes(
    emissions: &[f32],
    transitions: Option<&[f32]>,
    n_tokens: usize,
    labels: &[&str],
) -> Result<Vec<usize>, String> {
    let t = labels.len();
    if t == 0 || n_tokens == 0 {
        return Ok(Vec::new());
    }
    if emissions.len() != n_tokens * t {
        return Err(format!(
            "emissions len {} != {}*{}",
            emissions.len(),
            n_tokens,
            t
        ));
    }
    if let Some(tr) = transitions {
        if tr.len() != t * t {
            return Err(format!("transitions len {} != {}*{}", tr.len(), t, t));
        }
    }

    let neg_inf = -1.0e30_f32;
    let mut dp = vec![neg_inf; t];
    let mut back = vec![0usize; n_tokens * t];

    // Passo 0: so permite O, B-*, S-*
    for j in 0..t {
        if labels[j] == "O" || labels[j].starts_with("B-") || labels[j].starts_with("S-") {
            dp[j] = emissions[j];
        }
    }

    let mut next_dp = vec![neg_inf; t];
    for step in 1..n_tokens {
        for j in 0..t {
            let mut best_score = neg_inf;
            let mut best_prev = 0usize;
            for prev in 0..t {
                if dp[prev] <= neg_inf * 0.5 {
                    continue;
                }
                if !transicao_bioes_valida(labels[prev], labels[j]) {
                    continue;
                }
                let tr_s = transitions.map(|m| m[prev * t + j]).unwrap_or(0.0);
                let sc = dp[prev] + tr_s;
                if sc > best_score {
                    best_score = sc;
                    best_prev = prev;
                }
            }
            next_dp[j] = if best_score > neg_inf * 0.5 {
                best_score + emissions[step * t + j]
            } else {
                neg_inf
            };
            back[step * t + j] = best_prev;
        }
        std::mem::swap(&mut dp, &mut next_dp);
    }

    // Fim da sequencia: nao pode terminar em B- ou I-
    let mut best_last = 0usize;
    let mut best_score = neg_inf;
    for j in 0..t {
        if labels[j].starts_with("B-") || labels[j].starts_with("I-") {
            continue;
        }
        if dp[j] > best_score {
            best_score = dp[j];
            best_last = j;
        }
    }

    let mut path = vec![0usize; n_tokens];
    path[n_tokens - 1] = best_last;
    for step in (1..n_tokens).rev() {
        path[step - 1] = back[step * t + path[step]];
    }
    Ok(path)
}

/// Aplica trim canonico nas bordas de um span neural (espelho exato de
/// `decodificar_bioes_para_spans` em `pos-processamento BIOES canonico`):
/// - remove espacos nas extremidades
/// - remove delimitadores de abertura a esquerda (`([{"'`)
/// - remove pontuacao terminal ilegal a direita (`,;:!?"'`) e delimitadores de fechamento
///   DESBALANCEADOS (`)`, `]`, `}`), preservando `(CP B7600)` / `(C.P. 03020)`
/// - remove ponto final excedente preservando siglas validas de `ORG`, `ENDERECO` e `PESSOA`.
pub fn trim_span_canonico(
    texto: &str,
    rotulo: &str,
    mut ini: usize,
    mut fim: usize,
) -> Option<(usize, usize)> {
    if ini >= fim
        || fim > texto.len()
        || !texto.is_char_boundary(ini)
        || !texto.is_char_boundary(fim)
    {
        return None;
    }
    while ini < fim {
        let Some(ch) = texto[ini..fim].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            ini += ch.len_utf8();
        } else {
            break;
        }
    }
    while fim > ini {
        let Some(ch) = texto[ini..fim].chars().next_back() else {
            break;
        };
        if ch.is_whitespace() {
            fim -= ch.len_utf8();
        } else {
            break;
        }
    }
    while ini < fim {
        let Some(ch) = texto[ini..fim].chars().next() else {
            break;
        };
        if matches!(ch, '(' | '[' | '{' | '"' | '\'') {
            ini += ch.len_utf8();
        } else {
            break;
        }
    }
    while fim > ini {
        let Some(ch) = texto[ini..fim].chars().next_back() else {
            break;
        };
        if matches!(ch, ',' | ';' | ':' | '!' | '?' | '"' | '\'') {
            fim -= ch.len_utf8();
        } else if let Some(abre) = match ch {
            ')' => Some('('),
            ']' => Some('['),
            '}' => Some('{'),
            _ => None,
        } {
            let sub = &texto[ini..fim];
            let n_abre = sub.chars().filter(|&c| c == abre).count();
            let n_fech = sub.chars().filter(|&c| c == ch).count();
            if n_abre < n_fech {
                fim -= ch.len_utf8();
            } else {
                break;
            }
        } else {
            break;
        }
    }

    const SUFIXOS_ORG: &[&str] = &[
        "s.a.", "ltda.", "cia.", "inc.", "corp.", "c.v.", "s.r.l.", "s.a.s.", "s.a.c.", "s.c.",
        "r.l.", "s.a.b.", "s.a.p.i.", "asoc.", "spa.", "s.a.e.",
    ];
    const SUFIXOS_ENDERECO: &[&str] = &["d.c.", "d.f.", "s.n.", "n.l.", "b.c.", "s.l.p.", "q.roo."];

    while fim > ini && texto[ini..fim].ends_with('.') {
        let sub = &texto[ini..fim];
        if sub.ends_with("..") {
            fim -= 1;
            continue;
        }
        let lower = sub.to_lowercase();
        if rotulo == "ORG" && SUFIXOS_ORG.iter().any(|suf| lower.ends_with(suf)) {
            break;
        }
        if rotulo == "ENDERECO" && SUFIXOS_ENDERECO.iter().any(|suf| lower.ends_with(suf)) {
            break;
        }
        if rotulo == "PESSOA" {
            let sufixo_nome =
                sub.ends_with("Jr.") || sub.ends_with("Sr.") || sub.ends_with("Filho.");
            let inicial_isolada = {
                let mut rev = sub.chars().rev();
                let _ponto = rev.next();
                match (rev.next(), rev.next()) {
                    (Some(letra), None) => letra.is_alphabetic(),
                    (Some(letra), Some(' ')) => letra.is_alphabetic(),
                    _ => false,
                }
            };
            if sufixo_nome || inicial_isolada {
                break;
            }
        }
        fim -= 1;
    }

    if fim > ini {
        Some((ini, fim))
    } else {
        None
    }
}

/// Converte sequencia BIOES validada + offsets em bytes `[L]` para `Vec<SpanNeural>`,
/// aplicando trim canonico sobre `texto` (espelho de `decodificar_bioes_para_spans`).
pub fn decodificar_spans_bioes_com_texto(
    texto: &str,
    tag_ids: &[usize],
    probs: &[f32],
    byte_offsets: &[(usize, usize)],
    labels: &[&str],
) -> Vec<SpanNeural> {
    let brutos = decodificar_spans_bioes(tag_ids, probs, byte_offsets, labels);
    let mut out = Vec::with_capacity(brutos.len());
    for sp in brutos {
        if let Some((ini, fim)) = trim_span_canonico(texto, &sp.rotulo, sp.inicio_byte, sp.fim_byte)
        {
            out.push(SpanNeural {
                rotulo: sp.rotulo,
                inicio_byte: ini,
                fim_byte: fim,
                confianca: sp.confianca,
            });
        }
    }
    out
}

/// Converte sequencia BIOES validada + offsets em bytes `[L]` para `Vec<SpanNeural>`.
pub fn decodificar_spans_bioes(
    tag_ids: &[usize],
    probs: &[f32],
    byte_offsets: &[(usize, usize)],
    labels: &[&str],
) -> Vec<SpanNeural> {
    let mut out = Vec::new();
    let mut cur: Option<(String, usize, usize, f32, usize)> = None;
    for ((&tid, &pr), &(a, b)) in tag_ids.iter().zip(probs.iter()).zip(byte_offsets.iter()) {
        if a >= b {
            continue;
        }
        let tag = labels.get(tid).copied().unwrap_or("O");
        if tag == "O" {
            if let Some((r, i, f, s, c)) = cur.take() {
                out.push(SpanNeural {
                    rotulo: r,
                    inicio_byte: i,
                    fim_byte: f,
                    confianca: s / c as f32,
                });
            }
            continue;
        }
        if let Some(rot) = tag.strip_prefix("S-") {
            if let Some((r, i, f, s, c)) = cur.take() {
                out.push(SpanNeural {
                    rotulo: r,
                    inicio_byte: i,
                    fim_byte: f,
                    confianca: s / c as f32,
                });
            }
            out.push(SpanNeural {
                rotulo: rot.to_string(),
                inicio_byte: a,
                fim_byte: b,
                confianca: pr,
            });
        } else if let Some(rot) = tag.strip_prefix("B-") {
            if let Some((r, i, f, s, c)) = cur.take() {
                out.push(SpanNeural {
                    rotulo: r,
                    inicio_byte: i,
                    fim_byte: f,
                    confianca: s / c as f32,
                });
            }
            cur = Some((rot.to_string(), a, b, pr, 1));
        } else if let Some(rot) = tag.strip_prefix("I-") {
            if let Some((ref r, _, ref mut f, ref mut s, ref mut c)) = cur {
                if r == rot {
                    *f = b;
                    *s += pr;
                    *c += 1;
                }
            }
        } else if let Some(rot) = tag.strip_prefix("E-") {
            if let Some((r, i, _, s, c)) = cur.take() {
                if r == rot {
                    out.push(SpanNeural {
                        rotulo: r,
                        inicio_byte: i,
                        fim_byte: b,
                        confianca: (s + pr) / (c + 1) as f32,
                    });
                }
            }
        }
    }
    if let Some((r, i, f, s, c)) = cur.take() {
        out.push(SpanNeural {
            rotulo: r,
            inicio_byte: i,
            fim_byte: f,
            confianca: s / c as f32,
        });
    }
    out
}

// ===========================================================================
// Reconciliacao, coreferencia local, mascara e restauracao
// ===========================================================================

fn norm_mencao(valor: &str) -> String {
    let mut s = String::with_capacity(valor.len());
    for ch in valor.trim().to_lowercase().nfkd() {
        let u = ch as u32;
        if (0x0300..=0x036F).contains(&u) {
            continue;
        }
        s.push(ch);
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn tokens_significativos_nome(valor: &str) -> Vec<String> {
    norm_mencao(valor)
        .split_whitespace()
        .filter(|t| t.chars().count() >= 2 && !PARTICULAS_NOME.contains(t))
        .map(|t| t.to_string())
        .collect()
}

fn is_subset(a: &[String], b: &[String]) -> bool {
    a.iter().all(|x| b.iter().any(|y| y == x))
}

fn resolver_entidade_pessoa(valor: &str, grupos: &[(String, Vec<String>)]) -> Option<String> {
    let norm = norm_mencao(valor);
    let toks = tokens_significativos_nome(valor);
    if toks.is_empty() {
        return None;
    }
    for (eid, g_toks) in grupos {
        if g_toks.join(" ") == norm || g_toks == &toks {
            return Some(eid.clone());
        }
    }
    let mut cands: Vec<String> = Vec::new();
    for (eid, g_toks) in grupos {
        if g_toks.is_empty() {
            continue;
        }
        if is_subset(&toks, g_toks) && (toks.len() == 1 || toks[0] == g_toks[0]) {
            cands.push(eid.clone());
        } else if is_subset(g_toks, &toks) && (g_toks.len() == 1 || g_toks[0] == toks[0]) {
            cands.push(eid.clone());
        }
    }
    if cands.len() == 1 {
        Some(cands.remove(0))
    } else {
        None
    }
}

fn unir_enderecos_adjacentes(texto: &str, spans: Vec<SpanNeural>) -> Vec<SpanNeural> {
    let mut enderecos: Vec<SpanNeural> = spans
        .iter()
        .filter(|s| s.rotulo == "ENDERECO")
        .cloned()
        .collect();
    let mut outros: Vec<SpanNeural> = spans
        .into_iter()
        .filter(|s| s.rotulo != "ENDERECO")
        .collect();
    enderecos.sort_by_key(|s| (s.inicio_byte, s.fim_byte));

    let mut unidos: Vec<SpanNeural> = Vec::new();
    for s in enderecos {
        if let Some(last) = unidos.last_mut() {
            if s.inicio_byte <= last.fim_byte {
                last.fim_byte = last.fim_byte.max(s.fim_byte);
                last.confianca = last.confianca.min(s.confianca);
                continue;
            }
            let gap = &texto[last.fim_byte..s.inicio_byte];
            if gap.len() <= 3 && gap.chars().all(|c| c.is_whitespace() || c == ',') {
                last.fim_byte = last.fim_byte.max(s.fim_byte);
                last.confianca = last.confianca.min(s.confianca);
                continue;
            }
        }
        unidos.push(s);
    }
    outros.extend(unidos);
    outros
}

/// Pipeline completo de pos-processamento:
/// 1. Extrai deterministicos (Rust)
/// 2. Une ENDERECOs neurais adjacentes e absorve CEP contiguo/interno
/// 3. Reconcilia deterministico > neural
/// 4. Aplica coreferencia local, placeholders sem colisao e mascaramento reversivel
pub fn redigir(
    texto: &str,
    perfil: Perfil,
    regions: u32,
    neurais_entrada: Vec<SpanNeural>,
    incluir_nao_mascarados: bool,
) -> SaidaContrato {
    let mut dets = extrair_deterministicos(texto, regions, perfil);
    let mut neurais = unir_enderecos_adjacentes(texto, neurais_entrada);

    // Regra taxonomia_v5: CEP contiguo ou interno a ENDERECO neural e absorvido pelo ENDERECO
    let mut cep_absorvidos = vec![false; dets.len()];
    for n in &mut neurais {
        if n.rotulo != "ENDERECO" {
            continue;
        }
        for (idx, d) in dets.iter().enumerate() {
            if d.rotulo != "CEP" {
                continue;
            }
            let interno = d.inicio_byte >= n.inicio_byte && d.fim_byte <= n.fim_byte;
            let contiguo_dir = d.inicio_byte >= n.fim_byte && d.inicio_byte <= n.fim_byte + 10 && {
                let entre = texto[n.fim_byte..d.inicio_byte].to_ascii_lowercase();
                let limpo = entre.replace("cep", "");
                limpo
                    .chars()
                    .all(|c| c.is_whitespace() || matches!(c, ',' | ':' | '-' | '.'))
            };
            let contiguo_esq = n.inicio_byte >= d.fim_byte && n.inicio_byte <= d.fim_byte + 6 && {
                let entre = &texto[d.fim_byte..n.inicio_byte];
                entre
                    .chars()
                    .all(|c| c.is_whitespace() || matches!(c, ',' | ':' | '-'))
            };
            if interno || contiguo_dir || contiguo_esq {
                n.inicio_byte = n.inicio_byte.min(d.inicio_byte);
                n.fim_byte = n.fim_byte.max(d.fim_byte);
                cep_absorvidos[idx] = true;
            }
        }
    }
    let mut dets_finais = Vec::with_capacity(dets.len());
    for (idx, d) in dets.drain(..).enumerate() {
        if !cep_absorvidos[idx] {
            dets_finais.push(d);
        }
    }

    // Reconciliacao: deterministico vence neural em qualquer sobreposicao
    struct Bruto {
        rotulo: String,
        inicio_byte: usize,
        fim_byte: usize,
        confianca: f32,
        origem: &'static str,
    }
    let mut unificados: Vec<Bruto> = dets_finais
        .into_iter()
        .map(|d| Bruto {
            rotulo: d.rotulo.to_string(),
            inicio_byte: d.inicio_byte,
            fim_byte: d.fim_byte,
            confianca: 1.0,
            origem: "deterministico",
        })
        .collect();

    neurais.sort_by_key(|s| (s.inicio_byte, std::cmp::Reverse(s.fim_byte)));
    for n in neurais {
        if n.inicio_byte >= n.fim_byte || n.fim_byte > texto.len() {
            continue;
        }
        if !texto.is_char_boundary(n.inicio_byte) || !texto.is_char_boundary(n.fim_byte) {
            continue;
        }
        let colide = unificados
            .iter()
            .any(|u| !(n.fim_byte <= u.inicio_byte || n.inicio_byte >= u.fim_byte));
        if !colide {
            unificados.push(Bruto {
                rotulo: n.rotulo,
                inicio_byte: n.inicio_byte,
                fim_byte: n.fim_byte,
                confianca: n.confianca.clamp(0.0, 1.0),
                origem: "modelo",
            });
        }
    }
    unificados.sort_by_key(|s| (s.inicio_byte, s.fim_byte));

    let char_to_byte = tabela_char_para_byte(texto);
    let mut cont_placeholder: HashMap<String, usize> = HashMap::new();
    let mut placeholder_por_chave: HashMap<(String, String), String> = HashMap::new();
    let mut cont_entidade: HashMap<String, usize> = HashMap::new();
    let mut entidade_por_chave: HashMap<(String, String), String> = HashMap::new();
    let mut grupos_pessoa: Vec<(String, Vec<String>)> = Vec::new();
    let mut mapa_restauracao: Vec<(String, String)> = Vec::new();
    let mut itens: Vec<ItemContrato> = Vec::new();

    for s in unificados {
        let mascarar_item = s.rotulo != "ORG";
        if !mascarar_item && !incluir_nao_mascarados {
            continue;
        }
        let valor = texto[s.inicio_byte..s.fim_byte].to_string();
        let inicio_char = byte_para_char(&char_to_byte, s.inicio_byte).unwrap_or(0);
        let fim_char = byte_para_char(&char_to_byte, s.fim_byte).unwrap_or(inicio_char);

        let eid = if s.rotulo == "PESSOA" {
            if let Some(found) = resolver_entidade_pessoa(&valor, &grupos_pessoa) {
                let novos = tokens_significativos_nome(&valor);
                for (g_eid, g_toks) in &mut grupos_pessoa {
                    if g_eid == &found && novos.len() > g_toks.len() {
                        *g_toks = novos;
                        break;
                    }
                }
                found
            } else {
                let c = cont_entidade.entry(s.rotulo.clone()).or_insert(0);
                *c += 1;
                let id = format!("{}_{}", s.rotulo, *c);
                grupos_pessoa.push((id.clone(), tokens_significativos_nome(&valor)));
                id
            }
        } else {
            let chave = (s.rotulo.clone(), norm_mencao(&valor));
            if let Some(existing) = entidade_por_chave.get(&chave) {
                existing.clone()
            } else {
                let c = cont_entidade.entry(s.rotulo.clone()).or_insert(0);
                *c += 1;
                let id = format!("{}_{}", s.rotulo, *c);
                entidade_por_chave.insert(chave, id.clone());
                id
            }
        };

        let placeholder = if mascarar_item {
            let chave_ph = (s.rotulo.clone(), valor.clone());
            if let Some(existing) = placeholder_por_chave.get(&chave_ph) {
                Some(existing.clone())
            } else {
                let c = cont_placeholder.entry(s.rotulo.clone()).or_insert(0);
                *c += 1;
                let mut cand = format!("[{}_{}]", s.rotulo, *c);
                while texto.contains(&cand) || mapa_restauracao.iter().any(|(k, _)| k == &cand) {
                    *c += 1;
                    cand = format!("[{}_{}]", s.rotulo, *c);
                }
                placeholder_por_chave.insert(chave_ph, cand.clone());
                mapa_restauracao.push((cand.clone(), valor.clone()));
                Some(cand)
            }
        } else {
            None
        };

        itens.push(ItemContrato {
            rotulo: s.rotulo,
            inicio: inicio_char,
            fim: fim_char,
            inicio_byte: s.inicio_byte,
            fim_byte: s.fim_byte,
            valor,
            placeholder,
            entidade_id: eid,
            confianca: s.confianca,
            origem: s.origem,
            mascarado: mascarar_item,
        });
    }

    // Constroi textoMascarado em passe unico
    let mut texto_mascarado = String::with_capacity(texto.len() + 64);
    let mut cursor = 0usize;
    for item in &itens {
        if !item.mascarado {
            continue;
        }
        if item.inicio_byte < cursor {
            continue;
        }
        texto_mascarado.push_str(&texto[cursor..item.inicio_byte]);
        if let Some(ref ph) = item.placeholder {
            texto_mascarado.push_str(ph);
        }
        cursor = item.fim_byte;
    }
    texto_mascarado.push_str(&texto[cursor..]);

    SaidaContrato {
        perfil,
        texto_sha256: sha256_hex(texto.as_bytes()),
        texto_mascarado,
        itens,
        mapa_restauracao,
    }
}

/// Restaura texto mascarado em passe unico (imune a substituicao encadeada).
pub fn restaurar(texto_mascarado: &str, mapa: &[(String, String)]) -> String {
    if mapa.is_empty() {
        return texto_mascarado.to_string();
    }
    let mut ordenado: Vec<&(String, String)> = mapa.iter().collect();
    ordenado.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let mut out = String::with_capacity(texto_mascarado.len());
    let mut i = 0usize;
    let bytes = texto_mascarado.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut matched = false;
            for (k, v) in &ordenado {
                if texto_mascarado[i..].starts_with(k.as_str()) {
                    out.push_str(v);
                    i += k.len();
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }
        let ch = texto_mascarado[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn json_escape(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Serializa `SaidaContrato` para o JSON exato do `atlantico-redact/1.0`.
pub fn serializar_json(saida: &SaidaContrato) -> String {
    use std::fmt::Write;
    let mut out =
        String::with_capacity(saida.texto_mascarado.len() + saida.itens.len() * 140 + 256);
    out.push_str("{\"versao_contrato\":");
    json_escape(VERSAO_CONTRATO, &mut out);
    out.push_str(",\"versao_taxonomia\":");
    json_escape(VERSAO_TAXONOMIA, &mut out);
    out.push_str(",\"perfil\":");
    json_escape(saida.perfil.as_str(), &mut out);
    out.push_str(",\"texto_sha256\":");
    json_escape(&saida.texto_sha256, &mut out);
    out.push_str(",\"textoMascarado\":");
    json_escape(&saida.texto_mascarado, &mut out);
    out.push_str(",\"itens\":[");
    for (idx, it) in saida.itens.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"rotulo\":");
        json_escape(&it.rotulo, &mut out);
        let _ = write!(
            &mut out,
            ",\"inicio\":{},\"fim\":{},\"inicio_byte\":{},\"fim_byte\":{},\"valor\":",
            it.inicio, it.fim, it.inicio_byte, it.fim_byte
        );
        json_escape(&it.valor, &mut out);
        out.push_str(",\"placeholder\":");
        match &it.placeholder {
            Some(ph) => json_escape(ph, &mut out),
            None => out.push_str("null"),
        }
        out.push_str(",\"entidade_id\":");
        json_escape(&it.entidade_id, &mut out);
        let _ = write!(&mut out, ",\"confianca\":{:.6},\"origem\":", it.confianca);
        json_escape(it.origem, &mut out);
        let _ = write!(&mut out, ",\"mascarado\":{},\"bbox\":null}}", it.mascarado);
    }
    out.push_str("],\"mapaRestauracao\":{");
    for (idx, (k, v)) in saida.mapa_restauracao.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        json_escape(k, &mut out);
        out.push(':');
        json_escape(v, &mut out);
    }
    out.push_str("}}");
    out
}

/// Parseia JSON simples de lista de spans neurais `[{"rotulo":"PESSOA","inicio_byte":0,"fim_byte":5,"confianca":0.95}]`
/// usando o parser JSON ja existente em `crate::json`.
pub fn parsear_neurais_json(raw: &str) -> Result<Vec<SpanNeural>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let val = crate::json::parse(trimmed)?;
    let arr = val
        .as_array()
        .ok_or_else(|| "neurais_json deve ser array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, elem) in arr.iter().enumerate() {
        let rot = elem
            .get("rotulo")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("neural[{i}].rotulo ausente"))?
            .to_string();
        let ib = elem
            .get("inicio_byte")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("neural[{i}].inicio_byte ausente"))? as usize;
        let fb = elem
            .get("fim_byte")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("neural[{i}].fim_byte ausente"))? as usize;
        let conf = match elem.get("confianca") {
            Some(crate::json::Value::Num(n)) => *n as f32,
            _ => 1.0,
        };
        out.push(SpanNeural {
            rotulo: rot,
            inicio_byte: ib,
            fim_byte: fb,
            confianca: conf,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redact::det::REGION_ONDA1;

    #[test]
    fn viterbi_bioes_bloqueia_tags_orfas() {
        let labels = ["O", "B-PESSOA", "I-PESSOA", "E-PESSOA", "S-PESSOA"];
        // Token 0 tenta I-PESSOA (invalido), deve cair para B-PESSOA -> E-PESSOA
        let emissions = [0.1, 2.0, 9.0, 0.1, 0.1, 0.1, 0.1, 0.1, 2.5, 0.1];
        let path = viterbi_bioes(&emissions, None, 2, &labels).unwrap();
        assert_eq!(path, vec![1, 3]);
        let spans = decodificar_spans_bioes(&path, &[0.9, 0.95], &[(0, 5), (6, 11)], &labels);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].rotulo, "PESSOA");
        assert_eq!((spans[0].inicio_byte, spans[0].fim_byte), (0, 11));
    }

    #[test]
    fn cep_contiguo_absorvido_por_endereco_e_roundtrip_exato() {
        let txt = "Maria da Silva mora na Rua A, 10, Centro - SP, CEP 01310-100. Maria confirmou.";
        let end_i = txt.find("Rua A, 10, Centro - SP").unwrap();
        let end_f = end_i + "Rua A, 10, Centro - SP".len();
        let p2_i = txt.rfind("Maria").unwrap();
        let neurais = vec![
            SpanNeural {
                rotulo: "PESSOA".into(),
                inicio_byte: 0,
                fim_byte: 14,
                confianca: 0.98,
            },
            SpanNeural {
                rotulo: "ENDERECO".into(),
                inicio_byte: end_i,
                fim_byte: end_f,
                confianca: 0.95,
            },
            SpanNeural {
                rotulo: "PESSOA".into(),
                inicio_byte: p2_i,
                fim_byte: p2_i + 5,
                confianca: 0.92,
            },
        ];
        let s = redigir(txt, Perfil::Strict, REGION_ONDA1, neurais, false);
        assert_eq!(s.itens.len(), 3);
        assert_eq!(s.itens[1].rotulo, "ENDERECO");
        assert_eq!(s.itens[1].valor, "Rua A, 10, Centro - SP, CEP 01310-100");
        assert_eq!(s.itens[0].entidade_id, "PESSOA_1");
        assert_eq!(s.itens[2].entidade_id, "PESSOA_1");
        assert_eq!(restaurar(&s.texto_mascarado, &s.mapa_restauracao), txt);
    }

    #[test]
    fn trim_span_preserva_siglas_hispanicas_e_parenteses_balanceados() {
        let casos = [
            (
                "ORG",
                "Constructora Andina S.R.L.",
                "Constructora Andina S.R.L.",
            ),
            ("ORG", "Grupo Soluciones S.A.S..", "Grupo Soluciones S.A.S."),
            ("ORG", "Comercial Lima S.A.C.,", "Comercial Lima S.A.C."),
            (
                "ENDERECO",
                "Av. El Dorado 4859, Bogotá D.C.",
                "Av. El Dorado 4859, Bogotá D.C.",
            ),
            (
                "ENDERECO",
                "Av. Independencia 2667 (CP B7600)",
                "Av. Independencia 2667 (CP B7600)",
            ),
            (
                "ENDERECO",
                "Av. Independencia 2667 (CP B7600))",
                "Av. Independencia 2667 (CP B7600)",
            ),
            ("PESSOA", "João Silva.", "João Silva"),
            ("PESSOA", "Carlos Mendes Jr.", "Carlos Mendes Jr."),
            ("PESSOA", "Ana M.", "Ana M."),
        ];
        for (rot, bruto, esp) in casos {
            let (i, f) = trim_span_canonico(bruto, rot, 0, bruto.len()).unwrap();
            assert_eq!(&bruto[i..f], esp, "falha em {rot}: `{bruto}`");
        }
    }
}
