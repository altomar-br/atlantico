//! F2.1: Mapa reversivel exato de offsets UTF-8 e caracteres Unicode.
//!
//! Normaliza o texto (NFC por cluster + colapso de espacos) preservando
//! sempre o intervalo exato `[orig_byte_start, orig_byte_end)` para cada
//! caractere normalizado — inclusive quando NFC altera o numero de codepoints
//! (ex.: NFD `o` + `\u{0301}` -> `ó`) ou em emojis/ligaduras/CRLF.

use unicode_normalization::UnicodeNormalization;

/// Mapa bidirecional entre texto normalizado e texto original.
#[derive(Debug, Clone)]
pub struct MapaNormalizacao {
    pub normalizado: String,
    /// Para cada char `i` de `normalizado`, intervalo `[byte_ini, byte_fim)` no texto original.
    pub orig_byte_ranges: Vec<(usize, usize)>,
    /// Tabela `char_para_byte[c] = byte_offset` do texto original (len = n_chars_orig + 1).
    pub orig_char_to_byte: Vec<usize>,
}

/// Constroi tabela `char_idx -> byte_offset` do texto original (len = chars + 1).
pub fn tabela_char_para_byte(texto: &str) -> Vec<usize> {
    let mut out = Vec::with_capacity(texto.chars().count() + 1);
    for (byte_idx, _) in texto.char_indices() {
        out.push(byte_idx);
    }
    out.push(texto.len());
    out
}

/// Converte um byte offset valido do texto original para char offset (busca binaria).
pub fn byte_para_char(char_to_byte: &[usize], byte_off: usize) -> Option<usize> {
    char_to_byte.binary_search(&byte_off).ok()
}

/// Verifica se um codepoint e marca combinante (combining mark) para agrupar NFD.
fn is_combining_mark(ch: char) -> bool {
    let u = ch as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Normaliza em NFC por cluster base+marcas e colapsa espacos consecutivos em `' '`,
/// mantendo mapeamento exato de bytes para o texto original sem fallback silencioso.
pub fn normalizar_com_mapa(texto: &str) -> MapaNormalizacao {
    let orig_char_to_byte = tabela_char_para_byte(texto);
    let mut normalizado = String::with_capacity(texto.len());
    let mut orig_byte_ranges: Vec<(usize, usize)> = Vec::with_capacity(texto.len());

    let chars: Vec<(usize, char)> = texto.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let (b_start, ch) = chars[i];
        if ch.is_whitespace() {
            // consome bloco contiguo de espacos (inclui \r\n, tabs, NBSP)
            let mut j = i + 1;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            let b_end = if j < n { chars[j].0 } else { texto.len() };
            if !normalizado.is_empty() && !normalizado.ends_with(' ') {
                normalizado.push(' ');
                orig_byte_ranges.push((b_start, b_end));
            }
            i = j;
            continue;
        }

        // agrupa caractere base + marcas combinantes (ex.: NFD `a` + `\u{0301}`)
        let mut j = i + 1;
        while j < n && is_combining_mark(chars[j].1) {
            j += 1;
        }
        let b_end = if j < n { chars[j].0 } else { texto.len() };
        let cluster = &texto[b_start..b_end];
        for nfc_ch in cluster.nfc() {
            normalizado.push(nfc_ch);
            orig_byte_ranges.push((b_start, b_end));
        }
        i = j;
    }

    // remove espaco final se houver
    while normalizado.ends_with(' ') {
        normalizado.pop();
        orig_byte_ranges.pop();
    }

    MapaNormalizacao {
        normalizado,
        orig_byte_ranges,
        orig_char_to_byte,
    }
}

impl MapaNormalizacao {
    /// Mapeia intervalo em caracteres `[norm_char_ini, norm_char_fim)` do texto normalizado
    /// para `(orig_byte_ini, orig_byte_fim)` no texto original.
    pub fn span_bytes_original(
        &self,
        norm_char_ini: usize,
        norm_char_fim: usize,
    ) -> Option<(usize, usize)> {
        if norm_char_ini >= norm_char_fim || norm_char_fim > self.orig_byte_ranges.len() {
            return None;
        }
        let b_ini = self.orig_byte_ranges[norm_char_ini].0;
        let b_fim = self.orig_byte_ranges[norm_char_fim - 1].1;
        if b_ini < b_fim {
            Some((b_ini, b_fim))
        } else {
            None
        }
    }

    /// Mapeia intervalo em caracteres normalizados para `(orig_char_ini, orig_char_fim)`.
    pub fn span_chars_original(
        &self,
        norm_char_ini: usize,
        norm_char_fim: usize,
    ) -> Option<(usize, usize)> {
        let (bi, bf) = self.span_bytes_original(norm_char_ini, norm_char_fim)?;
        let ci = byte_para_char(&self.orig_char_to_byte, bi)?;
        let cf = byte_para_char(&self.orig_char_to_byte, bf)?;
        Some((ci, cf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfd_emoji_crlf_preservam_bytes_exatos() {
        let orig = "  Ola\u{0301}  👋\r\nJoa\u{0303}o   da Silva  ";
        let mapa = normalizar_com_mapa(orig);
        assert_eq!(mapa.normalizado, "Ol\u{00e1} 👋 Jo\u{00e3}o da Silva");

        let norm_chars: Vec<char> = mapa.normalizado.chars().collect();
        let alvo = "Jo\u{00e3}o da Silva";
        let pos_byte = mapa.normalizado.find(alvo).unwrap();
        let c_ini = mapa.normalizado[..pos_byte].chars().count();
        let c_fim = c_ini + alvo.chars().count();
        assert!(c_fim <= norm_chars.len());

        let (bi, bf) = mapa.span_bytes_original(c_ini, c_fim).unwrap();
        assert_eq!(&orig[bi..bf], "Joa\u{0303}o   da Silva");

        let (ci, cf) = mapa.span_chars_original(c_ini, c_fim).unwrap();
        let orig_sub: String = orig.chars().skip(ci).take(cf - ci).collect();
        assert_eq!(orig_sub, "Joa\u{0303}o   da Silva");
    }
}
