//! Pre-tokenizacao identica ao `Split` do tokenizer.json (behavior `Isolated`), regex:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//! | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! Implementado como automato streaming direto em bytes UTF-8 (zero alocacoes):
//! cada ramo equivale exatamente ao resultado do backtracking da expressao.

use crate::unicode_tables::{LETTER, NUMBER};

/// Regex esperada em `pre_tokenizer.pretokenizers[0].pattern.Regex` (validada no carregamento).
pub const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const CLS_SYMBOL: u8 = 0;
const CLS_LETTER: u8 = 1;
const CLS_NUMBER: u8 = 2;
const CLS_SPACE: u8 = 3;
const CLS_NEWLINE: u8 = 4;

/// Tabela O(1) para `U+0000..=U+00FF` (ASCII + Latin-1, cobrindo todos os acentos do PT-BR).
const LATIN1_CLASS: [u8; 256] = {
    let mut t = [CLS_SYMBOL; 256];
    let mut c = 0usize;
    while c < 256 {
        t[c] = match c as u8 {
            b'\r' | b'\n' => CLS_NEWLINE,
            0x09 | 0x0B | 0x0C | 0x20 | 0x85 | 0xA0 => CLS_SPACE,
            b'0'..=b'9' | 0xB2 | 0xB3 | 0xB9 | 0xBC..=0xBE => CLS_NUMBER,
            b'A'..=b'Z'
            | b'a'..=b'z'
            | 0xAA
            | 0xB5
            | 0xBA
            | 0xC0..=0xD6
            | 0xD8..=0xF6
            | 0xF8..=0xFF => CLS_LETTER,
            _ => CLS_SYMBOL,
        };
        c += 1;
    }
    t
};

#[inline]
fn in_table(t: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    t.binary_search_by(|&(lo, hi)| {
        if c < lo {
            std::cmp::Ordering::Greater
        } else if c > hi {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

#[inline(always)]
fn class_of(c: char) -> u8 {
    let cp = c as u32;
    if cp < 256 {
        return LATIN1_CLASS[cp as usize];
    }
    if in_table(&LETTER, c) {
        CLS_LETTER
    } else if in_table(&NUMBER, c) {
        CLS_NUMBER
    } else if c.is_whitespace() {
        CLS_SPACE
    } else {
        CLS_SYMBOL
    }
}

/// Decodifica o proximo caractere a partir do byte offset `pos` (fronteira UTF-8).
#[inline(always)]
fn next_char(s: &str, pos: usize) -> Option<(char, usize)> {
    let bytes = s.as_bytes();
    let b0 = *bytes.get(pos)?;
    if b0 < 0x80 {
        return Some((b0 as char, pos + 1));
    }
    if b0 < 0xE0 {
        // 2-byte UTF-8 (U+0080..=U+07FF): cobre toda a acentuacao PT-BR sem percorrer `chars()`.
        let cp = (((b0 & 0x1F) as u32) << 6) | ((bytes[pos + 1] & 0x3F) as u32);
        if let Some(c) = char::from_u32(cp) {
            return Some((c, pos + 2));
        }
    }
    let c = s[pos..].chars().next()?;
    Some((c, pos + c.len_utf8()))
}

#[inline(always)]
fn run_letters(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() {
        let b0 = bytes[pos];
        if b0 < 0x80 {
            if LATIN1_CLASS[b0 as usize] == CLS_LETTER {
                pos += 1;
                continue;
            }
            break;
        }
        if b0 <= 0xC3 {
            let cp = (((b0 & 0x1F) as usize) << 6) | ((bytes[pos + 1] & 0x3F) as usize);
            if LATIN1_CLASS[cp] == CLS_LETTER {
                pos += 2;
                continue;
            }
            break;
        }
        let Some((c, next)) = next_char(s, pos) else {
            break;
        };
        if class_of(c) == CLS_LETTER {
            pos = next;
        } else {
            break;
        }
    }
    pos
}

#[inline(always)]
fn run_symbols(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() {
        let b0 = bytes[pos];
        if b0 < 0x80 {
            if LATIN1_CLASS[b0 as usize] == CLS_SYMBOL {
                pos += 1;
                continue;
            }
            break;
        }
        if b0 <= 0xC3 {
            let cp = (((b0 & 0x1F) as usize) << 6) | ((bytes[pos + 1] & 0x3F) as usize);
            if LATIN1_CLASS[cp] == CLS_SYMBOL {
                pos += 2;
                continue;
            }
            break;
        }
        let Some((c, next)) = next_char(s, pos) else {
            break;
        };
        if class_of(c) == CLS_SYMBOL {
            pos = next;
        } else {
            break;
        }
    }
    pos
}

#[inline(always)]
fn run_newlines(s: &str, mut pos: usize) -> usize {
    let bytes = s.as_bytes();
    while pos < bytes.len() && matches!(bytes[pos], b'\r' | b'\n') {
        pos += 1;
    }
    pos
}

/// Byte final da contracao apos `'`, ou None. `(?i)`: `ſ` (U+017F) dobra para `s`.
#[inline]
fn contraction_end(s: &str, after_quote: usize) -> Option<usize> {
    let eq = |c: char, l: char| c.to_ascii_lowercase() == l || (l == 's' && c == '\u{17f}');
    let (a, p1) = next_char(s, after_quote)?;
    if ['s', 't', 'm', 'd'].iter().any(|&l| eq(a, l)) {
        return Some(p1);
    }
    let (b, p2) = next_char(s, p1)?;
    if (eq(a, 'r') && eq(b, 'e')) || (eq(a, 'v') && eq(b, 'e')) || (eq(a, 'l') && eq(b, 'l')) {
        return Some(p2);
    }
    None
}

/// Fim (exclusivo, em bytes) do match que comeca em `start`.
#[inline]
fn match_end(s: &str, start: usize) -> usize {
    let bytes = s.as_bytes();
    let b0 = bytes[start];

    // Fast-path: espaco + letra (caso mais frequente em texto corrido PT-BR).
    if b0 == b' ' {
        if let Some(&b1) = bytes.get(start + 1) {
            if b1 < 0x80 {
                if LATIN1_CLASS[b1 as usize] == CLS_LETTER {
                    return run_letters(s, start + 2);
                }
            } else if b1 <= 0xC3 {
                let cp = (((b1 & 0x1F) as usize) << 6) | ((bytes[start + 2] & 0x3F) as usize);
                if LATIN1_CLASS[cp] == CLS_LETTER {
                    return run_letters(s, start + 3);
                }
            }
        }
    }

    let (c, next) = next_char(s, start).expect("start dentro de s");
    if c == '\'' {
        if let Some(end) = contraction_end(s, next) {
            return end;
        }
    }

    let cls = class_of(c);
    if cls == CLS_LETTER {
        return run_letters(s, next);
    }
    if cls != CLS_NEWLINE && cls != CLS_NUMBER {
        if let Some((c2, next2)) = next_char(s, next) {
            if class_of(c2) == CLS_LETTER {
                return run_letters(s, next2);
            }
        }
    }
    if cls == CLS_NUMBER {
        let mut p = next;
        for _ in 0..2 {
            let Some((cn, np)) = next_char(s, p) else {
                break;
            };
            if class_of(cn) == CLS_NUMBER {
                p = np;
            } else {
                break;
            }
        }
        return p;
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    if cls == CLS_SYMBOL {
        return run_newlines(s, run_symbols(s, next));
    }
    if c == ' ' {
        let sym_end = run_symbols(s, next);
        if sym_end > next {
            return run_newlines(s, sym_end);
        }
    }

    // Restante: `c` e espaco em branco (\s*[\r\n]+ | \s+(?!\S) | \s+).
    let mut p = start;
    let mut prev_p = start;
    let mut count = 0usize;
    let mut last_nl_end = None;
    while let Some((cw, np)) = next_char(s, p) {
        let cl = class_of(cw);
        if cl == CLS_NEWLINE {
            last_nl_end = Some(np);
        } else if cl != CLS_SPACE {
            break;
        }
        prev_p = p;
        p = np;
        count += 1;
    }
    if let Some(end) = last_nl_end {
        return end;
    }
    if p == s.len() || count == 1 {
        return p;
    }
    prev_p
}

/// Iterador zero-copy sobre as pecas pre-tokenizadas de `text`.
pub struct SplitIter<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Iterator for SplitIter<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.text.len() {
            return None;
        }
        let end = match_end(self.text, self.pos);
        let piece = &self.text[self.pos..end];
        self.pos = end;
        Some(piece)
    }
}

/// Itera sobre as pecas de `text` conforme a regex, sem alocacoes.
#[inline]
pub fn split_iter(text: &str) -> SplitIter<'_> {
    SplitIter { text, pos: 0 }
}

/// Divide `text` em pedacos conforme a regex, cobrindo o texto inteiro sem sobreposicao.
pub fn split(text: &str) -> Vec<&str> {
    split_iter(text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Implementacao de referencia original sobre `Vec<char>` para validar paridade exata.
    fn split_ref(text: &str) -> Vec<&str> {
        let is_letter_ref = |c: char| {
            if c.is_ascii() {
                c.is_ascii_alphabetic()
            } else {
                in_table(&LETTER, c)
            }
        };
        let is_number_ref = |c: char| {
            if c.is_ascii() {
                c.is_ascii_digit()
            } else {
                in_table(&NUMBER, c)
            }
        };
        let is_nl = |c: char| c == '\r' || c == '\n';
        let is_sym = |c: char| !c.is_whitespace() && !is_letter_ref(c) && !is_number_ref(c);
        let run = |cs: &[char], from: usize, pred: &dyn Fn(char) -> bool| -> usize {
            from + cs[from..].iter().take_while(|&&c| pred(c)).count()
        };
        let contraction = |rest: &[char]| -> Option<usize> {
            let eq = |c: char, l: char| c.to_ascii_lowercase() == l || (l == 's' && c == '\u{17f}');
            match rest {
                [a, ..] if ['s', 't', 'm', 'd'].iter().any(|&l| eq(*a, l)) => Some(1),
                [a, b, ..]
                    if (eq(*a, 'r') && eq(*b, 'e'))
                        || (eq(*a, 'v') && eq(*b, 'e'))
                        || (eq(*a, 'l') && eq(*b, 'l')) =>
                {
                    Some(2)
                }
                _ => None,
            }
        };

        let (offs, cs): (Vec<usize>, Vec<char>) = text.char_indices().unzip();
        let off = |k: usize| offs.get(k).copied().unwrap_or(text.len());
        let mut out = Vec::new();
        let mut i = 0;
        let n = cs.len();
        while i < n {
            let c = cs[i];
            let e = if c == '\'' && contraction(&cs[i + 1..]).is_some() {
                i + 1 + contraction(&cs[i + 1..]).unwrap()
            } else if is_letter_ref(c) {
                run(&cs, i, &is_letter_ref)
            } else if !is_nl(c) && !is_number_ref(c) && i + 1 < n && is_letter_ref(cs[i + 1]) {
                run(&cs, i + 1, &is_letter_ref)
            } else if is_number_ref(c) {
                i + cs[i..]
                    .iter()
                    .take(3)
                    .take_while(|&&x| is_number_ref(x))
                    .count()
            } else {
                let s = if c == ' ' { i + 1 } else { i };
                let se = run(&cs, s, &is_sym);
                if se > s {
                    run(&cs, se, &is_nl)
                } else {
                    let j = run(&cs, i, &char::is_whitespace);
                    if let Some(k) = (i..j).rev().find(|&k| is_nl(cs[k])) {
                        k + 1
                    } else if j == n || j - i == 1 {
                        j
                    } else {
                        j - 1
                    }
                }
            };
            out.push(&text[off(i)..off(e)]);
            i = e;
        }
        out
    }

    #[test]
    fn latin1_table_matches_unicode_tables_exhaustively() {
        for cp in 0u32..=255 {
            let c = char::from_u32(cp).unwrap();
            let want = if c == '\r' || c == '\n' {
                CLS_NEWLINE
            } else if in_table(&LETTER, c) {
                CLS_LETTER
            } else if in_table(&NUMBER, c) {
                CLS_NUMBER
            } else if c.is_whitespace() {
                CLS_SPACE
            } else {
                CLS_SYMBOL
            };
            assert_eq!(
                LATIN1_CLASS[cp as usize], want,
                "divergencia na tabela Latin-1 para U+{cp:04X} ({c:?})"
            );
        }
    }

    #[test]
    fn splits_words_numbers_symbols_and_spaces() {
        assert_eq!(split("Olá, mundo!"), ["Olá", ",", " mundo", "!"]);
        assert_eq!(split("abc 12345 x"), ["abc", " ", "123", "45", " x"]);
        assert_eq!(split("$abc  $$\n\nz"), ["$abc", " ", " $$\n\n", "z"]);
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("a \n b"), ["a", " \n", " b"]);
        assert_eq!(split("x  "), ["x", "  "]);
    }

    #[test]
    fn splits_contractions_case_insensitively() {
        assert_eq!(
            split("it's I'M WE'LL they're'ſ"),
            ["it", "'s", " I", "'M", " WE", "'LL", " they", "'re", "'ſ"]
        );
        assert_eq!(split("'ola"), ["'ola"]);
    }

    #[test]
    fn covers_text_exactly() {
        let t = " \t\r\n\u{a0}ç1٣ä-—😀\u{301}x'";
        assert_eq!(split(t).concat(), t);
        assert!(split("").is_empty());
    }

    #[test]
    fn streaming_matches_reference_on_edge_cases() {
        let cases = [
            "",
            " ",
            "   ",
            "\r\n\n  \t",
            "Olá, mundo! Ação, coração, órgão, Pão de Açúcar, 123456.",
            "a \u{a0}b \u{2003}\u{a0}c  \u{a0}",
            " \u{a0}\r\n  x   y\n\nz",
            "it's I'M WE'LL they're'ſ 'ola '123 '  'a's",
            " \t\r\n\u{a0}ç1٣ä-—😀\u{301}x'",
            "R$ 1.234,56 — art. 5º § 2º (CF/88) https://altomar.com.br/docs?a=1&b=2",
            " \u{0085}abc ²³¹¼½¾ ªºµ ßÿÀÖØöø",
            "palavra  \u{00a0}palavra2   1234   $$$\r\n\r\nfim",
        ];
        for c in cases {
            assert_eq!(split(c), split_ref(c), "divergencia em: {c:?}");
        }
    }
}
