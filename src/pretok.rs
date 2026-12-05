//! Pre-tokenizacao identica ao `Split` do tokenizer.json (behavior `Isolated`), regex:
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//! | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//! ```
//!
//! Implementado como automato manual (alternativas em ordem, primeira que casa vence),
//! sem motor de regex: cada ramo equivale ao resultado do backtracking da expressao.

use crate::unicode_tables::{LETTER, NUMBER};

/// Regex esperada em `pre_tokenizer.pretokenizers[0].pattern.Regex` (validada no carregamento).
pub const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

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

fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_table(&LETTER, c)
    }
}

fn is_number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_table(&NUMBER, c)
    }
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// `[^\s\p{L}\p{N}]`
fn is_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// Indice do primeiro char a partir de `from` que nao satisfaz `pred`.
fn run(cs: &[char], from: usize, pred: impl Fn(char) -> bool) -> usize {
    from + cs[from..].iter().take_while(|&&c| pred(c)).count()
}

/// Comprimento (em chars) do sufixo da contracao apos `'`, ou None. `(?i)`: `ſ` (U+017F) dobra para `s`.
fn contraction(rest: &[char]) -> Option<usize> {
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
}

/// Fim (exclusivo, em chars) do match que comeca em `i`.
fn match_end(cs: &[char], i: usize) -> usize {
    let c = cs[i];
    let n = cs.len();
    if c == '\'' {
        if let Some(l) = contraction(&cs[i + 1..]) {
            return i + 1 + l;
        }
    }
    if is_letter(c) {
        return run(cs, i, is_letter);
    }
    if !is_newline(c) && !is_number(c) && i + 1 < n && is_letter(cs[i + 1]) {
        return run(cs, i + 1, is_letter);
    }
    if is_number(c) {
        return i + cs[i..]
            .iter()
            .take(3)
            .take_while(|&&c| is_number(c))
            .count();
    }
    let s = if c == ' ' { i + 1 } else { i };
    let e = run(cs, s, is_symbol);
    if e > s {
        return run(cs, e, is_newline);
    }
    // restante: c e espaco em branco
    let j = run(cs, i, char::is_whitespace);
    if let Some(k) = (i..j).rev().find(|&k| is_newline(cs[k])) {
        return k + 1; // \s*[\r\n]+
    }
    if j == n || j - i == 1 {
        return j; // \s+(?!\S) ate o fim, ou \s+ de 1 char
    }
    j - 1 // \s+(?!\S): recua 1 para o proximo nao ser \S
}

/// Divide `text` em pedacos conforme a regex, cobrindo o texto inteiro sem sobreposicao.
pub fn split(text: &str) -> Vec<&str> {
    let (offs, cs): (Vec<usize>, Vec<char>) = text.char_indices().unzip();
    let off = |k: usize| offs.get(k).copied().unwrap_or(text.len());
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let e = match_end(&cs, i);
        out.push(&text[off(i)..off(e)]);
        i = e;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
