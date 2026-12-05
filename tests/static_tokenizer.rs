//! Contrato do tokenizador Sururu-32k usado pelo Pititinga-1.
//! Fixture: cópia exata de `dist/pititinga-1/tokenizer.json`.

use std::path::Path;

use atlantico::tokenizer::{Tokenizer, TokenizerKind};

fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sururu-ptbr-32k/tokenizer.json")
}

#[test]
fn sururu_32k_loads_without_encoder_specials() {
    let tok = Tokenizer::from_file(&fixture()).unwrap();
    assert_eq!(tok.kind(), TokenizerKind::Static32k);
    assert_eq!(tok.vocab_real(), 32_768);
    assert!(!tok.supports_pairs());
    assert!(Tokenizer::from_file_kind(&fixture(), TokenizerKind::Encoder49k).is_err());

    let ids = tok.encode_single("O IBGE calcula o IPCA em 12 meses.", 64);
    assert_eq!(
        ids,
        vec![110, 16_315, 30_747, 340, 6_695, 3_482, 377, 284, 1_081, 2_043, 77]
    );
    assert!(ids.iter().all(|&id| (id as usize) < 32_768));
    assert!(tok.encode_single("", 16).is_empty());
}

#[test]
fn encoder_49k_from_file_still_detects() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/aratu-49k-tokenizer.json");
    let tok = Tokenizer::from_file(&path).unwrap();
    assert_eq!(tok.kind(), TokenizerKind::Encoder49k);
    assert_eq!(tok.vocab_real(), 49_155);
    assert!(tok.supports_pairs());
    assert!(Tokenizer::from_file_kind(&path, TokenizerKind::Static32k).is_err());
}

#[test]
fn sururu_32k_matches_hf_on_ptbr_cases() {
    let tok = Tokenizer::from_file(&fixture()).unwrap();
    let cases: [(&str, &[u32]); 5] = [
        (
            "O IBGE calcula o IPCA em 12 meses.",
            &[
                110, 16_315, 30_747, 340, 6_695, 3_482, 377, 284, 1_081, 2_043, 77,
            ],
        ),
        (
            "A Constituição de 1988 garante o acesso à saúde.",
            &[
                96, 4_832, 326, 284, 2_360, 87, 5_669, 340, 1_992, 529, 1_405, 77,
            ],
        ),
        (
            "Ação, coração, São Paulo e Brasília.",
            &[26_493, 75, 2_789, 75, 1_007, 1_202, 322, 4_166, 77],
        ),
        (
            "Números: 1234567 e R$ 1.234,56.",
            &[
                109, 21_951, 89, 284, 15_371, 3_469, 85, 86, 322, 461, 67, 284, 80, 77, 25_703, 75,
                6_763, 77,
            ],
        ),
        (
            "O contrato vence em 31/12/2026; protocole o pedido.",
            &[
                110, 3_387, 7_168, 377, 284, 2_760, 78, 1_081, 78, 1_516, 85, 90, 11_459, 132, 340,
                3_079, 77,
            ],
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(
            tok.encode_single(text, 256),
            expected,
            "divergiu em {text:?}"
        );
        assert!(expected.iter().all(|&id| (id as usize) < 32_768));
    }

    let long = "palavra ".repeat(1_000);
    let truncated = tok.encode_single(&long, 64);
    assert_eq!(truncated.len(), 64);
    assert!(truncated.iter().all(|&id| (id as usize) < 32_768));
}

#[test]
fn sururu_32k_packs_singles_without_specials() {
    let tok = Tokenizer::from_file(&fixture()).unwrap();
    let texts = ["Olá mundo", "segunda frase"];
    let batch = tok.pack_singles(&texts, 64).unwrap();
    let sequences: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode_single(t, 64)).collect();
    let expected: Vec<u32> = sequences.iter().flatten().copied().collect();
    let mut cu = vec![0u32];
    for seq in &sequences {
        cu.push(cu.last().copied().unwrap() + seq.len() as u32);
    }
    assert_eq!(batch.flat_ids, expected);
    assert_eq!(batch.cu_seqlens, cu);
    assert!(tok.pack_pairs(&[("a", "b")], 64).is_err());
}
