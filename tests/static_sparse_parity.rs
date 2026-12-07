//! Paridade do modo `static-sparse-v1` contra a referencia Python (`build_eval_sparse.py`).
//! Fixture: `tests/data/static_sparse_parity.jsonl` (20 textos PT-BR, incl. vazio, acentos e >2048 tok).
//! Pesos: `../dist/sardinha-1-sparse`; sem o diretorio, o teste e pulado (mesma convencao do CI).

use std::path::Path;

use atlantico::json::{self, Value};
use atlantico::static_sparse::{dot_sparse, SparseRoute, SparseVec, StaticSparseModel};

fn parse_u32_vec(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("lista de u32")
        .iter()
        .map(|x| x.as_u64().expect("u64") as u32)
        .collect()
}

fn parse_f32_vec(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("lista de f32")
        .iter()
        .map(|x| match x {
            Value::Num(n) => *n as f32,
            _ => panic!("esperado numero"),
        })
        .collect()
}

#[test]
fn static_sparse_matches_python_reference_and_threads() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model_dir = root.join("../dist/sardinha-1-sparse");
    if !model_dir.join("atlantico.json").exists() {
        eprintln!(
            "PULADO: {} ausente; exporte o modelo antes de rodar",
            model_dir.display()
        );
        return;
    }

    let fixture_path = root.join("tests/data/static_sparse_parity.jsonl");
    let data =
        std::fs::read_to_string(&fixture_path).expect("fixture static_sparse_parity ausente");

    let mut texts = Vec::new();
    let mut want_docs = Vec::new();
    let mut want_qrys = Vec::new();
    for line in data.lines().filter(|l| !l.trim().is_empty()) {
        let rec = json::parse(line).unwrap();
        texts.push(rec.get("text").unwrap().as_str().unwrap().to_string());
        want_docs.push(SparseVec {
            indices: parse_u32_vec(rec.get("doc_indices").unwrap()),
            values: parse_f32_vec(rec.get("doc_values").unwrap()),
        });
        want_qrys.push(SparseVec {
            indices: parse_u32_vec(rec.get("qry_indices").unwrap()),
            values: parse_f32_vec(rec.get("qry_values").unwrap()),
        });
    }
    assert!(texts.len() >= 15);

    let m1 = StaticSparseModel::load_with_threads(&model_dir, 1).unwrap();
    let m4 = StaticSparseModel::load_with_threads(&model_dir, 4).unwrap();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();

    let (got_d1, tok_d1) = m1.encode_batch(&refs, SparseRoute::Document, 0).unwrap();
    let (got_d4, tok_d4) = m4.encode_batch(&refs, SparseRoute::Document, 0).unwrap();
    let (got_q1, tok_q1) = m1.encode_batch(&refs, SparseRoute::Query, 0).unwrap();
    let (got_q4, tok_q4) = m4.encode_batch(&refs, SparseRoute::Query, 0).unwrap();

    assert_eq!(tok_d1, tok_d4);
    assert_eq!(tok_q1, tok_q4);
    assert_eq!(got_d1, got_d4);
    assert_eq!(got_q1, got_q4);

    let mut max_doc_diff = 0.0f32;
    let mut max_qry_diff = 0.0f32;
    for i in 0..texts.len() {
        assert_eq!(
            got_d1[i].indices, want_docs[i].indices,
            "doc_indices divergem no caso {i}"
        );
        assert_eq!(
            got_q1[i].indices, want_qrys[i].indices,
            "qry_indices divergem no caso {i}"
        );
        for (&a, &b) in got_d1[i].values.iter().zip(&want_docs[i].values) {
            max_doc_diff = max_doc_diff.max((a - b).abs());
        }
        for (&a, &b) in got_q1[i].values.iter().zip(&want_qrys[i].values) {
            max_qry_diff = max_qry_diff.max((a - b).abs());
        }
    }

    let mut max_score_diff = 0.0f32;
    for i in 0..texts.len() {
        for j in 0..texts.len() {
            let s_got = dot_sparse(&got_q1[i], &got_d1[j]);
            let s_want = dot_sparse(&want_qrys[i], &want_docs[j]);
            max_score_diff = max_score_diff.max((s_got - s_want).abs());
        }
    }

    assert!(
        max_doc_diff < 1e-6,
        "max_doc_diff={max_doc_diff:.3e} excede 1e-6"
    );
    assert!(
        max_qry_diff < 1e-6,
        "max_qry_diff={max_qry_diff:.3e} excede 1e-6"
    );
    assert!(
        max_score_diff < 1e-5,
        "max_score_diff={max_score_diff:.3e} excede 1e-5"
    );
    eprintln!(
        "[static_sparse_parity] OK cases={} max_doc_diff={:.2e} max_qry_diff={:.2e} max_score_diff={:.2e}",
        texts.len(),
        max_doc_diff,
        max_qry_diff,
        max_score_diff
    );
}
