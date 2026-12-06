//! Paridade do Sardinha-1 (`static-dan-v1`) contra `SentenceTransformer` em PyTorch.
//! Fixture: `scripts/gen_static_dan_parity.py` -> `tests/data/static_dan_parity.jsonl`.
//! Pesos: `../dist/sardinha-1`; sem o diretório, o teste é pulado.

use std::path::Path;

use atlantico::json::{self, Value};
use atlantico::static_dan::{DanRoute, StaticDanModel};

fn floats(v: &Value) -> Vec<f32> {
    match v {
        Value::Num(n) => vec![*n as f32],
        Value::Arr(a) => a.iter().flat_map(floats).collect(),
        _ => panic!("esperado numero ou lista"),
    }
}

fn l2_slice(v: &[f32], dim: usize) -> Vec<f32> {
    let mut out = v[..dim].to_vec();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

#[test]
fn static_dan_matches_sentence_transformer_across_routes_mrl_and_threads() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model_dir = root.join("../dist/sardinha-1");
    if !model_dir.join("atlantico.json").exists() {
        eprintln!(
            "PULADO: {} ausente; baixe/exporte o modelo antes de rodar",
            model_dir.display()
        );
        return;
    }

    let fixture_path = root.join("tests/data/static_dan_parity.jsonl");
    let data = std::fs::read_to_string(&fixture_path)
        .expect("fixture ausente: rode python3 ../scripts/gen_static_dan_parity.py");

    let mut texts = Vec::new();
    let mut want_doc = Vec::new();
    let mut want_qry = Vec::new();
    for line in data.lines().filter(|l| !l.trim().is_empty()) {
        let rec = json::parse(line).unwrap();
        texts.push(rec.get("text").unwrap().as_str().unwrap().to_string());
        want_doc.push(floats(rec.get("document").unwrap()));
        want_qry.push(floats(rec.get("query").unwrap()));
    }
    assert!(
        texts.len() >= 10,
        "fixture com poucos casos: {}",
        texts.len()
    );

    let m1 = StaticDanModel::load_with_threads(&model_dir, 1).unwrap();
    let m4 = StaticDanModel::load_with_threads(&model_dir, 4).unwrap();
    assert_eq!(m1.dim(), 768);
    assert_eq!(m1.mrl_dims(), &[768, 512, 384, 256]);
    assert_eq!(m1.default_route(), DanRoute::Document);

    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let max_len = m1.max_seq_len();

    let (mut min_cos_all, mut sum_cos_all) = (1.0f32, 0.0f64);
    let (mut max_abs_all, mut max_norm_err) = (0.0f32, 0.0f32);
    let mut checks = 0usize;

    for &dim in m1.mrl_dims() {
        let (doc_b1, tok_d1) = m1
            .embed(&refs, DanRoute::Document, Some(dim), max_len)
            .unwrap();
        let (doc_b4, tok_d4) = m4
            .embed(&refs, DanRoute::Document, Some(dim), max_len)
            .unwrap();
        let (qry_b1, tok_q1) = m1
            .embed(&refs, DanRoute::Query, Some(dim), max_len)
            .unwrap();
        let (qry_b4, tok_q4) = m4
            .embed(&refs, DanRoute::Query, Some(dim), max_len)
            .unwrap();

        assert_eq!(tok_d1, tok_d4);
        assert_eq!(tok_d1, tok_q1);
        assert_eq!(tok_q1, tok_q4);

        // 1t vs 4t
        for (a, b) in doc_b1.iter().zip(&doc_b4) {
            assert!((a - b).abs() < 1e-5, "doc 1t!=4t dim={dim}: {a} vs {b}");
        }
        for (a, b) in qry_b1.iter().zip(&qry_b4) {
            assert!((a - b).abs() < 1e-5, "query 1t!=4t dim={dim}: {a} vs {b}");
        }

        // document != query
        let diff_routes = doc_b4
            .iter()
            .zip(&qry_b4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_routes > 1e-2, "document == query em dim={dim}");

        for (i, text) in refs.iter().enumerate() {
            for (route, got_batch, want_full) in [
                (DanRoute::Document, &doc_b4, &want_doc[i]),
                (DanRoute::Query, &qry_b4, &want_qry[i]),
            ] {
                let got = &got_batch[i * dim..(i + 1) * dim];
                let want = l2_slice(want_full, dim);

                let norm = got.iter().map(|x| x * x).sum::<f32>().sqrt();
                max_norm_err = max_norm_err.max((norm - 1.0).abs());
                assert!(
                    (norm - 1.0).abs() < 1e-5,
                    "norma {norm} fora de 1.0 em route={route:?} dim={dim} idx={i}"
                );

                let cos = cosine(got, &want);
                min_cos_all = min_cos_all.min(cos);
                sum_cos_all += f64::from(cos);
                checks += 1;
                for (a, b) in got.iter().zip(&want) {
                    max_abs_all = max_abs_all.max((a - b).abs());
                }
                assert!(
                    cos > 0.999,
                    "paridade falhou: cos={cos:.6} route={route:?} dim={dim} idx={i} text={text:?}"
                );
            }
        }

        // Batch vs single (B=1) na dim=768 para garantir que B=1 == B=N
        if dim == 768 {
            for (i, &text) in refs.iter().enumerate() {
                let (single, _) = m4
                    .embed(&[text], DanRoute::Query, Some(768), max_len)
                    .unwrap();
                let batch_row = &qry_b4[i * 768..(i + 1) * 768];
                let cos = cosine(&single, batch_row);
                assert!(cos > 0.999_99, "single != batch idx={i} cos={cos}");
            }
        }
    }

    eprintln!(
        "[static-dan parity] cases={} checks={} min_cos={min_cos_all:.7} mean_cos={:.7} max_abs={max_abs_all:.3e} max_norm_err={max_norm_err:.3e}",
        texts.len(),
        checks,
        sum_cos_all / checks as f64
    );
}
