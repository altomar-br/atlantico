//! Gate T-R3 (parte 1): paridade de `Q8_0` e `F16` contra a referencia PyTorch FP32 em
//! `tests/data/fwd_parity.jsonl` (100 docs bi-encoder incl. 8.192 tokens + MRL + 100 pares rerank),
//! memoria de pesos (`~62 MiB` em Q8_0) e prova de zero realocacao no `Workspace`.

use std::path::PathBuf;
use std::time::Instant;

use atlantico::json::{self, Value};
use atlantico::model::Encoder;
use atlantico::tokenizer::{PackedBatch, MAX_SEQ_LEN};
use atlantico::weights::DType;

fn floats(v: &Value) -> Vec<f32> {
    match v {
        Value::Num(n) => vec![*n as f32],
        Value::Arr(a) => a.iter().flat_map(floats).collect(),
        _ => panic!("esperado numero ou lista"),
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let mb = b.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (dx, dy) = (f64::from(x) - ma, f64::from(y) - mb);
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    num / (da * db).sqrt()
}

#[test]
#[ignore = "pesado: 2 encoders Q8/F16 sobre a fixture de ate 8192 tokens; rode com --ignored"]
fn q8_and_f16_match_pytorch_and_respect_memory_budget() {
    let root = std::env::var("ATLANTICO_MODELS_DIR").map_or_else(
        |_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../dist"),
        PathBuf::from,
    );
    let bi_dir = root.join("biencoder");
    let rr_dir = root.join("reranker");
    if !bi_dir.join("model.safetensors").exists() || !rr_dir.join("model.safetensors").exists() {
        eprintln!("PULADO: pesos ausentes em {}", root.display());
        return;
    }

    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fwd_parity.jsonl"
    ))
    .expect("fixture ausente: rode scripts/gen_fwd_fixture.py");
    let lines: Vec<&str> = data.lines().collect();

    // 1) Carrega Q8_0 e verifica footprint (~61.7 MiB)
    let bi_q8 = Encoder::load_with_dtype(&bi_dir, DType::Q8_0).unwrap();
    let rr_q8 = Encoder::load_with_dtype(&rr_dir, DType::Q8_0).unwrap();
    let bi_mib = bi_q8.weight_bytes() as f64 / (1024.0 * 1024.0);
    let rr_mib = rr_q8.weight_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!("[T-R3 Q8_0] weight_mib: biencoder={bi_mib:.2} MiB | reranker={rr_mib:.2} MiB");
    assert!(bi_mib < 65.0 && rr_mib < 65.0, "Q8_0 excedeu 65 MiB");

    let mut ws_bi = bi_q8.new_workspace(50_000);
    let mut ws_rr = rr_q8.new_workspace(16_000);
    let ptr_bi0 = ws_bi.output_ptr();
    let ptr_rr0 = ws_rr.output_ptr();

    let mut min_cos = 1.0f32;
    let mut sum_cos = 0.0f64;
    let mut n_emb = 0usize;
    let mut min_mrl_cos = 1.0f32;
    let mut got_scores = Vec::new();
    let mut want_scores = Vec::new();
    let mut total_toks = 0usize;
    let t_all = Instant::now();

    for (idx, line) in lines.iter().enumerate() {
        let t0 = Instant::now();
        let rec = json::parse(line).unwrap();
        let name = rec.get("model").unwrap().as_str().unwrap();
        let docs: Vec<Vec<u32>> = rec
            .get("docs")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|d| floats(d).iter().map(|&x| x as u32).collect())
            .collect();
        let batch = PackedBatch::from_sequences(&docs, MAX_SEQ_LEN).unwrap();
        let n_toks = batch.flat_ids.len();
        total_toks += n_toks;

        if let Some(want) = rec.get("embed") {
            let h = bi_q8.forward_in_workspace(&batch, &mut ws_bi).unwrap();
            let got = bi_q8.pool_mean_l2(h, &batch, None).unwrap();
            let want_v = floats(want);
            let mut b_min = 1.0f32;
            for (g, w) in got
                .as_chunks::<512>()
                .0
                .iter()
                .zip(want_v.as_chunks::<512>().0)
            {
                let c = cosine(g, w);
                b_min = b_min.min(c);
                min_cos = min_cos.min(c);
                sum_cos += f64::from(c);
                n_emb += 1;
            }
            for (d, want_m) in rec.get("mrl").unwrap().as_object().unwrap() {
                let dim: usize = d.parse().unwrap();
                let got_m = bi_q8.pool_mean_l2(h, &batch, Some(dim)).unwrap();
                for (g, w) in got_m
                    .chunks_exact(dim)
                    .zip(floats(want_m).chunks_exact(dim))
                {
                    min_mrl_cos = min_mrl_cos.min(cosine(g, w));
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[T-R3 Q8 {}/{}] {name} docs={} toks={} dt={dt:.2}s ({:.0} tok/s) min_cos={b_min:.6}",
                idx + 1,
                lines.len(),
                docs.len(),
                n_toks,
                n_toks as f64 / dt.max(1e-6)
            );
        } else if let Some(want) = rec.get("scores") {
            let got = rr_q8.rerank_with_workspace(&batch, &mut ws_rr).unwrap();
            let want_v = floats(want);
            let max_d = got
                .iter()
                .zip(&want_v)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            got_scores.extend_from_slice(&got);
            want_scores.extend_from_slice(&want_v);
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[T-R3 Q8 {}/{}] {name} pairs={} toks={} dt={dt:.2}s ({:.0} tok/s) max_diff={max_d:.4}",
                idx + 1,
                lines.len(),
                docs.len(),
                n_toks,
                n_toks as f64 / dt.max(1e-6)
            );
        }
    }

    // Prova de zero realocacao no Workspace apos pre-alocacao
    assert_eq!(ws_bi.output_ptr(), ptr_bi0, "ws_bi realocou");
    assert_eq!(ws_rr.output_ptr(), ptr_rr0, "ws_rr realocou");

    let dt = t_all.elapsed().as_secs_f64();
    let mean_cos = sum_cos / n_emb as f64;
    let rr_pearson = pearson(&got_scores, &want_scores);
    let rr_mae = got_scores
        .iter()
        .zip(&want_scores)
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum::<f64>()
        / got_scores.len() as f64;

    eprintln!(
        "[T-R3 Q8 SUMMARY] toks={total_toks} dt={dt:.2}s ({:.0} tok/s) | embed(n={n_emb}) min_cos={min_cos:.6} mean_cos={mean_cos:.6} | mrl min_cos={min_mrl_cos:.6} | rerank(n={}) pearson={rr_pearson:.6} mae={rr_mae:.4}",
        total_toks as f64 / dt.max(1e-6),
        got_scores.len()
    );

    assert_eq!(n_emb, 100);
    assert_eq!(got_scores.len(), 100);
    assert!(min_cos > 0.999, "Q8_0 embed min_cos={min_cos} <= 0.999");
    assert!(
        min_mrl_cos > 0.9985,
        "Q8_0 mrl min_cos={min_mrl_cos} <= 0.9985"
    );
    assert!(
        rr_pearson > 0.999,
        "Q8_0 rerank pearson={rr_pearson} <= 0.999"
    );

    // 2) Smoke F16 no primeiro lote de embeddings (prova caminho F16 + footprint ~116 MiB)
    let bi_f16 = Encoder::load_with_dtype(&bi_dir, DType::F16).unwrap();
    let f16_mib = bi_f16.weight_bytes() as f64 / (1024.0 * 1024.0);
    assert!(f16_mib < 120.0, "F16 excedeu 120 MiB ({f16_mib:.2})");
    let rec0 = json::parse(lines[0]).unwrap();
    let docs0: Vec<Vec<u32>> = rec0
        .get("docs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|d| floats(d).iter().map(|&x| x as u32).collect())
        .collect();
    let b0 = PackedBatch::from_sequences(&docs0, MAX_SEQ_LEN).unwrap();
    let got_f16 = bi_f16.embed(&b0, None).unwrap();
    let want0 = floats(rec0.get("embed").unwrap());
    let f16_min_cos = got_f16
        .as_chunks::<512>()
        .0
        .iter()
        .zip(want0.as_chunks::<512>().0)
        .map(|(g, w)| cosine(g, w))
        .fold(1.0f32, f32::min);
    eprintln!("[T-R3 F16] weight_mib={f16_mib:.2} MiB | batch0(n=30) min_cos={f16_min_cos:.7}");
    assert!(f16_min_cos > 0.9999, "F16 min_cos={f16_min_cos} <= 0.9999");
}
