//! Gate T-R2: paridade do forward FP32 em Rust contra o `ATLANTICOEncoder` em PyTorch.
//! Fixture: `scripts/gen_fwd_fixture.py` -> `tests/data/fwd_parity.jsonl`. Pesos: `dist/{biencoder,reranker}`
//! (ou `$ATLANTICO_MODELS_DIR`); sem os pesos, o teste e pulado.

use std::collections::HashMap;
use std::path::PathBuf;

use atlantico::json::{self, Value};
use atlantico::model::Encoder;
use atlantico::tokenizer::{PackedBatch, MAX_SEQ_LEN};

fn floats(v: &Value) -> Vec<f32> {
    match v {
        Value::Num(n) => vec![*n as f32],
        Value::Arr(a) => a.iter().flat_map(floats).collect(),
        _ => panic!("esperado numero ou lista"),
    }
}

#[derive(Default)]
struct Stats {
    max_diff: f32,
    min_cos: f32,
    n: usize,
}

impl Stats {
    fn new() -> Self {
        Self {
            min_cos: 1.0,
            ..Self::default()
        }
    }

    /// Compara `got` e `want` em linhas de `dim` (cosseno por linha) e acumula a maior diferenca absoluta.
    fn add(&mut self, got: &[f32], want: &[f32], dim: usize) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.chunks(dim).zip(want.chunks(dim)) {
            let dot: f32 = g.iter().zip(w).map(|(a, b)| a * b).sum();
            let norm = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>().sqrt();
            self.min_cos = self.min_cos.min(dot / (norm(g) * norm(w)));
            self.max_diff = g
                .iter()
                .zip(w)
                .fold(self.max_diff, |m, (a, b)| m.max((a - b).abs()));
        }
        self.n += got.len() / dim;
    }
}

#[test]
#[ignore = "pesado: 2 encoders FP32, 200 docs, sequencias de ate 8192 tokens; rode com --ignored"]
fn forward_matches_pytorch() {
    let root = std::env::var("ATLANTICO_MODELS_DIR").map_or_else(
        |_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../dist"),
        PathBuf::from,
    );
    let dirs = [
        ("biencoder", root.join("biencoder")),
        ("reranker", root.join("reranker")),
    ];
    if dirs
        .iter()
        .any(|(_, d)| !d.join("model.safetensors").exists())
    {
        eprintln!(
            "PULADO: pesos ausentes em {} (rode exporte o encoder antes)",
            root.display()
        );
        return;
    }
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fwd_parity.jsonl"
    ))
    .expect("fixture ausente: rode scripts/gen_fwd_fixture.py");

    let encoders: HashMap<_, _> = dirs
        .iter()
        .map(|(name, d)| (*name, Encoder::load(d).unwrap()))
        .collect();
    let sha = |name: &str| {
        let cfg = std::fs::read_to_string(
            dirs.iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1
                .join("config.json"),
        )
        .unwrap();
        json::parse(&cfg)
            .unwrap()
            .get("weights_sha256")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string()
    };
    let (mut emb, mut mrl, mut scores, mut hid) =
        (Stats::new(), Stats::new(), Stats::new(), Stats::new());
    let (mut docs_bi, mut docs_rr) = (0, 0);

    let lines: Vec<&str> = data.lines().collect();
    let total_batches = lines.len();
    let t_all = std::time::Instant::now();
    let mut tested_embed_mrl_direct = false;

    for (idx, line) in lines.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let rec = json::parse(line).unwrap();
        let name = rec.get("model").unwrap().as_str().unwrap();
        assert_eq!(
            rec.get("sha").unwrap().as_str().unwrap(),
            sha(name),
            "fixture gerado com outros pesos"
        );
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
        let enc = &encoders[name];
        let mut batch_stats = Stats::new();

        if let Some(want) = rec.get("embed") {
            docs_bi += docs.len();
            let h = enc.hidden(&batch).unwrap();
            let got = enc.pool_mean_l2(&h, &batch, None).unwrap();
            let want_v = floats(want);
            emb.add(&got, &want_v, 512);
            batch_stats.add(&got, &want_v, 512);
            for (d, want_m) in rec.get("mrl").unwrap().as_object().unwrap() {
                let dim: usize = d.parse().unwrap();
                let got_m = if !tested_embed_mrl_direct {
                    enc.embed(&batch, Some(dim)).unwrap()
                } else {
                    enc.pool_mean_l2(&h, &batch, Some(dim)).unwrap()
                };
                mrl.add(&got_m, &floats(want_m), dim);
            }
            tested_embed_mrl_direct = true;
        } else if let Some(want) = rec.get("scores") {
            docs_rr += docs.len();
            let got = enc.rerank(&batch).unwrap();
            let want_v = floats(want);
            scores.add(&got, &want_v, 1);
            batch_stats.add(&got, &want_v, 1);
        } else {
            let got = enc.hidden(&batch).unwrap();
            let want_v = floats(rec.get("hidden").unwrap());
            hid.add(&got, &want_v, 512);
            batch_stats.add(&got, &want_v, 512);
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[T-R2 {}/{}] model={name} docs={} toks={} dt={:.2}s ({:.0} tok/s) max_diff={:.3e} min_cos={:.7}",
            idx + 1,
            total_batches,
            docs.len(),
            n_toks,
            dt,
            n_toks as f64 / dt.max(1e-6),
            batch_stats.max_diff,
            batch_stats.min_cos
        );
    }

    eprintln!("[T-R2] total elapsed={:.2}s", t_all.elapsed().as_secs_f64());
    for (label, s) in [
        ("embed", &emb),
        ("mrl", &mrl),
        ("rerank", &scores),
        ("hidden", &hid),
    ] {
        println!(
            "{label:7} n={:4} max_diff={:.3e} min_cosine={:.7}",
            s.n, s.max_diff, s.min_cos
        );
    }
    assert!(
        docs_bi >= 100 && docs_rr >= 100,
        "fixture deve ter 100 docs por modelo ({docs_bi}/{docs_rr})"
    );
    for s in [&emb, &mrl] {
        assert!(
            s.max_diff < 1e-4 && s.min_cos > 0.99999,
            "embeddings fora do gate"
        );
    }
    assert!(scores.max_diff < 1e-4, "scores de rerank fora do gate");
    assert!(hid.max_diff < 1e-3, "hidden token-level fora da tolerancia");
}
