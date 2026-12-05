//! Gate T-R5: paridade GPU FP16 (`cosine > 0,9999`) contra `ATLANTICOEncoder` FP32 em PyTorch
//! sobre a fixture oficial (`tests/data/fwd_parity.jsonl`: 100 docs embed incl. 8.192 tokens,
//! 200 vetores MRL 256/128, 100 pares rerank incl. 8.192 tokens e 120 tokens hidden).

use std::collections::HashMap;
use std::path::PathBuf;

use atlantico::json::{self, Value};
use atlantico::metal;
use atlantico::model::{Device, Encoder};
use atlantico::tokenizer::{PackedBatch, MAX_SEQ_LEN};
use atlantico::vulkan;
use atlantico::weights::DType;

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

fn verify_device_against_pytorch(device: Device) {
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
        .map(|(name, d)| {
            (
                *name,
                Encoder::load_with_device(d, DType::F16, 0, device).unwrap(),
            )
        })
        .collect();
    let dev_label = encoders["biencoder"].device_name().to_string();
    eprintln!(
        "[T-R5 {}] device=\"{}\" weight_mib={:.2}",
        device.as_str(),
        dev_label,
        encoders["biencoder"].weight_bytes() as f64 / (1024.0 * 1024.0)
    );

    let (mut emb, mut mrl, mut scores, mut hid) =
        (Stats::new(), Stats::new(), Stats::new(), Stats::new());
    let (mut docs_bi, mut docs_rr) = (0, 0);

    let lines: Vec<&str> = data.lines().collect();
    let total_batches = lines.len();
    let t_all = std::time::Instant::now();

    for (idx, line) in lines.iter().enumerate() {
        let t0 = std::time::Instant::now();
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
        let enc = &encoders[name];
        let mut batch_stats = Stats::new();

        if let Some(want) = rec.get("embed") {
            docs_bi += docs.len();
            let got = enc.embed(&batch, None).unwrap();
            let want_v = floats(want);
            emb.add(&got, &want_v, 512);
            batch_stats.add(&got, &want_v, 512);
            for (d, want_m) in rec.get("mrl").unwrap().as_object().unwrap() {
                let dim: usize = d.parse().unwrap();
                let got_m = enc.embed(&batch, Some(dim)).unwrap();
                mrl.add(&got_m, &floats(want_m), dim);
            }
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
            "[T-R5 {} {}/{}] model={name} docs={} toks={} dt={:.3}s ({:.0} tok/s) max_diff={:.3e} min_cos={:.7}",
            device.as_str(),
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

    eprintln!(
        "[T-R5 {}] total elapsed={:.2}s",
        device.as_str(),
        t_all.elapsed().as_secs_f64()
    );
    for (label, s) in [
        ("embed", &emb),
        ("mrl", &mrl),
        ("rerank", &scores),
        ("hidden", &hid),
    ] {
        println!(
            "[{}] {label:7} n={:4} max_diff={:.3e} min_cosine={:.7}",
            device.as_str(),
            s.n,
            s.max_diff,
            s.min_cos
        );
    }
    assert!(docs_bi >= 100 && docs_rr >= 100);
    for s in [&emb, &mrl] {
        assert!(
            s.min_cos > 0.9999,
            "[{}] embeddings min_cos={:.7} abaixo do gate 0,9999",
            device.as_str(),
            s.min_cos
        );
    }
    assert!(
        scores.max_diff < 5e-2,
        "[{}] rerank max_diff={:.3e} fora da tolerancia FP16",
        device.as_str(),
        scores.max_diff
    );
    assert!(
        hid.min_cos > 0.9999,
        "[{}] hidden min_cos={:.7} abaixo de 0,9999",
        device.as_str(),
        hid.min_cos
    );
}

#[test]
#[ignore = "pesado: 2 encoders FP16 na GPU sobre a fixture de ate 8192 tokens; rode com --ignored"]
fn metal_fp16_matches_pytorch() {
    if !metal::is_available() {
        eprintln!("PULADO: Metal indisponivel neste host");
        return;
    }
    verify_device_against_pytorch(Device::Metal);
}

#[test]
#[ignore = "pesado: 2 encoders FP16 na GPU sobre a fixture de ate 8192 tokens; rode com --ignored"]
fn vulkan_fp16_matches_pytorch() {
    if !vulkan::is_available() {
        eprintln!("PULADO: Vulkan indisponivel neste host");
        return;
    }
    verify_device_against_pytorch(Device::Vulkan);
}
