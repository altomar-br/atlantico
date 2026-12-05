//! Benchmark e validacao CPU do `atlantico` (F32 / F16 / Q8_0) para o Gate T-R3.
//!
//! Modos:
//!   --bench   <model_dir> --dtype f32|f16|q8 [--mode embed|rerank] [--threads N] [--max-len 128] [--iters 20] [--batch 8]
//!   --infer   <model_dir> --dtype f32|f16|q8 --mode embed|rerank --in <jsonl> --out <jsonl> [--threads N] [--max-len 8192]

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use atlantico::cpu::CpuInfo;
use atlantico::json::{self, Value};
use atlantico::model::{Device, Encoder};
use atlantico::tokenizer::{PackedBatch, Tokenizer, MAX_SEQ_LEN};
use atlantico::weights::DType;

#[cfg(unix)]
fn peak_rss_mib() -> f64 {
    #[repr(C)]
    struct Timeval {
        tv_sec: i64,
        tv_usec: i64,
    }
    #[repr(C)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        _pad: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    let mut r = std::mem::MaybeUninit::<Rusage>::zeroed();
    // SAFETY: struct Rusage compatível com macOS/Linux; RUSAGE_SELF = 0.
    let rc = unsafe { getrusage(0, r.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let raw = unsafe { r.assume_init().ru_maxrss } as f64;
    if cfg!(target_os = "macos") {
        raw / (1024.0 * 1024.0) // macOS reporta bytes
    } else {
        raw / 1024.0 // Linux reporta KiB
    }
}

#[cfg(not(unix))]
fn peak_rss_mib() -> f64 {
    0.0
}

fn parse_dtype(s: &str) -> DType {
    match s {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "q8" | "q8_0" => DType::Q8_0,
        other => panic!("dtype invalido: {other} (use f32, f16 ou q8)"),
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_bench(args: &[String]) {
    let dir = PathBuf::from(arg_val(args, "--bench").expect("informe --bench <model_dir>"));
    let device_str = arg_val(args, "--device").unwrap_or_else(|| "cpu".into());
    let device = Device::parse(&device_str).unwrap();
    let dtype_str = arg_val(args, "--dtype").unwrap_or_else(|| {
        if matches!(device, Device::Metal | Device::Vulkan) {
            "f16".into()
        } else {
            "q8".into()
        }
    });
    let dtype = parse_dtype(&dtype_str);
    let mode = arg_val(args, "--mode").unwrap_or_else(|| "embed".into());
    let threads: usize = arg_val(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| CpuInfo::detect().threads);
    let seq_len: usize = arg_val(args, "--seq-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let batch_sz: usize = arg_val(args, "--batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let iters: usize = arg_val(args, "--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(15);

    let t_load = Instant::now();
    let tok = Tokenizer::embedded().unwrap();
    let enc = Encoder::load_with_device(&dir, dtype, threads, device).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let sample = "O Tribunal Regional Federal decidiu manter a regra de correcao monetaria aplicavel aos contratos financeiros celebrados no Brasil em 2026. ".repeat(400);
    let batch = if mode == "rerank" {
        let q = "qual regra de correcao monetaria foi mantida pelo tribunal?";
        let pairs: Vec<(&str, &str)> = (0..batch_sz).map(|_| (q, sample.as_str())).collect();
        tok.pack_pairs(&pairs, seq_len).unwrap()
    } else {
        let docs: Vec<&str> = (0..batch_sz).map(|_| sample.as_str()).collect();
        tok.pack_singles(&docs, seq_len).unwrap()
    };

    let is_cpu = enc.device() == Device::Cpu;
    let mut ws = enc.new_workspace(batch.flat_ids.len());
    let run_once = |ws: &mut atlantico::model::Workspace| {
        if is_cpu {
            if mode == "rerank" {
                let _ = enc.rerank_with_workspace(&batch, ws).unwrap();
            } else {
                let _ = enc.embed_with_workspace(&batch, None, ws).unwrap();
            }
        } else if mode == "rerank" {
            let _ = enc.rerank(&batch).unwrap();
        } else {
            let _ = enc.embed(&batch, None).unwrap();
        }
    };

    // Aquecimento (tambem prova zero realocacao no Workspace CPU)
    run_once(&mut ws);
    let ws_ptr = ws.output_ptr();

    let mut times_ms = Vec::with_capacity(iters);
    let t_total = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        run_once(&mut ws);
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let total_s = t_total.elapsed().as_secs_f64();
    if is_cpu {
        assert_eq!(
            ws.output_ptr(),
            ws_ptr,
            "Workspace realocou durante benchmark!"
        );
    }

    times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = percentile(&times_ms, 0.50);
    let p95 = percentile(&times_ms, 0.95);
    let n_toks = batch.flat_ids.len();
    let docs_s = (batch_sz * iters) as f64 / total_s;
    let tok_s = (n_toks * iters) as f64 / total_s;
    let w_mib = enc.weight_bytes() as f64 / (1024.0 * 1024.0);
    let rss_mib = peak_rss_mib();
    let dev_str = enc.device().as_str();
    let dev_name = enc.device_name();

    println!(
        "{{\"engine\":\"atlantico\",\"device\":\"{dev_str}\",\"device_name\":\"{dev_name}\",\
         \"dtype\":\"{dtype_str}\",\"mode\":\"{mode}\",\"threads\":{threads},\
         \"batch\":{batch_sz},\"seq_len\":{seq_len},\"tokens_per_batch\":{n_toks},\"iters\":{iters},\
         \"load_ms\":{load_ms:.1},\"p50_ms\":{p50:.2},\"p95_ms\":{p95:.2},\
         \"docs_s\":{docs_s:.2},\"tok_s\":{tok_s:.1},\"weight_mib\":{w_mib:.2},\"peak_rss_mib\":{rss_mib:.1}}}"
    );
}

fn run_infer(args: &[String]) {
    let dir = PathBuf::from(arg_val(args, "--infer").expect("informe --infer <model_dir>"));
    let dtype_str = arg_val(args, "--dtype").unwrap_or_else(|| "q8".into());
    let dtype = parse_dtype(&dtype_str);
    let mode = arg_val(args, "--mode").unwrap_or_else(|| "embed".into());
    let threads: usize = arg_val(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| CpuInfo::detect().threads);
    let max_len: usize = arg_val(args, "--max-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(MAX_SEQ_LEN);
    let batch_sz: usize = arg_val(args, "--batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let in_path = PathBuf::from(arg_val(args, "--in").expect("informe --in <jsonl>"));
    let out_path = PathBuf::from(arg_val(args, "--out").expect("informe --out <jsonl>"));

    let tok = Tokenizer::embedded().unwrap();
    let enc = Encoder::load_with_options(&dir, dtype, threads).unwrap();
    let reader = BufReader::new(File::open(&in_path).expect("falha ao abrir --in"));
    let records: Vec<Value> = reader
        .lines()
        .map(|l| json::parse(&l.unwrap()).unwrap())
        .collect();

    let mut writer = BufWriter::new(File::create(&out_path).expect("falha ao criar --out"));
    let mut ws = enc.new_workspace(max_len);
    let mut total_toks = 0usize;
    let t_all = Instant::now();

    for (chunk_idx, chunk) in records.chunks(batch_sz).enumerate() {
        let seqs: Vec<Vec<u32>> = chunk
            .iter()
            .map(|r| {
                let lim = r
                    .get("max_len")
                    .and_then(Value::as_u64)
                    .map_or(max_len, |v| v as usize);
                if mode == "rerank" {
                    let a = r.get("a").unwrap().as_str().unwrap();
                    let b = r.get("b").unwrap().as_str().unwrap();
                    tok.encode_pair(a, b, lim)
                } else {
                    let text = r.get("text").unwrap().as_str().unwrap();
                    tok.encode_single(text, lim)
                }
            })
            .collect();
        let batch = PackedBatch::from_sequences(&seqs, MAX_SEQ_LEN).unwrap();
        total_toks += batch.flat_ids.len();

        if mode == "rerank" {
            let scores = enc.rerank_with_workspace(&batch, &mut ws).unwrap();
            for s in scores {
                writeln!(writer, "{s:.7}").unwrap();
            }
        } else {
            let embs = enc.embed_with_workspace(&batch, None, &mut ws).unwrap();
            let hs = enc.cfg.hidden_size;
            for row in embs.chunks_exact(hs) {
                write!(writer, "[").unwrap();
                for (i, &v) in row.iter().enumerate() {
                    if i > 0 {
                        write!(writer, ",").unwrap();
                    }
                    write!(writer, "{v:.6}").unwrap();
                }
                writeln!(writer, "]").unwrap();
            }
        }
        if (chunk_idx + 1) % 10 == 0 || (chunk_idx + 1) * batch_sz >= records.len() {
            let dt = t_all.elapsed().as_secs_f64();
            eprintln!(
                "[infer {dtype_str}/{mode}] {}/{} itens | toks={total_toks} | {dt:.2}s ({:.0} tok/s)",
                ((chunk_idx + 1) * batch_sz).min(records.len()),
                records.len(),
                total_toks as f64 / dt.max(1e-6)
            );
        }
    }
    writer.flush().unwrap();
    let dt = t_all.elapsed().as_secs_f64();
    eprintln!(
        "[infer DONE] dtype={dtype_str} mode={mode} items={} toks={total_toks} dt={dt:.2}s tok_s={:.1} weight_mib={:.2} peak_rss_mib={:.1}",
        records.len(),
        total_toks as f64 / dt.max(1e-6),
        enc.weight_bytes() as f64 / (1024.0 * 1024.0),
        peak_rss_mib()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if arg_val(&args, "--bench").is_some() {
        run_bench(&args);
    } else if arg_val(&args, "--infer").is_some() {
        run_infer(&args);
    } else {
        eprintln!("uso: bench_cpu --bench <dir> ... | --infer <dir> ...");
        std::process::exit(2);
    }
}
