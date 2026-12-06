//! Benchmark modular do recorte static no Atlântico (Pititinga-1 / Sururu-32k).
//!
//! Uso:
//!   cargo run --release --example bench_static -- \
//!     --model ../dist/pititinga-1 --profile a|b|c|all [--threads N] [--json-out bench.json]

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use atlantico::cpu::CpuInfo;
use atlantico::json::quote_str;
use atlantico::static_model::StaticModel;
use atlantico::tokenizer::{Tokenizer, TokenizerKind};

const SENTENCES: &[&str] = &[
    "O Tribunal Regional Federal decidiu manter a regra de correção monetária aplicável aos contratos financeiros celebrados no Brasil em 2026.",
    "A cláusula de rescisão prevê aviso prévio de trinta dias, multa proporcional ao saldo remanescente e quitação integral das obrigações vencidas.",
    "No terceiro trimestre, o índice de inflação medido pelo IBGE desacelerou em serviços, alimentação fora do domicílio e transporte intermunicipal.",
    "O relatório técnico detalha a arquitetura de indexação local, o uso de memória RAM em CPU comum e a latência p95 por documento processado.",
    "Para atender à LGPD, os dados pessoais de clientes, prontuários clínicos e notas fiscais permanecem armazenados exclusivamente no dispositivo.",
    "A integração via API HTTP compatível com OpenAI permite trocar o provedor remoto por execução local sem alterar o código de busca da aplicação.",
    "Em contratos públicos e licitações, a conferência de certidões negativas, aditivos e anexos exige recuperação rápida com citação exata da página.",
    "O algoritmo de agrupamento identifica documentos quase duplicados em grandes acervos corporativos utilizando similaridade de cosseno normalizada.",
];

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
    // SAFETY: struct Rusage compativel com macOS/Linux; RUSAGE_SELF = 0.
    let rc = unsafe { getrusage(0, r.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let raw = unsafe { r.assume_init().ru_maxrss } as f64;
    if cfg!(target_os = "macos") {
        raw / (1024.0 * 1024.0)
    } else {
        raw / 1024.0
    }
}

#[cfg(not(unix))]
fn peak_rss_mib() -> f64 {
    0.0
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

#[derive(Clone, Copy)]
struct CaseSpec {
    profile: &'static str,
    name: &'static str,
    batch: usize,
    target_tok: usize,
    warmup: usize,
    iters: usize,
}

struct CaseResult {
    spec: CaseSpec,
    avg_tok: f64,
    total_tok_batch: usize,
    tok_p50_us: f64,
    pool_p50_us: f64,
    tot_p50_us: f64,
    tot_p95_us: f64,
    tok_pct: f64,
    docs_s: f64,
    tok_s: f64,
}

fn specs_for_profile(profile: &str) -> Result<Vec<CaseSpec>, String> {
    let a = [
        CaseSpec {
            profile: "a",
            name: "a_b1_20",
            batch: 1,
            target_tok: 20,
            warmup: 3,
            iters: 20,
        },
        CaseSpec {
            profile: "a",
            name: "a_b1_120",
            batch: 1,
            target_tok: 120,
            warmup: 3,
            iters: 20,
        },
        CaseSpec {
            profile: "a",
            name: "a_b1_450",
            batch: 1,
            target_tok: 450,
            warmup: 3,
            iters: 20,
        },
    ];
    let b = [
        CaseSpec {
            profile: "b",
            name: "b_b32_20",
            batch: 32,
            target_tok: 20,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "b",
            name: "b_b32_120",
            batch: 32,
            target_tok: 120,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "b",
            name: "b_b32_450",
            batch: 32,
            target_tok: 450,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "b",
            name: "b_b64_20",
            batch: 64,
            target_tok: 20,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "b",
            name: "b_b64_120",
            batch: 64,
            target_tok: 120,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "b",
            name: "b_b64_450",
            batch: 64,
            target_tok: 450,
            warmup: 2,
            iters: 5,
        },
    ];
    let c = [
        CaseSpec {
            profile: "c",
            name: "c_b1_2048",
            batch: 1,
            target_tok: 2048,
            warmup: 2,
            iters: 5,
        },
        CaseSpec {
            profile: "c",
            name: "c_b1_8192",
            batch: 1,
            target_tok: 8192,
            warmup: 2,
            iters: 5,
        },
    ];
    match profile {
        "a" => Ok(a.to_vec()),
        "b" => Ok(b.to_vec()),
        "c" => Ok(c.to_vec()),
        "all" => Ok(a.into_iter().chain(b).chain(c).collect()),
        other => Err(format!("perfil invalido `{other}` (use a, b, c ou all)")),
    }
}

/// Constroi texto PT-BR com exatamente `target_tok` tokens (ou o mais proximo abaixo) segundo `tok`.
fn build_text_for_tokens(
    tok: &Tokenizer,
    target_tok: usize,
    seed: usize,
    max_len: usize,
) -> String {
    let cap = target_tok.min(max_len);
    let mut raw = String::with_capacity(cap * 6);
    let mut i = seed;
    while raw.len() < cap * 7 + 256 {
        if !raw.is_empty() {
            raw.push(' ');
        }
        raw.push_str(SENTENCES[i % SENTENCES.len()]);
        i += 1;
    }
    // Limites de corte em fronteira de espaco/UTF-8 para busca binaria rapida.
    let mut cuts: Vec<usize> = raw
        .match_indices(' ')
        .map(|(idx, _)| idx)
        .filter(|&idx| idx > 0)
        .collect();
    cuts.push(raw.len());

    let mut lo = 0usize;
    let mut hi = cuts.len() - 1;
    let mut best = cuts[0];
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let end = cuts[mid];
        let n = tok.encode_single(&raw[..end], max_len).len();
        if n <= cap {
            best = end;
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    raw[..best].to_string()
}

fn build_batch_variants(
    tok: &Tokenizer,
    batch: usize,
    target_tok: usize,
    max_len: usize,
) -> Vec<String> {
    let n_variants = batch.min(SENTENCES.len());
    (0..n_variants)
        .map(|s| build_text_for_tokens(tok, target_tok, s, max_len))
        .collect()
}

fn fmt_us(us: f64) -> String {
    if us >= 1_000.0 {
        format!("{:.2} ms", us / 1_000.0)
    } else {
        format!("{:.1} us", us)
    }
}

fn run_case(model: &StaticModel, tok: &Tokenizer, spec: CaseSpec) -> Result<CaseResult, String> {
    let max_len = model.max_seq_len();
    let variants = build_batch_variants(tok, spec.batch, spec.target_tok, max_len);
    let texts: Vec<&str> = (0..spec.batch)
        .map(|i| variants[i % variants.len()].as_str())
        .collect();

    // Aquecimento
    let mut check_tokens = 0usize;
    for _ in 0..spec.warmup {
        let mut t_sum = 0usize;
        for &t in &texts {
            let ids = tok.encode_single(t, max_len);
            t_sum += ids.len();
            black_box(ids);
        }
        let (emb, toks) = model.embed(&texts, max_len)?;
        check_tokens = toks;
        debug_assert_eq!(t_sum, toks);
        black_box(emb);
    }

    // Medicao isolada de tokenizacao
    let mut tok_us = Vec::with_capacity(spec.iters);
    for _ in 0..spec.iters {
        let t0 = Instant::now();
        let mut sum = 0usize;
        for &t in &texts {
            let ids = tok.encode_single(t, max_len);
            sum += ids.len();
            black_box(ids);
        }
        black_box(sum);
        tok_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    // Medicao ponta a ponta (StaticModel::embed)
    let mut tot_us = Vec::with_capacity(spec.iters);
    let t_wall = Instant::now();
    for _ in 0..spec.iters {
        let t0 = Instant::now();
        let (emb, toks) = model.embed(&texts, max_len)?;
        black_box(emb);
        black_box(toks);
        tot_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let wall_s = t_wall.elapsed().as_secs_f64().max(1e-9);

    tok_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tot_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let tok_p50 = percentile(&tok_us, 0.50);
    let tot_p50 = percentile(&tot_us, 0.50);
    let tot_p95 = percentile(&tot_us, 0.95);
    let pool_p50 = (tot_p50 - tok_p50).max(0.0);
    let tok_pct = if tot_p50 > 0.0 {
        (tok_p50 / tot_p50 * 100.0).min(100.0)
    } else {
        0.0
    };
    let docs_s = (spec.batch * spec.iters) as f64 / wall_s;
    let tok_s = (check_tokens * spec.iters) as f64 / wall_s;

    Ok(CaseResult {
        spec,
        avg_tok: check_tokens as f64 / spec.batch as f64,
        total_tok_batch: check_tokens,
        tok_p50_us: tok_p50,
        pool_p50_us: pool_p50,
        tot_p50_us: tot_p50,
        tot_p95_us: tot_p95,
        tok_pct,
        docs_s,
        tok_s,
    })
}

fn render_json(
    model_dir: &Path,
    model: &StaticModel,
    cpu: &CpuInfo,
    threads_req: usize,
    profile: &str,
    load_ms: f64,
    tok_load_ms: f64,
    rss_model_mib: f64,
    rss_end_mib: f64,
    results: &[CaseResult],
) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"engine\": \"atlantico\",");
    let _ = writeln!(out, "  \"version\": {},", quote_str(atlantico::VERSION));
    let _ = writeln!(out, "  \"model_id\": {},", quote_str(model.model_id()));
    let _ = writeln!(
        out,
        "  \"model_dir\": {},",
        quote_str(&model_dir.display().to_string())
    );
    let _ = writeln!(
        out,
        "  \"weights_format\": {},",
        quote_str(model.weights_format())
    );
    let _ = writeln!(out, "  \"dim\": {},", model.dim());
    let _ = writeln!(out, "  \"vocab_size\": {},", model.vocab_size());
    let _ = writeln!(out, "  \"weight_bytes\": {},", model.weight_bytes());
    let _ = writeln!(out, "  \"arch\": {},", quote_str(cpu.arch));
    let _ = writeln!(out, "  \"cpu_threads\": {},", cpu.threads);
    let _ = writeln!(out, "  \"threads_requested\": {},", threads_req);
    let _ = writeln!(out, "  \"profile\": {},", quote_str(profile));
    let _ = writeln!(out, "  \"load_ms\": {load_ms:.2},");
    let _ = writeln!(out, "  \"tok_load_ms\": {tok_load_ms:.2},");
    let _ = writeln!(out, "  \"rss_model_mib\": {rss_model_mib:.2},");
    let _ = writeln!(out, "  \"rss_end_mib\": {rss_end_mib:.2},");
    let _ = writeln!(out, "  \"cases\": [");
    for (i, r) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"profile\":{},\"name\":{},\"batch\":{},\"target_tok\":{},\"avg_tok\":{:.1},\"tokens_per_batch\":{},\"iters\":{},\"tok_p50_us\":{:.2},\"pool_p50_us\":{:.2},\"tot_p50_us\":{:.2},\"tot_p95_us\":{:.2},\"tok_pct\":{:.1},\"docs_s\":{:.1},\"tok_s\":{:.1}}}{comma}",
            quote_str(r.spec.profile),
            quote_str(r.spec.name),
            r.spec.batch,
            r.spec.target_tok,
            r.avg_tok,
            r.total_tok_batch,
            r.spec.iters,
            r.tok_p50_us,
            r.pool_p50_us,
            r.tot_p50_us,
            r.tot_p95_us,
            r.tok_pct,
            r.docs_s,
            r.tok_s,
        );
    }
    let _ = writeln!(out, "  ]");
    out.push('}');
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "uso: bench_static --model <dir> [--profile a|b|c|all] [--threads N] [--json-out <arquivo>]"
        );
        return;
    }

    let model_dir = PathBuf::from(
        arg_val(&args, "--model").unwrap_or_else(|| "../dist/pititinga-1".to_string()),
    );
    let profile = arg_val(&args, "--profile").unwrap_or_else(|| "a".to_string());
    let cpu = CpuInfo::detect();
    let threads_req: usize = arg_val(&args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(cpu.threads);
    let json_out = arg_val(&args, "--json-out").map(PathBuf::from);

    let specs = match specs_for_profile(&profile) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("erro: {e}");
            std::process::exit(2);
        }
    };

    let t_all = Instant::now();
    let t_load = Instant::now();
    let model = match StaticModel::load_with_threads(&model_dir, threads_req) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("erro ao carregar modelo em {}: {e}", model_dir.display());
            std::process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let rss_model_mib = peak_rss_mib();

    // Carregado separadamente apenas para isolar o tempo de tokenizacao no breakdown.
    let t_tok_load = Instant::now();
    let tok = match Tokenizer::from_file_kind(
        &model_dir.join("tokenizer.json"),
        TokenizerKind::Static32k,
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("erro ao carregar tokenizer.json: {e}");
            std::process::exit(1);
        }
    };
    let tok_load_ms = t_tok_load.elapsed().as_secs_f64() * 1e3;

    println!("========================================================================================================");
    println!(
        "atlantico v{} | {} ({}) | dim={} vocab={} | peso={:.2} MB",
        atlantico::VERSION,
        model.model_id(),
        model.weights_format(),
        model.dim(),
        model.vocab_size(),
        model.weight_bytes() as f64 / 1e6
    );
    println!(
        "cpu={} ({}t disp, {}t ativo) | perfil={} | load={:.1} ms (tok={:.1} ms) | rss_modelo={:.1} MiB",
        cpu.arch,
        cpu.threads,
        model.num_threads(),
        profile,
        load_ms,
        tok_load_ms,
        rss_model_mib
    );
    println!("========================================================================================================");
    println!(
        "{:<10} {:>5} {:>7} {:>10} {:>10} {:>10} {:>10} {:>6} {:>10} {:>11}",
        "cenario",
        "batch",
        "tok/doc",
        "tok_p50",
        "pool_p50",
        "tot_p50",
        "tot_p95",
        "%tok",
        "docs/s",
        "tok/s"
    );
    println!("--------------------------------------------------------------------------------------------------------");

    let mut results = Vec::with_capacity(specs.len());
    for spec in specs {
        let r = match run_case(&model, &tok, spec) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("erro no cenario {}: {e}", spec.name);
                std::process::exit(1);
            }
        };
        let mt_batch = model.num_threads() > 1 && r.spec.batch >= 4;
        let pool_col = if mt_batch {
            "-".to_string()
        } else {
            fmt_us(r.pool_p50_us)
        };
        let pct_col = if mt_batch {
            format!("{}t", model.num_threads())
        } else {
            format!("{:>5.1}%", r.tok_pct)
        };
        println!(
            "{:<10} {:>5} {:>7.1} {:>10} {:>10} {:>10} {:>10} {:>6} {:>10.1} {:>11.0}",
            r.spec.name,
            r.spec.batch,
            r.avg_tok,
            fmt_us(r.tok_p50_us),
            pool_col,
            fmt_us(r.tot_p50_us),
            fmt_us(r.tot_p95_us),
            pct_col,
            r.docs_s,
            r.tok_s
        );
        results.push(r);
    }

    let rss_end_mib = peak_rss_mib();
    println!("--------------------------------------------------------------------------------------------------------");
    println!(
        "concluido em {:.2} s | rss_modelo={:.1} MiB | rss_final={:.1} MiB",
        t_all.elapsed().as_secs_f64(),
        rss_model_mib,
        rss_end_mib
    );

    if let Some(path) = json_out {
        let json = render_json(
            &model_dir,
            &model,
            &cpu,
            threads_req,
            &profile,
            load_ms,
            tok_load_ms,
            rss_model_mib,
            rss_end_mib,
            &results,
        );
        if let Err(e) = fs::write(&path, json) {
            eprintln!("erro ao gravar {}: {e}", path.display());
            std::process::exit(1);
        }
        println!("json salvo em {}", path.display());
    }
}
