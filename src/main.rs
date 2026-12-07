use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use atlantico::capi::ABI_VERSION;
use atlantico::config::{AtlanticoConfig, ModelConfig, ModelMode};
use atlantico::cpu::CpuInfo;
use atlantico::metal;
use atlantico::model::{validate_mrl_dim, Device, Encoder};
use atlantico::server::{self, dtype_name, parse_dtype_str, ServerConfig};
use atlantico::static_dan::{DanRoute, StaticDanModel};
use atlantico::static_model::StaticModel;
use atlantico::static_sparse::{SparseRoute, SparseVec, StaticSparseModel};
use atlantico::tokenizer::Tokenizer;
use atlantico::vulkan;
use atlantico::weights::DType;
use atlantico::VERSION;

fn print_info() {
    let cpu = CpuInfo::detect();
    let small_rr = ModelConfig::small(ModelMode::Reranker);
    let large_bb = ModelConfig::large(ModelMode::Backbone);
    let mtl = metal::probe_device_name().unwrap_or_else(|| "indisponivel".to_string());
    let vk = vulkan::probe_device_name().unwrap_or_else(|| "indisponivel".to_string());
    println!("atlantico v{VERSION} (C ABI v{ABI_VERSION})");
    println!(
        "cpu: arch={} threads={} neon={} dotprod={} i8mm={} avx2={} fma={}",
        cpu.arch, cpu.threads, cpu.neon, cpu.dotprod, cpu.i8mm, cpu.avx2, cpu.fma
    );
    println!("gpu: metal=\"{mtl}\" vulkan=\"{vk}\"");
    println!(
        "presets: small={} (+{} rerank_head) | large={}",
        small_rr.backbone_param_count(),
        small_rr.total_param_count() - small_rr.backbone_param_count(),
        large_bb.backbone_param_count()
    );
    println!("uso:");
    println!("  atlantico info [--model <dir>]");
    println!("  atlantico embed --model <dir> [--device cpu|metal|vulkan|auto] [--dtype q8|f16|f32] [--dim N] [--route document|query] [--max-len N] [--threads N] <texto1> [texto2 ...]");
    println!("  atlantico rerank --model <dir> [--device cpu|metal|vulkan|auto] [--dtype q8|f16|f32] [--max-len N] [--top-n N] [--threads N] --query <q> <doc1> [doc2 ...]");
    println!("  atlantico serve [--host 127.0.0.1] [--port 8080] [--device cpu|metal|vulkan|auto] [--embed-model <dir>] [--rerank-model <dir>] [--dtype q8|f16|f32] [--threads N]");
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(next_arg(args, &mut i, "--model")?),
            a => return Err(format!("argumento desconhecido em info: `{a}`")),
        }
        i += 1;
    }
    let Some(dir) = model_dir else {
        print_info();
        return Ok(());
    };
    let cfg_path = Path::new(&dir).join("atlantico.json");
    if !cfg_path.exists() {
        return Err(format!(
            "info --model: {} ausente; o modelo nao e static",
            cfg_path.display()
        ));
    }
    let cfg = AtlanticoConfig::from_json(
        &std::fs::read_to_string(&cfg_path).map_err(|e| format!("{}: {e}", cfg_path.display()))?,
    )?;
    println!("atlantico v{VERSION} (C ABI v{ABI_VERSION})");
    match cfg {
        AtlanticoConfig::Static(cfg) => {
            println!("model: {}", cfg.model_id);
            println!("mode: static");
            println!("arch: {}", cfg.arch);
            println!("dim: {}", cfg.dim);
            println!("vocab_size: {}", cfg.vocab_size);
            println!("weights_format: {}", cfg.weights_format);
            println!("max_seq_len: {}", cfg.max_seq_len);
            println!("pad_id: {}", cfg.pad_id);
            println!("tokenizer_id: {}", cfg.tokenizer_id);
        }
        AtlanticoConfig::StaticDan(cfg) => {
            let dims = cfg
                .mrl_dims
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            println!("model: {}", cfg.model_id);
            println!("mode: static-dan");
            println!("arch: {}", cfg.arch);
            println!(
                "dims: emb={} hid={} out={} mrl=[{}]",
                cfg.d_emb, cfg.d_hid, cfg.d_out, dims
            );
            println!(
                "layers: n_res={} q_layers={} norm_eps={:e}",
                cfg.n_res, cfg.q_layers, cfg.norm_eps
            );
            println!(
                "routes: [{}] (default={})",
                cfg.routes.join(","),
                cfg.default_route
            );
            println!("vocab_size: {}", cfg.vocab_size);
            println!("weights_format: {}", cfg.weights_format);
            println!("max_seq_len: {}", cfg.max_seq_len);
            println!("pad_id: {}", cfg.pad_id);
            println!("tokenizer_id: {}", cfg.tokenizer_id);
        }
        AtlanticoConfig::StaticSparse(cfg) => {
            println!("model: {}", cfg.model_id);
            println!("mode: static-sparse");
            println!("arch: {}", cfg.arch);
            println!("vocab_size: {}", cfg.vocab_size);
            println!("max_seq_len: {}", cfg.max_seq_len);
            println!("lowercase: {}", cfg.lowercase);
            println!(
                "params: k1={} norm_coef={} len_exp={} pool_exp={} min_sim={} n_neighbours={} min_diag_expand={}",
                cfg.k1,
                cfg.norm_coefficient,
                cfg.length_exponent,
                cfg.pool_exponent,
                cfg.min_similarity,
                cfg.n_neighbours,
                cfg.min_diag_expand
            );
            println!("pad_id: {}", cfg.pad_id);
            println!("tokenizer_id: {}", cfg.tokenizer_id);
        }
    }
    Ok(())
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("valor ausente para {flag}"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("valor invalido para {flag}: `{val}`"))
}

fn default_dtype_for_device(device: Device, explicit: Option<DType>) -> DType {
    if let Some(dt) = explicit {
        return dt;
    }
    match device {
        Device::Metal | Device::Vulkan => DType::F16,
        Device::Cpu | Device::Auto => DType::Q8_0,
    }
}

fn print_embeddings(dim: usize, embs: &[f32], total_tokens: usize) {
    let mut out = String::with_capacity(128 + embs.len() * 12);
    let _ = write!(out, r#"{{"dim":{dim},"embeddings":["#);
    for (idx, vec) in embs.chunks_exact(dim).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, &x) in vec.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "{x}");
        }
        out.push(']');
    }
    let _ = write!(out, r#"],"usage":{{"total_tokens":{total_tokens}}}}}"#);
    println!("{out}");
}

fn print_sparse_embeddings(dim: usize, vecs: &[SparseVec], total_tokens: usize) {
    let mut out = String::with_capacity(128 + vecs.len() * 256);
    let _ = write!(out, r#"{{"dim":{dim},"vectors":["#);
    for (idx, v) in vecs.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(r#"{"indices":["#);
        for (j, &c) in v.indices.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "{c}");
        }
        out.push_str(r#"],"values":["#);
        for (j, &x) in v.values.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "{x}");
        }
        out.push_str("]}");
    }
    let _ = write!(out, r#"],"usage":{{"total_tokens":{total_tokens}}}}}"#);
    println!("{out}");
}

fn cmd_embed(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<String> = None;
    let mut dtype_opt: Option<DType> = None;
    let mut device = Device::Cpu;
    let mut mrl_dim: Option<usize> = None;
    let mut route_opt: Option<DanRoute> = None;
    let mut max_len: usize = 0;
    let mut threads: usize = 0;
    let mut texts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(next_arg(args, &mut i, "--model")?),
            "--dtype" => dtype_opt = Some(parse_dtype_str(&next_arg(args, &mut i, "--dtype")?)?),
            "--device" | "-d" => device = Device::parse(&next_arg(args, &mut i, "--device")?)?,
            "--dim" | "--dimensions" => {
                mrl_dim = Some(parse_usize(&next_arg(args, &mut i, "--dim")?, "--dim")?);
            }
            "--route" => route_opt = Some(DanRoute::parse(&next_arg(args, &mut i, "--route")?)?),
            "--max-len" => {
                max_len = parse_usize(&next_arg(args, &mut i, "--max-len")?, "--max-len")?
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?
            }
            "--" => {
                texts.extend_from_slice(&args[i + 1..]);
                break;
            }
            a if a.starts_with('-') => return Err(format!("flag desconhecida em embed: `{a}`")),
            txt => texts.push(txt.to_string()),
        }
        i += 1;
    }

    let dir = model_dir.ok_or("embed requer --model <dir>")?;
    if texts.is_empty() {
        return Err("embed requer ao menos um texto".into());
    }
    let cfg_path = Path::new(&dir).join("atlantico.json");
    if cfg_path.exists() {
        if !matches!(device, Device::Cpu | Device::Auto) {
            return Err("modelo static opera em CPU; use --device cpu ou auto".into());
        }
        let cfg = AtlanticoConfig::from_json(
            &std::fs::read_to_string(&cfg_path)
                .map_err(|e| format!("{}: {e}", cfg_path.display()))?,
        )?;
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        match cfg {
            AtlanticoConfig::Static(_) => {
                if route_opt.is_some() {
                    return Err("modelo static nao suporta --route".into());
                }
                let t_load = Instant::now();
                let model = StaticModel::load_with_threads(Path::new(&dir), threads)?;
                let load_s = t_load.elapsed().as_secs_f64();
                if let Some(dt) = dtype_opt {
                    let ok = matches!(
                        (dt, model.weights_format()),
                        (DType::F32, "f32") | (DType::Q8_0, "int8")
                    );
                    if !ok {
                        return Err(format!(
                            "modelo usa weights_format `{}`; --dtype {} incompativel",
                            model.weights_format(),
                            dtype_name(dt)
                        ));
                    }
                }
                let dim = match mrl_dim {
                    Some(d) if d == model.dim() => d,
                    Some(d) => {
                        return Err(format!(
                            "modelo static tem dim {}; --dim {d} nao se aplica",
                            model.dim()
                        ))
                    }
                    None => model.dim(),
                };
                let cap_len = if max_len == 0 {
                    model.max_seq_len()
                } else {
                    max_len.min(model.max_seq_len())
                };
                let t_run = Instant::now();
                let (embs, total_tokens) = model.embed(&refs, cap_len)?;
                let run_s = t_run.elapsed().as_secs_f64();
                print_embeddings(dim, &embs, total_tokens);
                eprintln!(
                    "[embed] device=cpu model={} dtype={} threads={} docs={} dim={} tokens={} load={:.2}s run={:.2}ms ({:.0} tok/s)",
                    model.model_id(),
                    model.weights_format(),
                    model.num_threads(),
                    texts.len(),
                    dim,
                    total_tokens,
                    load_s,
                    run_s * 1e3,
                    total_tokens as f64 / run_s.max(1e-9),
                );
            }
            AtlanticoConfig::StaticDan(_) => {
                let t_load = Instant::now();
                let model = StaticDanModel::load_with_threads(Path::new(&dir), threads)?;
                let load_s = t_load.elapsed().as_secs_f64();
                if let Some(dt) = dtype_opt {
                    if dt != DType::Q8_0 {
                        return Err(format!(
                            "modelo usa weights_format `{}`; --dtype {} incompativel",
                            model.weights_format(),
                            dtype_name(dt)
                        ));
                    }
                }
                let dim = match mrl_dim {
                    Some(d) => model.config().validate_mrl_dim(d)?,
                    None => model.dim(),
                };
                let route = route_opt.unwrap_or_else(|| model.default_route());
                let cap_len = if max_len == 0 {
                    model.max_seq_len()
                } else {
                    max_len.min(model.max_seq_len())
                };
                let t_run = Instant::now();
                let (embs, total_tokens) = model.embed(&refs, route, mrl_dim, cap_len)?;
                let run_s = t_run.elapsed().as_secs_f64();
                print_embeddings(dim, &embs, total_tokens);
                eprintln!(
                    "[embed] device=cpu model={} dtype={} route={} threads={} docs={} dim={} tokens={} load={:.2}s run={:.2}ms ({:.0} tok/s)",
                    model.model_id(),
                    model.weights_format(),
                    route.as_str(),
                    model.num_threads(),
                    texts.len(),
                    dim,
                    total_tokens,
                    load_s,
                    run_s * 1e3,
                    total_tokens as f64 / run_s.max(1e-9),
                );
            }
            AtlanticoConfig::StaticSparse(_) => {
                if mrl_dim.is_some() {
                    return Err("modelo static-sparse nao suporta --dim".into());
                }
                let t_load = Instant::now();
                let model = StaticSparseModel::load_with_threads(Path::new(&dir), threads)?;
                let load_s = t_load.elapsed().as_secs_f64();
                let route = match route_opt {
                    None | Some(DanRoute::Document) => SparseRoute::Document,
                    Some(DanRoute::Query) => SparseRoute::Query,
                };
                let cap_len = if max_len == 0 {
                    model.max_seq_len()
                } else {
                    max_len.min(model.max_seq_len())
                };
                let t_run = Instant::now();
                let (vecs, total_tokens) = model.encode_batch(&refs, route, cap_len)?;
                let run_s = t_run.elapsed().as_secs_f64();
                print_sparse_embeddings(model.vocab_size(), &vecs, total_tokens);
                let total_nnz: usize = vecs.iter().map(SparseVec::nnz).sum();
                eprintln!(
                    "[embed-sparse] device=cpu model={} route={} threads={} docs={} vocab={} nnz={} tokens={} load={:.2}s run={:.2}ms ({:.0} tok/s)",
                    model.model_id(),
                    route.as_str(),
                    model.num_threads(),
                    texts.len(),
                    model.vocab_size(),
                    total_nnz,
                    total_tokens,
                    load_s,
                    run_s * 1e3,
                    total_tokens as f64 / run_s.max(1e-9),
                );
            }
        }
        return Ok(());
    }
    if route_opt.is_some() {
        return Err("--route aplica-se apenas a modelos static-dan".into());
    }
    let dtype = default_dtype_for_device(device, dtype_opt);
    let n_threads = if threads == 0 {
        CpuInfo::detect().threads
    } else {
        threads
    };

    let t_load = Instant::now();
    let tok = Tokenizer::embedded()?;
    let enc = Encoder::load_with_device(Path::new(&dir), dtype, n_threads, device)?;
    let dim = match mrl_dim {
        Some(d) => validate_mrl_dim(&enc.cfg, d)?,
        None => enc.cfg.hidden_size,
    };
    let cap_len = if max_len == 0 {
        enc.cfg.max_seq_len
    } else {
        max_len.min(enc.cfg.max_seq_len)
    };
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();

    let t_run = Instant::now();
    let batch = tok.pack_singles(&refs, cap_len)?;
    let total_tokens = batch.flat_ids.len();
    let embs = enc.embed(&batch, mrl_dim)?;
    let run_s = t_run.elapsed().as_secs_f64();

    print_embeddings(dim, &embs, total_tokens);

    eprintln!(
        "[embed] device={} [{}] dtype={} threads={} docs={} dim={} tokens={} load={:.2}s run={:.2}ms ({:.0} tok/s)",
        enc.device().as_str(),
        enc.device_name(),
        dtype_name(enc.dtype()),
        enc.num_threads(),
        texts.len(),
        dim,
        total_tokens,
        t_load.elapsed().as_secs_f64() - run_s,
        run_s * 1e3,
        total_tokens as f64 / run_s.max(1e-9),
    );
    Ok(())
}

fn cmd_rerank(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<String> = None;
    let mut query: Option<String> = None;
    let mut dtype_opt: Option<DType> = None;
    let mut device = Device::Cpu;
    let mut max_len: usize = 0;
    let mut top_n: Option<usize> = None;
    let mut threads: usize = 0;
    let mut docs: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => model_dir = Some(next_arg(args, &mut i, "--model")?),
            "--query" | "-q" => query = Some(next_arg(args, &mut i, "--query")?),
            "--dtype" => dtype_opt = Some(parse_dtype_str(&next_arg(args, &mut i, "--dtype")?)?),
            "--device" | "-d" => device = Device::parse(&next_arg(args, &mut i, "--device")?)?,
            "--max-len" => {
                max_len = parse_usize(&next_arg(args, &mut i, "--max-len")?, "--max-len")?
            }
            "--top-n" => top_n = Some(parse_usize(&next_arg(args, &mut i, "--top-n")?, "--top-n")?),
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?
            }
            "--" => {
                docs.extend_from_slice(&args[i + 1..]);
                break;
            }
            a if a.starts_with('-') => return Err(format!("flag desconhecida em rerank: `{a}`")),
            doc => docs.push(doc.to_string()),
        }
        i += 1;
    }

    let dir = model_dir.ok_or("rerank requer --model <dir>")?;
    if Path::new(&dir).join("atlantico.json").exists() {
        return Err("modelo static nao suporta rerank; use o comando embed".into());
    }
    let q = query.ok_or("rerank requer --query <texto>")?;
    if docs.is_empty() {
        return Err("rerank requer ao menos um documento".into());
    }
    if let Some(0) = top_n {
        return Err("--top-n deve ser >= 1".into());
    }
    let dtype = default_dtype_for_device(device, dtype_opt);
    let n_threads = if threads == 0 {
        CpuInfo::detect().threads
    } else {
        threads
    };

    let t_load = Instant::now();
    let tok = Tokenizer::embedded()?;
    let enc = Encoder::load_with_device(Path::new(&dir), dtype, n_threads, device)?;
    let cap_len = if max_len == 0 {
        enc.cfg.max_seq_len
    } else {
        max_len.min(enc.cfg.max_seq_len)
    };
    let pairs: Vec<(&str, &str)> = docs.iter().map(|d| (q.as_str(), d.as_str())).collect();

    let t_run = Instant::now();
    let batch = tok.pack_pairs(&pairs, cap_len)?;
    let total_tokens = batch.flat_ids.len();
    let scores = enc.rerank(&batch)?;
    let run_s = t_run.elapsed().as_secs_f64();

    let mut ranked: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if let Some(k) = top_n {
        ranked.truncate(k.min(ranked.len()));
    }

    let mut out = String::with_capacity(128 + ranked.len() * 40);
    out.push_str(r#"{"results":["#);
    for (pos, (idx, score)) in ranked.iter().enumerate() {
        if pos > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"index":{idx},"relevance_score":{score}}}"#);
    }
    let _ = write!(out, r#"],"usage":{{"total_tokens":{total_tokens}}}}}"#);
    println!("{out}");

    eprintln!(
        "[rerank] device={} [{}] dtype={} threads={} docs={} tokens={} load={:.2}s run={:.2}ms ({:.0} tok/s)",
        enc.device().as_str(),
        enc.device_name(),
        dtype_name(enc.dtype()),
        enc.num_threads(),
        docs.len(),
        total_tokens,
        t_load.elapsed().as_secs_f64() - run_s,
        run_s * 1e3,
        total_tokens as f64 / run_s.max(1e-9),
    );
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut cfg = ServerConfig::default();
    let mut dtype_opt: Option<DType> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => cfg.host = next_arg(args, &mut i, "--host")?,
            "--port" | "-p" => {
                let raw = next_arg(args, &mut i, "--port")?;
                cfg.port = raw
                    .parse::<u16>()
                    .map_err(|_| format!("porta invalida: `{raw}`"))?;
            }
            "--embed-model" => cfg.embed_model = Some(next_arg(args, &mut i, "--embed-model")?),
            "--rerank-model" => cfg.rerank_model = Some(next_arg(args, &mut i, "--rerank-model")?),
            "--dtype" => dtype_opt = Some(parse_dtype_str(&next_arg(args, &mut i, "--dtype")?)?),
            "--device" | "-d" => cfg.device = Device::parse(&next_arg(args, &mut i, "--device")?)?,
            "--threads" => {
                cfg.threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?
            }
            "--max-body-bytes" => {
                cfg.max_body_bytes = parse_usize(
                    &next_arg(args, &mut i, "--max-body-bytes")?,
                    "--max-body-bytes",
                )?;
            }
            other => return Err(format!("argumento desconhecido em serve: `{other}`")),
        }
        i += 1;
    }
    cfg.dtype = default_dtype_for_device(cfg.device, dtype_opt);
    server::serve(&cfg)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str);
    let rest = if args.len() > 2 { &args[2..] } else { &[] };

    let res = match cmd {
        None | Some("--help") | Some("-h") => {
            print_info();
            Ok(())
        }
        Some("info") => cmd_info(rest),
        Some("--version") | Some("-V") => {
            println!("atlantico {VERSION}");
            Ok(())
        }
        Some("embed") => cmd_embed(rest),
        Some("rerank") => cmd_rerank(rest),
        Some("serve") => cmd_serve(rest),
        Some(other) => Err(format!(
            "subcomando desconhecido: `{other}` (use `info`, `embed`, `rerank` ou `serve`)"
        )),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("erro: {msg}");
            ExitCode::from(2)
        }
    }
}
