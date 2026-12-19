//! Paridade numerica direta entre o runtime nativo e `atlantico.wasm` (`wasm32-unknown-unknown`).
//! Gera referencias nativas exatas (Amborê-1 nos 20 casos PT-BR e Pititinga-1 f32/int8/int4 nos
//! 9 casos PT-BR) e executa `tests/wasm_parity.mjs` via Node.js.
//! Sem o `.wasm`, os pesos em `../dist/` ou `node`, o teste e pulado (convencao do CI).

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use atlantico::json;
use atlantico::static_model::StaticModel;
use atlantico::static_sparse::{SparseRoute, StaticSparseModel};

fn push_u32_array(out: &mut String, xs: &[u32]) {
    out.push('[');
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn push_f32_array(out: &mut String, xs: &[f32]) {
    out.push('[');
    for (i, &v) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        // Usa representacao completa de f32 em f64 para preservar precisao no JSON.
        let _ = write!(out, "{:.9e}", f64::from(v));
    }
    out.push(']');
}

#[test]
fn wasm_matches_native_for_ambore_and_pititinga() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wasm_path = root.join("target/wasm32-unknown-unknown/wasm-release/atlantico.wasm");
    let ambore_dir = root.join("../dist/ambore-1");
    let pititinga_dir = root.join("../dist/pititinga-1");

    if !wasm_path.exists()
        || !ambore_dir.join("atlantico.json").exists()
        || !pititinga_dir.join("atlantico.json").exists()
    {
        eprintln!(
            "PULADO: compile atlantico.wasm e garanta ../dist/ambore-1 e ../dist/pititinga-1 antes de rodar"
        );
        return;
    }

    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("PULADO: node nao encontrado no PATH");
        return;
    }

    // 1. Referencia nativa Amborê-1 (20 casos PT-BR)
    let sparse_fixture =
        std::fs::read_to_string(root.join("tests/data/static_sparse_parity.jsonl"))
            .expect("fixture static_sparse_parity ausente");
    let sparse_texts: Vec<String> = sparse_fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            json::parse(l)
                .unwrap()
                .get("text")
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    let sparse_model = StaticSparseModel::load_with_threads(&ambore_dir, 1).unwrap();

    // 2. Referencia nativa Pititinga-1 (9 casos PT-BR em f32, int8 e int4)
    let dense_fixture = std::fs::read_to_string(root.join("tests/data/static_parity.jsonl"))
        .expect("fixture static_parity ausente");
    let dense_texts: Vec<String> = dense_fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            json::parse(l)
                .unwrap()
                .get("text")
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    let dense_cfg = std::fs::read_to_string(pititinga_dir.join("atlantico.json")).unwrap();
    let dense_tok = std::fs::read_to_string(pititinga_dir.join("tokenizer.json")).unwrap();

    let mut payload = String::with_capacity(512 * 1024);
    payload.push_str("{\"ambore\":{\"docs\":[");
    for (i, text) in sparse_texts.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let (v, _) = sparse_model
            .encode_one(text, SparseRoute::Document, 0)
            .unwrap();
        payload.push_str("{\"indices\":");
        push_u32_array(&mut payload, &v.indices);
        payload.push_str(",\"values\":");
        push_f32_array(&mut payload, &v.values);
        payload.push('}');
    }
    payload.push_str("],\"qrys\":[");
    for (i, text) in sparse_texts.iter().enumerate() {
        if i > 0 {
            payload.push(',');
        }
        let (v, _) = sparse_model
            .encode_one(text, SparseRoute::Query, 0)
            .unwrap();
        payload.push_str("{\"indices\":");
        push_u32_array(&mut payload, &v.indices);
        payload.push_str(",\"values\":");
        push_f32_array(&mut payload, &v.values);
        payload.push('}');
    }
    payload.push_str("]},\"pititinga\":{");

    for (vi, (fmt, file)) in [
        ("f32", "model.safetensors"),
        ("int8", "model_int8.safetensors"),
        ("int4", "model_int4.safetensors"),
    ]
    .iter()
    .enumerate()
    {
        if vi > 0 {
            payload.push(',');
        }
        let w = std::fs::read(pititinga_dir.join(file)).unwrap();
        let model =
            StaticModel::from_bytes_with_format(&dense_cfg, &dense_tok, &w, Some(fmt), 1).unwrap();
        let _ = write!(payload, "\"{fmt}\":[");
        for (i, text) in dense_texts.iter().enumerate() {
            if i > 0 {
                payload.push(',');
            }
            let (emb, _) = model.embed(&[text.as_str()], 0).unwrap();
            push_f32_array(&mut payload, &emb);
        }
        payload.push(']');
    }
    payload.push_str("}}");

    let tmp_path =
        std::env::temp_dir().join(format!("atlantico_wasm_ref_{}.json", std::process::id()));
    std::fs::write(&tmp_path, &payload).unwrap();

    let status = Command::new("node")
        .arg(root.join("tests/wasm_parity.mjs"))
        .arg("--native-ref")
        .arg(&tmp_path)
        .status()
        .expect("falha ao executar node tests/wasm_parity.mjs");
    let _ = std::fs::remove_file(&tmp_path);

    assert!(status.success(), "paridade WASM vs nativo falhou");
}
