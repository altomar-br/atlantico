//! Paridade do Pititinga-1 contra embeddings de referência do `model2vec`.
//! Fixture: `scripts/gen_static_parity.py` -> `tests/data/static_parity.jsonl`.
//! Pesos: `dist/pititinga-1`; sem o diretório, o teste é pulado.

use std::path::Path;

use atlantico::json::{self, Value};
use atlantico::static_model::StaticModel;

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

#[test]
fn static_matches_model2vec() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model_dir = root.join("../dist/pititinga-1");
    if !model_dir.join("atlantico.json").exists() {
        eprintln!(
            "PULADO: {} ausente; exporte o modelo antes de rodar",
            model_dir.display()
        );
        return;
    }
    let model = StaticModel::load(&model_dir).unwrap();
    assert_eq!(model.dim(), 384);
    let data = std::fs::read_to_string(root.join("tests/data/static_parity.jsonl"))
        .expect("fixture ausente: rode scripts/gen_static_parity.py");

    let (mut n, mut n_cos) = (0, 0);
    let (mut min_cos, mut sum_cos) = (1.0f32, 0.0f64);
    let (mut max_abs, mut max_norm_err) = (0.0f32, 0.0f32);
    for line in data.lines() {
        let rec = json::parse(line).unwrap();
        let text = rec.get("text").unwrap().as_str().unwrap();
        let want = floats(rec.get("embedding").unwrap());
        assert_eq!(want.len(), model.dim());

        let (got, _) = model.embed(&[text], model.max_seq_len()).unwrap();
        assert_eq!(got.len(), model.dim());

        if text.is_empty() {
            assert!(got.iter().all(|&x| x == 0.0), "texto vazio deveria zerar");
        } else {
            let norm = got.iter().map(|x| x * x).sum::<f32>().sqrt();
            max_norm_err = max_norm_err.max((norm - 1.0).abs());
            assert!((norm - 1.0).abs() < 1e-5, "norma {norm} em {text:?}");
            let cos = cosine(&got, &want);
            min_cos = min_cos.min(cos);
            sum_cos += f64::from(cos);
            n_cos += 1;
            for (a, b) in got.iter().zip(&want) {
                max_abs = max_abs.max((a - b).abs());
            }
            assert!(cos > 0.9999, "cosine {cos} em {text:?}");
        }
        n += 1;
    }
    assert!(n >= 8, "fixture com poucos casos: {n}");
    assert!(n_cos > 0, "fixture sem casos nao vazios");
    eprintln!(
        "[static parity] n={n} n_cos={n_cos} min_cos={min_cos:.7} mean_cos={:.7} max_abs={max_abs:.3e} max_norm_err={max_norm_err:.3e}",
        sum_cos / n_cos as f64
    );
}

#[test]
fn static_all_caps_guard_recovers_semantic_similarity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model_dir = root.join("../dist/pititinga-1");
    if !model_dir.join("atlantico.json").exists() {
        return;
    }
    let model = StaticModel::load(&model_dir).unwrap();
    let pairs = [
        (
            "ACÓRDÃO DO STF SOBRE RESPONSABILIDADE CIVIL BANCÁRIA",
            "Acórdão do STF sobre responsabilidade civil bancária",
            "acórdão do stf sobre responsabilidade civil bancária",
        ),
        (
            "DISPENSA DE LICITAÇÃO POR VALOR CONFORME LEI 14.133/2021",
            "Dispensa de licitação por valor conforme Lei 14.133/2021",
            "dispensa de licitação por valor conforme lei 14.133/2021",
        ),
        (
            "NOTA FISCAL DE PRESTAÇÃO DE SERVIÇOS EM NUVEM",
            "Nota fiscal de prestação de serviços em nuvem",
            "nota fiscal de prestação de serviços em nuvem",
        ),
    ];
    for (upper, mixed, lower) in pairs {
        let (embs, _) = model
            .embed(&[upper, mixed, lower], model.max_seq_len())
            .unwrap();
        let d = model.dim();
        let e_up = &embs[..d];
        let e_mix = &embs[d..2 * d];
        let e_low = &embs[2 * d..];
        let cos_up_low = cosine(e_up, e_low);
        let cos_up_mix = cosine(e_up, e_mix);
        assert!(
            (cos_up_low - 1.0).abs() < 1e-6,
            "all-caps deve coincidir exatamente com minusculas: cos={cos_up_low} em {upper:?}"
        );
        assert!(
            cos_up_mix > 0.85,
            "all-caps deve recuperar proximidade com caixa mista: cos={cos_up_mix} em {upper:?}"
        );
    }
    // Siglas curtas isoladas nao devem ser convertidas para minusculas.
    let (sigla_embs, _) = model.embed(&["STF", "stf"], model.max_seq_len()).unwrap();
    let d = model.dim();
    assert!(
        cosine(&sigla_embs[..d], &sigla_embs[d..]) < 0.999,
        "sigla curta isolada nao deve sofrer lowercase"
    );
}
