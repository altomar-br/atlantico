//! Gate T-R1: igualdade exata de ids contra `AutoTokenizer` + `EncoderAdapter` (Python).
//! Fixture: `scripts/gen_tok_fixture.py` -> `tests/data/tok_parity.jsonl`.

use atlantico::json::{self, Value};
use atlantico::tokenizer::{PackedBatch, Tokenizer, MAX_SEQ_LEN};

const SWEEP_CHUNK_PATTERNS: [fn(char, &mut String); 2] = [
    |c, s| {
        s.push('a');
        s.push(c);
    },
    |c, s| {
        s.push(' ');
        s.push(c);
        s.push('1');
    },
];

fn fnv(ids: &[u32]) -> String {
    let h = ids.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &i| {
        (h ^ u64::from(i)).wrapping_mul(0x100_0000_01B3)
    });
    format!("{h:016x}")
}

fn ids_of(v: &Value) -> Vec<u32> {
    v.get("ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn text<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).unwrap().as_str().unwrap()
}

fn num(v: &Value, k: &str) -> usize {
    v.get(k).unwrap().as_u64().unwrap() as usize
}

#[test]
fn ids_match_python_exactly() {
    let tok = Tokenizer::embedded().unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tok_parity.jsonl");
    let data =
        std::fs::read_to_string(path).expect("fixture ausente: rode scripts/gen_tok_fixture.py");
    let (mut singles, mut pairs, mut sweeps, mut full_len) = (0, 0, 0, 0);
    let mut fails = Vec::new();

    for (ln, line) in data.lines().enumerate() {
        let rec = json::parse(line).unwrap();
        let ok = match text(&rec, "kind") {
            "single" => {
                singles += 1;
                let got = tok.encode_single(text(&rec, "text"), num(&rec, "max_len"));
                full_len += usize::from(got.len() == MAX_SEQ_LEN);
                got == ids_of(&rec)
            }
            "pair" => {
                pairs += 1;
                tok.encode_pair(text(&rec, "a"), text(&rec, "b"), num(&rec, "max_len"))
                    == ids_of(&rec)
            }
            "sweep" => {
                sweeps += 1;
                let (start, n) = (num(&rec, "start") as u32, num(&rec, "n"));
                let mut s = String::new();
                let chars = (start..=char::MAX as u32)
                    .filter_map(char::from_u32)
                    .take(n);
                chars.for_each(|c| SWEEP_CHUNK_PATTERNS[num(&rec, "pat")](c, &mut s));
                let got = tok.encode_single(&s, MAX_SEQ_LEN);
                got.len() == num(&rec, "len") && fnv(&got) == text(&rec, "fnv")
            }
            k => panic!("kind desconhecido: {k}"),
        };
        if !ok {
            fails.push(ln + 1);
        }
    }

    println!("single={singles} pair={pairs} sweep={sweeps} sequencias_em_8192={full_len}");
    assert!(singles + pairs >= 1_000 && sweeps > 17_000 && full_len >= 8);
    assert!(
        fails.is_empty(),
        "{} divergencias, linhas do fixture: {:?}",
        fails.len(),
        &fails[..fails.len().min(20)]
    );
}

#[test]
fn packer_over_real_batch_is_contiguous() {
    let tok = Tokenizer::embedded().unwrap();
    let texts = [
        "Olá mundo",
        "segunda frase um pouco maior que a primeira",
        "x",
    ];
    let b: PackedBatch = tok.pack_singles(&texts, 8192).unwrap();
    let expect: Vec<_> = texts.iter().map(|t| tok.encode_single(t, 8192)).collect();
    assert_eq!(b.flat_ids, expect.concat());
    assert_eq!(
        b.cu_seqlens.last().copied().unwrap() as usize,
        b.flat_ids.len()
    );
    for (i, e) in expect.iter().enumerate() {
        let (lo, hi) = (b.cu_seqlens[i] as usize, b.cu_seqlens[i + 1] as usize);
        assert_eq!(b.pos[lo..hi], (0..e.len() as u32).collect::<Vec<_>>());
    }
}
