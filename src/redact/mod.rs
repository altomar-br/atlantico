//! Atlantico Redact: nucleo unico de redacao PII no Atlantico.
//!
//! Zero dependencias extras (apenas `std` + `unicode-normalization`), compila
//! igualmente para CPU nativa (C ABI / Python ctypes) e WebAssembly (`wasm32`).

pub mod det;
pub mod encoder;
pub mod offsets;
pub mod post;
pub mod tokenizer_bpe;

pub use det::{
    extrair_deterministicos, Perfil, SpanDet, REGION_BR, REGION_ES_LATAM, REGION_GLOBAL,
    REGION_ONDA1,
};
pub use encoder::{RedactConfig, RedactModel, RedactWeightsDType};
pub use offsets::{byte_para_char, normalizar_com_mapa, tabela_char_para_byte, MapaNormalizacao};
pub use post::{
    decodificar_spans_bioes, decodificar_spans_bioes_com_texto, parsear_neurais_json, redigir,
    restaurar, serializar_json, sha256_hex, trim_span_canonico, viterbi_bioes, ItemContrato,
    SaidaContrato, SpanNeural,
};
pub use tokenizer_bpe::RedactBpeTokenizer;
