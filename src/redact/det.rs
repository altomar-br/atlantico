//! F2.2: Motor deterministico modular (zero dependencias externas, tempo linear).
//!
//! Cobre todos os 18 rotulos deterministicos da Onda 1 (`global` + `pt-BR`) com
//! fronteiras alfanumericas estritas, checksums matematicos oficiais, desempate
//! por contexto adjacente e arquitetura modular `RegionMask` pronta para plugar
//! `REGION_ES_LATAM` na F5 sem refatorar o nucleo.

use unicode_normalization::UnicodeNormalization;

pub const REGION_GLOBAL: u32 = 1 << 0;
pub const REGION_BR: u32 = 1 << 1;
pub const REGION_ES_LATAM: u32 = 1 << 2;
pub const REGION_ONDA1: u32 = REGION_GLOBAL | REGION_BR;
pub const REGION_LATAM: u32 = REGION_GLOBAL | REGION_BR | REGION_ES_LATAM;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Perfil {
    Strict,
    Balanced,
}

impl Perfil {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Strict),
            1 => Ok(Self::Balanced),
            other => Err(format!("perfil invalido: {other} (0=strict, 1=balanced)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Balanced => "balanced",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpanDet {
    pub rotulo: &'static str,
    pub inicio_byte: usize,
    pub fim_byte: usize,
    pub validado: bool,
    /// Distancia em bytes ate a pista de contexto mais proxima (menor vence; u16::MAX = sem contexto).
    pub ctx_dist: u16,
    pub prioridade: u8,
}

const SEM_CTX: u16 = u16::MAX;

const DDDS_ANATEL: [&str; 67] = [
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "21", "22", "24", "27", "28", "31", "32",
    "33", "34", "35", "37", "38", "41", "42", "43", "44", "45", "46", "47", "48", "49", "51", "53",
    "54", "55", "61", "62", "63", "64", "65", "66", "67", "68", "69", "71", "73", "74", "75", "77",
    "79", "81", "82", "83", "84", "85", "86", "87", "88", "89", "91", "92", "93", "94", "95", "96",
    "97", "98", "99",
];

const UFS_BR: [&str; 27] = [
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB", "PR",
    "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
];

const TLDS_CONHECIDOS: [&str; 28] = [
    "com.br", "org.br", "gov.br", "net.br", "edu.br", "jus.br", "leg.br", "mil.br", "com.mx",
    "com.ar", "com.co", "com.pe", "com.cl", "com", "org", "net", "edu", "gov", "io", "ai", "app",
    "dev", "br", "mx", "ar", "cl", "co", "pe",
];

const ENTIDADES_MX: [&str; 33] = [
    "AS", "BC", "BS", "CC", "CL", "CM", "CS", "CH", "DF", "DG", "GT", "GR", "HG", "JC", "MC", "MN",
    "MS", "NT", "NL", "OC", "PL", "QT", "QR", "SP", "SL", "SR", "TC", "TS", "TL", "VZ", "YN", "ZS",
    "NE",
];

const PREFIXOS_CUIT_AR: [&str; 7] = ["20", "23", "24", "27", "30", "33", "34"];

const EXTENSOES_ARQUIVO: [&str; 12] = [
    "pdf", "doc", "docx", "xls", "xlsx", "csv", "txt", "json", "jsonl", "py", "rs", "md",
];

fn is_ddd_valido(ddd: &str) -> bool {
    DDDS_ANATEL.contains(&ddd)
}

fn is_uf_valida(uf: &str) -> bool {
    UFS_BR.contains(&uf)
}

fn is_alnum_before(bytes: &[u8], idx: usize) -> bool {
    idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_')
}

fn is_alnum_after(bytes: &[u8], idx: usize) -> bool {
    idx < bytes.len() && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
}

fn is_digit_before(bytes: &[u8], idx: usize) -> bool {
    idx > 0 && bytes[idx - 1].is_ascii_digit()
}

fn is_digit_after(bytes: &[u8], idx: usize) -> bool {
    idx < bytes.len() && bytes[idx].is_ascii_digit()
}

/// Remove acentos e converte para ASCII minusculo para matching de janela de contexto.
fn fold_ascii_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.nfd() {
        let u = ch as u32;
        if (0x0300..=0x036F).contains(&u) {
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn janela_contexto(
    texto: &str,
    ini: usize,
    fim: usize,
    raio_antes: usize,
    raio_depois: usize,
) -> String {
    let mut a = ini.saturating_sub(raio_antes);
    while a > 0 && !texto.is_char_boundary(a) {
        a -= 1;
    }
    let mut b = (fim + raio_depois).min(texto.len());
    while b < texto.len() && !texto.is_char_boundary(b) {
        b += 1;
    }
    fold_ascii_lower(&texto[a..b])
}

fn janela_antes(texto: &str, ini: usize, raio: usize) -> String {
    let mut a = ini.saturating_sub(raio);
    while a > 0 && !texto.is_char_boundary(a) {
        a -= 1;
    }
    fold_ascii_lower(&texto[a..ini])
}

/// Retorna a menor distancia em bytes da pista mais proxima na janela antes/depois.
/// Pista ANTES do valor tem distancia direta (0..=raio_antes); pista DEPOIS recebe offset +500
/// para priorizar sempre o rotulo que precede imediatamente o campo (ex.: `CNH: <num>`).
fn distancia_contexto(
    texto: &str,
    ini: usize,
    fim: usize,
    raio_antes: usize,
    raio_depois: usize,
    chaves: &[&str],
) -> u16 {
    let antes = janela_antes(texto, ini, raio_antes);
    let ab = antes.as_bytes();
    let mut best = SEM_CTX;
    for &k in chaves {
        let kb = k.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = antes[pos..].find(k) {
            let abs = pos + rel;
            let end = abs + kb.len();
            let left_ok = abs == 0 || !ab[abs - 1].is_ascii_alphanumeric();
            let right_ok = end == ab.len() || !ab[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                let d = (ab.len() - end).min(499) as u16;
                if d < best {
                    best = d;
                }
            }
            pos = abs + 1;
        }
    }
    if best < SEM_CTX {
        return best;
    }
    if raio_depois == 0 {
        return SEM_CTX;
    }
    let mut b = (fim + raio_depois).min(texto.len());
    while b < texto.len() && !texto.is_char_boundary(b) {
        b += 1;
    }
    let depois = fold_ascii_lower(&texto[fim..b]);
    let db = depois.as_bytes();
    for &k in chaves {
        let kb = k.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = depois[pos..].find(k) {
            let abs = pos + rel;
            let end = abs + kb.len();
            let left_ok = abs == 0 || !db[abs - 1].is_ascii_alphanumeric();
            let right_ok = end == db.len() || !db[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                let d = 500u16.saturating_add(abs.min(499) as u16);
                if d < best {
                    best = d;
                }
            }
            pos = abs + 1;
        }
    }
    best
}

fn contem_palavra_ou_prefixo(janela: &str, chaves: &[&str]) -> bool {
    let bytes = janela.as_bytes();
    for &k in chaves {
        let kb = k.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = janela[pos..].find(k) {
            let abs = pos + rel;
            let end = abs + kb.len();
            let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
            pos = abs + 1;
        }
    }
    false
}

fn trim_pontuacao_final(s: &str, fim: usize, eh_url: bool) -> (&str, usize) {
    let mut end = fim;
    let mut slice = s;
    let strip_chars: &[u8] = if eh_url {
        b".,;:!?)]}\"'<> "
    } else {
        b".,;:!?)]}\"'/- "
    };
    while !slice.is_empty() {
        let last = slice.as_bytes()[slice.len() - 1];
        if strip_chars.contains(&last) {
            slice = &slice[..slice.len() - 1];
            end -= 1;
        } else {
            break;
        }
    }
    (slice, end)
}

fn so_digitos(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| b - b'0')
        .collect()
}

// ===========================================================================
// Validadores matematicos oficiais — Onda 2 (es-LATAM: MX, AR, CL, CO, PE)
// ===========================================================================

fn data_yymmdd_valida(yymmdd: &[u8]) -> bool {
    if yymmdd.len() != 6 || !yymmdd.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mm = ((yymmdd[2] - b'0') * 10) + (yymmdd[3] - b'0');
    let dd = ((yymmdd[4] - b'0') * 10) + (yymmdd[5] - b'0');
    if !(1..=12).contains(&mm) || dd == 0 {
        return false;
    }
    let max_d = match mm {
        2 => 29,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    dd <= max_d
}

fn curp_char_val(c: char) -> Option<usize> {
    if c.is_ascii_digit() {
        return Some((c as u8 - b'0') as usize);
    }
    if c.is_ascii_uppercase() {
        let u = (c as u8 - b'A') as usize;
        // Dicionario RENAPO: 0-9 (0..9), A-N (10..23), Ñ (24), O-Z (25..36)
        return Some(if c <= 'N' { 10 + u } else { 11 + u });
    }
    if c == 'Ñ' {
        return Some(24);
    }
    None
}

pub fn validar_curp_mx(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() != 18 {
        return false;
    }
    if !chars[..4]
        .iter()
        .all(|c| c.is_ascii_uppercase() || *c == 'Ñ')
    {
        return false;
    }
    let dt: [u8; 6] = [
        chars[4] as u8,
        chars[5] as u8,
        chars[6] as u8,
        chars[7] as u8,
        chars[8] as u8,
        chars[9] as u8,
    ];
    if !data_yymmdd_valida(&dt) {
        return false;
    }
    if !matches!(chars[10], 'H' | 'M' | 'X') {
        return false;
    }
    let ent = format!("{}{}", chars[11], chars[12]);
    if !ENTIDADES_MX.contains(&ent.as_str()) {
        return false;
    }
    let cons_ok = |c: char| c.is_ascii_uppercase() && !matches!(c, 'A' | 'E' | 'I' | 'O' | 'U');
    if !cons_ok(chars[13]) || !cons_ok(chars[14]) || !cons_ok(chars[15]) {
        return false;
    }
    if !chars[16].is_ascii_alphanumeric() || !chars[17].is_ascii_digit() {
        return false;
    }
    let mut sum = 0usize;
    for (idx, &ch) in chars[..17].iter().enumerate() {
        let Some(v) = curp_char_val(ch) else {
            return false;
        };
        sum += v * (18 - idx);
    }
    let dv = (10 - (sum % 10)) % 10;
    dv == (chars[17] as u8 - b'0') as usize
}

pub fn validar_rfc_mx(s: &str) -> bool {
    let clean: Vec<u8> = s
        .bytes()
        .filter(|&b| b != b'-' && b != b' ')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    if clean.len() == 13 {
        if clean.as_slice() == b"XAXX010101000" || clean.as_slice() == b"XEXX010101000" {
            return true;
        }
        clean[..4].iter().all(|b| b.is_ascii_uppercase())
            && data_yymmdd_valida(&clean[4..10])
            && clean[10..13].iter().all(|b| b.is_ascii_alphanumeric())
    } else if clean.len() == 12 {
        clean[..3].iter().all(|b| b.is_ascii_uppercase())
            && data_yymmdd_valida(&clean[3..9])
            && clean[9..12].iter().all(|b| b.is_ascii_alphanumeric())
    } else {
        false
    }
}

pub fn validar_cuit_cuil_ar(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 {
        return false;
    }
    let pref = format!("{}{}", d[0], d[1]);
    if !PREFIXOS_CUIT_AR.contains(&pref.as_str()) {
        return false;
    }
    let w = [5usize, 4, 3, 2, 7, 6, 5, 4, 3, 2];
    let sum: usize = d[..10]
        .iter()
        .zip(w.iter())
        .map(|(&x, &p)| x as usize * p)
        .sum();
    let r = sum % 11;
    let dv_esperado = match r {
        0 => 0,
        1 => {
            // Caso especial AFIP para prefijo 23 (homem=9, mulher=4)
            return pref == "23" && (d[10] == 9 || d[10] == 4);
        }
        _ => (11 - r) as u8,
    };
    d[10] == dv_esperado
}

pub fn validar_rut_cl(s: &str) -> bool {
    let clean: Vec<u8> = s
        .bytes()
        .filter(|&b| b != b'.' && b != b'-' && b != b' ')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    if !(8..=9).contains(&clean.len()) {
        return false;
    }
    let body = &clean[..clean.len() - 1];
    let dv_char = clean[clean.len() - 1];
    if !body.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if body.iter().all(|&b| b == body[0]) {
        return false;
    }
    let mut sum = 0usize;
    let mut mul = 2usize;
    for &b in body.iter().rev() {
        sum += (b - b'0') as usize * mul;
        mul = if mul == 7 { 2 } else { mul + 1 };
    }
    let r = 11 - (sum % 11);
    let esperado = match r {
        11 => b'0',
        10 => b'K',
        v => b'0' + (v as u8),
    };
    dv_char == esperado
}

pub fn validar_nit_co(s: &str) -> bool {
    // NIT colombiano DIAN: 9 digitos base + 1 DV mod-11 (pesos 3,7,13,17,19,23,29,37,41 da direita)
    let d = so_digitos(s);
    if d.len() != 10 {
        return false;
    }
    let body = &d[..9];
    if body.iter().all(|&x| x == body[0]) {
        return false;
    }
    let pesos = [3usize, 7, 13, 17, 19, 23, 29, 37, 41];
    let sum: usize = body
        .iter()
        .rev()
        .zip(pesos.iter())
        .map(|(&x, &p)| x as usize * p)
        .sum();
    let r = sum % 11;
    let dv = if r > 1 { (11 - r) as u8 } else { r as u8 };
    d[9] == dv
}

pub fn validar_ruc_pe(s: &str) -> bool {
    // RUC peruano SUNAT: 11 digitos, prefixo 10/15/17/20, mod-11 pesos [5,4,3,2,7,6,5,4,3,2]
    let d = so_digitos(s);
    if d.len() != 11 {
        return false;
    }
    let pref = (d[0] * 10) + d[1];
    if !matches!(pref, 10 | 15 | 17 | 20) {
        return false;
    }
    let w = [5usize, 4, 3, 2, 7, 6, 5, 4, 3, 2];
    let sum: usize = d[..10]
        .iter()
        .zip(w.iter())
        .map(|(&x, &p)| x as usize * p)
        .sum();
    let r = 11 - (sum % 11);
    let dv = match r {
        10 => 0,
        11 => 1,
        v => v as u8,
    };
    d[10] == dv
}

fn validar_telefone_latam_e164(s_dig: &str) -> bool {
    let nd = s_dig.len();
    // MX (+52): 52 + 10 ou 52 + 1 + 10 (legacy celular)
    if s_dig.starts_with("52") && (nd == 12 || (nd == 13 && s_dig.as_bytes()[2] == b'1')) {
        return true;
    }
    // AR (+54): 54 + 10 ou 54 + 9 + 10
    if s_dig.starts_with("54") && (nd == 12 || (nd == 13 && s_dig.as_bytes()[2] == b'9')) {
        return true;
    }
    // CL (+56): 56 + 9
    if s_dig.starts_with("56") && nd == 11 {
        return true;
    }
    // CO (+57): 57 + 10
    if s_dig.starts_with("57") && nd == 12 {
        return true;
    }
    // PE (+51): 51 + 9
    if s_dig.starts_with("51") && nd == 11 {
        return true;
    }
    // UY (+598): 598 + 8..9
    if s_dig.starts_with("598") && (nd == 11 || nd == 12) {
        return true;
    }
    // PY (+595) / EC (+593): 3 + 9
    if (s_dig.starts_with("595") || s_dig.starts_with("593")) && nd == 12 {
        return true;
    }
    // VE (+58): 58 + 10
    if s_dig.starts_with("58") && nd == 12 {
        return true;
    }
    // BO (+591), CR (+506), PA (+507), GT (+502), SV (+503), HN (+504), NI (+505): 3 + 8
    if (s_dig.starts_with("591")
        || s_dig.starts_with("506")
        || s_dig.starts_with("507")
        || s_dig.starts_with("502")
        || s_dig.starts_with("503")
        || s_dig.starts_with("504")
        || s_dig.starts_with("505"))
        && nd == 11
    {
        return true;
    }
    // CU (+53): 53 + 8
    if s_dig.starts_with("53") && nd == 10 {
        return true;
    }
    // DO (+1-809/+1-829/+1-849) e PR (+1-787/+1-939): 1 + 10
    if nd == 11
        && (s_dig.starts_with("1809")
            || s_dig.starts_with("1829")
            || s_dig.starts_with("1849")
            || s_dig.starts_with("1787")
            || s_dig.starts_with("1939"))
    {
        return true;
    }
    false
}

// ===========================================================================
// Validadores oficiais adicionais America Latina (UY, EC, PY, BO, VE, CA/Caribe)
// ===========================================================================

#[inline(never)]
fn soma_pesos(d: &[u8], w: &[u8]) -> usize {
    d.iter()
        .zip(w.iter())
        .map(|(&x, &p)| (x as usize) * (p as usize))
        .sum()
}

/// Cedula de Identidad do Uruguai (DNIC): 7 ou 8 digitos (6 ou 7 corpo + 1 DV mod-10).
#[inline(never)]
pub fn validar_ci_uy(s: &str) -> bool {
    let mut d = so_digitos(s);
    if d.len() == 7 {
        d.insert(0, 0);
    }
    if d.len() != 8 || d.iter().all(|&x| x == 0) {
        return false;
    }
    let sum = soma_pesos(&d[..7], &[2, 9, 8, 7, 6, 3, 4]);
    d[7] == ((10 - (sum % 10)) % 10) as u8
}

/// RUT do Uruguai (DGI): 12 digitos, prefixo 01..=21, posicoes 8..10 = 00, mod-11.
#[inline(never)]
pub fn validar_rut_uy(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 12 {
        return false;
    }
    let pref = d[0] * 10 + d[1];
    if !(1..=21).contains(&pref) || d[2..8].iter().all(|&x| x == 0) || d[8] != 0 || d[9] != 0 {
        return false;
    }
    let sum = soma_pesos(&d[..11], &[4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]);
    let dv = match 11 - (sum % 11) {
        11 => 0,
        10 => return false,
        v => v as u8,
    };
    d[11] == dv
}

#[inline(never)]
fn validar_ci_ec_digitos(d: &[u8]) -> bool {
    if d.len() != 10 {
        return false;
    }
    let prov = d[0] * 10 + d[1];
    if !((1..=24).contains(&prov) || prov == 30) || d[2] > 5 {
        return false;
    }
    let mut sum = 0usize;
    for (idx, &x) in d[..9].iter().enumerate() {
        let mut prod = x * if idx % 2 == 0 { 2 } else { 1 };
        if prod >= 10 {
            prod -= 9;
        }
        sum += prod as usize;
    }
    d[9] == ((10 - (sum % 10)) % 10) as u8
}

/// Cedula de Ciudadania do Equador (Registro Civil): 10 digitos, provincia 01..=24 ou 30, 3o dig 0..=5, mod-10.
pub fn validar_ci_ec(s: &str) -> bool {
    validar_ci_ec_digitos(&so_digitos(s))
}

/// RUC do Equador (SRI): 13 digitos (pessoa natural 0..=5, publica 6, privada 9), estabelecimento != 000.
#[inline(never)]
pub fn validar_ruc_ec(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 13 {
        return false;
    }
    let prov = d[0] * 10 + d[1];
    if !((1..=24).contains(&prov) || prov == 30) || (d[10] | d[11] | d[12]) == 0 {
        return false;
    }
    match d[2] {
        0..=5 => validar_ci_ec_digitos(&d[..10]),
        6 => {
            if d[9] != 0 {
                return false;
            }
            let rem = soma_pesos(&d[..8], &[3, 2, 7, 6, 5, 4, 3, 2]) % 11;
            let dv = if rem == 0 { 0 } else { (11 - rem) as u8 };
            dv < 10 && d[8] == dv
        }
        9 => {
            let rem = soma_pesos(&d[..9], &[4, 3, 2, 7, 6, 5, 4, 3, 2]) % 11;
            let dv = if rem == 0 { 0 } else { (11 - rem) as u8 };
            dv < 10 && d[9] == dv
        }
        _ => false,
    }
}

/// RUC do Paraguai (SET/DNIT): 6..=8 digitos de base + 1 DV mod-11 (pesos 2,3,4... da direita p/ esquerda).
#[inline(never)]
pub fn validar_ruc_py(s: &str) -> bool {
    let d = so_digitos(s);
    if !(7..=9).contains(&d.len()) || d[..d.len() - 1].iter().all(|&x| x == 0) {
        return false;
    }
    let body = &d[..d.len() - 1];
    let mut k = 2usize;
    let mut sum = 0usize;
    for &x in body.iter().rev() {
        sum += (x as usize) * k;
        k = if k == 11 { 2 } else { k + 1 };
    }
    let rem = sum % 11;
    let dv = if rem > 1 { (11 - rem) as u8 } else { 0 };
    d[d.len() - 1] == dv
}

/// RIF da Venezuela (SENIAT): [VEJPGC]-?8d-?1d com DV oficial mod-11.
#[inline(never)]
pub fn validar_rif_ve(s: &str) -> bool {
    let mut buf = [0u8; 10];
    let mut len = 0usize;
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() {
            if len == 10 {
                return false;
            }
            buf[len] = b.to_ascii_uppercase();
            len += 1;
        }
    }
    if len != 10 {
        return false;
    }
    let pref_val: usize = match buf[0] {
        b'V' => 1,
        b'E' => 2,
        b'J' | b'C' => 3,
        b'P' => 4,
        b'G' => 5,
        _ => return false,
    };
    let mut digs = [0u8; 9];
    for i in 0..9 {
        if !buf[1 + i].is_ascii_digit() {
            return false;
        }
        digs[i] = buf[1 + i] - b'0';
    }
    let sum = pref_val * 4 + soma_pesos(&digs[..8], &[3, 2, 7, 6, 5, 4, 3, 2]);
    let rem = sum % 11;
    let dv = if rem <= 1 { 0 } else { (11 - rem) as u8 };
    digs[8] == dv
}

/// Cedula da Republica Dominicana (JCE): 11 digitos com algoritmo Luhn mod-10 oficial.
#[inline(never)]
pub fn validar_cedula_do(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 || d.iter().all(|&x| x == 0) {
        return false;
    }
    let mut sum = 0usize;
    for (idx, &x) in d[..10].iter().enumerate() {
        let prod = x * if idx % 2 == 0 { 1 } else { 2 };
        sum += ((prod / 10) + (prod % 10)) as usize;
    }
    d[10] == ((10 - (sum % 10)) % 10) as u8
}

/// RNC da Republica Dominicana (DGII): 9 digitos com mod-11 pesos [7,9,8,6,5,4,3,2].
#[inline(never)]
pub fn validar_rnc_do(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 9 || !matches!(d[0], 1 | 4 | 5) {
        return false;
    }
    let rem = soma_pesos(&d[..8], &[7, 9, 8, 6, 5, 4, 3, 2]) % 11;
    let dv = match rem {
        0 => 2,
        1 => 1,
        v => (11 - v) as u8,
    };
    d[8] == dv
}

/// DPI/CUI da Guatemala (RENAP): 13 digitos (8 numero + 1 DV mod-11 + 2 depto 01..=22 + 2 muni 01..=35).
#[inline(never)]
pub fn validar_dpi_gt(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 13 {
        return false;
    }
    let depto = d[9] * 10 + d[10];
    let muni = d[11] * 10 + d[12];
    if !(1..=22).contains(&depto) || !(1..=35).contains(&muni) {
        return false;
    }
    let dv = (soma_pesos(&d[..8], &[2, 3, 4, 5, 6, 7, 8, 9]) % 11) as u8;
    dv < 10 && d[8] == dv
}

/// DUI de El Salvador (RNPN): 9 digitos (8 + 1 DV mod-10, pesos 9..=2).
#[inline(never)]
pub fn validar_dui_sv(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 9 || d[..8].iter().all(|&x| x == 0) {
        return false;
    }
    let sum = soma_pesos(&d[..8], &[9, 8, 7, 6, 5, 4, 3, 2]);
    d[8] == ((10 - (sum % 10)) % 10) as u8
}

/// Cedula da Nicaragua: formato XXX-DDMMAA-XXXXL (14 alfanumericos, data DDMMAA valida + letra final).
#[inline(never)]
pub fn validar_cedula_ni(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 16 || b[3] != b'-' || b[10] != b'-' {
        return false;
    }
    if !b[0..3].iter().all(|c| c.is_ascii_digit())
        || !b[4..10].iter().all(|c| c.is_ascii_digit())
        || !b[11..15].iter().all(|c| c.is_ascii_digit())
        || !b[15].is_ascii_alphabetic()
    {
        return false;
    }
    let dd = (b[4] - b'0') * 10 + (b[5] - b'0');
    let mm = (b[6] - b'0') * 10 + (b[7] - b'0');
    (1..=31).contains(&dd) && (1..=12).contains(&mm)
}

/// Carne de Identidad de Cuba: 11 digitos AAMMDDXXXXX com data valida.
#[inline(never)]
pub fn validar_ci_cu(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 {
        return false;
    }
    let mm = d[2] * 10 + d[3];
    let dd = d[4] * 10 + d[5];
    (1..=12).contains(&mm) && (1..=31).contains(&dd)
}

/// Scanner alfanumerico es-LATAM: CURP_MX (18 chars), RFC_MX (12/13 chars) e RUT_CL com 'K'.
#[inline(never)]
fn scan_es_latam_alfanum(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i) || is_alnum_before(bytes, i) {
            i += 1;
            continue;
        }
        // CURP_MX: 18 chars exatos (sem separadores)
        if i + 18 <= n && texto.is_char_boundary(i + 18) && !is_alnum_after(bytes, i + 18) {
            let cand = &texto[i..i + 18];
            if cand.bytes().all(|b| b.is_ascii_alphanumeric())
                && validar_curp_mx(&cand.to_ascii_uppercase())
            {
                let d_curp = distancia_contexto(texto, i, i + 18, 40, 15, &["curp", "renapo"]);
                out.push(SpanDet {
                    rotulo: "CURP_MX",
                    inicio_byte: i,
                    fim_byte: i + 18,
                    validado: true,
                    ctx_dist: d_curp,
                    prioridade: 19,
                });
                i += 18;
                continue;
            }
        }
        // RIF_CI_VE: RIF venezuelano ([VEJPGC]-12345678-9, DV mod-11) e Cedula VE (V-12.345.678 / E-12.345.678)
        if matches!(
            bytes[i].to_ascii_uppercase(),
            b'V' | b'E' | b'J' | b'P' | b'G' | b'C'
        ) && i + 2 < n
            && (bytes[i + 1] == b'-' || bytes[i + 1].is_ascii_digit())
        {
            let mut j = i + 1;
            let max_j = (i + 15).min(n);
            while j < max_j && (bytes[j].is_ascii_digit() || bytes[j] == b'-' || bytes[j] == b'.') {
                j += 1;
            }
            if j > i + 6 && texto.is_char_boundary(j) && !is_alnum_after(bytes, j) {
                let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                let tem_hifen = cand.as_bytes().get(1) == Some(&b'-');
                let nd_ve = cand.bytes().filter(|b| b.is_ascii_digit()).count();
                if nd_ve == 9 && !cand.contains('.') && validar_rif_ve(cand) {
                    let d_rif = distancia_contexto(
                        texto,
                        i,
                        fim,
                        45,
                        20,
                        &["rif", "seniat", "venezuela", "fiscal", "contribuyente"],
                    );
                    let fmt_canonico = tem_hifen && cand.len() == 12 && cand.as_bytes()[10] == b'-';
                    if fmt_canonico || d_rif < SEM_CTX {
                        out.push(SpanDet {
                            rotulo: "RIF_CI_VE",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_rif,
                            prioridade: 21,
                        });
                        i = fim;
                        continue;
                    }
                } else if matches!(bytes[i].to_ascii_uppercase(), b'V' | b'E')
                    && tem_hifen
                    && (6..=9).contains(&nd_ve)
                {
                    let d_ci_ve = distancia_contexto(
                        texto,
                        i,
                        fim,
                        45,
                        20,
                        &["cedula", "c.i", "ci", "venezuela", "caracas", "identidad"],
                    );
                    if cand.contains('.') || d_ci_ve < SEM_CTX {
                        out.push(SpanDet {
                            rotulo: "RIF_CI_VE",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: false,
                            ctx_dist: d_ci_ve,
                            prioridade: 26,
                        });
                        i = fim;
                        continue;
                    }
                }
            }
        }
        // Cedula da Nicaragua (XXX-DDMMAA-XXXXL, 16 chars exatos)
        if bytes[i].is_ascii_digit()
            && i + 16 <= n
            && texto.is_char_boundary(i + 16)
            && !is_alnum_after(bytes, i + 16)
        {
            let cand = &texto[i..i + 16];
            if validar_cedula_ni(cand) {
                let d_ni = distancia_contexto(
                    texto,
                    i,
                    i + 16,
                    45,
                    20,
                    &["cedula", "nicaragua", "managua", "identidad"],
                );
                out.push(SpanDet {
                    rotulo: "DOC_LATAM_CA",
                    inicio_byte: i,
                    fim_byte: i + 16,
                    validado: true,
                    ctx_dist: d_ni,
                    prioridade: 27,
                });
                i += 16;
                continue;
            }
        }
        // Cedula do Panama com prefixo alfabetico (PE-/E-/N-/AV-/PI-) com contexto explicito
        if matches!(bytes[i].to_ascii_uppercase(), b'P' | b'E' | b'N' | b'A') {
            let pref_len = if i + 3 <= n
                && (bytes[i..i + 3].eq_ignore_ascii_case(b"PE-")
                    || bytes[i..i + 3].eq_ignore_ascii_case(b"AV-")
                    || bytes[i..i + 3].eq_ignore_ascii_case(b"PI-"))
            {
                3
            } else if i + 2 <= n
                && (bytes[i..i + 2].eq_ignore_ascii_case(b"E-")
                    || bytes[i..i + 2].eq_ignore_ascii_case(b"N-"))
            {
                2
            } else {
                0
            };
            if pref_len > 0 {
                let mut j = i + pref_len;
                let max_j = (i + 15).min(n);
                while j < max_j && (bytes[j].is_ascii_digit() || bytes[j] == b'-') {
                    j += 1;
                }
                if j > i + pref_len + 3 && texto.is_char_boundary(j) && !is_alnum_after(bytes, j) {
                    let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                    if let Some((p1, p2)) = cand[pref_len..].split_once('-') {
                        if !p2.contains('-')
                            && (1..=4).contains(&p1.len())
                            && (1..=6).contains(&p2.len())
                            && p1.bytes().all(|b| b.is_ascii_digit())
                            && p2.bytes().all(|b| b.is_ascii_digit())
                        {
                            let d_pa = distancia_contexto(
                                texto,
                                i,
                                fim,
                                45,
                                20,
                                &["cedula", "panama", "cip", "tribunal electoral"],
                            );
                            if d_pa < SEM_CTX {
                                out.push(SpanDet {
                                    rotulo: "DOC_LATAM_CA",
                                    inicio_byte: i,
                                    fim_byte: fim,
                                    validado: false,
                                    ctx_dist: d_pa,
                                    prioridade: 27,
                                });
                                i = fim;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // CI da Bolivia com extensao departamental explicita (ex: 1234567 LP / 1234567-SC)
        if bytes[i].is_ascii_digit() {
            let mut j = i;
            let max_j = (i + 10).min(n);
            while j < max_j && bytes[j].is_ascii_digit() {
                j += 1;
            }
            let nd_bo = j - i;
            if (6..=8).contains(&nd_bo)
                && j + 3 <= n
                && (bytes[j] == b' ' || bytes[j] == b'-')
                && !is_alnum_after(bytes, j + 3)
            {
                let ext = &bytes[j + 1..j + 3];
                if matches!(
                    ext,
                    b"LP" | b"SC" | b"CB" | b"OR" | b"PT" | b"TJ" | b"CH" | b"BE" | b"PD"
                ) {
                    let fim = j + 3;
                    let d_bo = distancia_contexto(
                        texto,
                        i,
                        fim,
                        45,
                        20,
                        &["ci", "c.i", "carnet", "cedula", "bolivia", "segip"],
                    );
                    if d_bo < SEM_CTX {
                        out.push(SpanDet {
                            rotulo: "NIT_CI_BO",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: false,
                            ctx_dist: d_bo,
                            prioridade: 22,
                        });
                        i = fim;
                        continue;
                    }
                }
            }
        }
        // RFC_MX: 12-13 chars (com ou sem hifens)
        if bytes[i].is_ascii_alphabetic() {
            let mut j = i;
            let max_j = (i + 16).min(n);
            while j < max_j && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-') {
                j += 1;
            }
            if j > i && texto.is_char_boundary(j) && !is_alnum_after(bytes, j) {
                let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                let tem_hifen = cand.contains('-');
                let len_c = cand.bytes().filter(|&b| b != b'-').count();
                if (len_c == 12 || len_c == 13) && validar_rfc_mx(cand) {
                    let d_rfc = distancia_contexto(
                        texto,
                        i,
                        fim,
                        40,
                        15,
                        &["rfc", "contribuyente", "sat", "fiscal"],
                    );
                    if tem_hifen
                        || d_rfc < SEM_CTX
                        || cand.eq_ignore_ascii_case("XAXX010101000")
                        || cand.eq_ignore_ascii_case("XEXX010101000")
                    {
                        out.push(SpanDet {
                            rotulo: "RFC_MX",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_rfc,
                            prioridade: 20,
                        });
                        i = fim;
                        continue;
                    }
                }
            }
        }
        // RUT_CL terminado em -K ou -k (os numericos sao cobertos em scan_blocos_numericos)
        if bytes[i].is_ascii_digit() {
            let mut j = i;
            let max_j = (i + 13).min(n);
            while j < max_j && (bytes[j].is_ascii_digit() || bytes[j] == b'.' || bytes[j] == b'-') {
                j += 1;
            }
            if j < n
                && bytes[j].eq_ignore_ascii_case(&b'k')
                && !is_alnum_after(bytes, j + 1)
                && j > i
                && bytes[j - 1] == b'-'
            {
                let fim = j + 1;
                let cand = &texto[i..fim];
                if validar_rut_cl(cand) {
                    let d_rut = distancia_contexto(
                        texto,
                        i,
                        fim,
                        40,
                        15,
                        &["rut", "run", "rol unico", "chile"],
                    );
                    out.push(SpanDet {
                        rotulo: "RUT_CL",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_rut,
                        prioridade: 22,
                    });
                    i = fim;
                    continue;
                }
            }
        }
        i += 1;
    }
}

pub fn validar_cpf(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let s1: usize = d[..9]
        .iter()
        .enumerate()
        .map(|(i, &x)| x as usize * (10 - i))
        .sum();
    let r1 = (s1 * 10) % 11;
    let dv1 = if r1 == 10 { 0 } else { r1 } as u8;
    if d[9] != dv1 {
        return false;
    }
    let s2: usize = d[..10]
        .iter()
        .enumerate()
        .map(|(i, &x)| x as usize * (11 - i))
        .sum();
    let r2 = (s2 * 10) % 11;
    let dv2 = if r2 == 10 { 0 } else { r2 } as u8;
    d[10] == dv2
}

pub fn validar_cnpj(s: &str) -> bool {
    let chars: Vec<u8> = s
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .map(|b| b.to_ascii_uppercase())
        .collect();
    if chars.len() != 14 {
        return false;
    }
    if chars[..12].iter().all(|&c| c == chars[0]) {
        return false;
    }
    if !chars[12].is_ascii_digit() || !chars[13].is_ascii_digit() {
        return false;
    }
    let w1 = [5usize, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2];
    let s1: usize = chars[..12]
        .iter()
        .zip(w1.iter())
        .map(|(&c, &w)| (c as usize - 48) * w)
        .sum();
    let r1 = s1 % 11;
    let d1 = if r1 < 2 { 0 } else { 11 - r1 } as u8;
    if chars[12] - b'0' != d1 {
        return false;
    }
    let w2 = [6usize, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2];
    let s2: usize = chars[..13]
        .iter()
        .zip(w2.iter())
        .map(|(&c, &w)| (c as usize - 48) * w)
        .sum();
    let r2 = s2 % 11;
    let d2 = if r2 < 2 { 0 } else { 11 - r2 } as u8;
    chars[13] - b'0' == d2
}

pub fn validar_cnh(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let s1: usize = d[..9]
        .iter()
        .enumerate()
        .map(|(i, &x)| x as usize * (9 - i))
        .sum();
    let mut dv1 = s1 % 11;
    let mut dsc = 0isize;
    if dv1 >= 10 {
        dv1 = 0;
        dsc = 2;
    }
    let s2: usize = d[..9]
        .iter()
        .enumerate()
        .map(|(i, &x)| x as usize * (i + 1))
        .sum();
    let mut dv2 = (s2 % 11) as isize - dsc;
    if dv2 < 0 {
        dv2 += 11;
    }
    if dv2 >= 10 {
        dv2 = 0;
    }
    d[9] == dv1 as u8 && d[10] == dv2 as u8
}

pub fn validar_pis_nis(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 11 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let pesos = [3usize, 2, 9, 8, 7, 6, 5, 4, 3, 2];
    let soma: usize = d[..10]
        .iter()
        .zip(pesos.iter())
        .map(|(&x, &w)| x as usize * w)
        .sum();
    let resto = 11 - (soma % 11);
    let dv = if resto >= 10 { 0 } else { resto } as u8;
    d[10] == dv
}

pub fn validar_cns_sus(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 15 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    match d[0] {
        1 | 2 => {
            let soma: usize = d[..11]
                .iter()
                .enumerate()
                .map(|(i, &x)| x as usize * (15 - i))
                .sum();
            let resto = soma % 11;
            let mut dv = 11 - resto;
            if dv == 11 {
                dv = 0;
            }
            if dv == 10 {
                let soma2 = soma + 2;
                let dv2 = 11 - (soma2 % 11);
                let dv2 = if dv2 == 11 { 0 } else { dv2 } as u8;
                d[11] == 0 && d[12] == 0 && d[13] == 1 && d[14] == dv2
            } else {
                d[11] == 0 && d[12] == 0 && d[13] == 0 && d[14] == dv as u8
            }
        }
        7 | 8 | 9 => {
            let soma: usize = d
                .iter()
                .enumerate()
                .map(|(i, &x)| x as usize * (15 - i))
                .sum();
            soma % 11 == 0
        }
        _ => false,
    }
}

pub fn validar_titulo_eleitor(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 12 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let uf = d[8] * 10 + d[9];
    if !(1..=28).contains(&uf) {
        return false;
    }
    let r1: usize = d[..8]
        .iter()
        .enumerate()
        .map(|(i, &x)| x as usize * (2 + i))
        .sum::<usize>()
        % 11;
    let mut dv1 = if r1 == 10 { 0 } else { r1 } as u8;
    if r1 == 0 && (uf == 1 || uf == 2) {
        dv1 = 1;
    }
    if d[10] != dv1 {
        return false;
    }
    let r2: usize = (d[8] as usize * 7 + d[9] as usize * 8 + dv1 as usize * 9) % 11;
    let mut dv2 = if r2 == 10 { 0 } else { r2 } as u8;
    if r2 == 0 && (uf == 1 || uf == 2) {
        dv2 = 1;
    }
    d[11] == dv2
}

pub fn validar_cnj_20(s: &str) -> bool {
    let d = so_digitos(s);
    if d.len() != 20 {
        return false;
    }
    // NNNNNNN DD AAAA J TR OOOO -> rearranja NNNNNNN AAAA J TR OOOO DD, mod 97 == 1
    let mut rem: u32 = 0;
    for &idx in &[
        0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 7, 8,
    ] {
        rem = (rem * 10 + d[idx] as u32) % 97;
    }
    rem == 1
}

pub fn validar_luhn_cartao(s: &str) -> bool {
    let d = so_digitos(s);
    if !(13..=19).contains(&d.len()) || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    // Prefixos IIN/BIN principais (Visa 4, Master 51-55/2221-2720, Amex 34/37, Discover/Elo/Hiper 6/36/38)
    let first = d[0];
    let p2 = d[0] * 10 + d[1];
    let iin_ok = first == 4
        || (51..=55).contains(&p2)
        || (22..=27).contains(&p2)
        || p2 == 34
        || p2 == 37
        || p2 == 36
        || p2 == 38
        || first == 6;
    if !iin_ok {
        return false;
    }
    let mut soma = 0usize;
    for (idx, &dig) in d.iter().rev().enumerate() {
        let mut v = dig as usize;
        if idx % 2 == 1 {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        soma += v;
    }
    soma % 10 == 0
}

fn tamanho_iban_pais(pais: &str) -> Option<usize> {
    match pais {
        "BR" => Some(29),
        "ES" => Some(24),
        "PT" => Some(25),
        "FR" => Some(27),
        "DE" => Some(22),
        "GB" => Some(22),
        "IT" => Some(27),
        "NL" => Some(18),
        "CH" => Some(21),
        "CR" => Some(22),
        "DO" => Some(28),
        "GT" => Some(28),
        "SV" => Some(28),
        _ => None,
    }
}

pub fn validar_iban(s: &str) -> bool {
    let clean: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if clean.len() < 15 || clean.len() > 34 {
        return false;
    }
    let b = clean.as_bytes();
    if !b[0].is_ascii_uppercase()
        || !b[1].is_ascii_uppercase()
        || !b[2].is_ascii_digit()
        || !b[3].is_ascii_digit()
    {
        return false;
    }
    if let Some(esp) = tamanho_iban_pais(&clean[..2]) {
        if clean.len() != esp {
            return false;
        }
    } else {
        return false;
    }
    // rearranja clean[4..] + clean[..4] e calcula mod 97 == 1
    let mut rem: u32 = 0;
    for ch in clean[4..].bytes().chain(clean[..4].bytes()) {
        if ch.is_ascii_digit() {
            rem = (rem * 10 + (ch - b'0') as u32) % 97;
        } else {
            let val = (ch - b'A' + 10) as u32;
            rem = (rem * 100 + val) % 97;
        }
    }
    rem == 1
}

pub fn validar_ipv4(s: &str) -> bool {
    let partes: Vec<&str> = s.split('.').collect();
    if partes.len() != 4 {
        return false;
    }
    for p in partes {
        if p.is_empty() || p.len() > 3 || (p.len() > 1 && p.starts_with('0')) {
            return false;
        }
        if !p.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if p.parse::<u16>().map(|v| v > 255).unwrap_or(true) {
            return false;
        }
    }
    true
}

pub fn validar_ipv6(s: &str) -> bool {
    if !s.contains(':') || s.len() < 4 || s.len() > 39 {
        return false;
    }
    let colons = s.bytes().filter(|&b| b == b':').count();
    if colons < 2 || colons > 7 {
        return false;
    }
    if s.contains(":::") {
        return false;
    }
    let double_colons = s.matches("::").count();
    if double_colons > 1 {
        return false;
    }
    let groups: Vec<&str> = s.split(':').collect();
    if double_colons == 0 && groups.len() != 8 {
        return false;
    }
    if double_colons == 1 && groups.len() > 8 {
        return false;
    }
    let mut hex_groups = 0usize;
    for g in &groups {
        if g.is_empty() {
            continue;
        }
        if g.len() > 4 || !g.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }
        hex_groups += 1;
    }
    hex_groups >= 2
}

fn is_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (i, &c) in b.iter().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) {
            if c != b'-' {
                return false;
            }
        } else if !c.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

// ===========================================================================
// Scanners por categoria (lineares, sem regex)
// ===========================================================================

fn scan_segredos(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i) || is_alnum_before(bytes, i) {
            i += 1;
            continue;
        }
        let rest = &texto[i..];
        let matched_len = if rest.starts_with("sk-proj-")
            || rest.starts_with("sk-live-")
            || rest.starts_with("sk-test-")
        {
            let mut j = i + 8;
            while j < n
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
            {
                j += 1;
            }
            if j - i >= 24 {
                Some(j - i)
            } else {
                None
            }
        } else if rest.starts_with("ghp_")
            || rest.starts_with("gho_")
            || rest.starts_with("ghs_")
            || rest.starts_with("github_pat_")
        {
            let mut j = i;
            while j < n && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j - i >= 30 {
                Some(j - i)
            } else {
                None
            }
        } else if rest.starts_with("AKIA")
            && i + 20 <= n
            && bytes[i + 4..i + 20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && !is_alnum_after(bytes, i + 20)
        {
            Some(20)
        } else if rest.starts_with("eyJ") {
            let mut j = i;
            while j < n
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_' | b'.'))
            {
                j += 1;
            }
            let (cand, fim_trim) = trim_pontuacao_final(&texto[i..j], j, false);
            let parts: Vec<&str> = cand.split('.').collect();
            if parts.len() == 3
                && parts[0].len() >= 10
                && parts[1].len() >= 10
                && parts[2].len() >= 10
            {
                Some(fim_trim - i)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(len) = matched_len {
            let (_, fim) = trim_pontuacao_final(&texto[i..i + len], i + len, false);
            if fim > i {
                out.push(SpanDet {
                    rotulo: "SEGREDO_TOKEN",
                    inicio_byte: i,
                    fim_byte: fim,
                    validado: true,
                    ctx_dist: SEM_CTX,
                    prioridade: 1,
                });
                i = fim;
                continue;
            }
        }
        i += 1;
    }
}

fn scan_emails(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    for pos in 0..n {
        if bytes[pos] != b'@' {
            continue;
        }
        let mut a = pos;
        while a > 0
            && (bytes[a - 1].is_ascii_alphanumeric()
                || matches!(bytes[a - 1], b'.' | b'_' | b'-' | b'+'))
        {
            a -= 1;
        }
        let mut b = pos + 1;
        while b < n && (bytes[b].is_ascii_alphanumeric() || matches!(bytes[b], b'.' | b'-')) {
            b += 1;
        }
        if a == pos || b <= pos + 3 {
            continue;
        }
        let (cand, fim) = trim_pontuacao_final(&texto[a..b], b, false);
        let Some(at) = cand.find('@') else { continue };
        let local = &cand[..at];
        let dom = &cand[at + 1..];
        if local.is_empty()
            || local.starts_with('.')
            || local.ends_with('.')
            || local.contains("..")
        {
            continue;
        }
        if !dom.contains('.') || dom.starts_with('.') || dom.ends_with('.') || dom.contains("..") {
            continue;
        }
        let tld = dom.rsplit('.').next().unwrap_or("");
        if tld.len() < 2 || !tld.bytes().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        out.push(SpanDet {
            rotulo: "EMAIL",
            inicio_byte: a,
            fim_byte: fim,
            validado: true,
            ctx_dist: SEM_CTX,
            prioridade: 2,
        });
    }
}

fn scan_urls(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i)
            || is_alnum_before(bytes, i)
            || (i > 0 && bytes[i - 1] == b'@')
        {
            i += 1;
            continue;
        }
        let rest = &texto[i..];
        let low_prefix = rest.len() >= 4 && {
            let p = &rest.as_bytes()[..rest.len().min(8)];
            p.starts_with(b"http://")
                || p.starts_with(b"https://")
                || p.starts_with(b"HTTP://")
                || p.starts_with(b"HTTPS://")
                || p.starts_with(b"www.")
                || p.starts_with(b"WWW.")
        };

        if low_prefix {
            let mut j = i;
            while j < n
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b'<' | b'>' | b'"' | b'\'')
            {
                j += 1;
            }
            while j > i && !texto.is_char_boundary(j) {
                j -= 1;
            }
            let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, true);
            if cand.contains('.') && cand.len() >= 8 {
                out.push(SpanDet {
                    rotulo: "URL",
                    inicio_byte: i,
                    fim_byte: fim,
                    validado: true,
                    ctx_dist: SEM_CTX,
                    prioridade: 3,
                });
                i = fim;
                continue;
            }
        } else if bytes[i].is_ascii_alphabetic() {
            // dominio nu com TLD conhecido (ex.: meusite.com.br/contato), fora de email
            let mut j = i;
            while j < n
                && (bytes[j].is_ascii_alphanumeric()
                    || matches!(
                        bytes[j],
                        b'.' | b'-' | b'/' | b'_' | b'?' | b'=' | b'&' | b'#' | b'%'
                    ))
            {
                j += 1;
            }
            if i > 0 && bytes[i - 1] == b'@' {
                i = j;
                continue;
            }
            if j < n && bytes[j] == b'@' {
                i = j + 1;
                continue;
            }
            let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, true);
            if cand.contains('.') && !cand.starts_with('.') && !cand.contains("..") {
                let host = cand.split('/').next().unwrap_or("");
                let host_low = host.to_ascii_lowercase();
                let ext = host_low.rsplit('.').next().unwrap_or("");
                if !EXTENSOES_ARQUIVO.contains(&ext)
                    && !TLDS_CONHECIDOS.contains(&host_low.as_str())
                    && host_low.contains('.')
                {
                    let tld_ok = TLDS_CONHECIDOS
                        .iter()
                        .any(|t| host_low.ends_with(&format!(".{t}")));
                    if tld_ok && host_low.len() >= 5 {
                        out.push(SpanDet {
                            rotulo: "URL",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: SEM_CTX,
                            prioridade: 3,
                        });
                        i = fim;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
}

fn scan_ibans(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i + 15 <= n {
        if !is_alnum_before(bytes, i)
            && bytes[i].is_ascii_uppercase()
            && bytes[i + 1].is_ascii_uppercase()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            if tamanho_iban_pais(&texto[i..i + 2]).is_some() {
                let mut j = i + 4;
                while j < n
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b' ')
                    && (j - i) <= 42
                {
                    j += 1;
                }
                let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                if !is_alnum_after(bytes, fim) && validar_iban(cand) {
                    out.push(SpanDet {
                        rotulo: "IBAN",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: SEM_CTX,
                        prioridade: 4,
                    });
                    i = fim;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn scan_oab(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i + 7 <= n {
        if !is_alnum_before(bytes, i)
            && bytes[i].eq_ignore_ascii_case(&b'o')
            && bytes[i + 1].eq_ignore_ascii_case(&b'a')
            && bytes[i + 2].eq_ignore_ascii_case(&b'b')
            && matches!(bytes[i + 3], b'/' | b'-' | b' ')
        {
            let mut j = i + 4;
            while j < n && bytes[j] == b' ' {
                j += 1;
            }
            if j + 2 <= n && bytes[j].is_ascii_alphabetic() && bytes[j + 1].is_ascii_alphabetic() {
                let uf = texto[j..j + 2].to_ascii_uppercase();
                if is_uf_valida(&uf) {
                    j += 2;
                    while j < n && matches!(bytes[j], b' ' | b'-' | b'/' | b':') {
                        j += 1;
                    }
                    let num_start = j;
                    let mut n_digs = 0usize;
                    while j < n && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
                        if bytes[j].is_ascii_digit() {
                            n_digs += 1;
                        }
                        j += 1;
                    }
                    if (1..=7).contains(&n_digs) && j > num_start {
                        // sufixo opcional -A/-B/-E/-N/-P
                        if j + 2 <= n
                            && bytes[j] == b'-'
                            && matches!(
                                bytes[j + 1].to_ascii_uppercase(),
                                b'A' | b'B' | b'E' | b'N' | b'P'
                            )
                            && !is_alnum_after(bytes, j + 2)
                        {
                            j += 2;
                        }
                        let (_, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                        if !is_alnum_after(bytes, fim) {
                            out.push(SpanDet {
                                rotulo: "OAB",
                                inicio_byte: i,
                                fim_byte: fim,
                                validado: true,
                                ctx_dist: 0,
                                prioridade: 14,
                            });
                            i = fim;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
}

fn scan_pix_e_placas(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i) || is_alnum_before(bytes, i) {
            i += 1;
            continue;
        }
        // PIX EVP (UUID 36 chars com contexto pix/chave)
        if i + 36 <= n
            && texto.is_char_boundary(i + 36)
            && !is_alnum_after(bytes, i + 36)
            && is_uuid(&texto[i..i + 36])
        {
            let ctx = janela_contexto(texto, i, i + 36, 40, 20);
            let d_pix =
                distancia_contexto(texto, i, i + 36, 40, 20, &["pix", "chave pix", "chave"]);
            if d_pix < SEM_CTX
                && !contem_palavra_ou_prefixo(&ctx, &["request", "trace", "correlation", "session"])
            {
                out.push(SpanDet {
                    rotulo: "PIX",
                    inicio_byte: i,
                    fim_byte: i + 36,
                    validado: true,
                    ctx_dist: d_pix,
                    prioridade: 15,
                });
                i += 36;
                continue;
            }
        }
        // PLACA_BR Mercosul AAA0A00 (7) ou antiga AAA-0000 (8) com contexto veicular
        let mut placa_len = None;
        if i + 7 <= n && !is_alnum_after(bytes, i + 7) {
            let b = &bytes[i..i + 7];
            if b[0].is_ascii_uppercase()
                && b[1].is_ascii_uppercase()
                && b[2].is_ascii_uppercase()
                && b[3].is_ascii_digit()
                && b[4].is_ascii_uppercase()
                && b[5].is_ascii_digit()
                && b[6].is_ascii_digit()
            {
                placa_len = Some(7);
            }
        }
        if placa_len.is_none() && i + 8 <= n && !is_alnum_after(bytes, i + 8) {
            let b = &bytes[i..i + 8];
            if b[0].is_ascii_uppercase()
                && b[1].is_ascii_uppercase()
                && b[2].is_ascii_uppercase()
                && b[3] == b'-'
                && b[4].is_ascii_digit()
                && b[5].is_ascii_digit()
                && b[6].is_ascii_digit()
                && b[7].is_ascii_digit()
            {
                placa_len = Some(8);
            }
        }
        if let Some(plen) = placa_len {
            let d_pl = distancia_contexto(
                texto,
                i,
                i + plen,
                45,
                30,
                &[
                    "placa",
                    "veiculo",
                    "carro",
                    "moto",
                    "automovel",
                    "portaria",
                    "renavam",
                    "chassi",
                ],
            );
            if d_pl < SEM_CTX {
                out.push(SpanDet {
                    rotulo: "PLACA_BR",
                    inicio_byte: i,
                    fim_byte: i + plen,
                    validado: true,
                    ctx_dist: d_pl,
                    prioridade: 16,
                });
                i += plen;
                continue;
            }
        }
        i += 1;
    }
}

fn scan_cnpj_alfanum(texto: &str, out: &mut Vec<SpanDet>) {
    // CNPJ formatado XX.XXX.XXX/XXXX-XX (18 chars, numerico ou alfanumerico 2026)
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i + 14 <= n {
        if !texto.is_char_boundary(i) {
            i += 1;
            continue;
        }
        if i + 18 <= n
            && texto.is_char_boundary(i + 18)
            && !is_alnum_before(bytes, i)
            && !is_alnum_after(bytes, i + 18)
        {
            let b = &bytes[i..i + 18];
            if b[2] == b'.' && b[6] == b'.' && b[10] == b'/' && b[15] == b'-' {
                let cand = &texto[i..i + 18];
                if validar_cnpj(cand) {
                    let d_cnpj = distancia_contexto(
                        texto,
                        i,
                        i + 18,
                        35,
                        15,
                        &["cnpj", "empresa", "razao social", "ltda", "s.a"],
                    );
                    out.push(SpanDet {
                        rotulo: "CNPJ",
                        inicio_byte: i,
                        fim_byte: i + 18,
                        validado: true,
                        ctx_dist: d_cnpj,
                        prioridade: 8,
                    });
                    i += 18;
                    continue;
                }
            }
        }
        // CNPJ alfanumerico sem mascara (14 chars, exige contexto CNPJ)
        if i + 14 <= n
            && texto.is_char_boundary(i + 14)
            && !is_alnum_before(bytes, i)
            && !is_alnum_after(bytes, i + 14)
        {
            let cand = &texto[i..i + 14];
            if cand.bytes().all(|c| c.is_ascii_alphanumeric()) && validar_cnpj(cand) {
                let d_cnpj = distancia_contexto(texto, i, i + 14, 35, 15, &["cnpj"]);
                if d_cnpj < SEM_CTX {
                    out.push(SpanDet {
                        rotulo: "CNPJ",
                        inicio_byte: i,
                        fim_byte: i + 14,
                        validado: true,
                        ctx_dist: d_cnpj,
                        prioridade: 8,
                    });
                    i += 14;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn scan_ips(texto: &str, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i) || is_alnum_before(bytes, i) {
            i += 1;
            continue;
        }
        // IPv4 (apara ponto final de frase antes de contar os 3 pontos)
        if bytes[i].is_ascii_digit() {
            let mut j = i;
            while j < n && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
                j += 1;
            }
            let (cand, fim_ip) = trim_pontuacao_final(&texto[i..j], j, false);
            let dots = cand.bytes().filter(|&b| b == b'.').count();
            if dots == 3 && !is_alnum_after(bytes, fim_ip) {
                // rejeita moeda (R$5.000.000.000), versao (v2.1.0.4) e clausula/artigo
                let antes = janela_antes(texto, i, 24);
                let moeda = antes.ends_with("r$")
                    || antes.ends_with("r$ ")
                    || (fim_ip < n && bytes[fim_ip] == b',');
                let versao_ou_art = antes.ends_with('v')
                    || contem_palavra_ou_prefixo(
                        &antes,
                        &[
                            "versao", "version", "art", "artigo", "clausula", "item", "secao",
                            "seccao",
                        ],
                    );
                if !moeda && !versao_ou_art && validar_ipv4(cand) {
                    let d_ip = distancia_contexto(
                        texto,
                        i,
                        fim_ip,
                        30,
                        10,
                        &["ip", "servidor", "host", "acesso"],
                    );
                    out.push(SpanDet {
                        rotulo: "IP",
                        inicio_byte: i,
                        fim_byte: fim_ip,
                        validado: true,
                        ctx_dist: d_ip,
                        prioridade: 17,
                    });
                    i = fim_ip;
                    continue;
                }
            }
        }
        // IPv6
        if bytes[i].is_ascii_hexdigit() || (bytes[i] == b':' && i + 1 < n && bytes[i + 1] == b':') {
            let mut j = i;
            let mut colons = 0usize;
            while j < n && (bytes[j].is_ascii_hexdigit() || bytes[j] == b':') {
                if bytes[j] == b':' {
                    colons += 1;
                }
                j += 1;
            }
            if colons >= 2 && !is_alnum_after(bytes, j) {
                let (cand, fim) = trim_pontuacao_final(&texto[i..j], j, false);
                if validar_ipv6(cand) {
                    out.push(SpanDet {
                        rotulo: "IP",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: SEM_CTX,
                        prioridade: 17,
                    });
                    i = fim;
                    continue;
                }
            }
        }
        i += 1;
    }
}

/// Scanner de blocos numericos com separadores leves (`.-/ ()+`), cobrindo:
/// CNJ_20, CARTAO, CNS_SUS, CPF, PIS_NIS, CNH, TITULO_ELEITOR, TELEFONE_BR, CEP.
fn scan_blocos_numericos(texto: &str, regions: u32, perfil: Perfil, out: &mut Vec<SpanDet>) {
    let bytes = texto.as_bytes();
    let n = bytes.len();

    // Coleta blocos iniciados em digito, '(' ou '+'
    let mut i = 0usize;
    while i < n {
        if !texto.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let start_ok = bytes[i].is_ascii_digit()
            || (bytes[i] == b'+' && i + 1 < n && bytes[i + 1].is_ascii_digit())
            || (bytes[i] == b'('
                && i + 3 < n
                && bytes[i + 1].is_ascii_digit()
                && bytes[i + 2].is_ascii_digit()
                && bytes[i + 3] == b')');
        if !start_ok || is_alnum_before(bytes, i) {
            i += 1;
            continue;
        }
        // Nao arranca digitos do meio de um UUID ou codigo hifenizado alfanumerico (ex.: 426614174000 apos a456-)
        if i >= 2 && bytes[i - 1] == b'-' && bytes[i - 2].is_ascii_alphanumeric() {
            // permite apenas se for telefone precedido de espaco-hifen ou rotulo-hifen? nao, a456- tem alnum colado!
            if i >= 3 && (bytes[i - 2].is_ascii_hexdigit() && bytes[i - 3].is_ascii_hexdigit()) {
                i += 1;
                continue;
            }
        }

        // Varre possiveis comprimentos de bloco numerico a partir de i (ate 32 bytes),
        // parando em fronteira limpa (sem digito/alnum colado depois)
        let max_j = (i + 32).min(n);
        let mut j = i;
        let mut candidatos_fim: Vec<usize> = Vec::new();
        let mut prev_space = false;
        while j < max_j {
            let c = bytes[j];
            if c.is_ascii_digit() {
                prev_space = false;
                j += 1;
                if !is_alnum_after(bytes, j) {
                    candidatos_fim.push(j);
                }
            } else if matches!(c, b'.' | b'-' | b'/' | b'(' | b')' | b'+') {
                prev_space = false;
                j += 1;
            } else if c == b' ' {
                if prev_space {
                    break;
                }
                prev_space = true;
                j += 1;
            } else {
                break;
            }
        }

        for &fim in &candidatos_fim {
            let cand = &texto[i..fim];
            if cand.ends_with(['.', '-', '/', '(', ' ', '+']) {
                continue;
            }
            if is_digit_before(bytes, i) || is_digit_after(bytes, fim) {
                continue;
            }
            // se houver letra colada imediatamente antes ou depois, descarta (evita rasgar codigos como BR123456789BR)
            if is_alnum_before(bytes, i) || is_alnum_after(bytes, fim) {
                continue;
            }

            let digs = so_digitos(cand);
            let nd = digs.len();
            let tem_sep = cand
                .bytes()
                .any(|b| matches!(b, b'.' | b'-' | b'/' | b'(' | b')' | b'+' | b' '));

            // --- GLOBAL: CARTAO (13..19 digitos, Luhn + IIN) ---
            if (regions & REGION_GLOBAL) != 0
                && (13..=19).contains(&nd)
                && !cand.contains('/')
                && !cand.starts_with('+')
                && !cand.starts_with('(')
            {
                let fmt_cartao = cand
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b == b' ' || b == b'-');
                let d_card = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &[
                        "cartao",
                        "credito",
                        "debito",
                        "card",
                        "visa",
                        "mastercard",
                        "pan",
                    ],
                );
                if fmt_cartao && (tem_sep || d_card < SEM_CTX) && validar_luhn_cartao(cand) {
                    out.push(SpanDet {
                        rotulo: "CARTAO",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_card,
                        prioridade: 5,
                    });
                }
            }

            // --- BLOCO es-LATAM (MX, AR, CL, CO, PE) ---
            if (regions & REGION_ES_LATAM) != 0 {
                let s_dig_latam: String = digs.iter().map(|d| (d + b'0') as char).collect();

                // CUIT_CUIL_AR (11 digitos, XX-XXXXXXXX-X ou contexto AFIP)
                if nd == 11
                    && !cand.contains('.')
                    && !cand.contains('/')
                    && !cand.contains('(')
                    && !cand.starts_with('+')
                {
                    let fmt_cuit = cand.len() == 13
                        && cand.as_bytes()[2] == b'-'
                        && cand.as_bytes()[11] == b'-';
                    let d_cuit = distancia_contexto(
                        texto,
                        i,
                        fim,
                        45,
                        20,
                        &["cuit", "cuil", "afip", "c.u.i.t", "c.u.i.l"],
                    );
                    if (fmt_cuit || d_cuit < SEM_CTX) && validar_cuit_cuil_ar(cand) {
                        out.push(SpanDet {
                            rotulo: "CUIT_CUIL_AR",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_cuit,
                            prioridade: 21,
                        });
                    }
                }

                // RUT_CL numerico (7-8 digitos + '-' + DV 0-9)
                if (8..=9).contains(&nd)
                    && !cand.contains('/')
                    && !cand.contains('(')
                    && !cand.starts_with('+')
                    && cand.contains('-')
                {
                    let b_c = cand.as_bytes();
                    let fmt_rut = b_c.len() >= 9
                        && b_c[b_c.len() - 2] == b'-'
                        && b_c[b_c.len() - 1].is_ascii_digit();
                    let d_rut = distancia_contexto(
                        texto,
                        i,
                        fim,
                        40,
                        15,
                        &["rut", "run", "rol unico", "chile"],
                    );
                    if fmt_rut && (cand.contains('.') || d_rut < SEM_CTX) && validar_rut_cl(cand) {
                        out.push(SpanDet {
                            rotulo: "RUT_CL",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_rut,
                            prioridade: 22,
                        });
                    }
                }

                // NIT_CC_CO (exige contexto explicito: NIT mod-11 DIAN ou C.C. 6-10 digitos)
                if (6..=10).contains(&nd)
                    && !cand.contains('/')
                    && !cand.contains('(')
                    && !cand.starts_with('+')
                {
                    let d_nit = distancia_contexto(texto, i, fim, 40, 15, &["nit", "dian"]);
                    let d_cc = distancia_contexto(
                        texto,
                        i,
                        fim,
                        40,
                        15,
                        &["c.c", "c.c.", "cc", "cedula", "ciudadania"],
                    );
                    if nd == 10 && d_nit < SEM_CTX && validar_nit_co(cand) {
                        out.push(SpanDet {
                            rotulo: "NIT_CC_CO",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_nit,
                            prioridade: 23,
                        });
                    } else if d_cc < SEM_CTX && (cand.contains('.') || !tem_sep) {
                        out.push(SpanDet {
                            rotulo: "NIT_CC_CO",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: false,
                            ctx_dist: d_cc,
                            prioridade: 23,
                        });
                    }
                }

                // RUC_DNI_PE (exige contexto explicito: RUC 11d mod-11 SUNAT ou DNI 8d)
                if (nd == 11 || nd == 8)
                    && !cand.contains('/')
                    && !cand.contains('(')
                    && !cand.starts_with('+')
                {
                    let d_ruc = distancia_contexto(texto, i, fim, 40, 15, &["ruc", "sunat"]);
                    let d_dni = distancia_contexto(
                        texto,
                        i,
                        fim,
                        40,
                        15,
                        &["dni", "reniec", "documento nacional"],
                    );
                    if nd == 11 && d_ruc < SEM_CTX && validar_ruc_pe(cand) {
                        out.push(SpanDet {
                            rotulo: "RUC_DNI_PE",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_ruc,
                            prioridade: 24,
                        });
                    } else if nd == 8 && d_dni < SEM_CTX {
                        // DNI peruano nao usa pontos (8 digitos corridos); DNI argentino usa pontos (XX.XXX.XXX -> DOC_ID neural)
                        let ctx_pe = distancia_contexto(
                            texto,
                            i,
                            fim,
                            60,
                            40,
                            &["peru", "reniec", "ruc", "lima", "arequipa"],
                        );
                        if !tem_sep || ctx_pe < SEM_CTX {
                            out.push(SpanDet {
                                rotulo: "RUC_DNI_PE",
                                inicio_byte: i,
                                fim_byte: fim,
                                validado: false,
                                ctx_dist: d_dni,
                                prioridade: 24,
                            });
                        }
                    }
                }

                // --- Validadores adicionais America Latina (UY, EC, PY, BO, CA/Caribe) ---
                if !cand.contains('/') && !cand.contains('(') && !cand.starts_with('+') {
                    scan_bloco_latam_extra(texto, i, fim, cand, nd, out);
                }

                // TELEFONE_LATAM (E.164 com '+' obrigatorio ou local 8-11d com contexto em espanhol)
                let institucional_es = s_dig_latam.starts_with("0800")
                    || s_dig_latam.starts_with("0300")
                    || s_dig_latam.starts_with("4004")
                    || s_dig_latam.starts_with("3003")
                    || s_dig_latam.starts_with("800");
                if !cand.contains('.') && !cand.contains('/') && !institucional_es {
                    let d_tel_es = distancia_contexto(
                        texto,
                        i,
                        fim,
                        45,
                        20,
                        &[
                            "telefono",
                            "tel",
                            "cel",
                            "celular",
                            "movil",
                            "whatsapp",
                            "fono",
                            "contacto",
                            "llamar",
                            "llama",
                            "escribe",
                            "escribeme",
                            "marca",
                        ],
                    );
                    let espacos = cand.bytes().filter(|&b| b == b' ').count();
                    if espacos <= 4 {
                        if cand.starts_with('+') && validar_telefone_latam_e164(&s_dig_latam) {
                            out.push(SpanDet {
                                rotulo: "TELEFONE_LATAM",
                                inicio_byte: i,
                                fim_byte: fim,
                                validado: true,
                                ctx_dist: d_tel_es,
                                prioridade: 25,
                            });
                        } else if !cand.starts_with('+')
                            && (8..=11).contains(&nd)
                            && d_tel_es < SEM_CTX
                            && (cand.contains('-') || cand.contains(' ') || cand.contains('('))
                        {
                            out.push(SpanDet {
                                rotulo: "TELEFONE_LATAM",
                                inicio_byte: i,
                                fim_byte: fim,
                                validado: false,
                                ctx_dist: d_tel_es,
                                prioridade: 25,
                            });
                        }
                    }
                }
            }

            if (regions & REGION_BR) == 0 {
                continue;
            }

            // --- CNJ_20 (20 digitos, formato NNNNNNN-DD.AAAA.J.TR.OOOO) ---
            if nd == 20
                && cand.len() == 25
                && cand.as_bytes()[7] == b'-'
                && cand.as_bytes()[10] == b'.'
                && validar_cnj_20(cand)
            {
                let d_cnj =
                    distancia_contexto(texto, i, fim, 45, 25, &["processo", "autos", "cnj"]);
                out.push(SpanDet {
                    rotulo: "CNJ_20",
                    inicio_byte: i,
                    fim_byte: fim,
                    validado: true,
                    ctx_dist: d_cnj,
                    prioridade: 6,
                });
            }

            // --- CNS_SUS (15 digitos) ---
            if nd == 15 && !cand.contains('/') && !cand.contains('.') && !cand.starts_with('+') {
                let d_cns = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &["cns", "sus", "cartao nacional", "saude", "paciente"],
                );
                if (tem_sep || d_cns < SEM_CTX) && validar_cns_sus(cand) {
                    out.push(SpanDet {
                        rotulo: "CNS_SUS",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_cns,
                        prioridade: 7,
                    });
                }
            }

            // --- CPF (11 digitos) ---
            if nd == 11 && !cand.contains('/') && !cand.contains('(') && !cand.starts_with('+') {
                let fmt_cpf = cand.len() == 14
                    && cand.as_bytes()[3] == b'.'
                    && cand.as_bytes()[7] == b'.'
                    && cand.as_bytes()[11] == b'-';
                let valido = validar_cpf(cand);
                let d_cpf = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &["cpf", "documento", "titular", "inscrito"],
                );
                if valido && (fmt_cpf || !tem_sep || d_cpf < SEM_CTX) {
                    out.push(SpanDet {
                        rotulo: "CPF",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_cpf,
                        prioridade: 9,
                    });
                } else if perfil == Perfil::Strict && fmt_cpf && !digs.iter().all(|&x| x == digs[0])
                {
                    out.push(SpanDet {
                        rotulo: "CPF",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: false,
                        ctx_dist: d_cpf,
                        prioridade: 9,
                    });
                }
            }

            // --- PIS_NIS (11 digitos) ---
            if nd == 11 && !cand.contains('/') && !cand.contains('(') && !cand.starts_with('+') {
                let fmt_pis = cand.len() == 14
                    && cand.as_bytes()[3] == b'.'
                    && cand.as_bytes()[9] == b'.'
                    && cand.as_bytes()[12] == b'-';
                let d_pis =
                    distancia_contexto(texto, i, fim, 45, 25, &["pis", "pasep", "nis", "nit"]);
                if (fmt_pis || d_pis < SEM_CTX) && validar_pis_nis(cand) {
                    out.push(SpanDet {
                        rotulo: "PIS_NIS",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_pis,
                        prioridade: 10,
                    });
                }
            }

            // --- CNH (11 digitos, exige contexto explicito) ---
            if nd == 11 && !cand.contains('/') && !cand.contains('(') && !cand.starts_with('+') {
                let d_cnh = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &["cnh", "habilitacao", "detran", "motorista"],
                );
                if d_cnh < SEM_CTX && validar_cnh(cand) {
                    out.push(SpanDet {
                        rotulo: "CNH",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_cnh,
                        prioridade: 11,
                    });
                }
            }

            // --- TITULO_ELEITOR (12 digitos) ---
            if nd == 12
                && !cand.contains('/')
                && !cand.contains('.')
                && !cand.starts_with('+')
                && !cand.contains('(')
            {
                let fmt_tit =
                    cand.len() == 14 && cand.as_bytes()[4] == b' ' && cand.as_bytes()[9] == b' ';
                let d_tit = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &["titulo", "eleitor", "eleitoral", "tse", "tre"],
                );
                if (fmt_tit || d_tit < SEM_CTX) && validar_titulo_eleitor(cand) {
                    out.push(SpanDet {
                        rotulo: "TITULO_ELEITOR",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_tit,
                        prioridade: 12,
                    });
                }
            }

            // --- TELEFONE_BR (10-11 com DDD ANATEL, opcional +55/55; ou 9d celular contextual) ---
            if !cand.contains('.') && !cand.contains('/') {
                let d_tel = distancia_contexto(
                    texto,
                    i,
                    fim,
                    45,
                    25,
                    &[
                        "telefone", "tel", "fone", "celular", "cel", "ligue", "liga", "contato",
                        "whatsapp", "zap", "chamada", "ramal",
                    ],
                );
                let mut tel_ok = false;

                let s_dig: String = digs.iter().map(|d| (d + b'0') as char).collect();
                let institucional = s_dig.starts_with("0800")
                    || s_dig.starts_with("0300")
                    || s_dig.starts_with("4004")
                    || s_dig.starts_with("3003");
                if !institucional {
                    if (nd == 12 || nd == 13) && s_dig.starts_with("55") {
                        let ddd = &s_dig[2..4];
                        let resto = &s_dig[4..];
                        let num_ok = (resto.len() == 9 && resto.starts_with('9'))
                            || (resto.len() == 8 && matches!(resto.as_bytes()[0], b'2'..=b'5'));
                        if is_ddd_valido(ddd) && num_ok {
                            tel_ok = true;
                        }
                    } else if nd == 10 || nd == 11 {
                        let ddd = &s_dig[0..2];
                        let resto = &s_dig[2..];
                        let num_ok = (resto.len() == 9 && resto.starts_with('9'))
                            || (resto.len() == 8 && matches!(resto.as_bytes()[0], b'2'..=b'5'));
                        if is_ddd_valido(ddd) && num_ok && (!cand.starts_with('+')) {
                            tel_ok = true;
                        }
                    } else if nd == 9
                        && s_dig.starts_with('9')
                        && d_tel < SEM_CTX
                        && (cand.contains('-') || cand.contains(' '))
                    {
                        tel_ok = true;
                    }
                }
                if tel_ok {
                    let espacos = cand.bytes().filter(|&b| b == b' ').count();
                    if espacos <= 3 {
                        out.push(SpanDet {
                            rotulo: "TELEFONE_BR",
                            inicio_byte: i,
                            fim_byte: fim,
                            validado: true,
                            ctx_dist: d_tel,
                            prioridade: 13,
                        });
                    }
                }
            }

            // --- CEP (8 digitos: NNNNN-NNN ou 8 digitos com contexto CEP) ---
            if nd == 8
                && !cand.contains('.')
                && !cand.contains('/')
                && !cand.contains('(')
                && !cand.starts_with('+')
            {
                let fmt_cep = cand.len() == 9 && cand.as_bytes()[5] == b'-';
                let d_cep = distancia_contexto(texto, i, fim, 35, 0, &["cep", "codigo postal"]);
                if fmt_cep || d_cep < SEM_CTX {
                    out.push(SpanDet {
                        rotulo: "CEP",
                        inicio_byte: i,
                        fim_byte: fim,
                        validado: true,
                        ctx_dist: d_cep,
                        prioridade: 18,
                    });
                }
            }
        }
        i += 1;
    }
}

/// Extrai e resolve conflitos de todos os candidatos deterministicos segundo `taxonomia_v5.json`:
/// 1. validado > apenas forma
/// 2. em empate exato de span igualmente validado, quem tem pista de contexto explicita vence
/// 3. span mais longo vence
/// 4. menor prioridade_desempate vence
/// Helper compacto para os 13 paises adicionais da America Latina (evita inchaco no WASM).
#[inline(never)]
fn scan_bloco_latam_extra(
    texto: &str,
    i: usize,
    fim: usize,
    cand: &str,
    nd: usize,
    out: &mut Vec<SpanDet>,
) {
    let mut push = |rotulo: &'static str, validado: bool, ctx_dist: u16, prioridade: u8| {
        out.push(SpanDet {
            rotulo,
            inicio_byte: i,
            fim_byte: fim,
            validado,
            ctx_dist,
            prioridade,
        });
    };
    let d_ci = distancia_contexto(
        texto,
        i,
        fim,
        40,
        15,
        &["c.i", "c.i.", "ci", "cedula", "carnet", "identidad"],
    );
    let d_ruc = distancia_contexto(texto, i, fim, 40, 15, &["ruc", "sri", "dgi", "dnit"]);

    let ctx_pais = |kws: &[&str]| distancia_contexto(texto, i, fim, 180, 180, kws);

    // Uruguai (CI 7-8d mod-10 DNIC, RUT 12d mod-11 DGI)
    if (7..=8).contains(&nd)
        && d_ci < SEM_CTX
        && validar_ci_uy(cand)
        && ctx_pais(&["uruguay", "uy", "montevideo", "dgi", "dnic"]) < SEM_CTX
    {
        push("CI_RUT_UY", true, d_ci, 21);
    } else if nd == 12 && validar_rut_uy(cand) {
        let d_rut = distancia_contexto(texto, i, fim, 40, 15, &["rut", "dgi", "uruguay"]);
        if d_rut < SEM_CTX {
            push("CI_RUT_UY", true, d_rut, 21);
        }
    }

    // Equador (RUC 13d SRI, Cedula 10d mod-10)
    if nd == 13 && d_ruc < SEM_CTX && validar_ruc_ec(cand) {
        push("CI_RUC_EC", true, d_ruc, 21);
    } else if nd == 10
        && d_ci < SEM_CTX
        && validar_ci_ec(cand)
        && ctx_pais(&["ecuador", "ec", "quito", "guayaquil", "sri"]) < SEM_CTX
    {
        push("CI_RUC_EC", true, d_ci, 21);
    }

    // Paraguai (RUC 6..8d-DV mod-11 SET/DNIT, CI 6-7d)
    if (7..=9).contains(&nd) && cand.contains('-') && d_ruc < SEM_CTX && validar_ruc_py(cand) {
        let b = cand.as_bytes();
        if b.len() >= 8 && b[b.len() - 2] == b'-' && b[b.len() - 1].is_ascii_digit() {
            let py = ctx_pais(&["paraguay", "py", "asuncion", "dnit", "set"]) < SEM_CTX;
            push("RUC_CI_PY", true, d_ruc, if py { 21 } else { 26 });
        }
    } else if (6..=7).contains(&nd)
        && d_ci < SEM_CTX
        && ctx_pais(&["paraguay", "py", "asuncion", "dnit", "set"]) < SEM_CTX
    {
        push("RUC_CI_PY", false, d_ci, 22);
    }

    // Bolivia (NIT 7..12d e CI 6..8d sem extensao com contexto BO)
    if (6..=12).contains(&nd) {
        let d_bo = ctx_pais(&[
            "bolivia",
            "bo",
            "la paz",
            "santa cruz",
            "cochabamba",
            "segip",
            "sin",
        ]);
        if d_bo < SEM_CTX {
            let d_nit = distancia_contexto(texto, i, fim, 40, 15, &["nit"]);
            if nd >= 7 && d_nit < SEM_CTX {
                push("NIT_CI_BO", false, d_nit, 22);
            } else if nd <= 8 && d_ci < SEM_CTX {
                push("NIT_CI_BO", false, d_ci, 22);
            }
        }
    }

    // America Central e Caribe Hispanofono (DO, GT, SV, CR, PA, HN, CU)
    if nd == 11 && d_ci < SEM_CTX {
        if validar_cedula_do(cand)
            && ctx_pais(&["dominicana", "santo domingo", "jce", "dgii"]) < SEM_CTX
        {
            push("DOC_LATAM_CA", true, d_ci, 21);
        } else if validar_ci_cu(cand)
            && ctx_pais(&["cuba", "habana", "carne de identidad"]) < SEM_CTX
        {
            push("DOC_LATAM_CA", true, d_ci, 21);
        }
    }
    if nd == 9 {
        let d_rnc = distancia_contexto(texto, i, fim, 40, 15, &["rnc", "dgii"]);
        let d_dui = distancia_contexto(texto, i, fim, 40, 15, &["dui", "rnpn", "el salvador"]);
        if d_rnc < SEM_CTX && validar_rnc_do(cand) {
            push("DOC_LATAM_CA", true, d_rnc, 21);
        } else if d_dui < SEM_CTX && validar_dui_sv(cand) {
            push("DOC_LATAM_CA", true, d_dui, 21);
        }
    }
    if nd == 13 && validar_dpi_gt(cand) {
        let d_dpi =
            distancia_contexto(texto, i, fim, 40, 15, &["dpi", "cui", "renap", "guatemala"]);
        if d_dpi < SEM_CTX {
            push("DOC_LATAM_CA", true, d_dpi, 21);
        }
    }
    if nd == 9 || (11..=12).contains(&nd) {
        let d_cr = ctx_pais(&["costa rica", "san jose", "dimex", "tse"]);
        if d_cr < SEM_CTX
            && (d_ci < SEM_CTX || distancia_contexto(texto, i, fim, 40, 15, &["dimex"]) < SEM_CTX)
        {
            push("DOC_LATAM_CA", false, d_ci.min(d_cr), 22);
        }
    }
    if (5..=12).contains(&nd)
        && cand.bytes().filter(|&b| b == b'-').count() == 2
        && d_ci < SEM_CTX
        && ctx_pais(&["panama", "cip", "tribunal electoral"]) < SEM_CTX
    {
        push("DOC_LATAM_CA", false, d_ci, 22);
    }
    if (13..=14).contains(&nd) {
        let d_hn = ctx_pais(&["honduras", "tegucigalpa", "rtn", "rnp"]);
        if d_hn < SEM_CTX
            && (d_ci < SEM_CTX
                || distancia_contexto(texto, i, fim, 40, 15, &["dni", "rtn"]) < SEM_CTX)
        {
            push("DOC_LATAM_CA", false, d_hn, 22);
        }
    }
}

pub fn extrair_deterministicos(texto: &str, regions: u32, perfil: Perfil) -> Vec<SpanDet> {
    let mut cands: Vec<SpanDet> = Vec::new();
    if (regions & REGION_GLOBAL) != 0 {
        scan_segredos(texto, &mut cands);
        scan_emails(texto, &mut cands);
        scan_urls(texto, &mut cands);
        scan_ibans(texto, &mut cands);
        scan_ips(texto, &mut cands);
    }
    if (regions & REGION_BR) != 0 {
        scan_oab(texto, &mut cands);
        scan_pix_e_placas(texto, &mut cands);
        scan_cnpj_alfanum(texto, &mut cands);
    }
    if (regions & REGION_ES_LATAM) != 0 {
        scan_es_latam_alfanum(texto, &mut cands);
    }
    scan_blocos_numericos(texto, regions, perfil, &mut cands);

    // Ordenacao de precedencia:
    // 1. comprimento decrescente (span mais longo ganha)
    // 2. inicio crescente
    // 3. validado antes de so-forma
    // 4. menor ctx_dist (pista mais proxima vence desempate contextual!)
    // 5. prioridade_desempate crescente
    cands.sort_by(|a, b| {
        let len_a = a.fim_byte - a.inicio_byte;
        let len_b = b.fim_byte - b.inicio_byte;
        len_b
            .cmp(&len_a)
            .then_with(|| a.inicio_byte.cmp(&b.inicio_byte))
            .then_with(|| b.validado.cmp(&a.validado))
            .then_with(|| a.ctx_dist.cmp(&b.ctx_dist))
            .then_with(|| a.prioridade.cmp(&b.prioridade))
    });

    let mut aceitos: Vec<SpanDet> = Vec::new();
    for c in cands {
        let mut chocou = false;
        for a in &mut aceitos {
            let sobrepoe = !(c.fim_byte <= a.inicio_byte || c.inicio_byte >= a.fim_byte);
            if !sobrepoe {
                continue;
            }
            chocou = true;
            if c.inicio_byte == a.inicio_byte && c.fim_byte == a.fim_byte {
                let c_melhor = (!a.validado && c.validado)
                    || (a.validado == c.validado && c.ctx_dist < a.ctx_dist)
                    || (a.validado == c.validado
                        && a.ctx_dist == c.ctx_dist
                        && c.prioridade < a.prioridade);
                if c_melhor {
                    *a = c.clone();
                }
            }
            break;
        }
        if !chocou {
            aceitos.push(c);
        }
    }

    aceitos.sort_by_key(|s| (s.inicio_byte, s.fim_byte));
    aceitos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_nao_dispara_cpf_nem_pix_sem_contexto() {
        let txt = "Request ID 123e4567-e89b-12d3-a456-426614174000 falhou com status 502.";
        let res = extrair_deterministicos(txt, REGION_ONDA1, Perfil::Strict);
        assert!(res.is_empty(), "esperado vazio, veio: {res:?}");
    }

    #[test]
    fn pix_dispara_com_contexto() {
        let txt = "Use a chave pix: 123e4567-e89b-12d3-a456-426614174000 hoje.";
        let res = extrair_deterministicos(txt, REGION_ONDA1, Perfil::Strict);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].rotulo, "PIX");
        assert_eq!(
            &txt[res[0].inicio_byte..res[0].fim_byte],
            "123e4567-e89b-12d3-a456-426614174000"
        );
    }

    #[test]
    fn moeda_versao_e_0800_nao_disparam() {
        let txt = "Ligue 0800 722 0101 ou 4004-2020. Valor R$5.000.000.000,00 na versao v2.1.0.4.";
        let res = extrair_deterministicos(txt, REGION_ONDA1, Perfil::Strict);
        assert!(res.is_empty(), "esperado vazio, veio: {res:?}");
    }

    #[test]
    fn cnpj_numerico_e_alfanumerico_2026_validos() {
        assert!(validar_cnpj("11.222.333/0001-81"));
        assert!(validar_cnpj("12.ABC.345/01DE-35"));
        assert!(!validar_cnpj("11.111.111/1111-11"));
    }

    #[test]
    fn desempate_contextual_11_digitos() {
        // 11 digitos que validam como telefone cru e possivelmente CPF/CNH
        let txt = "Telefone de contato: 11987654321 e CNH 01234567890.";
        let res = extrair_deterministicos(txt, REGION_ONDA1, Perfil::Strict);
        assert!(
            res.iter()
                .any(|s| s.rotulo == "TELEFONE_BR"
                    && &txt[s.inicio_byte..s.fim_byte] == "11987654321")
        );
    }

    #[test]
    fn validadores_es_latam_positivos_e_negativos() {
        // CURP MX: GODE561231HGRRN09 (valida? calcular DV real para testar matematicamente)
        assert!(validar_rfc_mx("GODE561231GR8"));
        assert!(validar_rfc_mx("XAXX010101000"));
        assert!(!validar_rfc_mx("GODE561331GR8")); // mes 13 invalido

        // CUIT/CUIL AR: 20-12345678-6 (mod-11 AFIP)
        assert!(validar_cuit_cuil_ar("20-12345678-6"));
        assert!(!validar_cuit_cuil_ar("20-12345678-5"));
        assert!(!validar_cuit_cuil_ar("99-12345678-6")); // prefixo invalido

        // RUT CL (numerico e com K)
        assert!(validar_rut_cl("12.345.678-5"));
        assert!(!validar_rut_cl("12.345.678-9"));

        // NIT CO: 900123456-8 (mod-11 DIAN)
        // 6*3 + 5*7 + 4*13 + 3*17 + 2*19 + 1*23 + 0*29 + 0*37 + 9*41 = 18+35+52+51+38+23+0+0+369 = 586; 586%11=3 -> dv=11-3=8
        assert!(validar_nit_co("900.123.456-8"));
        assert!(!validar_nit_co("900.123.456-1"));

        // RUC PE: 20100047218 (SUNAT valido)
        assert!(validar_ruc_pe("20100047218"));
        assert!(!validar_ruc_pe("20100047219"));
        assert!(!validar_ruc_pe("99100047218"));

        // CURP MX real valido: GODE561231HGRRNN0 + DV mod-10 RENAPO
        let b17 = "GODE561231HGRRNN0";
        let s17: usize = b17
            .chars()
            .enumerate()
            .map(|(i, c)| curp_char_val(c).unwrap() * (18 - i))
            .sum();
        let curp_valido = format!("{b17}{}", (10 - (s17 % 10)) % 10);
        assert!(
            validar_curp_mx(&curp_valido),
            "CURP deveria validar: {curp_valido}"
        );
        assert!(!validar_curp_mx(&format!(
            "{b17}{}",
            ((10 - (s17 % 10)) % 10 + 1) % 10
        )));

        // Extracao completa em texto misto ES-LATAM
        let txt_es = format!(
            "CURP {curp_valido}, RFC: GODE561231GR8, CUIT 20-12345678-6, RUT 12.345.678-5, \
             NIT 900.123.456-8, C.C. 1.020.456.789, RUC 20100047218, DNI 45678912, \
             tel +52 55 1234 5678, +54 9 11 4567-8901, +56 9 8765 4321, +57 310 123 4567, +51 987 654 321."
        );
        let res = extrair_deterministicos(&txt_es, REGION_GLOBAL | REGION_ES_LATAM, Perfil::Strict);
        let rots: Vec<&str> = res.iter().map(|s| s.rotulo).collect();
        for esperado in [
            "CURP_MX",
            "RFC_MX",
            "CUIT_CUIL_AR",
            "RUT_CL",
            "NIT_CC_CO",
            "RUC_DNI_PE",
            "TELEFONE_LATAM",
        ] {
            assert!(rots.contains(&esperado), "faltou {esperado} em {rots:?}");
        }
        assert_eq!(rots.iter().filter(|&&r| r == "TELEFONE_LATAM").count(), 5);

        // Negativos dificeis: codigos sem contexto nao disparam NIT/RUC/DNI/RFC
        let neg = "Pedido 45678912, factura 20100047218, codigo 9001234568, version v2.1.0.4, tel 0800 123 4567.";
        let res_neg = extrair_deterministicos(neg, REGION_GLOBAL | REGION_ES_LATAM, Perfil::Strict);
        assert!(res_neg.is_empty(), "falso positivo es-LATAM: {res_neg:?}");

        // Isolamento: REGION_ONDA1 nao deve acionar validadores es-LATAM
        let res_br_only = extrair_deterministicos(&txt_es, REGION_ONDA1, Perfil::Strict);
        assert!(!res_br_only.iter().any(|s| matches!(
            s.rotulo,
            "CURP_MX"
                | "RFC_MX"
                | "CUIT_CUIL_AR"
                | "RUT_CL"
                | "NIT_CC_CO"
                | "RUC_DNI_PE"
                | "TELEFONE_LATAM"
        )));
    }

    #[test]
    fn validadores_latam_completo_13_paises_positivos_e_negativos() {
        // 1) Uruguai: CI (mod-10 DNIC) e RUT (12d mod-11 DGI)
        // CI 4.289.136 -> sum = 4*2+2*9+8*8+9*7+1*6+3*3+6*4 = 8+18+64+63+6+9+24 = 192 -> dv = (10 - 2)%10 = 8
        assert!(validar_ci_uy("4.289.136-8"));
        assert!(!validar_ci_uy("4.289.136-9"));
        // RUT UY: 21123456001 -> w=[4,3,2,9,8,7,6,5,4,3,2]:
        // 2*4+1*3+1*2+2*9+3*8+4*7+5*6+6*5+0*4+0*3+1*2 = 8+3+2+18+24+28+30+30+0+0+2 = 145; 145%11=2 -> dv=9
        assert!(validar_rut_uy("211234560019"));
        assert!(!validar_rut_uy("211234560018"));

        // 2) Equador: Cedula (10d mod-10) e RUC (13d SRI natural/privada/publica)
        // 171003406 -> 1*2=2, 7*1=7, 1*2=2, 0*1=0, 0*2=0, 3*1=3, 4*2=8, 0*1=0, 6*2=12->3 => sum=25 => dv=5
        assert!(validar_ci_ec("1710034065"));
        assert!(!validar_ci_ec("1710034064"));
        assert!(validar_ruc_ec("1710034065001"));
        assert!(!validar_ruc_ec("1710034065000")); // estabelecimento 000 invalido
                                                   // RUC privada EC: 1790016919001 -> w=[4,3,2,7,6,5,4,3,2] sobre 179001691:
                                                   // 4+21+18+0+0+5+24+27+2 = 101; 101%11=2 -> dv=9
        assert!(validar_ruc_ec("1790016919001"));
        assert!(!validar_ruc_ec("1790016918001"));

        // 3) Paraguai: RUC (mod-11 SET/DNIT)
        // 80012345 -> rev 5*2+4*3+3*4+2*5+1*6+0*7+0*8+8*9 = 10+12+12+10+6+0+0+72 = 122; 122%11=1 -> dv=0
        assert!(validar_ruc_py("80012345-0"));
        assert!(!validar_ruc_py("80012345-1"));

        // 4) Venezuela: RIF (mod-11 SENIAT)
        // J-30563284 -> pref J=3*4=12 + 3*3+0*2+5*7+6*6+3*5+2*4+8*3+4*2 = 12+9+0+35+36+15+8+24+8 = 147; 147%11=4 -> dv=7
        assert!(validar_rif_ve("J-30563284-7"));
        assert!(!validar_rif_ve("J-30563284-6"));

        // 5) Republica Dominicana: Cedula (11d Luhn) e RNC (9d mod-11)
        // 0011234567 -> w=[1,2,1,2,1,2,1,2,1,2]: 0+0+1+2+2+6+4+1+6+5=27 -> dv=3
        assert!(validar_cedula_do("001-1234567-3"));
        assert!(!validar_cedula_do("001-1234567-4"));
        // RNC 10101234 -> w=[7,9,8,6,5,4,3,2]: 7+0+8+0+5+8+9+8 = 45; 45%11=1 -> dv=1
        assert!(validar_rnc_do("101012341"));
        assert!(!validar_rnc_do("101012342"));

        // 6) Guatemala: DPI 13d (mod-11 RENAP)
        // 12345678 -> 1*2+2*3+3*4+4*5+5*6+6*7+7*8+8*9 = 2+6+12+20+30+42+56+72 = 240; 240%11=9 -> dv=9; depto 01 muni 01
        assert!(validar_dpi_gt("1234 56789 0101"));
        assert!(!validar_dpi_gt("1234 56788 0101"));

        // 7) El Salvador: DUI 9d (mod-10 RNPN)
        // 01234567 -> 0*9+1*8+2*7+3*6+4*5+5*4+6*3+7*2 = 0+8+14+18+20+20+18+14 = 112; dv = (10-2)%10 = 8
        assert!(validar_dui_sv("01234567-8"));
        assert!(!validar_dui_sv("01234567-9"));

        // 8) Nicaragua: Cedula XXX-DDMMAA-XXXXL e Cuba: CI 11d
        assert!(validar_cedula_ni("001-150390-0012A"));
        assert!(!validar_cedula_ni("001-451390-0012A"));
        assert!(validar_ci_cu("89051212345"));
        assert!(!validar_ci_cu("89134512345"));

        // Extracao end-to-end em frase cobrindo os 13 paises adicionais
        let txt_latam = "\
            Uruguay: CI 4.289.136-8 y RUT 211234560019, tel +598 99 123 456. \
            Ecuador: Cédula 1710034065 y RUC 1790016919001, tel +593 99 123 4567. \
            Paraguay: RUC 80012345-0 y CI 4521890, tel +595 981 123 456. \
            Bolivia: CI 6842195 LP y NIT 1020304021, tel +591 71234567. \
            Venezuela: RIF J-30563284-7 y cédula V-18.456.789, tel +58 414 1234567. \
            República Dominicana: cédula 001-1234567-3 y RNC 101012341, tel +1 809 555 1234. \
            Guatemala: DPI 1234 56789 0101. El Salvador: DUI 01234567-8. \
            Nicaragua: cédula 001-150390-0012A. Costa Rica: cédula 1-1234-5678. \
            Panamá: cédula 8-812-1234 y cédula PE-12-3456. Honduras: DNI 0801-1990-12345. \
            Cuba: carné de identidad 89051212345, tel +53 52345678.";
        let res =
            extrair_deterministicos(txt_latam, REGION_GLOBAL | REGION_ES_LATAM, Perfil::Strict);
        let rots: Vec<&str> = res.iter().map(|s| s.rotulo).collect();
        for esp in [
            "CI_RUT_UY",
            "CI_RUC_EC",
            "RUC_CI_PY",
            "NIT_CI_BO",
            "RIF_CI_VE",
            "DOC_LATAM_CA",
            "TELEFONE_LATAM",
        ] {
            assert!(rots.contains(&esp), "faltou {esp} em {rots:?}");
        }
        assert!(
            rots.iter().filter(|&&r| r == "DOC_LATAM_CA").count() >= 9,
            "esperado >=9 DOC_LATAM_CA, veio: {rots:?}"
        );
        assert!(
            rots.iter().filter(|&&r| r == "TELEFONE_LATAM").count() >= 7,
            "esperado >=7 TELEFONE_LATAM, veio: {rots:?}"
        );

        // Negativos sem contexto (incluindo UTF-8 multi-byte "Nº" apos N/E/P) nao podem disparar falsos positivos nem panic
        let neg = "Factura 211234560019, orden 1710034065, lote 01234567-8, serie 1234 56789 0101, codigo 89051212345. Processo Nº 99/2025 e Nota Nº 12345.";
        let res_neg = extrair_deterministicos(neg, REGION_GLOBAL | REGION_ES_LATAM, Perfil::Strict);
        assert!(
            res_neg.is_empty(),
            "falso positivo nos novos validadores: {res_neg:?}"
        );
    }
}
