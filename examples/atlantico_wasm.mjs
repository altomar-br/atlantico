// Carregador Web-standard (navegadores, Web Workers e Node.js >= 20) para o runtime
// WebAssembly dual-build do Atlantico v0.1.2+:
//   - atlantico-relaxed.wasm : SIMD128 + Relaxed SIMD (sdot / vpdpbusd + FMA)
//   - atlantico.wasm         : SIMD128 padrao (fallback automatico para Safari/iOS < 27.3)
//
// Zero dependencias externas; zero uso de Node `Buffer`; seguro para Unicode/emojis.

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

/**
 * Modulo WASM minimo (35 bytes) que valida suporte a SIMD128 padrao (`f32x4.add`).
 */
export const PROBE_SIMD128 = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x07, 0x01, 0x60, 0x02, 0x7b, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x0b, 0x01, 0x09, 0x00,
  0x20, 0x00, 0x20, 0x01,
  0xfd, 0xe4, 0x01,
  0x0b,
]);

/**
 * Modulo WASM minimo (44 bytes) que valida as duas instrucoes Relaxed SIMD
 * emitidas por `atlantico-relaxed.wasm`:
 *   - `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x93 0x02`)
 *   - `f32x4.relaxed_madd`                  (`0xfd 0x85 0x02`)
 */
export const PROBE_RELAXED_SIMD = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x14, 0x01, 0x12, 0x00,
  0x20, 0x00, 0x20, 0x01, 0x20, 0x02,
  0xfd, 0x93, 0x02,
  0x20, 0x00, 0x20, 0x01,
  0xfd, 0x85, 0x02,
  0x0b,
]);

export function supportsSimd128() {
  try {
    return typeof WebAssembly === "object" && WebAssembly.validate(PROBE_SIMD128);
  } catch {
    return false;
  }
}

export function supportsRelaxedSimd() {
  try {
    return typeof WebAssembly === "object" && WebAssembly.validate(PROBE_RELAXED_SIMD);
  } catch {
    return false;
  }
}

/**
 * Detecta automaticamente qual binario WASM carregar a partir de `baseUrl`.
 * Nunca usa deteccao fragil por User-Agent: testa diretamente os opcodes na engine.
 */
export function selectWasmVariant(baseUrl = "./") {
  const prefix = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  if (supportsRelaxedSimd()) {
    return {
      variant: "relaxed-simd",
      filename: "atlantico-relaxed.wasm",
      url: `${prefix}atlantico-relaxed.wasm`,
    };
  }
  if (supportsSimd128()) {
    return {
      variant: "simd128",
      filename: "atlantico.wasm",
      url: `${prefix}atlantico.wasm`,
    };
  }
  throw new Error(
    "Engine WebAssembly sem suporte a SIMD128 (exige Chrome >= 91, Firefox >= 89 ou Safari/iOS >= 16.4)."
  );
}

function toUint8Array(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  if (typeof data === "string") return TEXT_ENCODER.encode(data);
  throw new TypeError("Esperado Uint8Array, ArrayBuffer ou string");
}

function countUnicodeScalars(str) {
  let count = 0;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < str.length) {
      const next = str.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) i++;
    }
    count++;
  }
  return count;
}

/**
 * Wrapper de alto nivel (navegador, Web Worker e Node.js) para modelos PII do Atlantico.
 */
export class AtlanticoRedactWasm {
  constructor(exports, handle, variant) {
    this._ex = exports;
    this._handle = handle;
    this.variant = variant;
  }

  static async load({
    wasmBytes,
    wasmUrl,
    baseUrl = "./",
    configBytes,
    tokenizerBytes,
    weightsBytes,
    fetchImpl = globalThis.fetch,
  }) {
    let variant = "custom";
    let bytes;
    if (wasmBytes) {
      bytes = toUint8Array(wasmBytes);
    } else {
      const targetUrl = wasmUrl || (() => {
        const sel = selectWasmVariant(baseUrl);
        variant = sel.variant;
        return sel.url;
      })();
      if (typeof fetchImpl !== "function") {
        throw new Error("fetch indisponivel; informe `wasmBytes` diretamente.");
      }
      const resp = await fetchImpl(targetUrl);
      if (!resp.ok) {
        throw new Error(`Falha ao baixar ${targetUrl}: HTTP ${resp.status}`);
      }
      bytes = new Uint8Array(await resp.arrayBuffer());
    }

    const { instance } = await WebAssembly.instantiate(bytes, {});
    const ex = instance.exports;

    const allocAndCopy = (raw) => {
      const u8 = toUint8Array(raw);
      if (u8.length === 0) return [0, 0];
      const ptr = ex.alloc(u8.length);
      if (!ptr) throw new Error(`WASM alloc(${u8.length}) falhou`);
      new Uint8Array(ex.memory.buffer, ptr, u8.length).set(u8);
      return [ptr, u8.length];
    };

    const readLastError = () => {
      const len = ex.last_error_len();
      if (!len) return "";
      const p = ex.alloc(len);
      if (!p) return "";
      try {
        const n = ex.last_error_copy(p, len);
        return TEXT_DECODER.decode(new Uint8Array(ex.memory.buffer, p, n));
      } finally {
        ex.dealloc(p, len);
      }
    };

    let cp = 0, cl = 0, tp = 0, tl = 0, mp = 0, ml = 0;
    try {
      [cp, cl] = allocAndCopy(configBytes);
      [tp, tl] = allocAndCopy(tokenizerBytes);
      [mp, ml] = allocAndCopy(weightsBytes);
      const handle = ex.load_redact(cp, cl, tp, tl, mp, ml);
      if (!handle) {
        throw new Error(`load_redact falhou: ${readLastError()}`);
      }
      return new AtlanticoRedactWasm(ex, handle, variant);
    } finally {
      if (cp) ex.dealloc(cp, cl);
      if (tp) ex.dealloc(tp, tl);
      if (mp) ex.dealloc(mp, ml);
    }
  }

  _readLastError() {
    const ex = this._ex;
    const len = ex.last_error_len();
    if (!len) return "";
    const p = ex.alloc(len);
    if (!p) return "";
    try {
      const n = ex.last_error_copy(p, len);
      return TEXT_DECODER.decode(new Uint8Array(ex.memory.buffer, p, n));
    } finally {
      ex.dealloc(p, len);
    }
  }

  redact(
    text,
    { profile = 0, regions = 7, includeUnmasked = false, useCalibration = true } = {}
  ) {
    if (!this._handle) {
      throw new Error("Instancia AtlanticoRedactWasm ja foi liberada via free()");
    }
    const ex = this._ex;
    const inU8 = TEXT_ENCODER.encode(text);
    const inLen = inU8.length;
    const inPtr = inLen > 0 ? ex.alloc(inLen) : 0;
    if (inLen > 0 && !inPtr) {
      throw new Error(`WASM alloc(${inLen}) falhou`);
    }
    if (inLen > 0) {
      new Uint8Array(ex.memory.buffer, inPtr, inLen).set(inU8);
    }

    let outCap = Math.max(65536, inLen * 16);
    let outPtr = ex.alloc(outCap);
    if (!outPtr) {
      if (inPtr) ex.dealloc(inPtr, inLen);
      throw new Error(`WASM alloc(${outCap}) falhou`);
    }

    try {
      let n = ex.redact_json(
        this._handle,
        inPtr,
        inLen,
        profile,
        regions,
        includeUnmasked ? 1 : 0,
        useCalibration ? 1 : 0,
        outPtr,
        outCap
      );
      if (n === -2) {
        const needed = ex.redact_last_out_len();
        ex.dealloc(outPtr, outCap);
        outCap = needed;
        outPtr = ex.alloc(outCap);
        if (!outPtr) throw new Error(`WASM alloc(${outCap}) falhou no retry`);
        n = ex.redact_json(
          this._handle,
          inPtr,
          inLen,
          profile,
          regions,
          includeUnmasked ? 1 : 0,
          useCalibration ? 1 : 0,
          outPtr,
          outCap
        );
      }
      if (n < 0) {
        throw new Error(`redact_json retornou erro ${n}: ${this._readLastError()}`);
      }
      const jsonStr = TEXT_DECODER.decode(new Uint8Array(ex.memory.buffer, outPtr, n));
      return JSON.parse(jsonStr);
    } finally {
      if (inPtr) ex.dealloc(inPtr, inLen);
      if (outPtr) ex.dealloc(outPtr, outCap);
    }
  }

  linearMemoryBytes() {
    return this._ex.memory.buffer.byteLength;
  }

  free() {
    if (this._handle) {
      this._ex.free_redact(this._handle);
      this._handle = 0;
    }
  }
}

/**
 * Divide texto longo em blocos respeitando paragrafos, linhas, frases e limites
 * de pares substitutos UTF-16 (nunca corta um emoji ao meio).
 * Retorna offsets exatos em code units UTF-16, escalares Unicode (`inicio`/`fim`
 * compativeis com Rust `char`) e bytes UTF-8 (`inicio_byte`/`fim_byte`).
 */
export function splitIntoBlocks(text, maxChars = 2200) {
  if (text.length <= maxChars) {
    return [{ startCodeUnit: 0, startChar: 0, startByte: 0, text }];
  }
  const blocks = [];
  let pos = 0;
  let charPos = 0;
  let bytePos = 0;

  while (pos < text.length) {
    let cut;
    if (text.length - pos <= maxChars) {
      cut = text.length;
    } else {
      const sliceEnd = pos + maxChars;
      const minCut = pos + Math.floor(maxChars * 0.4);
      cut = text.lastIndexOf("\n\n", sliceEnd);
      if (cut > minCut) {
        cut += 2;
      } else {
        cut = text.lastIndexOf("\n", sliceEnd);
        if (cut > minCut) {
          cut += 1;
        } else {
          const dotCut = Math.max(
            text.lastIndexOf(". ", sliceEnd),
            text.lastIndexOf("; ", sliceEnd)
          );
          if (dotCut > minCut) {
            cut = dotCut + 2;
          } else {
            cut = text.lastIndexOf(" ", sliceEnd);
            if (cut > pos) {
              cut += 1;
            } else {
              cut = sliceEnd;
            }
          }
        }
      }
      // Garante que nunca cortamos no meio de um par substituto UTF-16 (emoji/astral)
      if (cut > pos && cut < text.length) {
        const prev = text.charCodeAt(cut - 1);
        if (prev >= 0xd800 && prev <= 0xdbff) {
          cut = cut - 1 > pos ? cut - 1 : cut + 1;
        }
      }
    }

    const chunk = text.slice(pos, cut);
    blocks.push({
      startCodeUnit: pos,
      startChar: charPos,
      startByte: bytePos,
      text: chunk,
    });
    charPos += countUnicodeScalars(chunk);
    bytePos += TEXT_ENCODER.encode(chunk).length;
    pos = cut;
  }
  return blocks;
}

/**
 * Reconcilia os resultados de multiplos blocos preservando offsets exatos em bytes UTF-8
 * e escalares Unicode, evitando colisoes com placeholders preexistentes no texto original
 * e mantendo roundtrip 100% reversivel mesmo com variacoes de caixa ("MARIA" vs "Maria").
 */
export function mergeBlockResults(originalText, blockResults) {
  const originalBytes = TEXT_ENCODER.encode(originalText);
  const phCounters = new Map();
  const placeholderByExact = new Map();
  const entCounters = new Map();
  const entityByNorm = new Map();
  const mergedItems = [];
  const mapaRestauracao = Object.create(null);

  for (const { startChar, startByte, result } of blockResults) {
    for (const item of result.itens) {
      const entKey = `${item.rotulo}\u0000${item.valor.trim().toLowerCase()}`;
      let entityId = entityByNorm.get(entKey);
      if (!entityId) {
        const nextEnt = (entCounters.get(item.rotulo) || 0) + 1;
        entCounters.set(item.rotulo, nextEnt);
        entityId = `${item.rotulo}_${nextEnt}`;
        entityByNorm.set(entKey, entityId);
      }

      let placeholder = null;
      if (item.mascarado) {
        const phKey = `${item.rotulo}\u0000${item.valor}`;
        placeholder = placeholderByExact.get(phKey);
        if (!placeholder) {
          let nextPh = (phCounters.get(item.rotulo) || 0) + 1;
          let cand = `[${item.rotulo}_${nextPh}]`;
          while (
            originalText.includes(cand) ||
            Object.prototype.hasOwnProperty.call(mapaRestauracao, cand)
          ) {
            nextPh++;
            cand = `[${item.rotulo}_${nextPh}]`;
          }
          phCounters.set(item.rotulo, nextPh);
          placeholder = cand;
          placeholderByExact.set(phKey, placeholder);
          mapaRestauracao[placeholder] = item.valor;
        }
      }

      mergedItems.push({
        ...item,
        inicio: item.inicio + startChar,
        fim: item.fim + startChar,
        inicio_byte: item.inicio_byte + startByte,
        fim_byte: item.fim_byte + startByte,
        placeholder,
        entidade_id: entityId,
      });
    }
  }

  mergedItems.sort((a, b) => a.inicio_byte - b.inicio_byte || a.fim_byte - b.fim_byte);

  // Remonta textoMascarado fatiando por bytes UTF-8 (exato mesmo com emojis e acentos)
  const parts = [];
  let cursorByte = 0;
  for (const it of mergedItems) {
    if (!it.mascarado || it.inicio_byte < cursorByte) continue;
    if (it.inicio_byte > cursorByte) {
      parts.push(TEXT_DECODER.decode(originalBytes.subarray(cursorByte, it.inicio_byte)));
    }
    parts.push(it.placeholder);
    cursorByte = it.fim_byte;
  }
  if (cursorByte < originalBytes.length) {
    parts.push(TEXT_DECODER.decode(originalBytes.subarray(cursorByte)));
  }

  return {
    textoMascarado: parts.join(""),
    itens: mergedItems,
    mapaRestauracao: { ...mapaRestauracao },
  };
}

/**
 * Restaura texto mascarado em passe unico (imune a substituicao encadeada),
 * espelhando exatamente `atlantico::redact::restaurar`.
 */
export function restaurarTexto(textoMascarado, mapaRestauracao) {
  const entries = Object.entries(mapaRestauracao || {}).sort(
    (a, b) => b[0].length - a[0].length
  );
  if (entries.length === 0) return textoMascarado;

  let out = "";
  let i = 0;
  while (i < textoMascarado.length) {
    if (textoMascarado[i] === "[") {
      let matched = false;
      for (const [k, v] of entries) {
        if (textoMascarado.startsWith(k, i)) {
          out += v;
          i += k.length;
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }
    const cp = textoMascarado.codePointAt(i);
    const ch = String.fromCodePoint(cp);
    out += ch;
    i += ch.length;
  }
  return out;
}
