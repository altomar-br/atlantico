#!/usr/bin/env node
// Verificacao de ABI, tamanho, paridade numerica e latencia do atlantico.wasm.
// Uso standalone: node atlantico/tests/wasm_parity.mjs
// Uso com referencia nativa: node atlantico/tests/wasm_parity.mjs --native-ref /caminho/ref.json

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CRATE_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(CRATE_ROOT, "..");

const DEFAULT_WASM_PATH = path.join(
  CRATE_ROOT,
  "target/wasm32-unknown-unknown/wasm-release/atlantico.wasm",
);
const AMBORE_DIR = path.join(REPO_ROOT, "dist/ambore-1");
const PITITINGA_DIR = path.join(REPO_ROOT, "dist/pititinga-1");
const SPARSE_FIXTURE = path.join(CRATE_ROOT, "tests/data/static_sparse_parity.jsonl");
const DENSE_FIXTURE = path.join(CRATE_ROOT, "tests/data/static_parity.jsonl");

const MAX_WASM_BYTES = 650 * 1024;
const MAX_GZIP_BYTES = 260 * 1024;
const REQUIRED_EXPORTS = [
  "memory",
  "alloc",
  "dealloc",
  "last_error_len",
  "last_error_copy",
  "load_sparse",
  "free_sparse",
  "sparse_vocab_size",
  "embed_sparse",
  "load_dense",
  "free_dense",
  "dense_dim",
  "embed_dense",
  "load_redact",
  "free_redact",
  "redact_json",
  "redact_last_out_len",
  "redact_det_json",
];

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`FALHA: ${msg}`);
  }
}

function parseArg(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && idx + 1 < process.argv.length ? process.argv[idx + 1] : null;
}

function fmtBytes(n) {
  return `${n.toLocaleString("en-US")} B (${(n / 1024).toFixed(1)} KiB)`;
}

function fmtSci(v) {
  return v.toExponential(2);
}

class WasmClient {
  constructor(instance) {
    this.exports = instance.exports;
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder();
  }

  memU8() {
    return new Uint8Array(this.exports.memory.buffer);
  }

  writeBytes(bytes) {
    if (bytes.length === 0) return { ptr: 0, len: 0 };
    const ptr = this.exports.alloc(bytes.length);
    assert(ptr !== 0, `alloc(${bytes.length}) retornou null`);
    this.memU8().set(bytes, ptr);
    return { ptr, len: bytes.length };
  }

  writeUtf8(str) {
    return this.writeBytes(this.encoder.encode(str));
  }

  free(buf) {
    if (buf.ptr !== 0 && buf.len > 0) {
      this.exports.dealloc(buf.ptr, buf.len);
    }
  }

  lastError() {
    const len = this.exports.last_error_len();
    if (len === 0) return "";
    const ptr = this.exports.alloc(len);
    assert(ptr !== 0, "alloc para last_error falhou");
    try {
      const copied = this.exports.last_error_copy(ptr, len);
      return this.decoder.decode(this.memU8().subarray(ptr, ptr + copied));
    } finally {
      this.exports.dealloc(ptr, len);
    }
  }

  loadSparse(cfgBytes, tokBytes, weightsBytes) {
    const c = this.writeBytes(cfgBytes);
    const t = this.writeBytes(tokBytes);
    const w = this.writeBytes(weightsBytes);
    try {
      const handle = this.exports.load_sparse(c.ptr, c.len, t.ptr, t.len, w.ptr, w.len);
      return handle;
    } finally {
      this.free(w);
      this.free(t);
      this.free(c);
    }
  }

  loadDense(cfgBytes, tokBytes, weightsBytes, formatOverride = "") {
    const c = this.writeBytes(cfgBytes);
    const t = this.writeBytes(tokBytes);
    const w = this.writeBytes(weightsBytes);
    const f = this.writeUtf8(formatOverride);
    try {
      const handle = this.exports.load_dense(
        c.ptr,
        c.len,
        t.ptr,
        t.len,
        w.ptr,
        w.len,
        f.ptr,
        f.len,
      );
      return handle;
    } finally {
      this.free(f);
      this.free(w);
      this.free(t);
      this.free(c);
    }
  }

  embedSparse(handle, route, text, maxLen = 0, cap = 32768) {
    const t = this.writeUtf8(text);
    const idxPtr = cap > 0 ? this.exports.alloc(cap * 4) : 0;
    const valPtr = cap > 0 ? this.exports.alloc(cap * 4) : 0;
    try {
      const nnz = this.exports.embed_sparse(
        handle,
        route,
        t.ptr,
        t.len,
        maxLen,
        idxPtr,
        valPtr,
        cap,
      );
      if (nnz < 0) return { code: nnz, indices: [], values: [] };
      const indices = Array.from(new Uint32Array(this.exports.memory.buffer, idxPtr, nnz));
      const values = Array.from(new Float32Array(this.exports.memory.buffer, valPtr, nnz));
      return { code: nnz, indices, values };
    } finally {
      if (valPtr) this.exports.dealloc(valPtr, cap * 4);
      if (idxPtr) this.exports.dealloc(idxPtr, cap * 4);
      this.free(t);
    }
  }

  embedDense(handle, text, maxLen = 0, cap = 384) {
    const t = this.writeUtf8(text);
    const outPtr = cap > 0 ? this.exports.alloc(cap * 4) : 0;
    try {
      const dim = this.exports.embed_dense(handle, t.ptr, t.len, maxLen, outPtr, cap);
      if (dim < 0) return { code: dim, values: [] };
      const values = Array.from(new Float32Array(this.exports.memory.buffer, outPtr, dim));
      return { code: dim, values };
    } finally {
      if (outPtr) this.exports.dealloc(outPtr, cap * 4);
      this.free(t);
    }
  }
}

function dotSparse(aIdx, aVal, bIdx, bVal) {
  let i = 0;
  let j = 0;
  let acc = 0;
  while (i < aIdx.length && j < bIdx.length) {
    if (aIdx[i] === bIdx[j]) {
      acc += aVal[i] * bVal[j];
      i++;
      j++;
    } else if (aIdx[i] < bIdx[j]) {
      i++;
    } else {
      j++;
    }
  }
  return acc;
}

function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function l2Norm(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

function arraysEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function maxAbsDiff(a, b) {
  assert(a.length === b.length, `comprimento divergente: ${a.length} != ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

async function main() {
  const tStart = performance.now();
  const wasmPath = parseArg("--wasm") || DEFAULT_WASM_PATH;
  const nativeRefPath = parseArg("--native-ref");
  const nativeRef = nativeRefPath ? JSON.parse(fs.readFileSync(nativeRefPath, "utf8")) : null;

  assert(fs.existsSync(wasmPath), `binario nao encontrado: ${wasmPath}`);
  const wasmBytes = fs.readFileSync(wasmPath);
  const gzipBytes = zlib.gzipSync(wasmBytes, { level: 9 });

  const mod = new WebAssembly.Module(wasmBytes);
  const imports = WebAssembly.Module.imports(mod);
  const exportsList = WebAssembly.Module.exports(mod).map((e) => e.name);

  assert(wasmBytes.length < MAX_WASM_BYTES, `tamanho ${wasmBytes.length} >= ${MAX_WASM_BYTES}`);
  assert(gzipBytes.length < MAX_GZIP_BYTES, `gzip ${gzipBytes.length} >= ${MAX_GZIP_BYTES}`);
  assert(imports.length === 0, `imports inesperados: ${JSON.stringify(imports)}`);
  for (const name of REQUIRED_EXPORTS) {
    assert(exportsList.includes(name), `export obrigatorio ausente: ${name}`);
  }

  const instance = new WebAssembly.Instance(mod, {});
  const client = new WasmClient(instance);

  // 1. Testes defensivos de ABI e mensagens de erro
  {
    assert(client.exports.sparse_vocab_size(0) === 0, "sparse_vocab_size(0) != 0");
    assert(client.exports.dense_dim(0) === 0, "dense_dim(0) != 0");
    assert(client.exports.embed_sparse(0, 0, 0, 0, 0, 0, 0, 0) === -1, "handle nulo sparse");
    assert(client.lastError().includes("handle nulo"), "last_error sparse ausente");
    assert(client.exports.embed_dense(0, 0, 0, 0, 0, 0) === -1, "handle nulo dense");
    assert(client.lastError().includes("handle nulo"), "last_error dense ausente");
    const badHandle = client.loadSparse(
      Buffer.from("{}"),
      Buffer.from("{}"),
      Buffer.alloc(0),
    );
    assert(badHandle === 0, "load_sparse com JSON invalido deveria retornar 0");
    assert(client.lastError().length > 0, "last_error deveria descrever erro de load_sparse");
  }

  const rows = [];

  // 2. Amborê-1 (20 casos PT-BR: doc + qry + 400 scores + paridade nativa opcional)
  {
    const cfg = fs.readFileSync(path.join(AMBORE_DIR, "atlantico.json"));
    const tok = fs.readFileSync(path.join(AMBORE_DIR, "tokenizer.json"));
    const weights = fs.readFileSync(path.join(AMBORE_DIR, "model.safetensors"));

    const tLoad0 = performance.now();
    const handle = client.loadSparse(cfg, tok, weights);
    const loadMs = performance.now() - tLoad0;
    assert(handle !== 0, `load_sparse falhou: ${client.lastError()}`);
    assert(client.exports.sparse_vocab_size(handle) === 32768, "vocab_size Amborê-1 != 32768");

    // Checa route invalido e buffer pequeno (-2)
    assert(client.embedSparse(handle, 9, "teste", 0, 16).code === -1, "route invalido");
    const tiny = client.embedSparse(handle, 0, "Acórdão do TCU sobre dispensa de licitação.", 0, 1);
    assert(tiny.code === -2, `buffer pequeno deveria retornar -2, retornou ${tiny.code}`);
    assert(client.lastError().includes("insuficiente"), "last_error buffer pequeno");

    const lines = fs
      .readFileSync(SPARSE_FIXTURE, "utf8")
      .split("\n")
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l));
    assert(lines.length === 20, `esperado 20 casos Amborê-1, encontrado ${lines.length}`);

    const gotDocs = [];
    const gotQrys = [];
    let maxDocDiff = 0;
    let maxQryDiff = 0;
    let maxNativeDocDiff = 0;
    let maxNativeQryDiff = 0;

    for (let i = 0; i < lines.length; i++) {
      const rec = lines[i];
      const d = client.embedSparse(handle, 0, rec.text, 0, 32768);
      const q = client.embedSparse(handle, 1, rec.text, 0, 32768);
      assert(d.code >= 0, `embed_sparse doc falhou no caso ${i}: ${client.lastError()}`);
      assert(q.code >= 0, `embed_sparse qry falhou no caso ${i}: ${client.lastError()}`);
      assert(arraysEqual(d.indices, rec.doc_indices), `doc_indices divergem no caso ${i}`);
      assert(arraysEqual(q.indices, rec.qry_indices), `qry_indices divergem no caso ${i}`);
      maxDocDiff = Math.max(maxDocDiff, maxAbsDiff(d.values, rec.doc_values));
      maxQryDiff = Math.max(maxQryDiff, maxAbsDiff(q.values, rec.qry_values));
      if (nativeRef?.ambore) {
        const nd = nativeRef.ambore.docs[i];
        const nq = nativeRef.ambore.qrys[i];
        assert(arraysEqual(d.indices, nd.indices), `native doc_indices divergem no caso ${i}`);
        assert(arraysEqual(q.indices, nq.indices), `native qry_indices divergem no caso ${i}`);
        maxNativeDocDiff = Math.max(maxNativeDocDiff, maxAbsDiff(d.values, nd.values));
        maxNativeQryDiff = Math.max(maxNativeQryDiff, maxAbsDiff(q.values, nq.values));
      }
      gotDocs.push(d);
      gotQrys.push(q);
    }

    let maxScoreDiff = 0;
    for (let i = 0; i < lines.length; i++) {
      for (let j = 0; j < lines.length; j++) {
        const sGot = dotSparse(
          gotQrys[i].indices,
          gotQrys[i].values,
          gotDocs[j].indices,
          gotDocs[j].values,
        );
        const sWant = dotSparse(
          lines[i].qry_indices,
          lines[i].qry_values,
          lines[j].doc_indices,
          lines[j].doc_values,
        );
        maxScoreDiff = Math.max(maxScoreDiff, Math.abs(sGot - sWant));
      }
    }

    assert(maxDocDiff < 1e-5, `Amborê-1 max_doc_diff=${maxDocDiff} >= 1e-5`);
    assert(maxQryDiff < 1e-6, `Amborê-1 max_qry_diff=${maxQryDiff} >= 1e-6`);
    assert(maxScoreDiff < 1e-4, `Amborê-1 max_score_diff=${maxScoreDiff} >= 1e-4`);
    if (nativeRef?.ambore) {
      assert(maxNativeDocDiff < 1e-5, `Amborê-1 vs nativo doc=${maxNativeDocDiff} >= 1e-5`);
      assert(maxNativeQryDiff < 1e-6, `Amborê-1 vs nativo qry=${maxNativeQryDiff} >= 1e-6`);
    }

    // Benchmark rapido de consulta quente (200 iteracoes)
    const sampleQ = "Acórdão do TCU sobre dispensa de licitação na Lei 14.133/2021";
    const tBench0 = performance.now();
    for (let k = 0; k < 200; k++) {
      client.embedSparse(handle, 1, sampleQ, 0, 32768);
    }
    const qAvgUs = ((performance.now() - tBench0) * 1000) / 200;

    client.exports.free_sparse(handle);

    rows.push({
      name: "Amborê-1 (CSR 1,35 MB)",
      cases: `${lines.length} doc+qry`,
      loadMs: `${loadMs.toFixed(1)} ms`,
      avgUs: `${qAvgUs.toFixed(1)} us`,
      maxDiff: nativeRef?.ambore
        ? `ref ${fmtSci(maxDocDiff)} | nat ${fmtSci(maxNativeDocDiff)}`
        : `doc ${fmtSci(maxDocDiff)} | qry ${fmtSci(maxQryDiff)}`,
      status: "PASS",
    });
  }

  // 3. Pititinga-1 (9 casos PT-BR: f32, int8 e int4)
  {
    const cfg = fs.readFileSync(path.join(PITITINGA_DIR, "atlantico.json"));
    const tok = fs.readFileSync(path.join(PITITINGA_DIR, "tokenizer.json"));
    const lines = fs
      .readFileSync(DENSE_FIXTURE, "utf8")
      .split("\n")
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l));
    assert(lines.length === 9, `esperado 9 casos Pititinga-1, encontrado ${lines.length}`);

    const variants = [
      { fmt: "f32", file: "model.safetensors", label: "Pititinga-1 f32 (50,3 MB)", minCos: 0.999999 },
      { fmt: "int8", file: "model_int8.safetensors", label: "Pititinga-1 int8 (12,7 MB)", minCos: 0.9999 },
      { fmt: "int4", file: "model_int4.safetensors", label: "Pititinga-1 int4 (6,42 MB)", minCos: 0.985 },
    ];

    for (const v of variants) {
      const weights = fs.readFileSync(path.join(PITITINGA_DIR, v.file));
      const tLoad0 = performance.now();
      const handle = client.loadDense(cfg, tok, weights, v.fmt);
      const loadMs = performance.now() - tLoad0;
      assert(handle !== 0, `load_dense(${v.fmt}) falhou: ${client.lastError()}`);
      assert(client.exports.dense_dim(handle) === 384, `dense_dim(${v.fmt}) != 384`);

      // Checa buffer pequeno (-2)
      const tiny = client.embedDense(handle, "teste", 0, 16);
      assert(tiny.code === -2, `buffer pequeno dense deveria retornar -2, retornou ${tiny.code}`);

      let minCos = 1.0;
      let maxRefDiff = 0;
      let maxNormErr = 0;
      let maxNativeDiff = 0;

      for (let i = 0; i < lines.length; i++) {
        const rec = lines[i];
        const res = client.embedDense(handle, rec.text, 0, 384);
        assert(res.code === 384, `embed_dense(${v.fmt}) falhou no caso ${i}: ${client.lastError()}`);
        if (rec.text.length === 0) {
          assert(
            res.values.every((x) => x === 0),
            `texto vazio deveria zerar em ${v.fmt}`,
          );
        } else {
          const norm = l2Norm(res.values);
          maxNormErr = Math.max(maxNormErr, Math.abs(norm - 1.0));
          assert(Math.abs(norm - 1.0) < 1e-5, `norma ${norm} em ${v.fmt} caso ${i}`);
          const cos = cosine(res.values, rec.embedding);
          minCos = Math.min(minCos, cos);
          maxRefDiff = Math.max(maxRefDiff, maxAbsDiff(res.values, rec.embedding));
          assert(cos > v.minCos, `cosine ${cos} < ${v.minCos} em ${v.fmt} caso ${i}`);
        }
        if (nativeRef?.pititinga?.[v.fmt]) {
          maxNativeDiff = Math.max(
            maxNativeDiff,
            maxAbsDiff(res.values, nativeRef.pititinga[v.fmt][i]),
          );
        }
      }

      if (v.fmt === "f32") {
        assert(maxRefDiff < 1e-5, `Pititinga-1 f32 vs model2vec max_abs=${maxRefDiff} >= 1e-5`);
      }
      if (nativeRef?.pititinga?.[v.fmt]) {
        assert(
          maxNativeDiff < 1e-5,
          `Pititinga-1 ${v.fmt} vs nativo max_abs=${maxNativeDiff} >= 1e-5`,
        );
      }

      const sampleQ = "Resolução do Banco Central sobre regras do Pix no Brasil";
      const tBench0 = performance.now();
      for (let k = 0; k < 200; k++) {
        client.embedDense(handle, sampleQ, 0, 384);
      }
      const qAvgUs = ((performance.now() - tBench0) * 1000) / 200;

      // Guarda ALL-CAPS: frase inteiramente em caixa alta preserva semantica vs caixa mista;
      // sigla isolada ("STF") permanece em maiusculas.
      const mixedNf = client.embedDense(
        handle,
        "Nota fiscal de prestação de serviços em nuvem",
        0,
        384,
      );
      const upperNf = client.embedDense(
        handle,
        "NOTA FISCAL DE PRESTAÇÃO DE SERVIÇOS EM NUVEM",
        0,
        384,
      );
      const nfCos = cosine(mixedNf.values, upperNf.values);
      assert(nfCos > 0.90, `ALL-CAPS guard ${v.fmt}: cos=${nfCos} <= 0.90`);
      const stfU = client.embedDense(handle, "STF", 0, 384);
      const stfL = client.embedDense(handle, "stf", 0, 384);
      assert(cosine(stfU.values, stfL.values) < 0.9999, `sigla STF alterada em ${v.fmt}`);

      client.exports.free_dense(handle);

      rows.push({
        name: v.label,
        cases: `${lines.length} textos`,
        loadMs: `${loadMs.toFixed(1)} ms`,
        avgUs: `${qAvgUs.toFixed(1)} us`,
        maxDiff: nativeRef?.pititinga?.[v.fmt]
          ? `nat ${fmtSci(maxNativeDiff)} | cos ${minCos.toFixed(6)}`
          : `ref ${fmtSci(maxRefDiff)} | cos ${minCos.toFixed(6)}`,
        status: "PASS",
      });
    }
  }

  const totalMs = performance.now() - tStart;

  console.log("");
  console.log("Atlantico WASM (wasm32-unknown-unknown + simd128) - Gate W1");
  console.log("----------------------------------------------------------------------------------");
  console.log(`Binario .wasm : ${fmtBytes(wasmBytes.length)}  (limite < 650 KiB)`);
  console.log(`Gzip nivel 9  : ${fmtBytes(gzipBytes.length)}  (limite < 260 KiB)`);
  console.log(`Imports WASM  : ${imports.length} (modulo autocontido)`);
  console.log(`Exports WASM  : ${exportsList.length} (${exportsList.join(", ")})`);
  console.log(`Referencia    : ${nativeRef ? "fixture + nativo aarch64/x86_64" : "fixtures oficiais"}`);
  console.log("----------------------------------------------------------------------------------");
  console.log(
    "Modelo                      | Casos      | Carga    | Query avg | Max diff / Min cos          | Gate",
  );
  console.log(
    "----------------------------+------------+----------+-----------+-----------------------------+-----",
  );
  for (const r of rows) {
    console.log(
      `${r.name.padEnd(27)} | ${r.cases.padEnd(10)} | ${r.loadMs.padStart(8)} | ${r.avgUs.padStart(9)} | ${r.maxDiff.padEnd(27)} | ${r.status}`,
    );
  }
  console.log("----------------------------------------------------------------------------------");
  console.log(`Tempo total: ${totalMs.toFixed(0)} ms | Resultado: TODOS OS GATES APROVADOS`);
  console.log("");
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
