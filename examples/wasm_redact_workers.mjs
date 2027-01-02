// Exemplo de referencia: paralelismo por blocos no navegador / Node.js (>= 20)
// usando multiplos Workers + selecao automatica dual-build (atlantico-relaxed.wasm
// vs atlantico.wasm) SEM exigir SharedArrayBuffer / COOP / COEP.
//
// Uso em Node.js:
//   node examples/wasm_redact_workers.mjs <dir_ou_arquivo_wasm> <dir_modelo> <arquivo.txt> [num_workers]

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";
import {
  AtlanticoRedactWasm,
  mergeBlockResults,
  restaurarTexto,
  selectWasmVariant,
  splitIntoBlocks,
} from "./atlantico_wasm.mjs";

export { mergeBlockResults, restaurarTexto, selectWasmVariant, splitIntoBlocks };

const DEFAULT_BLOCK_CHARS = 2200;

if (!isMainThread) {
  const { wasmPath, modelDir } = workerData;
  const engine = await AtlanticoRedactWasm.load({
    wasmBytes: fs.readFileSync(wasmPath),
    configBytes: fs.readFileSync(path.join(modelDir, "atlantico.json")),
    tokenizerBytes: fs.readFileSync(path.join(modelDir, "tokenizer.json")),
    weightsBytes: fs.readFileSync(path.join(modelDir, "model.safetensors")),
  });

  parentPort.on("message", ({ idx, startChar, startByte, text, profile, regions }) => {
    const result = engine.redact(text, { profile, regions });
    parentPort.postMessage({ idx, startChar, startByte, result });
  });
  parentPort.postMessage({ ready: true });
} else if (
  process.argv[1] &&
  fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url))
) {
  const [, , wasmArg, modelDir, inputFile, workersArg] = process.argv;
  if (!wasmArg || !modelDir || !inputFile) {
    console.error(
      "Uso: node examples/wasm_redact_workers.mjs <dir_wasm_ou_arquivo.wasm> <dir_modelo> <arquivo.txt> [num_workers]"
    );
    process.exit(1);
  }

  let wasmPath = wasmArg;
  let variantLabel = path.basename(wasmPath);
  if (fs.statSync(wasmArg).isDirectory()) {
    const sel = selectWasmVariant(wasmArg);
    const candidate = path.join(wasmArg, sel.filename);
    wasmPath = fs.existsSync(candidate) ? candidate : path.join(wasmArg, "atlantico.wasm");
    variantLabel = `${path.basename(wasmPath)} (auto:${sel.variant})`;
  }

  const numWorkers = Math.max(1, Number(workersArg || 4));
  const text = fs.readFileSync(inputFile, "utf8");
  const blocks = splitIntoBlocks(text, DEFAULT_BLOCK_CHARS);

  const tInit0 = performance.now();
  const workers = [];
  await Promise.all(
    Array.from({ length: Math.min(numWorkers, blocks.length) }, () =>
      new Promise((resolve, reject) => {
        const w = new Worker(fileURLToPath(import.meta.url), {
          workerData: { wasmPath, modelDir },
        });
        w.once("error", reject);
        w.once("message", () => {
          workers.push(w);
          resolve();
        });
      })
    )
  );
  const tInit = performance.now() - tInit0;

  const tRun0 = performance.now();
  const results = new Array(blocks.length);
  let next = 0;
  await Promise.all(
    workers.map(
      (w) =>
        new Promise((resolve, reject) => {
          w.on("error", reject);
          const dispatch = () => {
            if (next >= blocks.length) return resolve();
            const idx = next++;
            w.once("message", (msg) => {
              results[msg.idx] = {
                startChar: msg.startChar,
                startByte: msg.startByte,
                result: msg.result,
              };
              dispatch();
            });
            w.postMessage({
              idx,
              startChar: blocks[idx].startChar,
              startByte: blocks[idx].startByte,
              text: blocks[idx].text,
              profile: 0,
              regions: 7,
            });
          };
          dispatch();
        })
    )
  );
  const merged = mergeBlockResults(text, results);
  const tRun = performance.now() - tRun0;

  const restored = restaurarTexto(merged.textoMascarado, merged.mapaRestauracao);
  const roundtripOk = restored === text;
  console.log(
    `[wasm_redact_workers] wasm=${variantLabel} | chars=${text.length} | blocos=${blocks.length} | workers=${workers.length} | init=${tInit.toFixed(0)} ms | exec=${(tRun / 1000).toFixed(2)} s | itens=${merged.itens.length} | roundtrip=${roundtripOk ? "OK" : "FALHA"}`
  );
  for (const w of workers) await w.terminate();
  if (!roundtripOk) process.exit(2);
}
