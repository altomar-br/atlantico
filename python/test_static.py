"""Testes do SDK Python `ctypes` (`python/atlantico.py`) para Pititinga-1 e Sardinha-1.

Usa apenas a stdlib (`unittest`). Os testes que carregam pesos reais sao pulados
automaticamente quando `../dist/pititinga-1` ou `../dist/sardinha-1` nao estao presentes.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CRATE_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import atlantico  # noqa: E402
from atlantico import (  # noqa: E402
    ATLANTICO_ERR_INVALID_ARG,
    ATLANTICO_ERR_LOAD,
    AtlanticoError,
    AtlanticoModel,
    MODE_NAMES,
    ROUTE_MAP,
    find_library,
)


def l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def l2_slice(v: list[float], dim: int) -> list[float]:
    s = v[:dim]
    n = l2_norm(s)
    return [x / n for x in s] if n > 0.0 else s


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (l2_norm(a) * l2_norm(b))


class TestAtlanticoPythonStatic(unittest.TestCase):
    def test_bindings_and_validation(self) -> None:
        self.assertEqual(MODE_NAMES[0], "encoder")
        self.assertEqual(MODE_NAMES[1], "static")
        self.assertEqual(MODE_NAMES[2], "static-dan")
        self.assertEqual(MODE_NAMES[3], "static-sparse")
        self.assertEqual(ROUTE_MAP["document"], 1)
        self.assertEqual(ROUTE_MAP["query"], 2)

        lib_path = find_library()
        lib = atlantico._bind_library(lib_path)
        self.assertEqual(int(lib.atlantico_abi_version()), atlantico.ABI_VERSION)
        self.assertEqual(int(lib.atlantico_model_mode(None)), 0)

        with self.assertRaises(AtlanticoError) as ctx:
            AtlanticoModel("/caminho/inexistente/atlantico")
        self.assertEqual(ctx.exception.code, ATLANTICO_ERR_LOAD)

        with self.assertRaises(AtlanticoError) as ctx:
            AtlanticoModel(".", device="tpu")
        self.assertEqual(ctx.exception.code, ATLANTICO_ERR_INVALID_ARG)

    def test_pititinga_static_sdk(self) -> None:
        model_dir = CRATE_ROOT / "../dist/pititinga-1"
        if not (model_dir / "atlantico.json").is_file():
            self.skipTest(f"{model_dir} ausente")

        fixture = CRATE_ROOT / "tests/data/static_parity.jsonl"
        cases = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
        non_empty = [c for c in cases if c["text"]]

        with AtlanticoModel(model_dir, threads=2) as m:
            self.assertEqual(m.mode, "static")
            self.assertEqual(m.hidden_size, 384)
            self.assertEqual(m.max_seq_len, 8192)
            self.assertFalse(m.has_rerank_head)
            self.assertGreater(m.weight_bytes, 0)
            self.assertEqual(m.device_name, "cpu")

            texts = [c["text"] for c in non_empty]
            vecs, toks = m.embed(texts, return_tokens=True)
            self.assertEqual(len(vecs), len(texts))
            self.assertGreater(toks, 0)
            for vec, case in zip(vecs, non_empty):
                self.assertEqual(len(vec), 384)
                self.assertLess(abs(l2_norm(vec) - 1.0), 1e-5)
                self.assertGreater(cosine(vec, case["embedding"]), 0.9999)

            single = m.embed_one(texts[0])
            self.assertGreater(cosine(single, vecs[0]), 0.999999)

            with self.assertRaises(AtlanticoError):
                m.embed(texts[:1], route="query")
            with self.assertRaises(AtlanticoError):
                m.embed(texts[:1], dimensions=128)
            with self.assertRaises(AtlanticoError):
                m.rerank_scores("query", texts[:2])

    def test_sardinha_static_dan_sdk(self) -> None:
        model_dir = CRATE_ROOT / "../dist/sardinha-1"
        if not (model_dir / "atlantico.json").is_file():
            self.skipTest(f"{model_dir} ausente")

        fixture = CRATE_ROOT / "tests/data/static_dan_parity.jsonl"
        cases = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
        texts = [c["text"] for c in cases]

        with AtlanticoModel(model_dir, threads=2) as m:
            self.assertEqual(m.mode, "static-dan")
            self.assertEqual(m.hidden_size, 768)
            self.assertEqual(m.max_seq_len, 8192)
            self.assertFalse(m.has_rerank_head)
            self.assertGreater(m.weight_bytes, 0)
            self.assertEqual(m.device_name, "cpu")

            default_vecs = m.embed(texts)
            doc_vecs, doc_toks = m.embed(texts, route="document", return_tokens=True)
            qry_vecs, qry_toks = m.embed(texts, route="query", return_tokens=True)
            self.assertEqual(doc_toks, qry_toks)
            self.assertGreater(doc_toks, 0)

            for dv_def, dv, qv in zip(default_vecs, doc_vecs, qry_vecs):
                self.assertLess(max(abs(a - b) for a, b in zip(dv_def, dv)), 1e-6)
                self.assertGreater(max(abs(a - b) for a, b in zip(dv, qv)), 1e-2)

            for dim in (768, 512, 384, 256):
                d_mrl = m.embed(texts, route="document", dimensions=dim)
                q_mrl = m.embed(texts, route="query", dimensions=dim)
                for i, case in enumerate(cases):
                    self.assertEqual(len(d_mrl[i]), dim)
                    self.assertEqual(len(q_mrl[i]), dim)
                    self.assertLess(abs(l2_norm(d_mrl[i]) - 1.0), 1e-5)
                    self.assertLess(abs(l2_norm(q_mrl[i]) - 1.0), 1e-5)
                    self.assertGreater(cosine(d_mrl[i], l2_slice(case["document"], dim)), 0.999)
                    self.assertGreater(cosine(q_mrl[i], l2_slice(case["query"], dim)), 0.999)

            q_one = m.embed_one(texts[1], route="query", dimensions=256)
            self.assertEqual(len(q_one), 256)
            self.assertLess(abs(l2_norm(q_one) - 1.0), 1e-5)

            with self.assertRaises(AtlanticoError):
                m.embed(texts[:1], route="passage")
            with self.assertRaises(AtlanticoError):
                m.embed(texts[:1], dimensions=128)
            with self.assertRaises(AtlanticoError):
                m.rerank_scores("query", texts[:2])

    def test_ambore_static_sparse_sdk(self) -> None:
        model_dir = CRATE_ROOT / "../dist/ambore-1"
        if not (model_dir / "atlantico.json").is_file():
            self.skipTest(f"{model_dir} ausente")

        fixture = CRATE_ROOT / "tests/data/static_sparse_parity.jsonl"
        cases = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]

        with AtlanticoModel(model_dir, threads=2) as m:
            self.assertEqual(m.mode, "static-sparse")
            self.assertEqual(m.hidden_size, 32768)
            self.assertEqual(m.max_seq_len, 2048)
            self.assertFalse(m.has_rerank_head)
            self.assertGreater(m.weight_bytes, 0)

            for case in cases:
                d_idx, d_val = m.embed_sparse(case["text"], route="document")
                q_idx, q_val = m.embed_sparse(case["text"], route="query")
                self.assertEqual(d_idx, case["doc_indices"])
                self.assertEqual(q_idx, case["qry_indices"])
                for a, b in zip(d_val, case["doc_values"]):
                    self.assertLess(abs(a - b), 1e-5)
                for a, b in zip(q_val, case["qry_values"]):
                    self.assertLess(abs(a - b), 1e-5)

            with self.assertRaises(AtlanticoError):
                m.embed(["teste"])

    def test_find_library_resolves_release_package_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_dir = root / "python"
            py_dir.mkdir()
            fake_lib = root / atlantico._lib_filename()
            fake_lib.write_bytes(b"")

            old_file = atlantico.__file__
            old_env = os.environ.pop("ATLANTICO_RT_LIB", None)
            try:
                atlantico.__file__ = str(py_dir / "atlantico.py")
                self.assertEqual(find_library().resolve(), fake_lib.resolve())
            finally:
                atlantico.__file__ = old_file
                if old_env is not None:
                    os.environ["ATLANTICO_RT_LIB"] = old_env

    def test_demo_ambore_index_and_rrf(self) -> None:
        import demo_ambore  # noqa: E402

        inv = demo_ambore.InvertedIndex()
        inv.add(0, [2, 5], [1.5, 0.5])
        inv.add(1, [2, 9], [0.4, 2.0])
        self.assertAlmostEqual(inv.avg_nnz, 2.0)

        hits = inv.search([2, 9], [1.0, 1.0])
        self.assertEqual([doc_id for doc_id, _ in hits], [1, 0])
        self.assertAlmostEqual(hits[0][1], 2.4)
        self.assertAlmostEqual(hits[1][1], 1.5)
        self.assertEqual(inv.search([999], [1.0]), [])

        fused = demo_ambore.rrf_fuse(([0, 1], [1, 0]), k=60)
        self.assertEqual([doc_id for doc_id, _ in fused], [0, 1])
        self.assertAlmostEqual(fused[0][1], (1.0 / 61.0) + (1.0 / 62.0))
        self.assertAlmostEqual(fused[0][1], fused[1][1])


if __name__ == "__main__":
    unittest.main()
