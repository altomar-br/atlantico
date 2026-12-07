"""Demo minimo de busca esparsa (Ambore-1) e hibrida RRF (+ Pititinga-1) no Atlantico.

Usa somente a biblioteca padrao do Python e `atlantico.py` (sem PyTorch ou NumPy).
Exemplo:
  python3 python/demo_ambore.py --sparse ./ambore-1
  python3 python/demo_ambore.py --sparse ./ambore-1 --dense ./pititinga-1
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from atlantico import AtlanticoModel  # noqa: E402

DEFAULT_DOCS: tuple[str, ...] = (
    "A Lei 14.133/2021 define limites atualizados para dispensa de licitação por baixo valor em obras, serviços e compras da administração pública.",
    "O Banco Central regulamenta o Mecanismo Especial de Devolução (MED) do Pix para bloquear e devolver recursos em casos comprovados de fraude ou golpe.",
    "Na substituição tributária do ICMS, a base de cálculo considera a margem de valor agregado definida em protocolo estadual ou o preço final ao consumidor.",
    "A Lei Geral de Proteção de Dados (LGPD) exige base legal explícita para o tratamento de dados pessoais e notificação de incidentes relevantes à ANPD.",
    "O Sistema Único de Saúde (SUS) organiza o atendimento em níveis de atenção primária, média e alta complexidade com financiamento tripartite.",
    "O Tribunal de Contas da União analisa a regularidade de aditivos contratuais, exigindo justificativa técnica e respeito aos limites de acréscimo previstos em lei.",
    "O empregador deve recolher mensalmente o FGTS correspondente a 8% da remuneração do trabalhador em conta vinculada na Caixa Econômica Federal.",
    "O IBGE apura o IPCA como índice oficial de inflação no Brasil, acompanhando a variação de preços de uma cesta de consumo das famílias.",
    "A ANEEL estabelece regras de compensação de energia elétrica para geração distribuída, incluindo microgeração solar conectada à rede.",
    "O licenciamento ambiental de empreendimentos com potencial poluidor depende de estudos de impacto e condicionantes fiscalizadas pelos órgãos competentes.",
)

DEFAULT_QUERIES: tuple[str, ...] = (
    "dispensa de licitação por valor na nova lei",
    "regras de devolução de fraude no Pix",
    "base de cálculo do ICMS na substituição tributária",
)


class InvertedIndex:
    """Indice invertido minimo em memoria sobre vetores esparsos canonicos."""

    def __init__(self) -> None:
        self._postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self._num_docs = 0
        self._total_nnz = 0

    def add(self, doc_id: int, indices: Sequence[int], values: Sequence[float]) -> None:
        for term_id, weight in zip(indices, values):
            if weight != 0.0:
                self._postings[term_id].append((doc_id, weight))
                self._total_nnz += 1
        self._num_docs += 1

    @property
    def avg_nnz(self) -> float:
        return (self._total_nnz / self._num_docs) if self._num_docs else 0.0

    def search(self, q_indices: Sequence[int], q_values: Sequence[float]) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term_id, q_weight in zip(q_indices, q_values):
            postings = self._postings.get(term_id)
            if postings is None:
                continue
            for doc_id, d_weight in postings:
                scores[doc_id] += q_weight * d_weight
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def dot_dense(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion (1-indexed, deterministico)."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reproducao rapida de busca esparsa (Ambore-1) e hibrida RRF no Atlantico."
    )
    p.add_argument("--sparse", required=True, help="Diretorio do modelo Ambore-1 (static-sparse-v1)")
    p.add_argument("--dense", default=None, help="Diretorio opcional de modelo denso (ex.: Pititinga-1)")
    p.add_argument("--query", action="append", default=None, help="Consulta PT-BR (pode repetir a flag)")
    p.add_argument("--top-k", type=int, default=3, help="Quantidade de resultados exibidos (padrao: 3)")
    p.add_argument("--threads", type=int, default=0, help="Threads CPU (0 = automatico)")
    p.add_argument("--lib", default=None, help="Caminho opcional da biblioteca libatlantico")
    return p.parse_args(argv)


def _format_snippet(text: str, limit: int = 88) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.top_k <= 0:
        print("erro: --top-k deve ser >= 1", file=sys.stderr)
        return 2

    docs = DEFAULT_DOCS
    queries = tuple(args.query) if args.query else DEFAULT_QUERIES

    t0 = time.perf_counter()
    sparse_model = AtlanticoModel(args.sparse, threads=args.threads, lib_path=args.lib)
    sparse_load_ms = (time.perf_counter() - t0) * 1000.0
    if sparse_model.mode != "static-sparse":
        sparse_model.close()
        print(
            f"erro: --sparse espera modelo static-sparse, recebido `{sparse_model.mode}`",
            file=sys.stderr,
        )
        return 2

    dense_model: AtlanticoModel | None = None
    dense_load_ms = 0.0
    if args.dense:
        t0 = time.perf_counter()
        dense_model = AtlanticoModel(args.dense, threads=args.threads, lib_path=args.lib)
        dense_load_ms = (time.perf_counter() - t0) * 1000.0
        if dense_model.mode == "static-sparse":
            dense_model.close()
            sparse_model.close()
            print("erro: --dense espera modelo denso, recebido `static-sparse`", file=sys.stderr)
            return 2

    try:
        print(
            f"[sparse] dir={args.sparse} mode={sparse_model.mode} "
            f"peso={sparse_model.weight_bytes / 1e6:.2f} MB load={sparse_load_ms:.1f} ms"
        )
        t_idx = time.perf_counter()
        inv = InvertedIndex()
        for doc_id, text in enumerate(docs):
            idx, val = sparse_model.embed_sparse(text, route="document")
            inv.add(doc_id, idx, val)
        sparse_idx_ms = (time.perf_counter() - t_idx) * 1000.0
        print(
            f"[index-sparse] docs={len(docs)} tempo={sparse_idx_ms:.3f} ms "
            f"avg_nnz={inv.avg_nnz:.1f} ({len(docs) / max(sparse_idx_ms / 1000.0, 1e-9):.0f} docs/s)"
        )

        dense_vecs: list[list[float]] = []
        if dense_model is not None:
            print(
                f"[dense]  dir={args.dense} mode={dense_model.mode} dim={dense_model.hidden_size} "
                f"peso={dense_model.weight_bytes / 1e6:.2f} MB load={dense_load_ms:.1f} ms"
            )
            t_d = time.perf_counter()
            dense_vecs = dense_model.embed(docs)
            dense_idx_ms = (time.perf_counter() - t_d) * 1000.0
            print(f"[index-dense]  docs={len(docs)} tempo={dense_idx_ms:.3f} ms")

        for q in queries:
            tq = time.perf_counter()
            q_idx, q_val = sparse_model.embed_sparse(q, route="query")
            sparse_hits = inv.search(q_idx, q_val)
            sparse_us = (time.perf_counter() - tq) * 1e6

            print(f"\nConsulta: {q}")
            print(f"  Esparso (Ambore-1, {sparse_us:.1f} us):")
            for rank, (doc_id, score) in enumerate(sparse_hits[: args.top_k], start=1):
                print(f"    {rank}. [{score:6.3f}] doc#{doc_id}: {_format_snippet(docs[doc_id])}")

            if dense_model is not None:
                td = time.perf_counter()
                q_vec = dense_model.embed_one(q)
                dense_hits = sorted(
                    ((doc_id, dot_dense(q_vec, d_vec)) for doc_id, d_vec in enumerate(dense_vecs)),
                    key=lambda item: (-item[1], item[0]),
                )
                fused = rrf_fuse(
                    ([doc_id for doc_id, _ in sparse_hits], [doc_id for doc_id, _ in dense_hits])
                )
                hybrid_us = (time.perf_counter() - td) * 1e6 + sparse_us
                print(f"  Hibrido RRF (Ambore-1 + denso, {hybrid_us:.1f} us total):")
                for rank, (doc_id, score) in enumerate(fused[: args.top_k], start=1):
                    print(f"    {rank}. [{score:6.4f}] doc#{doc_id}: {_format_snippet(docs[doc_id])}")
    finally:
        sparse_model.close()
        if dense_model is not None:
            dense_model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
