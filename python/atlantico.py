"""SDK Python fino (ctypes, apenas stdlib) para o motor de inferencia atlantico.

Zero dependencia de PyTorch, NumPy ou transformers. Carrega `libatlantico.{dylib,so,dll}`
e expoe embeddings esparsos (`static-sparse`), embeddings densos (`mean + L2`) e reranking.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ABI_VERSION = 1

ATLANTICO_OK = 0
ATLANTICO_ERR_NULL = 1
ATLANTICO_ERR_INVALID_ARG = 2
ATLANTICO_ERR_LOAD = 3
ATLANTICO_ERR_RUNTIME = 4
ATLANTICO_ERR_BUFFER_TOO_SMALL = 5
ATLANTICO_ERR_PANIC = 6

DTYPE_MAP: dict[str, int] = {
    "f32": 0,
    "fp32": 0,
    "f16": 1,
    "fp16": 1,
    "q8": 2,
    "q8_0": 2,
    "int8": 2,
}

DEVICE_MAP: dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "metal": 2,
    "mps": 2,
    "vulkan": 3,
    "vk": 3,
}

ROUTE_MAP: dict[str, int] = {
    "default": 0,
    "document": 1,
    "doc": 1,
    "query": 2,
    "q": 2,
}

MODE_NAMES: dict[int, str] = {
    0: "encoder",
    1: "static",
    2: "static-dan",
    3: "static-sparse",
}


class AtlanticoError(RuntimeError):
    """Erro retornado pela C ABI do atlantico."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libatlantico.dylib"
    if sys.platform == "win32":
        return "atlantico.dll"
    return "libatlantico.so"


def find_library(lib_path: str | os.PathLike[str] | None = None) -> Path:
    """Localiza a biblioteca compartilhada `libatlantico`."""
    candidates: list[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("ATLANTICO_RT_LIB")
    if env_path:
        candidates.append(Path(env_path))

    fname = _lib_filename()
    here = Path(__file__).resolve().parent
    crate_root = here.parent
    candidates.extend(
        [
            here / fname,
            crate_root / fname,
            crate_root / "target" / "release" / fname,
            crate_root / "target" / "debug" / fname,
        ]
    )

    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"{fname} nao encontrada (buscado em: {searched}). "
        "Compile com: cargo build --release --manifest-path atlantico/Cargo.toml"
    )


def _bind_library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))

    lib.atlantico_abi_version.argtypes = []
    lib.atlantico_abi_version.restype = ctypes.c_uint32

    lib.atlantico_last_error.argtypes = []
    lib.atlantico_last_error.restype = ctypes.c_char_p

    lib.atlantico_load.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.atlantico_load.restype = ctypes.c_void_p

    lib.atlantico_load_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.atlantico_load_ex.restype = ctypes.c_void_p

    lib.atlantico_free.argtypes = [ctypes.c_void_p]
    lib.atlantico_free.restype = None

    for fn in (
        lib.atlantico_model_mode,
        lib.atlantico_hidden_size,
        lib.atlantico_max_seq_len,
        lib.atlantico_has_rerank_head,
    ):
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_uint32

    lib.atlantico_weight_bytes.argtypes = [ctypes.c_void_p]
    lib.atlantico_weight_bytes.restype = ctypes.c_uint64

    lib.atlantico_device_name.argtypes = [ctypes.c_void_p]
    lib.atlantico_device_name.restype = ctypes.c_char_p

    lib.atlantico_embed_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.atlantico_embed_batch.restype = ctypes.c_int32

    lib.atlantico_embed_batch_routed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.atlantico_embed_batch_routed.restype = ctypes.c_int32

    lib.atlantico_embed_sparse.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.atlantico_embed_sparse.restype = ctypes.c_int32

    lib.atlantico_rerank.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.atlantico_rerank.restype = ctypes.c_int32

    ver = int(lib.atlantico_abi_version())
    if ver != ABI_VERSION:
        raise AtlanticoError(
            f"ABI incompativel em {path}: biblioteca v{ver}, SDK espera v{ABI_VERSION}"
        )
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.atlantico_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


class AtlanticoModel:
    """Wrapper fino sobre `atlantico_handle_t` (C ABI v1)."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        dtype: str | None = None,
        threads: int = 0,
        lib_path: str | os.PathLike[str] | None = None,
        device: str = "cpu",
    ) -> None:
        dev_key = device.strip().lower()
        if dev_key not in DEVICE_MAP:
            valid = ", ".join(sorted(DEVICE_MAP))
            raise AtlanticoError(
                f"device invalido `{device}` (validos: {valid})", ATLANTICO_ERR_INVALID_ARG
            )
        if dtype is None:
            key = "f16" if dev_key in ("metal", "mps", "vulkan", "vk") else "q8"
        else:
            key = dtype.strip().lower()
        if key not in DTYPE_MAP:
            valid = ", ".join(sorted(DTYPE_MAP))
            raise AtlanticoError(f"dtype invalido `{dtype}` (validos: {valid})", ATLANTICO_ERR_INVALID_ARG)
        if threads < 0:
            raise AtlanticoError(f"threads deve ser >= 0 (recebido {threads})", ATLANTICO_ERR_INVALID_ARG)

        self._lib_path = find_library(lib_path)
        self._lib = _bind_library(self._lib_path)
        self._model_dir = Path(model_dir)
        self._dtype = key
        self._device = dev_key
        self._handle: int | None = None

        ptr = self._lib.atlantico_load_ex(
            os.fspath(self._model_dir).encode("utf-8"),
            ctypes.c_uint32(DTYPE_MAP[key]),
            ctypes.c_uint32(threads),
            ctypes.c_uint32(DEVICE_MAP[dev_key]),
        )
        if not ptr:
            msg = _last_error(self._lib) or f"falha ao carregar {self._model_dir}"
            raise AtlanticoError(msg, ATLANTICO_ERR_LOAD)
        self._handle = int(ptr)

    def _require_handle(self) -> int:
        if not self._handle:
            raise AtlanticoError("AtlanticoModel ja foi fechado", ATLANTICO_ERR_NULL)
        return self._handle

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            self._handle = None
            lib.atlantico_free(ctypes.c_void_p(handle))

    def __enter__(self) -> AtlanticoModel:
        self._require_handle()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def abi_version(self) -> int:
        return int(self._lib.atlantico_abi_version())

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def mode(self) -> str:
        code = int(self._lib.atlantico_model_mode(ctypes.c_void_p(self._require_handle())))
        return MODE_NAMES.get(code, f"unknown({code})")

    @property
    def hidden_size(self) -> int:
        return int(self._lib.atlantico_hidden_size(ctypes.c_void_p(self._require_handle())))

    @property
    def max_seq_len(self) -> int:
        return int(self._lib.atlantico_max_seq_len(ctypes.c_void_p(self._require_handle())))

    @property
    def has_rerank_head(self) -> bool:
        return bool(self._lib.atlantico_has_rerank_head(ctypes.c_void_p(self._require_handle())))

    @property
    def weight_bytes(self) -> int:
        return int(self._lib.atlantico_weight_bytes(ctypes.c_void_p(self._require_handle())))

    @property
    def device_name(self) -> str:
        raw = self._lib.atlantico_device_name(ctypes.c_void_p(self._require_handle()))
        return raw.decode("utf-8", errors="replace") if raw else ""

    def embed(
        self,
        texts: str | Sequence[str],
        *,
        route: str | None = None,
        dimensions: int | None = None,
        max_len: int = 0,
        return_tokens: bool = False,
    ) -> list[list[float]] | tuple[list[list[float]], int]:
        """Gera embeddings `mean + L2` (com `route` e truncamento MRL opcionais)."""
        handle = self._require_handle()
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            raise AtlanticoError("texts nao pode ser vazio", ATLANTICO_ERR_INVALID_ARG)
        if max_len < 0:
            raise AtlanticoError("max_len deve ser >= 0", ATLANTICO_ERR_INVALID_ARG)

        if route is None:
            route_code = 0
        else:
            rkey = route.strip().lower()
            if rkey not in ROUTE_MAP:
                valid = ", ".join(sorted(ROUTE_MAP))
                raise AtlanticoError(
                    f"route invalida `{route}` (validas: {valid})",
                    ATLANTICO_ERR_INVALID_ARG,
                )
            route_code = ROUTE_MAP[rkey]

        hs = self.hidden_size
        if dimensions is None:
            mrl_dim = 0
            out_dim = hs
        else:
            if dimensions <= 0:
                raise AtlanticoError(
                    f"dimensions deve ser >= 1 (recebido {dimensions})",
                    ATLANTICO_ERR_INVALID_ARG,
                )
            mrl_dim = int(dimensions)
            out_dim = min(mrl_dim, hs)

        encoded = [t.encode("utf-8") for t in items]
        c_texts = (ctypes.c_char_p * len(encoded))(*encoded)
        cap = len(encoded) * out_dim
        out_buf = (ctypes.c_float * cap)()
        total_tokens = ctypes.c_uint64(0)

        rc = int(
            self._lib.atlantico_embed_batch_routed(
                ctypes.c_void_p(handle),
                c_texts,
                len(encoded),
                ctypes.c_uint32(route_code),
                ctypes.c_uint32(mrl_dim),
                ctypes.c_uint32(max_len),
                out_buf,
                cap,
                ctypes.byref(total_tokens),
            )
        )
        if rc != ATLANTICO_OK:
            raise AtlanticoError(_last_error(self._lib) or f"erro C ABI {rc}", rc)

        flat = out_buf[:]
        vectors = [flat[i * out_dim : (i + 1) * out_dim] for i in range(len(encoded))]
        if return_tokens:
            return vectors, int(total_tokens.value)
        return vectors

    def embed_one(
        self,
        text: str,
        *,
        route: str | None = None,
        dimensions: int | None = None,
        max_len: int = 0,
    ) -> list[float]:
        """Atalho para embutir um unico texto."""
        result = self.embed([text], route=route, dimensions=dimensions, max_len=max_len)
        assert isinstance(result, list)
        return result[0]

    def embed_sparse(
        self,
        text: str,
        *,
        route: str | None = None,
        max_len: int = 0,
        return_tokens: bool = False,
    ) -> tuple[list[int], list[float]] | tuple[list[int], list[float], int]:
        """Gera embedding esparso canonico `(indices, values)` para modelos `static-sparse`."""
        handle = self._require_handle()
        if max_len < 0:
            raise AtlanticoError("max_len deve ser >= 0", ATLANTICO_ERR_INVALID_ARG)
        if route is None:
            route_code = 0
        else:
            rkey = route.strip().lower()
            if rkey not in ROUTE_MAP:
                valid = ", ".join(sorted(ROUTE_MAP))
                raise AtlanticoError(
                    f"route invalida `{route}` (validas: {valid})", ATLANTICO_ERR_INVALID_ARG
                )
            route_code = ROUTE_MAP[rkey]

        c_text = text.encode("utf-8")
        out_nnz = ctypes.c_size_t(0)
        total_tokens = ctypes.c_uint64(0)
        cap = 512
        idx_buf = (ctypes.c_uint32 * cap)()
        val_buf = (ctypes.c_float * cap)()

        rc = int(
            self._lib.atlantico_embed_sparse(
                ctypes.c_void_p(handle),
                c_text,
                ctypes.c_uint32(route_code),
                ctypes.c_uint32(max_len),
                idx_buf,
                val_buf,
                cap,
                ctypes.byref(out_nnz),
                ctypes.byref(total_tokens),
            )
        )
        if rc == ATLANTICO_ERR_BUFFER_TOO_SMALL:
            cap = int(out_nnz.value)
            idx_buf = (ctypes.c_uint32 * cap)()
            val_buf = (ctypes.c_float * cap)()
            rc = int(
                self._lib.atlantico_embed_sparse(
                    ctypes.c_void_p(handle),
                    c_text,
                    ctypes.c_uint32(route_code),
                    ctypes.c_uint32(max_len),
                    idx_buf,
                    val_buf,
                    cap,
                    ctypes.byref(out_nnz),
                    ctypes.byref(total_tokens),
                )
            )
        if rc != ATLANTICO_OK:
            raise AtlanticoError(_last_error(self._lib) or f"erro C ABI {rc}", rc)

        n = int(out_nnz.value)
        indices = [int(idx_buf[i]) for i in range(n)]
        values = [float(val_buf[i]) for i in range(n)]
        if return_tokens:
            return indices, values, int(total_tokens.value)
        return indices, values

    def rerank_scores(
        self,
        query: str,
        documents: Sequence[str],
        *,
        max_len: int = 0,
        return_tokens: bool = False,
    ) -> list[float] | tuple[list[float], int]:
        """Calcula scores de relevancia na mesma ordem de `documents`."""
        handle = self._require_handle()
        docs = list(documents)
        if not docs:
            raise AtlanticoError("documents nao pode ser vazio", ATLANTICO_ERR_INVALID_ARG)
        if max_len < 0:
            raise AtlanticoError("max_len deve ser >= 0", ATLANTICO_ERR_INVALID_ARG)

        c_query = query.encode("utf-8")
        encoded_docs = [d.encode("utf-8") for d in docs]
        c_docs = (ctypes.c_char_p * len(encoded_docs))(*encoded_docs)
        out_scores = (ctypes.c_float * len(encoded_docs))()
        total_tokens = ctypes.c_uint64(0)

        rc = int(
            self._lib.atlantico_rerank(
                ctypes.c_void_p(handle),
                c_query,
                c_docs,
                len(encoded_docs),
                ctypes.c_uint32(max_len),
                out_scores,
                len(encoded_docs),
                ctypes.byref(total_tokens),
            )
        )
        if rc != ATLANTICO_OK:
            raise AtlanticoError(_last_error(self._lib) or f"erro C ABI {rc}", rc)

        scores = [float(s) for s in out_scores]
        if return_tokens:
            return scores, int(total_tokens.value)
        return scores

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        max_len: int = 0,
        top_n: int | None = None,
        return_documents: bool = False,
    ) -> list[dict[str, Any]]:
        """Retorna documentos ordenados por `relevance_score` decrescente."""
        docs = list(documents)
        if top_n is not None and top_n <= 0:
            raise AtlanticoError(f"top_n deve ser >= 1 (recebido {top_n})", ATLANTICO_ERR_INVALID_ARG)
        scores = self.rerank_scores(query, docs, max_len=max_len)
        assert isinstance(scores, list)
        ranked = sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))
        if top_n is not None:
            ranked = ranked[:top_n]
        results: list[dict[str, Any]] = []
        for idx, score in ranked:
            item: dict[str, Any] = {"index": idx, "relevance_score": score}
            if return_documents:
                item["document"] = {"text": docs[idx]}
            results.append(item)
        return results


REGION_GLOBAL = 1 << 0
REGION_BR = 1 << 1
REGION_ES_LATAM = 1 << 2
REGION_LATAM = REGION_GLOBAL | REGION_BR | REGION_ES_LATAM

REDACT_PROFILE_MAP: dict[str, int] = {"strict": 0, "balanced": 1}


class AtlanticoRedactModel:
    """Wrapper fino sobre `atlantico_redact_t` para modelos de redacao PII (ex.: Tatui-1)."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        threads: int = 0,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if threads < 0:
            raise AtlanticoError(f"threads deve ser >= 0 (recebido {threads})", ATLANTICO_ERR_INVALID_ARG)
        self._lib_path = find_library(lib_path)
        lib = ctypes.CDLL(os.fspath(self._lib_path))
        lib.atlantico_last_error.restype = ctypes.c_char_p
        lib.atlantico_last_error.argtypes = []
        lib.atlantico_redact_load.restype = ctypes.c_void_p
        lib.atlantico_redact_load.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.atlantico_redact_free.restype = None
        lib.atlantico_redact_free.argtypes = [ctypes.c_void_p]
        lib.atlantico_redact_weight_bytes.restype = ctypes.c_size_t
        lib.atlantico_redact_weight_bytes.argtypes = [ctypes.c_void_p]
        lib.atlantico_redact_json.restype = ctypes.c_int32
        lib.atlantico_redact_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib = lib
        self._model_dir = Path(model_dir)
        ptr = lib.atlantico_redact_load(os.fspath(self._model_dir).encode("utf-8"), ctypes.c_uint32(threads))
        if not ptr:
            raise AtlanticoError(_last_error(lib) or f"falha ao carregar {self._model_dir}", ATLANTICO_ERR_LOAD)
        self._handle: int | None = int(ptr)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            self._handle = None
            lib.atlantico_redact_free(ctypes.c_void_p(handle))

    def __enter__(self) -> AtlanticoRedactModel:
        if not self._handle:
            raise AtlanticoError("AtlanticoRedactModel ja foi fechado", ATLANTICO_ERR_NULL)
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def weight_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.atlantico_redact_weight_bytes(ctypes.c_void_p(self._handle)))

    def redact(
        self,
        text: str,
        *,
        profile: str = "strict",
        regions: int = REGION_LATAM,
        include_unmasked: bool = False,
        use_calibration: bool = True,
    ) -> dict[str, Any]:
        """Executa deteccao e mascaramento reversivel de PII e retorna JSON `atlantico-redact/1.0`."""
        if not self._handle:
            raise AtlanticoError("AtlanticoRedactModel ja foi fechado", ATLANTICO_ERR_NULL)
        prof_key = profile.strip().lower()
        if prof_key not in REDACT_PROFILE_MAP:
            raise AtlanticoError(f"profile invalido: {profile!r} (use strict ou balanced)", ATLANTICO_ERR_INVALID_ARG)
        tb = text.encode("utf-8")
        out_len = ctypes.c_size_t(0)
        rc = int(
            self._lib.atlantico_redact_json(
                ctypes.c_void_p(self._handle),
                tb,
                ctypes.c_uint32(REDACT_PROFILE_MAP[prof_key]),
                ctypes.c_uint32(regions),
                ctypes.c_uint32(1 if include_unmasked else 0),
                ctypes.c_uint32(1 if use_calibration else 0),
                None,
                0,
                ctypes.byref(out_len),
            )
        )
        if rc not in (ATLANTICO_OK, ATLANTICO_ERR_BUFFER_TOO_SMALL):
            raise AtlanticoError(_last_error(self._lib) or f"erro C ABI {rc}", rc)
        cap = max(1, int(out_len.value))
        buf = ctypes.create_string_buffer(cap)
        rc2 = int(
            self._lib.atlantico_redact_json(
                ctypes.c_void_p(self._handle),
                tb,
                ctypes.c_uint32(REDACT_PROFILE_MAP[prof_key]),
                ctypes.c_uint32(regions),
                ctypes.c_uint32(1 if include_unmasked else 0),
                ctypes.c_uint32(1 if use_calibration else 0),
                ctypes.byref(buf),
                cap,
                ctypes.byref(out_len),
            )
        )
        if rc2 != ATLANTICO_OK:
            raise AtlanticoError(_last_error(self._lib) or f"erro C ABI {rc2}", rc2)
        return json.loads(buf.raw[: int(out_len.value)].decode("utf-8"))


__all__ = [
    "ABI_VERSION",
    "DEVICE_MAP",
    "DTYPE_MAP",
    "ROUTE_MAP",
    "MODE_NAMES",
    "ATLANTICO_OK",
    "ATLANTICO_ERR_NULL",
    "ATLANTICO_ERR_INVALID_ARG",
    "ATLANTICO_ERR_LOAD",
    "ATLANTICO_ERR_RUNTIME",
    "ATLANTICO_ERR_BUFFER_TOO_SMALL",
    "ATLANTICO_ERR_PANIC",
    "AtlanticoError",
    "AtlanticoModel",
    "AtlanticoRedactModel",
    "REDACT_PROFILE_MAP",
    "REGION_LATAM",
    "REGION_ES_LATAM",
    "REGION_BR",
    "REGION_GLOBAL",
    "find_library",
]
