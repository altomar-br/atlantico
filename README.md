# Atlântico

Runtime nativo do altomar para inferência local de embeddings e reranking em português, sem Python nem PyTorch no caminho de execução. Implementado em Rust (única dependência de crate: `unicode-normalization`), com CPU SIMD (`NEON`/`i8mm`/`dotprod` e `AVX2`/`FMA`), Metal FP16 e Vulkan FP16.

## Modelos suportados

- **Pititinga-1 (`static-embedding-v1`):** estático linear, 12,6M parâmetros, 384d, contexto até 8.192 tokens, CPU (`F32`, `int8` 12,7 MB, `int4` 6,4 MB, `int2` pesquisa).
- **Sardinha-1 (`static-dan-v1`):** Static-DAN neural assimétrico, 29,3M parâmetros, 768d, MRL (`768/512/384/256`), rotas `document` e `query`, contexto até 8.192 tokens, CPU (`int8` 29,5 MB).
- **Parati-1 (`atlantico-encoder-v1`):** bi-encoder e cross-encoder reranker (60,9M e 126M), contexto até 8.192 tokens, CPU `Q8_0`, Metal FP16 e Vulkan FP16.
- Modelos disponíveis em https://huggingface.co/altomar-br.

## Interfaces

- **CLI (`atlantico`):** `info`, `embed` (`--route`, `--dim`, `--max-len`, `--threads`), `rerank`, `serve`.
- **HTTP/1.1 Keep-Alive (compatível com OpenAI):** `GET /health`, `GET /v1/models`, `POST /v1/embeddings` (`input`, `route`, `dimensions`, `encoding_format: "float" | "base64"`), `POST /v1/rerank`.
- **C ABI v1 (`include/atlantico.h`):** biblioteca compartilhada e estática (`libatlantico.{so,dylib}` / `atlantico.dll`), autodetecção de encoder/static/static-dan, `atlantico_embed_batch_routed` com escrita direta no buffer `float *` do chamador.
- **SDK Python `ctypes` (`python/atlantico.py`):** somente stdlib Python (sem PyTorch ou NumPy), suportando `Pititinga-1`, `Sardinha-1` (`route`, `dimensions`) e `Parati-1`.

## Build

```bash
cargo build --release
```

## Uso rápido

```bash
# Inspecionar modelo
./target/release/atlantico info --model /caminho/para/sardinha-1

# Pititinga-1 (estático linear, 384d)
./target/release/atlantico embed --model /caminho/para/pititinga-1 "O IBGE calcula o IPCA em 12 meses."

# Sardinha-1 (rotas document/query e corte MRL)
./target/release/atlantico embed --model /caminho/para/sardinha-1 --route document "O Copom manteve a taxa Selic."
./target/release/atlantico embed --model /caminho/para/sardinha-1 --route query --dim 256 "Qual a taxa Selic?"

# Servidor HTTP/1.1 Keep-Alive (recomendado usar encoding_format="base64" em lotes)
./target/release/atlantico serve --port 8080 --embed-model /caminho/para/sardinha-1
```

Exemplo de requisição HTTP (use `"encoding_format": "base64"` para maior throughput em lotes):

```bash
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input":["Qual a taxa Selic?"],"route":"query","dimensions":256,"encoding_format":"base64"}'
```

Exemplo em Python (stdlib `ctypes`, sem PyTorch):

```python
from atlantico import AtlanticoModel

with AtlanticoModel("/caminho/para/sardinha-1", threads=4) as model:
    q = model.embed_one("Qual a taxa Selic?", route="query", dimensions=256)
    d = model.embed(["O Copom manteve a taxa Selic."], route="document", dimensions=256)
```

## Plataformas validadas no CI

- **macOS `arm64`** (Apple Silicon `NEON`/`dotprod`/`i8mm`, Metal FP16, Vulkan/MoltenVK)
- **Linux `x86_64`** (`AVX2`/`FMA`, Vulkan FP16)
- **Windows `x86_64`** (MSVC, `AVX2`/`FMA`, `atlantico.dll`, Vulkan FP16)

Notas para binários pré-compilados de release:
- **macOS:** sem assinatura Apple Developer, libere a quarentena após baixar com `xattr -dr com.apple.quarantine ./atlantico ./libatlantico.dylib`.
- **Linux `x86_64`:** compilado em Ubuntu 22.04 (`glibc >= 2.35`, compatível com Ubuntu 22.04+, Debian 12+ e RHEL 9+). CPUs sem `AVX2`/`FMA` caem automaticamente para o caminho escalar.

## Testes e benchmark

```bash
# Testes unitários e integrações rápidas
cargo test --lib
cargo test --test static_tokenizer --test tokenizer_parity --test static_parity --test static_dan_parity

# Smoke C11 da C ABI (Linux/macOS; em Windows use cl /std:c11 /utf-8 /W4 /WX)
cargo build --release --lib
cc -std=c11 -Wall -Wextra -Werror -I include tests/capi_c_smoke.c \
  -L target/release -latlantico -Wl,-rpath,@loader_path -lm -o target/release/capi_c_smoke
./target/release/capi_c_smoke

# SDK Python ctypes
python3 -m unittest -v python/test_static.py

# Benchmark modular static (perfis a, b, c ou all)
cargo run --release --example bench_static -- --model /caminho/para/sardinha-1 --profile all --threads 4
```

Os gates pesados do encoder (`forward_parity`, `q8_parity`, `gpu_parity`) são `#[ignore]` e requerem os pesos do `Parati-1`.

## Licença

Apache 2.0. Texto em `LICENSE-RUNTIME`; avisos de terceiros em `NOTICE` e `licenses/`.
