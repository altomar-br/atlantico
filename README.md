# Atlântico

Runtime nativo do altomar para inferência local de busca esparsa e embeddings em português brasileiro, sem Python nem PyTorch no caminho de execução. Implementado em Rust (única dependência de crate: `unicode-normalization`), com aceleração CPU SIMD (`NEON`/`i8mm`/`dotprod` em `aarch64` e `AVX2`/`FMA` em `x86_64`), C ABI v1 e biblioteca compartilhada pronta para integração.

## Modelos da Onda 1

- **Amboré-1 (`static-sparse-v1`, `altomar-br/ambore-1`):** recuperação esparsa estática PT-BR sem IDF nem stemmer externo, matriz CSR `32.768 × 32.768` (`136.062` entradas não nulas), `1,35 MB` (`1,29 MiB`) em disco, contexto até `2.048` tokens, rotas `document` e `query`. Marca `0,5397` nDCG@10 nas 6 tarefas de Retrieval do MTEB-BR (superando `BM25-PT` com `0,5376` em 4/6 tarefas).
- **Pititinga-1 (`static-embedding-v1`, `altomar-br/pititinga-1`):** embeddings estáticos densos PT-BR, `12,6M` parâmetros, `384d`, contexto até `8.192` tokens, quantização `int4` (`6,42 MB`), `int8` (`12,71 MB`) e `F32` (`50,3 MB`). Combinado ao `Amboré-1` por RRF (`50/50`, `7,77 MB` totais em disco), eleva o Retrieval do `Pititinga-1 int4` em `+3,91` pontos nas 6 tarefas do MTEB-BR (`0,4938 -> 0,5329`, sem regressão).
- **Tokenizadores nativos PT-BR:** `altomar-br/sururu-ptbr-32k` e `altomar-br/aratu-ptbr-49k`.
- Todos os artefatos públicos ficam em https://huggingface.co/altomar-br sob licença Apache 2.0.

## Reprodução em 30 segundos

Baixe o pacote pré-compilado da página de Releases do GitHub (`macos-arm64`, `linux-x86_64` ou `windows-x86_64`) e os arquivos do `altomar-br/ambore-1` (e, opcionalmente, `altomar-br/pititinga-1`).

### 1. CLI pura (sem Python)

```bash
# Inspecionar ambiente e modelo
./atlantico info --model ./ambore-1

# Codificar documento e consulta com o Ambore-1 (static-sparse-v1)
./atlantico embed --model ./ambore-1 --route document "A Lei 14.133/2021 define limites para dispensa de licitação por valor."
./atlantico embed --model ./ambore-1 --route query "dispensa de licitação por valor"

# Codificar texto com o Pititinga-1 (static-embedding-v1, 384d)
./atlantico embed --model ./pititinga-1 "O IBGE calcula o IPCA em 12 meses."
```

### 2. Busca esparsa e híbrida RRF em Python (stdlib pura, sem PyTorch ou NumPy)

O pacote de release inclui `python/atlantico.py` e `python/demo_ambore.py`, carregando automaticamente `libatlantico.{dylib,so}` ou `atlantico.dll` da raiz extraída:

```bash
# Busca esparsa (indice invertido em memoria sobre o Ambore-1)
python3 python/demo_ambore.py --sparse ./ambore-1

# Busca hibrida RRF (Ambore-1 + Pititinga-1)
python3 python/demo_ambore.py --sparse ./ambore-1 --dense ./pititinga-1
```

Exemplo direto com a API Python `ctypes`:

```python
from atlantico import AtlanticoModel

with AtlanticoModel("./ambore-1") as model:
    d_idx, d_val = model.embed_sparse("Resolução do Banco Central sobre regras do Pix.", route="document")
    q_idx, q_val = model.embed_sparse("regras do Pix Banco Central", route="query")
```

## Desempenho medido (`Amboré-1`, CPU)

Medido com `bench_static` (`route=document` e `route=query`):

| plataforma | RSS modelo | `doc b1` 20 tok (1t) | `doc b1` 456 tok (1t) | `doc b64` 20 tok (MT) | `query b1` 20 tok (1t) |
|---|---:|---:|---:|---:|---:|
| Apple M3 (`aarch64`, 4t) | `17,6–19,8 MiB` | `1,6 us` (`600k docs/s`) | `24,6 us` (`40k docs/s`) | `1.166.640 docs/s` | — |
| Windows Server 2025, AMD EPYC 7763 (`x86_64`, 1c/2t, MSVC) | `17,9 MiB` | `6,7 us` (`149k docs/s`) | `44,1 us` (`21k docs/s`) | `329.897 docs/s` | `2,5 us` (`388k q/s`) |

## Interfaces

- **CLI (`atlantico`):** `info`, `embed` (`--route`, `--max-len`, `--threads`) e `serve`.
- **HTTP/1.1 Keep-Alive (compatível com OpenAI, modelos densos como `Pititinga-1`):** `GET /health`, `GET /v1/models`, `POST /v1/embeddings` (`input`, `encoding_format: "float" | "base64"`).
- **C ABI v1 (`include/atlantico.h`):** biblioteca compartilhada e estática (`libatlantico.{so,dylib}` / `atlantico.dll`), autodetecção do formato do modelo, `atlantico_embed_sparse` (`ATLANTICO_MODE_STATIC_SPARSE = 3`) e `atlantico_embed_batch` com escrita direta nos buffers do chamador.
- **SDK Python `ctypes` (`python/atlantico.py`):** somente biblioteca padrão do Python, expondo `embed_sparse`, `embed` e `embed_one`.

Exemplo de servidor HTTP com `Pititinga-1`:

```bash
./atlantico serve --port 8080 --embed-model ./pititinga-1
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input":["O IBGE calcula o IPCA em 12 meses."],"encoding_format":"base64"}'
```

## Build a partir do código-fonte

```bash
cargo build --release --bin atlantico --lib
```

## Plataformas validadas no CI

- **macOS `arm64`** (Apple Silicon `NEON`/`dotprod`/`i8mm`)
- **Linux `x86_64`** (`AVX2`/`FMA`)
- **Windows `x86_64`** (MSVC, `AVX2`/`FMA`, `atlantico.dll`)

Notas para binários pré-compilados de release:

- **macOS:** sem assinatura Apple Developer, libere a quarentena após baixar com `xattr -dr com.apple.quarantine ./atlantico ./libatlantico.dylib`.
- **Linux `x86_64`:** compilado em Ubuntu 22.04 (`glibc >= 2.35`, compatível com Ubuntu 22.04+, Debian 12+ e RHEL 9+). CPUs sem `AVX2`/`FMA` caem automaticamente para o caminho escalar.

## Testes e benchmark

```bash
# Testes unitarios e integracoes
cargo test --lib
cargo test --test static_tokenizer --test static_parity --test static_sparse_parity

# Smoke C11 da C ABI (macOS/Linux; em Windows MSVC use cl /std:c11 /utf-8 /W4 /WX)
cargo build --release --lib
cc -std=c11 -Wall -Wextra -Werror -I include tests/capi_c_smoke.c \
  -L target/release -latlantico -Wl,-rpath,@loader_path -lm -o target/release/capi_c_smoke
./target/release/capi_c_smoke

# SDK Python ctypes e demo
python3 -m unittest -v python/test_static.py

# Benchmark modular static (perfis a, b, c ou all)
cargo run --release --example bench_static -- --model /caminho/para/ambore-1 --profile all --threads 4
cargo run --release --example bench_static -- --model /caminho/para/pititinga-1 --profile all --threads 4
```

## Licença e atribuição

Distribuído sob licença **Apache 2.0**. Texto integral em `LICENSE-RUNTIME`; avisos de terceiros em `NOTICE` e `licenses/`.

O suporte ao formato esparso estático CSR sem estatísticas de corpus (`static-sparse-v1`) segue a formulação introduzida pelo projeto `Model2Vec` / `shimmer` da [MinishLab](https://github.com/MinishLab/model2vec) (licença MIT), reimplementada em Rust no runtime `Atlântico`.
