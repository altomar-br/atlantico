# Atlântico

Motor nativo da Altomar para rodar modelos de busca, embeddings e proteção de dados pessoais (PII) localmente, sem Python e sem PyTorch na execução. Escrito em Rust com apenas uma dependência externa (`unicode-normalization`), roda direto na CPU (macOS, Linux e Windows), oferece integração via biblioteca C e Python, e também compila em WebAssembly para executar tudo dentro do navegador.

Histórico completo de atualizações desta versão: [`CHANGELOG.md`](CHANGELOG.md).

## Modelos disponíveis

- **Amborê-1 (`altomar-br/ambore-1`):** modelo de busca lexical inteligente para português brasileiro (`1,35 MB` em disco, até `2.048` tokens). Não depende de estatísticas globais da base nem de stemmer externo e já entende variações de palavras na indexação. Atinge `0,5397` de precisão de ranqueamento nas 6 tarefas de busca do MTEB-BR v1, superando o BM25 tradicional e modelos esparsos multilíngues muito maiores.
- **Pititinga-1 (`altomar-br/pititinga-1`):** modelo leve de embeddings semânticos para português brasileiro (`12,6M` parâmetros, vetores de `384` dimensões, até `8.192` tokens), disponível em versões compactas de `6,42 MB` (`int4`), `12,71 MB` (`int8`) e `50,3 MB` (`F32`). Inclui proteção automática para textos escritos inteiramente em maiúsculas (comuns em notas fiscais e sistemas corporativos), preservando siglas isoladas como `STF` e `LGPD`. Combinado ao Amborê-1 em busca híbrida (`7,77 MB` no total), melhora os resultados em todas as 6 tarefas de busca do MTEB-BR.
- **Tatuí-1 (`altomar-br/tatui-1-pii`):** detector e mascarador reversível de dados pessoais para português brasileiro e espanhol, cobrindo os **19 países da América Latina**. Combina um modelo neural compacto (`57,9M` parâmetros, `63,81 MB` / `60,85 MiB` em disco, contexto de até `8.192` tokens) com validadores matemáticos oficiais de documentos (incluindo o novo CNPJ alfanumérico 2026 da Receita Federal, CPF, CNH, CURP, RFC, CUIT/CUIL, RUT, NIT, RUC e demais documentos nacionais). Brasil, México, Argentina, Chile, Colômbia e Peru contam com treino dedicado e avaliação cega completa; os outros 13 países contam com validadores dedicados somados à camada neural em espanhol. Roda em cerca de `21 ms` em mensagens curtas e `40 ms` em documentos completos na CPU, além de rodar direto no navegador em WebAssembly.
- **Tokenizadores nativos em português:** `altomar-br/sururu-ptbr-32k` e `altomar-br/aratu-ptbr-49k`.

Todos os modelos públicos estão em https://huggingface.co/altomar-br sob licença Apache 2.0 e sem nenhuma telemetria.

## Como começar em 30 segundos

Baixe o pacote pré-compilado na página de Releases do GitHub (`macos-arm64`, `linux-x86_64` ou `windows-x86_64`) e os arquivos do modelo desejado (`altomar-br/ambore-1`, `altomar-br/pititinga-1` ou `altomar-br/tatui-1-pii`).

### 1. Linha de comando (sem Python)

```bash
# Conferir ambiente e informações do modelo
./atlantico info --model ./ambore-1

# Indexar um documento e buscar com o Amborê-1
./atlantico embed --model ./ambore-1 --route document "A Lei 14.133/2021 define limites para dispensa de licitação por valor."
./atlantico embed --model ./ambore-1 --route query "dispensa de licitação por valor"

# Gerar embedding semântico com o Pititinga-1
./atlantico embed --model ./pititinga-1 "O IBGE calcula o IPCA em 12 meses."
```

### 2. Python (sem instalar PyTorch ou NumPy)

O pacote de release inclui `python/atlantico.py` e `python/demo_ambore.py`, usando apenas a biblioteca padrão do Python para carregar `libatlantico.{dylib,so}` ou `atlantico.dll`:

```bash
# Busca lexical em memória com o Amborê-1
python3 python/demo_ambore.py --sparse ./ambore-1

# Busca híbrida combinando Amborê-1 e Pititinga-1
python3 python/demo_ambore.py --sparse ./ambore-1 --dense ./pititinga-1
```

Exemplo de busca com o Amborê-1:

```python
from atlantico import AtlanticoModel

with AtlanticoModel("./ambore-1") as model:
    d_idx, d_val = model.embed_sparse("Resolução do Banco Central sobre regras do Pix.", route="document")
    q_idx, q_val = model.embed_sparse("regras do Pix Banco Central", route="query")
```

Exemplo de proteção e mascaramento reversível de dados pessoais com o Tatuí-1:

```python
from atlantico import AtlanticoRedactModel, REGION_LATAM

with AtlanticoRedactModel("./tatui-1-pii") as model:
    res = model.redact(
        "Carlos Mendes, CPF 529.982.247-25, reside em São Paulo.",
        profile="strict",     # "strict" prioriza proteção máxima; "balanced" equilibra legibilidade
        regions=REGION_LATAM, # Brasil + América Latina (19 países) + padrões globais
    )
    print(res["textoMascarado"])
    # -> [PESSOA_1], CPF [CPF_1], reside em São Paulo.
```

## Velocidade medida na CPU

### Amborê-1 (busca)

| plataforma | memória usada | texto curto (1 thread) | texto longo (1 thread) | lote curto (multithread) | consulta curta (1 thread) |
|---|---:|---:|---:|---:|---:|
| Apple M3 (`arm64`, 4 threads) | `17,6–19,8 MiB` | `1,6 µs` (`600 mil docs/s`) | `24,6 µs` (`40 mil docs/s`) | `1,16 milhão docs/s` | — |
| Windows Server 2025, AMD EPYC 7763 (`x86_64`, 2 threads) | `17,9 MiB` | `6,7 µs` (`149 mil docs/s`) | `44,1 µs` (`21 mil docs/s`) | `330 mil docs/s` | `2,5 µs` (`388 mil consultas/s`) |

### Tatuí-1 (proteção de dados pessoais)

**Na CPU nativa (4 threads em Apple Silicon, `Q8_0`):**

| tipo de entrada | tempo típico (mediana) | 95% dos casos até | velocidade média |
|---|---:|---:|---:|
| Mensagens curtas de aplicativo (português e espanhol) | `21–22 ms` | `34–36 ms` | `43–44 msgs/s` |
| Documentos completos (português e espanhol) | `39–41 ms` | `179–662 ms` | `8–17 docs/s` |

**No navegador via WebAssembly (`v0.1.2` dual-build automático, `Tatuí-1 Q8_0`, Apple Silicon / Node v22):**

| tamanho do texto | `v0.1.1` (escalar, 1 thread) | `atlantico.wasm` (`simd128`, universal / Safari iOS 16.4+) | `atlantico-relaxed.wasm` (`relaxed-simd`, Chrome/Edge/Firefox 146+) | ganho máximo |
|---|---:|---:|---:|---:|
| `78` caracteres (mensagem curta) | `1.101 ms` | `94 ms` (`11,7×`) | **`42 ms`** (`26,0×`) | **`26×`** |
| `264` caracteres (nota breve) | `3.064 ms` | `255 ms` (`12,0×`) | **`125 ms`** (`24,6×`) | **`25×`** |
| `765` caracteres (documento médio) | `9.265 ms` | `763 ms` (`12,1×`) | **`411 ms`** (`22,6×`) | **`23×`** |
| `1.310` caracteres (~1 página) | `16.274 ms` | `1.366 ms` (`11,9×`) | **`785 ms`** (`20,7×`) | **`21×`** |
| `38.928` caracteres (~39k, 4 Workers por blocos) | `~483 s` (1 thread) | `14,00 s` (`~34×`) | **`8,61 s`** (`~56×`) | **`~56×`** |

- **Seleção automática sem configuração:** o carregador [`examples/atlantico_wasm.mjs`](examples/atlantico_wasm.mjs) valida em `< 0,1 ms` (via `WebAssembly.validate`) os dois opcodes de `relaxed-simd` usados pelo kernel: navegadores com suporte (Chrome 114+, Edge 114+, Firefox 146+, Electron, Node 20+ e Safari 27.3+) baixam `atlantico-relaxed.wasm`; Safari/iOS 16.4–27.2 e navegadores sem `relaxed-simd` caem automaticamente para `atlantico.wasm` (`simd128`), testado diretamente no motor JavaScriptCore do Safari (`1.385 ms` em `1.310` chars, `24/24` idêntico ao nativo).
- **Memória e carga:** `127,0 MiB` (`atlantico.wasm`) / `135,9 MiB` (`atlantico-relaxed.wasm`) estáveis em `Q8_0` (`71,8 MiB` / `96,1 MiB` em `Q4_0`) e carregamento em `~114–143 ms`. Em celulares ou PCs mais modestos, a latência absoluta acompanha o desempenho single-core da CPU do aparelho, preservando o ganho relativo sobre a `v0.1.1`.
- **Documentos longos sem `SharedArrayBuffer`:** veja o padrão de divisão segura por blocos com múltiplos Web Workers em [`examples/wasm_redact_workers.mjs`](examples/wasm_redact_workers.mjs) (sem necessidade de cabeçalhos `COOP`/`COEP`).

## Formas de integração

- **Linha de comando (`atlantico`):** comandos `info`, `embed` e `serve`.
- **Servidor HTTP local (compatível com a API de embeddings da OpenAI, para modelos como o Pititinga-1):** rotas `GET /health`, `GET /v1/models` e `POST /v1/embeddings`.
- **Biblioteca C (`include/atlantico.h`):** biblioteca compartilhada e estática (`libatlantico.{so,dylib}` / `atlantico.dll`), retrocompatível em toda a linha `v0.1.x`:
  - Embeddings e busca: `atlantico_load_ex`, `atlantico_embed_sparse`, `atlantico_embed_batch`.
  - Proteção de dados pessoais (Tatuí-1): `atlantico_redact_load`, `atlantico_redact_free`, `atlantico_redact_json`, `atlantico_redact_det_json`, `atlantico_redact_weight_bytes`, `atlantico_redact_tokenize`, `atlantico_redact_forward`.
- **Python (`python/atlantico.py`):** sem dependências externas, expondo `AtlanticoModel` e `AtlanticoRedactModel`.
- **Navegador via WebAssembly (`src/wasm.rs`):** distribuição dual-build autocontida (`0` dependências externas, `18` funções exportadas): `atlantico.wasm` (`simd128` universal, `546,4 KiB` / `218,5 KiB` gzip) e `atlantico-relaxed.wasm` (`relaxed-simd` hardware `sdot`/`vpdpbusd`, `549,5 KiB` / `219,8 KiB` gzip), com seleção automática via [`examples/atlantico_wasm.mjs`](examples/atlantico_wasm.mjs) capaz de rodar Amborê-1, Pititinga-1 e Tatuí-1 localmente no navegador.

Exemplo de servidor HTTP local com o Pititinga-1:

```bash
./atlantico serve --port 8080 --embed-model ./pititinga-1
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input":["O IBGE calcula o IPCA em 12 meses."],"encoding_format":"base64"}'
```

## Compilar a partir do código-fonte

```bash
# Binário nativo (linha de comando + biblioteca C)
cargo build --release --bin atlantico --lib

# Módulo WebAssembly universal (SIMD128: Chrome, Edge, Firefox, Safari/iOS 16.4+)
RUSTFLAGS="-C target-feature=+simd128" cargo build \
  --target wasm32-unknown-unknown --profile wasm-release --lib

# Módulo WebAssembly acelerado (Relaxed SIMD: hardware sdot/vpdpbusd em Chrome/Edge/Firefox 146+)
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build \
  --target wasm32-unknown-unknown --profile wasm-release --lib
```

## Sistemas validados

- **macOS (`arm64` / Apple Silicon)**
- **Linux (`x86_64`)**
- **Windows (`x86_64`, Visual Studio MSVC)**

Notas para quem baixa os binários pré-compilados:

- **macOS:** como o binário ainda não tem assinatura Apple Developer, libere a execução com `xattr -dr com.apple.quarantine ./atlantico ./libatlantico.dylib`.
- **Linux:** compilado em Ubuntu 22.04 (`glibc >= 2.35`, compatível com Ubuntu 22.04+, Debian 12+ e RHEL 9+). Máquinas sem instruções vetoriais modernas usam automaticamente o caminho padrão em CPU.

## Licença e atribuição

Distribuído sob licença **Apache 2.0**. Texto completo em `LICENSE-RUNTIME`; avisos de terceiros em `NOTICE` e `licenses/`.

- O suporte à busca esparsa estática sem estatísticas de corpus segue a abordagem introduzida pelo projeto `Model2Vec` / `shimmer` da [MinishLab](https://github.com/MinishLab/model2vec) (licença MIT), reimplementada em Rust no Atlântico.
- O suporte ao Tatuí-1 executa uma arquitetura encoder baseada em `jhu-clsp/mmBERT-small` (licença Apache 2.0), combinada com camada sequencial de rotulagem e validadores determinísticos latino-americanos implementados nativamente em Rust e WebAssembly.
