# Histórico de atualizações — Atlântico

Este arquivo registra todas as mudanças relevantes feitas no motor **Atlântico**.
As atualizações na linha **`0.1.x`** mantêm **compatibilidade total** com todas as funções já existentes na biblioteca C, no Python e na linha de comando.

## `v0.1.2` — 2027-01-02

### Desempenho no navegador (WebAssembly dual-build automático)

- **Aceleração vetorial dual-build do Tatuí-1 em WebAssembly (`src/redact/encoder.rs`):**
  - **`atlantico.wasm` (universal `wasm32::simd128`):** substitui o laço escalar da `v0.1.1` por microkernel outer-product `4 × 8` em `f32x4` com painéis em cache L1 (para modelos `Q8_0` e `Q4_0`) mais vetorização de atenção (`dot`, `axpy`, `softmax`), `GeGLU`, `LayerNorm` e somas residuais. Compatível com Chrome, Edge, Firefox e Safari/iOS 16.4+ (`11,7×` a `12,1×` mais rápido em 1 thread; validado diretamente no motor JavaScriptCore do Safari).
  - **`atlantico-relaxed.wasm` (`simd128 + relaxed-simd`):** microkernel `2 × 4` com instrução de hardware `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`sdot` em ARM64 / `vpdpbusd` em x86-64, 16 MACs inteiros por instrução) e `f32x4.relaxed_madd` (FMA):
    - Em `Q8_0`: quantização dinâmica por bloco de 32 elementos em 7 bits não-negativos `[1..127]` (`bit 7 = 0`, garantindo semântica bit-idêntica entre ARM64 e x86-64), atingindo **`20,7×` a `26,0×`** em 1 thread (`78` chars: `1.101 ms -> 42 ms`; `264` chars: `3.064 ms -> 125 ms`; `765` chars: `9.265 ms -> 411 ms`; `1.310` chars: `16.274 ms -> 785 ms`).
    - Em `Q4_0`: ativações em 8 bits completos `i8 [-127..+127]` (`ActQ8`, idêntico ao binário nativo de CPU) contra nibbles `w_u4 ∈ [0..15]`, atingindo a mesma aceleração (`~801 ms` em `1.310` chars) com `96,1 MiB` de memória linear e `24/24` idêntico ao nativo.
  - Perfil de compilação WebAssembly ajustado de `opt-level = "z"` para `opt-level = "s"` em `Cargo.toml`, preservando compilação limpa sem `+simd128` quando necessário.
- **Carregador Web-standard com seleção automática e pool de Workers (`examples/atlantico_wasm.mjs`, `examples/wasm_redact_workers.mjs`):**
  - Detecção automática em `< 0,1 ms` via `WebAssembly.validate` testando os dois opcodes de `relaxed-simd` (sem detecção frágil por User-Agent), escolhendo `atlantico-relaxed.wasm` em Chrome/Edge/Firefox 146+/Node 20+/Safari 27.3+ e caindo automaticamente para `atlantico.wasm` em Safari/iOS < 27.3.
  - Código 100% Web-standard (`TextEncoder`/`TextDecoder`, `Uint8Array`, `fetch`, sem `Buffer` do Node), divisão por blocos segura para emojis/pares substitutos UTF-16, proteção contra colisão de placeholders preexistentes, restauração em passe único, retry automático em `-2` (`redact_last_out_len`) e guarda contra uso após `free()`.
  - **Documentos longos com 4 Workers sem `SharedArrayBuffer` (`38.928` chars com acentos e emojis):** `14,00 s` em `atlantico.wasm` (`~34×`) e **`8,61 s`** em `atlantico-relaxed.wasm` (`~56×` sobre a `v0.1.1` single-thread), com `roundtrip=OK`.

### Auditoria, paridade, tamanho e CI

- **Paridade na suíte oficial (`24` casos PT-BR/ES-LATAM, `strict` e `balanced`):** `24/24` (`100%`) em `Q8_0` e `Q4_0` nos dois binários (`atlantico.wasm` e `atlantico-relaxed.wasm`) e `24/24` no motor JavaScriptCore do Safari.
- **Auditoria cega completa (`1.699` documentos reais e de app em PT-BR e ES-LATAM, perfis `strict` e `balanced`, `6.747` entidades):** `99,06%` (`strict`) e `98,71%` (`balanced`) de concordância exata documento a documento entre `atlantico-relaxed.wasm` e `atlantico.wasm`, com `0` regressões de privacidade (`ΔF2` entre `-0,07 pp` e `+0,11 pp`).
- **Estresse adversarial:** aprovado em ambos os binários (`Q8_0` e `Q4_0`) para vazios, emojis, NFD, CRLF/ZWSP/BOM, colisões de `[PESSOA_1]`, caixa mista, outliers extremos, bordas de tile (`1..520` tokens), janela deslizante direta (`> 4.096` tokens em chamada única), ABI hostil e soak de `150` chamadas com `0 bytes` vazados.
- **Regressão dos demais modelos:** Amborê-1 (`20/20`, `max_diff <= 1,8e-7`) e Pititinga-1 (`9/9`, guarda ALL-CAPS intacta) validados nos dois `.wasm`; nenhuma alteração de comportamento nos binários nativos de CPU.
- **Tamanhos e ABI:** `atlantico.wasm` = `546,4 KiB` (`218,5 KiB` gzip); `atlantico-relaxed.wasm` = `549,5 KiB` (`219,8 KiB` gzip); ambos com `0` imports e `18` funções exportadas.
- **CI e Releases:** `.github/workflows/rt.yml` passa a verificar os 3 modos WASM com `-D warnings` e `.github/workflows/release.yml` passa a publicar o pacote `atlantico-<tag>-wasm.tar.gz` com ambos os `.wasm` e carregadores JS.

### Agradecimentos

- Agradecimento especial ao médico **Rodrigo Nahum (`@rnaferreira`)**, cujos testes empíricos com o Tatuí-1 em navegador real (desktop Windows e iPhone iOS 18.7 Safari, rodando junto ao Tesseract OCR em prontuários clínicos) identificaram com precisão o gargalo do build escalar da `v0.1.1` e motivaram diretamente a aceleração vetorial dual-build (`simd128` + `relaxed-simd`) com fallback automático para Safari/iOS.

## `v0.1.1` — 2027-01-01

### Novidades

- **Suporte completo ao Tatuí-1 (detecção e mascaramento reversível de dados pessoais, `altomar-br/tatui-1-pii`):**
  - Novo módulo `src/redact/` escrito em Rust puro, rodando na CPU e no navegador (WebAssembly), combinando o modelo neural de `57,9M` parâmetros com regras matemáticas de validação de documentos.
  - Leitura direta de pesos compactados em 8 bits (`src/weights.rs`) sem precisar descompactar tudo em memória antes da inferência.
  - Tokenizador BPE próprio (`src/redact/tokenizer_bpe.rs`) com correspondência exata de tokens e posições de texto em relação ao tokenizador original.
  - Mascaramento 100% reversível: devolve o texto protegido, os itens detectados com consistência de entidades (`[PESSOA_1]`) e o mapa de restauração para recuperar o texto original sem perda de caracteres.
  - Cobertura de documentos oficiais nos **19 países da América Latina**:
    - **Brasil (12 tipos):** CPF, CNPJ (numérico e novo formato alfanumérico 2026), CNH, PIS/NIS, Cartão do SUS, Título de Eleitor, OAB, número de processo CNJ, CEP, placa de veículo (antiga e Mercosul), chaves Pix e telefones brasileiros.
    - **América Latina — Nível 1 (com treino dedicado e avaliação cega completa):** México (CURP e RFC), Argentina (CUIT/CUIL), Chile (RUT), Colômbia (NIT e Cédula), Peru (RUC e DNI) e telefones internacionais.
    - **América Latina — Nível 2 (validadores dedicados + camada neural em espanhol):** Uruguai (CI e RUT), Equador (Cédula e RUC), Paraguai (RUC e CI), Bolívia (CI departamental e NIT), Venezuela (RIF e Cédula), República Dominicana (Cédula e RNC), Guatemala (DPI), El Salvador (DUI), Nicarágua (Cédula), Costa Rica (Cédula e DIMEX), Panamá (Cédula), Honduras (DNI e RTN), Cuba (Carné de Identidad) e telefones internacionais dos 19 países.
    - **Padrões globais:** e-mails, cartões de crédito, contas IBAN, endereços IP, links e chaves/tokens secretos.
- **Novas funções na biblioteca C (`include/atlantico.h` e `src/capi.rs`):**
  - Adicionadas `atlantico_redact_load`, `atlantico_redact_free`, `atlantico_redact_weight_bytes`, `atlantico_redact_json`, `atlantico_redact_det_json`, `atlantico_redact_tokenize` e `atlantico_redact_forward`.
  - Incluído teste automático em C (`tests/capi_c_smoke.c`) validado em Linux, Windows e macOS.
- **Novidades no pacote Python (`python/atlantico.py`):**
  - Adicionada a classe `AtlanticoRedactModel` e os seletores de região (`REGION_GLOBAL`, `REGION_BR`, `REGION_ES_LATAM`, `REGION_LATAM`), sem novas dependências externas.
- **Novidades no WebAssembly (`src/wasm.rs`):**
  - Adicionadas as funções `load_redact`, `free_redact`, `redact_json`, `redact_last_out_len` e `redact_det_json`, permitindo rodar o Tatuí-1 direto no navegador com resultado idêntico ao binário nativo.
- **Melhorias de desempenho e compatibilidade para Amborê-1 e Pititinga-1:**
  - Aceleração para processadores Intel/AMD com instruções vetoriais mais recentes (`AVX-512 VNNI`) mantendo compatibilidade automática com máquinas mais antigas.
  - Proteção automática no Pititinga-1 para textos escritos inteiramente em letras maiúsculas (como notas fiscais e registros de ERP), sem afetar siglas isoladas nem textos em caixa mista.
  - Suporte a normalização combinada de acentos e minúsculas no tokenizador, garantindo compatibilidade direta com o Amborê-1 tanto na CPU quanto no navegador.

### Compatibilidade e tamanho

- **Nenhuma quebra de compatibilidade:** todas as chamadas existentes para Amborê-1 e Pititinga-1 na biblioteca C, Python, linha de comando e servidor HTTP permanecem iguais.
- **Tamanho do módulo WebAssembly:** passou de `328,1 KiB` (`149,2 KiB` em gzip, `13` funções) para `497,6 KiB` (`200,9 KiB` em gzip, `18` funções), continuando abaixo de `500 KiB` e sem dependências externas.

## `v0.1.0` — 2026-12-14

- Primeira versão pública do motor **Atlântico** (Apache 2.0):
  - Suporte aos modelos Amborê-1 (busca esparsa) e Pititinga-1 (embeddings leves em `F32`, `int8` e `int4`).
  - Linha de comando (`info`, `embed`, `serve`), servidor HTTP local compatível com OpenAI, biblioteca C, wrapper Python sem dependências e primeira versão em WebAssembly.
  - Compilação e testes validados em macOS (`arm64`), Linux (`x86_64`) e Windows (`x86_64`).
