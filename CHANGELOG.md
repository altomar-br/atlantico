# Histórico de atualizações — Atlântico

Este arquivo registra todas as mudanças relevantes feitas no motor **Atlântico**.
O pacote permanece na linha **`0.1.0`** mantendo **compatibilidade total** com todas as funções já existentes na biblioteca C, no Python e na linha de comando.

## Atualizações incrementais após `v0.1.0`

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
