# Atlântico

Runtime nativo da Altomar para embeddings, sem Python nem PyTorch no caminho de execução. Implementação em Rust com CPU SIMD, Metal e Vulkan para o encoder, e CPU para o modelo static.

## O que tem

- CLI `atlantico`: `info`, `embed`, `rerank`, `serve`.
- HTTP compatível com OpenAI: `/health`, `/v1/models`, `/v1/embeddings`, `/v1/rerank`.
- C ABI: `include/atlantico.h`.
- SDK Python via `ctypes`: `python/atlantico.py`.
- Modelo static: Pititinga-1 (`altomar-br/pititinga-1`), 384d, CPU.
- Modelos disponíveis: https://huggingface.co/altomar-br

## Build

```bash
cargo build --release
```

## Uso

```bash
./target/release/atlantico info --model /caminho/para/pititinga-1
./target/release/atlantico embed --model /caminho/para/pititinga-1 "O IBGE calcula o IPCA em 12 meses."
./target/release/atlantico serve --port 8080 --embed-model /caminho/para/pititinga-1
```

```bash
curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"input":["O IBGE calcula o IPCA em 12 meses."]}'
```

O mesmo modelo pode ser usado sem o runtime, com `model2vec` ou `SentenceTransformers`, direto do Hugging Face.

## Testes

```bash
cargo test --lib
cargo test --test static_tokenizer --test tokenizer_parity --test static_parity
```

Os gates de paridade do encoder (`forward_parity`, `q8_parity`, `gpu_parity`) são `#[ignore]` e precisam dos pesos correspondentes; sem eles, são pulados.

## Limitações

- C ABI static ainda não implementado; static via CLI e HTTP.
- O binário static opera em CPU. Metal/Vulkan são do encoder.

## Licença

Apache 2.0. Texto em `LICENSE-RUNTIME`; avisos de terceiros em `NOTICE` e `licenses/`.
