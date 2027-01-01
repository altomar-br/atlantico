/* atlantico.h - C ABI minima do motor de inferencia atlantico (ABI v1).
 *
 * Licenca: mesmo repositorio atlantico.
 * Todos os textos sao UTF-8 terminados em '\0'. Os buffers de saida sao alocados pelo chamador.
 */

#ifndef ATLANTICO_RT_H
#define ATLANTICO_RT_H

#include <stddef.h>
#include <stdint.h>

/* Redacao PII deterministica + reconciliacao opcional com spans neurais.
 * - profile: 0=strict, 1=balanced.
 * - regions: bitmask (1=GLOBAL, 2=BR, 4=ES_LATAM; 7=LATAM).
 * - neural_spans_json: NULL ou array JSON [{"rotulo","inicio_byte","fim_byte","confianca"}].
 * - include_unmasked: 0 ou 1 (inclui ORG auxiliar sem mascarar).
 * - Sonda com out_cap=0 preenche *out_len e retorna ATLANTICO_ERR_BUFFER_TOO_SMALL.
 */
int32_t atlantico_redact_det_json(
    const char *text,
    uint32_t profile,
    uint32_t regions,
    const char *neural_spans_json,
    uint32_t include_unmasked,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

typedef struct AtlanticoRedactHandle atlantico_redact_t;

atlantico_redact_t *atlantico_redact_load(const char *model_dir, uint32_t threads);
void atlantico_redact_free(atlantico_redact_t *handle);
size_t atlantico_redact_weight_bytes(const atlantico_redact_t *handle);
int32_t atlantico_redact_json(
    const atlantico_redact_t *handle,
    const char *text,
    uint32_t profile,
    uint32_t regions,
    uint32_t include_unmasked,
    uint32_t use_calibration,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);
int32_t atlantico_redact_tokenize(
    const atlantico_redact_t *handle,
    const char *text,
    uint32_t *out_ids,
    size_t *out_starts,
    size_t *out_ends,
    size_t out_cap,
    size_t *out_len
);
int32_t atlantico_redact_forward(
    const atlantico_redact_t *handle,
    const uint32_t *input_ids,
    size_t seq_len,
    float *out_emissions,
    size_t out_cap,
    size_t *out_len
);

#ifdef __cplusplus
extern "C" {
#endif

#define ATLANTICO_RT_ABI_VERSION 1u

typedef enum atlantico_dtype_t {
    ATLANTICO_DTYPE_F32 = 0,
    ATLANTICO_DTYPE_F16 = 1,
    ATLANTICO_DTYPE_Q8_0 = 2
} atlantico_dtype_t;

typedef enum atlantico_device_t {
    ATLANTICO_DEVICE_AUTO = 0,
    ATLANTICO_DEVICE_CPU = 1,
    ATLANTICO_DEVICE_METAL = 2,
    ATLANTICO_DEVICE_VULKAN = 3
} atlantico_device_t;

typedef enum atlantico_route_t {
    ATLANTICO_ROUTE_DEFAULT = 0,
    ATLANTICO_ROUTE_DOCUMENT = 1,
    ATLANTICO_ROUTE_QUERY = 2
} atlantico_route_t;

typedef enum atlantico_model_mode_t {
    ATLANTICO_MODE_ENCODER = 0,
    ATLANTICO_MODE_STATIC = 1,
    ATLANTICO_MODE_STATIC_DAN = 2,
    ATLANTICO_MODE_STATIC_SPARSE = 3
} atlantico_model_mode_t;

typedef enum atlantico_status_t {
    ATLANTICO_OK = 0,
    ATLANTICO_ERR_NULL = 1,
    ATLANTICO_ERR_INVALID_ARG = 2,
    ATLANTICO_ERR_LOAD = 3,
    ATLANTICO_ERR_RUNTIME = 4,
    ATLANTICO_ERR_BUFFER_TOO_SMALL = 5,
    ATLANTICO_ERR_PANIC = 6
} atlantico_status_t;

typedef struct atlantico_handle atlantico_handle_t;

/* Versao da C ABI compilada na biblioteca. */
uint32_t atlantico_abi_version(void);

/* Ultima mensagem de erro da thread atual (string UTF-8 estatica/thread-local; "" se sem erro). */
const char *atlantico_last_error(void);

/* Carrega um diretorio de modelo:
 * - encoder (`config.json` + `model.safetensors`): usa `dtype` (`F32`/`F16`/`Q8_0`).
 * - static / static-dan (`atlantico.json` + `tokenizer.json` + pesos): autodetecta o modo e
 *   o formato de pesos declarado em `atlantico.json` (`dtype` validado apenas como enum).
 * - threads: 0 detecta automaticamente todos os nucleos da CPU.
 * Retorna NULL em caso de erro (consulte `atlantico_last_error()`).
 */
atlantico_handle_t *atlantico_load(const char *model_dir, uint32_t dtype, uint32_t threads);

/* Variante com selecao de backend (`ATLANTICO_DEVICE_AUTO`, `CPU`, `METAL` ou `VULKAN`).
 * Modelos static/static-dan operam em CPU (`AUTO` ou `CPU`).
 * Em macOS com link estatico (`libatlantico.a`), linke tambem `-framework Metal -framework Foundation`.
 */
atlantico_handle_t *atlantico_load_ex(
    const char *model_dir,
    uint32_t dtype,
    uint32_t threads,
    uint32_t device
);

/* Libera o handle (aceita NULL). */
void atlantico_free(atlantico_handle_t *handle);

/* Metadados do modelo carregado (retornam 0 / "" se handle == NULL). */
uint32_t atlantico_model_mode(const atlantico_handle_t *handle);
uint32_t atlantico_hidden_size(const atlantico_handle_t *handle);
uint32_t atlantico_max_seq_len(const atlantico_handle_t *handle);
uint32_t atlantico_has_rerank_head(const atlantico_handle_t *handle);
uint64_t atlantico_weight_bytes(const atlantico_handle_t *handle);
const char *atlantico_device_name(const atlantico_handle_t *handle);

/* Gera embeddings `mean + L2` para `n_texts` strings UTF-8 (rota padrao do modelo).
 * - mrl_dim: 0 usa `hidden_size` completo; caso contrario valida dimensao Matryoshka (ex.: 512, 384, 256).
 * - max_len: 0 usa `max_seq_len` do modelo (8192).
 * - out_buf: buffer de `float` alocado pelo chamador com capacidade `out_cap >= n_texts * dim`.
 * - out_total_tokens: opcional (pode ser NULL), recebe total de tokens processados.
 * Retorna `ATLANTICO_OK` (0) ou codigo `atlantico_status_t`.
 */
int32_t atlantico_embed_batch(
    const atlantico_handle_t *handle,
    const char *const *texts,
    size_t n_texts,
    uint32_t mrl_dim,
    uint32_t max_len,
    float *out_buf,
    size_t out_cap,
    uint64_t *out_total_tokens
);

/* Variante com selecao explicita de rota (`ATLANTICO_ROUTE_DEFAULT`, `DOCUMENT` ou `QUERY`).
 * Rotas explicitas (`DOCUMENT`/`QUERY`) aplicam-se a modelos `ATLANTICO_MODE_STATIC_DAN`.
 * Em modelos static e static-dan escreve diretamente em `out_buf` sem alocacao extra de saida.
 */
int32_t atlantico_embed_batch_routed(
    const atlantico_handle_t *handle,
    const char *const *texts,
    size_t n_texts,
    uint32_t route,
    uint32_t mrl_dim,
    uint32_t max_len,
    float *out_buf,
    size_t out_cap,
    uint64_t *out_total_tokens
);

/* Gera embedding esparso canonico (`indices` crescentes + `values`) para um texto UTF-8.
 * Aplica-se a modelos `ATLANTICO_MODE_STATIC_SPARSE`.
 * - route: `ATLANTICO_ROUTE_DEFAULT` / `DOCUMENT` (expansao CSR + saturacao) ou `QUERY` (encoding-free).
 * - max_len: 0 usa `max_seq_len` do modelo (2048).
 * - out_nnz: obrigatorio; recebe sempre o numero real de elementos nao nulos (`nnz`).
 * - Se `out_cap < nnz`, retorna `ATLANTICO_ERR_BUFFER_TOO_SMALL` sem gravar nos buffers
 *   (permite sondagem com `out_cap = 0` e `out_indices = out_values = NULL`).
 * - out_total_tokens: opcional (pode ser NULL).
 */
int32_t atlantico_embed_sparse(
    const atlantico_handle_t *handle,
    const char *text,
    uint32_t route,
    uint32_t max_len,
    uint32_t *out_indices,
    float *out_values,
    size_t out_cap,
    size_t *out_nnz,
    uint64_t *out_total_tokens
);

/* Calcula scores de rerank (`[CLS]` + `rerank_head`) de `n_docs` documentos para uma `query`.
 * - max_len: 0 usa `max_seq_len` do modelo (8192).
 * - out_scores: buffer de `float` com capacidade `out_cap >= n_docs` (mesma ordem de `docs`).
 * - out_total_tokens: opcional (pode ser NULL), recebe total de tokens processados.
 * Retorna `ATLANTICO_OK` (0) ou codigo `atlantico_status_t`.
 */
int32_t atlantico_rerank(
    const atlantico_handle_t *handle,
    const char *query,
    const char *const *docs,
    size_t n_docs,
    uint32_t max_len,
    float *out_scores,
    size_t out_cap,
    uint64_t *out_total_tokens
);

#ifdef __cplusplus
}
#endif

#endif /* ATLANTICO_RT_H */
