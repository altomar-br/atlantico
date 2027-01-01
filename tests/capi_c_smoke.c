/* Smoke test C11 da C ABI do atlantico (sem dependencias alem de libc/libm).
 *
 * Compilacao e execucao (apos `cargo build --release`):
 *   cc -std=c11 -Wall -Wextra -Werror -I include tests/capi_c_smoke.c \
 *      -L target/release -latlantico -Wl,-rpath,target/release -lm -o target/capi_c_smoke
 *   ./target/capi_c_smoke [caminho/para/modelo]
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "atlantico.h"

static float l2_norm(const float *v, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double)v[i] * (double)v[i];
    }
    return (float)sqrt(acc);
}

int main(int argc, char **argv) {
    if (atlantico_abi_version() != ATLANTICO_RT_ABI_VERSION) {
        fprintf(stderr, "ABI version mismatch: %u\n", atlantico_abi_version());
        return 1;
    }
    if (atlantico_model_mode(NULL) != 0) {
        fprintf(stderr, "esperado mode=0 para NULL\n");
        return 1;
    }
    if (atlantico_embed_batch_routed(NULL, NULL, 1, ATLANTICO_ROUTE_DEFAULT, 0, 0, NULL, 1, NULL)
        != ATLANTICO_ERR_NULL) {
        fprintf(stderr, "esperado ATLANTICO_ERR_NULL\n");
        return 1;
    }
    if (atlantico_embed_sparse(NULL, NULL, ATLANTICO_ROUTE_DEFAULT, 0, NULL, NULL, 0, NULL, NULL)
        != ATLANTICO_ERR_NULL) {
        fprintf(stderr, "esperado ATLANTICO_ERR_NULL em embed_sparse\n");
        return 1;
    }
    {
        const char *sample = "CPF 529.982.247-25";
        size_t need = 0;
        int32_t rc_probe = atlantico_redact_det_json(sample, 0, 7, NULL, 0, NULL, 0, &need);
        if (rc_probe != ATLANTICO_ERR_BUFFER_TOO_SMALL || need == 0) {
            fprintf(stderr, "probe redact_det_json falhou: rc=%d need=%zu err=%s\n",
                    rc_probe, need, atlantico_last_error());
            return 1;
        }
        uint8_t *rbuf = (uint8_t *)malloc(need);
        if (!rbuf) {
            return 1;
        }
        size_t got = 0;
        int32_t rc_det = atlantico_redact_det_json(sample, 0, 7, NULL, 0, rbuf, need, &got);
        free(rbuf);
        if (rc_det != ATLANTICO_OK || got != need) {
            fprintf(stderr, "redact_det_json falhou: rc=%d got=%zu err=%s\n",
                    rc_det, got, atlantico_last_error());
            return 1;
        }
    }

    if (argc < 2) {
        printf("[capi_c_smoke] ABI v%u OK (sem modelo passado)\n", atlantico_abi_version());
        return 0;
    }

    const char *dir = argv[1];
    atlantico_handle_t *h = atlantico_load_ex(dir, ATLANTICO_DTYPE_Q8_0, 2, ATLANTICO_DEVICE_CPU);
    if (!h) {
        fprintf(stderr, "atlantico_load_ex(%s) falhou: %s\n", dir, atlantico_last_error());
        return 1;
    }

    uint32_t mode = atlantico_model_mode(h);
    uint32_t dim = atlantico_hidden_size(h);
    const char *texts[2] = {
        "O Copom decidiu manter a taxa Selic.",
        "Qual a jurisprudência do TCU sobre licitações?"
    };
    if (mode == ATLANTICO_MODE_STATIC_SPARSE) {
        size_t nnz = 0;
        uint64_t tokens = 0;
        int32_t rc = atlantico_embed_sparse(
            h, texts[0], ATLANTICO_ROUTE_DOCUMENT, 0, NULL, NULL, 0, &nnz, &tokens
        );
        if (rc != ATLANTICO_ERR_BUFFER_TOO_SMALL || nnz == 0 || tokens == 0) {
            fprintf(stderr, "probe embed_sparse falhou: rc=%d nnz=%zu err=%s\n",
                    rc, nnz, atlantico_last_error());
            atlantico_free(h);
            return 1;
        }
        uint32_t *idx = (uint32_t *)malloc(nnz * sizeof(uint32_t));
        float *val = (float *)malloc(nnz * sizeof(float));
        if (!idx || !val) {
            free(idx);
            free(val);
            atlantico_free(h);
            return 1;
        }
        size_t got_nnz = 0;
        rc = atlantico_embed_sparse(
            h, texts[0], ATLANTICO_ROUTE_DOCUMENT, 0, idx, val, nnz, &got_nnz, &tokens
        );
        if (rc != ATLANTICO_OK || got_nnz != nnz) {
            fprintf(stderr, "embed_sparse falhou: rc=%d err=%s\n", rc, atlantico_last_error());
            free(idx);
            free(val);
            atlantico_free(h);
            return 1;
        }
        printf("[capi_c_smoke] OK dir=%s mode=%u vocab=%u nnz=%zu tokens=%llu\n",
               dir, mode, dim, got_nnz, (unsigned long long)tokens);
        free(idx);
        free(val);
        atlantico_free(h);
        return 0;
    }
    float *buf = (float *)malloc(2u * (size_t)dim * sizeof(float));
    if (!buf) {
        atlantico_free(h);
        return 1;
    }

    uint64_t tokens = 0;
    int32_t rc = atlantico_embed_batch(h, texts, 2, 0, 0, buf, 2u * (size_t)dim, &tokens);
    if (rc != ATLANTICO_OK || tokens == 0) {
        fprintf(stderr, "atlantico_embed_batch falhou: rc=%d err=%s\n", rc, atlantico_last_error());
        free(buf);
        atlantico_free(h);
        return 1;
    }
    float n0 = l2_norm(buf, dim);
    if (fabsf(n0 - 1.0f) > 1e-4f) {
        fprintf(stderr, "norma L2 invalida: %f\n", n0);
        free(buf);
        atlantico_free(h);
        return 1;
    }

    if (mode == ATLANTICO_MODE_STATIC_DAN) {
        float mrl[2 * 256];
        rc = atlantico_embed_batch_routed(
            h, texts, 2, ATLANTICO_ROUTE_QUERY, 256, 0, mrl, 2 * 256, &tokens
        );
        if (rc != ATLANTICO_OK) {
            fprintf(stderr, "embed_batch_routed(query, 256) falhou: rc=%d err=%s\n", rc, atlantico_last_error());
            free(buf);
            atlantico_free(h);
            return 1;
        }
        float nq = l2_norm(mrl, 256);
        if (fabsf(nq - 1.0f) > 1e-4f) {
            fprintf(stderr, "norma L2 MRL 256 invalida: %f\n", nq);
            free(buf);
            atlantico_free(h);
            return 1;
        }
    }

    printf("[capi_c_smoke] OK dir=%s mode=%u dim=%u tokens=%llu norm=%.6f\n",
           dir, mode, dim, (unsigned long long)tokens, n0);
    free(buf);
    atlantico_free(h);
    return 0;
}
