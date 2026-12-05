/* Ponte minima Objective-C -> Metal.framework para atlantico (memoria unificada zero-copy). */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ATLANTICO_MTL_NUM_KERNELS 9

static const char *const KERNEL_NAMES[ATLANTICO_MTL_NUM_KERNELS] = {
    "embed_lookup_f16",
    "gemm_f16_f32",
    "add_rms_norm_f16",
    "add_rms_norm_f32",
    "rope_qkv_to_hm_f16",
    "attention_flash_hm",
    "geglu_f16",
    "pool_mean_l2_f32",
    "rerank_head_f32",
};

static void write_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf == NULL || err_cap == 0) return;
    if (msg == NULL) msg = "erro Metal desconhecido";
    strncpy(err_buf, msg, err_cap - 1);
    err_buf[err_cap - 1] = '\0';
}

typedef struct AtlanticoMtlCtx {
    void *device;
    void *queue;
    void *pipelines[ATLANTICO_MTL_NUM_KERNELS];
    char name[128];
} AtlanticoMtlCtx;

typedef struct AtlanticoMtlBuf {
    void *buf;
    size_t len;
} AtlanticoMtlBuf;

typedef struct AtlanticoMtlCmd {
    void *cb;
    void *enc;
    AtlanticoMtlCtx *ctx;
} AtlanticoMtlCmd;

int atlantico_mtl_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

int atlantico_mtl_probe_name(char *out_buf, size_t out_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        const char *utf8 = [[dev name] UTF8String];
        write_err(out_buf, out_cap, utf8 ? utf8 : "Apple Metal GPU");
        return 1;
    }
}

AtlanticoMtlCtx *atlantico_mtl_init(const char *msl_source, char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            write_err(err_buf, err_cap, "nenhum dispositivo Metal disponivel");
            return NULL;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (queue == nil) {
            write_err(err_buf, err_cap, "falha ao criar MTLCommandQueue");
            return NULL;
        }

        NSString *src = [NSString stringWithUTF8String:msl_source];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            #pragma clang diagnostic pop
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&error];
        if (lib == nil) {
            const char *msg = error ? [[error localizedDescription] UTF8String] : "erro compilando MSL";
            write_err(err_buf, err_cap, msg);
            return NULL;
        }

        AtlanticoMtlCtx *ctx = (AtlanticoMtlCtx *)calloc(1, sizeof(AtlanticoMtlCtx));
        if (ctx == NULL) {
            write_err(err_buf, err_cap, "sem memoria ao alocar AtlanticoMtlCtx");
            return NULL;
        }
        ctx->device = (void *)CFBridgingRetain(dev);
        ctx->queue = (void *)CFBridgingRetain(queue);
        const char *dev_name = [[dev name] UTF8String];
        write_err(ctx->name, sizeof(ctx->name), dev_name ? dev_name : "Apple Metal GPU");

        for (int i = 0; i < ATLANTICO_MTL_NUM_KERNELS; ++i) {
            NSString *fn_name = [NSString stringWithUTF8String:KERNEL_NAMES[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (fn == nil) {
                write_err(err_buf, err_cap, KERNEL_NAMES[i]);
                for (int j = 0; j < i; ++j) {
                    if (ctx->pipelines[j]) (void)CFBridgingRelease(ctx->pipelines[j]);
                }
                (void)CFBridgingRelease(ctx->queue);
                (void)CFBridgingRelease(ctx->device);
                free(ctx);
                return NULL;
            }
            NSError *p_err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&p_err];
            if (pso == nil) {
                const char *msg = p_err ? [[p_err localizedDescription] UTF8String] : "erro pipeline Metal";
                write_err(err_buf, err_cap, msg);
                for (int j = 0; j < i; ++j) {
                    if (ctx->pipelines[j]) (void)CFBridgingRelease(ctx->pipelines[j]);
                }
                (void)CFBridgingRelease(ctx->queue);
                (void)CFBridgingRelease(ctx->device);
                free(ctx);
                return NULL;
            }
            ctx->pipelines[i] = (void *)CFBridgingRetain(pso);
        }
        return ctx;
    }
}

void atlantico_mtl_free(AtlanticoMtlCtx *ctx) {
    if (ctx == NULL) return;
    @autoreleasepool {
        for (int i = 0; i < ATLANTICO_MTL_NUM_KERNELS; ++i) {
            if (ctx->pipelines[i]) (void)CFBridgingRelease(ctx->pipelines[i]);
        }
        if (ctx->queue) (void)CFBridgingRelease(ctx->queue);
        if (ctx->device) (void)CFBridgingRelease(ctx->device);
        free(ctx);
    }
}

const char *atlantico_mtl_device_name(const AtlanticoMtlCtx *ctx) {
    return ctx ? ctx->name : "";
}

uint64_t atlantico_mtl_recommended_working_set(const AtlanticoMtlCtx *ctx) {
    if (ctx == NULL || ctx->device == NULL) return 0;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
    return [dev recommendedMaxWorkingSetSize];
}

AtlanticoMtlBuf *atlantico_mtl_buf_alloc(AtlanticoMtlCtx *ctx, size_t bytes) {
    if (ctx == NULL || bytes == 0) return NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTLBuffer> buf = [dev newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
        if (buf == nil) return NULL;
        AtlanticoMtlBuf *wrap = (AtlanticoMtlBuf *)calloc(1, sizeof(AtlanticoMtlBuf));
        if (wrap == NULL) return NULL;
        wrap->buf = (void *)CFBridgingRetain(buf);
        wrap->len = bytes;
        return wrap;
    }
}

void atlantico_mtl_buf_free(AtlanticoMtlBuf *b) {
    if (b == NULL) return;
    @autoreleasepool {
        if (b->buf) (void)CFBridgingRelease(b->buf);
        free(b);
    }
}

void *atlantico_mtl_buf_ptr(AtlanticoMtlBuf *b) {
    if (b == NULL || b->buf == NULL) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)b->buf;
    return [buf contents];
}

size_t atlantico_mtl_buf_len(const AtlanticoMtlBuf *b) {
    return b ? b->len : 0;
}

AtlanticoMtlCmd *atlantico_mtl_cmd_begin(AtlanticoMtlCtx *ctx) {
    if (ctx == NULL) return NULL;
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx->queue;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (cb == nil) return NULL;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return NULL;
        AtlanticoMtlCmd *cmd = (AtlanticoMtlCmd *)calloc(1, sizeof(AtlanticoMtlCmd));
        if (cmd == NULL) {
            [enc endEncoding];
            return NULL;
        }
        cmd->cb = (void *)CFBridgingRetain(cb);
        cmd->enc = (void *)CFBridgingRetain(enc);
        cmd->ctx = ctx;
        return cmd;
    }
}

void atlantico_mtl_cmd_dispatch(
    AtlanticoMtlCmd *cmd,
    uint32_t kernel_id,
    AtlanticoMtlBuf *const *bufs,
    const uint64_t *offsets,
    uint32_t n_bufs,
    const void *push_bytes,
    uint32_t push_len,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t tg_x,
    uint32_t tg_y,
    uint32_t tg_z
) {
    if (cmd == NULL || kernel_id >= ATLANTICO_MTL_NUM_KERNELS) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)cmd->enc;
    id<MTLComputePipelineState> pso =
        (__bridge id<MTLComputePipelineState>)cmd->ctx->pipelines[kernel_id];
    [enc setComputePipelineState:pso];
    for (uint32_t i = 0; i < n_bufs; ++i) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)bufs[i]->buf;
        [enc setBuffer:b offset:(NSUInteger)offsets[i] atIndex:i];
    }
    if (push_bytes != NULL && push_len > 0) {
        [enc setBytes:push_bytes length:push_len atIndex:n_bufs];
    }
    MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
    MTLSize tg = MTLSizeMake(tg_x, tg_y, tg_z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

int atlantico_mtl_cmd_commit_wait(AtlanticoMtlCmd *cmd, char *err_buf, size_t err_cap) {
    if (cmd == NULL) return -1;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc =
            (__bridge_transfer id<MTLComputeCommandEncoder>)cmd->enc;
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd->cb;
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        int ok = ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -1;
        if (ok != 0) {
            NSError *err = [cb error];
            const char *msg = err ? [[err localizedDescription] UTF8String] : "falha na execucao Metal";
            write_err(err_buf, err_cap, msg);
        }
        free(cmd);
        return ok;
    }
}
