//! Backend GPU Metal FP16 (Apple Silicon, memoria unificada zero-copy, `T-R5.1`).
//!
//! Armazena pesos de projecao e embedding em FP16 (`MTLResourceStorageModeShared`),
//! executa GEMMs em `simdgroup_half8x8 -> simdgroup_float8x8` (acumulacao FP32),
//! mantem residual, RMSNorm, RoPE, softmax, GeGLU, pooling e rerank_head em FP32,
//! e despacha todas as 16 camadas em um unico `MTLCommandBuffer`.

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::NonNull;
    use std::sync::Mutex;

    use crate::config::{ModelConfig, ModelMode};
    use crate::model::validate_mrl_dim;
    use crate::ops::Rope;
    use crate::tokenizer::PackedBatch;
    use crate::weights::{WeightTensor, Weights};

    const MSL_SOURCE: &str = include_str!("kernels.metal");
    const ALIGN_BYTES: usize = 256;

    const K_EMBED_LOOKUP: u32 = 0;
    const K_GEMM_F16_F32: u32 = 1;
    const K_ADD_RMS_NORM_F16: u32 = 2;
    const K_ADD_RMS_NORM_F32: u32 = 3;
    const K_ROPE_QKV_HM: u32 = 4;
    const K_ATTENTION_FLASH: u32 = 5;
    const K_GEGLU_F16: u32 = 6;
    const K_POOL_MEAN_L2: u32 = 7;
    const K_RERANK_HEAD: u32 = 8;

    #[repr(C)]
    struct AtlanticoMtlCtx {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct AtlanticoMtlBuf {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct AtlanticoMtlCmd {
        _private: [u8; 0],
    }

    extern "C" {
        fn atlantico_mtl_is_available() -> i32;
        fn atlantico_mtl_probe_name(out_buf: *mut c_char, out_cap: usize) -> i32;
        fn atlantico_mtl_init(
            msl_source: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut AtlanticoMtlCtx;
        fn atlantico_mtl_free(ctx: *mut AtlanticoMtlCtx);
        fn atlantico_mtl_device_name(ctx: *const AtlanticoMtlCtx) -> *const c_char;
        fn atlantico_mtl_recommended_working_set(ctx: *const AtlanticoMtlCtx) -> u64;

        fn atlantico_mtl_buf_alloc(ctx: *mut AtlanticoMtlCtx, bytes: usize)
            -> *mut AtlanticoMtlBuf;
        fn atlantico_mtl_buf_free(b: *mut AtlanticoMtlBuf);
        fn atlantico_mtl_buf_ptr(b: *mut AtlanticoMtlBuf) -> *mut c_void;

        fn atlantico_mtl_cmd_begin(ctx: *mut AtlanticoMtlCtx) -> *mut AtlanticoMtlCmd;
        fn atlantico_mtl_cmd_dispatch(
            cmd: *mut AtlanticoMtlCmd,
            kernel_id: u32,
            bufs: *const *mut AtlanticoMtlBuf,
            offsets: *const u64,
            n_bufs: u32,
            push_bytes: *const c_void,
            push_len: u32,
            grid_x: u32,
            grid_y: u32,
            grid_z: u32,
            tg_x: u32,
            tg_y: u32,
            tg_z: u32,
        );
        fn atlantico_mtl_cmd_commit_wait(
            cmd: *mut AtlanticoMtlCmd,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
    }

    #[repr(C)]
    struct EmbedParams {
        t: u32,
        e: u32,
    }

    #[repr(C)]
    struct GemmParams {
        m: u32,
        n: u32,
        k: u32,
    }

    #[repr(C)]
    struct RmsParams {
        t: u32,
        h: u32,
        eps: f32,
        has_proj: u32,
    }

    #[repr(C)]
    struct RopeParams {
        t: u32,
        num_heads: u32,
        head_dim: u32,
    }

    #[repr(C)]
    struct AttnParams {
        t: u32,
        num_heads: u32,
        half_window: u32,
        scale: f32,
    }

    #[repr(C)]
    struct GegluParams {
        t: u32,
        ffn: u32,
    }

    #[repr(C)]
    struct PoolParams {
        b: u32,
        h: u32,
        dim: u32,
    }

    #[repr(C)]
    struct RerankParams {
        b: u32,
        h: u32,
        bias: f32,
    }

    fn err_from_buf(buf: &[c_char]) -> String {
        // SAFETY: `write_err` sempre termina em `\0`.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    fn align_up(v: usize, align: usize) -> usize {
        v.div_ceil(align) * align
    }

    pub fn is_available() -> bool {
        // SAFETY: chamada FFI pura sem ponteiros.
        unsafe { atlantico_mtl_is_available() != 0 }
    }

    pub fn probe_device_name() -> Option<String> {
        let mut buf = [0 as c_char; 128];
        // SAFETY: `buf` tem capacidade 128 bytes gravaveis.
        let ok = unsafe { atlantico_mtl_probe_name(buf.as_mut_ptr(), buf.len()) };
        if ok != 0 {
            Some(err_from_buf(&buf))
        } else {
            None
        }
    }

    struct MtlContext {
        raw: NonNull<AtlanticoMtlCtx>,
        name: String,
    }

    // SAFETY: `MTLDevice`, `MTLCommandQueue` e `MTLComputePipelineState` sao thread-safe em Metal.
    unsafe impl Send for MtlContext {}
    unsafe impl Sync for MtlContext {}

    impl MtlContext {
        fn new() -> Result<Self, String> {
            let src = CString::new(MSL_SOURCE).map_err(|e| e.to_string())?;
            let mut err = [0 as c_char; 2048];
            // SAFETY: `src` e string C valida e `err` e gravavel.
            let ptr = unsafe { atlantico_mtl_init(src.as_ptr(), err.as_mut_ptr(), err.len()) };
            let raw = NonNull::new(ptr)
                .ok_or_else(|| format!("Metal init falhou: {}", err_from_buf(&err)))?;
            // SAFETY: `raw` e valido enquanto `MtlContext` viver.
            let name = unsafe { CStr::from_ptr(atlantico_mtl_device_name(raw.as_ptr())) }
                .to_string_lossy()
                .into_owned();
            Ok(Self { raw, name })
        }

        fn alloc_buf(&self, bytes: usize) -> Result<MtlBuffer, String> {
            let sz = bytes.max(ALIGN_BYTES);
            // SAFETY: `self.raw` e valido.
            let ptr = unsafe { atlantico_mtl_buf_alloc(self.raw.as_ptr(), sz) };
            let raw = NonNull::new(ptr)
                .ok_or_else(|| format!("falha ao alocar MTLBuffer de {sz} bytes"))?;
            Ok(MtlBuffer { raw, len: sz })
        }

        fn recommended_working_set(&self) -> u64 {
            // SAFETY: `self.raw` e valido.
            unsafe { atlantico_mtl_recommended_working_set(self.raw.as_ptr()) }
        }

        fn begin_cmd(&self) -> Result<MtlCmd, String> {
            // SAFETY: `self.raw` e valido.
            let ptr = unsafe { atlantico_mtl_cmd_begin(self.raw.as_ptr()) };
            let raw =
                NonNull::new(ptr).ok_or_else(|| "falha ao criar MTLCommandBuffer".to_string())?;
            Ok(MtlCmd { raw })
        }
    }

    impl Drop for MtlContext {
        fn drop(&mut self) {
            // SAFETY: `self.raw` foi retornado por `atlantico_mtl_init`.
            unsafe { atlantico_mtl_free(self.raw.as_ptr()) };
        }
    }

    struct MtlBuffer {
        raw: NonNull<AtlanticoMtlBuf>,
        len: usize,
    }

    // SAFETY: acesso mutavel ao buffer e serializado pelo `Mutex<MetalWorkspace>` e pelo `waitUntilCompleted`.
    unsafe impl Send for MtlBuffer {}
    unsafe impl Sync for MtlBuffer {}

    impl MtlBuffer {
        fn raw_ptr(&self) -> *mut AtlanticoMtlBuf {
            self.raw.as_ptr()
        }

        fn contents_u8_mut(&mut self) -> &mut [u8] {
            // SAFETY: memoria unificada `MTLResourceStorageModeShared` valida por `self.len` bytes.
            unsafe {
                let p = atlantico_mtl_buf_ptr(self.raw.as_ptr()) as *mut u8;
                std::slice::from_raw_parts_mut(p, self.len)
            }
        }

        fn write_slice<T: Copy>(&mut self, byte_offset: usize, data: &[T]) {
            let bytes = std::mem::size_of_val(data);
            assert!(byte_offset + bytes <= self.len);
            let dst = &mut self.contents_u8_mut()[byte_offset..byte_offset + bytes];
            // SAFETY: `T: Copy` sem ponteiros internos.
            let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
            dst.copy_from_slice(src);
        }

        fn read_f32(&self, count: usize) -> Vec<f32> {
            assert!(count * 4 <= self.len);
            // SAFETY: memoria compartilhada alinhada (MTLBuffer e alinhado a pagina >= 4096 B).
            unsafe {
                let p = atlantico_mtl_buf_ptr(self.raw.as_ptr()) as *const f32;
                std::slice::from_raw_parts(p, count).to_vec()
            }
        }
    }

    impl Drop for MtlBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.raw` foi alocado por `atlantico_mtl_buf_alloc`.
            unsafe { atlantico_mtl_buf_free(self.raw.as_ptr()) };
        }
    }

    struct MtlCmd {
        raw: NonNull<AtlanticoMtlCmd>,
    }

    impl MtlCmd {
        #[allow(clippy::too_many_arguments)]
        fn dispatch<P>(
            &mut self,
            kernel_id: u32,
            bindings: &[(&MtlBuffer, u64)],
            params: &P,
            grid: (u32, u32, u32),
            tg: (u32, u32, u32),
        ) {
            let mut ptrs = [std::ptr::null_mut(); 8];
            let mut offs = [0u64; 8];
            assert!(bindings.len() <= ptrs.len());
            for (i, (buf, off)) in bindings.iter().enumerate() {
                ptrs[i] = buf.raw_ptr();
                offs[i] = *off;
            }
            // SAFETY: `ptrs`, `offs` e `params` vivem ate o retorno de `atlantico_mtl_cmd_dispatch`
            // (Metal copia `setBytes` internamente).
            unsafe {
                atlantico_mtl_cmd_dispatch(
                    self.raw.as_ptr(),
                    kernel_id,
                    ptrs.as_ptr(),
                    offs.as_ptr(),
                    bindings.len() as u32,
                    (params as *const P) as *const c_void,
                    std::mem::size_of::<P>() as u32,
                    grid.0,
                    grid.1,
                    grid.2,
                    tg.0,
                    tg.1,
                    tg.2,
                );
            }
        }

        fn commit_wait(self) -> Result<(), String> {
            let mut err = [0 as c_char; 1024];
            let ptr = self.raw.as_ptr();
            std::mem::forget(self);
            // SAFETY: `ptr` e consumido e liberado por `atlantico_mtl_cmd_commit_wait`.
            let rc = unsafe { atlantico_mtl_cmd_commit_wait(ptr, err.as_mut_ptr(), err.len()) };
            if rc == 0 {
                Ok(())
            } else {
                Err(format!("Metal exec falhou: {}", err_from_buf(&err)))
            }
        }
    }

    impl Drop for MtlCmd {
        fn drop(&mut self) {
            let mut err = [0 as c_char; 64];
            // SAFETY: garante liberacao se `commit_wait` nao for chamado (ex.: erro antecipado).
            unsafe {
                atlantico_mtl_cmd_commit_wait(self.raw.as_ptr(), err.as_mut_ptr(), err.len());
            }
        }
    }

    struct LayerOffsets {
        norm_attn_f32: u64,
        wqkv_f16: u64,
        wo_f16: u64,
        norm_ffn_f32: u64,
        wgu_f16: u64,
        down_f16: u64,
    }

    struct MetalWorkspace {
        cap_tokens: usize,
        cap_batch: usize,
        doc_of_tok_host: Vec<u32>,
        ids: MtlBuffer,
        pos: MtlBuffer,
        cu_seqlens: MtlBuffer,
        doc_of_tok: MtlBuffer,
        emb_f16: MtlBuffer,
        h_f32: MtlBuffer,
        xn_f16: MtlBuffer,
        xn_f32: MtlBuffer,
        proj_f32: MtlBuffer,
        big_f32: MtlBuffer,
        q_hm: MtlBuffer,
        k_hm: MtlBuffer,
        v_hm: MtlBuffer,
        o_f16: MtlBuffer,
        gate_f16: MtlBuffer,
        out_f32: MtlBuffer,
    }

    impl MetalWorkspace {
        fn new(ctx: &MtlContext, cfg: &ModelConfig, t: usize, b: usize) -> Result<Self, String> {
            let t = t.max(1);
            let b = b.max(1);
            let (e, hs, ffn) = (cfg.e_dim, cfg.hidden_size, cfg.ffn_size);
            let big_w = (2 * ffn).max(3 * hs);
            Ok(Self {
                cap_tokens: t,
                cap_batch: b,
                doc_of_tok_host: Vec::with_capacity(t),
                ids: ctx.alloc_buf(t * 4)?,
                pos: ctx.alloc_buf(t * 4)?,
                cu_seqlens: ctx.alloc_buf((b + 1) * 4)?,
                doc_of_tok: ctx.alloc_buf(t * 4)?,
                emb_f16: ctx.alloc_buf(t * e * 2)?,
                h_f32: ctx.alloc_buf(t * hs * 4)?,
                xn_f16: ctx.alloc_buf(t * hs * 2)?,
                xn_f32: ctx.alloc_buf(t * hs * 4)?,
                proj_f32: ctx.alloc_buf(t * hs * 4)?,
                big_f32: ctx.alloc_buf(t * big_w * 4)?,
                q_hm: ctx.alloc_buf(t * hs * 2)?,
                k_hm: ctx.alloc_buf(t * hs * 2)?,
                v_hm: ctx.alloc_buf(t * hs * 2)?,
                o_f16: ctx.alloc_buf(t * hs * 2)?,
                gate_f16: ctx.alloc_buf(t * ffn * 2)?,
                out_f32: ctx.alloc_buf(b * hs * 4)?,
            })
        }

        fn ensure(
            &mut self,
            ctx: &MtlContext,
            cfg: &ModelConfig,
            t: usize,
            b: usize,
        ) -> Result<(), String> {
            if t <= self.cap_tokens && b <= self.cap_batch {
                return Ok(());
            }
            let new_t = t.max(self.cap_tokens);
            let new_b = b.max(self.cap_batch);
            *self = Self::new(ctx, cfg, new_t, new_b)?;
            Ok(())
        }
    }

    pub struct MetalEncoder {
        pub cfg: ModelConfig,
        ctx: MtlContext,
        weights_f16: MtlBuffer,
        weights_f32: MtlBuffer,
        embed_off: u64,
        in_proj_off: u64,
        layers: Vec<LayerOffsets>,
        final_norm_off: u64,
        rerank_w_off: Option<u64>,
        rerank_bias: f32,
        rope_local_cos_off: u64,
        rope_local_sin_off: u64,
        rope_global_cos_off: u64,
        rope_global_sin_off: u64,
        ws: Mutex<MetalWorkspace>,
    }

    fn tensor_as_f16<'a>(w: &'a Weights, name: &str) -> Result<&'a [u16], String> {
        match w.tensor(name) {
            WeightTensor::F16(m) => Ok(&m.data),
            _ => Err(format!("Metal requer peso `{name}` em F16")),
        }
    }

    pub struct PackedLayout {
        total_f16: usize,
        total_f32: usize,
        embed_off: u64,
        in_proj_off: u64,
        layers: Vec<LayerOffsets>,
        final_norm_off: u64,
        rerank_w_off: Option<u64>,
        rope_local_cos_off: u64,
        rope_local_sin_off: u64,
        rope_global_cos_off: u64,
        rope_global_sin_off: u64,
    }

    fn plan_layout(
        cfg: &ModelConfig,
        w: &Weights,
        rope_len: usize,
    ) -> Result<PackedLayout, String> {
        let mut off16 = 0usize;
        let mut alloc16 = |name: &str| -> Result<u64, String> {
            let bytes = tensor_as_f16(w, name)?.len() * 2;
            let o = off16 as u64;
            off16 = align_up(off16 + bytes, ALIGN_BYTES);
            Ok(o)
        };

        let mut off32 = 0usize;
        let mut alloc32 = |elems: usize| -> u64 {
            let o = off32 as u64;
            off32 = align_up(off32 + elems * 4, ALIGN_BYTES);
            o
        };

        let embed_off = alloc16("embed.weight")?;
        let in_proj_off = alloc16("in_proj.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(LayerOffsets {
                norm_attn_f32: alloc32(cfg.hidden_size),
                wqkv_f16: alloc16(&format!("layers.{i}.attn.wqkv.weight"))?,
                wo_f16: alloc16(&format!("layers.{i}.attn.wo.weight"))?,
                norm_ffn_f32: alloc32(cfg.hidden_size),
                wgu_f16: alloc16(&format!("layers.{i}.ffn.wgu.weight"))?,
                down_f16: alloc16(&format!("layers.{i}.ffn.down.weight"))?,
            });
        }
        let final_norm_off = alloc32(cfg.hidden_size);
        let rerank_w_off = (cfg.mode == ModelMode::Reranker).then(|| alloc32(cfg.hidden_size));
        let rope_local_cos_off = alloc32(rope_len);
        let rope_local_sin_off = alloc32(rope_len);
        let rope_global_cos_off = alloc32(rope_len);
        let rope_global_sin_off = alloc32(rope_len);

        Ok(PackedLayout {
            total_f16: off16,
            total_f32: off32,
            embed_off,
            in_proj_off,
            layers,
            final_norm_off,
            rerank_w_off,
            rope_local_cos_off,
            rope_local_sin_off,
            rope_global_cos_off,
            rope_global_sin_off,
        })
    }

    impl MetalEncoder {
        pub fn from_weights(cfg: ModelConfig, w: &Weights) -> Result<Self, String> {
            if cfg.head_dim() != 64 {
                return Err(format!(
                    "Metal backend espera head_dim=64 (modelo tem {})",
                    cfg.head_dim()
                ));
            }
            if !cfg.hidden_size.is_multiple_of(32)
                || !cfg.ffn_size.is_multiple_of(32)
                || !cfg.e_dim.is_multiple_of(32)
            {
                return Err("Metal backend requer E, H e FFN multiplos de 32".into());
            }

            let ctx = MtlContext::new()?;
            let global_theta = if cfg.phase_long {
                cfg.rope_base_global
            } else {
                cfg.rope_base
            };
            let rope_local = Rope::new(cfg.max_seq_len, cfg.head_dim(), f64::from(cfg.rope_base));
            let rope_global = Rope::new(cfg.max_seq_len, cfg.head_dim(), f64::from(global_theta));
            let layout = plan_layout(&cfg, w, rope_local.cos.len())?;

            let mut weights_f16 = ctx.alloc_buf(layout.total_f16)?;
            let mut weights_f32 = ctx.alloc_buf(layout.total_f32)?;

            weights_f16.write_slice(layout.embed_off as usize, tensor_as_f16(w, "embed.weight")?);
            weights_f16.write_slice(
                layout.in_proj_off as usize,
                tensor_as_f16(w, "in_proj.weight")?,
            );
            for (i, lo) in layout.layers.iter().enumerate() {
                weights_f32.write_slice(
                    lo.norm_attn_f32 as usize,
                    w.get(&format!("layers.{i}.norm_attn.weight")),
                );
                weights_f16.write_slice(
                    lo.wqkv_f16 as usize,
                    tensor_as_f16(w, &format!("layers.{i}.attn.wqkv.weight"))?,
                );
                weights_f16.write_slice(
                    lo.wo_f16 as usize,
                    tensor_as_f16(w, &format!("layers.{i}.attn.wo.weight"))?,
                );
                weights_f32.write_slice(
                    lo.norm_ffn_f32 as usize,
                    w.get(&format!("layers.{i}.norm_ffn.weight")),
                );
                weights_f16.write_slice(
                    lo.wgu_f16 as usize,
                    tensor_as_f16(w, &format!("layers.{i}.ffn.wgu.weight"))?,
                );
                weights_f16.write_slice(
                    lo.down_f16 as usize,
                    tensor_as_f16(w, &format!("layers.{i}.ffn.down.weight"))?,
                );
            }
            weights_f32.write_slice(layout.final_norm_off as usize, w.get("final_norm.weight"));
            let rerank_bias = if let Some(off) = layout.rerank_w_off {
                weights_f32.write_slice(off as usize, w.get("rerank_head.weight"));
                w.get("rerank_head.bias")[0]
            } else {
                0.0
            };
            weights_f32.write_slice(layout.rope_local_cos_off as usize, &rope_local.cos);
            weights_f32.write_slice(layout.rope_local_sin_off as usize, &rope_local.sin);
            weights_f32.write_slice(layout.rope_global_cos_off as usize, &rope_global.cos);
            weights_f32.write_slice(layout.rope_global_sin_off as usize, &rope_global.sin);

            // Pre-aloca workspace inicial para evitar alocacao nos primeiros batches tipicos
            let ws = MetalWorkspace::new(&ctx, &cfg, 1024, 32)?;

            Ok(Self {
                cfg,
                ctx,
                weights_f16,
                weights_f32,
                embed_off: layout.embed_off,
                in_proj_off: layout.in_proj_off,
                layers: layout.layers,
                final_norm_off: layout.final_norm_off,
                rerank_w_off: layout.rerank_w_off,
                rerank_bias,
                rope_local_cos_off: layout.rope_local_cos_off,
                rope_local_sin_off: layout.rope_local_sin_off,
                rope_global_cos_off: layout.rope_global_cos_off,
                rope_global_sin_off: layout.rope_global_sin_off,
                ws: Mutex::new(ws),
            })
        }

        pub fn device_name(&self) -> &str {
            &self.ctx.name
        }

        pub fn recommended_working_set(&self) -> u64 {
            self.ctx.recommended_working_set()
        }

        pub fn weight_bytes(&self) -> usize {
            self.weights_f16.len + self.weights_f32.len
        }

        fn check(&self, b: &PackedBatch) -> Result<(), String> {
            let (cu, t) = (&b.cu_seqlens, b.flat_ids.len());
            if cu.len() < 2 || cu[0] != 0 || cu[cu.len() - 1] as usize != t || b.pos.len() != t {
                return Err(
                    "lote invalido: cu_seqlens deve cobrir flat_ids e pos ter o mesmo tamanho"
                        .into(),
                );
            }
            for (d, w) in cu.windows(2).enumerate() {
                let (s, e) = (w[0] as usize, w[1] as usize);
                if e <= s || e - s > self.cfg.max_seq_len {
                    return Err(format!(
                        "documento {d}: tamanho {} fora de 1..={}",
                        e.saturating_sub(s),
                        self.cfg.max_seq_len
                    ));
                }
            }
            Ok(())
        }

        fn encode_backbone(&self, cmd: &mut MtlCmd, ws: &mut MetalWorkspace, b: &PackedBatch) {
            let t = b.flat_ids.len();
            let c = &self.cfg;
            let (e, hs, ffn) = (c.e_dim as u32, c.hidden_size as u32, c.ffn_size as u32);
            let tu = t as u32;

            // 1) Copia entradas direto para buffers compartilhados (zero-copy)
            ws.doc_of_tok_host.clear();
            ws.doc_of_tok_host.reserve(t);
            for (doc_idx, win) in b.cu_seqlens.windows(2).enumerate() {
                let len = (win[1] - win[0]) as usize;
                ws.doc_of_tok_host
                    .extend(std::iter::repeat_n(doc_idx as u32, len));
            }
            ws.ids.write_slice(0, &b.flat_ids);
            ws.pos.write_slice(0, &b.pos);
            ws.cu_seqlens.write_slice(0, &b.cu_seqlens);
            ws.doc_of_tok.write_slice(0, &ws.doc_of_tok_host);

            // 2) Embedding lookup (half4) + in_proj (T, E) @ (H, E)^T -> h_f32 (T, H)
            let emb_threads = tu * (e / 4);
            cmd.dispatch(
                K_EMBED_LOOKUP,
                &[
                    (&self.weights_f16, self.embed_off),
                    (&ws.ids, 0),
                    (&ws.emb_f16, 0),
                ],
                &EmbedParams { t: tu, e },
                (emb_threads.div_ceil(256), 1, 1),
                (256, 1, 1),
            );
            cmd.dispatch(
                K_GEMM_F16_F32,
                &[
                    (&ws.emb_f16, 0),
                    (&self.weights_f16, self.in_proj_off),
                    (&ws.h_f32, 0),
                ],
                &GemmParams { m: tu, n: hs, k: e },
                (hs.div_ceil(64), tu.div_ceil(32), 1),
                (128, 1, 1),
            );

            let half_w = (c.window / 2) as u32;
            let scale = 1.0f32 / (c.head_dim() as f32).sqrt();
            let rope_threads = tu * (c.num_heads as u32) * (c.head_dim() as u32 / 2);
            let geglu_threads = tu * ffn;

            // 3) 16 camadas ModernBERT em 1 unico command buffer
            for (i, lo) in self.layers.iter().enumerate() {
                // a) [residual da camada anterior] + norm_attn -> xn_f16
                cmd.dispatch(
                    K_ADD_RMS_NORM_F16,
                    &[
                        (&ws.h_f32, 0),
                        (&ws.proj_f32, 0),
                        (&self.weights_f32, lo.norm_attn_f32),
                        (&ws.xn_f16, 0),
                    ],
                    &RmsParams {
                        t: tu,
                        h: hs,
                        eps: c.norm_eps,
                        has_proj: u32::from(i > 0),
                    },
                    (tu, 1, 1),
                    (256, 1, 1),
                );

                // b) wqkv: (T, H) -> big_f32 (T, 3H)
                cmd.dispatch(
                    K_GEMM_F16_F32,
                    &[
                        (&ws.xn_f16, 0),
                        (&self.weights_f16, lo.wqkv_f16),
                        (&ws.big_f32, 0),
                    ],
                    &GemmParams {
                        m: tu,
                        n: 3 * hs,
                        k: hs,
                    },
                    ((3 * hs).div_ceil(64), tu.div_ceil(32), 1),
                    (128, 1, 1),
                );

                // c) RoPE + transposicao head-major -> q_hm, k_hm, v_hm (half)
                let (cos_off, sin_off, hw) = if c.is_global_layer(i) {
                    (self.rope_global_cos_off, self.rope_global_sin_off, 0u32)
                } else {
                    (self.rope_local_cos_off, self.rope_local_sin_off, half_w)
                };
                cmd.dispatch(
                    K_ROPE_QKV_HM,
                    &[
                        (&ws.big_f32, 0),
                        (&ws.pos, 0),
                        (&self.weights_f32, cos_off),
                        (&self.weights_f32, sin_off),
                        (&ws.q_hm, 0),
                        (&ws.k_hm, 0),
                        (&ws.v_hm, 0),
                    ],
                    &RopeParams {
                        t: tu,
                        num_heads: c.num_heads as u32,
                        head_dim: c.head_dim() as u32,
                    },
                    (rope_threads.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );

                // d) FlashAttention-2 varlen (local w=128 ou global, BQ=32) -> o_f16 (T, H)
                cmd.dispatch(
                    K_ATTENTION_FLASH,
                    &[
                        (&ws.q_hm, 0),
                        (&ws.k_hm, 0),
                        (&ws.v_hm, 0),
                        (&ws.cu_seqlens, 0),
                        (&ws.doc_of_tok, 0),
                        (&ws.o_f16, 0),
                    ],
                    &AttnParams {
                        t: tu,
                        num_heads: c.num_heads as u32,
                        half_window: hw,
                        scale,
                    },
                    (tu.div_ceil(32), c.num_heads as u32, 1),
                    (128, 1, 1),
                );

                // e) wo: o_f16 (T, H) -> proj_f32 (T, H)
                cmd.dispatch(
                    K_GEMM_F16_F32,
                    &[
                        (&ws.o_f16, 0),
                        (&self.weights_f16, lo.wo_f16),
                        (&ws.proj_f32, 0),
                    ],
                    &GemmParams {
                        m: tu,
                        n: hs,
                        k: hs,
                    },
                    (hs.div_ceil(64), tu.div_ceil(32), 1),
                    (128, 1, 1),
                );

                // f) residual + norm_ffn -> xn_f16
                cmd.dispatch(
                    K_ADD_RMS_NORM_F16,
                    &[
                        (&ws.h_f32, 0),
                        (&ws.proj_f32, 0),
                        (&self.weights_f32, lo.norm_ffn_f32),
                        (&ws.xn_f16, 0),
                    ],
                    &RmsParams {
                        t: tu,
                        h: hs,
                        eps: c.norm_eps,
                        has_proj: 1,
                    },
                    (tu, 1, 1),
                    (256, 1, 1),
                );

                // g) wgu: xn_f16 (T, H) -> big_f32 (T, 2*FFN)
                cmd.dispatch(
                    K_GEMM_F16_F32,
                    &[
                        (&ws.xn_f16, 0),
                        (&self.weights_f16, lo.wgu_f16),
                        (&ws.big_f32, 0),
                    ],
                    &GemmParams {
                        m: tu,
                        n: 2 * ffn,
                        k: hs,
                    },
                    ((2 * ffn).div_ceil(64), tu.div_ceil(32), 1),
                    (128, 1, 1),
                );

                // h) GeGLU exact -> gate_f16 (T, FFN)
                cmd.dispatch(
                    K_GEGLU_F16,
                    &[(&ws.big_f32, 0), (&ws.gate_f16, 0)],
                    &GegluParams { t: tu, ffn },
                    (geglu_threads.div_ceil(256), 1, 1),
                    (256, 1, 1),
                );

                // i) FFN down: gate_f16 (T, FFN) -> proj_f32 (T, H)
                cmd.dispatch(
                    K_GEMM_F16_F32,
                    &[
                        (&ws.gate_f16, 0),
                        (&self.weights_f16, lo.down_f16),
                        (&ws.proj_f32, 0),
                    ],
                    &GemmParams {
                        m: tu,
                        n: hs,
                        k: ffn,
                    },
                    (hs.div_ceil(64), tu.div_ceil(32), 1),
                    (128, 1, 1),
                );
            }

            // 4) Residual final + final_norm -> xn_f32 (FP32)
            cmd.dispatch(
                K_ADD_RMS_NORM_F32,
                &[
                    (&ws.h_f32, 0),
                    (&ws.proj_f32, 0),
                    (&self.weights_f32, self.final_norm_off),
                    (&ws.xn_f32, 0),
                ],
                &RmsParams {
                    t: tu,
                    h: hs,
                    eps: c.norm_eps,
                    has_proj: u32::from(c.num_layers > 0),
                },
                (tu, 1, 1),
                (256, 1, 1),
            );
        }

        pub fn hidden(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
            self.check(b)?;
            let t = b.flat_ids.len();
            let mut ws = self.ws.lock().unwrap();
            ws.ensure(&self.ctx, &self.cfg, t, b.num_sequences())?;
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_backbone(&mut cmd, &mut ws, b);
            cmd.commit_wait()?;
            Ok(ws.xn_f32.read_f32(t * self.cfg.hidden_size))
        }

        pub fn embed(&self, b: &PackedBatch, mrl_dim: Option<usize>) -> Result<Vec<f32>, String> {
            self.check(b)?;
            let dim = mrl_dim
                .map(|d| validate_mrl_dim(&self.cfg, d))
                .transpose()?
                .unwrap_or(self.cfg.hidden_size);
            let n_seq = b.num_sequences();
            let mut ws = self.ws.lock().unwrap();
            ws.ensure(&self.ctx, &self.cfg, b.flat_ids.len(), n_seq)?;
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_backbone(&mut cmd, &mut ws, b);
            cmd.dispatch(
                K_POOL_MEAN_L2,
                &[(&ws.xn_f32, 0), (&ws.cu_seqlens, 0), (&ws.out_f32, 0)],
                &PoolParams {
                    b: n_seq as u32,
                    h: self.cfg.hidden_size as u32,
                    dim: dim as u32,
                },
                (n_seq as u32, 1, 1),
                (256, 1, 1),
            );
            cmd.commit_wait()?;
            Ok(ws.out_f32.read_f32(n_seq * dim))
        }

        pub fn rerank(&self, b: &PackedBatch) -> Result<Vec<f32>, String> {
            self.check(b)?;
            let Some(rw_off) = self.rerank_w_off else {
                return Err("modelo sem rerank_head (exporte com --mode reranker)".into());
            };
            let n_seq = b.num_sequences();
            let mut ws = self.ws.lock().unwrap();
            ws.ensure(&self.ctx, &self.cfg, b.flat_ids.len(), n_seq)?;
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_backbone(&mut cmd, &mut ws, b);
            cmd.dispatch(
                K_RERANK_HEAD,
                &[
                    (&ws.xn_f32, 0),
                    (&ws.cu_seqlens, 0),
                    (&self.weights_f32, rw_off),
                    (&ws.out_f32, 0),
                ],
                &RerankParams {
                    b: n_seq as u32,
                    h: self.cfg.hidden_size as u32,
                    bias: self.rerank_bias,
                },
                (n_seq as u32, 1, 1),
                (256, 1, 1),
            );
            cmd.commit_wait()?;
            Ok(ws.out_f32.read_f32(n_seq))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::weights::{f16_to_f32, f32_to_f16};

        #[test]
        fn metal_gemm_f16_matches_cpu_across_shapes_and_tails() {
            if !is_available() {
                return;
            }
            let ctx = MtlContext::new().expect("Metal init");
            for (m, n, k) in [
                (1, 64, 128),
                (7, 64, 128),
                (31, 96, 128),
                (32, 64, 128),
                (33, 512, 512),
                (77, 1536, 512),
            ] {
                let a_f16: Vec<u16> = (0..m * k)
                    .map(|i| f32_to_f16((((i * 37) % 101) as f32 - 50.0) * 0.02))
                    .collect();
                let b_f16: Vec<u16> = (0..n * k)
                    .map(|i| f32_to_f16((((i * 53) % 97) as f32 - 48.0) * 0.02))
                    .collect();

                let mut buf_a = ctx.alloc_buf(m * k * 2).unwrap();
                let mut buf_b = ctx.alloc_buf(n * k * 2).unwrap();
                let buf_c = ctx.alloc_buf(m * n * 4).unwrap();
                buf_a.write_slice(0, &a_f16);
                buf_b.write_slice(0, &b_f16);

                let mut cmd = ctx.begin_cmd().unwrap();
                cmd.dispatch(
                    K_GEMM_F16_F32,
                    &[(&buf_a, 0), (&buf_b, 0), (&buf_c, 0)],
                    &GemmParams {
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                    },
                    ((n as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                    (128, 1, 1),
                );
                cmd.commit_wait().unwrap();
                let got = buf_c.read_f32(m * n);

                let mut max_diff = 0.0f32;
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for kk in 0..k {
                            acc += f16_to_f32(a_f16[r * k + kk]) * f16_to_f32(b_f16[c * k + kk]);
                        }
                        let diff = (got[r * n + c] - acc).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                }
                assert!(
                    max_diff < 1e-3,
                    "metal gemm ({m}x{n}x{k}) max_diff={max_diff:.3e}"
                );
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use crate::config::ModelConfig;
    use crate::tokenizer::PackedBatch;
    use crate::weights::Weights;

    pub fn is_available() -> bool {
        false
    }

    pub fn probe_device_name() -> Option<String> {
        None
    }

    pub struct MetalEncoder {
        pub cfg: ModelConfig,
    }

    impl MetalEncoder {
        pub fn from_weights(_cfg: ModelConfig, _w: &Weights) -> Result<Self, String> {
            Err("backend Metal disponivel apenas em macOS (Apple Silicon)".into())
        }

        pub fn device_name(&self) -> &str {
            "unavailable"
        }

        pub fn recommended_working_set(&self) -> u64 {
            0
        }

        pub fn weight_bytes(&self) -> usize {
            0
        }

        pub fn hidden(&self, _b: &PackedBatch) -> Result<Vec<f32>, String> {
            Err("Metal indisponivel".into())
        }

        pub fn embed(&self, _b: &PackedBatch, _mrl_dim: Option<usize>) -> Result<Vec<f32>, String> {
            Err("Metal indisponivel".into())
        }

        pub fn rerank(&self, _b: &PackedBatch) -> Result<Vec<f32>, String> {
            Err("Metal indisponivel".into())
        }
    }
}

pub use imp::{is_available, probe_device_name, MetalEncoder};
