#![allow(dead_code)]

use crate::cuda_mem::{GpuBuf, GpuContext, PinnedBuf};
use crate::ffi::{self, cuda_check};
use crate::safetensors::{GpuWeightArena, PinnedRingLoader, SafetensorsFile};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

pub const VAE_RATIO: usize = 16;
pub const VAE_RATIO_T: usize = 4;
pub const CLIP_LENGTH: usize = 17;
pub const TOKEN_DROP: usize = 3;
pub const FRAME_PRE_PADDING: usize = 3; // (-17) % 4
pub const TOKENS_CHUNK_SIZE: usize = 5; // ceil(17 / 4)
pub const TOKEN_OVERLAP: usize = 2;     // (-3) % 5
pub const FRAME_OVERLAP: usize = 5;     // 2 * 4 - 3
pub const TILE_SIZE: usize = 256;
pub const TILE_OVERLAP_MIN: usize = 64;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub const LATENTS_MEAN: [f32; 24] = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
];

pub const LATENTS_STD: [f32; 24] = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286988, 1.0569885969161988,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.6936293244361878,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.2816812992095948, 2.6127843856811525,
];

pub struct VideoVae {
    pub arena: GpuWeightArena,
    pub num_decoder_layers: usize,
    /// Pre-permuted [Cout, 3, 3, 3, Cin] (KTRSC) FP16 encoder weights for CUTLASS Conv3dFprop.
    enc_w_ktrsc: HashMap<String, GpuBuf>,
    /// Optional per-output-channel INT8 decoder transformer weights (w_i8, eff_w_scale_f32, eff_bias_f32) for fused W8A8 CUTLASS decode.
    dec_int8_w: HashMap<String, (GpuBuf, GpuBuf, GpuBuf)>,
}

/// Reusable GPU scratch workspace for batched ViT3D tile decoding (zero per-tile cudaMalloc!).
struct VaeDecodeScratch {
    max_batch: usize,
    max_t: usize,
    max_lh: usize,
    max_lw: usize,
    use_int8: bool,
    z_gpu: GpuBuf,
    z_tok: GpuBuf,
    z_pq: GpuBuf,
    h_buf: GpuBuf,
    h_norm: GpuBuf,
    qkv: GpuBuf,
    attn_out: GpuBuf,
    proj_tmp: GpuBuf,
    mlp_w1: GpuBuf,
    mlp_act: GpuBuf,
    rope_cs: GpuBuf,
    proj_out: GpuBuf,
    pix_gpu: GpuBuf,
    pix_pinned: PinnedBuf,
    zero_tok: GpuBuf,
    sage_scratch: GpuBuf,
    q_i8: GpuBuf,
    q_sc: GpuBuf,
}

impl VaeDecodeScratch {
    fn alloc(ctx: &GpuContext, max_batch: usize, max_t: usize, max_lh: usize, max_lw: usize, use_int8: bool) -> Self {
        let thw = max_t * max_lh * max_lw;
        let s = thw + 5;
        let m_tot = max_batch * s;
        let b_thw = max_batch * thw;
        let dim = 2048usize;
        let heads = 32usize;
        let head_dim = 64usize;
        let ffn = 8192usize;
        let stream = ctx.compute_stream();
        let sage_bytes = unsafe {
            ffi::h3_sage_scratch_bytes(s as i32, (max_batch * heads) as i32, head_dim as i32)
        };
        let tile_pix_bytes = 3 * (max_t * 4) * (max_lh * 16) * (max_lw * 16) * 4;
        Self {
            max_batch,
            max_t,
            max_lh,
            max_lw,
            use_int8,
            z_gpu: GpuBuf::alloc(b_thw * 24 * 4),
            z_tok: GpuBuf::alloc(b_thw * 24 * 2),
            z_pq: GpuBuf::alloc(b_thw * 24 * 2),
            h_buf: GpuBuf::alloc(m_tot * dim * 2),
            h_norm: GpuBuf::alloc(m_tot * dim * 2),
            qkv: GpuBuf::alloc(m_tot * dim * 3 * 2),
            attn_out: GpuBuf::alloc(m_tot * dim * 2),
            proj_tmp: GpuBuf::alloc(m_tot * dim * 2),
            mlp_w1: GpuBuf::alloc(m_tot * ffn * 2 * 2),
            mlp_act: GpuBuf::alloc(m_tot * ffn * 2),
            rope_cs: GpuBuf::alloc(m_tot * 24 * 2 * 4),
            proj_out: GpuBuf::alloc(b_thw * 3072 * 2),
            pix_gpu: GpuBuf::alloc(max_batch * tile_pix_bytes),
            pix_pinned: PinnedBuf::alloc(max_batch * tile_pix_bytes),
            zero_tok: GpuBuf::alloc_zeroed(dim * 2, stream),
            sage_scratch: GpuBuf::alloc(sage_bytes),
            q_i8: if use_int8 { GpuBuf::alloc(m_tot * ffn) } else { GpuBuf::alloc(0) },
            q_sc: if use_int8 { GpuBuf::alloc(m_tot * 4) } else { GpuBuf::alloc(0) },
        }
    }
}

impl VideoVae {
    pub fn load<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
        load_encoder: bool,
        load_decoder: bool,
    ) -> Result<Self, String> {
        Self::load_with_opts(ctx, ring, path, load_encoder, load_decoder, false)
    }

    pub fn load_with_opts<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
        load_encoder: bool,
        load_decoder: bool,
        quantize_decoder_int8: bool,
    ) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let arena = ring.load_safetensors_to_gpu(&st, ctx.transfer_stream(), |name, _| {
            if name.starts_with("encoder.") || name.starts_with("quant_conv.") {
                return load_encoder;
            }
            if name.starts_with("decoder.") || name.starts_with("post_quant_conv.") {
                return load_decoder;
            }
            true // latents_mean, latents_std
        })?;
        ctx.sync_transfer();

        let mut num_layers = 0usize;
        while arena
            .try_ptr(&format!("decoder.transformer_blocks.{}.norm1.weight", num_layers))
            .is_some()
        {
            num_layers += 1;
        }

        let mut enc_w_ktrsc = HashMap::new();
        if load_encoder {
            let mut convert = |name: &str, cout: usize, cin_src: usize, cin_dst: usize| {
                if let Some(src_ptr) = arena.try_ptr(name) {
                    let dst = GpuBuf::alloc(cout * 27 * cin_dst * 2);
                    cuda_check(
                        unsafe {
                            ffi::h3_vae_weight_kcdrs_to_ktrsc_f16(
                                ctx.raw,
                                src_ptr,
                                dst.ptr,
                                cout as i32,
                                cin_src as i32,
                                cin_dst as i32,
                            )
                        },
                        name,
                    );
                    enc_w_ktrsc.insert(name.to_string(), dst);
                }
            };
            convert("encoder.conv_in.weight", 128, 3, 8);
            let ch_mult = [1usize, 2, 2, 4, 4, 8];
            let space_down = [2usize, 2, 2, 2, 1, 1];
            let time_down = [1usize, 2, 2, 1, 1, 1];
            let mut cur_c = 128usize;
            for lvl in 0..6 {
                let out_c = 128 * ch_mult[lvl];
                for blk in 0..2 {
                    let pfx = format!("encoder.down.{}.block.{}", lvl, blk);
                    convert(&format!("{}.conv1.weight", pfx), out_c, cur_c, cur_c);
                    convert(&format!("{}.conv2.weight", pfx), out_c, out_c, out_c);
                    cur_c = out_c;
                }
                if space_down[lvl] * time_down[lvl] > 1 {
                    convert(
                        &format!("encoder.down.{}.downsample.conv.weight", lvl),
                        cur_c,
                        cur_c,
                        cur_c,
                    );
                }
            }
            convert("encoder.conv_out.weight", 48, cur_c, cur_c);
            ctx.sync();
        }

        let mut dec_int8_w = HashMap::new();
        if load_decoder && quantize_decoder_int8 {
            let dim = 2048usize;
            let ffn = 8192usize;
            let mut quant_w = |name: String, bias_name: String, res_scale_name: Option<String>, n: usize, k: usize| {
                if let Some(w_ptr) = arena.try_ptr(&name) {
                    let w_i8 = GpuBuf::alloc(n * k);
                    let w_sc = GpuBuf::alloc(n * 4);
                    let bias_f32 = GpuBuf::alloc(n * 4);
                    cuda_check(
                        unsafe {
                            ffi::h3_quant_f16_to_i8(
                                ctx.raw,
                                w_ptr,
                                w_i8.ptr,
                                w_sc.ptr as *mut f32,
                                n as i32,
                                k as i32,
                            )
                        },
                        &name,
                    );
                    let b_ptr = arena.try_ptr(&bias_name).unwrap_or(std::ptr::null_mut());
                    let rs_ptr = res_scale_name
                        .as_deref()
                        .and_then(|s| arena.try_ptr(s))
                        .unwrap_or(std::ptr::null_mut());
                    let ws_out = if !rs_ptr.is_null() {
                        w_sc.ptr as *mut f32
                    } else {
                        std::ptr::null_mut()
                    };
                    cuda_check(
                        unsafe {
                            ffi::h3_prepare_f16_bias_scale_f32(
                                ctx.raw,
                                b_ptr,
                                rs_ptr,
                                w_sc.ptr as *const f32,
                                bias_f32.ptr as *mut f32,
                                ws_out,
                                n as i32,
                            )
                        },
                        &bias_name,
                    );
                    dec_int8_w.insert(name, (w_i8, w_sc, bias_f32));
                }
            };
            for l in 0..num_layers {
                let pfx = format!("decoder.transformer_blocks.{}", l);
                quant_w(
                    format!("{}.attn.to_qkv.weight", pfx),
                    format!("{}.attn.to_qkv.bias", pfx),
                    None,
                    dim * 3,
                    dim,
                );
                quant_w(
                    format!("{}.attn.to_out.weight", pfx),
                    format!("{}.attn.to_out.bias", pfx),
                    Some(format!("{}.scale1", pfx)),
                    dim,
                    dim,
                );
                quant_w(
                    format!("{}.ff.w1.weight", pfx),
                    format!("{}.ff.w1.bias", pfx),
                    None,
                    ffn * 2,
                    dim,
                );
                quant_w(
                    format!("{}.ff.w2.weight", pfx),
                    format!("{}.ff.w2.bias", pfx),
                    Some(format!("{}.scale2", pfx)),
                    dim,
                    ffn,
                );
            }
            ctx.sync();
        }

        Ok(Self {
            arena,
            num_decoder_layers: num_layers,
            enc_w_ktrsc,
            dec_int8_w,
        })
    }

    pub fn split_tiles(input_len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        if TILE_SIZE >= input_len {
            return (vec![0], vec![input_len], vec![]);
        }
        let mut n = (input_len + TILE_SIZE - 1) / TILE_SIZE;
        let mut overlaps;
        let remaining;
        loop {
            overlaps = vec![TILE_OVERLAP_MIN; n - 1];
            let ov_sum: usize = overlaps.iter().sum();
            let rem = (TILE_SIZE * n) as isize - ov_sum as isize - input_len as isize;
            if rem < 0 {
                n += 1;
            } else {
                remaining = rem as usize;
                break;
            }
        }
        let remaining_units = remaining / VAE_RATIO;
        for i in 0..remaining_units {
            overlaps[i % (n - 1)] += VAE_RATIO;
        }
        let mut starts = vec![0usize];
        for i in 0..(n - 1) {
            starts.push(starts[i] + TILE_SIZE - overlaps[i]);
        }
        (starts, vec![TILE_SIZE; n], overlaps)
    }

    /// Batched decode of `b_cnt` latent tiles of identical shape `[24, t, lh, lw]` into `scratch.pix_pinned` (zero page-faults!).
    /// Supports both exact FP16 (`use_int8 = false`) and fast W8A8 CUTLASS INT8 (`use_int8 = true`).
    fn decode_tiles_batched_gpu<'a>(
        &self,
        ctx: &GpuContext,
        scratch: &'a mut VaeDecodeScratch,
        z_tiles_host: &[Vec<f32>],
        t: usize,
        lh: usize,
        lw: usize,
        use_int8: bool,
    ) -> (&'a mut [f32], usize) {
        let b_cnt = z_tiles_host.len();
        debug_assert!(b_cnt >= 1 && b_cnt <= scratch.max_batch);
        let thw = t * lh * lw;
        let num_suffix = 5usize; // 4 register_tokens + 1 zero token
        let s = thw + num_suffix;
        let m_tot = b_cnt * s;
        let b_thw = b_cnt * thw;
        let dim = 2048usize;
        let heads = 32usize;
        let head_dim = 64usize;
        let ffn = 8192usize;
        let stream = ctx.compute_stream();
        let tile_z_elems = 24 * thw;

        // 1. Pack & upload all B latent tiles contiguously, then denorm [B, 24, thw] -> [B*thw, 24] f16
        let mut z_packed = Vec::with_capacity(b_cnt * tile_z_elems);
        for zt in z_tiles_host {
            z_packed.extend_from_slice(zt);
        }
        let z_bytes = unsafe {
            std::slice::from_raw_parts(z_packed.as_ptr() as *const u8, z_packed.len() * 4)
        };
        scratch.z_gpu.copy_from_host(z_bytes, stream);

        for b in 0..b_cnt {
            cuda_check(
                unsafe {
                    ffi::h3_vae_latent_denorm_to_tokens(
                        ctx.raw,
                        scratch.z_gpu.offset_ptr(b * tile_z_elems * 4) as *const f32,
                        self.arena.ptr("latents_mean"),
                        self.arena.ptr("latents_std"),
                        scratch.z_tok.offset_ptr(b * thw * 24 * 2),
                        24,
                        thw as i32,
                    )
                },
                "vae_latent_denorm_to_tokens",
            );
        }

        // 2. post_quant_conv (24 -> 24) & x_embedder (24 -> 2048) across all B*thw tokens in 1 GEMM each!
        cuda_check(
            unsafe {
                ffi::h3_linear_f16(
                    ctx.raw,
                    scratch.z_tok.ptr,
                    self.arena.ptr("post_quant_conv.weight"),
                    self.arena.ptr("post_quant_conv.bias"),
                    scratch.z_pq.ptr,
                    b_thw as i32,
                    24,
                    24,
                )
            },
            "post_quant_conv",
        );
        cuda_check(
            unsafe {
                ffi::h3_linear_f16(
                    ctx.raw,
                    scratch.z_pq.ptr,
                    self.arena.ptr("decoder.x_embedder.weight"),
                    self.arena.ptr("decoder.x_embedder.bias"),
                    scratch.proj_tmp.ptr,
                    b_thw as i32,
                    dim as i32,
                    24,
                )
            },
            "x_embedder",
        );

        // 3. Scatter embedded tokens + 4 register_tokens + 1 zero_tok into h_buf[b, 0..s, dim]
        for b in 0..b_cnt {
            let dst_base = b * s * dim * 2;
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_d2d_async(
                        scratch.h_buf.offset_ptr(dst_base),
                        scratch.proj_tmp.offset_ptr(b * thw * dim * 2),
                        thw * dim * 2,
                        stream,
                    )
                },
                "copy x_emb tile",
            );
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_d2d_async(
                        scratch.h_buf.offset_ptr(dst_base + thw * dim * 2),
                        self.arena.ptr("decoder.register_tokens"),
                        4 * dim * 2,
                        stream,
                    )
                },
                "copy register_tokens",
            );
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_d2d_async(
                        scratch.h_buf.offset_ptr(dst_base + (thw + 4) * dim * 2),
                        scratch.zero_tok.ptr,
                        dim * 2,
                        stream,
                    )
                },
                "copy zero_tok",
            );
        }

        // 4. Build 3D RoPE table once [s, 48] and replicate across B tiles for batched rms_rope!
        cuda_check(
            unsafe {
                ffi::h3_vae_vit3d_rope_table(
                    ctx.raw,
                    scratch.rope_cs.ptr as *mut f32,
                    t as i32,
                    lh as i32,
                    lw as i32,
                    num_suffix as i32,
                    100.0,
                )
            },
            "vae_vit3d_rope_table",
        );
        let rope_tile_bytes = s * 24 * 2 * 4;
        for b in 1..b_cnt {
            cuda_check(
                unsafe {
                    ffi::h3_cuda_memcpy_d2d_async(
                        scratch.rope_cs.offset_ptr(b * rope_tile_bytes),
                        scratch.rope_cs.ptr,
                        rope_tile_bytes,
                        stream,
                    )
                },
                "replicate rope_cs",
            );
        }

        let scale_attn = (head_dim as f32).powf(-0.5);
        let qkv_sb = (s * dim * 3) as i64;
        let qkv_ss = (heads * 3 * head_dim) as i64;
        let qkv_sh = (3 * head_dim) as i64;
        let o_sb = (s * dim) as i64;
        let o_ss = (heads * head_dim) as i64;
        let o_sh = head_dim as i64;

        // 5. 36 ViT3D Transformer Blocks (batched across all B tiles!)
        for l in 0..self.num_decoder_layers {
            let pfx = format!("decoder.transformer_blocks.{}", l);
            let qkv_w_name = format!("{}.attn.to_qkv.weight", pfx);
            let out_w_name = format!("{}.attn.to_out.weight", pfx);
            let w1_w_name = format!("{}.ff.w1.weight", pfx);
            let w2_w_name = format!("{}.ff.w2.weight", pfx);

            if use_int8 && self.dec_int8_w.contains_key(&qkv_w_name) {
                // Fused W8A8 CUTLASS INT8 path:
                // 1) Fused RMSNorm + INT8 quant (1 read of h_buf, 0 FP16 intermediate!)
                cuda_check(
                    unsafe {
                        ffi::h3_rms_norm_quant_i8_f16(
                            ctx.raw,
                            scratch.h_buf.ptr,
                            self.arena.ptr(&format!("{}.norm1.weight", pfx)),
                            scratch.q_i8.ptr,
                            scratch.q_sc.ptr as *mut f32,
                            m_tot as i32,
                            dim as i32,
                            1e-5,
                        )
                    },
                    "vae norm1_quant_i8",
                );
                // 2) CUTLASS INT8 QKV GEMM with fused bias epilogue!
                let (w_i8, w_sc, b_f32) = &self.dec_int8_w[&qkv_w_name];
                cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bias_f16(
                            ctx.raw,
                            scratch.q_i8.ptr,
                            w_i8.ptr,
                            scratch.q_sc.ptr as *const f32,
                            w_sc.ptr as *const f32,
                            b_f32.ptr as *const f32,
                            scratch.qkv.ptr,
                            m_tot as i32,
                            (dim * 3) as i32,
                            dim as i32,
                        )
                    },
                    "vae qkv_i8_bias",
                );
            } else {
                cuda_check(
                    unsafe {
                        ffi::h3_rms_norm_f16(
                            ctx.raw,
                            scratch.h_norm.ptr,
                            scratch.h_buf.ptr,
                            self.arena.ptr(&format!("{}.norm1.weight", pfx)),
                            m_tot as i32,
                            dim as i32,
                            1e-5,
                        )
                    },
                    "vae norm1",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_linear_f16(
                            ctx.raw,
                            scratch.h_norm.ptr,
                            self.arena.ptr(&qkv_w_name),
                            self.arena.ptr(&format!("{}.attn.to_qkv.bias", pfx)),
                            scratch.qkv.ptr,
                            m_tot as i32,
                            (dim * 3) as i32,
                            dim as i32,
                        )
                    },
                    "vae qkv_f16",
                );
            }

            // Batched Q/K RMSNorm + Split-Half Partial RoPE across all B tiles in 1 launch!
            cuda_check(
                unsafe {
                    ffi::h3_rms_rope_split_half_f16(
                        ctx.raw,
                        scratch.qkv.ptr,
                        scratch.rope_cs.ptr as *const f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        b_cnt as i32,
                        s as i32,
                        heads as i32,
                        head_dim as i32,
                        48,
                        1e-5,
                        1,
                    )
                },
                "vae rms_rope",
            );

            // Batched SageAttention INT8 D=64 TensorCore Attention across ALL B tiles in 1 grid (B*H = 448 heads)!
            cuda_check(
                unsafe {
                    ffi::h3_sage_attn_d64_f16_batched(
                        ctx.raw,
                        scratch.qkv.ptr,
                        scratch.qkv.offset_ptr(head_dim * 2),
                        scratch.qkv.offset_ptr(2 * head_dim * 2),
                        scratch.attn_out.ptr,
                        b_cnt as i32,
                        s as i32,
                        heads as i32,
                        qkv_sb,
                        qkv_ss,
                        qkv_sh,
                        qkv_sb,
                        qkv_ss,
                        qkv_sh,
                        qkv_sb,
                        qkv_ss,
                        qkv_sh,
                        o_sb,
                        o_ss,
                        o_sh,
                        scale_attn,
                        scratch.sage_scratch.ptr,
                    )
                },
                "vae sage_attn_d64_batched",
            );

            if use_int8 && self.dec_int8_w.contains_key(&out_w_name) {
                // 3) Quantize attn_out -> CUTLASS INT8 to_out with FUSED (scale1 * (out + bias) + h_buf) residual!
                cuda_check(
                    unsafe {
                        ffi::h3_quant_f16_to_i8(
                            ctx.raw,
                            scratch.attn_out.ptr,
                            scratch.q_i8.ptr,
                            scratch.q_sc.ptr as *mut f32,
                            m_tot as i32,
                            dim as i32,
                        )
                    },
                    "vae out_quant_i8",
                );
                let (w_i8, eff_ws, eff_b) = &self.dec_int8_w[&out_w_name];
                cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bias_res_f16(
                            ctx.raw,
                            scratch.q_i8.ptr,
                            w_i8.ptr,
                            scratch.q_sc.ptr as *const f32,
                            eff_ws.ptr as *const f32,
                            eff_b.ptr as *const f32,
                            scratch.h_buf.ptr,
                            scratch.h_buf.ptr,
                            m_tot as i32,
                            dim as i32,
                            dim as i32,
                        )
                    },
                    "vae to_out_i8_res",
                );
                // 4) Fused norm2 + INT8 quant -> CUTLASS INT8 ff.w1 with fused bias!
                cuda_check(
                    unsafe {
                        ffi::h3_rms_norm_quant_i8_f16(
                            ctx.raw,
                            scratch.h_buf.ptr,
                            self.arena.ptr(&format!("{}.norm2.weight", pfx)),
                            scratch.q_i8.ptr,
                            scratch.q_sc.ptr as *mut f32,
                            m_tot as i32,
                            dim as i32,
                            1e-5,
                        )
                    },
                    "vae norm2_quant_i8",
                );
                let (w1_i8, w1_sc, b1_f32) = &self.dec_int8_w[&w1_w_name];
                cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bias_f16(
                            ctx.raw,
                            scratch.q_i8.ptr,
                            w1_i8.ptr,
                            scratch.q_sc.ptr as *const f32,
                            w1_sc.ptr as *const f32,
                            b1_f32.ptr as *const f32,
                            scratch.mlp_w1.ptr,
                            m_tot as i32,
                            (ffn * 2) as i32,
                            dim as i32,
                        )
                    },
                    "vae ff_w1_i8_bias",
                );
                // 5) Fused SwiGLU + INT8 quant (zero mlp_act round-trip!) -> CUTLASS INT8 ff.w2 with fused scale2+bias+residual!
                cuda_check(
                    unsafe {
                        ffi::h3_swiglu_quant_i8_f16(
                            ctx.raw,
                            scratch.mlp_w1.ptr,
                            scratch.q_i8.ptr,
                            scratch.q_sc.ptr as *mut f32,
                            m_tot as i32,
                            ffn as i32,
                        )
                    },
                    "vae swiglu_quant_i8",
                );
                let (w2_i8, eff_w2s, eff_b2) = &self.dec_int8_w[&w2_w_name];
                cuda_check(
                    unsafe {
                        ffi::h3_cutlass_int8_gemm_bias_res_f16(
                            ctx.raw,
                            scratch.q_i8.ptr,
                            w2_i8.ptr,
                            scratch.q_sc.ptr as *const f32,
                            eff_w2s.ptr as *const f32,
                            eff_b2.ptr as *const f32,
                            scratch.h_buf.ptr,
                            scratch.h_buf.ptr,
                            m_tot as i32,
                            dim as i32,
                            ffn as i32,
                        )
                    },
                    "vae ff_w2_i8_res",
                );
            } else {
                cuda_check(
                    unsafe {
                        ffi::h3_linear_f16(
                            ctx.raw,
                            scratch.attn_out.ptr,
                            self.arena.ptr(&out_w_name),
                            std::ptr::null(),
                            scratch.proj_tmp.ptr,
                            m_tot as i32,
                            dim as i32,
                            dim as i32,
                        )
                    },
                    "vae to_out_f16",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_add_scaled_residual_f16(
                            ctx.raw,
                            scratch.h_buf.ptr,
                            scratch.proj_tmp.ptr,
                            self.arena.ptr(&format!("{}.attn.to_out.bias", pfx)),
                            self.arena.ptr(&format!("{}.scale1", pfx)),
                            m_tot as i32,
                            dim as i32,
                        )
                    },
                    "vae res1",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_rms_norm_f16(
                            ctx.raw,
                            scratch.h_norm.ptr,
                            scratch.h_buf.ptr,
                            self.arena.ptr(&format!("{}.norm2.weight", pfx)),
                            m_tot as i32,
                            dim as i32,
                            1e-5,
                        )
                    },
                    "vae norm2",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_linear_f16(
                            ctx.raw,
                            scratch.h_norm.ptr,
                            self.arena.ptr(&w1_w_name),
                            self.arena.ptr(&format!("{}.ff.w1.bias", pfx)),
                            scratch.mlp_w1.ptr,
                            m_tot as i32,
                            (ffn * 2) as i32,
                            dim as i32,
                        )
                    },
                    "vae ff_w1_f16",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_swiglu_f16(
                            ctx.raw,
                            scratch.mlp_act.ptr,
                            scratch.mlp_w1.ptr,
                            m_tot as i32,
                            ffn as i32,
                        )
                    },
                    "vae swiglu",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_linear_f16(
                            ctx.raw,
                            scratch.mlp_act.ptr,
                            self.arena.ptr(&w2_w_name),
                            std::ptr::null(),
                            scratch.proj_tmp.ptr,
                            m_tot as i32,
                            dim as i32,
                            ffn as i32,
                        )
                    },
                    "vae ff_w2_f16",
                );
                cuda_check(
                    unsafe {
                        ffi::h3_add_scaled_residual_f16(
                            ctx.raw,
                            scratch.h_buf.ptr,
                            scratch.proj_tmp.ptr,
                            self.arena.ptr(&format!("{}.ff.w2.bias", pfx)),
                            self.arena.ptr(&format!("{}.scale2", pfx)),
                            m_tot as i32,
                            dim as i32,
                        )
                    },
                    "vae res2",
                );
            }
        }

        // 6. norm_out (LayerNorm, first thw tokens per tile) + batched FP16 proj_out + unpatchify
        for b in 0..b_cnt {
            cuda_check(
                unsafe {
                    ffi::h3_layer_norm_f16(
                        ctx.raw,
                        scratch.h_norm.offset_ptr(b * thw * dim * 2),
                        scratch.h_buf.offset_ptr(b * s * dim * 2),
                        self.arena.ptr("decoder.norm_out.weight"),
                        self.arena.ptr("decoder.norm_out.bias"),
                        thw as i32,
                        dim as i32,
                        1e-5,
                    )
                },
                "vae norm_out",
            );
        }
        cuda_check(
            unsafe {
                ffi::h3_linear_f16(
                    ctx.raw,
                    scratch.h_norm.ptr,
                    self.arena.ptr("decoder.proj_out.weight"),
                    self.arena.ptr("decoder.proj_out.bias"),
                    scratch.proj_out.ptr,
                    b_thw as i32,
                    3072,
                    dim as i32,
                )
            },
            "vae proj_out",
        );

        let tile_f32 = 3 * (t * 4) * (lh * 16) * (lw * 16);
        for b in 0..b_cnt {
            cuda_check(
                unsafe {
                    ffi::h3_vae_vit3d_unpatchify(
                        ctx.raw,
                        scratch.proj_out.offset_ptr(b * thw * 3072 * 2),
                        scratch.pix_gpu.offset_ptr(b * tile_f32 * 4) as *mut f32,
                        t as i32,
                        lh as i32,
                        lw as i32,
                    )
                },
                "vae unpatchify",
            );
        }

        let copy_bytes = b_cnt * tile_f32 * 4;
        scratch
            .pix_gpu
            .copy_to_host(&mut scratch.pix_pinned.as_mut_slice()[..copy_bytes], stream);
        ctx.sync();

        let pix_slice = unsafe {
            std::slice::from_raw_parts_mut(scratch.pix_pinned.ptr as *mut f32, b_cnt * tile_f32)
        };
        (pix_slice, tile_f32)
    }

    /// Spatially tiled decode of one temporal clip [24, t, lh, lw] -> raw [3, t*4, H, W]
    fn tiled_decode_clip(
        &self,
        ctx: &GpuContext,
        scratch: &mut VaeDecodeScratch,
        z_clip: &[f32],
        t: usize,
        lh: usize,
        lw: usize,
        use_int8: bool,
    ) -> Vec<f32> {
        let height = lh * VAE_RATIO;
        let width = lw * VAE_RATIO;
        let out_t = t * VAE_RATIO_T;
        let (y_idx, y_len, y_ov) = Self::split_tiles(height);
        let (x_idx, x_len, x_ov) = Self::split_tiles(width);

        // Fast path: single tile
        if y_idx.len() == 1 && x_idx.len() == 1 {
            let (pix, tile_f32) =
                self.decode_tiles_batched_gpu(ctx, scratch, &[z_clip.to_vec()], t, lh, lw, use_int8);
            return pix[..tile_f32].to_vec();
        }

        // Extract all spatial sub-tiles (all share identical (zl, zlw) from split_tiles!)
        let ny = y_idx.len();
        let nx = x_idx.len();
        let zl = y_len[0] / VAE_RATIO;
        let zlw = x_len[0] / VAE_RATIO;
        let mut all_z_sub: Vec<Vec<f32>> = Vec::with_capacity(ny * nx);
        for &i_pos in &y_idx {
            let zi = i_pos / VAE_RATIO;
            for &j_pos in &x_idx {
                let zj = j_pos / VAE_RATIO;
                let mut z_sub = vec![0.0f32; 24 * t * zl * zlw];
                for c in 0..24 {
                    for tt in 0..t {
                        for yy in 0..zl {
                            let src_off = ((c * t + tt) * lh + (zi + yy)) * lw + zj;
                            let dst_off = ((c * t + tt) * zl + yy) * zlw;
                            z_sub[dst_off..dst_off + zlw]
                                .copy_from_slice(&z_clip[src_off..src_off + zlw]);
                        }
                    }
                }
                all_z_sub.push(z_sub);
            }
        }

        // Decode & blend row-by-row directly out of pinned DMA memory (zero extra tile Vec allocations!)
        let mut canvas = vec![0.0f32; 3 * out_t * height * width];
        let mut strip: Option<(Vec<f32>, usize)> = None; // [3, out_t, y_ov, width]
        let mut out_y = 0usize;
        let mut cur_batch_start = usize::MAX;
        let mut cur_batch_end = 0usize;
        let mut tile_f32_cached = 0usize;

        for (i, &i_len) in y_len.iter().enumerate() {
            let mut new_strip: Option<Vec<f32>> = if i < ny - 1 {
                Some(vec![0.0f32; 3 * out_t * y_ov[i] * width])
            } else {
                None
            };
            let mut left_tail: Option<(Vec<f32>, usize)> = None; // [3, out_t, tile_h, x_ov]
            let mut out_x = 0usize;
            let mut row_written_h = 0usize;

            for (j, (&j_pos, &j_len)) in x_idx.iter().zip(x_len.iter()).enumerate() {
                let flat_idx = i * nx + j;
                if flat_idx < cur_batch_start || flat_idx >= cur_batch_end {
                    let b_end = (flat_idx + scratch.max_batch).min(all_z_sub.len());
                    let (_, tf) = self.decode_tiles_batched_gpu(
                        ctx,
                        scratch,
                        &all_z_sub[flat_idx..b_end],
                        t,
                        zl,
                        zlw,
                        use_int8,
                    );
                    cur_batch_start = flat_idx;
                    cur_batch_end = b_end;
                    tile_f32_cached = tf;
                }
                let local_b = flat_idx - cur_batch_start;
                let tile = unsafe {
                    std::slice::from_raw_parts_mut(
                        (scratch.pix_pinned.ptr as *mut f32).add(local_b * tile_f32_cached),
                        tile_f32_cached,
                    )
                };
                let tile_h = i_len;
                let tile_w = j_len;

                // Blend top overlap with previous row's strip
                if i > 0 {
                    let (ref st_buf, st_h) = *strip.as_ref().unwrap();
                    let ov = y_ov[i - 1].min(st_h).min(tile_h);
                    for c in 0..3 {
                        for tt in 0..out_t {
                            for yy in 0..ov {
                                let wb = yy as f32 / ov as f32;
                                let wa = 1.0 - wb;
                                let st_row = ((c * out_t + tt) * st_h + yy) * width + j_pos;
                                let t_row = ((c * out_t + tt) * tile_h + yy) * tile_w;
                                for xx in 0..tile_w {
                                    tile[t_row + xx] =
                                        st_buf[st_row + xx] * wa + tile[t_row + xx] * wb;
                                }
                            }
                        }
                    }
                }

                // Blend left overlap with previous tile's right tail
                if j > 0 {
                    let (ref lt_buf, lt_w) = *left_tail.as_ref().unwrap();
                    let ov = x_ov[j - 1].min(lt_w).min(tile_w);
                    for c in 0..3 {
                        for tt in 0..out_t {
                            for yy in 0..tile_h {
                                let lt_row = ((c * out_t + tt) * tile_h + yy) * lt_w;
                                let t_row = ((c * out_t + tt) * tile_h + yy) * tile_w;
                                for xx in 0..ov {
                                    let wb = xx as f32 / ov as f32;
                                    let wa = 1.0 - wb;
                                    tile[t_row + xx] =
                                        lt_buf[lt_row + xx] * wa + tile[t_row + xx] * wb;
                                }
                            }
                        }
                    }
                }

                // Save right tail & trim right overlap
                let keep_w = if j < x_idx.len() - 1 {
                    let ov = x_ov[j];
                    let mut lt = vec![0.0f32; 3 * out_t * tile_h * ov];
                    for c in 0..3 {
                        for tt in 0..out_t {
                            for yy in 0..tile_h {
                                let src = ((c * out_t + tt) * tile_h + yy) * tile_w + (tile_w - ov);
                                let dst = ((c * out_t + tt) * tile_h + yy) * ov;
                                lt[dst..dst + ov].copy_from_slice(&tile[src..src + ov]);
                            }
                        }
                    }
                    left_tail = Some((lt, ov));
                    tile_w - ov
                } else {
                    left_tail = None;
                    tile_w
                };

                // Save bottom strip & trim bottom overlap
                let keep_h = if i < y_idx.len() - 1 {
                    let ov = y_ov[i];
                    let ns = new_strip.as_mut().unwrap();
                    for c in 0..3 {
                        for tt in 0..out_t {
                            for yy in 0..ov {
                                let src =
                                    ((c * out_t + tt) * tile_h + (tile_h - ov + yy)) * tile_w;
                                let dst = ((c * out_t + tt) * ov + yy) * width + out_x;
                                ns[dst..dst + keep_w].copy_from_slice(&tile[src..src + keep_w]);
                            }
                        }
                    }
                    tile_h - ov
                } else {
                    tile_h
                };

                // Copy kept interior into canvas
                for c in 0..3 {
                    for tt in 0..out_t {
                        for yy in 0..keep_h {
                            let src = ((c * out_t + tt) * tile_h + yy) * tile_w;
                            let dst = ((c * out_t + tt) * height + (out_y + yy)) * width + out_x;
                            canvas[dst..dst + keep_w].copy_from_slice(&tile[src..src + keep_w]);
                        }
                    }
                }
                row_written_h = keep_h;
                out_x += keep_w;
            }
            strip = new_strip.map(|b| (b, y_ov[i]));
            out_y += row_written_h;
        }
        canvas
    }

    pub fn decode_output_frames(z_t: usize) -> usize {
        if z_t == 1 {
            return 1;
        }
        let (pad_tokens, num_chunks) = Self::decode_temporal_chunks(z_t);
        let z_len = z_t + pad_tokens;
        let chunk_dec = TOKENS_CHUNK_SIZE * VAE_RATIO_T;
        let split_count = 2usize;
        let mut total = 0usize;
        let mut final_ov = 0usize;
        for i in 0..num_chunks {
            let ts = i * TOKENS_CHUNK_SIZE;
            let te = ts + TOKENS_CHUNK_SIZE + TOKEN_OVERLAP;
            let clip_tok = te.min(z_len).saturating_sub(ts.min(z_len));
            let clip_f = clip_tok * VAE_RATIO_T;
            for j in 0..split_count {
                let fs = j * chunk_dec;
                let fe = (fs + chunk_dec).min(clip_f);
                let cf = fe.saturating_sub(fs + FRAME_PRE_PADDING);
                if j == 0 {
                    total += cf;
                } else {
                    final_ov = cf;
                }
            }
        }
        total += final_ov;
        let intra_tail = CLIP_LENGTH % VAE_RATIO_T; // 1
        let pad_frames: usize = (0..pad_tokens)
            .map(|k| {
                if (z_t + k) % TOKENS_CHUNK_SIZE == 0 {
                    intra_tail
                } else {
                    VAE_RATIO_T
                }
            })
            .sum();
        total - pad_frames
    }

    fn decode_temporal_chunks(z_len: usize) -> (usize, usize) {
        let mut pseudo = z_len + TOKEN_DROP;
        let mut pad = (TOKENS_CHUNK_SIZE - (pseudo % TOKENS_CHUNK_SIZE)) % TOKENS_CHUNK_SIZE;
        pseudo += pad;
        let mut num_chunks = pseudo / TOKENS_CHUNK_SIZE - 1;
        if num_chunks < 1 {
            pad += TOKENS_CHUNK_SIZE;
            num_chunks += 1;
        }
        (pad, num_chunks)
    }

    /// Full MiniMax H3 Video VAE Decode (exact FP16 default):
    /// z: [24, T_lat, H_lat, W_lat] normalized f32 -> returns [T_out, 3, H, W] f32 in [0, 1] (frame-major!)
    pub fn decode_video(
        &self,
        ctx: &GpuContext,
        z: &[f32],
        z_t: usize,
        lh: usize,
        lw: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        self.decode_video_with_mode(ctx, z, z_t, lh, lw, false)
    }

    /// Full MiniMax H3 Video VAE Decode with optional W8A8 CUTLASS INT8 mode (`use_int8 = true`).
    pub fn decode_video_with_mode(
        &self,
        ctx: &GpuContext,
        z: &[f32],
        z_t: usize,
        lh: usize,
        lw: usize,
        use_int8: bool,
    ) -> (Vec<f32>, usize, usize, usize) {
        let height = lh * VAE_RATIO;
        let width = lw * VAE_RATIO;
        let out_frames = Self::decode_output_frames(z_t);
        let mut out_tchw = vec![0.0f32; out_frames * 3 * height * width];
        let eff_int8 = use_int8 && !self.dec_int8_w.is_empty();

        // Pre-allocate reusable GPU scratch ONCE for all temporal chunks (up to 14 tiles/batch -> ~2.2 GiB VRAM!)
        let (_, y_len, _) = Self::split_tiles(height);
        let (_, x_len, _) = Self::split_tiles(width);
        let tile_lh = y_len[0] / VAE_RATIO;
        let tile_lw = x_len[0] / VAE_RATIO;
        let total_tiles = y_len.len() * x_len.len();
        let max_t = if z_t == 1 {
            TOKENS_CHUNK_SIZE
        } else {
            TOKENS_CHUNK_SIZE + TOKEN_OVERLAP
        };
        let max_batch = total_tiles.min(14).max(1);
        let mut scratch = VaeDecodeScratch::alloc(ctx, max_batch, max_t, tile_lh, tile_lw, eff_int8);

        let finalize_write = |part_cthw: &[f32], part_t: usize, write_pos: &mut usize, dst: &mut [f32]| {
            let hw = height * width;
            let copy_t = part_t.min(out_frames.saturating_sub(*write_pos));
            if copy_t == 0 {
                return;
            }
            let frame_stride = 3 * hw;
            let dst_slice = &mut dst[*write_pos * frame_stride..(*write_pos + copy_t) * frame_stride];
            std::thread::scope(|sc| {
                let nthreads = copy_t.min(8);
                let chunk_f = (copy_t + nthreads - 1) / nthreads;
                for (ti, chunk) in dst_slice.chunks_mut(chunk_f * frame_stride).enumerate() {
                    let f0 = ti * chunk_f;
                    let nf = chunk.len() / frame_stride;
                    sc.spawn(move || {
                        for local_f in 0..nf {
                            let ft = f0 + local_f;
                            let dst_f = local_f * frame_stride;
                            for c in 0..3 {
                                let src_c = (c * part_t + ft) * hw;
                                let dst_c = dst_f + c * hw;
                                let m = IMAGENET_MEAN[c];
                                let s = IMAGENET_STD[c];
                                let src_row = &part_cthw[src_c..src_c + hw];
                                let dst_row = &mut chunk[dst_c..dst_c + hw];
                                for p in 0..hw {
                                    dst_row[p] = (src_row[p] * s + m).clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
                }
            });
            *write_pos += copy_t;
        };

        let mut write_pos = 0usize;

        if z_t == 1 {
            // Repeat 1 latent to TOKENS_CHUNK_SIZE (5), decode, keep frame index FRAME_PRE_PADDING (3)
            let mut z_rep = vec![0.0f32; 24 * TOKENS_CHUNK_SIZE * lh * lw];
            for c in 0..24 {
                for tt in 0..TOKENS_CHUNK_SIZE {
                    let src = c * lh * lw;
                    let dst = (c * TOKENS_CHUNK_SIZE + tt) * lh * lw;
                    z_rep[dst..dst + lh * lw].copy_from_slice(&z[src..src + lh * lw]);
                }
            }
            let clip_dec = self.tiled_decode_clip(ctx, &mut scratch, &z_rep, TOKENS_CHUNK_SIZE, lh, lw, eff_int8);
            let full_t = TOKENS_CHUNK_SIZE * VAE_RATIO_T;
            let hw = height * width;
            let mut single = vec![0.0f32; 3 * hw];
            for c in 0..3 {
                let src = (c * full_t + FRAME_PRE_PADDING) * hw;
                single[c * hw..(c + 1) * hw].copy_from_slice(&clip_dec[src..src + hw]);
            }
            finalize_write(&single, 1, &mut write_pos, &mut out_tchw);
            return (out_tchw, out_frames, height, width);
        }

        let (pad_tokens, num_chunks) = Self::decode_temporal_chunks(z_t);
        let z_padded_t = z_t + pad_tokens;
        let mut z_pad = vec![0.0f32; 24 * z_padded_t * lh * lw];
        for c in 0..24 {
            for tt in 0..z_padded_t {
                let src_t = tt.min(z_t - 1);
                let src = (c * z_t + src_t) * lh * lw;
                let dst = (c * z_padded_t + tt) * lh * lw;
                z_pad[dst..dst + lh * lw].copy_from_slice(&z[src..src + lh * lw]);
            }
        }

        let chunk_dec = TOKENS_CHUNK_SIZE * VAE_RATIO_T; // 20
        let hw = height * width;
        let mut dec_overlap: Option<(Vec<f32>, usize)> = None;

        for i in 0..num_chunks {
            let ts = i * TOKENS_CHUNK_SIZE;
            let te = (ts + TOKENS_CHUNK_SIZE + TOKEN_OVERLAP).min(z_padded_t);
            let ct = te - ts;
            let mut z_clip = vec![0.0f32; 24 * ct * lh * lw];
            for c in 0..24 {
                for tt in 0..ct {
                    let src = (c * z_padded_t + ts + tt) * lh * lw;
                    let dst = (c * ct + tt) * lh * lw;
                    z_clip[dst..dst + lh * lw].copy_from_slice(&z_pad[src..src + lh * lw]);
                }
            }

            let clip_dec = self.tiled_decode_clip(ctx, &mut scratch, &z_clip, ct, lh, lw, eff_int8);
            let clip_f = ct * VAE_RATIO_T;

            for j in 0..2usize {
                let fs = j * chunk_dec;
                let fe = (fs + chunk_dec).min(clip_f);
                let drop_s = fs + FRAME_PRE_PADDING;
                if drop_s >= fe {
                    continue;
                }
                let sub_t = fe - drop_s;
                let mut sub = vec![0.0f32; 3 * sub_t * hw];
                for c in 0..3 {
                    for ft in 0..sub_t {
                        let src = (c * clip_f + drop_s + ft) * hw;
                        let dst = (c * sub_t + ft) * hw;
                        sub[dst..dst + hw].copy_from_slice(&clip_dec[src..src + hw]);
                    }
                }

                if j == 0 {
                    if let Some((ov_buf, ov_t)) = dec_overlap.take() {
                        let blend_n = FRAME_OVERLAP.min(ov_t).min(sub_t);
                        for c in 0..3 {
                            for ft in 0..blend_n {
                                let wb = ft as f32 / blend_n as f32;
                                let wa = 1.0 - wb;
                                let src_a = (c * ov_t + (ov_t - blend_n + ft)) * hw;
                                let dst_b = (c * sub_t + ft) * hw;
                                for p in 0..hw {
                                    sub[dst_b + p] = ov_buf[src_a + p] * wa + sub[dst_b + p] * wb;
                                }
                            }
                        }
                    }
                    finalize_write(&sub, sub_t, &mut write_pos, &mut out_tchw);
                } else {
                    dec_overlap = Some((sub, sub_t));
                }
            }

            if i == num_chunks - 1 {
                if let Some((ov_buf, ov_t)) = dec_overlap.take() {
                    finalize_write(&ov_buf, ov_t, &mut write_pos, &mut out_tchw);
                }
            }
        }

        (out_tchw, out_frames, height, width)
    }

    // ========================================================================
    // Video VAE Encoder (EncoderFCN3D)
    // Input: rgb_cthw [3, T, H, W] float32 in [0, 1] -> normalized latent [24, T_lat, H/16, W/16]
    // ========================================================================

    fn run_causal_conv3d(
        &self,
        ctx: &GpuContext,
        x: &GpuBuf,
        w_name: &str,
        b_name: &str,
        residual: Option<&GpuBuf>,
        col_ws: &mut GpuBuf,
        gemm_ws: &mut GpuBuf,
        cin: usize,
        cout: usize,
        tin: usize,
        hin: usize,
        win: usize,
        ksize: usize,
        st: usize,
        sh: usize,
        sw: usize,
        pad_t: usize,
        pad_top: usize,
        pad_left: usize,
        pad_bottom: usize,
        pad_right: usize,
    ) -> (GpuBuf, usize, usize, usize) {
        let pad_front = pad_t * 2;
        let tout = if ksize == 1 {
            tin
        } else {
            (tin + pad_front - ksize) / st + 1
        };
        let hout = if ksize == 1 {
            hin
        } else {
            (hin + pad_top + pad_bottom - ksize) / sh + 1
        };
        let wout = if ksize == 1 {
            win
        } else {
            (win + pad_left + pad_right - ksize) / sw + 1
        };

        let m = tout * hout * wout;
        let k = cin * ksize * ksize * ksize;
        let need_col = m * k * 2;
        let need_gemm = m * cout * 2;
        if col_ws.bytes < need_col {
            *col_ws = GpuBuf::alloc(need_col);
        }
        if gemm_ws.bytes < need_gemm {
            *gemm_ws = GpuBuf::alloc(need_gemm);
        }
        let out_buf = GpuBuf::alloc(cout * m * 2);

        cuda_check(
            unsafe {
                ffi::h3_vae_causal_conv3d_f16(
                    ctx.raw,
                    x.ptr,
                    self.arena.ptr(w_name),
                    self.arena.ptr(b_name),
                    residual.map_or(std::ptr::null(), |r| r.ptr),
                    out_buf.ptr,
                    col_ws.ptr,
                    gemm_ws.ptr,
                    cin as i32,
                    cout as i32,
                    tin as i32,
                    hin as i32,
                    win as i32,
                    ksize as i32,
                    st as i32,
                    sh as i32,
                    sw as i32,
                    pad_front as i32,
                    pad_top as i32,
                    pad_left as i32,
                    tout as i32,
                    hout as i32,
                    wout as i32,
                )
            },
            w_name,
        );
        (out_buf, tout, hout, wout)
    }

    fn encode_tile_moments(
        &self,
        ctx: &GpuContext,
        x_norm_f16: &[u16],
        t: usize,
        h: usize,
        w: usize,
        col_ws: &mut GpuBuf,
        gemm_ws: &mut GpuBuf,
    ) -> (Vec<f32>, usize, usize, usize) {
        let stream = ctx.compute_stream();
        let x_gpu = GpuBuf::alloc(x_norm_f16.len() * 2);
        let bytes = unsafe {
            std::slice::from_raw_parts(x_norm_f16.as_ptr() as *const u8, x_norm_f16.len() * 2)
        };
        x_gpu.copy_from_host(bytes, stream);

        // conv_in: 3 -> 128, k=3, pad=1
        let (mut cur, mut ct, mut ch, mut cw) = self.run_causal_conv3d(
            ctx,
            &x_gpu,
            "encoder.conv_in.weight",
            "encoder.conv_in.bias",
            None,
            col_ws,
            gemm_ws,
            3,
            128,
            t,
            h,
            w,
            3,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
        );
        drop(x_gpu);

        let ch_mult = [1usize, 2, 2, 4, 4, 8];
        let space_down = [2usize, 2, 2, 2, 1, 1];
        let time_down = [1usize, 2, 2, 1, 1, 1];
        let block_mid: Vec<usize> = ch_mult.iter().map(|&m| 128 * m).collect();
        let mut cur_c = 128usize;

        for lvl in 0..6 {
            let out_c = block_mid[lvl];
            for blk in 0..2 {
                let pfx = format!("encoder.down.{}.block.{}", lvl, blk);
                let in_c = cur_c;

                // norm1 + silu
                let norm1 = GpuBuf::alloc(in_c * ct * ch * cw * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_group_norm_3d_f16(
                            ctx.raw,
                            cur.ptr,
                            self.arena.ptr(&format!("{}.norm1.weight", pfx)),
                            self.arena.ptr(&format!("{}.norm1.bias", pfx)),
                            norm1.ptr,
                            in_c as i32,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                            32,
                            1e-6,
                            1,
                        )
                    },
                    "enc norm1",
                );
                let (h1, _, _, _) = self.run_causal_conv3d(
                    ctx,
                    &norm1,
                    &format!("{}.conv1.weight", pfx),
                    &format!("{}.conv1.bias", pfx),
                    None,
                    col_ws,
                    gemm_ws,
                    in_c,
                    out_c,
                    ct,
                    ch,
                    cw,
                    3,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                );
                drop(norm1);

                // shortcut if in_c != out_c
                let res = if in_c != out_c {
                    let (sc, _, _, _) = self.run_causal_conv3d(
                        ctx,
                        &cur,
                        &format!("{}.nin_shortcut.weight", pfx),
                        &format!("{}.nin_shortcut.bias", pfx),
                        None,
                        col_ws,
                        gemm_ws,
                        in_c,
                        out_c,
                        ct,
                        ch,
                        cw,
                        1,
                        1,
                        1,
                        1,
                        0,
                        0,
                        0,
                        0,
                        0,
                    );
                    sc
                } else {
                    cur
                };

                let norm2 = GpuBuf::alloc(out_c * ct * ch * cw * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_group_norm_3d_f16(
                            ctx.raw,
                            h1.ptr,
                            self.arena.ptr(&format!("{}.norm2.weight", pfx)),
                            self.arena.ptr(&format!("{}.norm2.bias", pfx)),
                            norm2.ptr,
                            out_c as i32,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                            32,
                            1e-6,
                            1,
                        )
                    },
                    "enc norm2",
                );
                drop(h1);
                let (h2, _, _, _) = self.run_causal_conv3d(
                    ctx,
                    &norm2,
                    &format!("{}.conv2.weight", pfx),
                    &format!("{}.conv2.bias", pfx),
                    Some(&res),
                    col_ws,
                    gemm_ws,
                    out_c,
                    out_c,
                    ct,
                    ch,
                    cw,
                    3,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                );
                drop(norm2);
                drop(res);
                cur = h2;
                cur_c = out_c;
            }

            // Downsample
            if space_down[lvl] * time_down[lvl] > 1 {
                let sd = space_down[lvl];
                let td = time_down[lvl];
                let (pad_l, pad_r, pad_t_sp, pad_b) = if sd == 2 { (0, 1, 0, 1) } else { (0, 0, 0, 0) };
                let (ds, nt, nh, nw) = self.run_causal_conv3d(
                    ctx,
                    &cur,
                    &format!("encoder.down.{}.downsample.conv.weight", lvl),
                    &format!("encoder.down.{}.downsample.conv.bias", lvl),
                    None,
                    col_ws,
                    gemm_ws,
                    cur_c,
                    cur_c,
                    ct,
                    ch,
                    cw,
                    3,
                    td,
                    sd,
                    sd,
                    1,
                    pad_t_sp,
                    pad_l,
                    pad_b,
                    pad_r,
                );
                cur = ds;
                ct = nt;
                ch = nh;
                cw = nw;
            }
        }

        // norm_out + silu -> conv_out (1024 -> 48) -> quant_conv (48 -> 48, 1x1x1)
        let norm_out = GpuBuf::alloc(cur_c * ct * ch * cw * 2);
        cuda_check(
            unsafe {
                ffi::h3_vae_group_norm_3d_f16(
                    ctx.raw,
                    cur.ptr,
                    self.arena.ptr("encoder.norm_out.weight"),
                    self.arena.ptr("encoder.norm_out.bias"),
                    norm_out.ptr,
                    cur_c as i32,
                    ct as i32,
                    ch as i32,
                    cw as i32,
                    32,
                    1e-6,
                    1,
                )
            },
            "enc norm_out",
        );
        drop(cur);
        let (co, _, _, _) = self.run_causal_conv3d(
            ctx,
            &norm_out,
            "encoder.conv_out.weight",
            "encoder.conv_out.bias",
            None,
            col_ws,
            gemm_ws,
            cur_c,
            48,
            ct,
            ch,
            cw,
            3,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
        );
        drop(norm_out);
        let (moments, _, _, _) = self.run_causal_conv3d(
            ctx,
            &co,
            "quant_conv.weight",
            "quant_conv.bias",
            None,
            col_ws,
            gemm_ws,
            48,
            48,
            ct,
            ch,
            cw,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
        );
        drop(co);

        // Download first 24 channels (mean) as f16 -> convert to f32
        let n_elems = 24 * ct * ch * cw;
        let mut f16_host = vec![0u16; n_elems];
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(f16_host.as_mut_ptr() as *mut u8, n_elems * 2)
        };
        // Only first half (24 channels) of moments [48, ct, ch, cw]
        cuda_check(
            unsafe {
                ffi::h3_cuda_memcpy_d2h_async(
                    dst_bytes.as_mut_ptr() as *mut c_void,
                    moments.ptr,
                    n_elems * 2,
                    stream,
                )
            },
            "download moments",
        );
        ctx.sync();

        let mean_f32: Vec<f32> = f16_host.into_iter().map(f16_bits_to_f32).collect();
        (mean_f32, ct, ch, cw)
    }

    fn tiled_encode_clip(
        &self,
        ctx: &GpuContext,
        x_norm_f16: &[u16],
        t: usize,
        h: usize,
        w: usize,
        col_ws: &mut GpuBuf,
        gemm_ws: &mut GpuBuf,
    ) -> (Vec<f32>, usize, usize, usize) {
        let (y_idx, y_len, y_ov) = Self::split_tiles(h);
        let (x_idx, x_len, x_ov) = Self::split_tiles(w);
        if y_idx.len() == 1 && x_idx.len() == 1 {
            return self.encode_tile_moments(ctx, x_norm_f16, t, h, w, col_ws, gemm_ws);
        }

        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;
        let mut tile_rows: Vec<Vec<(Vec<f32>, usize, usize, usize)>> = Vec::new();
        let mut lt = 0usize;

        for (&i_pos, &i_len) in y_idx.iter().zip(y_len.iter()) {
            let mut row = Vec::new();
            for (&j_pos, &j_len) in x_idx.iter().zip(x_len.iter()) {
                let mut sub = vec![0u16; 3 * t * i_len * j_len];
                for c in 0..3 {
                    for tt in 0..t {
                        for yy in 0..i_len {
                            let src = ((c * t + tt) * h + (i_pos + yy)) * w + j_pos;
                            let dst = ((c * t + tt) * i_len + yy) * j_len;
                            sub[dst..dst + j_len]
                                .copy_from_slice(&x_norm_f16[src..src + j_len]);
                        }
                    }
                }
                let res = self.encode_tile_moments(ctx, &sub, t, i_len, j_len, col_ws, gemm_ws);
                lt = res.1;
                row.push(res);
            }
            tile_rows.push(row);
        }

        let lat_y_ov: Vec<usize> = y_ov.iter().map(|&o| o / VAE_RATIO).collect();
        let lat_x_ov: Vec<usize> = x_ov.iter().map(|&o| o / VAE_RATIO).collect();

        let mut out = vec![0.0f32; 24 * lt * lh * lw];
        let mut out_y = 0usize;
        for i in 0..tile_rows.len() {
            let mut out_x = 0usize;
            let mut keep_h_row = 0usize;
            for j in 0..tile_rows[i].len() {
                let (ref raw_tile, _, th, tw) = tile_rows[i][j];
                let mut tile = raw_tile.clone();
                if i > 0 {
                    let (ref prev, _, pth, ptw) = tile_rows[i - 1][j];
                    let ov = lat_y_ov[i - 1].min(pth).min(th);
                    for c in 0..24 {
                        for tt in 0..lt {
                            for yy in 0..ov {
                                let wb = yy as f32 / ov as f32;
                                let wa = 1.0 - wb;
                                let pa = ((c * lt + tt) * pth + (pth - ov + yy)) * ptw;
                                let pb = ((c * lt + tt) * th + yy) * tw;
                                for xx in 0..tw {
                                    tile[pb + xx] = prev[pa + xx] * wa + tile[pb + xx] * wb;
                                }
                            }
                        }
                    }
                }
                if j > 0 {
                    let (ref prev, _, pth, ptw) = tile_rows[i][j - 1];
                    let ov = lat_x_ov[j - 1].min(ptw).min(tw);
                    for c in 0..24 {
                        for tt in 0..lt {
                            for yy in 0..th {
                                let pa = ((c * lt + tt) * pth + yy) * ptw + (ptw - ov);
                                let pb = ((c * lt + tt) * th + yy) * tw;
                                for xx in 0..ov {
                                    let wb = xx as f32 / ov as f32;
                                    let wa = 1.0 - wb;
                                    tile[pb + xx] = prev[pa + xx] * wa + tile[pb + xx] * wb;
                                }
                            }
                        }
                    }
                }
                let kh = if i < tile_rows.len() - 1 { th - lat_y_ov[i] } else { th };
                let kw = if j < tile_rows[i].len() - 1 { tw - lat_x_ov[j] } else { tw };
                for c in 0..24 {
                    for tt in 0..lt {
                        for yy in 0..kh {
                            let src = ((c * lt + tt) * th + yy) * tw;
                            let dst = ((c * lt + tt) * lh + (out_y + yy)) * lw + out_x;
                            out[dst..dst + kw].copy_from_slice(&tile[src..src + kw]);
                        }
                    }
                }
                keep_h_row = kh;
                out_x += kw;
            }
            out_y += keep_h_row;
        }
        (out, lt, lh, lw)
    }

    /// Encode RGB video frames [T, H, W, 3] in [0, 1] -> normalized latent [24, T_lat, H/16, W/16].
    /// Uses fast NDHWC CUTLASS Conv3dFprop path unless H3_VAE_ENC_LEGACY=1.
    pub fn encode_video(
        &self,
        ctx: &GpuContext,
        rgb_thwc: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        if std::env::var("H3_VAE_ENC_LEGACY")
            .map(|s| s == "1")
            .unwrap_or(false)
        {
            return self.encode_video_legacy(ctx, rgb_thwc, t, h, w);
        }
        self.encode_video_fast(ctx, rgb_thwc, t, h, w)
    }

    /// Original im2col + cuBLAS Video VAE Encoder (kept for A/B verification via H3_VAE_ENC_LEGACY=1)
    pub fn encode_video_legacy(
        &self,
        ctx: &GpuContext,
        rgb_thwc: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;

        let normalize_clip = |t_start: usize, t_end: usize, pad_to: usize| -> Vec<u16> {
            let ct = pad_to.max(t_end - t_start);
            let mut out = vec![0u16; 3 * ct * h * w];
            for tt in 0..ct {
                let src_t = (t_start + tt).min(t_end - 1);
                for yy in 0..h {
                    for xx in 0..w {
                        let p = ((src_t * h + yy) * w + xx) * 3;
                        for c in 0..3 {
                            let v = (rgb_thwc[p + c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                            out[((c * ct + tt) * h + yy) * w + xx] = f32_to_f16_bits(v);
                        }
                    }
                }
            }
            out
        };

        let mut col_ws = GpuBuf::alloc(0);
        let mut gemm_ws = GpuBuf::alloc(0);
        let (raw_mean, lt) = if t == 1 {
            let clip_f16 = normalize_clip(0, 1, 1);
            let (m, ct, _, _) = self.tiled_encode_clip(ctx, &clip_f16, 1, h, w, &mut col_ws, &mut gemm_ws);
            // Take last temporal token (ct - 1)
            let mut single = vec![0.0f32; 24 * lh * lw];
            for c in 0..24 {
                let src = (c * ct + (ct - 1)) * lh * lw;
                single[c * lh * lw..(c + 1) * lh * lw].copy_from_slice(&m[src..src + lh * lw]);
            }
            (single, 1)
        } else {
            let n_clips = (t + CLIP_LENGTH - 1) / CLIP_LENGTH;
            let mut parts: Vec<(Vec<f32>, usize)> = Vec::with_capacity(n_clips);
            let mut total_lt = 0usize;
            for i in 0..n_clips {
                let ts = i * CLIP_LENGTH;
                let te = (ts + CLIP_LENGTH).min(t);
                let clip_f16 = normalize_clip(ts, te, CLIP_LENGTH);
                let (m, ct, _, _) = self.tiled_encode_clip(ctx, &clip_f16, CLIP_LENGTH, h, w, &mut col_ws, &mut gemm_ws);
                total_lt += ct;
                parts.push((m, ct));
            }
            let final_lt = total_lt.saturating_sub(TOKEN_DROP);
            let mut concat = vec![0.0f32; 24 * final_lt * lh * lw];
            for c in 0..24 {
                let mut cur_t = 0usize;
                for (m, ct) in &parts {
                    for tt in 0..*ct {
                        if cur_t >= final_lt {
                            break;
                        }
                        let src = (c * *ct + tt) * lh * lw;
                        let dst = (c * final_lt + cur_t) * lh * lw;
                        concat[dst..dst + lh * lw].copy_from_slice(&m[src..src + lh * lw]);
                        cur_t += 1;
                    }
                }
            }
            (concat, final_lt)
        };

        // Normalize by LATENTS_MEAN / LATENTS_STD
        let mut z = raw_mean;
        for c in 0..24 {
            let m = LATENTS_MEAN[c];
            let s = LATENTS_STD[c];
            let base = c * lt * lh * lw;
            for i in 0..(lt * lh * lw) {
                z[base + i] = (z[base + i] - m) / s;
            }
        }
        (z, lt, lh, lw)
    }

    // ========================================================================
    // Fast Video VAE Encoder (NDHWC + CUTLASS Conv3dFprop + Fused GN/SiLU/Pad
    // + Buffer Pool + Multi-Tile Batching)
    // ========================================================================

    fn w_ktrsc_ptr(&self, name: &str) -> *const c_void {
        self.enc_w_ktrsc
            .get(name)
            .unwrap_or_else(|| panic!("missing KTRSC encoder weight '{}'", name))
            .ptr
    }

    fn encode_tile_batch_ndhwc(
        &self,
        ctx: &GpuContext,
        pool: &mut EncBufPool,
        clip_rgb_gpu: &GpuBuf,
        t_src: usize,
        t_clip: usize,
        h_full: usize,
        w_full: usize,
        tile_h: usize,
        tile_w: usize,
        y0s: &[i32],
        x0s: &[i32],
        out_mean_ptr: *mut f32,
    ) -> (usize, usize, usize) {
        let n = y0s.len();
        assert!(n > 0 && n <= 32 && x0s.len() == n);

        // 1. Fused RGB normalize + tile extract + causal/reflect pad + C=3->8 pad
        let x0_pad = pool.get(n * (t_clip + 2) * (tile_h + 2) * (tile_w + 2) * 8 * 2);
        cuda_check(
            unsafe {
                ffi::h3_vae_rgb_f32_to_tiles_pad_ndhwc_f16(
                    ctx.raw,
                    clip_rgb_gpu.ptr as *const f32,
                    x0_pad.ptr,
                    y0s.as_ptr(),
                    x0s.as_ptr(),
                    n as i32,
                    t_src as i32,
                    t_clip as i32,
                    h_full as i32,
                    w_full as i32,
                    tile_h as i32,
                    tile_w as i32,
                )
            },
            "vae_rgb_to_tiles_pad",
        );

        // 2. conv_in: 8 -> 128, k=3, pad already applied
        let mut cur = pool.get(n * t_clip * tile_h * tile_w * 128 * 2);
        cuda_check(
            unsafe {
                ffi::h3_vae_conv3d_ndhwc_f16(
                    ctx.raw,
                    x0_pad.ptr,
                    self.w_ktrsc_ptr("encoder.conv_in.weight"),
                    self.arena.ptr("encoder.conv_in.bias"),
                    std::ptr::null(),
                    cur.ptr,
                    n as i32,
                    (t_clip + 2) as i32,
                    (tile_h + 2) as i32,
                    (tile_w + 2) as i32,
                    8,
                    128,
                    1,
                    1,
                    1,
                    t_clip as i32,
                    tile_h as i32,
                    tile_w as i32,
                )
            },
            "enc conv_in",
        );
        pool.put(x0_pad);

        let mut ct = t_clip;
        let mut ch = tile_h;
        let mut cw = tile_w;
        let mut cur_c = 128usize;

        let ch_mult = [1usize, 2, 2, 4, 4, 8];
        let space_down = [2usize, 2, 2, 2, 1, 1];
        let time_down = [1usize, 2, 2, 1, 1, 1];

        for lvl in 0..6 {
            let out_c = 128 * ch_mult[lvl];
            for blk in 0..2 {
                let pfx = format!("encoder.down.{}.block.{}", lvl, blk);
                let in_c = cur_c;

                // norm1 + silu + causal/reflect pad (2, 1, 1, 1, 1)
                let pad1 = pool.get(n * (ct + 2) * (ch + 2) * (cw + 2) * in_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_group_norm_silu_pad_ndhwc_f16(
                            ctx.raw,
                            cur.ptr,
                            self.arena.ptr(&format!("{}.norm1.weight", pfx)),
                            self.arena.ptr(&format!("{}.norm1.bias", pfx)),
                            pad1.ptr,
                            n as i32,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                            in_c as i32,
                            2,
                            1,
                            1,
                            1,
                            1,
                            1e-6,
                            1,
                        )
                    },
                    "enc norm1_pad",
                );

                // conv1: in_c -> out_c
                let h1 = pool.get(n * ct * ch * cw * out_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_conv3d_ndhwc_f16(
                            ctx.raw,
                            pad1.ptr,
                            self.w_ktrsc_ptr(&format!("{}.conv1.weight", pfx)),
                            self.arena.ptr(&format!("{}.conv1.bias", pfx)),
                            std::ptr::null(),
                            h1.ptr,
                            n as i32,
                            (ct + 2) as i32,
                            (ch + 2) as i32,
                            (cw + 2) as i32,
                            in_c as i32,
                            out_c as i32,
                            1,
                            1,
                            1,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                        )
                    },
                    "enc conv1",
                );
                pool.put(pad1);

                // shortcut 1x1x1 (direct cuBLAS linear on NDHWC [M, in_c] -> [M, out_c])
                let res = if in_c != out_c {
                    let sc = pool.get(n * ct * ch * cw * out_c * 2);
                    let m = n * ct * ch * cw;
                    cuda_check(
                        unsafe {
                            ffi::h3_linear_f16(
                                ctx.raw,
                                cur.ptr,
                                self.arena.ptr(&format!("{}.nin_shortcut.weight", pfx)),
                                self.arena.ptr(&format!("{}.nin_shortcut.bias", pfx)),
                                sc.ptr,
                                m as i32,
                                out_c as i32,
                                in_c as i32,
                            )
                        },
                        "enc nin_shortcut",
                    );
                    pool.put(cur);
                    sc
                } else {
                    cur
                };

                // norm2 + silu + causal/reflect pad (2, 1, 1, 1, 1)
                let pad2 = pool.get(n * (ct + 2) * (ch + 2) * (cw + 2) * out_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_group_norm_silu_pad_ndhwc_f16(
                            ctx.raw,
                            h1.ptr,
                            self.arena.ptr(&format!("{}.norm2.weight", pfx)),
                            self.arena.ptr(&format!("{}.norm2.bias", pfx)),
                            pad2.ptr,
                            n as i32,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                            out_c as i32,
                            2,
                            1,
                            1,
                            1,
                            1,
                            1e-6,
                            1,
                        )
                    },
                    "enc norm2_pad",
                );
                pool.put(h1);

                // conv2: out_c -> out_c with fused bias + residual
                let h2 = pool.get(n * ct * ch * cw * out_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_conv3d_ndhwc_f16(
                            ctx.raw,
                            pad2.ptr,
                            self.w_ktrsc_ptr(&format!("{}.conv2.weight", pfx)),
                            self.arena.ptr(&format!("{}.conv2.bias", pfx)),
                            res.ptr,
                            h2.ptr,
                            n as i32,
                            (ct + 2) as i32,
                            (ch + 2) as i32,
                            (cw + 2) as i32,
                            out_c as i32,
                            out_c as i32,
                            1,
                            1,
                            1,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                        )
                    },
                    "enc conv2",
                );
                pool.put(pad2);
                pool.put(res);
                cur = h2;
                cur_c = out_c;
            }

            // Downsample
            if space_down[lvl] * time_down[lvl] > 1 {
                let sd = space_down[lvl];
                let td = time_down[lvl];
                let (pad_l, pad_r, pad_top, pad_bot) =
                    if sd == 2 { (0usize, 1usize, 0usize, 1usize) } else { (0, 0, 0, 0) };
                let dp = ct + 2;
                let hp = ch + pad_top + pad_bot;
                let wp = cw + pad_l + pad_r;
                let nt = (dp - 3) / td + 1;
                let nh = (hp - 3) / sd + 1;
                let nw = (wp - 3) / sd + 1;

                let pad_ds = pool.get(n * dp * hp * wp * cur_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_pad_ndhwc_f16(
                            ctx.raw,
                            cur.ptr,
                            pad_ds.ptr,
                            n as i32,
                            ct as i32,
                            ch as i32,
                            cw as i32,
                            cur_c as i32,
                            2,
                            pad_top as i32,
                            pad_bot as i32,
                            pad_l as i32,
                            pad_r as i32,
                        )
                    },
                    "enc ds_pad",
                );
                pool.put(cur);

                let ds = pool.get(n * nt * nh * nw * cur_c * 2);
                cuda_check(
                    unsafe {
                        ffi::h3_vae_conv3d_ndhwc_f16(
                            ctx.raw,
                            pad_ds.ptr,
                            self.w_ktrsc_ptr(&format!("encoder.down.{}.downsample.conv.weight", lvl)),
                            self.arena.ptr(&format!("encoder.down.{}.downsample.conv.bias", lvl)),
                            std::ptr::null(),
                            ds.ptr,
                            n as i32,
                            dp as i32,
                            hp as i32,
                            wp as i32,
                            cur_c as i32,
                            cur_c as i32,
                            td as i32,
                            sd as i32,
                            sd as i32,
                            nt as i32,
                            nh as i32,
                            nw as i32,
                        )
                    },
                    "enc ds_conv",
                );
                pool.put(pad_ds);
                cur = ds;
                ct = nt;
                ch = nh;
                cw = nw;
            }
        }

        // norm_out + silu + pad -> conv_out (1024 -> 48) -> quant_conv (48 -> 48, 1x1x1)
        let pad_out = pool.get(n * (ct + 2) * (ch + 2) * (cw + 2) * cur_c * 2);
        cuda_check(
            unsafe {
                ffi::h3_vae_group_norm_silu_pad_ndhwc_f16(
                    ctx.raw,
                    cur.ptr,
                    self.arena.ptr("encoder.norm_out.weight"),
                    self.arena.ptr("encoder.norm_out.bias"),
                    pad_out.ptr,
                    n as i32,
                    ct as i32,
                    ch as i32,
                    cw as i32,
                    cur_c as i32,
                    2,
                    1,
                    1,
                    1,
                    1,
                    1e-6,
                    1,
                )
            },
            "enc norm_out_pad",
        );
        pool.put(cur);

        let co = pool.get(n * ct * ch * cw * 48 * 2);
        cuda_check(
            unsafe {
                ffi::h3_vae_conv3d_ndhwc_f16(
                    ctx.raw,
                    pad_out.ptr,
                    self.w_ktrsc_ptr("encoder.conv_out.weight"),
                    self.arena.ptr("encoder.conv_out.bias"),
                    std::ptr::null(),
                    co.ptr,
                    n as i32,
                    (ct + 2) as i32,
                    (ch + 2) as i32,
                    (cw + 2) as i32,
                    cur_c as i32,
                    48,
                    1,
                    1,
                    1,
                    ct as i32,
                    ch as i32,
                    cw as i32,
                )
            },
            "enc conv_out",
        );
        pool.put(pad_out);

        let moments = pool.get(n * ct * ch * cw * 48 * 2);
        cuda_check(
            unsafe {
                ffi::h3_linear_f16(
                    ctx.raw,
                    co.ptr,
                    self.arena.ptr("quant_conv.weight"),
                    self.arena.ptr("quant_conv.bias"),
                    moments.ptr,
                    (n * ct * ch * cw) as i32,
                    48,
                    48,
                )
            },
            "enc quant_conv",
        );
        pool.put(co);

        cuda_check(
            unsafe {
                ffi::h3_vae_extract_mean_ndhwc_to_ncthw_f32(
                    ctx.raw,
                    moments.ptr,
                    out_mean_ptr,
                    n as i32,
                    ct as i32,
                    ch as i32,
                    cw as i32,
                )
            },
            "enc extract_mean",
        );
        pool.put(moments);

        (ct, ch, cw)
    }

    fn blend_encoded_tiles(
        tiles_flat: &[Vec<f32>],
        ny: usize,
        nx: usize,
        lt: usize,
        th: usize,
        tw: usize,
        h: usize,
        w: usize,
        y_ov: &[usize],
        x_ov: &[usize],
    ) -> Vec<f32> {
        if ny == 1 && nx == 1 {
            return tiles_flat[0].clone();
        }
        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;
        let lat_y_ov: Vec<usize> = y_ov.iter().map(|&o| o / VAE_RATIO).collect();
        let lat_x_ov: Vec<usize> = x_ov.iter().map(|&o| o / VAE_RATIO).collect();

        let mut out = vec![0.0f32; 24 * lt * lh * lw];
        let mut out_y = 0usize;
        for i in 0..ny {
            let mut out_x = 0usize;
            let mut keep_h_row = 0usize;
            for j in 0..nx {
                let mut tile = tiles_flat[i * nx + j].clone();
                if i > 0 {
                    let prev = &tiles_flat[(i - 1) * nx + j];
                    let ov = lat_y_ov[i - 1].min(th);
                    for c in 0..24 {
                        for tt in 0..lt {
                            for yy in 0..ov {
                                let wb = yy as f32 / ov as f32;
                                let wa = 1.0 - wb;
                                let pa = ((c * lt + tt) * th + (th - ov + yy)) * tw;
                                let pb = ((c * lt + tt) * th + yy) * tw;
                                for xx in 0..tw {
                                    tile[pb + xx] = prev[pa + xx] * wa + tile[pb + xx] * wb;
                                }
                            }
                        }
                    }
                }
                if j > 0 {
                    let prev = &tiles_flat[i * nx + (j - 1)];
                    let ov = lat_x_ov[j - 1].min(tw);
                    for c in 0..24 {
                        for tt in 0..lt {
                            for yy in 0..th {
                                let pa = ((c * lt + tt) * th + yy) * tw + (tw - ov);
                                let pb = ((c * lt + tt) * th + yy) * tw;
                                for xx in 0..ov {
                                    let wb = xx as f32 / ov as f32;
                                    let wa = 1.0 - wb;
                                    tile[pb + xx] = prev[pa + xx] * wa + tile[pb + xx] * wb;
                                }
                            }
                        }
                    }
                }
                let kh = if i < ny - 1 { th - lat_y_ov[i] } else { th };
                let kw = if j < nx - 1 { tw - lat_x_ov[j] } else { tw };
                for c in 0..24 {
                    for tt in 0..lt {
                        for yy in 0..kh {
                            let src = ((c * lt + tt) * th + yy) * tw;
                            let dst = ((c * lt + tt) * lh + (out_y + yy)) * lw + out_x;
                            out[dst..dst + kw].copy_from_slice(&tile[src..src + kw]);
                        }
                    }
                }
                keep_h_row = kh;
                out_x += kw;
            }
            out_y += keep_h_row;
        }
        out
    }

    fn encode_clip_fast(
        &self,
        ctx: &GpuContext,
        pool: &mut EncBufPool,
        clip_rgb_gpu: &mut GpuBuf,
        clip_means_gpu: &mut GpuBuf,
        rgb_slice: &[f32],
        t_src: usize,
        t_clip: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize) {
        let stream = ctx.compute_stream();
        let rgb_bytes = rgb_slice.len() * 4;
        if clip_rgb_gpu.bytes < rgb_bytes {
            *clip_rgb_gpu = GpuBuf::alloc(rgb_bytes);
        }
        let src_bytes =
            unsafe { std::slice::from_raw_parts(rgb_slice.as_ptr() as *const u8, rgb_bytes) };
        clip_rgb_gpu.copy_from_host(src_bytes, stream);

        let (y_idx, y_len, y_ov) = Self::split_tiles(h);
        let (x_idx, x_len, x_ov) = Self::split_tiles(w);
        let ny = y_idx.len();
        let nx = x_idx.len();
        let tile_h = y_len[0];
        let tile_w = x_len[0];
        let total_tiles = ny * nx;

        // Predict output temporal/spatial size per tile (ds0:1, ds1:2, ds2:2, ds3:1)
        let ct1 = (t_clip + 2 - 3) / 2 + 1;
        let ct_out = (ct1 + 2 - 3) / 2 + 1;
        let lh_tile = tile_h / VAE_RATIO;
        let lw_tile = tile_w / VAE_RATIO;
        let per_tile_elems = 24 * ct_out * lh_tile * lw_tile;
        let need_means_bytes = total_tiles * per_tile_elems * 4;
        if clip_means_gpu.bytes < need_means_bytes {
            *clip_means_gpu = GpuBuf::alloc(need_means_bytes);
        }

        // Keep CUTLASS Conv3d activation tensor strictly < 1.5 GiB (< 2 GiB CUTLASS limit)
        let pad_bytes_per_tile = (t_clip + 2) * (tile_h + 2) * (tile_w + 2) * 128 * 2;
        let max_batch = (1_500_000_000usize / pad_bytes_per_tile.max(1)).clamp(1, 32);

        let mut all_y0 = Vec::with_capacity(total_tiles);
        let mut all_x0 = Vec::with_capacity(total_tiles);
        for &yp in &y_idx {
            for &xp in &x_idx {
                all_y0.push(yp as i32);
                all_x0.push(xp as i32);
            }
        }

        let mut off = 0usize;
        while off < total_tiles {
            let end = (off + max_batch).min(total_tiles);
            let out_ptr = clip_means_gpu.offset_ptr(off * per_tile_elems * 4) as *mut f32;
            let (ct, ch, cw) = self.encode_tile_batch_ndhwc(
                ctx,
                pool,
                clip_rgb_gpu,
                t_src,
                t_clip,
                h,
                w,
                tile_h,
                tile_w,
                &all_y0[off..end],
                &all_x0[off..end],
                out_ptr,
            );
            assert_eq!((ct, ch, cw), (ct_out, lh_tile, lw_tile));
            off = end;
        }

        // Single D2H copy + single sync for the entire clip
        let mut means_host = vec![0.0f32; total_tiles * per_tile_elems];
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(means_host.as_mut_ptr() as *mut u8, need_means_bytes)
        };
        cuda_check(
            unsafe {
                ffi::h3_cuda_memcpy_d2h_async(
                    dst_bytes.as_mut_ptr() as *mut c_void,
                    clip_means_gpu.ptr,
                    need_means_bytes,
                    stream,
                )
            },
            "download clip means",
        );
        ctx.sync();

        let tiles_flat: Vec<Vec<f32>> = (0..total_tiles)
            .map(|k| means_host[k * per_tile_elems..(k + 1) * per_tile_elems].to_vec())
            .collect();
        let blended = Self::blend_encoded_tiles(
            &tiles_flat,
            ny,
            nx,
            ct_out,
            lh_tile,
            lw_tile,
            h,
            w,
            &y_ov,
            &x_ov,
        );
        (blended, ct_out)
    }

    pub fn encode_video_fast(
        &self,
        ctx: &GpuContext,
        rgb_thwc: &[f32],
        t: usize,
        h: usize,
        w: usize,
    ) -> (Vec<f32>, usize, usize, usize) {
        let lh = h / VAE_RATIO;
        let lw = w / VAE_RATIO;
        let frame_elems = h * w * 3;
        let mut pool = EncBufPool::new();
        let mut clip_rgb_gpu = GpuBuf::alloc(0);
        let mut clip_means_gpu = GpuBuf::alloc(0);

        let (raw_mean, lt) = if t == 1 {
            let (m, ct) = self.encode_clip_fast(
                ctx,
                &mut pool,
                &mut clip_rgb_gpu,
                &mut clip_means_gpu,
                &rgb_thwc[..frame_elems],
                1,
                1,
                h,
                w,
            );
            let mut single = vec![0.0f32; 24 * lh * lw];
            for c in 0..24 {
                let src = (c * ct + (ct - 1)) * lh * lw;
                single[c * lh * lw..(c + 1) * lh * lw].copy_from_slice(&m[src..src + lh * lw]);
            }
            (single, 1)
        } else {
            let n_clips = (t + CLIP_LENGTH - 1) / CLIP_LENGTH;
            let mut parts: Vec<(Vec<f32>, usize)> = Vec::with_capacity(n_clips);
            let mut total_lt = 0usize;
            for i in 0..n_clips {
                let ts = i * CLIP_LENGTH;
                let te = (ts + CLIP_LENGTH).min(t);
                let (m, ct) = self.encode_clip_fast(
                    ctx,
                    &mut pool,
                    &mut clip_rgb_gpu,
                    &mut clip_means_gpu,
                    &rgb_thwc[ts * frame_elems..te * frame_elems],
                    te - ts,
                    CLIP_LENGTH,
                    h,
                    w,
                );
                total_lt += ct;
                parts.push((m, ct));
            }
            let final_lt = total_lt.saturating_sub(TOKEN_DROP);
            let mut concat = vec![0.0f32; 24 * final_lt * lh * lw];
            for c in 0..24 {
                let mut cur_t = 0usize;
                for (m, ct) in &parts {
                    for tt in 0..*ct {
                        if cur_t >= final_lt {
                            break;
                        }
                        let src = (c * *ct + tt) * lh * lw;
                        let dst = (c * final_lt + cur_t) * lh * lw;
                        concat[dst..dst + lh * lw].copy_from_slice(&m[src..src + lh * lw]);
                        cur_t += 1;
                    }
                }
            }
            (concat, final_lt)
        };
        drop(clip_means_gpu);
        drop(clip_rgb_gpu);
        drop(pool);

        let mut z = raw_mean;
        for c in 0..24 {
            let m = LATENTS_MEAN[c];
            let s = LATENTS_STD[c];
            let base = c * lt * lh * lw;
            for i in 0..(lt * lh * lw) {
                z[base + i] = (z[base + i] - m) / s;
            }
        }
        (z, lt, lh, lw)
    }
}

struct EncBufPool {
    free: Vec<GpuBuf>,
}

impl EncBufPool {
    fn new() -> Self {
        Self { free: Vec::new() }
    }

    fn get(&mut self, bytes: usize) -> GpuBuf {
        let mut best: Option<usize> = None;
        for (i, b) in self.free.iter().enumerate() {
            if b.bytes >= bytes && b.bytes <= bytes.saturating_mul(2).max(4096) {
                if best.map_or(true, |j| self.free[j].bytes > b.bytes) {
                    best = Some(i);
                }
            }
        }
        if let Some(i) = best {
            return self.free.swap_remove(i);
        }
        GpuBuf::alloc(bytes)
    }

    fn put(&mut self, buf: GpuBuf) {
        if !buf.ptr.is_null() {
            self.free.push(buf);
        }
    }
}

pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x7FFFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - exp + 13);
        sign | (m as u16)
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        let round = (mant + 0x1000) >> 13;
        if round == 0x400 {
            sign | (((exp + 1) as u16) << 10)
        } else {
            sign | ((exp as u16) << 10) | (round as u16)
        }
    }
}
