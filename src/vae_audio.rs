#![allow(dead_code)]

use crate::cuda_mem::{GpuBuf, GpuContext};
use crate::ffi::{self, cuda_check};
use crate::safetensors::{GpuWeightArena, PinnedRingLoader, SafetensorsFile};
use std::path::Path;

pub struct AudioVae {
    pub arena: GpuWeightArena,
}

impl AudioVae {
    pub fn load<P: AsRef<Path>>(
        ctx: &GpuContext,
        ring: &mut PinnedRingLoader,
        path: P,
        load_encoder: bool,
    ) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let arena = ring.load_safetensors_to_gpu(&st, ctx.transfer_stream(), |name, _| {
            if !load_encoder
                && (name.starts_with("encoder.")
                    || name.starts_with("pre_block.")
                    || name.starts_with("mean_proj.")
                    || name.starts_with("logs_proj."))
            {
                return false;
            }
            true
        })?;
        ctx.sync_transfer();
        Ok(Self { arena })
    }

    fn activation1d_snake_beta(
        &self,
        ctx: &GpuContext,
        x: &GpuBuf,
        pfx: &str,
        b: usize,
        c: usize,
        l: usize,
    ) -> GpuBuf {
        let up = GpuBuf::alloc(b * c * (l * 2) * 4);
        let down = GpuBuf::alloc(b * c * l * 4);

        cuda_check(
            unsafe {
                ffi::h3_audio_upsample1d_kaiser(
                    ctx.raw,
                    x.ptr as *const f32,
                    self.arena.ptr(&format!("{}.upsample.filter", pfx)) as *const f32,
                    up.ptr as *mut f32,
                    b as i32,
                    c as i32,
                    l as i32,
                )
            },
            "audio upsample1d",
        );
        cuda_check(
            unsafe {
                ffi::h3_audio_snake_beta(
                    ctx.raw,
                    up.ptr as *mut f32,
                    self.arena.ptr(&format!("{}.act.alpha", pfx)) as *const f32,
                    self.arena.ptr(&format!("{}.act.beta", pfx)) as *const f32,
                    b as i32,
                    c as i32,
                    (l * 2) as i32,
                )
            },
            "audio snake_beta",
        );
        cuda_check(
            unsafe {
                ffi::h3_audio_downsample1d_kaiser(
                    ctx.raw,
                    up.ptr as *const f32,
                    self.arena.ptr(&format!("{}.downsample.lowpass.filter", pfx)) as *const f32,
                    down.ptr as *mut f32,
                    b as i32,
                    c as i32,
                    (l * 2) as i32,
                )
            },
            "audio downsample1d",
        );
        down
    }

    fn conv1d(
        &self,
        ctx: &GpuContext,
        x: &GpuBuf,
        w_name: &str,
        b_name: Option<&str>,
        out: &GpuBuf,
        b: usize,
        cin: usize,
        cout: usize,
        lin: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        accumulate_add: bool,
        clamp_pm1: bool,
    ) {
        let lout = (lin + 2 * padding - dilation * (k - 1) - 1) / stride + 1;
        let col = GpuBuf::alloc(b * lout * cin * k * 4);
        let gemm = GpuBuf::alloc(b * lout * cout * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_conv1d_f32(
                    ctx.raw,
                    x.ptr as *const f32,
                    self.arena.ptr(w_name) as *const f32,
                    b_name.map_or(std::ptr::null(), |n| self.arena.ptr(n) as *const f32),
                    out.ptr as *mut f32,
                    col.ptr as *mut f32,
                    gemm.ptr as *mut f32,
                    b as i32,
                    cin as i32,
                    cout as i32,
                    lin as i32,
                    lout as i32,
                    k as i32,
                    stride as i32,
                    padding as i32,
                    dilation as i32,
                    accumulate_add as i32,
                    clamp_pm1 as i32,
                )
            },
            w_name,
        );
    }

    /// Decode normalized stereo audio latent [32, 2, T] (f32) -> (left, right) waveforms at 32 kHz (length = T * 800)
    pub fn decode_audio(&self, ctx: &GpuContext, z_host: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let stream = ctx.compute_stream();
        let b = 2usize; // 2 stereo channels processed as batch=2

        let z_gpu = GpuBuf::alloc(z_host.len() * 4);
        let z_bytes = unsafe {
            std::slice::from_raw_parts(z_host.as_ptr() as *const u8, z_host.len() * 4)
        };
        z_gpu.copy_from_host(z_bytes, stream);

        // Denormalize [32, 2, T] -> [2, 32, T]
        let z_denorm = GpuBuf::alloc(b * 32 * t * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_latent_denorm(
                    ctx.raw,
                    z_gpu.ptr as *const f32,
                    self.arena.ptr("latents_mean") as *const f32,
                    self.arena.ptr("latents_std") as *const f32,
                    z_denorm.ptr as *mut f32,
                    32,
                    2,
                    t as i32,
                )
            },
            "audio_latent_denorm",
        );
        drop(z_gpu);

        // dec_in_proj: Conv1d(32 -> 2048, k=1)
        let h_in = GpuBuf::alloc(b * 2048 * t * 4);
        self.conv1d(
            ctx,
            &z_denorm,
            "dec_in_proj.weight",
            Some("dec_in_proj.bias"),
            &h_in,
            b,
            32,
            2048,
            t,
            1,
            1,
            0,
            1,
            false,
            false,
        );
        drop(z_denorm);

        // decoder.conv_pre: Conv1d(2048 -> 1024, k=7, pad=3)
        let mut cur = GpuBuf::alloc(b * 1024 * t * 4);
        self.conv1d(
            ctx,
            &h_in,
            "decoder.conv_pre.weight",
            Some("decoder.conv_pre.bias"),
            &cur,
            b,
            2048,
            1024,
            t,
            7,
            1,
            3,
            1,
            false,
            false,
        );
        drop(h_in);

        let upsample_rates = [5usize, 5, 2, 2, 2, 2, 2];
        let upsample_kernels = [9usize, 9, 4, 4, 4, 4, 4];
        let resblock_kernels = [3usize, 7, 11];
        let resblock_dilations = [1usize, 3, 5];

        let mut cur_c = 1024usize;
        let mut cur_l = t;

        for stage in 0..upsample_rates.len() {
            let u = upsample_rates[stage];
            let k = upsample_kernels[stage];
            let pad = (k - u) / 2;
            let next_c = cur_c / 2;
            let next_l = cur_l * u;

            let up_out = GpuBuf::alloc(b * next_c * next_l * 4);
            let x_blc = GpuBuf::alloc(b * cur_l * cur_c * 4);
            let gemm = GpuBuf::alloc(b * cur_l * next_c * k * 4);
            cuda_check(
                unsafe {
                    ffi::h3_audio_conv_transpose1d_f32(
                        ctx.raw,
                        cur.ptr as *const f32,
                        self.arena.ptr(&format!("decoder.ups.{}.0.weight", stage)) as *const f32,
                        self.arena.ptr(&format!("decoder.ups.{}.0.bias", stage)) as *const f32,
                        up_out.ptr as *mut f32,
                        x_blc.ptr as *mut f32,
                        gemm.ptr as *mut f32,
                        b as i32,
                        cur_c as i32,
                        next_c as i32,
                        cur_l as i32,
                        next_l as i32,
                        k as i32,
                        u as i32,
                        pad as i32,
                    )
                },
                "audio conv_transpose1d",
            );
            drop(cur);
            drop(x_blc);
            drop(gemm);

            cur_c = next_c;
            cur_l = next_l;
            let n_elems = b * cur_c * cur_l;

            // Average of 3 AMPBlock1 residual blocks
            let xs = GpuBuf::alloc_zeroed(n_elems * 4, stream);
            for j in 0..3 {
                let rb_idx = stage * 3 + j;
                let rk = resblock_kernels[j];
                let pfx = format!("decoder.resblocks.{}", rb_idx);

                // Copy up_out -> x_rb
                let x_rb = GpuBuf::alloc(n_elems * 4);
                cuda_check(
                    unsafe {
                        ffi::h3_cuda_memcpy_d2d_async(x_rb.ptr, up_out.ptr, n_elems * 4, stream)
                    },
                    "copy x_rb",
                );

                for (d_i, &dil) in resblock_dilations.iter().enumerate() {
                    let act1_idx = d_i * 2;
                    let act2_idx = d_i * 2 + 1;
                    let pad1 = (rk * dil - dil) / 2;
                    let pad2 = (rk - 1) / 2;

                    let xt1 = self.activation1d_snake_beta(
                        ctx,
                        &x_rb,
                        &format!("{}.activations.{}", pfx, act1_idx),
                        b,
                        cur_c,
                        cur_l,
                    );
                    let xt2 = GpuBuf::alloc(n_elems * 4);
                    self.conv1d(
                        ctx,
                        &xt1,
                        &format!("{}.convs1.{}.weight", pfx, d_i),
                        Some(&format!("{}.convs1.{}.bias", pfx, d_i)),
                        &xt2,
                        b,
                        cur_c,
                        cur_c,
                        cur_l,
                        rk,
                        1,
                        pad1,
                        dil,
                        false,
                        false,
                    );
                    drop(xt1);

                    let xt3 = self.activation1d_snake_beta(
                        ctx,
                        &xt2,
                        &format!("{}.activations.{}", pfx, act2_idx),
                        b,
                        cur_c,
                        cur_l,
                    );
                    drop(xt2);

                    // conv2 + residual add into x_rb
                    self.conv1d(
                        ctx,
                        &xt3,
                        &format!("{}.convs2.{}.weight", pfx, d_i),
                        Some(&format!("{}.convs2.{}.bias", pfx, d_i)),
                        &x_rb,
                        b,
                        cur_c,
                        cur_c,
                        cur_l,
                        rk,
                        1,
                        pad2,
                        1,
                        true,
                        false,
                    );
                    drop(xt3);
                }

                cuda_check(
                    unsafe {
                        ffi::h3_add_scale_f32(
                            ctx.raw,
                            xs.ptr as *mut f32,
                            x_rb.ptr as *const f32,
                            1.0 / 3.0,
                            n_elems,
                        )
                    },
                    "audio resblock avg",
                );
            }
            drop(up_out);
            cur = xs;
        }

        // activation_post -> conv_post (8 -> 1, k=7, pad=3, no bias, clamp [-1, 1])
        let post_act = self.activation1d_snake_beta(
            ctx,
            &cur,
            "decoder.activation_post",
            b,
            cur_c,
            cur_l,
        );
        drop(cur);

        let wave_gpu = GpuBuf::alloc(b * cur_l * 4);
        self.conv1d(
            ctx,
            &post_act,
            "decoder.conv_post.weight",
            None,
            &wave_gpu,
            b,
            cur_c,
            1,
            cur_l,
            7,
            1,
            3,
            1,
            false,
            true,
        );
        drop(post_act);

        let mut host = vec![0.0f32; b * cur_l];
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, b * cur_l * 4)
        };
        wave_gpu.copy_to_host(dst_bytes, stream);
        ctx.sync();

        let left = host[..cur_l].to_vec();
        let right = host[cur_l..].to_vec();
        (left, right)
    }

    fn snake1d(
        &self,
        ctx: &GpuContext,
        x: &GpuBuf,
        alpha_name: &str,
        out: &GpuBuf,
        b: usize,
        c: usize,
        l: usize,
    ) {
        cuda_check(
            unsafe {
                ffi::h3_audio_snake1d(
                    ctx.raw,
                    x.ptr as *const f32,
                    self.arena.ptr(alpha_name) as *const f32,
                    out.ptr as *mut f32,
                    b as i32,
                    c as i32,
                    l as i32,
                )
            },
            alpha_name,
        );
    }

    /// Encode stereo 32 kHz waveform (left, right in [-1, 1]) into normalized latent [32, 2, T] (f32),
    /// where T = ceil(len / 800) (40 latent frames/sec). Matches MiniMaxH3AudioVAE.encode!
    pub fn encode_audio(
        &self,
        ctx: &GpuContext,
        left: &[f32],
        right: &[f32],
    ) -> (Vec<f32>, usize) {
        assert_eq!(left.len(), right.len());
        let stream = ctx.compute_stream();
        let hop = 800usize;
        let orig_len = left.len().max(1);
        let t_out = (orig_len + hop - 1) / hop;
        let pad_len = t_out * hop;
        let b = 2usize;

        let mut host_in = vec![0.0f32; b * pad_len];
        host_in[..left.len()].copy_from_slice(left);
        host_in[pad_len..pad_len + right.len()].copy_from_slice(right);

        let x_in = GpuBuf::alloc(b * pad_len * 4);
        x_in.copy_from_host(
            unsafe { std::slice::from_raw_parts(host_in.as_ptr() as *const u8, host_in.len() * 4) },
            stream,
        );

        // encoder.block.0: Conv1d(1 -> 64, k=7, pad=3)
        let mut cur_c = 64usize;
        let mut cur_l = pad_len;
        let mut cur = GpuBuf::alloc(b * cur_c * cur_l * 4);
        self.conv1d(
            ctx,
            &x_in,
            "encoder.block.0.weight",
            Some("encoder.block.0.bias"),
            &cur,
            b,
            1,
            cur_c,
            cur_l,
            7,
            1,
            3,
            1,
            false,
            false,
        );
        drop(x_in);

        // 5 EncoderBlocks: strides = (2, 4, 4, 5, 5), channels = 64->128->256->512->1024->2048
        let strides = [2usize, 4, 4, 5, 5];
        let res_dils = [1usize, 3, 9];
        for (stage_idx, &stride) in strides.iter().enumerate() {
            let blk_i = stage_idx + 1;
            let pfx = format!("encoder.block.{}.block", blk_i);

            // 3 ResidualUnits at cur_c
            for (ru_idx, &dil) in res_dils.iter().enumerate() {
                let rpfx = format!("{}.{}.block", pfx, ru_idx);
                let pad = (6 * dil) / 2;
                let t1 = GpuBuf::alloc(b * cur_c * cur_l * 4);
                self.snake1d(ctx, &cur, &format!("{}.0.alpha", rpfx), &t1, b, cur_c, cur_l);
                let t2 = GpuBuf::alloc(b * cur_c * cur_l * 4);
                self.conv1d(
                    ctx,
                    &t1,
                    &format!("{}.1.weight", rpfx),
                    Some(&format!("{}.1.bias", rpfx)),
                    &t2,
                    b,
                    cur_c,
                    cur_c,
                    cur_l,
                    7,
                    1,
                    pad,
                    dil,
                    false,
                    false,
                );
                drop(t1);
                let t3 = GpuBuf::alloc(b * cur_c * cur_l * 4);
                self.snake1d(ctx, &t2, &format!("{}.2.alpha", rpfx), &t3, b, cur_c, cur_l);
                drop(t2);
                // Conv1d(k=1) + residual add into cur!
                self.conv1d(
                    ctx,
                    &t3,
                    &format!("{}.3.weight", rpfx),
                    Some(&format!("{}.3.bias", rpfx)),
                    &cur,
                    b,
                    cur_c,
                    cur_c,
                    cur_l,
                    1,
                    1,
                    0,
                    1,
                    true,
                    false,
                );
                drop(t3);
            }

            // Downsample: Snake1d(cur_c) -> Conv1d(cur_c -> cur_c*2, k=2*stride, s=stride, pad=ceil(stride/2))
            let act = GpuBuf::alloc(b * cur_c * cur_l * 4);
            self.snake1d(ctx, &cur, &format!("{}.3.alpha", pfx), &act, b, cur_c, cur_l);
            drop(cur);

            let next_c = cur_c * 2;
            let k_ds = 2 * stride;
            let pad_ds = (stride + 1) / 2;
            let next_l = (cur_l + 2 * pad_ds - k_ds) / stride + 1;
            let next = GpuBuf::alloc(b * next_c * next_l * 4);
            self.conv1d(
                ctx,
                &act,
                &format!("{}.4.weight", pfx),
                Some(&format!("{}.4.bias", pfx)),
                &next,
                b,
                cur_c,
                next_c,
                cur_l,
                k_ds,
                stride,
                pad_ds,
                1,
                false,
                false,
            );
            drop(act);
            cur = next;
            cur_c = next_c;
            cur_l = next_l;
        }
        assert_eq!(cur_c, 2048);
        assert_eq!(cur_l, t_out);

        // encoder.block.6 (Snake1d 2048) -> encoder.block.7 (Conv1d 2048->2048, k=3, pad=1)
        let enc_s6 = GpuBuf::alloc(b * 2048 * t_out * 4);
        self.snake1d(ctx, &cur, "encoder.block.6.alpha", &enc_s6, b, 2048, t_out);
        drop(cur);
        let enc_out = GpuBuf::alloc(b * 2048 * t_out * 4);
        self.conv1d(
            ctx,
            &enc_s6,
            "encoder.block.7.weight",
            Some("encoder.block.7.bias"),
            &enc_out,
            b,
            2048,
            2048,
            t_out,
            3,
            1,
            1,
            1,
            false,
            false,
        );
        drop(enc_s6);

        // Transpose [B=2, 2048, T] -> [B=2, T, 2048] for pre_block (AttnProjection)
        let rows = b * t_out;
        let x_blc = GpuBuf::alloc(rows * 2048 * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_transpose_bcl_to_blc(
                    ctx.raw,
                    enc_out.ptr as *const f32,
                    x_blc.ptr as *mut f32,
                    b as i32,
                    2048,
                    t_out as i32,
                )
            },
            "audio enc bcl->blc",
        );
        drop(enc_out);

        // Branch A: pre_block.proj(pre_block.norm3(x)) -> [B*T, 32]
        let norm3 = GpuBuf::alloc(rows * 2048 * 4);
        cuda_check(
            unsafe {
                ffi::h3_layer_norm_f32(
                    ctx.raw,
                    norm3.ptr,
                    x_blc.ptr,
                    self.arena.ptr("pre_block.norm3.weight"),
                    self.arena.ptr("pre_block.norm3.bias"),
                    rows as i32,
                    2048,
                    1e-5,
                )
            },
            "pre_block.norm3",
        );
        let res_32 = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    norm3.ptr,
                    self.arena.ptr("pre_block.proj.weight"),
                    self.arena.ptr("pre_block.proj.bias"),
                    res_32.ptr,
                    rows as i32,
                    32,
                    2048,
                )
            },
            "pre_block.proj",
        );
        drop(norm3);

        // Branch B: pre_block.attn(pre_block.norm1(x)) -> [B*T, 32]
        let norm1 = GpuBuf::alloc(rows * 2048 * 4);
        cuda_check(
            unsafe {
                ffi::h3_layer_norm_f32(
                    ctx.raw,
                    norm1.ptr,
                    x_blc.ptr,
                    self.arena.ptr("pre_block.norm1.weight"),
                    self.arena.ptr("pre_block.norm1.bias"),
                    rows as i32,
                    2048,
                    1e-5,
                )
            },
            "pre_block.norm1",
        );
        drop(x_blc);

        let qkv = GpuBuf::alloc(rows * 6144 * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    norm1.ptr,
                    self.arena.ptr("pre_block.attn.qkv.weight"),
                    std::ptr::null(),
                    qkv.ptr,
                    rows as i32,
                    6144,
                    2048,
                )
            },
            "pre_block.attn.qkv",
        );
        drop(norm1);

        let zero_kb_fallback = if self.arena.tensors.contains_key("pre_block.attn.zero_k_bias") {
            None
        } else {
            Some(GpuBuf::alloc_zeroed(2048 * 4, stream))
        };
        let kb_ptr = if let Some(ref z) = zero_kb_fallback {
            z.ptr as *const f32
        } else {
            self.arena.ptr("pre_block.attn.zero_k_bias") as *const f32
        };
        cuda_check(
            unsafe {
                ffi::h3_audio_qkv_bias_f32(
                    ctx.raw,
                    qkv.ptr as *mut f32,
                    self.arena.ptr("pre_block.attn.q_bias") as *const f32,
                    kb_ptr,
                    self.arena.ptr("pre_block.attn.v_bias") as *const f32,
                    rows as i32,
                    2048,
                )
            },
            "pre_block.attn.qkv_bias",
        );

        let attn_pool = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_causal_attn_pool_f32(
                    ctx.raw,
                    qkv.ptr as *const f32,
                    attn_pool.ptr as *mut f32,
                    b as i32,
                    t_out as i32,
                    8,
                    256,
                    32,
                )
            },
            "pre_block.attn.sdpa_pool",
        );
        drop(qkv);

        let attn_proj = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    attn_pool.ptr,
                    self.arena.ptr("pre_block.attn.proj.weight"),
                    self.arena.ptr("pre_block.attn.proj.bias"),
                    attn_proj.ptr,
                    rows as i32,
                    32,
                    32,
                )
            },
            "pre_block.attn.proj",
        );
        drop(attn_pool);

        // res_32 += attn_proj
        cuda_check(
            unsafe {
                ffi::h3_add_scale_f32(
                    ctx.raw,
                    res_32.ptr as *mut f32,
                    attn_proj.ptr as *const f32,
                    1.0,
                    rows * 32,
                )
            },
            "pre_block add attn",
        );
        drop(attn_proj);

        // GeGluMlp: norm2 -> mlp.norm -> gelu_tanh(w0) * w1 -> w2 -> res_32 += out
        let norm2 = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_layer_norm_f32(
                    ctx.raw,
                    norm2.ptr,
                    res_32.ptr,
                    self.arena.ptr("pre_block.norm2.weight"),
                    self.arena.ptr("pre_block.norm2.bias"),
                    rows as i32,
                    32,
                    1e-5,
                )
            },
            "pre_block.norm2",
        );
        let mlp_norm = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_layer_norm_f32(
                    ctx.raw,
                    mlp_norm.ptr,
                    norm2.ptr,
                    self.arena.ptr("pre_block.mlp.norm.weight"),
                    self.arena.ptr("pre_block.mlp.norm.bias"),
                    rows as i32,
                    32,
                    1e-5,
                )
            },
            "pre_block.mlp.norm",
        );
        drop(norm2);

        let w0_out = GpuBuf::alloc(rows * 64 * 4);
        let w1_out = GpuBuf::alloc(rows * 64 * 4);
        let geglu_out = GpuBuf::alloc(rows * 64 * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    mlp_norm.ptr,
                    self.arena.ptr("pre_block.mlp.w0.weight"),
                    self.arena.ptr("pre_block.mlp.w0.bias"),
                    w0_out.ptr,
                    rows as i32,
                    64,
                    32,
                )
            },
            "pre_block.mlp.w0",
        );
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    mlp_norm.ptr,
                    self.arena.ptr("pre_block.mlp.w1.weight"),
                    self.arena.ptr("pre_block.mlp.w1.bias"),
                    w1_out.ptr,
                    rows as i32,
                    64,
                    32,
                )
            },
            "pre_block.mlp.w1",
        );
        drop(mlp_norm);
        cuda_check(
            unsafe {
                ffi::h3_audio_geglu_f32(
                    ctx.raw,
                    w0_out.ptr as *const f32,
                    w1_out.ptr as *const f32,
                    geglu_out.ptr as *mut f32,
                    rows * 64,
                )
            },
            "pre_block.mlp.geglu",
        );
        drop(w0_out);
        drop(w1_out);

        let w2_out = GpuBuf::alloc(rows * 32 * 4);
        cuda_check(
            unsafe {
                ffi::h3_linear_f32(
                    ctx.raw,
                    geglu_out.ptr,
                    self.arena.ptr("pre_block.mlp.w2.weight"),
                    self.arena.ptr("pre_block.mlp.w2.bias"),
                    w2_out.ptr,
                    rows as i32,
                    32,
                    64,
                )
            },
            "pre_block.mlp.w2",
        );
        drop(geglu_out);
        cuda_check(
            unsafe {
                ffi::h3_add_scale_f32(
                    ctx.raw,
                    res_32.ptr as *mut f32,
                    w2_out.ptr as *const f32,
                    1.0,
                    rows * 32,
                )
            },
            "pre_block add mlp",
        );
        drop(w2_out);

        // Transpose [B=2, T, 32] -> [B=2, 32, T], apply mean_proj (Conv1d k=1), normalize to [32, 2, T]
        let pre_bcl = GpuBuf::alloc(b * 32 * t_out * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_transpose_blc_to_bcl(
                    ctx.raw,
                    res_32.ptr as *const f32,
                    pre_bcl.ptr as *mut f32,
                    b as i32,
                    t_out as i32,
                    32,
                )
            },
            "audio enc blc->bcl",
        );
        drop(res_32);

        let mean_out = GpuBuf::alloc(b * 32 * t_out * 4);
        self.conv1d(
            ctx,
            &pre_bcl,
            "mean_proj.weight",
            Some("mean_proj.bias"),
            &mean_out,
            b,
            32,
            32,
            t_out,
            1,
            1,
            0,
            1,
            false,
            false,
        );
        drop(pre_bcl);

        let z_norm = GpuBuf::alloc(32 * b * t_out * 4);
        cuda_check(
            unsafe {
                ffi::h3_audio_latent_norm(
                    ctx.raw,
                    mean_out.ptr as *const f32,
                    self.arena.ptr("latents_mean") as *const f32,
                    self.arena.ptr("latents_std") as *const f32,
                    z_norm.ptr as *mut f32,
                    32,
                    2,
                    t_out as i32,
                )
            },
            "audio_latent_norm",
        );
        drop(mean_out);

        let mut host_z = vec![0.0f32; 32 * 2 * t_out];
        z_norm.copy_to_host(
            unsafe { std::slice::from_raw_parts_mut(host_z.as_mut_ptr() as *mut u8, host_z.len() * 4) },
            stream,
        );
        ctx.sync();
        (host_z, t_out)
    }
}
