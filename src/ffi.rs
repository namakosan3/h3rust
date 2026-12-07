#![allow(dead_code)]

use std::ffi::c_void;

#[repr(C)]
pub struct H3DeviceInfo {
    pub device_id: i32,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub pci_bus_id: i32,
    pub total_vram: u64,
    pub free_vram: u64,
    pub name: [u8; 128],
}

impl H3DeviceInfo {
    pub fn name_str(&self) -> &str {
        let len = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("unknown")
    }
}

#[repr(C)]
pub struct H3Context {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    // Runtime & Memory
    pub fn h3_get_device_count(out_count: *mut i32) -> i32;
    pub fn h3_find_device_by_pci_bus(pci_bus_id: i32, out_device_id: *mut i32) -> i32;
    pub fn h3_get_device_info(device_id: i32, out_info: *mut H3DeviceInfo) -> i32;
    pub fn h3_ctx_create(device_id: i32, out_ctx: *mut *mut H3Context) -> i32;
    pub fn h3_ctx_destroy(ctx: *mut H3Context) -> i32;
    pub fn h3_reset_device(device_id: i32) -> i32;
    pub fn h3_ctx_sync(ctx: *mut H3Context) -> i32;
    pub fn h3_ctx_sync_transfer(ctx: *mut H3Context) -> i32;
    pub fn h3_ctx_compute_stream(ctx: *mut H3Context) -> *mut c_void;
    pub fn h3_ctx_transfer_stream(ctx: *mut H3Context) -> *mut c_void;

    pub fn h3_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn h3_cuda_free(ptr: *mut c_void) -> i32;
    pub fn h3_cuda_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn h3_cuda_free_host(ptr: *mut c_void) -> i32;
    pub fn h3_cuda_memcpy_h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn h3_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn h3_cuda_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn h3_cuda_memset_async(
        dst: *mut c_void,
        value: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    pub fn h3_event_create(out_event: *mut *mut c_void) -> i32;
    pub fn h3_event_destroy(event: *mut c_void) -> i32;
    pub fn h3_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn h3_event_sync(event: *mut c_void) -> i32;
    pub fn h3_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;

    // Common ops
    pub fn h3_linear_f16(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_linear_bf16(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_linear_bf16_add(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_linear_f32(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_add_scaled_residual_f16(
        ctx: *mut H3Context,
        x: *mut c_void,
        out: *const c_void,
        bias: *const c_void,
        scale: *const c_void,
        rows: i32,
        cols: i32,
    ) -> i32;
    pub fn h3_rms_norm_f16(
        ctx: *mut H3Context,
        out: *mut c_void,
        x: *const c_void,
        weight: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_rms_norm_bf16(
        ctx: *mut H3Context,
        out: *mut c_void,
        x: *const c_void,
        weight: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_layer_norm_f16(
        ctx: *mut H3Context,
        out: *mut c_void,
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_layer_norm_f32(
        ctx: *mut H3Context,
        out: *mut c_void,
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_swiglu_f16(
        ctx: *mut H3Context,
        out: *mut c_void,
        in_buf: *const c_void,
        rows: i32,
        inner: i32,
    ) -> i32;
    pub fn h3_swiglu_bf16(
        ctx: *mut H3Context,
        out: *mut c_void,
        in_buf: *const c_void,
        rows: i32,
        inner: i32,
    ) -> i32;
    pub fn h3_rms_rope_split_half_f16(
        ctx: *mut H3Context,
        qkv: *mut c_void,
        cos_sin: *const f32,
        q_weight: *const c_void,
        k_weight: *const c_void,
        b: i32,
        s: i32,
        h: i32,
        d: i32,
        rot_dim: i32,
        eps: f32,
        interleaved_qkv: i32,
    ) -> i32;
    pub fn h3_rms_rope_split_half_bf16(
        ctx: *mut H3Context,
        qkv: *mut c_void,
        cos_sin: *const f32,
        q_weight: *const c_void,
        k_weight: *const c_void,
        b: i32,
        s: i32,
        h: i32,
        d: i32,
        rot_dim: i32,
        eps: f32,
        interleaved_qkv: i32,
    ) -> i32;
    pub fn h3_flash_attn_f16(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        b: i32,
        sq: i32,
        sk: i32,
        hq: i32,
        hkv: i32,
        d: i32,
        q_sb: i64,
        q_ss: i64,
        q_sh: i64,
        k_sb: i64,
        k_ss: i64,
        k_sh: i64,
        v_sb: i64,
        v_ss: i64,
        v_sh: i64,
        o_sb: i64,
        o_ss: i64,
        o_sh: i64,
        scale: f32,
        is_causal: i32,
    ) -> i32;
    pub fn h3_flash_attn_bf16(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        b: i32,
        sq: i32,
        sk: i32,
        hq: i32,
        hkv: i32,
        d: i32,
        q_sb: i64,
        q_ss: i64,
        q_sh: i64,
        k_sb: i64,
        k_ss: i64,
        k_sh: i64,
        v_sb: i64,
        v_ss: i64,
        v_sh: i64,
        o_sb: i64,
        o_ss: i64,
        o_sh: i64,
        scale: f32,
        is_causal: i32,
    ) -> i32;
    pub fn h3_flash_attn_f32(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        b: i32,
        sq: i32,
        sk: i32,
        hq: i32,
        hkv: i32,
        d: i32,
        q_sb: i64,
        q_ss: i64,
        q_sh: i64,
        k_sb: i64,
        k_ss: i64,
        k_sh: i64,
        v_sb: i64,
        v_ss: i64,
        v_sh: i64,
        o_sb: i64,
        o_ss: i64,
        o_sh: i64,
        scale: f32,
        is_causal: i32,
    ) -> i32;
    pub fn h3_rgb_to_bt709_dual(
        ctx: *mut H3Context,
        rgb_chw: *const f32,
        yuv444_10: *mut u16,
        yuv420_8: *mut u8,
        h: i32,
        w: i32,
    ) -> i32;

    // Video VAE
    pub fn h3_vae_latent_denorm_to_tokens(
        ctx: *mut H3Context,
        z: *const f32,
        mean: *const c_void,
        std_v: *const c_void,
        out: *mut c_void,
        c: i32,
        thw: i32,
    ) -> i32;
    pub fn h3_vae_vit3d_rope_table(
        ctx: *mut H3Context,
        cos_sin: *mut f32,
        t: i32,
        h: i32,
        w: i32,
        num_suffix: i32,
        rope_theta: f32,
    ) -> i32;
    pub fn h3_vae_vit3d_unpatchify(
        ctx: *mut H3Context,
        in_buf: *const c_void,
        out: *mut f32,
        t: i32,
        h: i32,
        w: i32,
    ) -> i32;
    pub fn h3_vae_finalize_pixels(
        ctx: *mut H3Context,
        img: *mut f32,
        t: i32,
        h: i32,
        w: i32,
    ) -> i32;
    pub fn h3_vae_group_norm_3d_f16(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        c: i32,
        t: i32,
        h: i32,
        w_dim: i32,
        groups: i32,
        eps: f32,
        silu: i32,
    ) -> i32;
    pub fn h3_vae_causal_conv3d_f16(
        ctx: *mut H3Context,
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        col_buf: *mut c_void,
        gemm_buf: *mut c_void,
        cin: i32,
        cout: i32,
        tin: i32,
        hin: i32,
        win: i32,
        ksize: i32,
        st: i32,
        sh: i32,
        sw: i32,
        pad_front: i32,
        pad_top: i32,
        pad_left: i32,
        tout: i32,
        hout: i32,
        wout: i32,
    ) -> i32;
    pub fn h3_vae_weight_kcdrs_to_ktrsc_f16(
        ctx: *mut H3Context,
        src: *const c_void,
        dst: *mut c_void,
        cout: i32,
        cin_src: i32,
        cin_dst: i32,
    ) -> i32;
    pub fn h3_vae_rgb_f32_to_tiles_pad_ndhwc_f16(
        ctx: *mut H3Context,
        rgb_f32: *const f32,
        out_ndhwc8: *mut c_void,
        y0_host: *const i32,
        x0_host: *const i32,
        n: i32,
        t_src: i32,
        t_clip: i32,
        h_full: i32,
        w_full: i32,
        tile_h: i32,
        tile_w: i32,
    ) -> i32;
    pub fn h3_vae_group_norm_silu_pad_ndhwc_f16(
        ctx: *mut H3Context,
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: i32,
        tin: i32,
        hin: i32,
        win: i32,
        c: i32,
        pad_front: i32,
        pad_top: i32,
        pad_bottom: i32,
        pad_left: i32,
        pad_right: i32,
        eps: f32,
        silu: i32,
    ) -> i32;
    pub fn h3_vae_pad_ndhwc_f16(
        ctx: *mut H3Context,
        x: *const c_void,
        out: *mut c_void,
        n: i32,
        tin: i32,
        hin: i32,
        win: i32,
        c: i32,
        pad_front: i32,
        pad_top: i32,
        pad_bottom: i32,
        pad_left: i32,
        pad_right: i32,
    ) -> i32;
    pub fn h3_vae_conv3d_ndhwc_f16(
        ctx: *mut H3Context,
        x_pad: *const c_void,
        weight_ktrsc: *const c_void,
        bias: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        n: i32,
        din: i32,
        hin: i32,
        win: i32,
        cin: i32,
        cout: i32,
        st: i32,
        sh: i32,
        sw: i32,
        dout: i32,
        hout: i32,
        wout: i32,
    ) -> i32;
    pub fn h3_vae_extract_mean_ndhwc_to_ncthw_f32(
        ctx: *mut H3Context,
        moments: *const c_void,
        out_mean: *mut f32,
        n: i32,
        t: i32,
        h: i32,
        w: i32,
    ) -> i32;

    // Audio VAE
    pub fn h3_audio_latent_denorm(
        ctx: *mut H3Context,
        z: *const f32,
        mean: *const f32,
        std_v: *const f32,
        out: *mut f32,
        c: i32,
        s: i32,
        t: i32,
    ) -> i32;
    pub fn h3_audio_snake_beta(
        ctx: *mut H3Context,
        x: *mut f32,
        log_a: *const f32,
        log_b: *const f32,
        b: i32,
        c: i32,
        l: i32,
    ) -> i32;
    pub fn h3_audio_upsample1d_kaiser(
        ctx: *mut H3Context,
        x: *const f32,
        filter: *const f32,
        out: *mut f32,
        b: i32,
        c: i32,
        l: i32,
    ) -> i32;
    pub fn h3_audio_downsample1d_kaiser(
        ctx: *mut H3Context,
        x: *const f32,
        filter: *const f32,
        out: *mut f32,
        b: i32,
        c: i32,
        l: i32,
    ) -> i32;
    pub fn h3_audio_conv1d_f32(
        ctx: *mut H3Context,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        col_buf: *mut f32,
        gemm_buf: *mut f32,
        b: i32,
        cin: i32,
        cout: i32,
        lin: i32,
        lout: i32,
        k: i32,
        stride: i32,
        padding: i32,
        dilation: i32,
        accumulate_add: i32,
        clamp_pm1: i32,
    ) -> i32;
    pub fn h3_audio_conv_transpose1d_f32(
        ctx: *mut H3Context,
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        x_blc_buf: *mut f32,
        gemm_buf: *mut f32,
        b: i32,
        cin: i32,
        cout: i32,
        lin: i32,
        lout: i32,
        k: i32,
        stride: i32,
        padding: i32,
    ) -> i32;
    pub fn h3_add_scale_f32(
        ctx: *mut H3Context,
        dst: *mut f32,
        src: *const f32,
        scale: f32,
        n: usize,
    ) -> i32;
    pub fn h3_scale_inplace_f32(
        ctx: *mut H3Context,
        x: *mut f32,
        scale: f32,
        n: usize,
    ) -> i32;
    pub fn h3_audio_snake1d(
        ctx: *mut H3Context,
        x: *const f32,
        alpha: *const f32,
        out: *mut f32,
        b: i32,
        c: i32,
        l: i32,
    ) -> i32;
    pub fn h3_audio_transpose_bcl_to_blc(
        ctx: *mut H3Context,
        in_bcl: *const f32,
        out_blc: *mut f32,
        b: i32,
        c: i32,
        l: i32,
    ) -> i32;
    pub fn h3_audio_transpose_blc_to_bcl(
        ctx: *mut H3Context,
        in_blc: *const f32,
        out_bcl: *mut f32,
        b: i32,
        l: i32,
        c: i32,
    ) -> i32;
    pub fn h3_audio_qkv_bias_f32(
        ctx: *mut H3Context,
        qkv: *mut f32,
        qb: *const f32,
        kb: *const f32,
        vb: *const f32,
        rows: i32,
        c: i32,
    ) -> i32;
    pub fn h3_audio_causal_attn_pool_f32(
        ctx: *mut H3Context,
        qkv: *const f32,
        out: *mut f32,
        b: i32,
        t: i32,
        h: i32,
        d: i32,
        out_dim: i32,
    ) -> i32;
    pub fn h3_audio_geglu_f32(
        ctx: *mut H3Context,
        w0: *const f32,
        w1: *const f32,
        out: *mut f32,
        n: usize,
    ) -> i32;
    pub fn h3_audio_latent_norm(
        ctx: *mut H3Context,
        z: *const f32,
        mean: *const f32,
        std_v: *const f32,
        out: *mut f32,
        c: i32,
        s: i32,
        t: i32,
    ) -> i32;

    // Qwen3-VL-32B NVFP4 AWQ & Vision
    pub fn h3_int8_embed_gather_bf16(
        ctx: *mut H3Context,
        table: *const c_void,
        scales: *const f32,
        ids: *const i32,
        out: *mut c_void,
        seq_len: i32,
        dim: i32,
    ) -> i32;
    pub fn h3_dequant_nvfp4_to_bf16(
        ctx: *mut H3Context,
        qweight: *const c_void,
        block_scales_fp8: *const c_void,
        scale2_ptr: *const f32,
        out: *mut c_void,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_mul_row_vec_bf16(
        ctx: *mut H3Context,
        x: *const c_void,
        vec: *const c_void,
        out: *mut c_void,
        rows: i32,
        cols: i32,
    ) -> i32;
    pub fn h3_silu_mul_bf16(
        ctx: *mut H3Context,
        gate: *const c_void,
        up: *const c_void,
        out: *mut c_void,
        n: usize,
    ) -> i32;
    pub fn h3_add_inplace_bf16(
        ctx: *mut H3Context,
        dst: *mut c_void,
        src: *const c_void,
        n: usize,
    ) -> i32;
    pub fn h3_layer_norm_bf16(
        ctx: *mut H3Context,
        out: *mut c_void,
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_gelu_bf16(ctx: *mut H3Context, x: *mut c_void, n: usize, approx_tanh: i32) -> i32;
    pub fn h3_head_norm_rope_split_half_bf16(
        ctx: *mut H3Context,
        x: *mut c_void,
        cos_sin: *const f32,
        w: *const c_void,
        s: i32,
        h: i32,
        d: i32,
        stride_s: i64,
        stride_h: i64,
        eps: f32,
        do_norm: i32,
    ) -> i32;
    pub fn h3_cast_bf16_to_f32(
        ctx: *mut H3Context,
        in_bf16: *const c_void,
        out_f32: *mut f32,
        n: usize,
    ) -> i32;
    pub fn h3_add_inplace_f32(
        ctx: *mut H3Context,
        dst: *mut f32,
        src: *const f32,
        n: usize,
    ) -> i32;
    pub fn h3_gelu_f32(ctx: *mut H3Context, x: *mut f32, n: usize, approx_tanh: i32) -> i32;
    pub fn h3_head_norm_rope_split_half_f32(
        ctx: *mut H3Context,
        x: *mut f32,
        cos_sin: *const f32,
        w: *const f32,
        s: i32,
        h: i32,
        d: i32,
        stride_s: i64,
        stride_h: i64,
        eps: f32,
        do_norm: i32,
    ) -> i32;
    pub fn h3_int8_embed_gather_f32(
        ctx: *mut H3Context,
        table: *const c_void,
        scales: *const f32,
        ids: *const i32,
        out: *mut f32,
        seq_len: i32,
        dim: i32,
    ) -> i32;
    pub fn h3_add_bf16_into_f32(
        ctx: *mut H3Context,
        dst: *mut f32,
        src_bf16: *const c_void,
        n: usize,
    ) -> i32;
    pub fn h3_rms_norm_f32_to_bf16(
        ctx: *mut H3Context,
        out_bf16: *mut c_void,
        x_f32: *const f32,
        weight_bf16: *const c_void,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;

    // CUTLASS SM120 INT8 TensorCore GEMM with Fused EVT Epilogue
    pub fn h3_cutlass_int8_gemm_bf16(
        ctx: *mut H3Context,
        a_i8: *const c_void,
        b_i8: *const c_void,
        x_scale: *const f32,
        w_scale: *const f32,
        d_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_cutlass_int8_gemm_res_bf16(
        ctx: *mut H3Context,
        a_i8: *const c_void,
        b_i8: *const c_void,
        x_scale: *const f32,
        eff_col_scale: *const f32,
        c_res_bf16: *const c_void,
        d_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_cutlass_int8_gemm_f16(
        ctx: *mut H3Context,
        a_i8: *const c_void,
        b_i8: *const c_void,
        x_scale: *const f32,
        w_scale: *const f32,
        d_f16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_cutlass_int8_gemm_bias_f16(
        ctx: *mut H3Context,
        a_i8: *const c_void,
        b_i8: *const c_void,
        x_scale: *const f32,
        w_scale: *const f32,
        bias_f32: *const f32,
        d_f16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_cutlass_int8_gemm_bias_res_f16(
        ctx: *mut H3Context,
        a_i8: *const c_void,
        b_i8: *const c_void,
        x_scale: *const f32,
        eff_w_scale: *const f32,
        eff_bias_f32: *const f32,
        c_res_f16: *const c_void,
        d_f16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_quant_f16_to_i8(
        ctx: *mut H3Context,
        src_f16: *const c_void,
        dst_i8: *mut c_void,
        scale_f32: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    pub fn h3_rms_norm_quant_i8_f16(
        ctx: *mut H3Context,
        x_f16: *const c_void,
        weight_f16: *const c_void,
        dst_i8: *mut c_void,
        scale_f32: *mut f32,
        rows: i32,
        cols: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_swiglu_quant_i8_f16(
        ctx: *mut H3Context,
        in_f16: *const c_void,
        dst_i8: *mut c_void,
        scale_f32: *mut f32,
        rows: i32,
        inner: i32,
    ) -> i32;
    pub fn h3_prepare_f16_bias_scale_f32(
        ctx: *mut H3Context,
        bias_f16: *const c_void,
        res_scale_f16: *const c_void,
        w_scale_in: *const f32,
        bias_f32_out: *mut f32,
        w_scale_out: *mut f32,
        n: i32,
    ) -> i32;
    pub fn h3_add_bias_f16(
        ctx: *mut H3Context,
        y_f16: *mut c_void,
        bias_f16: *const c_void,
        m: i32,
        n: i32,
    ) -> i32;

    // MiniMax H3 DiT Fused ConvRot + PDL + LoRA Kernels
    pub fn h3_dit_norm_adaln_convrot_i8(
        ctx: *mut H3Context,
        x_bf16: *const c_void,
        norm_w_bf16: *const c_void,
        adaln_f16: *const c_void,
        row_to_mod: *const i32,
        shift_slot: i32,
        scale_slot: i32,
        out_i8: *mut c_void,
        out_scale: *mut f32,
        h_unrot_bf16: *mut c_void,
        s: i32,
        k: i32,
        eps: f32,
        enable_pdl: i32,
    ) -> i32;
    pub fn h3_dit_swiglu_convrot_i8(
        ctx: *mut H3Context,
        fc1_out_bf16: *const c_void,
        out_i8: *mut c_void,
        out_scale: *mut f32,
        act_bf16: *mut c_void,
        s: i32,
        k: i32,
        enable_pdl: i32,
    ) -> i32;
    pub fn h3_dit_convrot_i8(
        ctx: *mut H3Context,
        x_bf16: *const c_void,
        out_i8: *mut c_void,
        out_scale: *mut f32,
        s: i32,
        k: i32,
        enable_pdl: i32,
    ) -> i32;
    pub fn h3_dit_mul_wscale_gate(
        ctx: *mut H3Context,
        w_scale: *const f32,
        adaln_f16: *const c_void,
        mod_row: i32,
        gate_slot: i32,
        eff_scale: *mut f32,
        n: i32,
    ) -> i32;
    pub fn h3_dit_add_gated_lora(
        ctx: *mut H3Context,
        x_bf16: *mut c_void,
        lora_bf16: *const c_void,
        adaln_f16: *const c_void,
        mod_row: i32,
        gate_slot: i32,
        m: i32,
        n: i32,
    ) -> i32;
    pub fn h3_dit_final_norm_adaln_f32(
        ctx: *mut H3Context,
        x_bf16: *const c_void,
        norm_w_bf16: *const c_void,
        adaln_final_f16: *const c_void,
        t_row_idx: i32,
        out_f32: *mut f32,
        m: i32,
        k: i32,
        eps: f32,
    ) -> i32;
    pub fn h3_cast_f32_to_bf16(
        ctx: *mut H3Context,
        in_f32: *const f32,
        out_bf16: *mut c_void,
        n: usize,
    ) -> i32;
    pub fn h3_dit_merge_lora_stochastic_i8(
        ctx: *mut H3Context,
        w_i8: *mut c_void,
        w_scale: *mut f32,
        lora_a_bf16: *const c_void,
        lora_b_bf16: *const c_void,
        a_rot_scratch: *mut c_void,
        dw_rot_scratch: *mut c_void,
        n: i32,
        k: i32,
        r: i32,
        lora_scale: f32,
        seed: u64,
    ) -> i32;
    pub fn h3_dit_merge_lora_comfy_i8(
        ctx: *mut H3Context,
        w_i8: *mut c_void,
        w_scale: *mut f32,
        lora_a_bf16: *const c_void,
        lora_b_bf16: *const c_void,
        dw_f32_scratch: *mut c_void,
        chunk_rows: i32,
        n: i32,
        k: i32,
        r: i32,
        lora_scale: f32,
        seed: u64,
    ) -> i32;
    pub fn h3_dit_merge_lora_comfy_bf16(
        ctx: *mut H3Context,
        w_bf16: *mut c_void,
        lora_a_bf16: *const c_void,
        lora_b_bf16: *const c_void,
        dw_f32_scratch: *mut c_void,
        chunk_rows: i32,
        n: i32,
        k: i32,
        r: i32,
        lora_scale: f32,
    ) -> i32;
    pub fn h3_unpack_w4a8_to_i8(
        ctx: *mut H3Context,
        qdata: *const c_void,
        s_rel: *const c_void,
        codebook: *const f32,
        out_i8: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        group_size: i32,
        s_rel_is_fp8: i32,
        use_fixed_lut: i32,
    ) -> i32;
    pub fn h3_pack_i8_to_w4a8(
        ctx: *mut H3Context,
        w_i8: *const c_void,
        codebook: *const f32,
        qdata: *mut c_void,
        s_rel: *mut c_void,
        n: i32,
        k: i32,
        bits: i32,
        group_size: i32,
        s_rel_is_fp8: i32,
        use_fixed_lut: i32,
    ) -> i32;
    pub fn h3_dequant_tela_nvfp4_to_bf16(
        ctx: *mut H3Context,
        qweight: *const c_void,
        block_scales_fp8: *const c_void,
        scale2_ptr: *const f32,
        smooth_scale_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn h3_dit_bf16_to_f16_inplace(ctx: *mut H3Context, data: *mut c_void, n: usize) -> i32;
    pub fn h3_dit_div_row_vec_bf16_inplace(
        ctx: *mut H3Context,
        mat: *mut c_void,
        vec: *const c_void,
        rows: i32,
        cols: i32,
    ) -> i32;

    // SageAttention INT8 Block-Sparse (head_dim=128 DiT BF16, head_dim=64 Video VAE FP16)
    pub fn h3_sage_sparse_attn_d128_bf16(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        s: i32,
        h: i32,
        q_ss: i64,
        q_sh: i64,
        k_ss: i64,
        k_sh: i64,
        v_ss: i64,
        v_sh: i64,
        o_ss: i64,
        o_sh: i64,
        sm_scale: f32,
        tau: f32,
        always_dense_head_blocks: i32,
        prior_stats: *const f32,
        nblk_prior: i32,
        out_stats: *mut f32,
        scratch_ptr: *mut c_void,
        enable_pdl: i32,
    ) -> i32;
    pub fn h3_sage_sparse_attn_d128_bf16_v2(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        s: i32,
        h: i32,
        q_ss: i64,
        q_sh: i64,
        k_ss: i64,
        k_sh: i64,
        v_ss: i64,
        v_sh: i64,
        o_ss: i64,
        o_sh: i64,
        sm_scale: f32,
        tau: f32,
        always_dense_head_blocks: i32,
        prior_stats: *const f32,
        nblk_prior: i32,
        out_stats: *mut f32,
        scratch_ptr: *mut c_void,
        enable_pdl: i32,
        use_fp8_pv: i32,
        pv_skip_log2: f32,
        blk_meta: *const i32,
        previz_band_cs: i32,
    ) -> i32;
    pub fn h3_sage_attn_d64_f16(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        s: i32,
        h: i32,
        q_ss: i64,
        q_sh: i64,
        k_ss: i64,
        k_sh: i64,
        v_ss: i64,
        v_sh: i64,
        o_ss: i64,
        o_sh: i64,
        sm_scale: f32,
        scratch_ptr: *mut c_void,
    ) -> i32;
    pub fn h3_sage_attn_d64_f16_batched(
        ctx: *mut H3Context,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        b: i32,
        s: i32,
        h: i32,
        q_sb: i64,
        q_ss: i64,
        q_sh: i64,
        k_sb: i64,
        k_ss: i64,
        k_sh: i64,
        v_sb: i64,
        v_ss: i64,
        v_sh: i64,
        o_sb: i64,
        o_ss: i64,
        o_sh: i64,
        sm_scale: f32,
        scratch_ptr: *mut c_void,
    ) -> i32;
    pub fn h3_sage_scratch_bytes(s: i32, h: i32, d: i32) -> usize;
}

#[inline]
pub fn cuda_check(rc: i32, op: &str) {
    if rc != 0 {
        panic!("CUDA/cuBLAS call '{}' failed with error code {}", op, rc);
    }
}
