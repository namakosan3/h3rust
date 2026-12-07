#![allow(dead_code)]

/// Flow-matching sigma time shift (ComfyUI ModelSamplingDiscreteFlow / ModelSamplingAV).
pub fn time_snr_shift(shift: f64, t: f64) -> f64 {
    (shift * t) / (1.0 + (shift - 1.0) * t)
}

/// Invert sigma from `from_shift` to base grid and re-apply `to_shift`.
pub fn time_shift_sigma(sigma: f64, from_shift: f64, to_shift: f64) -> f64 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    (to_shift * base) / (1.0 + (to_shift - 1.0) * base)
}

/// Build ComfyUI ModelSamplingDiscreteFlow 1000-entry sigma table.
pub fn build_flow_sigmas_table(shift: f64) -> Vec<f64> {
    let mut table = Vec::with_capacity(1000);
    for x in 1..=1000 {
        let t = x as f64 / 1000.0;
        table.push(time_snr_shift(shift, t));
    }
    table
}

/// ComfyUI `simple_scheduler` (matches BasicScheduler(scheduler="simple")).
pub fn simple_scheduler(shift: f64, steps: usize) -> Vec<f64> {
    let table = build_flow_sigmas_table(shift);
    let ss = (table.len() as f64) / (steps as f64);
    let mut sigs = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let idx = table.len() - 1 - ((x as f64 * ss) as usize);
        sigs.push(table[idx]);
    }
    sigs.push(0.0);
    sigs
}

/// ComfyUI `normal_scheduler` (matches BasicScheduler(scheduler="normal")).
pub fn normal_scheduler(shift: f64, steps: usize) -> Vec<f64> {
    let mut sigs = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let frac = if steps > 1 {
            1.0 - (i as f64) / ((steps - 1) as f64)
        } else {
            1.0
        };
        let t = (1.0 / 1000.0) + frac * (1.0 - 1.0 / 1000.0);
        sigs.push(time_snr_shift(shift, t));
    }
    sigs.push(0.0);
    sigs
}

/// Regularized incomplete beta I_x(a, b) via Lentz continued fraction for beta_scheduler PPF (zero crates!).
fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7)
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-12 {
            break;
        }
    }
    h
}

fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn beta_ppf(p: f64, a: f64, b: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let mut lo = 0.0;
    let mut hi = 1.0;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if beta_cdf(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// ComfyUI `beta_scheduler(alpha=0.6, beta=0.6)`.
pub fn beta_scheduler(shift: f64, steps: usize, alpha: f64, beta: f64) -> Vec<f64> {
    let table = build_flow_sigmas_table(shift);
    let total = (table.len() - 1) as f64;
    let mut sigs = Vec::with_capacity(steps + 1);
    let mut last_t: isize = -1;
    for i in 0..steps {
        let p = 1.0 - (i as f64) / (steps as f64);
        let t = (beta_ppf(p, alpha, beta) * total).round() as isize;
        if t != last_t {
            sigs.push(table[t.clamp(0, table.len() as isize - 1) as usize]);
        }
        last_t = t;
    }
    sigs.push(0.0);
    sigs
}

/// Apply denoise (< 1.0 for img2img/polish stage like DMAD 1088p polish).
pub fn apply_denoise(scheduler: &str, shift: f64, steps: usize, denoise: f64) -> Vec<f64> {
    let total_steps = if denoise < 0.9999 {
        ((steps as f64) / denoise).round() as usize
    } else {
        steps
    };
    let full = match scheduler {
        "beta" => beta_scheduler(shift, total_steps, 0.6, 0.6),
        "normal" => normal_scheduler(shift, total_steps),
        _ => simple_scheduler(shift, total_steps),
    };
    if denoise < 0.9999 && full.len() > steps + 1 {
        full[full.len() - (steps + 1)..].to_vec()
    } else {
        full
    }
}

/// Deterministic Xoshiro256** + Box-Muller Gaussian RNG (for reproducible seeds).
pub struct SeedRng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl SeedRng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
        }
        Self { s, spare: None }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline]
    fn next_f64_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9007199254740992.0)
    }

    pub fn randn(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v as f32;
        }
        let u1 = self.next_f64_open().max(1e-30);
        let u2 = self.next_f64_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        (r * theta.cos()) as f32
    }

    pub fn fill_randn(&mut self, dst: &mut [f32]) {
        for v in dst.iter_mut() {
            *v = self.randn();
        }
    }

    pub fn randn_vec(&mut self, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        self.fill_randn(&mut v);
        v
    }
}

/// PyTorch CPU `torch.Generator("cpu").manual_seed(seed)` (`at::mt19937_engine`)
/// + `normal_fill_16` Box-Muller `torch.randn(..., dtype=torch.float32)`.
/// Matches PyTorch CPU bit-closely (~1e-6 f32 trig ULP) for all multiple-of-16 sizes
/// (all H3 video patch rows [N, 96] and audio rows [2*T, 32] are exact multiples of 16).
pub struct TorchCpuRng {
    state: [u32; 624],
    left: usize,
    next: usize,
}

impl TorchCpuRng {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = (seed & 0xffff_ffff) as u32;
        for j in 1..624 {
            let prev = state[j - 1];
            state[j] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(j as u32);
        }
        Self {
            state,
            left: 1,
            next: 0,
        }
    }

    fn twist(&mut self) {
        for j in 0..624 {
            let y = (self.state[j] & 0x8000_0000) | (self.state[(j + 1) % 624] & 0x7fff_ffff);
            let mag = if (y & 1) != 0 { 0x9908_b0dfu32 } else { 0 };
            self.state[j] = self.state[(j + 397) % 624] ^ (y >> 1) ^ mag;
        }
        self.left = 624;
        self.next = 0;
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.twist();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    fn next_uniform_f32(&mut self) -> f32 {
        const MASK: u32 = (1 << 24) - 1;
        const DIV: f32 = 1.0 / ((1u32 << 24) as f32);
        (self.next_u32() & MASK) as f32 * DIV
    }

    pub fn fill_randn_f32(&mut self, dst: &mut [f32]) {
        const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
        let n = dst.len();
        let full_blocks = n / 16;
        let mut u = [0.0f32; 16];
        for blk in 0..full_blocks {
            for slot in &mut u {
                *slot = self.next_uniform_f32();
            }
            let base = blk * 16;
            for j in 0..8 {
                let u1 = (1.0f32 - u[j]) as f64;
                let u2 = u[j + 8] as f64;
                let r = (-2.0 * u1.ln()).sqrt() as f32;
                let theta = TWO_PI * u2;
                dst[base + j] = r * (theta.cos() as f32);
                dst[base + j + 8] = r * (theta.sin() as f32);
            }
        }
        let mut i = full_blocks * 16;
        while i < n {
            let u1 = (1.0f32 - self.next_uniform_f32()) as f64;
            let u2 = self.next_uniform_f32() as f64;
            let r = (-2.0 * u1.ln()).sqrt() as f32;
            let theta = TWO_PI * u2;
            dst[i] = r * (theta.cos() as f32);
            if i + 1 < n {
                dst[i + 1] = r * (theta.sin() as f32);
            }
            i += 2;
        }
    }

    pub fn randn_vec(&mut self, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        self.fill_randn_f32(&mut v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_cpu_rng_matches_pytorch_3101() {
        let mut rng = TorchCpuRng::new(3101);
        let v = rng.randn_vec(192);
        let expected = [
            -0.16025127f32,
            0.37477937,
            1.1663536,
            -0.15293463,
            -1.9413068,
            0.8719083,
            0.17710404,
            -0.19268039,
        ];
        for (i, &exp) in expected.iter().enumerate() {
            assert!(
                (v[i] - exp).abs() < 2e-6,
                "idx {}: got {}, expected {}",
                i,
                v[i],
                exp
            );
        }
    }
}

/// Flow-matching CONST denoised prediction from velocity: denoised = x - sigma * v
pub fn const_calculate_denoised(x: &[f32], v: &[f32], sigma: f32, out: &mut [f32]) {
    for i in 0..x.len() {
        out[i] = x[i] - sigma * v[i];
    }
}

/// One step of Euler sampler (exact match to ComfyUI sample_euler).
pub fn euler_step(x: &mut [f32], denoised: &[f32], sigma: f64, sigma_next: f64) {
    let dt = (sigma_next - sigma) as f32;
    let inv_s = (1.0 / sigma) as f32;
    for i in 0..x.len() {
        let d = (x[i] - denoised[i]) * inv_s;
        x[i] += d * dt;
    }
}

/// One step of RES Multistep sampler (exact match to ComfyUI sample_res_multistep, eta=0).
pub fn res_multistep_step(
    x: &mut [f32],
    denoised: &[f32],
    old_denoised: Option<&[f32]>,
    sigma: f64,
    sigma_next: f64,
    sigma_prev: f64,
    old_sigma_down: f64,
) {
    if sigma_next == 0.0 || old_denoised.is_none() {
        euler_step(x, denoised, sigma, sigma_next);
        return;
    }
    let old_d = old_denoised.unwrap();
    let t_fn = |s: f64| -s.ln();
    let phi1_fn = |t: f64| t.exp_m1() / t;
    let phi2_fn = |t: f64| (phi1_fn(t) - 1.0) / t;

    let t = t_fn(sigma);
    let t_old = t_fn(old_sigma_down);
    let t_next = t_fn(sigma_next);
    let t_prev = t_fn(sigma_prev);
    let h = t_next - t;
    let c2 = (t_prev - t_old) / h;

    let phi1_val = phi1_fn(-h);
    let phi2_val = phi2_fn(-h);
    let b1 = if c2.is_finite() && c2 != 0.0 {
        phi1_val - phi2_val / c2
    } else {
        0.0
    };
    let b2 = if c2.is_finite() && c2 != 0.0 {
        phi2_val / c2
    } else {
        0.0
    };
    let exp_nh = (-h).exp() as f32;
    let hb1 = (h * b1) as f32;
    let hb2 = (h * b2) as f32;

    for i in 0..x.len() {
        x[i] = exp_nh * x[i] + hb1 * denoised[i] + hb2 * old_d[i];
    }
}
