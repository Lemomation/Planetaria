use glam::DVec3;

/// Deterministic 3D value noise + fBm for organic plate boundaries and terrain detail.
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32, seed: u64) -> f64 {
    let mut h = seed
        ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

#[inline]
fn smooth(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

pub fn value_noise_3d(p: DVec3, seed: u64) -> f64 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = smooth(p.x - ix as f64);
    let fy = smooth(p.y - iy as f64);
    let fz = smooth(p.z - iz as f64);

    let c000 = hash3(ix, iy, iz, seed);
    let c100 = hash3(ix + 1, iy, iz, seed);
    let c010 = hash3(ix, iy + 1, iz, seed);
    let c110 = hash3(ix + 1, iy + 1, iz, seed);
    let c001 = hash3(ix, iy, iz + 1, seed);
    let c101 = hash3(ix + 1, iy, iz + 1, seed);
    let c011 = hash3(ix, iy + 1, iz + 1, seed);
    let c111 = hash3(ix + 1, iy + 1, iz + 1, seed);

    let x00 = lerp(c000, c100, fx);
    let x10 = lerp(c010, c110, fx);
    let x01 = lerp(c001, c101, fx);
    let x11 = lerp(c011, c111, fx);
    let y0 = lerp(x00, x10, fy);
    let y1 = lerp(x01, x11, fy);
    lerp(y0, y1, fz)
}

pub fn fbm_3d(p: DVec3, seed: u64, octaves: u32) -> f64 {
    fbm_3d_gain(p, seed, octaves, 0.5)
}

pub fn fbm_3d_gain(p: DVec3, seed: u64, octaves: u32, gain: f64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        sum += amp * value_noise_3d(p * freq, seed.wrapping_add(o as u64 * 1013));
        norm += amp;
        amp *= gain;
        freq *= 2.03;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

/// Ridged multifractal noise in [0.0, 1.0] for jagged orogenic mountain chains.
pub fn ridged_fbm_3d(p: DVec3, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut weight = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let mut signal = 1.0 - value_noise_3d(p * freq, seed.wrapping_add(o as u64 * 2029)).abs();
        signal *= signal;
        signal *= weight;
        weight = (signal * 1.8).clamp(0.15, 1.0);
        sum += signal * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.11;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}
