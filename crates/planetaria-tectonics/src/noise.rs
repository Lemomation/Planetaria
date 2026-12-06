use glam::DVec3;

const F3: f64 = 1.0 / 3.0;
const G3: f64 = 1.0 / 6.0;

const GRAD3: [[f64; 3]; 12] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
];

/// Deterministic SplitMix hash into gradient index `[0, 12)` for isotropic 3D Simplex noise.
#[inline]
fn grad_index(ix: i32, iy: i32, iz: i32, seed: u64) -> usize {
    let mut h = seed
        ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h % 12) as usize
}

#[inline]
fn simplex_contrib(dx: f64, dy: f64, dz: f64, gi: usize) -> f64 {
    let t = 0.6 - dx * dx - dy * dy - dz * dz;
    if t < 0.0 {
        0.0
    } else {
        let t2 = t * t;
        let g = GRAD3[gi];
        t2 * t2 * (g[0] * dx + g[1] * dy + g[2] * dz)
    }
}

/// Isotropic 3D Simplex gradient noise in `[-1.0, 1.0]` with zero cubic-grid axis artifacts.
pub fn simplex_3d(p: DVec3, seed: u64) -> f64 {
    let s = (p.x + p.y + p.z) * F3;
    let i = (p.x + s).floor() as i32;
    let j = (p.y + s).floor() as i32;
    let k = (p.z + s).floor() as i32;

    let t = (i + j + k) as f64 * G3;
    let x0 = p.x - (i as f64 - t);
    let y0 = p.y - (j as f64 - t);
    let z0 = p.z - (k as f64 - t);

    let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
        if y0 >= z0 {
            (1, 0, 0, 1, 1, 0)
        } else if x0 >= z0 {
            (1, 0, 0, 1, 0, 1)
        } else {
            (0, 0, 1, 1, 0, 1)
        }
    } else if y0 < z0 {
        (0, 0, 1, 0, 1, 1)
    } else if x0 < z0 {
        (0, 1, 0, 0, 1, 1)
    } else {
        (0, 1, 0, 1, 1, 0)
    };

    let x1 = x0 - i1 as f64 + G3;
    let y1 = y0 - j1 as f64 + G3;
    let z1 = z0 - k1 as f64 + G3;

    let x2 = x0 - i2 as f64 + 2.0 * G3;
    let y2 = y0 - j2 as f64 + 2.0 * G3;
    let z2 = z0 - k2 as f64 + 2.0 * G3;

    let x3 = x0 - 1.0 + 3.0 * G3;
    let y3 = y0 - 1.0 + 3.0 * G3;
    let z3 = z0 - 1.0 + 3.0 * G3;

    let n0 = simplex_contrib(x0, y0, z0, grad_index(i, j, k, seed));
    let n1 = simplex_contrib(x1, y1, z1, grad_index(i + i1, j + j1, k + k1, seed));
    let n2 = simplex_contrib(x2, y2, z2, grad_index(i + i2, j + j2, k + k2, seed));
    let n3 = simplex_contrib(x3, y3, z3, grad_index(i + 1, j + 1, k + 1, seed));

    (32.0 * (n0 + n1 + n2 + n3)).clamp(-1.0, 1.0)
}

#[inline]
pub fn value_noise_3d(p: DVec3, seed: u64) -> f64 {
    simplex_3d(p, seed)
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
        sum += amp * simplex_3d(p * freq, seed.wrapping_add(o as u64 * 1013));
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

/// Ridged multifractal noise in `[0.0, 1.0]` for jagged orogenic mountain chains.
pub fn ridged_fbm_3d(p: DVec3, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut weight = 1.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        let mut signal = 1.0 - simplex_3d(p * freq, seed.wrapping_add(o as u64 * 2029)).abs();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_noise_is_bounded_and_deterministic() {
        for i in 0..50 {
            let p = DVec3::new(i as f64 * 0.37, (i as f64 * 0.19).sin(), (i as f64 * 0.53).cos());
            let a = simplex_3d(p, 12345678);
            let b = simplex_3d(p, 12345678);
            assert_eq!(a, b);
            assert!((-1.0..=1.0).contains(&a));
        }
    }
}
