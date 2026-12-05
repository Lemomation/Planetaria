use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_4;

/// Six faces of the cubed-sphere projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CubeFace {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl CubeFace {
    pub const ALL: [CubeFace; 6] = [
        CubeFace::PosX,
        CubeFace::NegX,
        CubeFace::PosY,
        CubeFace::NegY,
        CubeFace::PosZ,
        CubeFace::NegZ,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Quadtree tile address on the cubed sphere (used by tile streaming).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileId {
    pub face: CubeFace,
    pub lod: u8,
    pub x: u32,
    pub y: u32,
}

/// Equiangular cubed-sphere projection from face `(u, v)` in `[-1, 1]` to a unit vector on `S^2`.
/// Using `tan(u * pi/4)` minimizes area distortion across cube corners compared to linear projection.
pub fn face_uv_to_sphere(face: CubeFace, u: f64, v: f64) -> DVec3 {
    let tu = (u * FRAC_PI_4).tan();
    let tv = (v * FRAC_PI_4).tan();
    let raw = match face {
        CubeFace::PosX => DVec3::new(1.0, tv, -tu),
        CubeFace::NegX => DVec3::new(-1.0, tv, tu),
        CubeFace::PosY => DVec3::new(tu, 1.0, -tv),
        CubeFace::NegY => DVec3::new(tu, -1.0, tv),
        CubeFace::PosZ => DVec3::new(tu, tv, 1.0),
        CubeFace::NegZ => DVec3::new(-tu, tv, -1.0),
    };
    raw.normalize()
}

/// Great-circle distance in km between two unit-sphere directions on a planet of `radius_km`.
pub fn great_circle_distance_km(a: DVec3, b: DVec3, radius_km: f64) -> f64 {
    a.normalize().dot(b.normalize()).clamp(-1.0, 1.0).acos() * radius_km
}

/// Converts a unit-sphere direction to `(lat_deg, lon_deg)`.
pub fn dir_to_lat_lon(dir: DVec3) -> (f64, f64) {
    let d = dir.normalize();
    let lat = d.y.clamp(-1.0, 1.0).asin().to_degrees();
    let lon = d.z.atan2(d.x).to_degrees();
    (lat, lon)
}

/// Inverse equiangular cubed-sphere projection from a unit vector on `S^2` to `(face, u, v)` with `u, v in [-1, 1]`.
pub fn sphere_to_face_uv(p: DVec3) -> (CubeFace, f64, f64) {
    let ax = p.x.abs();
    let ay = p.y.abs();
    let az = p.z.abs();

    let (face, tu, tv) = if ax >= ay && ax >= az {
        if p.x >= 0.0 {
            (CubeFace::PosX, -p.z / ax, p.y / ax)
        } else {
            (CubeFace::NegX, p.z / ax, p.y / ax)
        }
    } else if ay >= ax && ay >= az {
        if p.y >= 0.0 {
            (CubeFace::PosY, p.x / ay, -p.z / ay)
        } else {
            (CubeFace::NegY, p.x / ay, p.z / ay)
        }
    } else if p.z >= 0.0 {
        (CubeFace::PosZ, p.x / az, p.y / az)
    } else {
        (CubeFace::NegZ, -p.x / az, p.y / az)
    };

    let u = (tu.atan() / FRAC_PI_4).clamp(-1.0, 1.0);
    let v = (tv.atan() / FRAC_PI_4).clamp(-1.0, 1.0);
    (face, u, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubed_sphere_round_trip() {
        for face in CubeFace::ALL {
            for &u in &[-0.85, -0.25, 0.0, 0.4, 0.9] {
                for &v in &[-0.85, -0.1, 0.0, 0.55, 0.9] {
                    let p = face_uv_to_sphere(face, u, v);
                    assert!((p.length() - 1.0).abs() < 1e-12);
                    let (f2, u2, v2) = sphere_to_face_uv(p);
                    assert_eq!(face, f2);
                    assert!((u - u2).abs() < 1e-10);
                    assert!((v - v2).abs() < 1e-10);
                }
            }
        }
    }
}
