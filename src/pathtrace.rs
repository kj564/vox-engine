//! Path tracer CPU deterministik (v0.10): BVH, diffuse + metal
//! roughness aproksimasi GGX, emissive, langit hemisferik, matahari
//! dengan next-event estimation, multi-bounce GI (color bleeding,
//! contact shadow lembut, caustic kasar via bounce specular).
//!
//! Terinspirasi kategori lighting/path tracing Bloodshot
//! (anomalyco/bloodshot, MIT) — implementasi sendiri, bukan salinan.
//! Bukan pengganti raster untuk video penuh di VM tanpa GPU:
//! jalur hero-still/lookdev dan bukti look yang raster tidak bisa
//! (GI, bayangan area lembut, pantulan lingkungan nyata).

use crate::scene3d::{Camera3D, Mesh3D, Vec3};
use tiny_skia::{Color, Pixmap};

#[derive(Clone, Copy, Debug)]
pub struct PtMaterial {
    pub albedo: (f32, f32, f32),
    pub roughness: f32,
    pub metalness: f32,
    pub emissive: (f32, f32, f32),
}
impl PtMaterial {
    pub fn diffuse(color: Color) -> Self {
        Self { albedo: (color.red().powf(2.2), color.green().powf(2.2), color.blue().powf(2.2)), // sRGB->linear
               roughness: 0.9, metalness: 0.0, emissive: (0.0, 0.0, 0.0) }
    }
    pub fn metal(color: Color, roughness: f32) -> Self {
        Self { roughness, metalness: 1.0, ..Self::diffuse(color) }
    }
    pub fn emissive(color: Color, strength: f32) -> Self {
        Self { emissive: (color.red() * strength, color.green() * strength, color.blue() * strength),
               ..Self::diffuse(color) }
    }
}

#[derive(Clone, Copy)]
struct Tri { v: [Vec3; 3], n: [Vec3; 3], mat: usize, centroid: Vec3 }

pub struct PtScene {
    tris: Vec<Tri>,
    mats: Vec<PtMaterial>,
    pub sky_top: (f32, f32, f32),
    pub sky_bottom: (f32, f32, f32),
    pub sun_dir: Vec3,
    pub sun_color: (f32, f32, f32),
    pub sun_intensity: f32,
    bvh: Vec<Node>,
    order: Vec<u32>,
}
#[derive(Clone, Copy)]
struct Node { min: Vec3, max: Vec3, left: i32, start: u32, count: u32 }

impl Default for PtScene {
    fn default() -> Self {
        Self { tris: vec![], mats: vec![],
            sky_top: (0.35, 0.55, 0.95), sky_bottom: (0.85, 0.80, 0.70),
            sun_dir: Vec3::new(0.5, 0.8, 0.6).normalize(),
            sun_color: (1.0, 0.95, 0.88), sun_intensity: 2.4,
            bvh: vec![], order: vec![] }
    }
}

impl PtScene {
    pub fn new() -> Self { Self::default() }
    /// Path tracing bounded: mesh melanggar kontrak geometry
    /// ditolak sebelum BVH dibangun (bukan panic indeks).
    pub fn add_mesh_checked(&mut self, mesh: &Mesh3D, mat: PtMaterial,
                            transform: crate::scene3d::Mat4) -> Result<(), String> {
        mesh.validate_contract().map_err(|a| a.errors.join("; "))?;
        self.add_mesh(mesh, mat, transform);
        Ok(())
    }

    pub fn add_mesh(&mut self, mesh: &Mesh3D, mat: PtMaterial, transform: crate::scene3d::Mat4) {
        let mi = self.mats.len();
        self.mats.push(mat);
        let mut m = mesh.clone();
        if m.normals.len() != m.positions.len() { m.compute_smooth_normals(); }
        for tri in mesh.indices.iter()
            .filter(|tri| tri.iter().all(|&i| (i as usize) < mesh.positions.len())) {
            let v = [0, 1, 2].map(|k| transform.transform_point(mesh.positions[tri[k] as usize]));
            let n = [0, 1, 2].map(|k| transform.transform_dir(m.normals[tri[k] as usize]).normalize());
            self.tris.push(Tri { v, n, mat: mi, centroid: (v[0] + v[1] + v[2]) * (1.0 / 3.0) });
        }
    }
    pub fn triangle_count(&self) -> usize { self.tris.len() }

    fn build_bvh(&mut self) {
        self.order = (0..self.tris.len() as u32).collect();
        self.bvh.clear();
        if !self.tris.is_empty() {
            let n = self.tris.len() as u32;
            self.build_node(0, n);
        }
    }
    fn build_node(&mut self, start: u32, count: u32) -> i32 {
        let idx = self.bvh.len() as i32;
        let (mut mn, mut mx) = (Vec3::new(1e9, 1e9, 1e9), Vec3::new(-1e9, -1e9, -1e9));
        let (mut cmn, mut cmx) = (mn, mx);
        for &ti in &self.order[start as usize..(start + count) as usize] {
            let t = &self.tris[ti as usize];
            for v in t.v {
                mn = Vec3::new(mn.x.min(v.x), mn.y.min(v.y), mn.z.min(v.z));
                mx = Vec3::new(mx.x.max(v.x), mx.y.max(v.y), mx.z.max(v.z));
            }
            let c = t.centroid;
            cmn = Vec3::new(cmn.x.min(c.x), cmn.y.min(c.y), cmn.z.min(c.z));
            cmx = Vec3::new(cmx.x.max(c.x), cmx.y.max(c.y), cmx.z.max(c.z));
        }
        self.bvh.push(Node { min: mn, max: mx, left: -1, start, count });
        if count <= 8 { return idx; }
        let ext = cmx - cmn;
        let axis = if ext.x > ext.y && ext.x > ext.z { 0 } else if ext.y > ext.z { 1 } else { 2 };
        let mid = start + count / 2;
        let tris = &self.tris;
        self.order[start as usize..(start + count) as usize].sort_by(|&a, &b| {
            let (ca, cb) = (tris[a as usize].centroid, tris[b as usize].centroid);
            let (va, vb) = match axis { 0 => (ca.x, cb.x), 1 => (ca.y, cb.y), _ => (ca.z, cb.z) };
            va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
        });
        let left = self.build_node(start, mid - start);
        let right = self.build_node(mid, start + count - mid);
        self.bvh[idx as usize].left = left;
        // right disimpan implisit: node sesudah subtree kiri; simpan di count negatif? pakai start khusus
        self.bvh[idx as usize].count = 0;
        self.bvh[idx as usize].start = right as u32;
        idx
    }

    fn intersect(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, usize, f32, f32)> {
        let mut best: Option<(f32, usize, f32, f32)> = None;
        let mut stack = vec![0i32];
        while let Some(ni) = stack.pop() {
            let node = &self.bvh[ni as usize];
            if !ray_box(origin, dir, node.min, node.max, best.map(|b| b.0).unwrap_or(max_t)) { continue; }
            if node.count > 0 {
                for &ti in &self.order[node.start as usize..(node.start + node.count) as usize] {
                    let t = &self.tris[ti as usize];
                    if let Some((dist, u, v)) = ray_tri_uv(origin, dir, &t.v) {
                        if dist < best.map(|b| b.0).unwrap_or(max_t) {
                            best = Some((dist, ti as usize, u, v));
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.start as i32);
            }
        }
        best
    }

    fn sky(&self, dir: Vec3) -> (f32, f32, f32) {
        let t = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        (self.sky_bottom.0 + (self.sky_top.0 - self.sky_bottom.0) * s,
         self.sky_bottom.1 + (self.sky_top.1 - self.sky_bottom.1) * s,
         self.sky_bottom.2 + (self.sky_top.2 - self.sky_bottom.2) * s)
    }

    fn radiance(&self, mut origin: Vec3, mut dir: Vec3, rng: &mut Rng, max_bounces: u32) -> (f32, f32, f32) {
        let (mut thr, mut out) = ((1.0f32, 1.0f32, 1.0f32), (0.0f32, 0.0f32, 0.0f32));
        for bounce in 0..=max_bounces {
            let Some((dist, ti, u, v)) = self.intersect(origin, dir, 1e6) else {
                let s = self.sky(dir);
                out.0 += thr.0 * s.0; out.1 += thr.1 * s.1; out.2 += thr.2 * s.2;
                break;
            };
            let tri = &self.tris[ti];
            let mat = self.mats[tri.mat];
            let w = 1.0 - u - v;
            let mut n = (tri.n[0] * w + tri.n[1] * u + tri.n[2] * v).normalize();
            if n.dot(dir) > 0.0 { n = n * -1.0; }
            let p = origin + dir * dist;
            out.0 += thr.0 * mat.emissive.0;
            out.1 += thr.1 * mat.emissive.1;
            out.2 += thr.2 * mat.emissive.2;
            if bounce == max_bounces { break; }
            // Next-event: matahari langsung (bayangan keras dari sun,
            // lembut datang dari bounce/sky).
            let ndl = n.dot(self.sun_dir);
            if ndl > 0.0 && mat.metalness < 0.9 {
                let shadowed = self.intersect(p + n * 1e-3, self.sun_dir, 1e5).is_some();
                if !shadowed {
                    let k = ndl * self.sun_intensity * (1.0 - mat.metalness);
                    out.0 += thr.0 * mat.albedo.0 * self.sun_color.0 * k;
                    out.1 += thr.1 * mat.albedo.1 * self.sun_color.1 * k;
                    out.2 += thr.2 * mat.albedo.2 * self.sun_color.2 * k;
                }
            }
            // Scatter: metal = pantulan kasar, dielektrik = hemisferik.
            let spec_prob = mat.metalness * 0.9 + (1.0 - mat.roughness) * 0.1;
            if rng.next() < spec_prob {
                let refl = dir - n * (2.0 * dir.dot(n));
                let jitter = random_unit(rng) * mat.roughness * 0.6;
                dir = (refl + jitter).normalize();
                if dir.dot(n) <= 0.0 { dir = refl; }
                thr.0 *= mat.albedo.0; thr.1 *= mat.albedo.1; thr.2 *= mat.albedo.2;
            } else {
                dir = cosine_dir(n, rng);
                thr.0 *= mat.albedo.0 * (1.0 - mat.metalness * 0.85);
                thr.1 *= mat.albedo.1 * (1.0 - mat.metalness * 0.85);
                thr.2 *= mat.albedo.2 * (1.0 - mat.metalness * 0.85);
            }
            origin = p + n * 1e-3;
            // Russian roulette deterministik dari rng yang sama.
            if bounce > 2 {
                let q = thr.0.max(thr.1).max(thr.2).clamp(0.05, 0.95);
                if rng.next() > q { break; }
                thr.0 /= q; thr.1 /= q; thr.2 /= q;
            }
        }
        out
    }

    /// Render still path-traced. Deterministik: seed sama + spp sama
    /// = pixel sama persis, berapa pun thread (seed per pixel).
    pub fn render(&mut self, camera: &Camera3D, width: u32, height: u32,
                  samples_per_pixel: u32, max_bounces: u32, exposure: f32) -> Pixmap {
        self.build_bvh();
        let forward = (camera.target - camera.position).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_y_deg.to_radians() * 0.5).tan();
        let aspect = width as f32 / height as f32;
        let mut pm = Pixmap::new(width, height).expect("pt pixmap");
        let rows: Vec<&mut [u8]> = pm.data_mut().chunks_mut((width * 4) as usize).collect();
        let scene = &*self;
        std::thread::scope(|scope| {
            for (y, row) in rows.into_iter().enumerate() {
                scope.spawn(move || {
                    for x in 0..width {
                        let mut acc = (0f32, 0f32, 0f32);
                        for s in 0..samples_per_pixel.max(1) {
                            let mut rng = Rng::seed(x, y as u32, s);
                            let jx = (x as f32 + rng.next()) / width as f32 * 2.0 - 1.0;
                            let jy = 1.0 - (y as f32 + rng.next()) / height as f32 * 2.0;
                            let dir = (forward + right * (jx * aspect * tan_half)
                                + up * (jy * tan_half)).normalize();
                            let c = scene.radiance(camera.position, dir, &mut rng, max_bounces);
                            acc.0 += c.0; acc.1 += c.1; acc.2 += c.2;
                        }
                        let inv = exposure / samples_per_pixel.max(1) as f32;
                        let tone = |v: f32| {
                            let v = (v * inv).max(0.0);
                            let mapped = v / (1.0 + v); // Reinhard
                            (mapped.powf(1.0 / 2.2) * 255.0).clamp(0.0, 255.0) as u8
                        };
                        let o = (x * 4) as usize;
                        row[o] = tone(acc.0);
                        row[o + 1] = tone(acc.1);
                        row[o + 2] = tone(acc.2);
                        row[o + 3] = 255;
                    }
                });
            }
        });
        pm
    }
}

struct Rng(u64);
impl Rng {
    fn seed(x: u32, y: u32, s: u32) -> Self {
        let mut h = 0x9e37_79b9_7f4a_7c15u64
            ^ (x as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (y as u64).wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ (s as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        h ^= h >> 29; h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9); h ^= h >> 32;
        Rng(h.max(1))
    }
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}
fn random_unit(rng: &mut Rng) -> Vec3 {
    loop {
        let v = Vec3::new(rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
        if v.length() <= 1.0 && v.length() > 1e-4 { return v.normalize(); }
    }
}
fn cosine_dir(n: Vec3, rng: &mut Rng) -> Vec3 {
    let (u, v) = (rng.next(), rng.next());
    let r = u.sqrt();
    let phi = std::f32::consts::TAU * v;
    let tangent = if n.y.abs() < 0.9 { Vec3::Y.cross(n).normalize() }
        else { Vec3::new(1.0, 0.0, 0.0).cross(n).normalize() };
    let bitangent = n.cross(tangent);
    (tangent * (r * phi.cos()) + bitangent * (r * phi.sin()) + n * (1.0 - u).sqrt()).normalize()
}
fn ray_box(origin: Vec3, dir: Vec3, mn: Vec3, mx: Vec3, max_t: f32) -> bool {
    let (mut tmin, mut tmax) = (0.0f32, max_t);
    for (o, d, lo, hi) in [(origin.x, dir.x, mn.x, mx.x), (origin.y, dir.y, mn.y, mx.y), (origin.z, dir.z, mn.z, mx.z)] {
        if d.abs() < 1e-9 {
            if o < lo || o > hi { return false; }
        } else {
            let (mut t0, mut t1) = ((lo - o) / d, (hi - o) / d);
            if t0 > t1 { std::mem::swap(&mut t0, &mut t1); }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax { return false; }
        }
    }
    true
}
fn ray_tri_uv(origin: Vec3, dir: Vec3, tri: &[Vec3; 3]) -> Option<(f32, f32, f32)> {
    let (e1, e2) = (tri[1] - tri[0], tri[2] - tri[0]);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 { return None; }
    let inv = 1.0 / det;
    let tv = origin - tri[0];
    let u = tv.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) { return None; }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 { return None; }
    let t = e2.dot(q) * inv;
    if t > 1e-4 { Some((t, u, v)) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene3d::Mat4;
    #[test]
    fn deterministic_and_gi_bleed() {
        let build = || {
            let mut s = PtScene::new();
            s.add_mesh(&Mesh3D::plane(10.0, Color::WHITE), PtMaterial::diffuse(Color::WHITE), Mat4::identity());
            // Dinding merah kiri: lantai dekatnya harus kemerahan (GI).
            s.add_mesh(&Mesh3D::cuboid(0.2, 4.0, 6.0, [Color::from_rgba8(220, 30, 30, 255); 6]),
                PtMaterial::diffuse(Color::from_rgba8(220, 30, 30, 255)),
                Mat4::translation(Vec3::new(-2.0, 2.0, 0.0)));
            s
        };
        let cam = Camera3D::new(Vec3::new(0.0, 3.0, 7.0), Vec3::new(0.0, 0.5, 0.0));
        let a = build().render(&cam, 64, 64, 32, 4, 1.0);
        let b = build().render(&cam, 64, 64, 32, 4, 1.0);
        assert_eq!(a.data(), b.data(), "seed sama harus bit-identik");
        // Pixel lantai kiri bawah lebih merah dari kanan bawah.
        let px = |pm: &Pixmap, x: u32, y: u32| {
            let o = ((y * pm.width() + x) * 4) as usize;
            (pm.data()[o] as i32, pm.data()[o + 2] as i32)
        };
        let (lr, lb) = px(&a, 14, 52);
        let (rr, rb) = px(&a, 50, 52);
        assert!(lr - lb > rr - rb, "color bleeding GI: kiri {lr},{lb} kanan {rr},{rb}");
    }
}
