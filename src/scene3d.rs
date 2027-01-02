//! Renderer 3D software untuk vox-engine (v0.4): rasterizer segitiga CPU
//! tanpa dependensi baru, dirender ke `Pixmap` perantara lalu di-composite
//! ke `Canvas` — pola yang sama dengan teks outline / mesh warp, sehingga
//! transform, clip, alpha grup, kamera 2D, dan transisi tetap berlaku.
//!
//! Konvensi (diputuskan sekali, jangan diubah diam-diam):
//! - Right-handed, Y ke atas, kamera memandang −Z di ruang pandang.
//! - `Mat4` row-major, vektor kolom: `p' = M * p`.
//! - Winding CCW dilihat dari luar = muka depan (normal keluar).
//! - Warna dihitung di ruang sRGB byte seperti jalur 2D (tanpa linearisasi).
//! - Piksel ditulis premultiplied; muka opak a=255, muka transparan
//!   di-blend src-over premultiplied dan tidak menulis depth.
//! - Komposisi tetap fungsi murni per frame: tidak ada state antar-frame,
//!   aman dirender paralel per chunk seperti partikel seeded.

use crate::{rgb, Canvas};
use std::ops::{Add, Mul, Neg, Sub};
use tiny_skia::{Color, Pixmap, PixmapPaint, Transform};

// ---------- Vec3 ----------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const Y: Vec3 = Vec3 { x: 0.0, y: 1.0, z: 0.0 };

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn normalize(self) -> Vec3 {
        let l = self.length();
        if l > 1e-9 && l.is_finite() {
            self * (1.0 / l)
        } else {
            Vec3::ZERO
        }
    }
    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        self + (o - self) * t
    }
    pub(crate) fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

// ---------- Mat4 ----------

/// Matriks 4×4 row-major (`m[baris * 4 + kolom]`), vektor kolom.
#[derive(Clone, Copy, Debug)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub fn identity() -> Self {
        Mat4([
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    /// `self * other` — `other` diterapkan lebih dulu ke titik.
    pub fn mul(self, o: Mat4) -> Mat4 {
        let (a, b) = (&self.0, &o.0);
        let mut m = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                m[r * 4 + c] = a[r * 4] * b[c]
                    + a[r * 4 + 1] * b[4 + c]
                    + a[r * 4 + 2] * b[8 + c]
                    + a[r * 4 + 3] * b[12 + c];
            }
        }
        Mat4(m)
    }

    /// Transform titik (w=1) dengan perspective divide bila w ≠ 0,1.
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let m = &self.0;
        let x = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
        let y = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7];
        let z = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];
        let w = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15];
        if w.abs() > 1e-9 && (w - 1.0).abs() > 1e-9 {
            Vec3::new(x / w, y / w, z / w)
        } else {
            Vec3::new(x, y, z)
        }
    }

    /// Transform arah (w=0, tanpa translasi) — untuk normal/vektor.
    pub fn transform_dir(self, p: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3::new(
            m[0] * p.x + m[1] * p.y + m[2] * p.z,
            m[4] * p.x + m[5] * p.y + m[6] * p.z,
            m[8] * p.x + m[9] * p.y + m[10] * p.z,
        )
    }

    pub fn translation(p: Vec3) -> Mat4 {
        let mut m = Mat4::identity();
        m.0[3] = p.x;
        m.0[7] = p.y;
        m.0[11] = p.z;
        m
    }

    pub fn scale(s: Vec3) -> Mat4 {
        let mut m = Mat4::identity();
        m.0[0] = s.x;
        m.0[5] = s.y;
        m.0[10] = s.z;
        m
    }

    pub fn rotation_x(deg: f32) -> Mat4 {
        let (s, c) = deg.to_radians().sin_cos();
        Mat4([
            1.0, 0.0, 0.0, 0.0, //
            0.0, c, -s, 0.0, //
            0.0, s, c, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ])
    }
    pub fn rotation_y(deg: f32) -> Mat4 {
        let (s, c) = deg.to_radians().sin_cos();
        Mat4([
            c, 0.0, s, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            -s, 0.0, c, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ])
    }
    pub fn rotation_z(deg: f32) -> Mat4 {
        let (s, c) = deg.to_radians().sin_cos();
        Mat4([
            c, -s, 0.0, 0.0, //
            s, c, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    /// Model matrix dari posisi + rotasi Euler derajat (x=pitch, y=yaw,
    /// z=roll) + skala: `T * Ry * Rx * Rz * S` — pitch/roll lokal dulu,
    /// baru yaw dunia, cocok untuk ayunan lengan/kaki karakter ber-yaw.
    pub fn from_trs(position: Vec3, rotation_deg: Vec3, scale: Vec3) -> Mat4 {
        Mat4::translation(position)
            .mul(Mat4::rotation_y(rotation_deg.y))
            .mul(Mat4::rotation_x(rotation_deg.x))
            .mul(Mat4::rotation_z(rotation_deg.z))
            .mul(Mat4::scale(scale))
    }

    /// View matrix look-at: kamera di `eye` memandang `target`.
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let z_axis = (eye - target).normalize(); // mundur dari arah pandang
        let mut x_axis = up.cross(z_axis);
        if x_axis.length() < 1e-6 {
            // up sejajar arah pandang: pilih sumbu cadangan yang tegak lurus.
            x_axis = Vec3::new(0.0, 0.0, 1.0).cross(z_axis);
            if x_axis.length() < 1e-6 {
                x_axis = Vec3::new(1.0, 0.0, 0.0);
            }
        }
        let x_axis = x_axis.normalize();
        let y_axis = z_axis.cross(x_axis);
        Mat4([
            x_axis.x, x_axis.y, x_axis.z, -x_axis.dot(eye), //
            y_axis.x, y_axis.y, y_axis.z, -y_axis.dot(eye), //
            z_axis.x, z_axis.y, z_axis.z, -z_axis.dot(eye), //
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    /// Proyeksi perspektif gaya OpenGL (NDC x kanan, y atas, z −1..1).
    /// Rasterizer memakai rumus setara secara langsung; matriks ini untuk
    /// keperluan komposisi/uji di luar rasterizer.
    pub fn perspective(fov_y_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        let (n, fa) = (near.max(1e-4), far.max(near + 1e-3));
        Mat4([
            f / aspect.max(1e-4), 0.0, 0.0, 0.0, //
            0.0, f, 0.0, 0.0, //
            0.0, 0.0, (fa + n) / (n - fa), 2.0 * fa * n / (n - fa), //
            0.0, 0.0, -1.0, 0.0,
        ])
    }
}

// ---------- Kamera, cahaya, scene ----------

#[derive(Clone, Copy, Debug)]
pub struct Camera3D {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
}

/// Gerakan kamera sinematik deterministik (v0.7): dolly/pan antar dua
/// pose dengan easing smoothstep, punch FOV, dan shake terkendali
/// (amplitudo dunia, meluruh di ujung gerakan). `sample(t)` murni:
/// t sama = kamera sama, aman untuk render paralel per frame.
#[derive(Clone, Copy, Debug)]
pub struct CameraMove3D {
    pub from_position: Vec3,
    pub to_position: Vec3,
    pub from_target: Vec3,
    pub to_target: Vec3,
    pub from_fov_y_deg: f32,
    pub to_fov_y_deg: f32,
    /// Amplitudo shake maksimum (satuan dunia); 0 = tanpa shake.
    pub shake_amplitude: f32,
    /// Frekuensi shake (Hz terhadap t ternormalisasi 0..1 dikali ini).
    pub shake_cycles: f32,
    pub seed: u32,
}

impl CameraMove3D {
    pub fn new(from: Camera3D, to: Camera3D) -> Self {
        Self {
            from_position: from.position,
            to_position: to.position,
            from_target: from.target,
            to_target: to.target,
            from_fov_y_deg: from.fov_y_deg,
            to_fov_y_deg: to.fov_y_deg,
            shake_amplitude: 0.0,
            shake_cycles: 9.0,
            seed: 1,
        }
    }
    pub fn with_shake(mut self, amplitude: f32, cycles: f32, seed: u32) -> Self {
        self.shake_amplitude = amplitude.max(0.0);
        self.shake_cycles = cycles.max(0.0);
        self.seed = seed;
        self
    }
    /// Dolly-zoom (vertigo): kamera bergerak dari `from` ke `to`
    /// memandang `target`, FOV dikompensasi rasio jarak sehingga
    /// ukuran subjek di target tetap, latar yang "bernapas".
    pub fn dolly_zoom(from: Vec3, to: Vec3, target: Vec3, base_fov_y_deg: f32) -> Self {
        let d0 = (from - target).length().max(1e-4);
        let d1 = (to - target).length().max(1e-4);
        // Ukuran subjek ∝ 1/(jarak·tan(fov/2)): mendekat (d1<d0)
        // menuntut tan membesar sebanding d0/d1 agar subjek tetap.
        let tan0 = (base_fov_y_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
        let fov1 = 2.0 * (tan0 * d0 / d1).atan().to_degrees();
        Self {
            from_position: from,
            to_position: to,
            from_target: target,
            to_target: target,
            from_fov_y_deg: base_fov_y_deg,
            to_fov_y_deg: fov1,
            shake_amplitude: 0.0,
            shake_cycles: 9.0,
            seed: 1,
        }
    }
    pub fn sample(&self, t: f32) -> Camera3D {
        let t = t.clamp(0.0, 1.0);
        let e = t * t * (3.0 - 2.0 * t);
        let mut pos = self.from_position.lerp(self.to_position, e);
        let target = self.from_target.lerp(self.to_target, e);
        if self.shake_amplitude > 0.0 {
            // Shake deterministik dua sumbu, envelope sin(pi t) agar
            // awal/akhir gerakan bersih (cut tidak melompat).
            let env = (std::f32::consts::PI * t).sin() * self.shake_amplitude;
            let ph = self.seed as f32 * 1.618_034;
            let w = std::f32::consts::TAU * self.shake_cycles * t;
            let forward = (target - pos).normalize();
            let right = forward.cross(Vec3::Y).normalize();
            let up = right.cross(forward);
            pos = pos
                + right * ((w + ph).sin() * env)
                + up * ((w * 1.37 + ph * 2.1).cos() * env * 0.7);
        }
        Camera3D::new(pos, target)
            .with_fov(self.from_fov_y_deg + (self.to_fov_y_deg - self.from_fov_y_deg) * e)
    }
}

impl Camera3D {
    pub fn new(position: Vec3, target: Vec3) -> Self {
        Self {
            position,
            target,
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near: 0.1,
            far: 200.0,
        }
    }

    /// Kamera mengelilingi `center`: yaw 0 = dari +Z, yaw positif berputar
    /// ke +X, pitch positif = kamera di atas memandang turun.
    pub fn orbit(center: Vec3, radius: f32, yaw_deg: f32, pitch_deg: f32) -> Self {
        let (sy, cy) = yaw_deg.to_radians().sin_cos();
        let (sp, cp) = pitch_deg.to_radians().sin_cos();
        let pos = center + Vec3::new(radius * sy * cp, radius * sp, radius * cy * cp);
        Camera3D::new(pos, center)
    }

    pub fn with_fov(mut self, fov_y_deg: f32) -> Self {
        self.fov_y_deg = fov_y_deg;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Light3D {
    /// Arah DARI permukaan KE cahaya (dinormalisasi saat render).
    pub direction: Vec3,
    pub color: Color,
    /// Lantai cahaya 0..1 agar muka membelakangi cahaya tidak hitam pekat.
    pub ambient: f32,
}

impl Default for Light3D {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.5, 0.8, 0.6),
            color: rgb(255, 255, 255),
            ambient: 0.35,
        }
    }
}

/// Kabut jarak: warna dicampur ke `color` antara jarak pandang
/// `start`..`end`, faktor per-vertex diinterpolasi perspective-correct
/// sehingga bidang raksasa (jalan/tanah) bergradasi mulus ke horizon.
#[derive(Clone, Copy, Debug)]
pub struct Fog3D {
    pub color: Color,
    pub start: f32,
    pub end: f32,
}

#[derive(Clone, Debug)]
pub struct Scene3D {
    pub camera: Camera3D,
    pub light: Light3D,
    /// `None` = transparan (composite di atas latar 2D Canvas).
    pub background: Option<Color>,
    pub cull_backfaces: bool,
    /// Supersampling: 1 = mentah, 2 = render 2× lalu downscale bilinear
    /// saat composite. Opt-in per scene (biaya piksel naik kuadrat).
    pub ssaa: u32,
    pub fog: Option<Fog3D>,
    /// Kekuatan outline siluet 0..1 (0 = mati): piksel yang jauh lebih
    /// dekat dari tetangga kanan/bawahnya digelapkan — tepi objek terbaca
    /// tegas di atas latar, gaya toon/game. Post-pass dari depth buffer.
    pub outline: f32,
}

impl Scene3D {
    pub fn new(camera: Camera3D) -> Self {
        Self { camera, ..Default::default() }
    }
}

impl Default for Scene3D {
    fn default() -> Self {
        Self {
            camera: Camera3D::new(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO),
            light: Light3D::default(),
            background: None,
            cull_backfaces: true,
            ssaa: 1,
            fog: None,
            outline: 0.0,
        }
    }
}

// ---------- Mesh & objek ----------

/// Hasil `Mesh3D::audit`: kontrak geometry bersama modeling,
/// glTF/OBJ import, raster, dan path tracer. `signed_volume`
/// negatif = winding mayoritas terbalik (normal ke dalam).
#[derive(Clone, Debug, Default)]
pub struct MeshAudit {
    pub vertices: usize,
    pub triangles: usize,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub surface_area: f64,
    pub signed_volume: f64,
    pub duplicate_position_vertices: usize,
    pub degenerate_triangles: usize,
    pub out_of_range_triangles: usize,
    pub non_finite_positions: usize,
    pub non_finite_uvs: usize,
    pub zero_normals: usize,
    pub non_unit_normals: usize,
    pub open_edges: usize,
    pub nonmanifold_edges: usize,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl MeshAudit {
    pub fn is_valid(&self) -> bool { self.errors.is_empty() }
    pub fn is_watertight(&self) -> bool {
        self.triangles > 0 && self.open_edges == 0 && self.nonmanifold_edges == 0
    }
}

#[derive(Clone, Debug)]
pub struct Mesh3D {
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
    /// Warna per segitiga; kosong = pakai `tint` objek. Bila terisi,
    /// `tint` tetap mengalikan (putih = netral).
    pub face_colors: Vec<Color>,
    /// UV per vertex untuk tekstur gambar (v0.6); kosong = tanpa UV.
    /// Konvensi OBJ: (0,0) kiri-bawah, (1,1) kanan-atas, wrap repeat.
    pub uvs: Vec<[f32; 2]>,
    /// Normal per vertex untuk smooth shading (v0.6); kosong = flat.
    pub normals: Vec<Vec3>,
    /// AO baked per vertex 0..1 (v0.11); kosong = 1.0 semua.
    /// Kontrak: kosong atau == positions.len(), nilai finite 0..=1.
    pub vertex_ao: Vec<f32>,
    /// Material group per segitiga (v0.11); kosong = grup 0 semua.
    /// Kontrak: kosong atau == indices.len(). Grup dipakai
    /// raster/PT/glTF untuk batch per material tanpa menebak warna.
    pub face_materials: Vec<u16>,
}

/// Satu material group: rentang segitiga se-material sesudah
/// `Mesh3D::material_groups` mengurutkan indeks per grup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialGroup {
    pub material: u16,
    pub start: usize,
    pub count: usize,
}

impl Mesh3D {
    pub fn new(positions: Vec<Vec3>, indices: Vec<[u32; 3]>, face_colors: Vec<Color>) -> Self {
        Self { positions, indices, face_colors, uvs: Vec::new(), normals: Vec::new(), vertex_ao: Vec::new(), face_materials: Vec::new() }
    }

    pub fn with_uvs(mut self, uvs: Vec<[f32; 2]>) -> Self {
        self.uvs = uvs;
        self
    }
    pub fn with_normals(mut self, normals: Vec<Vec3>) -> Self {
        self.normals = normals;
        self
    }
    pub fn with_vertex_ao(mut self, vertex_ao: Vec<f32>) -> Self {
        self.vertex_ao = vertex_ao;
        self
    }
    pub fn with_face_materials(mut self, face_materials: Vec<u16>) -> Self {
        self.face_materials = face_materials;
        self
    }
    /// AO vertex i; 1.0 bila tidak di-bake.
    pub fn ao_at(&self, i: usize) -> f32 {
        self.vertex_ao.get(i).copied().unwrap_or(1.0).clamp(0.0, 1.0)
    }
    /// Material segitiga ti; 0 bila tanpa grup.
    pub fn material_at(&self, ti: usize) -> u16 {
        self.face_materials.get(ti).copied().unwrap_or(0)
    }
    /// Urutkan segitiga per material (stabil), face_colors ikut,
    /// kembalikan rentang grup untuk draw batch per material.
    pub fn material_groups(&mut self) -> Vec<MaterialGroup> {
        let n = self.indices.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&ti| self.material_at(ti));
        let idx: Vec<_> = order.iter().map(|&ti| self.indices[ti]).collect();
        if self.face_colors.len() == n {
            self.face_colors = order.iter().map(|&ti| self.face_colors[ti]).collect();
        }
        if self.face_materials.len() == n {
            self.face_materials = order.iter().map(|&ti| self.face_materials[ti]).collect();
        }
        self.indices = idx;
        let mut groups: Vec<MaterialGroup> = Vec::new();
        for ti in 0..n {
            let m = self.material_at(ti);
            match groups.last_mut() {
                Some(g) if g.material == m => g.count += 1,
                _ => groups.push(MaterialGroup { material: m, start: ti, count: 1 }),
            }
        }
        groups
    }
    /// Pecah jadi mesh per material group (usul Claude mesh_tools):
    /// atribut per-vertex disalin utuh, indeks segitiga grup saja.
    /// Render gabungan vs hasil pecah harus paritas pixel.
    pub fn split_by_material(&self) -> Vec<(u16, Mesh3D)> {
        let mut mats: Vec<u16> = (0..self.indices.len()).map(|ti| self.material_at(ti)).collect();
        mats.sort_unstable(); mats.dedup();
        mats.into_iter().map(|mat| {
            let mut m = Mesh3D {
                positions: self.positions.clone(), indices: Vec::new(),
                face_colors: Vec::new(), uvs: self.uvs.clone(),
                normals: self.normals.clone(), vertex_ao: self.vertex_ao.clone(),
                face_materials: Vec::new(),
            };
            for ti in 0..self.indices.len() {
                if self.material_at(ti) == mat {
                    m.indices.push(self.indices[ti]);
                    if self.face_colors.len() == self.indices.len() {
                        m.face_colors.push(self.face_colors[ti]);
                    }
                    m.face_materials.push(mat);
                }
            }
            (mat, m)
        }).collect()
    }
    /// Guard winding usul Gemini: balik segitiga yang normal mukanya
    /// menghadap ke `center` (winding terbalik = shading gelap total).
    /// Hanya untuk mesh tertutup cembung-ish; kembalikan jumlah dibalik.
    pub fn fix_inverted_winding(&mut self, center: Vec3) -> usize {
        let mut flipped = 0;
        for tri in &mut self.indices {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= self.positions.len() || b >= self.positions.len() || c >= self.positions.len() { continue; }
            let (p, q, r) = (self.positions[a], self.positions[b], self.positions[c]);
            let n = (q - p).cross(r - p);
            let centroid = (p + q + r) * (1.0 / 3.0);
            if n.length() > 1e-12 && n.dot(centroid - center) < 0.0 {
                tri.swap(1, 2);
                flipped += 1;
            }
        }
        flipped
    }
    /// Normal crease-split usul Gemini: rata-rata muka berbagi posisi,
    /// tapi muka yang menyimpang > `crease_deg` dari normal terakumulasi
    /// mendapat vertex duplikat (UV/AO disalin) agar rim disc/pad tetap
    /// tajam, tidak bleed. Kembalikan jumlah vertex hasil split.
    pub fn recompute_crease_split_normals(&mut self, crease_deg: f32) -> usize {
        let cos_t = crease_deg.clamp(0.0, 180.0).to_radians().cos();
        let face_n: Vec<Vec3> = self.indices.iter().map(|t| {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if a >= self.positions.len() || b >= self.positions.len() || c >= self.positions.len() {
                Vec3::ZERO
            } else {
                (self.positions[b] - self.positions[a]).cross(self.positions[c] - self.positions[a])
            }
        }).collect();
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        let mut seeded = vec![false; self.positions.len()];
        let mut splits = 0;
        for ti in 0..self.indices.len() {
            let fn_u = face_n[ti].normalize();
            if fn_u.length() < 0.5 { continue; }
            for corner in 0..3 {
                let idx = self.indices[ti][corner] as usize;
                if idx >= acc.len() { continue; }
                if !seeded[idx] {
                    acc[idx] = face_n[ti];
                    seeded[idx] = true;
                } else if acc[idx].normalize().dot(fn_u) >= cos_t {
                    acc[idx] = acc[idx] + face_n[ti];
                } else {
                    // Split: duplikat vertex, atribut per-vertex ikut.
                    self.positions.push(self.positions[idx]);
                    if self.uvs.len() == acc.len() { let uv = self.uvs[idx]; self.uvs.push(uv); }
                    if self.vertex_ao.len() == acc.len() { let ao = self.vertex_ao[idx]; self.vertex_ao.push(ao); }
                    acc.push(face_n[ti]);
                    seeded.push(true);
                    self.indices[ti][corner] = (self.positions.len() - 1) as u32;
                    splits += 1;
                }
            }
        }
        self.normals = acc.iter().map(|n| n.normalize()).collect();
        splits
    }

    /// Hitung normal vertex rata-rata (smooth) dari muka yang berbagi
    /// posisi persis sama. Untuk mesh OBJ tanpa `vn` / primitif kasar.
    /// O(vertex + segitiga): duplikat posisi dikelompokkan via hash
    /// bit posisi persis (-0.0 dinormalkan ke 0.0). Versi lama O(n^2)
    /// terukur 1390 ms pada sphere 49.601 vertex (bench 2027-01-02).
    pub fn compute_smooth_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        for tri in &self.indices {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= acc.len() || b >= acc.len() || c >= acc.len() {
                continue;
            }
            let n = (self.positions[b] - self.positions[a])
                .cross(self.positions[c] - self.positions[a]);
            for &i in &[a, b, c] {
                acc[i] = acc[i] + n;
            }
        }
        let key = |p: Vec3| {
            let b = |v: f32| if v == 0.0 { 0 } else { v.to_bits() };
            (b(p.x), b(p.y), b(p.z))
        };
        let mut groups: std::collections::HashMap<(u32, u32, u32), Vec3> =
            std::collections::HashMap::with_capacity(self.positions.len());
        for (i, p) in self.positions.iter().enumerate() {
            let e = groups.entry(key(*p)).or_insert(Vec3::ZERO);
            *e = *e + acc[i];
        }
        self.normals = self.positions.iter()
            .map(|p| groups.get(&key(*p)).copied().unwrap_or(Vec3::ZERO).normalize())
            .collect();
    }

    /// Buang segitiga degenerate (luas ~0: pole berimpit, indeks
    /// berulang) dan yang indeksnya di luar jangkauan, menjaga
    /// `face_colors` tetap sejajar. Usul Gemini
    /// (sanitize_poles_and_degenerates) diadaptasi ke API asli:
    /// pole primitif sendiri sudah fan tunggal, ini jaring pengaman
    /// untuk mesh impor/rakitan. Mengembalikan jumlah dibuang.
    pub fn sanitize_degenerates(&mut self) -> usize {
        let before = self.indices.len();
        let has_colors = self.face_colors.len() == before;
        let has_mats = self.face_materials.len() == before;
        let mut idx = Vec::with_capacity(before);
        let mut colors = Vec::with_capacity(if has_colors { before } else { 0 });
        let mut mats = Vec::with_capacity(if has_mats { before } else { 0 });
        for (ti, tri) in self.indices.iter().enumerate() {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= self.positions.len() || b >= self.positions.len() || c >= self.positions.len() {
                continue;
            }
            let n = (self.positions[b] - self.positions[a])
                .cross(self.positions[c] - self.positions[a]);
            if n.length() < 1e-12 { continue; }
            idx.push(*tri);
            if has_colors { colors.push(self.face_colors[ti]); }
            if has_mats { mats.push(self.face_materials[ti]); }
        }
        self.indices = idx;
        if has_colors { self.face_colors = colors; }
        if has_mats { self.face_materials = mats; }
        before - self.indices.len()
    }

    /// Audit kontrak geometry (P0 kolaborasi Gemini+Claude+ChatGPT):
    /// satu definisi "mesh valid" untuk modeling/glTF/OBJ/raster/PT,
    /// bukan tiap jalur menebak sendiri. Error = melanggar kontrak
    /// (panjang atribut, indeks, non-finite); warning = kualitas
    /// (degenerate, tepi terbuka/nonmanifold, duplikat posisi).
    /// Deterministik, O(vertex + segitiga).
    pub fn audit(&self) -> MeshAudit {
        let mut a = MeshAudit {
            vertices: self.positions.len(),
            triangles: self.indices.len(),
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::ZERO,
            ..Default::default()
        };
        if !self.face_colors.is_empty() && self.face_colors.len() != self.indices.len() {
            a.errors.push(format!("face_colors {} != triangles {}", self.face_colors.len(), self.indices.len()));
        }
        if !self.uvs.is_empty() && self.uvs.len() != self.positions.len() {
            a.errors.push(format!("uvs {} != vertices {}", self.uvs.len(), self.positions.len()));
        }
        if !self.normals.is_empty() && self.normals.len() != self.positions.len() {
            a.errors.push(format!("normals {} != vertices {}", self.normals.len(), self.positions.len()));
        }
        if !self.vertex_ao.is_empty() && self.vertex_ao.len() != self.positions.len() {
            a.errors.push(format!("vertex_ao {} != vertices {}", self.vertex_ao.len(), self.positions.len()));
        }
        if self.vertex_ao.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
            a.errors.push("vertex_ao di luar 0..=1 / non-finite".to_string());
        }
        if !self.face_materials.is_empty() && self.face_materials.len() != self.indices.len() {
            a.errors.push(format!("face_materials {} != triangles {}", self.face_materials.len(), self.indices.len()));
        }
        let key = |p: Vec3| {
            let b = |v: f32| if v == 0.0 { 0 } else { v.to_bits() };
            (b(p.x), b(p.y), b(p.z))
        };
        let mut seen: std::collections::HashMap<(u32, u32, u32), usize> = Default::default();
        let (mut lo, mut hi) = (Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
                                Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY));
        for p in &self.positions {
            if !p.is_finite() { a.non_finite_positions += 1; continue; }
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
            let n = seen.entry(key(*p)).or_insert(0);
            *n += 1;
            if *n > 1 { a.duplicate_position_vertices += 1; }
        }
        if self.positions.iter().any(|p| p.is_finite()) {
            a.bounds_min = lo;
            a.bounds_max = hi;
        }
        a.non_finite_uvs = self.uvs.iter().filter(|uv| !uv[0].is_finite() || !uv[1].is_finite()).count();
        a.zero_normals = self.normals.iter().filter(|n| n.length() <= 1e-9).count();
        a.non_unit_normals = self.normals.iter()
            .filter(|n| { let l = n.length(); l > 1e-9 && (l - 1.0).abs() > 1e-3 }).count();
        let mut edges: std::collections::HashMap<(u32, u32), u32> = Default::default();
        for tri in &self.indices {
            if tri.iter().any(|&i| i as usize >= self.positions.len()) {
                a.out_of_range_triangles += 1;
                continue;
            }
            let (p, q, r) = (self.positions[tri[0] as usize],
                             self.positions[tri[1] as usize],
                             self.positions[tri[2] as usize]);
            let cross = (q - p).cross(r - p);
            let area2 = cross.length();
            if area2 <= 1e-12 || tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                a.degenerate_triangles += 1;
            }
            a.surface_area += area2 as f64 * 0.5;
            a.signed_volume += p.dot(q.cross(r)) as f64 / 6.0;
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((u.min(v), u.max(v))).or_insert(0) += 1;
            }
        }
        a.open_edges = edges.values().filter(|&&n| n == 1).count();
        a.nonmanifold_edges = edges.values().filter(|&&n| n > 2).count();
        if a.non_finite_positions > 0 {
            a.errors.push(format!("{} posisi non-finite", a.non_finite_positions));
        }
        if a.non_finite_uvs > 0 {
            a.errors.push(format!("{} uv non-finite", a.non_finite_uvs));
        }
        if a.out_of_range_triangles > 0 {
            a.errors.push(format!("{} segitiga indeks di luar jangkauan", a.out_of_range_triangles));
        }
        if a.degenerate_triangles > 0 {
            a.warnings.push(format!("{} segitiga degenerate", a.degenerate_triangles));
        }
        if a.open_edges > 0 {
            a.warnings.push(format!("{} tepi terbuka (bukan watertight)", a.open_edges));
        }
        if a.nonmanifold_edges > 0 {
            a.warnings.push(format!("{} tepi nonmanifold", a.nonmanifold_edges));
        }
        if a.zero_normals > 0 {
            a.warnings.push(format!("{} normal nol", a.zero_normals));
        }
        a
    }

    /// Gerbang kontrak: Ok(audit) bila tanpa error. Warning tidak
    /// menggagalkan (mesh terbuka sah untuk jalan/decal/kain).
    pub fn validate_contract(&self) -> Result<MeshAudit, MeshAudit> {
        let a = self.audit();
        if a.is_valid() { Ok(a) } else { Err(a) }
    }

    /// Muat mesh Wavefront OBJ dari teks: `v`, `vt`, `vn`, `f`
    /// (termasuk indeks negatif dan poligon >3 sudut via fan).
    /// `o`/`g`/`s`/`usemtl`/`mtllib` diabaikan; semua muka berwarna
    /// `color` (tekstur gambar dipasang lewat `StyledObject3D`).
    /// Sudut diekspansi per muka agar UV/normal per sudut selaras.
    pub fn from_obj_str(text: &str, color: Color) -> Result<Mesh3D, String> {
        let mut verts: Vec<Vec3> = Vec::new();
        let mut tex: Vec<[f32; 2]> = Vec::new();
        let mut norms: Vec<Vec3> = Vec::new();
        let mut positions: Vec<Vec3> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut normals: Vec<Vec3> = Vec::new();
        let mut indices: Vec<[u32; 3]> = Vec::new();
        let mut face_colors: Vec<Color> = Vec::new();
        let resolve = |idx: i64, len: usize, line: usize| -> Result<usize, String> {
            let i = if idx > 0 {
                idx - 1
            } else if idx < 0 {
                len as i64 + idx
            } else {
                return Err(format!("OBJ baris {line}: indeks 0 tidak valid"));
            };
            if i < 0 || i as usize >= len {
                return Err(format!("OBJ baris {line}: indeks {idx} di luar jangkauan ({len})"));
            }
            Ok(i as usize)
        };
        for (ln, raw) in text.lines().enumerate() {
            let line = ln + 1;
            let mut parts = raw.split_whitespace();
            let Some(tag) = parts.next() else { continue };
            let args: Vec<&str> = parts.collect();
            let num = |i: usize| -> Result<f32, String> {
                args.get(i)
                    .ok_or_else(|| format!("OBJ baris {line}: argumen kurang"))?
                    .parse::<f32>()
                    .map_err(|_| format!("OBJ baris {line}: bukan angka: {}", args[i]))
            };
            match tag {
                "v" => verts.push(Vec3::new(num(0)?, num(1)?, num(2)?)),
                "vt" => tex.push([num(0)?, num(1)?]),
                "vn" => norms.push(Vec3::new(num(0)?, num(1)?, num(2)?).normalize()),
                "f" => {
                    if args.len() < 3 {
                        return Err(format!("OBJ baris {line}: muka < 3 sudut"));
                    }
                    let mut corners: Vec<u32> = Vec::with_capacity(args.len());
                    for arg in &args {
                        let mut it = arg.split('/');
                        let vi: i64 = it.next().unwrap_or("").parse()
                            .map_err(|_| format!("OBJ baris {line}: sudut tidak valid: {arg}"))?;
                        let ti = it.next().filter(|t| !t.is_empty())
                            .map(|t| t.parse::<i64>().map_err(|_| format!("OBJ baris {line}: vt tidak valid: {arg}")))
                            .transpose()?;
                        let ni = it.next().filter(|t| !t.is_empty())
                            .map(|t| t.parse::<i64>().map_err(|_| format!("OBJ baris {line}: vn tidak valid: {arg}")))
                            .transpose()?;
                        positions.push(verts[resolve(vi, verts.len(), line)?]);
                        uvs.push(match ti {
                            Some(t) => tex[resolve(t, tex.len(), line)?],
                            None => [0.0, 0.0],
                        });
                        normals.push(match ni {
                            Some(n) => norms[resolve(n, norms.len(), line)?],
                            None => Vec3::ZERO,
                        });
                        corners.push((positions.len() - 1) as u32);
                    }
                    for k in 1..corners.len() - 1 {
                        indices.push([corners[0], corners[k], corners[k + 1]]);
                        face_colors.push(color);
                    }
                }
                _ => {} // o, g, s, usemtl, mtllib, #, dll.
            }
        }
        if indices.is_empty() {
            return Err("OBJ: tidak ada muka (f)".to_string());
        }
        let has_uv = uvs.iter().any(|uv| uv[0] != 0.0 || uv[1] != 0.0);
        let has_n = normals.iter().any(|n| *n != Vec3::ZERO);
        Ok(Mesh3D {
            positions,
            indices,
            face_colors,
            uvs: if has_uv { uvs } else { Vec::new() },
            normals: if has_n { normals } else { Vec::new() },
            vertex_ao: Vec::new(), face_materials: Vec::new(),
        })
    }

    pub fn from_obj_file(path: &std::path::Path, color: Color) -> Result<Mesh3D, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("OBJ {}: {e}", path.display()))?;
        Self::from_obj_str(&text, color)
    }

    /// Balok berpusat di origin. Urutan warna muka:
    /// `[+Z depan, −Z belakang, +X kanan, −X kiri, +Y atas, −Y bawah]`.
    pub fn cuboid(w: f32, h: f32, d: f32, face_colors: [Color; 6]) -> Self {
        let (x, y, z) = (w / 2.0, h / 2.0, d / 2.0);
        // Quad per muka, CCW dilihat dari luar.
        let quads: [[Vec3; 4]; 6] = [
            // +Z
            [Vec3::new(-x, -y, z), Vec3::new(x, -y, z), Vec3::new(x, y, z), Vec3::new(-x, y, z)],
            // −Z
            [Vec3::new(x, -y, -z), Vec3::new(-x, -y, -z), Vec3::new(-x, y, -z), Vec3::new(x, y, -z)],
            // +X
            [Vec3::new(x, -y, z), Vec3::new(x, -y, -z), Vec3::new(x, y, -z), Vec3::new(x, y, z)],
            // −X
            [Vec3::new(-x, -y, -z), Vec3::new(-x, -y, z), Vec3::new(-x, y, z), Vec3::new(-x, y, -z)],
            // +Y
            [Vec3::new(-x, y, z), Vec3::new(x, y, z), Vec3::new(x, y, -z), Vec3::new(-x, y, -z)],
            // −Y
            [Vec3::new(-x, -y, -z), Vec3::new(x, -y, -z), Vec3::new(x, -y, z), Vec3::new(-x, -y, z)],
        ];
        let mut positions = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(12);
        let mut colors = Vec::with_capacity(12);
        for (i, quad) in quads.iter().enumerate() {
            let base = positions.len() as u32;
            positions.extend_from_slice(quad);
            indices.push([base, base + 1, base + 2]);
            indices.push([base, base + 2, base + 3]);
            colors.push(face_colors[i]);
            colors.push(face_colors[i]);
        }
        let uvs: Vec<[f32; 2]> = (0..6)
            .flat_map(|_| [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            .collect();
        Self { positions, indices, face_colors: colors, uvs, normals: Vec::new(), vertex_ao: Vec::new(), face_materials: Vec::new() }
    }

    pub fn cube(size: f32, face_colors: [Color; 6]) -> Self {
        Self::cuboid(size, size, size, face_colors)
    }

    /// Kubus satu warna semua muka (shading yang membedakan muka).
    pub fn cube_solid(size: f32, color: Color) -> Self {
        Self::cube(size, [color; 6])
    }

    /// Bidang XZ `w × d` menghadap +Y (lantai/jalan), berpusat di origin.
    pub fn plane_rect(w: f32, d: f32, color: Color) -> Self {
        let (x, z) = (w / 2.0, d / 2.0);
        Self {
            positions: vec![
                Vec3::new(-x, 0.0, z),
                Vec3::new(x, 0.0, z),
                Vec3::new(x, 0.0, -z),
                Vec3::new(-x, 0.0, -z),
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            face_colors: vec![color, color],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            normals: vec![Vec3::Y; 4],
            vertex_ao: Vec::new(), face_materials: Vec::new(),
        }
    }

    pub fn plane(size: f32, color: Color) -> Self {
        Self::plane_rect(size, size, color)
    }

    /// Silinder sumbu Y berpusat di origin (batang pohon, tiang, roda
    /// diputar 90°). `segments` minimal 3; shading flat per segmen.
    pub fn cylinder(radius: f32, height: f32, segments: u32, color: Color) -> Self {
        let seg = segments.max(3);
        let (hy, r) = (height / 2.0, radius);
        let mut positions = Vec::with_capacity((seg * 2 + 2) as usize);
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            positions.push(Vec3::new(r * a.sin(), -hy, r * a.cos())); // bawah
        }
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            positions.push(Vec3::new(r * a.sin(), hy, r * a.cos())); // atas
        }
        let center_b = positions.len() as u32;
        positions.push(Vec3::new(0.0, -hy, 0.0));
        let center_t = positions.len() as u32;
        positions.push(Vec3::new(0.0, hy, 0.0));
        let mut indices = Vec::with_capacity((seg * 4) as usize);
        let mut colors = Vec::with_capacity((seg * 4) as usize);
        for i in 0..seg {
            let j = (i + 1) % seg;
            let (b0, b1) = (i, j);
            let (t0, t1) = (seg + i, seg + j);
            indices.push([b0, b1, t1]); // sisi
            indices.push([b0, t1, t0]);
            indices.push([center_t, t0, t1]); // tutup atas (+Y)
            indices.push([center_b, b1, b0]); // tutup bawah (−Y)
            colors.extend_from_slice(&[color; 4]);
        }
        let mut uvs = Vec::with_capacity(positions.len());
        let mut normals = Vec::with_capacity(positions.len());
        for ring in 0..2 {
            for i in 0..seg {
                let a = i as f32 / seg as f32 * std::f32::consts::TAU;
                uvs.push([i as f32 / seg as f32, ring as f32]);
                normals.push(Vec3::new(a.sin(), 0.0, a.cos()));
            }
        }
        uvs.push([0.5, 0.5]); normals.push(Vec3::new(0.0, -1.0, 0.0));
        uvs.push([0.5, 0.5]); normals.push(Vec3::Y);
        Self { positions, indices, face_colors: colors, uvs, normals, vertex_ao: Vec::new(), face_materials: Vec::new() }
    }

    /// Bola UV berpusat di origin (kepala membulat, lampu, planet).
    /// Shading flat per segmen; 24×16 cukup halus untuk ukuran Shorts.
    pub fn sphere(radius: f32, width_seg: u32, height_seg: u32, color: Color) -> Self {
        let (ws, hs) = (width_seg.max(4), height_seg.max(3));
        // Pole = satu vertex + fan (dulu cincin ws+1 vertex berimpit
        // di tiap pole -> segitiga degenerate + normal pole acak).
        // Seam UV tetap diduplikasi per cincin agar tekstur tidak
        // meregang melintasi u=1->0.
        let mut positions = vec![Vec3::new(0.0, radius, 0.0)];
        let mut uvs = vec![[0.5, 1.0]];
        let mut normals = vec![Vec3::Y];
        for j in 1..hs {
            let phi = j as f32 / hs as f32 * std::f32::consts::PI;
            for i in 0..=ws {
                let theta = i as f32 / ws as f32 * std::f32::consts::TAU;
                let p = Vec3::new(
                    radius * phi.sin() * theta.sin(),
                    radius * phi.cos(),
                    radius * phi.sin() * theta.cos(),
                );
                positions.push(p);
                uvs.push([i as f32 / ws as f32, 1.0 - j as f32 / hs as f32]);
                normals.push(p.normalize());
            }
        }
        let bottom = positions.len() as u32;
        positions.push(Vec3::new(0.0, -radius, 0.0));
        uvs.push([0.5, 0.0]);
        normals.push(Vec3::new(0.0, -1.0, 0.0));
        let stride = ws + 1;
        let ring = |j: u32| 1 + (j - 1) * stride; // j=1..hs-1
        let mut indices = Vec::new();
        for i in 0..ws {
            indices.push([0, ring(1) + i, ring(1) + i + 1]); // fan atas
        }
        for j in 1..hs - 1 {
            for i in 0..ws {
                let a = ring(j) + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.push([a, c, b]);
                indices.push([b, c, d]);
            }
        }
        let last = ring(hs - 1);
        for i in 0..ws {
            indices.push([last + i, bottom, last + i + 1]); // fan bawah
        }
        let colors = vec![color; indices.len()];
        Self { positions, indices, face_colors: colors, uvs, normals, vertex_ao: Vec::new(), face_materials: Vec::new() }
    }

    /// Kerucut sumbu Y: alas lingkaran di −h/2, puncak di +h/2
    /// (atap, pohon pinus, topi).
    pub fn cone(radius: f32, height: f32, segments: u32, color: Color) -> Self {
        let seg = segments.max(3);
        let hy = height / 2.0;
        let mut positions = Vec::new();
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            positions.push(Vec3::new(radius * a.sin(), -hy, radius * a.cos()));
        }
        let apex = positions.len() as u32;
        positions.push(Vec3::new(0.0, hy, 0.0));
        let center = positions.len() as u32;
        positions.push(Vec3::new(0.0, -hy, 0.0));
        let mut indices = Vec::new();
        let mut colors = Vec::new();
        for i in 0..seg {
            let j = (i + 1) % seg;
            indices.push([i, j, apex]);
            indices.push([center, j, i]);
            colors.extend_from_slice(&[color; 2]);
        }
        let mut uvs = Vec::with_capacity(positions.len());
        let mut normals = Vec::with_capacity(positions.len());
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            uvs.push([i as f32 / seg as f32, 0.0]);
            normals.push(Vec3::new(a.sin(), radius / height.max(1e-4), a.cos()).normalize());
        }
        uvs.push([0.5, 1.0]); normals.push(Vec3::Y);
        uvs.push([0.5, 0.5]); normals.push(Vec3::new(0.0, -1.0, 0.0));
        Self { positions, indices, face_colors: colors, uvs, normals, vertex_ao: Vec::new(), face_materials: Vec::new() }
    }

    /// Quad XY `w × h` menghadap +Z (jendela, papan, decal wajah datar).
    pub fn quad(w: f32, h: f32, color: Color) -> Self {
        let (x, y) = (w / 2.0, h / 2.0);
        Self {
            positions: vec![
                Vec3::new(-x, -y, 0.0),
                Vec3::new(x, -y, 0.0),
                Vec3::new(x, y, 0.0),
                Vec3::new(-x, y, 0.0),
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            face_colors: vec![color, color],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            normals: vec![Vec3::new(0.0, 0.0, 1.0); 4],
            vertex_ao: Vec::new(), face_materials: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Transform3D {
    pub position: Vec3,
    /// Euler derajat: x=pitch, y=yaw, z=roll (lihat `Mat4::from_trs`).
    pub rotation_deg: Vec3,
    pub scale: Vec3,
}

impl Transform3D {
    pub fn identity() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: Vec3::new(1.0, 1.0, 1.0),
        }
    }
    pub fn at(x: f32, y: f32, z: f32) -> Self {
        Self { position: Vec3::new(x, y, z), ..Self::identity() }
    }
    pub fn moved(mut self, x: f32, y: f32, z: f32) -> Self {
        self.position = Vec3::new(x, y, z);
        self
    }
    pub fn rotated(mut self, x_deg: f32, y_deg: f32, z_deg: f32) -> Self {
        self.rotation_deg = Vec3::new(x_deg, y_deg, z_deg);
        self
    }
    pub fn scaled(mut self, x: f32, y: f32, z: f32) -> Self {
        self.scale = Vec3::new(x, y, z);
        self
    }
    pub fn scaled_uniform(mut self, s: f32) -> Self {
        self.scale = Vec3::new(s, s, s);
        self
    }
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_trs(self.position, self.rotation_deg, self.scale)
    }
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::identity()
    }
}

/// Objek yang digambar: meminjam mesh (nol clone mesh per frame).
#[derive(Clone, Copy, Debug)]
pub struct Object3D<'a> {
    pub mesh: &'a Mesh3D,
    pub transform: Transform3D,
    pub tint: Color,
    /// 0 = shading penuh, 1 = warna dasar tanpa shading (jendela menyala,
    /// lampu, decal). Di antaranya campuran keduanya.
    pub emissive: f32,
}

impl<'a> Object3D<'a> {
    pub fn new(mesh: &'a Mesh3D, transform: Transform3D) -> Self {
        Self { mesh, transform, tint: rgb(255, 255, 255), emissive: 0.0 }
    }
    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }
    pub fn with_emissive(mut self, emissive: f32) -> Self {
        self.emissive = emissive.clamp(0.0, 1.0);
        self
    }
}

// ---------- Material, tekstur prosedural, kualitas render (v0.5) ----------
//
// API lama (`Object3D`, `Scene3D`, `render_scene3d_pixmap`) tidak berubah
// bentuknya agar scene/episode lama tetap kompilasi. Kemampuan baru masuk
// lewat `StyledObject3D` + `Quality3D` + `render_scene3d_styled`.

/// Tekstur prosedural tanpa aset/UV: pola dari koordinat dunia (triplanar
/// sumbu dominan normal) sehingga balok/jalan/dinding langsung bertekstur.
/// `SoftDisc` khusus billboard uap/glow: alpha radial dari koordinat lokal
/// quad −0,5..0,5 (pakai `Mesh3D::quad(1.0, 1.0, ..)` + skala transform).
/// `GroundChecker`: checker tanah kontras rendah (sel gelap 0,92 =
/// beda luminansi 8%) yang memudar ke warna dasar mengikuti fog/jarak
/// horizon, agar tanah tidak mendominasi frame (kritik Gemini
/// putaran polesan visual v0.9, fungsi `subtle_ground_factor`).
/// `ContactShadow`: decal elips di tanah, alpha radial falloff
/// kuadratik dari koordinat lokal `plane_rect(2, 2)` −1..1, tepi
/// nol mulus tanpa pinggiran cakram tajam (fungsi Gemini
/// `soft_contact_shadow_alpha`); pakai warna muka gelap ber-alpha
/// + `Material3D::contact_shadow(kekuatan)`, skala transform =
/// jari-jari elips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texture3D {
    None,
    Checker,
    Brick,
    Stripes,
    Noise,
    SoftDisc,
    GroundChecker,
    ContactShadow,
}

#[derive(Clone, Copy, Debug)]
pub struct Material3D {
    /// Kekuatan highlight specular Blinn-Phong 0..1 (0 = matte lama).
    pub specular: f32,
    pub shininess: f32,
    pub texture: Texture3D,
    /// Skala pola tekstur (sel per satuan dunia; SoftDisc mengabaikan).
    pub texture_scale: f32,
    /// Kekuatan pola 0..1 (1 = kontras penuh).
    pub texture_strength: f32,
    /// Smooth shading per-vertex (butuh `Mesh3D.normals`); tanpa
    /// normal vertex jatuh ke flat. Bola/kerucut/silinder + OBJ `vn`
    /// langsung halus; biaya per piksel hanya untuk objek smooth.
    pub smooth: bool,
}

impl Default for Material3D {
    fn default() -> Self {
        Self { specular: 0.0, shininess: 24.0, texture: Texture3D::None, texture_scale: 1.0, texture_strength: 1.0, smooth: false }
    }
}

impl Material3D {
    pub fn textured(texture: Texture3D, scale: f32) -> Self {
        Self { texture, texture_scale: scale, ..Default::default() }
    }
    pub fn smooth(mut self) -> Self {
        self.smooth = true;
        self
    }
    /// Tanah checker halus: kontras 8% + fade fog (Gemini).
    pub fn ground_checker(scale: f32) -> Self {
        Self::textured(Texture3D::GroundChecker, scale)
    }
    /// Decal contact shadow lembut; `strength` 0..1 mengalikan
    /// alpha falloff kuadratik (di atas alpha warna muka).
    pub fn contact_shadow(strength: f32) -> Self {
        Self { texture_strength: strength.clamp(0.0, 1.0), ..Self::textured(Texture3D::ContactShadow, 1.0) }
    }
    pub fn glossy(specular: f32, shininess: f32) -> Self {
        Self { specular: specular.clamp(0.0, 1.0), shininess: shininess.max(1.0), ..Default::default() }
    }
}

/// Material PBR-ish (v0.7): roughness/metalness dengan specular
/// GGX + Fresnel Schlick + refleksi lingkungan hemisferik aproksimasi.
/// Dipasang lewat `StyledObject3D::with_pbr`; tanpa PBR jalur shading
/// lama (Blinn-Phong `Material3D.specular`) tidak berubah sama sekali.
/// Logam: diffuse ditekan, warna dasar jadi warna pantulan (F0).
/// Dielektrik: F0 0,04, highlight putih sempit sesuai roughness.
#[derive(Clone, Copy, Debug)]
pub struct Pbr3D {
    /// 0 = cermin tajam, 1 = kasar menyebar (batu, kain).
    pub roughness: f32,
    /// 0 = dielektrik (plastik, batu, kulit), 1 = logam penuh.
    pub metalness: f32,
}

impl Pbr3D {
    pub fn new(roughness: f32, metalness: f32) -> Self {
        Self { roughness: roughness.clamp(0.02, 1.0), metalness: metalness.clamp(0.0, 1.0) }
    }
    pub fn metal(roughness: f32) -> Self { Self::new(roughness, 1.0) }
    pub fn dielectric(roughness: f32) -> Self { Self::new(roughness, 0.0) }
    /// Batu/aspal kasar.
    pub fn rock() -> Self { Self::new(0.95, 0.0) }
    /// Baja perisai/pedang terawat.
    pub fn steel() -> Self { Self::new(0.32, 1.0) }
    /// Emas/kuningan ornamen gerbang.
    pub fn gold() -> Self { Self::new(0.24, 1.0) }
    /// Kulit/kain karakter.
    pub fn cloth() -> Self { Self::new(0.85, 0.0) }
}

/// Tekstur gambar dengan mip chain (box filter) untuk sampling
/// anti-moire pada permukaan miring/jauh (jalan, dinding, papan).
/// Bangun sekali, pakai antar-frame lewat `with_texture`.
#[derive(Clone, Debug)]
pub struct TextureImage {
    levels: Vec<Pixmap>,
    has_alpha: bool,
}

impl TextureImage {
    pub fn new(base: Pixmap) -> Self {
        let mut levels = vec![base];
        loop {
            let prev = levels.last().unwrap();
            let (w, h) = (prev.width(), prev.height());
            if w <= 1 && h <= 1 {
                break;
            }
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let mut next = Pixmap::new(nw, nh).expect("mip pixmap");
            let src = prev.data();
            for y in 0..nh {
                for x in 0..nw {
                    let mut acc = [0u32; 4];
                    let mut n = 0u32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let (sx, sy) = ((x * 2 + dx).min(w - 1), (y * 2 + dy).min(h - 1));
                            let o = ((sy * w + sx) * 4) as usize;
                            for ch in 0..4 {
                                acc[ch] += src[o + ch] as u32;
                            }
                            n += 1;
                        }
                    }
                    let o = ((y * nw + x) * 4) as usize;
                    for ch in 0..4 {
                        next.data_mut()[o + ch] = (acc[ch] / n) as u8;
                    }
                }
            }
            levels.push(next);
        }
        let has_alpha = levels[0].data().chunks_exact(4).any(|px| px[3] < 255);
        Self { levels, has_alpha }
    }

    /// Ada piksel alpha < 255 (decal teks/logo transparan): renderer
    /// memperlakukan objeknya sebagai transparan (urutan belakang-
    /// ke-depan, blend per piksel, tidak melempar bayangan kotak).
    pub fn has_alpha(&self) -> bool { self.has_alpha }

    /// Muat PNG/JPEG dari file jadi tekstur ber-mip (premultiplied).
    pub fn load(path: &std::path::Path) -> Result<TextureImage, String> {
        let img = image::open(path).map_err(|e| format!("tekstur {}: {e}", path.display()))?;
        let rgba = img.to_rgba8();
        let (w, h) = (rgba.width(), rgba.height());
        let mut pm = Pixmap::new(w, h).ok_or("tekstur: ukuran tidak valid")?;
        for (dst, src) in pm.data_mut().chunks_exact_mut(4).zip(rgba.pixels()) {
            let a = src[3] as u32;
            dst[0] = (src[0] as u32 * a / 255) as u8;
            dst[1] = (src[1] as u32 * a / 255) as u8;
            dst[2] = (src[2] as u32 * a / 255) as u8;
            dst[3] = src[3];
        }
        Ok(Self::new(pm))
    }

    /// Mip chain lengkap untuk backend GPU (v0.8).
    pub(crate) fn levels(&self) -> &[Pixmap] { &self.levels }
    pub fn width(&self) -> u32 { self.levels[0].width() }
    pub fn height(&self) -> u32 { self.levels[0].height() }
    pub fn mip_levels(&self) -> usize { self.levels.len() }
}

/// Objek + material. `billboard=true`: quad selalu menghadap kamera
/// (uap, asap, glow lampu, partikel) — rotasi transform diabaikan,
/// skala x/y = ukuran quad dunia.
#[derive(Clone, Copy, Debug)]
pub struct StyledObject3D<'a> {
    pub object: Object3D<'a>,
    pub material: Material3D,
    pub billboard: bool,
    /// Tekstur gambar (PNG/JPEG dimuat sebagai Pixmap) disampel
    /// bilinear dari `Mesh3D.uvs`, wrap repeat. Warna muka putih +
    /// tint netral = tekstur apa adanya ter-shading. Menggantikan
    /// pola prosedural bila terpasang.
    pub texture_image: Option<&'a Pixmap>,
    /// Seperti `texture_image` tetapi ber-mip (anti-moire); menang
    /// bila keduanya terpasang.
    pub texture: Option<&'a TextureImage>,
    /// PBR roughness/metalness (v0.7); None = shading lama persis.
    pub pbr: Option<Pbr3D>,
}

impl<'a> StyledObject3D<'a> {
    pub fn new(object: Object3D<'a>) -> Self {
        Self { object, material: Material3D::default(), billboard: false, texture_image: None, texture: None, pbr: None }
    }
    pub fn with_pbr(mut self, pbr: Pbr3D) -> Self {
        self.pbr = Some(pbr);
        self
    }
    pub fn with_material(mut self, material: Material3D) -> Self {
        self.material = material;
        self
    }
    pub fn with_texture_image(mut self, image: &'a Pixmap) -> Self {
        self.texture_image = Some(image);
        self
    }
    pub fn with_texture(mut self, texture: &'a TextureImage) -> Self {
        self.texture = Some(texture);
        self
    }
    pub fn billboard(mut self) -> Self {
        self.billboard = true;
        self
    }
}

impl<'a> From<Object3D<'a>> for StyledObject3D<'a> {
    fn from(object: Object3D<'a>) -> Self {
        Self::new(object)
    }
}

/// Bayangan directional shadow-map (pengganti blob): depth dari arah
/// cahaya, PCF 3×3. `extent` = setengah lebar area bayangan dunia di
/// sekitar target kamera; di luar area tidak ada bayangan.
#[derive(Clone, Copy, Debug)]
pub struct Shadow3D {
    pub size: u32,
    pub extent: f32,
    pub strength: f32,
    pub bias: f32,
}

impl Default for Shadow3D {
    fn default() -> Self {
        Self { size: 1024, extent: 30.0, strength: 0.55, bias: 0.18 }
    }
}

impl Shadow3D {
    /// Ukuran satu texel shadow-map dalam satuan dunia.
    pub fn texel_world(&self) -> f32 {
        2.0 * self.extent.max(0.01) / self.size.clamp(128, 2048) as f32
    }
    /// Offset sepanjang normal sebelum sampling (anti-acne).
    /// Dulu tetap 0,06 di CPU+GPU: di extent kecil (Kamja 1,3)
    /// itu ~24 texel -> bayangan lepas (peter-panning), di extent
    /// besar kurang dari 1 texel -> acne. Sekarang 1,5 texel.
    pub fn normal_offset(&self) -> f32 {
        (self.texel_world() * 1.5).clamp(0.004, 0.08)
    }
    /// Bias membesar di muka grazing (ndotl kecil) tempat acne
    /// muncul; muka menghadap cahaya bias dasar saja agar kontak
    /// bayangan tetap rapat. CPU dan GPU memakai rumus sama.
    pub fn slope_bias_scale(ndotl: f32) -> f32 {
        1.0 + 3.0 * (1.0 - ndotl.clamp(0.0, 1.0))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PointLight3D {
    pub position: Vec3,
    pub color: Color,
    pub radius: f32,
    pub intensity: f32,
}

/// Pass diagnostik ala studio 3D: nilai bentuk terpisah dari permukaan.
/// Final = material penuh; Clay = plester matte satu warna (tekstur,
/// specular, emissive, lampu titik dimatikan, cahaya utama + bayangan
/// tetap); Wire = clay gelap + tepi segitiga yang terlihat (hidden-line
/// aproksimasi via depth buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RenderPass3D {
    #[default]
    Final,
    Clay,
    Wire,
}

/// Rim/back light: mengangkat siluet subjek dari latar (pemisahan nilai).
/// `direction` = arah datang cahaya rim di ruang dunia.
#[derive(Clone, Copy, Debug)]
pub struct RimLight3D {
    pub direction: Vec3,
    pub color: Color,
    pub strength: f32,
    /// Eksponen fresnel; makin besar makin tipis tepinya.
    pub power: f32,
}

/// Environment IBL gradient (M1 roadmap Gemini): langit/horizon/
/// tanah + glow matahari. Memberi logam/PBR sesuatu untuk
/// dipantulkan (kritik glTF void) dan ambient berwarna arah.
#[derive(Clone, Copy, Debug)]
pub struct Environment3D {
    pub sky: Color,
    pub horizon: Color,
    pub ground: Color,
    pub sun_direction: Vec3,
    pub sun_color: Color,
    pub intensity: f32,
}
impl Environment3D {
    pub fn jakarta_neon() -> Self {
        Self { sky: rgb(18, 24, 58), horizon: rgb(92, 52, 96), ground: rgb(16, 18, 28),
               sun_direction: Vec3::new(0.4, 0.55, 0.6), sun_color: rgb(255, 190, 130), intensity: 1.0 }
    }
    pub fn studio() -> Self {
        Self { sky: rgb(190, 215, 240), horizon: rgb(235, 225, 205), ground: rgb(70, 64, 58),
               sun_direction: Vec3::new(0.5, 0.8, 0.6), sun_color: rgb(255, 240, 220), intensity: 1.0 }
    }
    /// Sampel environment arah `dir` (RGB linear-ish 0..1).
    pub fn sample(&self, dir: Vec3) -> (f32, f32, f32) {
        let d = dir.normalize();
        let t = d.y.clamp(-1.0, 1.0);
        let (a, b, k) = if t >= 0.0 { (self.horizon, self.sky, t.powf(0.6)) }
                        else { (self.horizon, self.ground, (-t).powf(0.6)) };
        let sun = d.dot(self.sun_direction.normalize()).max(0.0).powf(24.0);
        let i = self.intensity.max(0.0);
        ((a.red() + (b.red() - a.red()) * k + self.sun_color.red() * sun * 0.8) * i,
         (a.green() + (b.green() - a.green()) * k + self.sun_color.green() * sun * 0.8) * i,
         (a.blue() + (b.blue() - a.blue()) * k + self.sun_color.blue() * sun * 0.8) * i)
    }
}

#[derive(Clone, Debug)]
pub struct Quality3D {
    /// Thread raster per band baris. 1 = jalur lama. Naikkan untuk
    /// still/preview satu frame; render video yang sudah paralel per
    /// frame sebaiknya tetap 1 agar tidak oversubscribe.
    pub threads: usize,
    /// FXAA-lite post-pass: jauh lebih murah dari ssaa2, tepi jauh lebih
    /// halus dari ssaa1 mentah.
    pub fxaa: bool,
    pub shadows: Option<Shadow3D>,
    /// Ambient hemisferik (langit, tanah) menggantikan ambient skalar.
    pub hemisphere: Option<(Color, Color)>,
    /// Lampu titik per-muka (lampu jalan, jendela, api): diffuse dengan
    /// atenuasi jarak, tanpa shadow.
    pub point_lights: Vec<PointLight3D>,
    pub pass: RenderPass3D,
    pub rim_light: Option<RimLight3D>,
    /// Environment IBL gradient; None = jalur lama persis.
    pub environment: Option<Environment3D>,
}

impl Default for Quality3D {
    fn default() -> Self {
        Self { threads: 1, fxaa: false, shadows: None, hemisphere: None, point_lights: Vec::new(), pass: RenderPass3D::Final, rim_light: None, environment: None }
    }
}

impl Quality3D {
    /// Preview iterasi cepat: paralel + FXAA, tanpa shadow-map.
    pub fn preview() -> Self {
        Self { threads: 4, fxaa: true, ..Default::default() }
    }
    pub fn with_pass(mut self, pass: RenderPass3D) -> Self { self.pass = pass; self }
    pub fn with_rim(mut self, rim: RimLight3D) -> Self { self.rim_light = Some(rim); self }
    pub fn with_environment(mut self, env: Environment3D) -> Self { self.environment = Some(env); self }
    /// Final episode: FXAA + shadow-map + hemisferik.
    pub fn final_quality() -> Self {
        Self {
            threads: 1,
            fxaa: true,
            shadows: Some(Shadow3D::default()),
            hemisphere: Some((rgb(150, 175, 220), rgb(90, 75, 60))),
            point_lights: Vec::new(),
            pass: RenderPass3D::Final,
            rim_light: None,
            environment: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats3D {
    pub objects: usize,
    pub objects_culled: usize,
    pub triangles_in: usize,
    pub triangles_prepared: usize,
}

// ---------- Rasterizer ----------

fn shade_color(
    base: Color,
    tint: Color,
    light: &Light3D,
    light_dir: Vec3,
    normal: Vec3,
    emissive: f32,
    material: &Material3D,
    view_dir: Vec3,
    hemisphere: Option<(Color, Color)>,
    point_lights: &[PointLight3D],
    world_pos: Vec3,
    rim: Option<RimLight3D>,
    pbr: Option<Pbr3D>,
    environment: Option<Environment3D>,
) -> (f32, f32, f32, f32) {
    let ambient = light.ambient.clamp(0.0, 1.0);
    let diffuse = normal.dot(light_dir).max(0.0);
    let lc = light.color;
    let (br, bg, bb) = (
        base.red() * tint.red(),
        base.green() * tint.green(),
        base.blue() * tint.blue(),
    );
    let e = emissive.clamp(0.0, 1.0);
    // Ambient hemisferik: muka ke atas menerima warna langit, ke bawah tanah.
    let (ar, ag, ab) = match hemisphere {
        Some((sky, ground)) => {
            let t = normal.y * 0.5 + 0.5;
            (
                (ground.red() + (sky.red() - ground.red()) * t) * ambient,
                (ground.green() + (sky.green() - ground.green()) * t) * ambient,
                (ground.blue() + (sky.blue() - ground.blue()) * t) * ambient,
            )
        }
        None => (ambient, ambient, ambient),
    };
    // PBR: logam menekan diffuse (energi pindah ke pantulan berwarna).
    let metal = pbr.map(|p| p.metalness).unwrap_or(0.0);
    let diffuse_scale = 1.0 - metal * 0.85;
    let kd = (1.0 - ambient) * diffuse * diffuse_scale;
    let (ar, ag, ab) = (ar * diffuse_scale, ag * diffuse_scale, ab * diffuse_scale);
    let mut r = br * ((ar + lc.red() * kd) * (1.0 - e) + e);
    let mut g = bg * ((ag + lc.green() * kd) * (1.0 - e) + e);
    let mut b = bb * ((ab + lc.blue() * kd) * (1.0 - e) + e);
    for pl in point_lights {
        let to_light = pl.position - world_pos;
        let dist = to_light.length().max(1e-4);
        let atten = pl.intensity / (1.0 + (dist / pl.radius.max(0.01)).powi(2));
        let diff = normal.dot(to_light * (1.0 / dist)).max(0.0) * atten * (1.0 - e) * diffuse_scale;
        r += br * pl.color.red() * diff;
        g += bg * pl.color.green() * diff;
        b += bb * pl.color.blue() * diff;
    }
    if let Some(rim) = rim {
        let fres = (1.0 - normal.dot(view_dir).abs()).clamp(0.0, 1.0).powf(rim.power.max(0.5));
        let facing = normal.dot(rim.direction.normalize()).max(0.0);
        let k = fres * facing * rim.strength.max(0.0) * (1.0 - e);
        r += rim.color.red() * k;
        g += rim.color.green() * k;
        b += rim.color.blue() * k;
    }
    if let Some(p) = pbr {
        // GGX + Schlick Fresnel + Smith-G aproksimasi, cahaya utama.
        let ndv = normal.dot(view_dir).max(0.0);
        let ndl = diffuse;
        if ndl > 0.0 && ndv > 0.0 {
            let half = (light_dir + view_dir).normalize();
            let ndh = normal.dot(half).max(0.0);
            let vdh = view_dir.dot(half).max(0.0);
            let alpha = (p.roughness * p.roughness).max(0.001);
            let alpha2 = alpha * alpha;
            let denom = ndh * ndh * (alpha2 - 1.0) + 1.0;
            let d_ggx = alpha2 / (std::f32::consts::PI * denom * denom);
            let k = alpha * 0.5;
            let g_smith = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
            let fres5 = (1.0 - vdh).powi(5);
            let f0 = (
                0.04 + (br - 0.04) * metal,
                0.04 + (bg - 0.04) * metal,
                0.04 + (bb - 0.04) * metal,
            );
            let spec = d_ggx * g_smith / (4.0 * ndv * ndl).max(1e-4) * ndl * (1.0 - e);
            // Skala artistik: GGX mentah meledak di roughness kecil;
            // kompres agar highlight terbaca tanpa membakar frame.
            let spec = spec / (1.0 + spec * 0.35);
            r += lc.red() * spec * (f0.0 + (1.0 - f0.0) * fres5);
            g += lc.green() * spec * (f0.1 + (1.0 - f0.1) * fres5);
            b += lc.blue() * spec * (f0.2 + (1.0 - f0.2) * fres5);
        }
        // Refleksi environment IBL gradient (M1) bila ada; fallback
        // hemisferik lama. Kuat di Fresnel + permukaan halus/logam.
        if let Some(env) = environment {
            let ndv2 = normal.dot(view_dir);
            let refl = normal * (2.0 * ndv2) - view_dir;
            let ec = env.sample(refl);
            let fres = 0.04 + 0.96 * (1.0 - ndv2.max(0.0)).powi(5);
            let k = (0.25 + fres) * (1.0 - p.roughness * 0.8) * (0.3 + metal * 0.7) * (1.0 - e);
            r += ec.0 * k * (0.04 + (br - 0.04) * metal).max(0.04) * 3.0;
            g += ec.1 * k * (0.04 + (bg - 0.04) * metal).max(0.04) * 3.0;
            b += ec.2 * k * (0.04 + (bb - 0.04) * metal).max(0.04) * 3.0;
        } else if let Some((sky, ground)) = hemisphere {
            let refl = Vec3::new(
                -view_dir.x + 2.0 * normal.x * normal.dot(view_dir),
                -view_dir.y + 2.0 * normal.y * normal.dot(view_dir),
                -view_dir.z + 2.0 * normal.z * normal.dot(view_dir),
            );
            let t = refl.y * 0.5 + 0.5;
            let env = (
                ground.red() + (sky.red() - ground.red()) * t,
                ground.green() + (sky.green() - ground.green()) * t,
                ground.blue() + (sky.blue() - ground.blue()) * t,
            );
            let fres = 0.04 + 0.96 * (1.0 - normal.dot(view_dir).max(0.0)).powi(5);
            let k = fres * (1.0 - p.roughness * 0.75) * (0.25 + metal * 0.75) * ambient * 1.6 * (1.0 - e);
            r += env.0 * k * (0.04 + (br - 0.04) * metal).max(0.04) * 4.0;
            g += env.1 * k * (0.04 + (bg - 0.04) * metal).max(0.04) * 4.0;
            b += env.2 * k * (0.04 + (bb - 0.04) * metal).max(0.04) * 4.0;
        }
    } else if material.specular > 0.001 && diffuse > 0.0 {
        let half = (light_dir + view_dir).normalize();
        let spec = normal.dot(half).max(0.0).powf(material.shininess) * material.specular * (1.0 - e);
        r += lc.red() * spec;
        g += lc.green() * spec;
        b += lc.blue() * spec;
    }
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), base.alpha() * tint.alpha())
}

/// Faktor fog 0..1 pada jarak pandang tertentu (smoothstep start..end).
fn fog_factor(fog: &Fog3D, view_dist: f32) -> f32 {
    let t = ((view_dist - fog.start) / (fog.end - fog.start).max(1e-4)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Vertex ruang pandang + atribut yang ikut ter-clip/terinterpolasi:
/// fog, posisi dunia (tekstur/shadow), posisi lokal (SoftDisc).
#[derive(Clone, Copy)]
struct ClipVert {
    pos: Vec3,
    fog: f32,
    world: Vec3,
    local: Vec3,
    uv: [f32; 2],
    rgb: (f32, f32, f32),
}

impl ClipVert {
    fn lerp(self, o: ClipVert, t: f32) -> ClipVert {
        ClipVert {
            pos: self.pos.lerp(o.pos, t),
            fog: self.fog + (o.fog - self.fog) * t,
            world: self.world.lerp(o.world, t),
            local: self.local.lerp(o.local, t),
            uv: [self.uv[0] + (o.uv[0] - self.uv[0]) * t, self.uv[1] + (o.uv[1] - self.uv[1]) * t],
            rgb: (
                self.rgb.0 + (o.rgb.0 - self.rgb.0) * t,
                self.rgb.1 + (o.rgb.1 - self.rgb.1) * t,
                self.rgb.2 + (o.rgb.2 - self.rgb.2) * t,
            ),
        }
    }
}

/// Clip poligon terhadap bidang `d(p) >= 0` ke buffer stack (tanpa alokasi).
/// Mengembalikan jumlah vertex hasil (maks 8).
fn clip_plane(poly: &[ClipVert], out: &mut [ClipVert; 8], d: impl Fn(Vec3) -> f32) -> usize {
    if poly.is_empty() {
        return 0;
    }
    let mut n = 0usize;
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = d(prev.pos);
    for &cur in poly {
        let cur_d = d(cur.pos);
        if cur_d >= 0.0 {
            if prev_d < 0.0 && n < 8 {
                out[n] = prev.lerp(cur, prev_d / (prev_d - cur_d));
                n += 1;
            }
            if n < 8 {
                out[n] = cur;
                n += 1;
            }
        } else if prev_d >= 0.0 && n < 8 {
            out[n] = prev.lerp(cur, prev_d / (prev_d - cur_d));
            n += 1;
        }
        prev = cur;
        prev_d = cur_d;
    }
    n
}

/// Segitiga siap raster: semua setup per-segitiga selesai sekali,
/// band thread tinggal mengisi piksel.
struct PreparedTri {
    pts: [(f32, f32, f32); 3],
    rgba: (f32, f32, f32, f32),
    fog: Option<([f32; 3], (f32, f32, f32))>,
    world: [Vec3; 3],
    local: [Vec3; 3],
    normal: Vec3,
    material: Material3D,
    emissive: f32,
    uv: [[f32; 2]; 3],
    /// Indeks ke daftar tekstur gambar render ini; -1 = tidak ada.
    tex_img: i32,
    /// Tekstur ber-alpha (decal): blend per piksel, tanpa bayangan
    /// kotak penuh, tanpa jalur cepat opak.
    tex_alpha: bool,
    /// Warna per sudut untuk smooth shading.
    vert_rgb: [(f32, f32, f32); 3],
    smooth: bool,
}

fn hash_cell(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x.wrapping_mul(374761393))
        ^ (y.wrapping_mul(668265263))
        ^ (z.wrapping_mul(1274126177));
    h = (h ^ (h >> 13)).wrapping_mul(1103515245);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}

/// Alpha contact shadow lembut (desain Gemini, putaran polesan
/// visual v0.9): falloff kuadratik `(1-r^2)^2` pada koordinat
/// lokal ternormalisasi −1..1; 1 di pusat, 0 di tepi, turunan nol
/// di tepi sehingga tidak ada pinggiran cakram tajam. Identik
/// CPU/GPU (WGSL memakai rumus yang sama).
pub fn soft_contact_shadow_alpha(x: f32, z: f32) -> f32 {
    let t = (1.0 - (x * x + z * z)).clamp(0.0, 1.0);
    t * t
}

/// Faktor luminansi checker tanah halus (desain Gemini): sel
/// gelap 0,92 (beda 8%, di rentang saran 6-10%), memudar ke 1,0
/// saat `fog_t` -> 1 (jarak horizon). Identik CPU/GPU.
pub fn subtle_ground_factor(u: f32, v: f32, fog_t: f32) -> f32 {
    let dark = if (u.floor() as i32 + v.floor() as i32) & 1 == 0 { 0.0 } else { 1.0 };
    1.0 - 0.08 * dark * (1.0 - fog_t.clamp(0.0, 1.0))
}

/// Pola dari koordinat pola (u,v) yang sudah diskalakan — jalur cepat
/// raster menginterpolasi u/v linear per span, tanpa dunia per piksel.
fn sample_pattern(tex: Texture3D, u: f32, v: f32) -> f32 {
    match tex {
        Texture3D::Checker => {
            if (u.floor() as i32 + v.floor() as i32) & 1 == 0 { 1.0 } else { 0.72 }
        }
        // Tanpa fog di sini; fade jarak diterapkan pemanggil lewat
        // kekuatan efektif (1-fog_t) agar jalur fixed sama.
        Texture3D::GroundChecker => subtle_ground_factor(u, v, 0.0),
        Texture3D::Stripes => if u.fract() < 0.5 { 1.0 } else { 0.78 },
        Texture3D::Brick => {
            let row = v.floor();
            let uu = u + if (row as i32) & 1 == 0 { 0.0 } else { 0.5 };
            if uu.fract() < 0.06 || v.fract() < 0.10 { 0.55 } else { 0.96 }
        }
        Texture3D::Noise => 0.82 + 0.30 * hash_cell(u.floor() as i32, v.floor() as i32, 13),
        _ => 1.0,
    }
}

/// Pola dari koordinat fixed-point 16.16 -> pengali 0..256 integer.
/// Menghindari floor/fract float per piksel di jalur opak.
fn sample_pattern_fixed(tex: Texture3D, u: i32, v: i32) -> i32 {
    match tex {
        Texture3D::Checker => {
            if ((u >> 16) + (v >> 16)) & 1 == 0 { 256 } else { 184 }
        }
        Texture3D::GroundChecker => {
            if ((u >> 16) + (v >> 16)) & 1 == 0 { 256 } else { 236 }
        }
        Texture3D::Stripes => if (u & 0xffff) < 0x8000 { 256 } else { 200 },
        Texture3D::Brick => {
            let row = v >> 16;
            let uu = u + if row & 1 == 0 { 0 } else { 0x8000 };
            if (uu & 0xffff) < 3932 || (v & 0xffff) < 6554 { 141 } else { 246 }
        }
        Texture3D::Noise => {
            let h = hash_cell(u >> 16, v >> 16, 13);
            210 + (h * 77.0) as i32
        }
        _ => 256,
    }
}

/// Sampel tekstur gambar bilinear, wrap repeat, v OBJ (bawah=0)
/// dibalik ke koordinat gambar (atas=0). Mengembalikan RGBA 0..1
/// dengan RGB di-unpremultiply (warna decal tepi tidak menghitam)
/// dan alpha asli tekstur (v0.9: latar transparan teks/logo
/// permukaan dihormati, dulu alpha tekstur diabaikan).
fn sample_image(pm: &Pixmap, u: f32, v: f32) -> (f32, f32, f32, f32) {
    let (w, h) = (pm.width() as i32, pm.height() as i32);
    if w <= 0 || h <= 0 {
        return (1.0, 1.0, 1.0, 1.0);
    }
    let x = (u - u.floor()) * w as f32 - 0.5;
    let y = (1.0 - (v - v.floor())) * h as f32 - 0.5;
    let (x0, y0) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let data = pm.data();
    let tap = |xx: i32, yy: i32| -> (f32, f32, f32, f32) {
        let o = (((yy.rem_euclid(h)) * w + xx.rem_euclid(w)) * 4) as usize;
        (data[o] as f32, data[o + 1] as f32, data[o + 2] as f32, data[o + 3] as f32)
    };
    let (a, b, c, d) = (tap(x0, y0), tap(x0 + 1, y0), tap(x0, y0 + 1), tap(x0 + 1, y0 + 1));
    let mix = |p: f32, q: f32, r: f32, t: f32| {
        ((p + (q - p) * fx) + ((r + (t - r) * fx) - (p + (q - p) * fx)) * fy) / 255.0
    };
    let alpha = mix(a.3, b.3, c.3, d.3);
    let unpremul = |v: f32| if alpha > 0.004 { (v / alpha).min(1.0) } else { 0.0 };
    (
        unpremul(mix(a.0, b.0, c.0, d.0)),
        unpremul(mix(a.1, b.1, c.1, d.1)),
        unpremul(mix(a.2, b.2, c.2, d.2)),
        alpha,
    )
}

#[derive(Clone, Copy)]
enum ImageRef<'a> {
    Plain(&'a Pixmap),
    Mipped(&'a TextureImage),
}

impl ImageRef<'_> {
    fn dims(&self) -> (u32, u32) {
        match self {
            ImageRef::Plain(pm) => (pm.width(), pm.height()),
            ImageRef::Mipped(t) => (t.width(), t.height()),
        }
    }
    fn sample(&self, u: f32, v: f32, lod: f32) -> (f32, f32, f32, f32) {
        match self {
            ImageRef::Plain(pm) => sample_image(pm, u, v),
            ImageRef::Mipped(t) => {
                let level = (lod.round() as i32).clamp(0, t.levels.len() as i32 - 1) as usize;
                sample_image(&t.levels[level], u, v)
            }
        }
    }
}

fn pattern_coords(tex: Texture3D, scale: f32, world: Vec3, local: Vec3, normal: Vec3) -> (f32, f32) {
    if tex == Texture3D::SoftDisc {
        return (local.x, local.y);
    }
    if tex == Texture3D::ContactShadow {
        return (local.x, local.z);
    }
    let (u, v) = if normal.x.abs() >= normal.y.abs() && normal.x.abs() >= normal.z.abs() {
        (world.z, world.y)
    } else if normal.y.abs() >= normal.z.abs() {
        (world.x, world.z)
    } else {
        (world.x, world.y)
    };
    (u * scale, v * scale)
}

struct ShadowMap {
    depth: Vec<f32>,
    size: u32,
    view: Mat4,
    extent: f32,
    strength: f32,
    bias: f32,
    normal_offset: f32,
    light_dir: Vec3,
}

impl ShadowMap {
    fn sample_uv(&self, u: f32, v: f32, dist: f32, bias_scale: f32) -> f32 {
        self.sample_uv256(u, v, dist, bias_scale) as f32 / 256.0
    }
    /// PCF 3x3 -> faktor terang 0..256. Jalur interior (hampir semua
    /// piksel) tanpa clamp per tap; tepi peta jatuh ke jalur clamp.
    fn sample_uv256(&self, u: f32, v: f32, dist: f32, bias_scale: f32) -> i32 {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 256;
        }
        let size = self.size as i32;
        let cx = (u * self.size as f32) as i32;
        let cy = ((1.0 - v) * self.size as f32) as i32;
        let limit = dist - self.bias * bias_scale;
        let depth = &self.depth;
        let mut lit = 0i32;
        if cx >= 1 && cx + 1 < size && cy >= 1 && cy + 1 < size {
            let base = (cy * size + cx) as usize;
            let sz = size as usize;
            // 9 tap ter-unroll dengan offset baris tetap.
            lit += (limit <= depth[base - sz - 1]) as i32;
            lit += (limit <= depth[base - sz]) as i32;
            lit += (limit <= depth[base - sz + 1]) as i32;
            lit += (limit <= depth[base - 1]) as i32;
            lit += (limit <= depth[base]) as i32;
            lit += (limit <= depth[base + 1]) as i32;
            lit += (limit <= depth[base + sz - 1]) as i32;
            lit += (limit <= depth[base + sz]) as i32;
            lit += (limit <= depth[base + sz + 1]) as i32;
        } else {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y) = ((cx + dx).clamp(0, size - 1), (cy + dy).clamp(0, size - 1));
                    lit += (limit <= depth[(y * size + x) as usize]) as i32;
                }
            }
        }
        // 256 - strength*256*(9-lit)/9, dihitung integer.
        256 - ((self.strength * 256.0) as i32 * (9 - lit) / 9)
    }
    fn coords(&self, world: Vec3) -> (f32, f32, f32) {
        let p = self.view.transform_point(world);
        (p.x / self.extent * 0.5 + 0.5, p.y / self.extent * 0.5 + 0.5, -p.z)
    }

}

fn build_shadow_map(
    scene: &Scene3D,
    cfg: &Shadow3D,
    tris: &[PreparedTri],
    threads: usize,
    mut depth: Vec<f32>,
) -> ShadowMap {
    let size = cfg.size.clamp(128, 2048);
    let center = scene.camera.target;
    let dir = scene.light.direction.normalize();
    let dist = cfg.extent * 2.5;
    let eye = center + dir * dist;
    let view = Mat4::look_at(eye, center, Vec3::Y);
    depth.clear();
    depth.resize((size * size) as usize, f32::INFINITY);
    // Band baris paralel: tiap band memiliki barisnya sendiri dan
    // mengiterasi segitiga dalam urutan yang sama -> depth identik
    // bit-per-bit dengan jalur serial (min per piksel deterministik).
    let bands = threads.clamp(1, 8).min(size as usize);
    if bands > 1 {
        let band_h = size.div_ceil(bands as u32);
        let chunks: Vec<&mut [f32]> = depth.chunks_mut((band_h * size) as usize).collect();
        std::thread::scope(|scope| {
            for (bi, chunk) in chunks.into_iter().enumerate() {
                let y0 = bi as u32 * band_h;
                let bh = band_h.min(size - y0);
                scope.spawn(move || {
                    shadow_raster_band(chunk, size, y0, bh, cfg, view, tris);
                });
            }
        });
        return ShadowMap { depth, size, view, extent: cfg.extent, strength: cfg.strength.clamp(0.0, 1.0), bias: cfg.bias, normal_offset: cfg.normal_offset(), light_dir: dir };
    }
    shadow_raster_band(&mut depth, size, 0, size, cfg, view, tris);
    ShadowMap { depth, size, view, extent: cfg.extent, strength: cfg.strength.clamp(0.0, 1.0), bias: cfg.bias, normal_offset: cfg.normal_offset(), light_dir: dir }
}

fn shadow_raster_band(
    depth: &mut [f32],
    size: u32,
    band_y0: u32,
    band_h: u32,
    cfg: &Shadow3D,
    view: Mat4,
    tris: &[PreparedTri],
) {
    for tri in tris {
        if tri.rgba.3 < 0.999 || tri.tex_alpha {
            continue; // hanya opak yang melempar bayangan; decal
            // ber-alpha tidak melempar bayangan kotak penuh
        }
        let mut pts = [(0.0f32, 0.0f32, 0.0f32); 3];
        for i in 0..3 {
            let p = view.transform_point(tri.world[i]);
            pts[i] = (
                (p.x / cfg.extent * 0.5 + 0.5) * size as f32,
                (0.5 - p.y / cfg.extent * 0.5) * size as f32,
                -p.z,
            );
        }
        let area2 = (pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
            - (pts[1].1 - pts[0].1) * (pts[2].0 - pts[0].0);
        if area2.abs() < 1e-9 {
            continue;
        }
        let min_x = pts[0].0.min(pts[1].0).min(pts[2].0).floor().max(0.0) as i32;
        let max_x = pts[0].0.max(pts[1].0).max(pts[2].0).ceil().min(size as f32) as i32;
        let min_y = pts[0].1.min(pts[1].1).min(pts[2].1).floor().max(band_y0 as f32) as i32;
        let max_y = pts[0].1.max(pts[1].1).max(pts[2].1).ceil().min((band_y0 + band_h) as f32) as i32;
        let inv_area = 1.0 / area2;
        let sign = area2.signum();
        let dex = [pts[1].1 - pts[2].1, pts[2].1 - pts[0].1, pts[0].1 - pts[1].1];
        for y in min_y..max_y {
            let cy = y as f32 + 0.5;
            let e = [
                (pts[2].0 - pts[1].0) * (cy - pts[1].1) - (pts[2].1 - pts[1].1) * (min_x as f32 + 0.5 - pts[1].0),
                (pts[0].0 - pts[2].0) * (cy - pts[2].1) - (pts[0].1 - pts[2].1) * (min_x as f32 + 0.5 - pts[2].0),
                (pts[1].0 - pts[0].0) * (cy - pts[0].1) - (pts[1].1 - pts[0].1) * (min_x as f32 + 0.5 - pts[0].0),
            ];
            let (mut lo, mut hi) = (min_x as f32, max_x as f32);
            let mut empty = false;
            for i in 0..3 {
                let (ei, di) = (e[i] * sign, dex[i] * sign);
                if di.abs() < 1e-12 {
                    if ei < 0.0 { empty = true; }
                } else {
                    let root = min_x as f32 - ei / di;
                    if di > 0.0 { lo = lo.max(root); } else { hi = hi.min(root); }
                }
            }
            if empty { continue; }
            let x_start = (lo.ceil() as i32).max(min_x);
            let x_end = (hi.floor() as i32 + 1).min(max_x);
            if x_start >= x_end { continue; }
            let dx0 = (x_start - min_x) as f32;
            let mut dnum = (e[0] + dex[0] * dx0) * pts[0].2
                + (e[1] + dex[1] * dx0) * pts[1].2
                + (e[2] + dex[2] * dx0) * pts[2].2;
            let dd = dex[0] * pts[0].2 + dex[1] * pts[1].2 + dex[2] * pts[2].2;
            for x in x_start..x_end {
                let d = dnum * inv_area;
                let idx = ((y - band_y0 as i32) * size as i32 + x) as usize;
                if d < depth[idx] {
                    depth[idx] = d;
                }
                dnum += dd;
            }
        }
    }
}

/// Raster semua segitiga ke band baris `[y0, y0+band_h)` dari framebuffer.
/// Span per baris dihitung analitik: piksel di luar segitiga tidak disentuh
/// (dulu seluruh bbox dipindai — sumber utama mahalnya alpha/uap besar).
#[allow(clippy::too_many_arguments)]
fn raster_band(
    data: &mut [u8],
    depth: &mut [f32],
    width: u32,
    y0: u32,
    band_h: u32,
    tris: &[PreparedTri],
    indices: Option<&[u32]>,
    shadow: Option<&ShadowMap>,
    images: &[ImageRef],
) {
    let w = width as i32;
    // Binning per band: band hanya menyentuh segitiga yang bbox-nya
    // memotong band ini (urutan relatif tetap -> piksel identik).
    let iter: Box<dyn Iterator<Item = &PreparedTri>> = match indices {
        Some(idx) => Box::new(idx.iter().map(|&i| &tris[i as usize])),
        None => Box::new(tris.iter()),
    };
    for tri in iter {
        let (p0, p1, p2) = (tri.pts[0], tri.pts[1], tri.pts[2]);
        let area2 = (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0);
        if area2.abs() < 1e-9 || !area2.is_finite() {
            continue;
        }
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(y0 as f32) as i32;
        let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((y0 + band_h) as f32) as i32;
        if min_y >= max_y {
            continue;
        }
        let (a0, a1, a2) = ((p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1));
        let dex = [a1.1 - a2.1, a2.1 - a0.1, a0.1 - a1.1];
        let iw = [p0.2, p1.2, p2.2];
        let dn_dx = dex[0] * iw[0] + dex[1] * iw[1] + dex[2] * iw[2];
        let inv_area = 1.0 / area2;
        let sign = area2.signum();
        let edge = |a: (f32, f32), b: (f32, f32), x: f32, y: f32| {
            (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0)
        };

        let (mut sr, mut sg, mut sb, sa) = tri.rgba;
        if sa <= 0.001 {
            continue;
        }
        // Fog: jenuh/nol/sempit dicampur sekali; lebar diinterpolasi.
        let mut fog_t = [0.0f32; 3];
        let mut fog_rgb = (0.0f32, 0.0f32, 0.0f32);
        let mut fog_active = false;
        if let Some((t, rgb)) = tri.fog {
            let t_min = t[0].min(t[1]).min(t[2]);
            let t_max = t[0].max(t[1]).max(t[2]);
            if t_max <= 0.02 {
            } else if t_max - t_min <= 0.03 {
                let ft = (t[0] + t[1] + t[2]) / 3.0;
                sr += (rgb.0 - sr) * ft;
                sg += (rgb.1 - sg) * ft;
                sb += (rgb.2 - sb) * ft;
            } else {
                fog_t = t;
                fog_rgb = rgb;
                fog_active = true;
            }
        }
        let dnf_dx = dex[0] * fog_t[0] * iw[0] + dex[1] * fog_t[1] * iw[1] + dex[2] * fog_t[2] * iw[2];
        let has_image = tri.tex_img >= 0;
        let textured = !has_image && tri.material.texture != Texture3D::None;
        let shadowed = shadow.is_some() && sa >= 0.999 && tri.emissive < 0.5;
        // Numerator atribut perspective-correct (dunia + lokal).
        let attr_dx = |get: &dyn Fn(usize) -> f32| {
            dex[0] * get(0) * iw[0] + dex[1] * get(1) * iw[1] + dex[2] * get(2) * iw[2]
        };
        let (dwx, dwy, dwz, dlx, dly, dlz) = if textured || shadowed {
            (
                attr_dx(&|i| tri.world[i].x),
                attr_dx(&|i| tri.world[i].y),
                attr_dx(&|i| tri.world[i].z),
                attr_dx(&|i| tri.local[i].x),
                attr_dx(&|i| tri.local[i].y),
                attr_dx(&|i| tri.local[i].z),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        // Warna byte premultiplied sekali per segitiga (jalur cepat opak).
        let premul = |r: f32, g: f32, b: f32, a: f32| -> [u8; 4] {
            [
                (r * a * 255.0).round() as u8,
                (g * a * 255.0).round() as u8,
                (b * a * 255.0).round() as u8,
                (a * 255.0).round() as u8,
            ]
        };
        let flat_bytes = premul(sr, sg, sb, sa);
        let flat_u32 = u32::from_le_bytes(flat_bytes);
        let fog_bytes = [
            (fog_rgb.0 * 255.0).round() as u8,
            (fog_rgb.1 * 255.0).round() as u8,
            (fog_rgb.2 * 255.0).round() as u8,
        ];
        let inv_a = 255u32 - flat_bytes[3] as u32;
        let per_pixel = fog_active || textured || shadowed || has_image || tri.smooth;

        let bbox_min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
        let bbox_max_x = p0.0.max(p1.0).max(p2.0).ceil().min(w as f32) as i32;
        if bbox_min_x >= bbox_max_x {
            continue;
        }
        let mut y = min_y;
        while y < max_y {
            let cy = y as f32 + 0.5;
            let e = [
                edge(a1, a2, bbox_min_x as f32 + 0.5, cy),
                edge(a2, a0, bbox_min_x as f32 + 0.5, cy),
                edge(a0, a1, bbox_min_x as f32 + 0.5, cy),
            ];
            // Interval x yang memenuhi semua e_i(x)*sign >= 0.
            let (mut lo, mut hi) = (bbox_min_x as f32, bbox_max_x as f32);
            let mut empty = false;
            for i in 0..3 {
                let (ei, di) = (e[i] * sign, dex[i] * sign);
                if di.abs() < 1e-12 {
                    if ei < 0.0 {
                        empty = true;
                    }
                } else {
                    // ei + di*(x - bbox_min_x) >= 0
                    let root = bbox_min_x as f32 - ei / di;
                    if di > 0.0 {
                        lo = lo.max(root);
                    } else {
                        hi = hi.min(root);
                    }
                }
            }
            if !empty {
                let x_start = (lo.ceil() as i32).max(bbox_min_x);
                let x_end = (hi.floor() as i32 + 1).min(bbox_max_x);
                if x_start < x_end {
                    let dx0 = (x_start - bbox_min_x) as f32;
                    let mut n = (e[0] + dex[0] * dx0) * iw[0]
                        + (e[1] + dex[1] * dx0) * iw[1]
                        + (e[2] + dex[2] * dx0) * iw[2];
                    let nf = (e[0] + dex[0] * dx0) * fog_t[0] * iw[0]
                        + (e[1] + dex[1] * dx0) * fog_t[1] * iw[1]
                        + (e[2] + dex[2] * dx0) * fog_t[2] * iw[2];
                    let (mut ft_cur, ft_step) = if fog_active && x_end > x_start {
                        let n_end = n + dn_dx * (x_end - 1 - x_start) as f32;
                        let nf_end = nf + dnf_dx * (x_end - 1 - x_start) as f32;
                        let ft0 = if n.abs() > 1e-12 { nf / n } else { 0.0 };
                        let ft1 = if n_end.abs() > 1e-12 { nf_end / n_end } else { ft0 };
                        let len = (x_end - x_start).max(1) as f32;
                        (ft0, (ft1 - ft0) / len)
                    } else {
                        (0.0, 0.0)
                    };
                    let (nwx, nwy, nwz, nlx, nly, nlz) = if textured || shadowed {
                        let base = |get: &dyn Fn(usize) -> f32| {
                            (e[0] + dex[0] * dx0) * get(0) * iw[0]
                                + (e[1] + dex[1] * dx0) * get(1) * iw[1]
                                + (e[2] + dex[2] * dx0) * get(2) * iw[2]
                        };
                        (
                            base(&|i| tri.world[i].x),
                            base(&|i| tri.world[i].y),
                            base(&|i| tri.world[i].z),
                            base(&|i| tri.local[i].x),
                            base(&|i| tri.local[i].y),
                            base(&|i| tri.local[i].z),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    };
                    // Atribut dunia/lokal linear per span (ujung eksak
                    // perspective-correct): tanpa 5 pembagian per piksel.
                    let (world_cur, world_step, local_cur, local_step) =
                        if textured || shadowed {
                            let len = (x_end - x_start).max(1) as f32;
                            let n_end = n + dn_dx * (len - 1.0);
                            let inv0 = if n.abs() > 1e-12 { 1.0 / n } else { 0.0 };
                            let inv1 = if n_end.abs() > 1e-12 { 1.0 / n_end } else { inv0 };
                            let w0 = Vec3::new(nwx * inv0, nwy * inv0, nwz * inv0);
                            let w1 = Vec3::new(
                                (nwx + dwx * (len - 1.0)) * inv1,
                                (nwy + dwy * (len - 1.0)) * inv1,
                                (nwz + dwz * (len - 1.0)) * inv1,
                            );
                            let l0 = Vec3::new(nlx * inv0, nly * inv0, nlz * inv0);
                            let l1 = Vec3::new(
                                (nlx + dlx * (len - 1.0)) * inv1,
                                (nly + dly * (len - 1.0)) * inv1,
                                (nlz + dlz * (len - 1.0)) * inv1,
                            );
                            (w0, (w1 - w0) * (1.0 / len), l0, (l1 - l0) * (1.0 / len))
                        } else {
                            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
                        };
                    let (mut u_fix, u_fix_step, mut v_fix, v_fix_step) = if textured
                        && tri.material.texture != Texture3D::SoftDisc
                        && tri.material.texture != Texture3D::ContactShadow
                    {
                        let len = (x_end - x_start).max(1) as f32;
                        let w_end = world_cur + world_step * (len - 1.0);
                        let (u0, v0) = pattern_coords(tri.material.texture, tri.material.texture_scale, world_cur, local_cur, tri.normal);
                        let (u1, v1) = pattern_coords(tri.material.texture, tri.material.texture_scale, w_end, local_cur, tri.normal);
                        (
                            (u0 * 65536.0) as i32,
                            ((u1 - u0) / len * 65536.0) as i32,
                            (v0 * 65536.0) as i32,
                            ((v1 - v0) / len * 65536.0) as i32,
                        )
                    } else {
                        (0, 0, 0, 0)
                    };
                    let (mut u_cur, u_step, mut v_cur, v_step) = if textured {
                        let len = (x_end - x_start).max(1) as f32;
                        let w_end = world_cur + world_step * (len - 1.0);
                        let l_end = local_cur + local_step * (len - 1.0);
                        let (u0, v0) = pattern_coords(tri.material.texture, tri.material.texture_scale, world_cur, local_cur, tri.normal);
                        let (u1, v1) = pattern_coords(tri.material.texture, tri.material.texture_scale, w_end, l_end, tri.normal);
                        (u0, (u1 - u0) / len, v0, (v1 - v0) / len)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let shadow_bias_scale = shadow.map(|sm| {
                        Shadow3D::slope_bias_scale(tri.normal.dot(sm.light_dir))
                    }).unwrap_or(1.0);
                    let (mut su_cur, su_step, mut sv_cur, sv_step, mut sd_cur, sd_step) =
                        if shadowed {
                            if let Some(sm) = shadow {
                                let len = (x_end - x_start).max(1) as f32;
                                let w_end = world_cur + world_step * (len - 1.0);
                                let (u0, v0, d0) = sm.coords(world_cur + tri.normal * sm.normal_offset);
                                let (u1, v1, d1) = sm.coords(w_end + tri.normal * sm.normal_offset);
                                (u0, (u1 - u0) / len, v0, (v1 - v0) / len, d0, (d1 - d0) / len)
                            } else {
                                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                            }
                        } else {
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                        };
                    // UV gambar + warna smooth: ujung span eksak
                    // perspective-correct, linear di antaranya.
                    let attr_span = |get: &dyn Fn(usize) -> f32| -> (f32, f32) {
                        let len = (x_end - x_start).max(1) as f32;
                        let num = |dx: f32| {
                            (e[0] + dex[0] * dx) * get(0) * iw[0]
                                + (e[1] + dex[1] * dx) * get(1) * iw[1]
                                + (e[2] + dex[2] * dx) * get(2) * iw[2]
                        };
                        let n0 = n;
                        let n1 = n + dn_dx * (len - 1.0);
                        let a0 = if n0.abs() > 1e-12 { num(dx0) / n0 } else { get(0) };
                        let a1 = if n1.abs() > 1e-12 { num(dx0 + len - 1.0) / n1 } else { a0 };
                        (a0, (a1 - a0) / len)
                    };
                    let (mut iu_cur, iu_step, mut iv_cur, iv_step) = if has_image {
                        let (a, b) = attr_span(&|i| tri.uv[i][0]);
                        let (c, d) = attr_span(&|i| tri.uv[i][1]);
                        (a, b, c, d)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let (mut rgb_cur, rgb_step) = if tri.smooth {
                        let (r0, rs) = attr_span(&|i| tri.vert_rgb[i].0);
                        let (g0, gs) = attr_span(&|i| tri.vert_rgb[i].1);
                        let (b0, bs) = attr_span(&|i| tri.vert_rgb[i].2);
                        ((r0, g0, b0), (rs, gs, bs))
                    } else {
                        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                    };
                    let img_lod = if has_image {
                        let (tw, th) = images[tri.tex_img as usize].dims();
                        let du = iu_step.abs() * tw as f32;
                        let dv = iv_step.abs() * th as f32;
                        du.max(dv).max(1.0).log2()
                    } else {
                        0.0
                    };
                    let row = ((y - y0 as i32) as u32 * width) as usize;
                    let mut x = x_start;
                    while x < x_end {
                        let inv_w = n * inv_area;
                        let idx = row + x as usize;
                        if inv_w > depth[idx] {
                            if textured && !shadowed && matches!(tri.material.texture, Texture3D::SoftDisc | Texture3D::ContactShadow) {
                                // Billboard uap/glow + decal contact
                                // shadow jalur byte + skip tepi nol.
                                let (r2, am) = if tri.material.texture == Texture3D::ContactShadow {
                                    let r2 = u_cur * u_cur + v_cur * v_cur;
                                    (r2, soft_contact_shadow_alpha(u_cur, v_cur)
                                        * tri.material.texture_strength.clamp(0.0, 1.0))
                                } else {
                                    let r2 = (u_cur * 2.0).powi(2) + (v_cur * 2.0).powi(2);
                                    let aa = (1.0 - r2).clamp(0.0, 1.0);
                                    (r2, aa * aa * (3.0 - 2.0 * aa))
                                };
                                if r2 < 1.0 {
                                    let a256 = (sa * am * 255.0) as u32;
                                    if a256 > 2 {
                                        let o = idx * 4;
                                        let ia = 255 - a256;
                                        // flat_bytes premul pada alpha penuh sa:
                                        // skala ulang ke a256.
                                        for ch in 0..3 {
                                            let src = flat_bytes[ch] as u32 * a256 / flat_bytes[3].max(1) as u32;
                                            data[o + ch] = (src + (data[o + ch] as u32 * ia + 127) / 255) as u8;
                                        }
                                        data[o + 3] = (a256 + (data[o + 3] as u32 * ia + 127) / 255) as u8;
                                    }
                                }
                            } else if has_image && sa >= 0.999 && !tri.tex_alpha {
                                depth[idx] = inv_w;
                                let (ir, ig, ib, _) = images[tri.tex_img as usize]
                                    .sample(iu_cur, iv_cur, img_lod);
                                let lit256 = if shadowed {
                                    shadow.map(|sm| sm.sample_uv256(su_cur, sv_cur, sd_cur, shadow_bias_scale)).unwrap_or(256)
                                } else { 256 };
                                let ft = if fog_active { ft_cur.clamp(0.0, 1.0) } else { 0.0 };
                                let (br, bg, bb) = if tri.smooth {
                                    rgb_cur
                                } else {
                                    (sr, sg, sb)
                                };
                                let mut r = br * ir;
                                let mut g = bg * ig;
                                let mut b = bb * ib;
                                r += (fog_rgb.0 - r) * ft;
                                g += (fog_rgb.1 - g) * ft;
                                b += (fog_rgb.2 - b) * ft;
                                let o = idx * 4;
                                data[o] = ((r * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 1] = ((g * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 2] = ((b * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 3] = 255;
                            } else if tri.smooth && !textured && !has_image && sa >= 0.999 {
                                depth[idx] = inv_w;
                                let lit256 = if shadowed {
                                    shadow.map(|sm| sm.sample_uv256(su_cur, sv_cur, sd_cur, shadow_bias_scale)).unwrap_or(256)
                                } else { 256 };
                                let ft = if fog_active { ft_cur.clamp(0.0, 1.0) } else { 0.0 };
                                let (mut r, mut g, mut b) = rgb_cur;
                                r += (fog_rgb.0 - r) * ft;
                                g += (fog_rgb.1 - g) * ft;
                                b += (fog_rgb.2 - b) * ft;
                                let o = idx * 4;
                                data[o] = ((r * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 1] = ((g * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 2] = ((b * 255.0) as i32 * lit256 >> 8).clamp(0, 255) as u8;
                                data[o + 3] = 255;
                            } else if textured && !matches!(tri.material.texture, Texture3D::SoftDisc | Texture3D::ContactShadow) && sa >= 0.999 && !tri.smooth {
                                // Tekstur opak jalur byte: pola + fog integer.
                                depth[idx] = inv_w;
                                let m256_raw = sample_pattern_fixed(tri.material.texture, u_fix, v_fix);
                                // GroundChecker memudar mengikuti fog
                                // (subtle_ground_factor Gemini).
                                let fade = if tri.material.texture == Texture3D::GroundChecker && fog_active {
                                    1.0 - ft_cur.clamp(0.0, 1.0)
                                } else { 1.0 };
                                let strength256 = (tri.material.texture_strength.clamp(0.0, 1.0) * fade * 256.0) as i32;
                                let m = (256 - ((256 - m256_raw) * strength256 >> 8)) as f32 / 256.0;
                                let lit256 = if shadowed {
                                    shadow.map(|sm| sm.sample_uv256(su_cur, sv_cur, sd_cur, shadow_bias_scale)).unwrap_or(256)
                                } else { 256 };
                                let m256 = (m * 256.0) as i32 * lit256 >> 8;
                                let ft = if fog_active { (ft_cur.clamp(0.0, 1.0) * 256.0) as i32 } else { 0 };
                                let o = idx * 4;
                                for ch in 0..3 {
                                    let base = flat_bytes[ch] as i32
                                        + ((fog_bytes[ch] as i32 - flat_bytes[ch] as i32) * ft >> 8);
                                    data[o + ch] = ((base * m256) >> 8).clamp(0, 255) as u8;
                                }
                                data[o + 3] = 255;
                            } else if fog_active && !textured && !shadowed && sa >= 0.999 {
                                // Jalur cepat fog opak: campur byte integer,
                                // ft fixed-point 0..256 linear per span.
                                depth[idx] = inv_w;
                                let ft = (ft_cur.clamp(0.0, 1.0) * 256.0) as i32;
                                let o = idx * 4;
                                data[o] = (flat_bytes[0] as i32 + ((fog_bytes[0] as i32 - flat_bytes[0] as i32) * ft >> 8)) as u8;
                                data[o + 1] = (flat_bytes[1] as i32 + ((fog_bytes[1] as i32 - flat_bytes[1] as i32) * ft >> 8)) as u8;
                                data[o + 2] = (flat_bytes[2] as i32 + ((fog_bytes[2] as i32 - flat_bytes[2] as i32) * ft >> 8)) as u8;
                                data[o + 3] = 255;
                            } else if !per_pixel {
                                if sa >= 0.999 {
                                    depth[idx] = inv_w;
                                    data[idx * 4..idx * 4 + 4].copy_from_slice(&flat_u32.to_le_bytes());
                                } else {
                                    // Blend integer src-over premultiplied.
                                    let o = idx * 4;
                                    data[o] = flat_bytes[0] + ((data[o] as u32 * inv_a + 127) / 255) as u8;
                                    data[o + 1] = flat_bytes[1] + ((data[o + 1] as u32 * inv_a + 127) / 255) as u8;
                                    data[o + 2] = flat_bytes[2] + ((data[o + 2] as u32 * inv_a + 127) / 255) as u8;
                                    data[o + 3] = flat_bytes[3] + ((data[o + 3] as u32 * inv_a + 127) / 255) as u8;
                                }
                            } else {
                                let (mut r, mut g, mut b, mut a) = if tri.smooth {
                                    (rgb_cur.0, rgb_cur.1, rgb_cur.2, sa)
                                } else {
                                    (sr, sg, sb, sa)
                                };
                                if has_image {
                                    let (ir, ig, ib, ia) = images[tri.tex_img as usize]
                                        .sample(iu_cur, iv_cur, img_lod);
                                    r *= ir;
                                    g *= ig;
                                    b *= ib;
                                    a *= ia;
                                }
                                if fog_active {
                                    // ft linear per span (ujung eksak
                                    // perspective-correct, tengah aproksimasi
                                    // layar — tak terlihat untuk fog).
                                    let ft = ft_cur.clamp(0.0, 1.0);
                                    r += (fog_rgb.0 - r) * ft;
                                    g += (fog_rgb.1 - g) * ft;
                                    b += (fog_rgb.2 - b) * ft;
                                }
                                if textured || shadowed {
                                    if textured {
                                        let (m, am) = if tri.material.texture == Texture3D::SoftDisc {
                                            let r2 = (u_cur * 2.0).powi(2) + (v_cur * 2.0).powi(2);
                                            let aa = (1.0 - r2).clamp(0.0, 1.0);
                                            (1.0, aa * aa * (3.0 - 2.0 * aa))
                                        } else if tri.material.texture == Texture3D::ContactShadow {
                                            (1.0, soft_contact_shadow_alpha(u_cur, v_cur)
                                                * tri.material.texture_strength.clamp(0.0, 1.0))
                                        } else {
                                            (sample_pattern(tri.material.texture, u_cur, v_cur), 1.0)
                                        };
                                        let fade = if tri.material.texture == Texture3D::GroundChecker && fog_active {
                                            1.0 - ft_cur.clamp(0.0, 1.0)
                                        } else { 1.0 };
                                        let m = 1.0 - (1.0 - m) * tri.material.texture_strength.clamp(0.0, 1.0) * fade;
                                        r *= m;
                                        g *= m;
                                        b *= m;
                                        a *= am;
                                    }
                                    if shadowed {
                                        if let Some(sm) = shadow {
                                            let lit = sm.sample_uv(su_cur, sv_cur, sd_cur, shadow_bias_scale);
                                            r *= lit;
                                            g *= lit;
                                            b *= lit;
                                        }
                                    }
                                }
                                if a > 0.001 {
                                    let bytes = premul(r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a);
                                    let o = idx * 4;
                                    if a >= 0.999 {
                                        depth[idx] = inv_w;
                                        data[o..o + 4].copy_from_slice(&bytes);
                                    } else {
                                        let ia = 255u32 - bytes[3] as u32;
                                        data[o] = bytes[0] + ((data[o] as u32 * ia + 127) / 255) as u8;
                                        data[o + 1] = bytes[1] + ((data[o + 1] as u32 * ia + 127) / 255) as u8;
                                        data[o + 2] = bytes[2] + ((data[o + 2] as u32 * ia + 127) / 255) as u8;
                                        data[o + 3] = bytes[3] + ((data[o + 3] as u32 * ia + 127) / 255) as u8;
                                    }
                                }
                            }
                        }
                        n += dn_dx;
                        if fog_active {
                            ft_cur += ft_step;
                        }
                        if textured {
                            u_cur += u_step;
                            v_cur += v_step;
                            u_fix += u_fix_step;
                            v_fix += v_fix_step;
                        }
                        if has_image {
                            iu_cur += iu_step;
                            iv_cur += iv_step;
                        }
                        if tri.smooth {
                            rgb_cur.0 += rgb_step.0;
                            rgb_cur.1 += rgb_step.1;
                            rgb_cur.2 += rgb_step.2;
                        }
                        if shadowed {
                            su_cur += su_step;
                            sv_cur += sv_step;
                            sd_cur += sd_step;
                        }
                        x += 1;
                    }
                }
            }
            y += 1;
        }
    }
}

/// FXAA-lite: haluskan tepi luminansi tinggi dengan campuran tetangga
/// searah tepi. Satu pass, jauh lebih murah dari ssaa2.
/// FXAA-lite ring-buffer 3 baris: tanpa salinan framebuffer penuh
/// (8 MB) dan tanpa plane luminansi (2 MB) per frame — dulu dua
/// alokasi + salinan itu yang mendominasi biaya FXAA, bukan blend-nya.
/// Serial: baris y ditulis setelah baris aslinya tersimpan di ring,
/// baris y+1 belum disentuh. Hasil piksel identik dengan versi lama.
fn fxaa_lite(pixmap: &mut Pixmap, _threads: usize) {
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    if w < 3 || h < 3 {
        return;
    }
    let lum_of = |px: &[u8]| -> i32 {
        ((px[0] as u32 * 77 + px[1] as u32 * 150 + px[2] as u32 * 29) >> 8) as i32
    };
    let data = pixmap.data_mut();
    let row_bytes = w * 4;
    // Ring baris asli: prev (y-1), curr (y). Baris y+1 dibaca langsung
    // dari data (belum ditulis). Luminansi 3 baris ikut berputar.
    let mut prev: Vec<u8> = data[0..row_bytes].to_vec();
    let mut curr: Vec<u8> = data[row_bytes..2 * row_bytes].to_vec();
    let mut lum_prev: Vec<i32> = prev.chunks_exact(4).map(|px| lum_of(px)).collect();
    let mut lum_curr: Vec<i32> = curr.chunks_exact(4).map(|px| lum_of(px)).collect();
    let mut lum_next: Vec<i32> = vec![0; w];
    for y in 1..h - 1 {
        let next_off = (y + 1) * row_bytes;
        for (i, l) in lum_next.iter_mut().enumerate() {
            *l = lum_of(&data[next_off + i * 4..next_off + i * 4 + 4]);
        }
        let row_off = y * row_bytes;
        for x in 1..w - 1 {
            let c = lum_curr[x];
            let (l, r, u, d) = (lum_curr[x - 1], lum_curr[x + 1], lum_prev[x], lum_next[x]);
            let range = c.max(l).max(r).max(u).max(d) - c.min(l).min(r).min(u).min(d);
            if range < 24 {
                continue;
            }
            let (oa, ob): ([u8; 4], [u8; 4]) = if (u - d).abs() >= (l - r).abs() {
                (
                    prev[x * 4..x * 4 + 4].try_into().unwrap(),
                    data[next_off + x * 4..next_off + x * 4 + 4].try_into().unwrap(),
                )
            } else {
                (
                    curr[(x - 1) * 4..(x - 1) * 4 + 4].try_into().unwrap(),
                    curr[(x + 1) * 4..(x + 1) * 4 + 4].try_into().unwrap(),
                )
            };
            let o = row_off + x * 4;
            for ch in 0..4 {
                let avg = (oa[ch] as u32 + ob[ch] as u32) / 2;
                data[o + ch] = ((curr[x * 4 + ch] as u32 * 2 + avg) / 3) as u8;
            }
        }
        // Putar ring: curr -> prev, baris y+1 (asli) -> curr.
        std::mem::swap(&mut prev, &mut curr);
        curr.copy_from_slice(&data[next_off..next_off + row_bytes]);
        std::mem::swap(&mut lum_prev, &mut lum_curr);
        std::mem::swap(&mut lum_curr, &mut lum_next);
    }
}

/// Render scene 3D ke Pixmap premultiplied seukuran `width × height`
/// (× `scene.ssaa`). Murni: masukan sama → piksel sama, tanpa font/Canvas.
pub fn render_scene3d_pixmap(
    scene: &Scene3D,
    objects: &[Object3D],
    width: u32,
    height: u32,
) -> Pixmap {
    let styled: Vec<StyledObject3D> = objects.iter().map(|&o| StyledObject3D::new(o)).collect();
    render_scene3d_styled(scene, &styled, &Quality3D::default(), width, height)
}

pub fn render_scene3d_styled(
    scene: &Scene3D,
    objects: &[StyledObject3D],
    quality: &Quality3D,
    width: u32,
    height: u32,
) -> Pixmap {
    render_scene3d_styled_stats(scene, objects, quality, width, height).0
}

/// Buffer kerja render yang dipakai ulang antar-frame per thread:
/// depth 8 MB, shadow depth 4 MB, mask outline 2 MB, segitiga siap
/// raster, dan buffer prepare tidak lagi dialokasi (+ page-fault)
/// setiap frame. Isi dibersihkan tiap render; kapasitas yang tinggal.
/// Aman untuk render paralel per frame (tiap thread punya sendiri)
/// dan reentransi (panggilan bersarang mendapat scratch baru).
#[derive(Default)]
struct RenderScratch {
    tris: Vec<PreparedTri>,
    depth: Vec<f32>,
    shadow_depth: Vec<f32>,
    mask: Vec<u8>,
    keys: Vec<(bool, f32)>,
    order: Vec<usize>,
    world_buf: Vec<Vec3>,
    view_buf: Vec<Vec3>,
    mesh_info: Vec<(*const Mesh3D, Vec3, f32, bool)>,
    bins: Vec<Vec<u32>>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Option<RenderScratch>> =
        const { std::cell::RefCell::new(None) };
}

pub fn render_scene3d_styled_stats(
    scene: &Scene3D,
    objects: &[StyledObject3D],
    quality: &Quality3D,
    width: u32,
    height: u32,
) -> (Pixmap, RenderStats3D) {
    let mut scratch = SCRATCH.with(|c| c.borrow_mut().take()).unwrap_or_default();
    let ssaa = scene.ssaa.clamp(1, 4);
    let (w, h) = ((width.max(1)) * ssaa, (height.max(1)) * ssaa);
    let mut pixmap = Pixmap::new(w, h).expect("pixmap scene3d");
    if let Some(bg) = scene.background {
        pixmap.fill(bg);
    }
    let mut stats = RenderStats3D { objects: objects.len(), ..Default::default() };

    let cam = &scene.camera;
    let near = cam.near.max(1e-3);
    let far = cam.far.max(near + 1e-3);
    let view = Mat4::look_at(cam.position, cam.target, cam.up);
    let aspect = w as f32 / h as f32;
    let f = 1.0 / (cam.fov_y_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
    let light_dir = scene.light.direction.normalize();
    // Sumbu kamera dunia untuk billboard.
    let cam_forward = (cam.target - cam.position).normalize();
    let cam_right = cam_forward.cross(cam.up).normalize();
    let cam_up = cam_right.cross(cam_forward);

    // Info per mesh (bola pembatas + opak) di-cache per pointer dalam
    // Vec linear kecil (~15 mesh unik) — menggantikan HashMap per
    // frame + pemindaian face_colors per objek di kunci sort.
    // Dibersihkan tiap frame: pointer mesh frame lalu bisa sudah bebas.
    scratch.mesh_info.clear();
    let mut mesh_info = std::mem::take(&mut scratch.mesh_info);
    let info_of = |mesh_info: &mut Vec<(*const Mesh3D, Vec3, f32, bool)>, mesh: &Mesh3D| {
        let ptr = mesh as *const Mesh3D;
        if let Some(e) = mesh_info.iter().find(|e| e.0 == ptr) {
            return (e.1, e.2, e.3);
        }
        let mut lo = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut hi = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for p in &mesh.positions {
            lo.x = lo.x.min(p.x); lo.y = lo.y.min(p.y); lo.z = lo.z.min(p.z);
            hi.x = hi.x.max(p.x); hi.y = hi.y.max(p.y); hi.z = hi.z.max(p.z);
        }
        let (center, radius) = if mesh.positions.is_empty() {
            (Vec3::ZERO, 0.0)
        } else {
            let c = (lo + hi) * 0.5;
            let r = mesh.positions.iter().map(|p| (*p - c).length()).fold(0.0f32, f32::max);
            (c, r)
        };
        let opaque = mesh.face_colors.iter().all(|c| c.alpha() >= 0.999);
        mesh_info.push((ptr, center, radius, opaque));
        (center, radius, opaque)
    };
    let mut keys = std::mem::take(&mut scratch.keys);
    keys.clear();
    for so in objects {
        let o = &so.object;
        let (_, _, mesh_opaque) = info_of(&mut mesh_info, o.mesh);
        let tex_alpha = so.texture.map(|t| t.has_alpha()).unwrap_or(false)
            || so.texture_image
                .map(|pm| pm.data().chunks_exact(4).any(|px| px[3] < 255))
                .unwrap_or(false);
        let opaque = o.tint.alpha() >= 0.999 && mesh_opaque && !tex_alpha;
        let d = o.transform.position - cam.position;
        keys.push((opaque, d.dot(d)));
    }
    let mut order = std::mem::take(&mut scratch.order);
    order.clear();
    order.extend(0..objects.len());
    order.sort_by(|&a, &b| {
        match (keys[a].0, keys[b].0) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => keys[a].1.partial_cmp(&keys[b].1).unwrap_or(std::cmp::Ordering::Equal),
            _ => keys[b].1.partial_cmp(&keys[a].1).unwrap_or(std::cmp::Ordering::Equal),
        }
    });

    let tan_y = 1.0 / f;
    let tan_x = tan_y * aspect;

    let mut tris = std::mem::take(&mut scratch.tris);
    tris.clear();
    if tris.capacity() < objects.len() * 8 {
        tris.reserve(objects.len() * 8 - tris.capacity());
    }
    let mut world_buf = std::mem::take(&mut scratch.world_buf);
    let mut view_buf = std::mem::take(&mut scratch.view_buf);

    // Tekstur gambar unik render ini (per pointer).
    let mut images: Vec<ImageRef> = Vec::new();
    for so in objects {
        if let Some(tex) = so.texture {
            if !images.iter().any(|e| matches!(e, ImageRef::Mipped(t) if std::ptr::eq(*t, tex))) {
                images.push(ImageRef::Mipped(tex));
            }
        } else if let Some(img) = so.texture_image {
            if !images.iter().any(|e| matches!(e, ImageRef::Plain(t) if std::ptr::eq(*t, img))) {
                images.push(ImageRef::Plain(img));
            }
        }
    }

    for &oi in &order {
        let so = &objects[oi];
        let obj = &so.object;
        stats.triangles_in += obj.mesh.indices.len();

        // Frustum cull bola pembatas di ruang pandang.
        let (center_local, radius_local, _) = info_of(&mut mesh_info, obj.mesh);
        let scale_max = obj.transform.scale.x.abs()
            .max(obj.transform.scale.y.abs())
            .max(obj.transform.scale.z.abs());
        let center_world = if so.billboard {
            obj.transform.position
        } else {
            obj.transform.matrix().transform_point(center_local)
        };
        let center_view = view.transform_point(center_world);
        let radius = radius_local * scale_max;
        let dist = -center_view.z;
        let culled = dist + radius < near
            || dist - radius > far
            || center_view.x.abs() > dist.max(0.0) * tan_x + radius * (1.0 + tan_x * tan_x).sqrt()
            || center_view.y.abs() > dist.max(0.0) * tan_y + radius * (1.0 + tan_y * tan_y).sqrt();
        if culled {
            stats.objects_culled += 1;
            continue;
        }

        // Vertex dunia + pandang, buffer dipakai ulang antar objek.
        world_buf.clear();
        view_buf.clear();
        if so.billboard {
            let (sx, sy) = (obj.transform.scale.x, obj.transform.scale.y);
            for p in &obj.mesh.positions {
                let wp = obj.transform.position + cam_right * (p.x * sx) + cam_up * (p.y * sy);
                world_buf.push(wp);
                view_buf.push(view.transform_point(wp));
            }
        } else {
            let model = obj.transform.matrix();
            for &p in &obj.mesh.positions {
                let wp = model.transform_point(p);
                world_buf.push(wp);
                view_buf.push(view.transform_point(wp));
            }
        }

        for (ti, tri) in obj.mesh.indices.iter().enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= world_buf.len() || i1 >= world_buf.len() || i2 >= world_buf.len() {
                continue;
            }
            let (w0, w1, w2) = (world_buf[i0], world_buf[i1], world_buf[i2]);
            if !w0.is_finite() || !w1.is_finite() || !w2.is_finite() {
                continue;
            }
            let normal_raw = (w1 - w0).cross(w2 - w0);
            let nlen = normal_raw.length();
            if nlen < 1e-12 {
                continue;
            }
            let mut normal = normal_raw * (1.0 / nlen);
            let (v0, v1, v2) = (view_buf[i0], view_buf[i1], view_buf[i2]);
            let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
            let normal_view = view.transform_dir(normal);
            let facing = normal_view.dot(centroid) < 0.0;
            if scene.cull_backfaces && !facing && !so.billboard {
                continue;
            }
            if !facing {
                normal = -normal;
            }
            let clay = quality.pass != RenderPass3D::Final;
            let base = if clay {
                // Plester matte; alpha asli dipertahankan agar billboard
                // transparan (asap) tetap terbaca sebagai volume.
                let a = obj.mesh.face_colors.get(ti).map(|c| c.alpha()).unwrap_or(1.0)
                    * obj.tint.alpha();
                Color::from_rgba(0.80, 0.78, 0.74, a).unwrap_or(rgb(204, 199, 189))
            } else {
                obj.mesh.face_colors.get(ti).copied().unwrap_or(rgb(255, 255, 255))
            };
            let tint = if clay { rgb(255, 255, 255) } else { obj.tint };
            let emissive = if clay { 0.0 } else { obj.emissive };
            let material = if clay {
                Material3D { smooth: so.material.smooth, ..Default::default() }
            } else { so.material };
            let no_points: &[PointLight3D] = &[];
            let point_lights = if clay { no_points } else { &quality.point_lights };
            let rim = if clay { None } else { quality.rim_light };
            let centroid_world = (w0 + w1 + w2) * (1.0 / 3.0);
            let view_dir = (cam.position - centroid_world).normalize();
            let pbr = if clay { None } else { so.pbr };
            let rgba = shade_color(
                base, tint, &scene.light, light_dir, normal, emissive,
                &material, view_dir, quality.hemisphere,
                point_lights, centroid_world, rim, pbr, quality.environment,
            );
            if rgba.3 <= 0.001 {
                continue;
            }
            // Smooth shading: shade per sudut dengan normal vertex
            // (transform arah model; skala non-uniform = aproksimasi).
            let smooth = material.smooth
                && obj.mesh.normals.len() == obj.mesh.positions.len()
                && !so.billboard;
            let vert_rgb = if smooth {
                let model = obj.transform.matrix();
                let shade_at = |i: usize, wp: Vec3| {
                    let mut n = model.transform_dir(obj.mesh.normals[i]).normalize();
                    if n == Vec3::ZERO {
                        n = normal;
                    }
                    if !facing {
                        n = -n;
                    }
                    let vd = (cam.position - wp).normalize();
                    let c = shade_color(
                        base, tint, &scene.light, light_dir, n, emissive,
                        &material, vd, quality.hemisphere,
                        point_lights, wp, rim, pbr, quality.environment,
                    );
                    let ao = obj.mesh.ao_at(i);
                    (c.0 * ao, c.1 * ao, c.2 * ao)
                };
                [shade_at(i0, w0), shade_at(i1, w1), shade_at(i2, w2)]
            } else {
                // Flat: AO rata-rata segitiga (v0.11 vertex AO kontrak).
                let ao = (obj.mesh.ao_at(i0) + obj.mesh.ao_at(i1) + obj.mesh.ao_at(i2)) / 3.0;
                [(rgba.0 * ao, rgba.1 * ao, rgba.2 * ao); 3]
            };
            let uv_of = |i: usize| obj.mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let fog_of = |p: Vec3| scene.fog.as_ref().map(|fg| fog_factor(fg, -p.z)).unwrap_or(0.0);
            let verts = [
                ClipVert { pos: v0, fog: fog_of(v0), world: w0, local: obj.mesh.positions[i0], uv: uv_of(i0), rgb: vert_rgb[0] },
                ClipVert { pos: v1, fog: fog_of(v1), world: w1, local: obj.mesh.positions[i1], uv: uv_of(i1), rgb: vert_rgb[1] },
                ClipVert { pos: v2, fog: fog_of(v2), world: w2, local: obj.mesh.positions[i2], uv: uv_of(i2), rgb: vert_rgb[2] },
            ];
            let dummy = ClipVert { pos: Vec3::ZERO, fog: 0.0, world: Vec3::ZERO, local: Vec3::ZERO, uv: [0.0, 0.0], rgb: (0.0, 0.0, 0.0) };
            let mut buf_a = [dummy; 8];
            let mut buf_b = [dummy; 8];
            let na = clip_plane(&verts, &mut buf_a, |p| -p.z - near);
            if na < 3 {
                continue;
            }
            let nb = clip_plane(&buf_a[..na], &mut buf_b, |p| far + p.z);
            if nb < 3 {
                continue;
            }
            let poly = &buf_b[..nb];
            let project = |v: ClipVert| {
                let p = v.pos;
                let inv_w = 1.0 / (-p.z).max(1e-6);
                (
                    (f / aspect * p.x * inv_w * 0.5 + 0.5) * w as f32,
                    (0.5 - f * p.y * inv_w * 0.5) * h as f32,
                    inv_w,
                )
            };
            let fog_rgb = scene.fog.as_ref().map(|fg| (fg.color.red(), fg.color.green(), fg.color.blue()));
            for k in 1..nb - 1 {
                let idxs = [0, k, k + 1];
                let pts = [project(poly[0]), project(poly[k]), project(poly[k + 1])];
                // Buang segitiga subpiksel jauh (jendela/dekor horizon).
                let area2 = (pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
                    - (pts[1].1 - pts[0].1) * (pts[2].0 - pts[0].0);
                if area2.abs() < 0.05 {
                    continue;
                }
                tris.push(PreparedTri {
                    pts,
                    rgba,
                    fog: fog_rgb.map(|rgb| ([poly[0].fog, poly[k].fog, poly[k + 1].fog], rgb)),
                    world: [poly[idxs[0]].world, poly[idxs[1]].world, poly[idxs[2]].world],
                    local: [poly[idxs[0]].local, poly[idxs[1]].local, poly[idxs[2]].local],
                    normal,
                    material,
                    emissive,
                    uv: [poly[idxs[0]].uv, poly[idxs[1]].uv, poly[idxs[2]].uv],
                    tex_img: if clay { -1 } else { images.iter().position(|e| match (e, so.texture, so.texture_image) {
                        (ImageRef::Mipped(t), Some(tex), _) => std::ptr::eq(*t, tex),
                        (ImageRef::Plain(t), None, Some(img)) => std::ptr::eq(*t, img),
                        _ => false,
                    }).map(|i| i as i32).unwrap_or(-1) },
                    tex_alpha: !clay
                        && (so.texture.map(|t| t.has_alpha()).unwrap_or(false)
                            || so.texture_image
                                .map(|pm| pm.data().chunks_exact(4).any(|px| px[3] < 255))
                                .unwrap_or(false)),
                    vert_rgb: [poly[idxs[0]].rgb, poly[idxs[1]].rgb, poly[idxs[2]].rgb],
                    smooth,
                });
            }
        }
    }
    stats.triangles_prepared = tris.len();

    let threads = quality.threads.clamp(1, 8).min(h.max(1) as usize);
    let shadow_buf = std::mem::take(&mut scratch.shadow_depth);
    let mut shadow_map = quality.shadows.as_ref().map(|cfg| build_shadow_map(scene, cfg, &tris, threads, shadow_buf));

    let mut depth = std::mem::take(&mut scratch.depth);
    depth.clear();
    depth.resize((w * h) as usize, 0.0);
    if threads <= 1 {
        raster_band(pixmap.data_mut(), &mut depth, w, 0, h, &tris, None, shadow_map.as_ref(), &images);
    } else {
        let band_h = h.div_ceil(threads as u32);
        let data_chunks: Vec<&mut [u8]> = pixmap
            .data_mut()
            .chunks_mut((band_h * w * 4) as usize)
            .collect();
        let depth_chunks: Vec<&mut [f32]> = depth
            .chunks_mut((band_h * w) as usize)
            .collect();
        // Binning segitiga ke band berdasarkan bbox y.
        let mut bins = std::mem::take(&mut scratch.bins);
        bins.resize_with(data_chunks.len(), Vec::new);
        for bin in bins.iter_mut() { bin.clear(); }
        for (ti, tri) in tris.iter().enumerate() {
            let lo = tri.pts[0].1.min(tri.pts[1].1).min(tri.pts[2].1).floor().max(0.0) as u32;
            let hi = tri.pts[0].1.max(tri.pts[1].1).max(tri.pts[2].1).ceil().clamp(0.0, h as f32) as u32;
            if lo >= hi { continue; }
            let b0 = (lo / band_h) as usize;
            let b1 = ((hi - 1) / band_h) as usize;
            for bin in bins.iter_mut().take(b1 + 1).skip(b0) {
                bin.push(ti as u32);
            }
        }
        std::thread::scope(|scope| {
            for (bi, (dc, zc)) in data_chunks.into_iter().zip(depth_chunks).enumerate() {
                let y0 = bi as u32 * band_h;
                let bh = band_h.min(h - y0);
                let tris_ref = &tris;
                let bin_ref = &bins[bi];
                let shadow_ref = shadow_map.as_ref();
                let images_ref = &images;
                scope.spawn(move || {
                    raster_band(dc, zc, w, y0, bh, tris_ref, Some(bin_ref), shadow_ref, images_ref);
                });
            }
        });
        scratch.bins = bins;
    }

    if quality.pass == RenderPass3D::Wire {
        draw_wire_overlay(&mut pixmap, &depth, &tris);
    }
    // Outline siluet dari depth buffer. Mask tepi dihitung dari
    // data+depth bersama (baca saja), lalu diterapkan per band:
    // identik dengan serial untuk jumlah thread berapa pun.
    let outline = scene.outline.clamp(0.0, 1.0);
    if outline > 0.001 {
        let keep = 1.0 - outline;
        let wu = w as usize;
        let hu = h as usize;
        let mut mask = std::mem::take(&mut scratch.mask);
        mask.clear();
        mask.resize(wu * hu, 0);
        {
            let data = pixmap.data();
            let edge_rows = |mask: &mut [u8], y0: usize, rows: usize| {
                for yy in 0..rows {
                    let y = y0 + yy;
                    let row = y * wu;
                    for x in 0..wu {
                        let idx = row + x;
                        if data[idx * 4 + 3] == 0 {
                            continue;
                        }
                        let d = depth[idx];
                        let thresh = d * 0.9174 - 0.0018;
                        let edge = x + 1 >= wu
                            || data[(idx + 1) * 4 + 3] == 0
                            || depth[idx + 1] < thresh
                            || y + 1 >= hu
                            || data[(idx + wu) * 4 + 3] == 0
                            || depth[idx + wu] < thresh;
                        if edge {
                            mask[yy * wu + x] = 1;
                        }
                    }
                }
            };
            if threads > 1 {
                let band_h = hu.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (bi, chunk) in mask.chunks_mut(band_h * wu).enumerate() {
                        let y0 = bi * band_h;
                        let rows = band_h.min(hu - y0);
                        scope.spawn(move || edge_rows(chunk, y0, rows));
                    }
                });
            } else {
                edge_rows(&mut mask, 0, hu);
            }
        }
        let apply_rows = |data: &mut [u8], mask: &[u8]| {
            for (i, &m) in mask.iter().enumerate() {
                if m == 1 {
                    data[i * 4] = (data[i * 4] as f32 * keep) as u8;
                    data[i * 4 + 1] = (data[i * 4 + 1] as f32 * keep) as u8;
                    data[i * 4 + 2] = (data[i * 4 + 2] as f32 * keep) as u8;
                }
            }
        };
        if threads > 1 {
            let band_h = hu.div_ceil(threads);
            let mask_ref = &mask;
            std::thread::scope(|scope| {
                for (bi, chunk) in pixmap.data_mut().chunks_mut(band_h * wu * 4).enumerate() {
                    let m = &mask_ref[bi * band_h * wu..((bi + 1) * band_h * wu).min(wu * hu)];
                    scope.spawn(move || apply_rows(chunk, m));
                }
            });
        } else {
            apply_rows(pixmap.data_mut(), &mask);
        }
        scratch.mask = mask;
    }
    if quality.fxaa {
        fxaa_lite(&mut pixmap, threads);
    }
    scratch.tris = tris;
    scratch.depth = depth;
    scratch.keys = keys;
    scratch.order = order;
    scratch.world_buf = world_buf;
    scratch.view_buf = view_buf;
    scratch.mesh_info = mesh_info;
    if let Some(sm) = shadow_map.as_mut() {
        scratch.shadow_depth = std::mem::take(&mut sm.depth);
    } else if scratch.shadow_depth.is_empty() {
        // shadow_buf tidak terpakai frame ini; kapasitasnya sudah
        // berpindah ke shadow_map=None, jadi biarkan kosong.
    }
    SCRATCH.with(|c| {
        let mut slot = c.borrow_mut();
        if slot.is_none() {
            *slot = Some(scratch);
        }
    });
    (pixmap, stats)
}

/// Tepi segitiga terlihat di atas clay gelap: sampel sepanjang tepi,
/// gambar hanya bila depth di piksel itu cocok dengan depth tepi
/// (hidden-line aproksimasi, cukup untuk QA topologi).
fn draw_wire_overlay(pixmap: &mut Pixmap, depth: &[f32], tris: &[PreparedTri]) {
    let (w, h) = (pixmap.width() as i32, pixmap.height() as i32);
    // Gelapkan clay agar garis terbaca.
    for px in pixmap.data_mut().chunks_exact_mut(4) {
        if px[3] > 0 {
            px[0] = (px[0] as f32 * 0.45) as u8;
            px[1] = (px[1] as f32 * 0.45) as u8;
            px[2] = (px[2] as f32 * 0.5) as u8;
        }
    }
    let data = pixmap.data_mut();
    for tri in tris {
        if tri.rgba.3 < 0.5 { continue; }
        for e in 0..3 {
            let (a, b) = (tri.pts[e], tri.pts[(e + 1) % 3]);
            let steps = ((b.0 - a.0).abs().max((b.1 - a.1).abs())).ceil() as i32;
            if steps < 1 || steps > 8192 { continue; }
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let x = (a.0 + (b.0 - a.0) * t).round() as i32;
                let y = (a.1 + (b.1 - a.1) * t).round() as i32;
                if x < 0 || y < 0 || x >= w || y >= h { continue; }
                let idx = (y * w + x) as usize;
                let iw = a.2 + (b.2 - a.2) * t;
                // depth = inv_w; tepi terlihat bila tidak tertutup
                // permukaan yang jelas lebih dekat.
                if depth[idx] > iw * 1.02 + 0.002 { continue; }
                data[idx * 4] = 240;
                data[idx * 4 + 1] = 180;
                data[idx * 4 + 2] = 110;
                data[idx * 4 + 3] = 255;
            }
        }
    }
}

/// Pengukuran frame ala capture QA: luma rata-rata/deviasi/persentil,
/// persen piksel gelap (semua kanal <=2) dan putih (>=253), cakupan
/// alpha. Angka, bukan kesan — untuk menolak frame kosong/terbakar.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameMeasure3D {
    pub mean_luma: f32,
    pub luma_deviation: f32,
    pub p1: f32,
    pub p50: f32,
    pub p99: f32,
    pub dark_pct: f32,
    pub white_pct: f32,
    pub coverage_pct: f32,
}

pub fn measure_pixmap(pm: &Pixmap) -> FrameMeasure3D {
    let data = pm.data();
    let n = (data.len() / 4).max(1);
    let mut hist = [0u64; 256];
    let (mut sum, mut dark, mut white, mut covered) = (0f64, 0u64, 0u64, 0u64);
    for px in data.chunks_exact(4) {
        let l = (px[0] as f32 * 0.3 + px[1] as f32 * 0.6 + px[2] as f32 * 0.1).round() as usize;
        hist[l.min(255)] += 1;
        sum += l as f64;
        if px[0] <= 2 && px[1] <= 2 && px[2] <= 2 { dark += 1; }
        if px[0] >= 253 && px[1] >= 253 && px[2] >= 253 { white += 1; }
        if px[3] > 0 { covered += 1; }
    }
    let mean = sum / n as f64;
    let var: f64 = hist.iter().enumerate()
        .map(|(l, &c)| c as f64 * (l as f64 - mean).powi(2)).sum::<f64>() / n as f64;
    let pct = |q: f64| {
        let target = (n as f64 * q) as u64;
        let mut acc = 0u64;
        for (l, &c) in hist.iter().enumerate() {
            acc += c;
            if acc > target { return l as f32; }
        }
        255.0
    };
    FrameMeasure3D {
        mean_luma: mean as f32,
        luma_deviation: var.sqrt() as f32,
        p1: pct(0.01), p50: pct(0.50), p99: pct(0.99),
        dark_pct: dark as f32 / n as f32 * 100.0,
        white_pct: white as f32 / n as f32 * 100.0,
        coverage_pct: covered as f32 / n as f32 * 100.0,
    }
}

/// Siluet kecil: perkecil frame ke lebar `width_px` (mis. 180) sebagai
/// hitam di atas putih dari alpha+luma. Kalau subjek tidak terbaca di
/// ukuran ini, bentuknya belum bekerja — cek sebelum detail.
pub fn silhouette_pixmap(pm: &Pixmap, width_px: u32) -> Pixmap {
    let (sw, sh) = (pm.width().max(1), pm.height().max(1));
    let tw = width_px.clamp(8, sw);
    let th = ((sh as f32 * tw as f32 / sw as f32).round() as u32).max(1);
    let mut out = Pixmap::new(tw, th).expect("silhouette pixmap");
    let src = pm.data();
    for y in 0..th {
        for x in 0..tw {
            // Rata-rata blok sumber (box) agar tidak aliasing titik.
            let (x0, x1) = (x * sw / tw, ((x + 1) * sw / tw).max(x * sw / tw + 1));
            let (y0, y1) = (y * sh / th, ((y + 1) * sh / th).max(y * sh / th + 1));
            let (mut acc, mut cnt) = (0f32, 0f32);
            for sy in y0..y1.min(sh) {
                for sx in x0..x1.min(sw) {
                    let o = ((sy * sw + sx) * 4) as usize;
                    let luma = src[o] as f32 * 0.3 + src[o + 1] as f32 * 0.6 + src[o + 2] as f32 * 0.1;
                    acc += (src[o + 3] as f32 / 255.0) * (1.0 - luma / 255.0);
                    cnt += 1.0;
                }
            }
            let v = (255.0 * (1.0 - (acc / cnt.max(1.0)).clamp(0.0, 1.0))) as u8;
            let o = ((y * tw + x) * 4) as usize;
            out.data_mut()[o..o + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    out
}

/// QA scene sebelum render: dimensi dunia, offset lantai (y minimum),
/// jumlah segitiga, dan fraksi vertex terproyeksi di dalam frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneQa3D {
    pub size: Vec3,
    pub floor_offset: f32,
    pub triangles: usize,
    pub vertices_in_frame_pct: f32,
}

pub fn scene_qa(scene: &Scene3D, objects: &[StyledObject3D], width: u32, height: u32) -> SceneQa3D {
    let cam = &scene.camera;
    let view = Mat4::look_at(cam.position, cam.target, cam.up);
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let f = 1.0 / (cam.fov_y_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
    let (mut lo, mut hi) = (Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
                            Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY));
    let (mut tris, mut inside, mut total) = (0usize, 0usize, 0usize);
    for so in objects {
        tris += so.object.mesh.indices.len();
        let model = so.object.transform.matrix();
        for &p in &so.object.mesh.positions {
            let wp = if so.billboard { so.object.transform.position } else { model.transform_point(p) };
            lo.x = lo.x.min(wp.x); lo.y = lo.y.min(wp.y); lo.z = lo.z.min(wp.z);
            hi.x = hi.x.max(wp.x); hi.y = hi.y.max(wp.y); hi.z = hi.z.max(wp.z);
            let v = view.transform_point(wp);
            total += 1;
            if v.z < -cam.near.max(1e-3) {
                let sx = f / aspect * v.x / -v.z * 0.5 + 0.5;
                let sy = 0.5 - f * v.y / -v.z * 0.5;
                if (0.0..=1.0).contains(&sx) && (0.0..=1.0).contains(&sy) { inside += 1; }
            }
        }
    }
    if total == 0 { return SceneQa3D::default(); }
    SceneQa3D {
        size: hi - lo,
        floor_offset: lo.y,
        triangles: tris,
        vertices_in_frame_pct: inside as f32 / total as f32 * 100.0,
    }
}


impl Canvas {
    /// Gambar scene 3D bergaya (material/billboard/kualitas) ke viewport.
    pub fn draw_scene3d_styled(
        &mut self,
        scene: &Scene3D,
        viewport: (f32, f32, f32, f32),
        objects: &[StyledObject3D],
        quality: &Quality3D,
    ) {
        let (x, y, vw, vh) = viewport;
        if vw <= 0.0 || vh <= 0.0 {
            return;
        }
        let pm = render_scene3d_styled(scene, objects, quality, vw.round() as u32, vh.round() as u32);
        let transform = self
            .state
            .transform
            .pre_concat(Transform::from_translate(x, y))
            .pre_concat(Transform::from_scale(vw / pm.width() as f32, vh / pm.height() as f32));
        let paint = PixmapPaint {
            opacity: self.state.alpha.clamp(0.0, 1.0),
            quality: tiny_skia::FilterQuality::Bilinear,
            ..Default::default()
        };
        self.pixmap.draw_pixmap(0, 0, pm.as_ref(), &paint, transform, self.state.mask.as_ref());
    }
}

impl Canvas {
    /// Gambar scene 3D ke rect viewport `(x, y, w, h)` ruang canvas saat ini.
    /// Menghormati transform/mask/alpha aktif (kamera 2D, grup, clip) karena
    /// di-composite sebagai Pixmap, persis pola `draw_text_pixmap`.
    pub fn draw_scene3d(
        &mut self,
        scene: &Scene3D,
        viewport: (f32, f32, f32, f32),
        objects: &[Object3D],
    ) {
        let (x, y, vw, vh) = viewport;
        if vw <= 0.0 || vh <= 0.0 {
            return;
        }
        let pm = render_scene3d_pixmap(scene, objects, vw.round() as u32, vh.round() as u32);
        let transform = self
            .state
            .transform
            .pre_concat(Transform::from_translate(x, y))
            .pre_concat(Transform::from_scale(
                vw / pm.width() as f32,
                vh / pm.height() as f32,
            ));
        let paint = PixmapPaint {
            opacity: self.state.alpha.clamp(0.0, 1.0),
            quality: tiny_skia::FilterQuality::Bilinear,
            ..Default::default()
        };
        self.pixmap
            .draw_pixmap(0, 0, pm.as_ref(), &paint, transform, self.state.mask.as_ref());
    }
}

// ---------- Test piksel ----------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fallback_font;

    fn px(pm: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let o = ((y * pm.width() + x) * 4) as usize;
        [pm.data()[o], pm.data()[o + 1], pm.data()[o + 2], pm.data()[o + 3]]
    }

    fn scene_cam(pos: Vec3) -> Scene3D {
        Scene3D::new(Camera3D::new(pos, Vec3::ZERO))
    }

    #[test]
    fn kubus_terlihat_dan_sudut_transparan() {
        let cube = Mesh3D::cube(
            2.0,
            [
                rgb(220, 40, 40), // +Z depan
                rgb(40, 40, 220),
                rgb(40, 200, 40),
                rgb(200, 200, 40),
                rgb(200, 40, 200),
                rgb(40, 200, 200),
            ],
        );
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        scene.light = Light3D { direction: Vec3::new(0.0, 0.0, 1.0), ambient: 0.3, ..Default::default() };
        let pm = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&cube, Transform3D::identity())],
            200,
            200,
        );
        let center = px(&pm, 100, 100);
        assert_eq!(center[3], 255, "tengah kubus opak: {center:?}");
        assert!(center[0] > 150 && center[1] < 80 && center[2] < 80,
                "muka depan merah ter-shading: {center:?}");
        assert_eq!(px(&pm, 2, 2), [0, 0, 0, 0], "sudut transparan (background None)");
    }

    #[test]
    fn z_order_tidak_tergantung_urutan_objek() {
        let red = Mesh3D::cube_solid(2.0, rgb(220, 40, 40));
        let blue = Mesh3D::cube_solid(2.0, rgb(40, 40, 220));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 8.0));
        let near_red = Object3D::new(&red, Transform3D::at(0.0, 0.0, 1.5));
        let far_blue = Object3D::new(&blue, Transform3D::at(0.0, 0.0, -1.5));
        let a = render_scene3d_pixmap(&scene, &[near_red, far_blue], 160, 160);
        let b = render_scene3d_pixmap(&scene, &[far_blue, near_red], 160, 160);
        assert_eq!(a.data(), b.data(), "z-buffer: urutan gambar tidak mengubah hasil");
        let center = px(&a, 80, 80);
        assert!(center[0] > center[2], "kubus merah dekat menang: {center:?}");
    }

    #[test]
    fn backface_cull_dan_dua_sisi() {
        // Quad menghadap +Z; kamera di +Z melihatnya, diputar 180° membelakangi.
        let quad = Mesh3D::quad(2.0, 2.0, rgb(240, 200, 60));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        let front = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&quad, Transform3D::identity())],
            120, 120,
        );
        assert_eq!(px(&front, 60, 60)[3], 255, "muka depan terlihat");

        let turned = Transform3D::identity().rotated(0.0, 180.0, 0.0);
        let back = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&quad, turned)],
            120, 120,
        );
        assert_eq!(px(&back, 60, 60)[3], 0, "backface ter-cull");

        let mut two_sided = scene.clone();
        two_sided.cull_backfaces = false;
        let both = render_scene3d_pixmap(
            &two_sided,
            &[Object3D::new(&quad, turned)],
            120, 120,
        );
        assert_eq!(px(&both, 60, 60)[3], 255, "cull mati = bidang dua sisi");
    }

    #[test]
    fn near_clip_tidak_crash_dan_belakang_kamera_kosong() {
        let cube = Mesh3D::cube_solid(3.0, rgb(80, 180, 240));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        // Balok panjang di samping kamera, memanjang melewati bidang near
        // sampai ke belakang kamera: hasil clip tetap tergambar, tidak
        // meledak membalik layar. (Kamera persis di dalam kubus dengan
        // culling memang kosong — semua muka membelakangi kamera.)
        let pm = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(
                &Mesh3D::cube_solid(1.6, rgb(80, 180, 240)),
                Transform3D::at(0.9, 0.0, 3.0).scaled(1.0, 1.0, 4.0),
            )],
            160, 160,
        );
        let opaque = pm.data().chunks_exact(4).filter(|p| p[3] == 255).count();
        assert!(opaque > 500, "hasil clip near tetap tergambar: {opaque} piksel");
        assert_eq!(px(&pm, 130, 80)[3], 255, "sisi balok dekat kamera terlihat");
        // Kubus sepenuhnya di belakang kamera: tidak ada piksel, tidak panic.
        let behind = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&cube, Transform3D::at(0.0, 0.0, 12.0))],
            160, 160,
        );
        assert!(behind.data().iter().all(|&b| b == 0), "di belakang kamera kosong");
        // Kubus tepat di posisi kamera.
        let _ = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&cube, Transform3D::at(0.0, 0.0, 5.0))],
            64, 64,
        );
    }

    #[test]
    fn orbit_yaw_180_melihat_sisi_berlawanan() {
        let cube = Mesh3D::cube(
            2.0,
            [
                rgb(220, 40, 40), // +Z
                rgb(40, 40, 220), // −Z
                rgb(40, 200, 40),
                rgb(200, 200, 40),
                rgb(200, 40, 200),
                rgb(40, 200, 200),
            ],
        );
        let light = Light3D { direction: Vec3::new(0.0, 1.0, 0.0), ambient: 0.6, ..Default::default() };
        let mut s0 = Scene3D::new(Camera3D::orbit(Vec3::ZERO, 6.0, 0.0, 0.0));
        s0.light = light;
        let mut s1 = Scene3D::new(Camera3D::orbit(Vec3::ZERO, 6.0, 180.0, 0.0));
        s1.light = light;
        let obj = [Object3D::new(&cube, Transform3D::identity())];
        let front = px(&render_scene3d_pixmap(&s0, &obj, 160, 160), 80, 80);
        let back = px(&render_scene3d_pixmap(&s1, &obj, 160, 160), 80, 80);
        assert!(front[0] > front[2], "yaw 0 muka +Z merah: {front:?}");
        assert!(back[2] > back[0], "yaw 180 muka −Z biru: {back:?}");
        // Posisi orbit: yaw 90 = kamera di +X.
        let cam = Camera3D::orbit(Vec3::ZERO, 6.0, 90.0, 0.0);
        assert!((cam.position.x - 6.0).abs() < 1e-4 && cam.position.z.abs() < 1e-4);
    }

    #[test]
    fn shading_lambert_dan_ambient() {
        // Quad menghadap kamera; cahaya sejajar normal = terang penuh,
        // cahaya tegak lurus = hanya ambient (tidak hitam pekat).
        let quad = Mesh3D::quad(2.0, 2.0, rgb(200, 200, 200));
        let obj = [Object3D::new(&quad, Transform3D::identity())];
        let mut lit = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        lit.light = Light3D { direction: Vec3::new(0.0, 0.0, 1.0), ambient: 0.25, ..Default::default() };
        let mut dim = lit.clone();
        dim.light.direction = Vec3::new(1.0, 0.0, 0.0);
        let a = px(&render_scene3d_pixmap(&lit, &obj, 120, 120), 60, 60);
        let b = px(&render_scene3d_pixmap(&dim, &obj, 120, 120), 60, 60);
        assert!(a[0] > 190, "menghadap cahaya terang: {a:?}");
        assert!(b[0] > 20 && b[0] < 90, "ambient saja, tidak hitam: {b:?}");
    }

    #[test]
    fn perspektif_lebih_dekat_lebih_besar() {
        let cube = Mesh3D::cube_solid(1.0, rgb(240, 240, 240));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 10.0));
        let count = |z: f32| {
            let pm = render_scene3d_pixmap(
                &scene,
                &[Object3D::new(&cube, Transform3D::at(0.0, 0.0, z))],
                200, 200,
            );
            pm.data().chunks_exact(4).filter(|p| p[3] == 255).count()
        };
        assert!(count(6.0) > count(0.0) * 2, "perspektif, bukan ortografik");
    }

    #[test]
    fn mat4_dan_vec3_dasar() {
        // Ry(90°): +Z -> +X. from_trs menerapkan translasi terakhir.
        let p = Mat4::rotation_y(90.0).transform_point(Vec3::new(0.0, 0.0, 1.0));
        assert!((p.x - 1.0).abs() < 1e-5 && p.z.abs() < 1e-5, "{p:?}");
        let m = Transform3D::at(1.0, 2.0, 3.0).rotated(0.0, 90.0, 0.0).matrix();
        let q = m.transform_point(Vec3::new(0.0, 0.0, 1.0));
        assert!((q.x - 2.0).abs() < 1e-5 && (q.y - 2.0).abs() < 1e-5 && (q.z - 3.0).abs() < 1e-5);
        assert_eq!(Vec3::new(1.0, 0.0, 0.0).cross(Vec3::Y), Vec3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn canvas_draw_scene3d_hormati_grup_dan_clip() {
        let font = fallback_font().expect("font sistem untuk test canvas");
        let cube = Mesh3D::cube_solid(2.4, rgb(255, 255, 255));
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        scene.light = Light3D { direction: Vec3::new(0.0, 0.0, 1.0), ambient: 1.0, ..Default::default() };

        // Grup opacity 0.5 di atas hitam -> abu ~127 di tengah.
        let mut c = Canvas::new(120, 120, rgb(0, 0, 0), font.clone());
        c.group("setengah", 0.5, |c| {
            c.draw_scene3d(&scene, (0.0, 0.0, 120.0, 120.0),
                           &[Object3D::new(&cube, Transform3D::identity())]);
        });
        let o = ((60 * 120 + 60) * 4) as usize;
        let center = c.pixmap.data()[o];
        assert!((100..=160).contains(&center), "alpha grup dihormati: {center}");

        // Clip lingkaran: sudut tetap latar, tengah tergambar.
        let mut c = Canvas::new(120, 120, rgb(10, 20, 30), font);
        c.save();
        c.clip_circle(60.0, 60.0, 30.0);
        c.draw_scene3d(&scene, (0.0, 0.0, 120.0, 120.0),
                       &[Object3D::new(&cube, Transform3D::identity())]);
        c.restore();
        assert_eq!(&c.pixmap.data()[0..3], &[10, 20, 30], "di luar clip = latar");
        let o = ((60 * 120 + 60) * 4) as usize;
        assert!(c.pixmap.data()[o] > 200, "di dalam clip tergambar");
    }

    #[test]
    fn fog_per_vertex_gradasi_tanpa_belah_diagonal() {
        // Bidang jalan panjang: dekat gelap, jauh ter-fog terang, dan kiri/
        // kanan pada baris yang sama mirip (fog per-muka akan membelah
        // diagonal segitiga raksasa jadi dua warna kontras).
        let road = Mesh3D::plane_rect(10.0, 90.0, rgb(40, 42, 54));
        let mut scene = Scene3D::new(Camera3D::new(
            Vec3::new(0.0, 3.5, 8.0),
            Vec3::new(0.0, 0.0, -25.0),
        ));
        scene.fog = Some(Fog3D { color: rgb(245, 220, 190), start: 8.0, end: 42.0 });
        let pm = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&road, Transform3D::at(0.0, 0.0, -35.0))],
            200, 200,
        );
        let near = px(&pm, 100, 190);
        let far = px(&pm, 100, 92);
        assert!(far[0] > near[0] + 80, "jauh ter-fog terang: near {near:?} far {far:?}");
        let left = px(&pm, 55, 120);
        let right = px(&pm, 145, 120);
        assert!(
            (left[0] as i32 - right[0] as i32).abs() < 45,
            "tanpa belah diagonal: kiri {left:?} kanan {right:?}"
        );
    }

    #[test]
    fn outline_siluet_menggelapkan_tepi() {
        let cube = Mesh3D::cube_solid(2.0, rgb(230, 230, 230));
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        scene.light = Light3D { direction: Vec3::new(0.0, 0.0, 1.0), ambient: 1.0, ..Default::default() };
        let obj = [Object3D::new(&cube, Transform3D::identity())];
        let plain = render_scene3d_pixmap(&scene, &obj, 160, 160);
        scene.outline = 0.85;
        let outlined = render_scene3d_pixmap(&scene, &obj, 160, 160);
        // Pusat sama terang; piksel tepi kanan kubus jauh lebih gelap.
        assert_eq!(px(&plain, 80, 80), px(&outlined, 80, 80));
        let mut edge_x = 159;
        while px(&plain, edge_x, 80)[3] == 0 {
            edge_x -= 1;
        }
        assert!(
            px(&outlined, edge_x, 80)[0] < px(&plain, edge_x, 80)[0] / 2,
            "tepi ter-outline: plain {:?} outlined {:?}",
            px(&plain, edge_x, 80),
            px(&outlined, edge_x, 80)
        );
    }

    #[test]
    fn silinder_terlihat_dan_lebar_sesuai_diameter() {
        let cyl = Mesh3D::cylinder(1.0, 2.4, 18, rgb(90, 170, 220));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        let pm = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&cyl, Transform3D::identity())],
            160, 160,
        );
        assert_eq!(px(&pm, 80, 80)[3], 255, "tengah silinder opak");
        let row_opaque = (0..160).filter(|&x| px(&pm, x, 80)[3] == 255).count();
        // Diameter 2 pada jarak 6, fov 45: lebar layar ~ 2*2.414/6*80 ≈ 64.
        assert!((52..=76).contains(&row_opaque), "lebar silinder {row_opaque} piksel");
        assert_eq!(px(&pm, 80, 4)[3], 0, "di atas silinder transparan");
    }

    #[test]
    fn ssaa_menghasilkan_pixmap_lebih_besar() {
        let cube = Mesh3D::cube_solid(2.0, rgb(240, 120, 60));
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        scene.ssaa = 2;
        let pm = render_scene3d_pixmap(
            &scene,
            &[Object3D::new(&cube, Transform3D::identity())],
            100, 80,
        );
        assert_eq!((pm.width(), pm.height()), (200, 160));
        assert_eq!(px(&pm, 100, 80)[3], 255);
    }
    #[test]
    fn tekstur_checker_dan_specular_terlihat() {
        let ground = Mesh3D::plane_rect(12.0, 12.0, rgb(220, 220, 220));
        let scene = Scene3D::new(Camera3D::new(Vec3::new(0.0, 6.0, 6.0), Vec3::ZERO));
        let plain = render_scene3d_pixmap(&scene, &[Object3D::new(&ground, Transform3D::identity())], 160, 160);
        let styled = [StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))
            .with_material(Material3D::textured(Texture3D::Checker, 1.0))];
        let check = render_scene3d_styled(&scene, &styled, &Quality3D::default(), 160, 160);
        assert_ne!(plain.data(), check.data(), "checker mengubah piksel");
        // Specular: bola-ish kubus glossy lebih terang di titik highlight.
        let cube = Mesh3D::cube_solid(2.0, rgb(120, 120, 140));
        let mut s2 = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        s2.light = Light3D { direction: Vec3::new(0.3, 0.5, 1.0), ambient: 0.2, ..Default::default() };
        let matte = render_scene3d_pixmap(&s2, &[Object3D::new(&cube, Transform3D::identity())], 160, 160);
        let glossy = render_scene3d_styled(&s2,
            &[StyledObject3D::new(Object3D::new(&cube, Transform3D::identity()))
                .with_material(Material3D::glossy(0.9, 40.0))],
            &Quality3D::default(), 160, 160);
        let max_of = |pm: &Pixmap| pm.data().chunks_exact(4).map(|p| p[0]).max().unwrap();
        assert!(max_of(&glossy) > max_of(&matte) + 30, "highlight specular muncul");
    }


    #[test]
    fn ground_checker_halus_dan_contact_shadow_lembut_gemini() {
        // Rumus Gemini: beda luminansi tepat 8%, fade fog ke 1.
        assert_eq!(subtle_ground_factor(0.2, 0.2, 0.0), 1.0);
        assert!((subtle_ground_factor(1.2, 0.2, 0.0) - 0.92).abs() < 1e-6);
        assert_eq!(subtle_ground_factor(1.2, 0.2, 1.0), 1.0);
        // Falloff kuadratik: pusat 1, tepi 0, monoton turun.
        assert_eq!(soft_contact_shadow_alpha(0.0, 0.0), 1.0);
        assert_eq!(soft_contact_shadow_alpha(1.0, 0.0), 0.0);
        assert_eq!(soft_contact_shadow_alpha(0.9, 0.9), 0.0);
        let mid = soft_contact_shadow_alpha(0.5, 0.0);
        assert!((mid - 0.5625).abs() < 1e-6, "mid {mid}");
        assert!(soft_contact_shadow_alpha(0.9, 0.0) < 0.04, "tepi nyaris nol, tanpa pinggiran tajam");

        // Render: tanah ground-checker berubah halus saja (tidak
        // sekeras Checker lama), contact shadow menggelapkan pusat
        // jauh lebih kuat daripada tepinya.
        let ground = Mesh3D::plane_rect(16.0, 16.0, rgb(210, 210, 210));
        let decal = Mesh3D::plane_rect(2.0, 2.0, Color::from_rgba(0.05, 0.06, 0.05, 0.85).unwrap());
        let scene = Scene3D::new(Camera3D::new(Vec3::new(0.0, 7.0, 8.0), Vec3::ZERO));
        let plain = render_scene3d_styled(&scene,
            &[StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))],
            &Quality3D::default(), 200, 200);
        let halus = render_scene3d_styled(&scene,
            &[StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))
                .with_material(Material3D::ground_checker(1.0))],
            &Quality3D::default(), 200, 200);
        let keras = render_scene3d_styled(&scene,
            &[StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))
                .with_material(Material3D::textured(Texture3D::Checker, 1.0))],
            &Quality3D::default(), 200, 200);
        let max_diff = |a: &Pixmap, b: &Pixmap| a.data().chunks_exact(4).zip(b.data().chunks_exact(4))
            .map(|(x, y)| (x[0] as i32 - y[0] as i32).abs()).max().unwrap();
        assert!(max_diff(&plain, &halus) <= 20, "ground halus maks {}", max_diff(&plain, &halus));
        assert!(max_diff(&plain, &keras) > max_diff(&plain, &halus) * 2, "checker lama jauh lebih keras");

        let with_decal = render_scene3d_styled(&scene, &[
            StyledObject3D::new(Object3D::new(&ground, Transform3D::identity())),
            StyledObject3D::new(Object3D::new(&decal, Transform3D::at(0.0, 0.02, 0.0).scaled(1.6, 1.0, 1.1)))
                .with_material(Material3D::contact_shadow(1.0)),
        ], &Quality3D::default(), 200, 200);
        // Pusat layar (decal) gelap kuat; jauh dari decal sama persis.
        let center_drop = plain.data()[((100 * 200 + 100) * 4) as usize] as i32
            - with_decal.data()[((100 * 200 + 100) * 4) as usize] as i32;
        assert!(center_drop > 60, "pusat contact shadow menggelap {center_drop}");
        assert_eq!(px(&plain, 8, 190), px(&with_decal, 8, 190), "di luar decal tidak berubah");
    }

    #[test]
    fn shadow_map_menggelapkan_tanah_di_bawah_objek() {
        let ground = Mesh3D::plane_rect(20.0, 20.0, rgb(200, 200, 200));
        let cube = Mesh3D::cube_solid(2.0, rgb(220, 80, 60));
        let mut scene = Scene3D::new(Camera3D::new(Vec3::new(0.0, 7.0, 9.0), Vec3::ZERO));
        scene.light = Light3D { direction: Vec3::new(0.0, 1.0, 0.25), ambient: 0.45, ..Default::default() };
        let objs = [
            StyledObject3D::new(Object3D::new(&ground, Transform3D::identity())),
            StyledObject3D::new(Object3D::new(&cube, Transform3D::at(0.0, 1.6, 0.0))),
        ];
        let no_shadow = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 200, 200);
        let mut q = Quality3D::default();
        q.shadows = Some(Shadow3D { size: 512, extent: 12.0, strength: 0.7, bias: 0.08 });
        let shadow = render_scene3d_styled(&scene, &objs, &q, 200, 200);
        // Tanah tepat di bawah kubus (sedikit ke arah berlawanan cahaya)
        // harus lebih gelap dengan shadow-map; tanah jauh sama.
        let darkened = no_shadow.data().chunks_exact(4).zip(shadow.data().chunks_exact(4))
            .filter(|(a, b)| (a[0] as i32 - b[0] as i32) > 25).count();
        assert!(darkened > 200, "area bayangan nyata: {darkened} piksel menggelap");
    }

    #[test]
    fn shadow_bias_slope_dan_offset_texel() {
        // Rumus bersama CPU/GPU: grazing bias 4x, frontal 1x.
        assert_eq!(Shadow3D::slope_bias_scale(1.0), 1.0);
        assert_eq!(Shadow3D::slope_bias_scale(0.0), 4.0);
        assert!(Shadow3D::slope_bias_scale(0.5) > Shadow3D::slope_bias_scale(0.9));
        // Offset mengikuti texel: extent kecil tidak lagi 0,06 tetap.
        let kecil = Shadow3D { size: 1024, extent: 1.3, strength: 0.5, bias: 0.02 };
        let besar = Shadow3D { size: 1024, extent: 30.0, strength: 0.5, bias: 0.18 };
        assert!(kecil.normal_offset() < 0.01, "{}", kecil.normal_offset());
        assert!(besar.normal_offset() > 0.05, "{}", besar.normal_offset());
    }

    #[test]
    fn shadow_acne_muka_grazing_minim() {
        // Lantai miring menghadap cahaya grazing: tanpa objek lain,
        // shadow-map tidak boleh menggelapkan dirinya sendiri (acne).
        let ground = Mesh3D::plane_rect(24.0, 24.0, rgb(210, 210, 210));
        let mut scene = Scene3D::new(Camera3D::new(Vec3::new(0.0, 9.0, 11.0), Vec3::ZERO));
        scene.light = Light3D { direction: Vec3::new(0.85, 0.35, 0.2), ambient: 0.5, ..Default::default() };
        let objs = [StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))];
        let plain = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 200, 200);
        let mut q = Quality3D::default();
        q.shadows = Some(Shadow3D { size: 512, extent: 14.0, strength: 0.8, bias: 0.05 });
        let shadow = render_scene3d_styled(&scene, &objs, &q, 200, 200);
        let acne = plain.data().chunks_exact(4).zip(shadow.data().chunks_exact(4))
            .filter(|(a, b)| a[3] > 0 && (a[0] as i32 - b[0] as i32) > 25).count();
        assert!(acne < 40, "piksel acne {acne}");
    }

    #[test]
    fn billboard_softdisc_alpha_radial_dan_threads_sama() {
        let disc = Mesh3D::quad(1.0, 1.0, crate::rgba(240, 240, 255, 200));
        let scene = scene_cam(Vec3::new(3.0, 2.0, 6.0));
        let objs = [StyledObject3D::new(
            Object3D::new(&disc, Transform3D::at(0.0, 0.0, 0.0).scaled(3.0, 3.0, 1.0)),
        ).with_material(Material3D::textured(Texture3D::SoftDisc, 1.0)).billboard()];
        let one = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 160, 160);
        let mut q = Quality3D::default();
        q.threads = 4;
        let four = render_scene3d_styled(&scene, &objs, &q, 160, 160);
        assert_eq!(one.data(), four.data(), "band thread hasil identik");
        assert!(px(&one, 80, 80)[3] > 100, "tengah disc pekat");
        assert_eq!(px(&one, 4, 4)[3], 0, "sudut disc transparan");
    }

    #[test]
    fn frustum_cull_dan_stats() {
        let cube = Mesh3D::cube_solid(1.0, rgb(200, 100, 80));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        let objs = [
            StyledObject3D::new(Object3D::new(&cube, Transform3D::identity())),
            StyledObject3D::new(Object3D::new(&cube, Transform3D::at(100.0, 0.0, -10.0))),
            StyledObject3D::new(Object3D::new(&cube, Transform3D::at(0.0, 0.0, 50.0))),
        ];
        let (_pm, stats) = render_scene3d_styled_stats(&scene, &objs, &Quality3D::default(), 120, 120);
        assert_eq!(stats.objects, 3);
        assert_eq!(stats.objects_culled, 2, "di luar frustum + di belakang kamera ter-cull");
        assert!(stats.triangles_prepared > 0);
    }

    #[test]
    fn fxaa_menghaluskan_tepi() {
        let cube = Mesh3D::cube_solid(2.0, rgb(240, 240, 240));
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        scene.background = Some(rgb(0, 0, 0));
        let objs = [StyledObject3D::new(Object3D::new(&cube, Transform3D::identity()))];
        let raw = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 160, 160);
        let mut q = Quality3D::default();
        q.fxaa = true;
        let smooth = render_scene3d_styled(&scene, &objs, &q, 160, 160);
        assert_ne!(raw.data(), smooth.data(), "fxaa mengubah tepi");
        assert_eq!(px(&raw, 80, 80), px(&smooth, 80, 80), "interior datar tak berubah");
    }
    #[test]
    fn sphere_pole_tanpa_degenerate() {
        for (ws, hs) in [(24, 16), (256, 192), (4, 3)] {
            let m = Mesh3D::sphere(1.0, ws, hs, rgb(255, 255, 255));
            let a = m.audit();
            assert_eq!(a.degenerate_triangles, 0, "{ws}x{hs}: {a:?}");
            assert!(a.signed_volume > 1.5, "winding keluar, volume positif: {}", a.signed_volume);
            assert_eq!(m.uvs.len(), m.positions.len());
            assert_eq!(m.normals.len(), m.positions.len());
        }
    }
    #[test]
    fn sphere_cone_dan_point_light() {
        let sphere = Mesh3D::sphere(1.0, 24, 16, rgb(220, 160, 90));
        let cone = Mesh3D::cone(1.0, 2.4, 18, rgb(70, 140, 80));
        let scene = scene_cam(Vec3::new(0.0, 0.5, 6.0));
        let pm = render_scene3d_pixmap(&scene, &[
            Object3D::new(&sphere, Transform3D::at(-1.2, 0.0, 0.0)),
            Object3D::new(&cone, Transform3D::at(1.2, 0.0, 0.0)),
        ], 200, 160);
        assert_eq!(px(&pm, 62, 80)[3], 255, "bola terlihat");
        assert_eq!(px(&pm, 138, 80)[3], 255, "kerucut terlihat");
        // Point light dekat mengangkat kecerahan muka yang membelakangi matahari.
        let cube = Mesh3D::cube_solid(2.0, rgb(200, 200, 200));
        let mut dark = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        dark.light = Light3D { direction: Vec3::new(0.0, 0.0, -1.0), ambient: 0.1, ..Default::default() };
        let objs = [StyledObject3D::new(Object3D::new(&cube, Transform3D::identity()))];
        let before = render_scene3d_styled(&dark, &objs, &Quality3D::default(), 160, 160);
        let mut q = Quality3D::default();
        q.point_lights.push(PointLight3D {
            position: Vec3::new(0.0, 0.0, 3.0), color: rgb(255, 190, 120),
            radius: 4.0, intensity: 1.2,
        });
        let after = render_scene3d_styled(&dark, &objs, &q, 160, 160);
        assert!(px(&after, 80, 80)[0] > px(&before, 80, 80)[0] + 40,
                "point light menerangi: {:?} -> {:?}", px(&before, 80, 80), px(&after, 80, 80));
    }
    #[test]
    fn obj_parse_uv_normal_negatif_dan_error() {
        let obj = "# kubus mini satu muka quad + segitiga
v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1 4/4/1
f -4/-4/1 -2/-2/1 -1/-1/1
";
        let mesh = Mesh3D::from_obj_str(obj, rgb(255, 255, 255)).unwrap();
        assert_eq!(mesh.indices.len(), 3, "quad fan 2 + segitiga 1");
        assert_eq!(mesh.uvs.len(), mesh.positions.len());
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert!(Mesh3D::from_obj_str("v 0 0 0\nf 1 2 3\n", rgb(0, 0, 0)).is_err());
        assert!(Mesh3D::from_obj_str("# kosong\n", rgb(0, 0, 0)).is_err());
    }

    #[test]
    fn tekstur_gambar_uv_dan_smooth_sphere() {
        // Tekstur checker 2x2 merah/biru.
        let mut tex = Pixmap::new(2, 2).unwrap();
        tex.data_mut().copy_from_slice(&[
            255, 0, 0, 255, 0, 0, 255, 255,
            0, 0, 255, 255, 255, 0, 0, 255,
        ]);
        let quad = Mesh3D::quad(2.0, 2.0, rgb(255, 255, 255));
        let mut scene = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        scene.light = Light3D { direction: Vec3::new(0.0, 0.0, 1.0), ambient: 1.0, ..Default::default() };
        let objs = [StyledObject3D::new(Object3D::new(&quad, Transform3D::identity()))
            .with_texture_image(&tex)];
        let pm = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 160, 160);
        let has_red = pm.data().chunks_exact(4).any(|p| p[0] > 180 && p[2] < 80);
        let has_blue = pm.data().chunks_exact(4).any(|p| p[2] > 180 && p[0] < 80);
        assert!(has_red && has_blue, "checker gambar tampil dua warna");

        // Smooth sphere: gradasi lebih halus dari flat (lebih banyak
        // nilai kecerahan unik di baris tengah).
        let sphere = Mesh3D::sphere(1.0, 18, 12, rgb(220, 220, 220));
        let s2 = scene_cam(Vec3::new(0.0, 0.0, 5.0));
        let flat = render_scene3d_pixmap(&s2, &[Object3D::new(&sphere, Transform3D::identity())], 200, 200);
        let smooth = render_scene3d_styled(&s2,
            &[StyledObject3D::new(Object3D::new(&sphere, Transform3D::identity()))
                .with_material(Material3D::default().smooth())],
            &Quality3D::default(), 200, 200);
        let uniq = |pm: &Pixmap| {
            let mut v: Vec<u8> = (40..160).map(|x| px(pm, x, 100)[0]).collect();
            v.sort_unstable();
            v.dedup();
            v.len()
        };
        assert!(uniq(&smooth) > uniq(&flat) + 8,
                "smooth gradasi: flat {} smooth {}", uniq(&flat), uniq(&smooth));
        assert_eq!(px(&smooth, 100, 100)[3], 255);
    }

    #[test]
    fn final_threads_deterministik_dengan_semua_fitur() {
        // Scene gabungan: tekstur gambar + smooth + shadow + fxaa +
        // outline + billboard; threads 1/2/4 harus identik piksel.
        let mut tex = Pixmap::new(4, 4).unwrap();
        for (i, pxb) in tex.data_mut().chunks_exact_mut(4).enumerate() {
            pxb.copy_from_slice(&[(i * 37 % 256) as u8, (i * 91 % 256) as u8, 200, 255]);
        }
        let ground = Mesh3D::plane_rect(16.0, 16.0, rgb(255, 255, 255));
        let sphere = Mesh3D::sphere(1.1, 20, 14, rgb(230, 170, 90));
        let disc = Mesh3D::quad(1.0, 1.0, crate::rgba(240, 240, 255, 160));
        let mut scene = Scene3D::new(Camera3D::new(Vec3::new(3.0, 3.5, 8.0), Vec3::ZERO));
        scene.background = Some(rgb(240, 210, 180));
        scene.outline = 0.25;
        scene.fog = Some(Fog3D { color: rgb(240, 210, 180), start: 10.0, end: 40.0 });
        let objs = [
            StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))
                .with_texture_image(&tex),
            StyledObject3D::new(Object3D::new(&sphere, Transform3D::at(0.0, 1.2, 0.0)))
                .with_material(Material3D::default().smooth()),
            StyledObject3D::new(Object3D::new(&disc, Transform3D::at(1.5, 2.0, 0.0).scaled(2.0, 2.0, 1.0)))
                .with_material(Material3D::textured(Texture3D::SoftDisc, 1.0)).billboard(),
        ];
        let mut q1 = Quality3D::final_quality();
        let a = render_scene3d_styled(&scene, &objs, &q1, 320, 480);
        q1.threads = 2;
        let b = render_scene3d_styled(&scene, &objs, &q1, 320, 480);
        q1.threads = 4;
        let c = render_scene3d_styled(&scene, &objs, &q1, 320, 480);
        assert_eq!(a.data(), b.data(), "threads1 == threads2");
        assert_eq!(a.data(), c.data(), "threads1 == threads4");
    }

    #[test]
    fn pass_clay_wire_dan_rim() {
        let cube = Mesh3D::cube_solid(2.0, rgb(220, 30, 30));
        let scene = scene_cam(Vec3::new(2.5, 1.5, 5.0));
        let objs = [StyledObject3D::new(Object3D::new(&cube, Transform3D::identity()))];
        let fin = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 160, 160);
        let clay = render_scene3d_styled(&scene, &objs,
            &Quality3D::default().with_pass(RenderPass3D::Clay), 160, 160);
        let wire = render_scene3d_styled(&scene, &objs,
            &Quality3D::default().with_pass(RenderPass3D::Wire), 160, 160);
        // Clay: merah hilang, kanal nyaris seimbang (plester).
        let c = px(&clay, 80, 80);
        assert!(c[3] == 255 && (c[0] as i32 - c[2] as i32).abs() < 40, "clay {c:?}");
        assert!(px(&fin, 80, 80)[0] > px(&fin, 80, 80)[2] + 40, "final tetap merah");
        // Wire: ada piksel garis tembaga, dan lebih gelap dari clay.
        let copper = wire.data().chunks_exact(4)
            .filter(|p| p[0] == 240 && p[1] == 180).count();
        assert!(copper > 50, "garis wire {copper}");
        assert!(measure_pixmap(&wire).mean_luma < measure_pixmap(&clay).mean_luma);
        // Rim menaikkan kecerahan tepi siluet vs tanpa rim.
        let rim = RimLight3D { direction: Vec3::new(0.0, 0.3, -1.0),
            color: rgb(255, 200, 140), strength: 0.9, power: 2.0 };
        let with = render_scene3d_styled(&scene, &objs,
            &Quality3D::default().with_rim(rim), 160, 160);
        assert!(measure_pixmap(&with).mean_luma > measure_pixmap(&fin).mean_luma,
            "rim harus menambah cahaya");
    }

    #[test]
    fn measure_silhouette_scene_qa() {
        let cube = Mesh3D::cube_solid(2.0, rgb(40, 40, 40));
        let scene = scene_cam(Vec3::new(0.0, 0.0, 6.0));
        let objs = [StyledObject3D::new(Object3D::new(&cube,
            Transform3D::at(0.0, 1.0, 0.0)))];
        let pm = render_scene3d_styled(&scene, &objs, &Quality3D::default(), 320, 320);
        let m = measure_pixmap(&pm);
        assert!(m.coverage_pct > 5.0 && m.coverage_pct < 95.0, "{m:?}");
        assert!(m.p99 >= m.p50 && m.p50 >= m.p1);
        let sil = silhouette_pixmap(&pm, 180);
        assert_eq!(sil.width(), 180);
        let darkest = sil.data().chunks_exact(4).map(|p| p[0]).min().unwrap();
        assert!(darkest < 200, "siluet punya massa gelap {darkest}");
        assert_eq!(px(&sil, 2, 2)[0], 255, "sudut siluet putih");
        let qa = scene_qa(&scene, &objs, 320, 320);
        assert_eq!(qa.triangles, 12);
        assert!((qa.floor_offset - 0.0).abs() < 0.01, "lantai {qa:?}");
        assert!(qa.vertices_in_frame_pct > 90.0, "{qa:?}");
    }

    #[test]
    fn environment_ibl_lifts_metal() {
        // M1: logam tanpa environment = void gelap (kritik Gemini);
        // dengan IBL gradient harus terangkat terukur.
        let ball = Mesh3D::sphere(1.4, 24, 16, rgb(240, 185, 65));
        let mut scene = scene_cam(Vec3::new(0.0, 0.6, 6.0));
        scene.light = Light3D { direction: Vec3::new(0.6, 0.8, 0.7), ambient: 0.25, ..Default::default() };
        let render = |q: &Quality3D| {
            let o = StyledObject3D::new(Object3D::new(&ball, Transform3D::identity()))
                .with_material(Material3D::default().smooth())
                .with_pbr(Pbr3D::new(0.25, 0.9));
            render_scene3d_styled(&scene, &[o], q, 200, 200)
        };
        let no_env = render(&Quality3D::default());
        let with_env = render(&Quality3D::default().with_environment(Environment3D::studio()));
        let d = crate::verify::diff_pixmaps(&no_env, &with_env).unwrap();
        assert!(d.mae > 1.0, "env MAE {}", d.mae);
        assert!(measure_pixmap(&with_env).mean_luma > measure_pixmap(&no_env).mean_luma);
        // Gradient: langit lebih terang dari tanah, sun glow arah matahari.
        let env = Environment3D::studio();
        assert!(env.sample(Vec3::new(0.0, 1.0, 0.0)).0 > env.sample(Vec3::new(0.0, -1.0, 0.0)).0);
    }

    #[test]
    fn pbr_logam_vs_dielektrik_dan_roughness() {
        // Bola smooth: highlight GGX terbaca sebagai puncak terang.
        let ball = Mesh3D::sphere(1.4, 24, 16, rgb(200, 170, 90));
        let mut scene = scene_cam(Vec3::new(0.0, 0.6, 6.0));
        scene.light = Light3D { direction: Vec3::new(0.6, 0.8, 0.7), ambient: 0.25, ..Default::default() };
        let quality = Quality3D { hemisphere: Some((rgb(150, 175, 220), rgb(90, 75, 60))), ..Default::default() };
        let render = |pbr: Option<Pbr3D>| {
            let mut o = StyledObject3D::new(Object3D::new(&ball, Transform3D::identity()))
                .with_material(Material3D::default().smooth());
            if let Some(p) = pbr { o = o.with_pbr(p); }
            render_scene3d_styled(&scene, &[o], &quality, 200, 200)
        };
        let peak = |pm: &Pixmap| pm.data().chunks_exact(4)
            .map(|p| p[0] as u32 + p[1] as u32 + p[2] as u32).max().unwrap();
        let metal_smooth = render(Some(Pbr3D::metal(0.15)));
        let metal_rough = render(Some(Pbr3D::metal(0.9)));
        let dielectric = render(Some(Pbr3D::dielectric(0.9)));
        let legacy = render(None);
        assert!(peak(&metal_smooth) > peak(&metal_rough),
            "roughness kecil = puncak highlight lebih tinggi");
        assert!(peak(&metal_smooth) > peak(&dielectric),
            "logam memantulkan lebih kuat dari dielektrik kasar");
        // Jalur lama tanpa PBR tetap render (kompatibilitas piksel).
        assert!(measure_pixmap(&legacy).coverage_pct > 10.0);
        // Logam menekan diffuse: sisi membelakangi cahaya lebih gelap
        // relatif terhadap dielektrik warna sama.
        assert!(measure_pixmap(&metal_rough).mean_luma
            != measure_pixmap(&dielectric).mean_luma);
    }

    #[test]
    fn kamera_sinematik_dolly_shake_dollyzoom() {
        let a = Camera3D::new(Vec3::new(0.0, 2.0, 12.0), Vec3::ZERO);
        let b = Camera3D::new(Vec3::new(6.0, 3.0, 6.0), Vec3::new(0.0, 1.0, 0.0)).with_fov(35.0);
        let mv = CameraMove3D::new(a, b);
        let s0 = mv.sample(0.0);
        let s1 = mv.sample(1.0);
        assert!((s0.position - a.position).length() < 1e-4);
        assert!((s1.position - b.position).length() < 1e-4);
        assert!((s1.fov_y_deg - 35.0).abs() < 1e-3);
        // Shake: ujung bersih, tengah bergeser, deterministik.
        let shaky = mv.with_shake(0.3, 9.0, 7);
        assert!((shaky.sample(0.0).position - a.position).length() < 1e-4);
        assert!((shaky.sample(1.0).position - b.position).length() < 1e-4);
        let mid1 = shaky.sample(0.5).position;
        let mid2 = shaky.sample(0.5).position;
        assert_eq!(mid1, mid2, "shake deterministik");
        assert!((mid1 - mv.sample(0.5).position).length() > 0.01, "shake menggeser tengah");
        // Dolly-zoom mendekat: FOV membesar, subjek tetap seukuran.
        let dz = CameraMove3D::dolly_zoom(
            Vec3::new(0.0, 2.0, 16.0), Vec3::new(0.0, 2.0, 8.0), Vec3::ZERO, 40.0);
        assert!(dz.sample(1.0).fov_y_deg > dz.sample(0.0).fov_y_deg + 10.0,
            "fov {} -> {}", dz.sample(0.0).fov_y_deg, dz.sample(1.0).fov_y_deg);
        let subj = |c: Camera3D| {
            let d = (c.position - Vec3::ZERO).length();
            1.0 / (d * (c.fov_y_deg.to_radians() * 0.5).tan())
        };
        assert!((subj(dz.sample(0.0)) - subj(dz.sample(1.0))).abs() < 0.01,
            "ukuran subjek dolly-zoom tetap");
    }

    #[test]
    fn mesh_contract_audit_catches_violations() {
        let good = Mesh3D::cuboid(1.0, 1.0, 1.0, [rgb(255, 255, 255); 6]);
        let a = good.audit();
        assert!(a.is_valid(), "{:?}", a.errors);
        assert!(a.signed_volume > 0.99 && a.signed_volume < 1.01, "vol {}", a.signed_volume);
        let mut bad = good.clone();
        bad.uvs.pop();
        bad.indices.push([0, 1, 9999]);
        bad.positions[0].x = f32::NAN;
        let a = bad.audit();
        assert!(!a.is_valid() && a.errors.len() >= 3, "{:?}", a.errors);
        assert!(bad.validate_contract().is_err());
        // Mesh terbuka sah: warning, bukan error.
        let open = Mesh3D::quad(2.0, 2.0, rgb(255, 255, 255));
        let a = open.audit();
        assert!(a.is_valid() && a.open_edges > 0 && !a.is_watertight());
    }

    #[test]
    fn smooth_normals_duplicate_positions_agree() {
        // Ekspansi OBJ: vertex duplikat per sudut harus senormal.
        let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\n";
        let mut m = Mesh3D::from_obj_str(obj, rgb(255, 255, 255)).unwrap();
        m.compute_smooth_normals();
        assert_eq!(m.normals.len(), m.positions.len());
        for i in 0..m.positions.len() {
            for j in 0..m.positions.len() {
                if m.positions[i] == m.positions[j] {
                    assert_eq!(m.normals[i], m.normals[j]);
                }
            }
        }
    }
}
