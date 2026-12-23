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

#[derive(Clone, Copy, Debug, PartialEq)]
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
    fn is_finite(self) -> bool {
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

#[derive(Clone, Debug)]
pub struct Mesh3D {
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
    /// Warna per segitiga; kosong = pakai `tint` objek. Bila terisi,
    /// `tint` tetap mengalikan (putih = netral).
    pub face_colors: Vec<Color>,
}

impl Mesh3D {
    pub fn new(positions: Vec<Vec3>, indices: Vec<[u32; 3]>, face_colors: Vec<Color>) -> Self {
        Self { positions, indices, face_colors }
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
        Self { positions, indices, face_colors: colors }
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
        Self { positions, indices, face_colors: colors }
    }

    /// Bola UV berpusat di origin (kepala membulat, lampu, planet).
    /// Shading flat per segmen; 24×16 cukup halus untuk ukuran Shorts.
    pub fn sphere(radius: f32, width_seg: u32, height_seg: u32, color: Color) -> Self {
        let (ws, hs) = (width_seg.max(4), height_seg.max(3));
        let mut positions = Vec::new();
        for j in 0..=hs {
            let phi = j as f32 / hs as f32 * std::f32::consts::PI;
            for i in 0..=ws {
                let theta = i as f32 / ws as f32 * std::f32::consts::TAU;
                positions.push(Vec3::new(
                    radius * phi.sin() * theta.sin(),
                    radius * phi.cos(),
                    radius * phi.sin() * theta.cos(),
                ));
            }
        }
        let mut indices = Vec::new();
        let mut colors = Vec::new();
        let stride = ws + 1;
        for j in 0..hs {
            for i in 0..ws {
                let a = j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                // Winding keluar: phi turun dari kutub atas.
                indices.push([a, c, b]);
                indices.push([b, c, d]);
                colors.extend_from_slice(&[color; 2]);
            }
        }
        Self { positions, indices, face_colors: colors }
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
        Self { positions, indices, face_colors: colors }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texture3D {
    None,
    Checker,
    Brick,
    Stripes,
    Noise,
    SoftDisc,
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
}

impl Default for Material3D {
    fn default() -> Self {
        Self { specular: 0.0, shininess: 24.0, texture: Texture3D::None, texture_scale: 1.0, texture_strength: 1.0 }
    }
}

impl Material3D {
    pub fn textured(texture: Texture3D, scale: f32) -> Self {
        Self { texture, texture_scale: scale, ..Default::default() }
    }
    pub fn glossy(specular: f32, shininess: f32) -> Self {
        Self { specular: specular.clamp(0.0, 1.0), shininess: shininess.max(1.0), ..Default::default() }
    }
}

/// Objek + material. `billboard=true`: quad selalu menghadap kamera
/// (uap, asap, glow lampu, partikel) — rotasi transform diabaikan,
/// skala x/y = ukuran quad dunia.
#[derive(Clone, Copy, Debug)]
pub struct StyledObject3D<'a> {
    pub object: Object3D<'a>,
    pub material: Material3D,
    pub billboard: bool,
}

impl<'a> StyledObject3D<'a> {
    pub fn new(object: Object3D<'a>) -> Self {
        Self { object, material: Material3D::default(), billboard: false }
    }
    pub fn with_material(mut self, material: Material3D) -> Self {
        self.material = material;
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

#[derive(Clone, Copy, Debug)]
pub struct PointLight3D {
    pub position: Vec3,
    pub color: Color,
    pub radius: f32,
    pub intensity: f32,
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
}

impl Default for Quality3D {
    fn default() -> Self {
        Self { threads: 1, fxaa: false, shadows: None, hemisphere: None, point_lights: Vec::new() }
    }
}

impl Quality3D {
    /// Preview iterasi cepat: paralel + FXAA, tanpa shadow-map.
    pub fn preview() -> Self {
        Self { threads: 4, fxaa: true, ..Default::default() }
    }
    /// Final episode: FXAA + shadow-map + hemisferik.
    pub fn final_quality() -> Self {
        Self {
            threads: 1,
            fxaa: true,
            shadows: Some(Shadow3D::default()),
            hemisphere: Some((rgb(150, 175, 220), rgb(90, 75, 60))),
            point_lights: Vec::new(),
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
    let kd = (1.0 - ambient) * diffuse;
    let mut r = br * ((ar + lc.red() * kd) * (1.0 - e) + e);
    let mut g = bg * ((ag + lc.green() * kd) * (1.0 - e) + e);
    let mut b = bb * ((ab + lc.blue() * kd) * (1.0 - e) + e);
    for pl in point_lights {
        let to_light = pl.position - world_pos;
        let dist = to_light.length().max(1e-4);
        let atten = pl.intensity / (1.0 + (dist / pl.radius.max(0.01)).powi(2));
        let diff = normal.dot(to_light * (1.0 / dist)).max(0.0) * atten * (1.0 - e);
        r += br * pl.color.red() * diff;
        g += bg * pl.color.green() * diff;
        b += bb * pl.color.blue() * diff;
    }
    if material.specular > 0.001 && diffuse > 0.0 {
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
}

impl ClipVert {
    fn lerp(self, o: ClipVert, t: f32) -> ClipVert {
        ClipVert {
            pos: self.pos.lerp(o.pos, t),
            fog: self.fog + (o.fog - self.fog) * t,
            world: self.world.lerp(o.world, t),
            local: self.local.lerp(o.local, t),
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
}

fn hash_cell(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x.wrapping_mul(374761393))
        ^ (y.wrapping_mul(668265263))
        ^ (z.wrapping_mul(1274126177));
    h = (h ^ (h >> 13)).wrapping_mul(1103515245);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}

/// Sampel tekstur prosedural: pengali RGB + pengali alpha.
fn sample_texture(tex: Texture3D, scale: f32, world: Vec3, local: Vec3, normal: Vec3) -> (f32, f32) {
    match tex {
        Texture3D::None => (1.0, 1.0),
        Texture3D::SoftDisc => {
            let r2 = (local.x * 2.0).powi(2) + (local.y * 2.0).powi(2);
            let a = (1.0 - r2).clamp(0.0, 1.0);
            (1.0, a * a * (3.0 - 2.0 * a))
        }
        _ => {
            // Triplanar sumbu dominan: dua koordinat bidang muka.
            let (u, v) = if normal.x.abs() >= normal.y.abs() && normal.x.abs() >= normal.z.abs() {
                (world.z, world.y)
            } else if normal.y.abs() >= normal.z.abs() {
                (world.x, world.z)
            } else {
                (world.x, world.y)
            };
            let (u, v) = (u * scale, v * scale);
            let m = match tex {
                Texture3D::Checker => {
                    if (u.floor() as i32 + v.floor() as i32) & 1 == 0 { 1.0 } else { 0.72 }
                }
                Texture3D::Stripes => {
                    if u.fract() < 0.5 { 1.0 } else { 0.78 }
                }
                Texture3D::Brick => {
                    let row = v.floor();
                    let uu = u + if (row as i32) & 1 == 0 { 0.0 } else { 0.5 };
                    let mortar = uu.fract() < 0.06 || v.fract() < 0.10;
                    if mortar { 0.55 } else { 0.96 }
                }
                Texture3D::Noise => {
                    let (cx, cy) = (u.floor() as i32, v.floor() as i32);
                    0.82 + 0.30 * hash_cell(cx, cy, 13)
                }
                _ => 1.0,
            };
            (m, 1.0)
        }
    }
}

/// Pola dari koordinat pola (u,v) yang sudah diskalakan — jalur cepat
/// raster menginterpolasi u/v linear per span, tanpa dunia per piksel.
fn sample_pattern(tex: Texture3D, u: f32, v: f32) -> f32 {
    match tex {
        Texture3D::Checker => {
            if (u.floor() as i32 + v.floor() as i32) & 1 == 0 { 1.0 } else { 0.72 }
        }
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

fn pattern_coords(tex: Texture3D, scale: f32, world: Vec3, local: Vec3, normal: Vec3) -> (f32, f32) {
    if tex == Texture3D::SoftDisc {
        return (local.x, local.y);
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
}

impl ShadowMap {
    fn sample_uv(&self, u: f32, v: f32, dist: f32) -> f32 {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 1.0;
        }
        let s = self.size as i32;
        let (cx, cy) = ((u * self.size as f32) as i32, ((1.0 - v) * self.size as f32) as i32);
        let mut lit = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = ((cx + dx).clamp(0, s - 1), (cy + dy).clamp(0, s - 1));
                if dist - self.bias <= self.depth[(y * s + x) as usize] {
                    lit += 1.0;
                }
            }
        }
        1.0 - self.strength * (1.0 - lit / 9.0)
    }
    fn coords(&self, world: Vec3) -> (f32, f32, f32) {
        let p = self.view.transform_point(world);
        (p.x / self.extent * 0.5 + 0.5, p.y / self.extent * 0.5 + 0.5, -p.z)
    }
    fn sample(&self, world: Vec3) -> f32 {
        let p = self.view.transform_point(world);
        let u = p.x / self.extent * 0.5 + 0.5;
        let v = p.y / self.extent * 0.5 + 0.5;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return 1.0;
        }
        let dist = -p.z;
        let s = self.size as i32;
        let (cx, cy) = ((u * self.size as f32) as i32, ((1.0 - v) * self.size as f32) as i32);
        let mut lit = 0.0f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = ((cx + dx).clamp(0, s - 1), (cy + dy).clamp(0, s - 1));
                let stored = self.depth[(y * s + x) as usize];
                if dist - self.bias <= stored {
                    lit += 1.0;
                }
            }
        }
        1.0 - self.strength * (1.0 - lit / 9.0)
    }
}

fn build_shadow_map(
    scene: &Scene3D,
    cfg: &Shadow3D,
    tris: &[PreparedTri],
) -> ShadowMap {
    let size = cfg.size.clamp(128, 2048);
    let center = scene.camera.target;
    let dir = scene.light.direction.normalize();
    let dist = cfg.extent * 2.5;
    let eye = center + dir * dist;
    let view = Mat4::look_at(eye, center, Vec3::Y);
    let mut depth = vec![f32::INFINITY; (size * size) as usize];
    for tri in tris {
        if tri.rgba.3 < 0.999 {
            continue; // hanya opak yang melempar bayangan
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
        let min_y = pts[0].1.min(pts[1].1).min(pts[2].1).floor().max(0.0) as i32;
        let max_y = pts[0].1.max(pts[1].1).max(pts[2].1).ceil().min(size as f32) as i32;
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
                let idx = (y * size as i32 + x) as usize;
                if d < depth[idx] {
                    depth[idx] = d;
                }
                dnum += dd;
            }
        }
    }
    ShadowMap { depth, size, view, extent: cfg.extent, strength: cfg.strength.clamp(0.0, 1.0), bias: cfg.bias }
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
    shadow: Option<&ShadowMap>,
) {
    let w = width as i32;
    for tri in tris {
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
        let textured = tri.material.texture != Texture3D::None;
        let shadowed = shadow.is_some() && sa >= 0.999;
        // Numerator atribut perspective-correct (dunia + lokal).
        let attr_dx = |get: &dyn Fn(usize) -> f32| {
            dex[0] * get(0) * iw[0] + dex[1] * get(1) * iw[1] + dex[2] * get(2) * iw[2]
        };
        let (dwx, dwy, dwz, dlx, dly) = if textured || shadowed {
            (
                attr_dx(&|i| tri.world[i].x),
                attr_dx(&|i| tri.world[i].y),
                attr_dx(&|i| tri.world[i].z),
                attr_dx(&|i| tri.local[i].x),
                attr_dx(&|i| tri.local[i].y),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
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
        let per_pixel = fog_active || textured || shadowed;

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
                    let mut nf = (e[0] + dex[0] * dx0) * fog_t[0] * iw[0]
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
                    let (mut nwx, mut nwy, mut nwz, mut nlx, mut nly) = if textured || shadowed {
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
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0)
                    };
                    // Atribut dunia/lokal linear per span (ujung eksak
                    // perspective-correct): tanpa 5 pembagian per piksel.
                    let (mut world_cur, world_step, mut local_cur, local_step) =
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
                            let l0 = Vec3::new(nlx * inv0, nly * inv0, 0.0);
                            let l1 = Vec3::new(
                                (nlx + dlx * (len - 1.0)) * inv1,
                                (nly + dly * (len - 1.0)) * inv1,
                                0.0,
                            );
                            (w0, (w1 - w0) * (1.0 / len), l0, (l1 - l0) * (1.0 / len))
                        } else {
                            (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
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
                    let (mut su_cur, su_step, mut sv_cur, sv_step, mut sd_cur, sd_step) =
                        if shadowed {
                            if let Some(sm) = shadow {
                                let len = (x_end - x_start).max(1) as f32;
                                let w_end = world_cur + world_step * (len - 1.0);
                                let (u0, v0, d0) = sm.coords(world_cur + tri.normal * 0.06);
                                let (u1, v1, d1) = sm.coords(w_end + tri.normal * 0.06);
                                (u0, (u1 - u0) / len, v0, (v1 - v0) / len, d0, (d1 - d0) / len)
                            } else {
                                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                            }
                        } else {
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                        };
                    let row = ((y - y0 as i32) as u32 * width) as usize;
                    let mut x = x_start;
                    while x < x_end {
                        let inv_w = n * inv_area;
                        let idx = row + x as usize;
                        if inv_w > depth[idx] {
                            if textured && !shadowed && tri.material.texture == Texture3D::SoftDisc {
                                // Billboard uap/glow jalur byte + skip tepi nol.
                                let r2 = (u_cur * 2.0).powi(2) + (v_cur * 2.0).powi(2);
                                if r2 < 1.0 {
                                    let aa = 1.0 - r2;
                                    let am = aa * aa * (3.0 - 2.0 * aa);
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
                            } else if textured && tri.material.texture != Texture3D::SoftDisc && sa >= 0.999 {
                                // Tekstur opak jalur byte: pola + fog integer.
                                depth[idx] = inv_w;
                                let m = sample_pattern(tri.material.texture, u_cur, v_cur);
                                let m = 1.0 - (1.0 - m) * tri.material.texture_strength.clamp(0.0, 1.0);
                                let lit256 = if shadowed {
                                    shadow.map(|sm| (sm.sample_uv(su_cur, sv_cur, sd_cur) * 256.0) as i32).unwrap_or(256)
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
                                let (mut r, mut g, mut b, mut a) = (sr, sg, sb, sa);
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
                                    let world = world_cur;
                                    if textured {
                                        let (m, am) = if tri.material.texture == Texture3D::SoftDisc {
                                            let r2 = (u_cur * 2.0).powi(2) + (v_cur * 2.0).powi(2);
                                            let aa = (1.0 - r2).clamp(0.0, 1.0);
                                            (1.0, aa * aa * (3.0 - 2.0 * aa))
                                        } else {
                                            (sample_pattern(tri.material.texture, u_cur, v_cur), 1.0)
                                        };
                                        let m = 1.0 - (1.0 - m) * tri.material.texture_strength.clamp(0.0, 1.0);
                                        r *= m;
                                        g *= m;
                                        b *= m;
                                        a *= am;
                                    }
                                    if shadowed {
                                        if let Some(sm) = shadow {
                                            let lit = sm.sample_uv(su_cur, sv_cur, sd_cur);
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
                        nf += dnf_dx;
                        ft_cur += ft_step;
                        world_cur = world_cur + world_step;
                        local_cur = local_cur + local_step;
                        u_cur += u_step;
                        v_cur += v_step;
                        su_cur += su_step;
                        sv_cur += sv_step;
                        sd_cur += sd_step;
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
fn fxaa_lite(pixmap: &mut Pixmap) {
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    if w < 3 || h < 3 {
        return;
    }
    let src = pixmap.data().to_vec();
    // Plane luminansi sekali, bukan 5 tap float per piksel.
    let lum: Vec<u8> = src
        .chunks_exact(4)
        .map(|p| ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8)
        .collect();
    let data = pixmap.data_mut();
    for y in 1..h - 1 {
        let row = y * w;
        for x in 1..w - 1 {
            let idx = row + x;
            let c = lum[idx] as i32;
            let (l, r, u, d) = (
                lum[idx - 1] as i32,
                lum[idx + 1] as i32,
                lum[idx - w] as i32,
                lum[idx + w] as i32,
            );
            let range = c.max(l).max(r).max(u).max(d) - c.min(l).min(r).min(u).min(d);
            if range < 24 {
                continue;
            }
            let (oa, ob) = if (u - d).abs() >= (l - r).abs() {
                ((idx - w) * 4, (idx + w) * 4)
            } else {
                ((idx - 1) * 4, (idx + 1) * 4)
            };
            let o = idx * 4;
            for ch in 0..4 {
                let avg = (src[oa + ch] as u32 + src[ob + ch] as u32) / 2;
                data[o + ch] = ((src[o + ch] as u32 * 2 + avg) / 3) as u8;
            }
        }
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

pub fn render_scene3d_styled_stats(
    scene: &Scene3D,
    objects: &[StyledObject3D],
    quality: &Quality3D,
    width: u32,
    height: u32,
) -> (Pixmap, RenderStats3D) {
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

    // Kunci urutan dihitung sekali (dulu is_opaque memindai face_colors
    // di dalam komparator sort — O(n log n × muka)).
    let keys: Vec<(bool, f32)> = objects
        .iter()
        .map(|so| {
            let o = &so.object;
            let opaque = o.tint.alpha() >= 0.999
                && o.mesh.face_colors.iter().all(|c| c.alpha() >= 0.999);
            let d = o.transform.position - cam.position;
            (opaque, d.dot(d))
        })
        .collect();
    let mut order: Vec<usize> = (0..objects.len()).collect();
    order.sort_by(|&a, &b| {
        match (keys[a].0, keys[b].0) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => keys[a].1.partial_cmp(&keys[b].1).unwrap_or(std::cmp::Ordering::Equal),
            _ => keys[b].1.partial_cmp(&keys[a].1).unwrap_or(std::cmp::Ordering::Equal),
        }
    });

    // Cache batas mesh per pointer (frustum cull objek).
    let mut bounds_cache: std::collections::HashMap<*const Mesh3D, (Vec3, f32)> =
        std::collections::HashMap::new();
    let tan_y = 1.0 / f;
    let tan_x = tan_y * aspect;

    let mut tris: Vec<PreparedTri> = Vec::with_capacity(objects.len() * 8);
    let mut world_buf: Vec<Vec3> = Vec::new();
    let mut view_buf: Vec<Vec3> = Vec::new();

    for &oi in &order {
        let so = &objects[oi];
        let obj = &so.object;
        stats.triangles_in += obj.mesh.indices.len();

        // Frustum cull bola pembatas di ruang pandang.
        let (center_local, radius_local) = *bounds_cache
            .entry(obj.mesh as *const Mesh3D)
            .or_insert_with(|| {
                let mut lo = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
                let mut hi = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
                for p in &obj.mesh.positions {
                    lo.x = lo.x.min(p.x); lo.y = lo.y.min(p.y); lo.z = lo.z.min(p.z);
                    hi.x = hi.x.max(p.x); hi.y = hi.y.max(p.y); hi.z = hi.z.max(p.z);
                }
                if obj.mesh.positions.is_empty() {
                    (Vec3::ZERO, 0.0)
                } else {
                    let c = (lo + hi) * 0.5;
                    let r = obj.mesh.positions.iter().map(|p| (*p - c).length()).fold(0.0f32, f32::max);
                    (c, r)
                }
            });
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
            let base = obj.mesh.face_colors.get(ti).copied().unwrap_or(rgb(255, 255, 255));
            let centroid_world = (w0 + w1 + w2) * (1.0 / 3.0);
            let view_dir = (cam.position - centroid_world).normalize();
            let rgba = shade_color(
                base, obj.tint, &scene.light, light_dir, normal, obj.emissive,
                &so.material, view_dir, quality.hemisphere,
                &quality.point_lights, centroid_world,
            );
            if rgba.3 <= 0.001 {
                continue;
            }
            let fog_of = |p: Vec3| scene.fog.as_ref().map(|fg| fog_factor(fg, -p.z)).unwrap_or(0.0);
            let verts = [
                ClipVert { pos: v0, fog: fog_of(v0), world: w0, local: obj.mesh.positions[i0] },
                ClipVert { pos: v1, fog: fog_of(v1), world: w1, local: obj.mesh.positions[i1] },
                ClipVert { pos: v2, fog: fog_of(v2), world: w2, local: obj.mesh.positions[i2] },
            ];
            let dummy = ClipVert { pos: Vec3::ZERO, fog: 0.0, world: Vec3::ZERO, local: Vec3::ZERO };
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
                    material: so.material,
                });
            }
        }
    }
    stats.triangles_prepared = tris.len();

    let shadow_map = quality.shadows.as_ref().map(|cfg| build_shadow_map(scene, cfg, &tris));

    let mut depth = vec![0.0f32; (w * h) as usize];
    let threads = quality.threads.clamp(1, 8).min(h.max(1) as usize);
    if threads <= 1 {
        raster_band(pixmap.data_mut(), &mut depth, w, 0, h, &tris, shadow_map.as_ref());
    } else {
        let band_h = h.div_ceil(threads as u32);
        let data_chunks: Vec<&mut [u8]> = pixmap
            .data_mut()
            .chunks_mut((band_h * w * 4) as usize)
            .collect();
        let depth_chunks: Vec<&mut [f32]> = depth
            .chunks_mut((band_h * w) as usize)
            .collect();
        std::thread::scope(|scope| {
            for (bi, (dc, zc)) in data_chunks.into_iter().zip(depth_chunks).enumerate() {
                let y0 = bi as u32 * band_h;
                let bh = band_h.min(h - y0);
                let tris_ref = &tris;
                let shadow_ref = shadow_map.as_ref();
                scope.spawn(move || {
                    raster_band(dc, zc, w, y0, bh, tris_ref, shadow_ref);
                });
            }
        });
    }

    // Outline siluet dari depth buffer.
    let outline = scene.outline.clamp(0.0, 1.0);
    if outline > 0.001 {
        let keep = 1.0 - outline;
        let data = pixmap.data_mut();
        let wu = w as usize;
        for y in 0..h as usize {
            let row = y * wu;
            for x in 0..wu {
                let idx = row + x;
                if data[idx * 4 + 3] == 0 {
                    continue;
                }
                let d = depth[idx];
                let thresh = d * 0.9174 - 0.0018; // d > dn*1.09+0.002 <=> dn < thresh
                let edge = x + 1 >= wu
                    || data[(idx + 1) * 4 + 3] == 0
                    || depth[idx + 1] < thresh
                    || y + 1 >= h as usize
                    || data[(idx + wu) * 4 + 3] == 0
                    || depth[idx + wu] < thresh;
                if edge {
                    data[idx * 4] = (data[idx * 4] as f32 * keep) as u8;
                    data[idx * 4 + 1] = (data[idx * 4 + 1] as f32 * keep) as u8;
                    data[idx * 4 + 2] = (data[idx * 4 + 2] as f32 * keep) as u8;
                }
            }
        }
    }
    if quality.fxaa {
        fxaa_lite(&mut pixmap);
    }
    (pixmap, stats)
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
}
