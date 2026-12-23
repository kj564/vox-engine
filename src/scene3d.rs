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

// ---------- Rasterizer ----------

fn shade_color(
    base: Color,
    tint: Color,
    light: &Light3D,
    normal: Vec3,
    emissive: f32,
) -> (f32, f32, f32, f32) {
    let l = light.direction.normalize();
    let ambient = light.ambient.clamp(0.0, 1.0);
    let diffuse = normal.dot(l).max(0.0);
    let intensity = ambient + (1.0 - ambient) * diffuse;
    let lc = light.color;
    let (br, bg, bb) = (
        base.red() * tint.red(),
        base.green() * tint.green(),
        base.blue() * tint.blue(),
    );
    let e = emissive.clamp(0.0, 1.0);
    let r = br * (lc.red() * intensity * (1.0 - e) + e);
    let g = bg * (lc.green() * intensity * (1.0 - e) + e);
    let b = bb * (lc.blue() * intensity * (1.0 - e) + e);
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), base.alpha() * tint.alpha())
}

/// Faktor fog 0..1 pada jarak pandang tertentu (smoothstep start..end).
fn fog_factor(fog: &Fog3D, view_dist: f32) -> f32 {
    let t = ((view_dist - fog.start) / (fog.end - fog.start).max(1e-4)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Vertex ruang pandang + faktor fog-nya, agar clipping menginterpolasi
/// fog bersama posisi (fog per-vertex, bukan per-muka: bidang raksasa
/// seperti jalan tidak terbelah diagonal oleh centroid segitiga).
#[derive(Clone, Copy)]
struct ClipVert {
    pos: Vec3,
    fog: f32,
}

impl ClipVert {
    fn lerp(self, o: ClipVert, t: f32) -> ClipVert {
        ClipVert { pos: self.pos.lerp(o.pos, t), fog: self.fog + (o.fog - self.fog) * t }
    }
}

/// Clip poligon ruang pandang terhadap bidang `d(p) >= 0` (Sutherland–Hodgman).
fn clip_plane(poly: &[ClipVert], d: impl Fn(Vec3) -> f32) -> Vec<ClipVert> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = d(prev.pos);
    for &cur in poly {
        let cur_d = d(cur.pos);
        if cur_d >= 0.0 {
            if prev_d < 0.0 {
                let t = prev_d / (prev_d - cur_d);
                out.push(prev.lerp(cur, t));
            }
            out.push(cur);
        } else if prev_d >= 0.0 {
            let t = prev_d / (prev_d - cur_d);
            out.push(prev.lerp(cur, t));
        }
        prev = cur;
        prev_d = cur_d;
    }
    out
}

/// Raster satu segitiga layar. `pts` = (x, y, 1/w) per vertex; depth buffer
/// menyimpan 1/w (lebih besar = lebih dekat, interpolasi afin layar benar).
#[allow(clippy::too_many_arguments)]
fn raster_triangle(
    data: &mut [u8],
    depth: &mut [f32],
    width: u32,
    height: u32,
    pts: [(f32, f32, f32); 3],
    rgba: (f32, f32, f32, f32),
    fog: Option<([f32; 3], (f32, f32, f32))>,
) {
    let (p0, p1, p2) = (pts[0], pts[1], pts[2]);
    let area2 = (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0);
    if area2.abs() < 1e-9 || !area2.is_finite() {
        return;
    }
    let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i32;
    let max_x = p0.0.max(p1.0).max(p2.0).ceil().min(width as f32) as i32;
    let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i32;
    let max_y = p0.1.max(p1.1).max(p2.1).ceil().min(height as f32) as i32;
    if min_x >= max_x || min_y >= max_y {
        return;
    }
    // Edge functions E_i(pusat piksel); w_i = E_i / area2.
    let edge = |a: (f32, f32), b: (f32, f32), x: f32, y: f32| {
        (b.0 - a.0) * (y - a.1) - (b.1 - a.1) * (x - a.0)
    };
    let (a0, a1, a2) = ((p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1));
    // dE/dx dan dE/dy per edge (inkremental, tanpa perkalian per piksel
    // selain interpolasi 1/w).
    let dex = [a1.1 - a2.1, a2.1 - a0.1, a0.1 - a1.1];
    let dey = [a2.0 - a1.0, a0.0 - a2.0, a1.0 - a0.0];
    let iw = [p0.2, p1.2, p2.2];
    let dn_dx = dex[0] * iw[0] + dex[1] * iw[1] + dex[2] * iw[2];
    let dn_dy = dey[0] * iw[0] + dey[1] * iw[1] + dey[2] * iw[2];
    let inv_area = 1.0 / area2;
    let sign = area2.signum();

    let (mut sr, mut sg, mut sb, sa) = rgba;
    let opaque = sa >= 0.999;
    // Fog: semua vertex jenuh -> campur sekali; semua nol -> tanpa fog;
    // selain itu interpolasi faktor fog perspective-correct per piksel
    // (t = Σ w_i·t_i/w_i / Σ w_i/w_i lewat numerator edge yang sama).
    let mut fog_t = [0.0f32; 3];
    let mut fog_rgb = (0.0f32, 0.0f32, 0.0f32);
    let mut fog_active = false;
    if let Some((t, rgb)) = fog {
        let t_min = t[0].min(t[1]).min(t[2]);
        let t_max = t[0].max(t[1]).max(t[2]);
        if t_max <= 0.02 {
            // Praktis tanpa fog.
        } else if t_max - t_min <= 0.03 {
            // Rentang sempit: satu campuran rata-rata cukup, hemat per piksel.
            let ft = (t[0] + t[1] + t[2]) / 3.0;
            sr += (rgb.0 - sr) * ft;
            sg += (rgb.1 - sg) * ft;
            sb += (rgb.2 - sb) * ft;
        } else if t.iter().any(|&v| v > 0.001) {
            fog_t = t;
            fog_rgb = rgb;
            fog_active = true;
        }
    }
    let dnf_dx = dex[0] * fog_t[0] * iw[0]
        + dex[1] * fog_t[1] * iw[1]
        + dex[2] * fog_t[2] * iw[2];
    let inv_sa = 1.0 - sa;

    let x0 = min_x as f32 + 0.5;
    let mut y = min_y;
    while y < max_y {
        let cy = y as f32 + 0.5;
        let mut e = [
            edge(a1, a2, x0, cy),
            edge(a2, a0, x0, cy),
            edge(a0, a1, x0, cy),
        ];
        let mut n = e[0] * iw[0] + e[1] * iw[1] + e[2] * iw[2];
        let mut nf = e[0] * fog_t[0] * iw[0]
            + e[1] * fog_t[1] * iw[1]
            + e[2] * fog_t[2] * iw[2];
        let row = (y as u32 * width) as usize;
        let mut x = min_x;
        while x < max_x {
            if e[0] * sign >= 0.0 && e[1] * sign >= 0.0 && e[2] * sign >= 0.0 {
                let inv_w = n * inv_area;
                let idx = row + x as usize;
                if inv_w > depth[idx] && sa > 0.001 {
                    let (mut r, mut g, mut b) = (sr, sg, sb);
                    if fog_active {
                        let ft = (nf / n).clamp(0.0, 1.0);
                        r += (fog_rgb.0 - r) * ft;
                        g += (fog_rgb.1 - g) * ft;
                        b += (fog_rgb.2 - b) * ft;
                    }
                    // Premultiplied siap tulis / blend.
                    let (pr, pg, pb) = (r * sa, g * sa, b * sa);
                    let o = idx * 4;
                    if opaque {
                        depth[idx] = inv_w;
                        data[o] = (pr * 255.0).round() as u8;
                        data[o + 1] = (pg * 255.0).round() as u8;
                        data[o + 2] = (pb * 255.0).round() as u8;
                        data[o + 3] = (sa * 255.0).round() as u8;
                    } else {
                        // Blend src-over premultiplied, tanpa menulis depth
                        // (bayangan blob tidak menghalangi objek lain).
                        data[o] = ((pr + data[o] as f32 / 255.0 * inv_sa) * 255.0).round() as u8;
                        data[o + 1] =
                            ((pg + data[o + 1] as f32 / 255.0 * inv_sa) * 255.0).round() as u8;
                        data[o + 2] =
                            ((pb + data[o + 2] as f32 / 255.0 * inv_sa) * 255.0).round() as u8;
                        data[o + 3] =
                            ((sa + data[o + 3] as f32 / 255.0 * inv_sa) * 255.0).round() as u8;
                    }
                }
            }
            e[0] += dex[0];
            e[1] += dex[1];
            e[2] += dex[2];
            n += dn_dx;
            nf += dnf_dx;
            x += 1;
        }
        // Baris berikutnya dihitung ulang dari edge() agar galat inkremental
        // tidak menumpuk vertikal; dn_dy dipakai untuk konsistensi n.
        let _ = dn_dy;
        y += 1;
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
    let ssaa = scene.ssaa.clamp(1, 4);
    let (w, h) = ((width.max(1)) * ssaa, (height.max(1)) * ssaa);
    let mut pixmap = Pixmap::new(w, h).expect("pixmap scene3d");
    if let Some(bg) = scene.background {
        pixmap.fill(bg);
    }
    let mut depth = vec![0.0f32; (w * h) as usize];

    let cam = &scene.camera;
    let near = cam.near.max(1e-3);
    let far = cam.far.max(near + 1e-3);
    let view = Mat4::look_at(cam.position, cam.target, cam.up);
    let aspect = w as f32 / h as f32;
    let f = 1.0 / (cam.fov_y_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();

    // Urutan gambar: objek opak dari dekat ke jauh agar z-buffer menolak
    // piksel tertutup lebih awal (overdraw kota besar); objek transparan
    // selalu terakhir agar blend-nya di atas yang opak. Hasil akhir sama
    // (z-buffer), hanya lebih cepat.
    let is_opaque = |o: &Object3D| {
        o.tint.alpha() >= 0.999
            && o.mesh.face_colors.iter().all(|c| c.alpha() >= 0.999)
    };
    let mut order: Vec<usize> = (0..objects.len()).collect();
    order.sort_by(|&a, &b| {
        let (oa, ob) = (&objects[a], &objects[b]);
        match (is_opaque(oa), is_opaque(ob)) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            _ => {
                let da = (oa.transform.position - cam.position).dot(oa.transform.position - cam.position);
                let db = (ob.transform.position - cam.position).dot(ob.transform.position - cam.position);
                if is_opaque(oa) {
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
                }
            }
        }
    });

    let data = pixmap.data_mut();
    for &oi in &order {
        let obj = &objects[oi];
        let model = obj.transform.matrix();
        // Vertex dunia + ruang pandang sekali per objek.
        let world: Vec<Vec3> = obj
            .mesh
            .positions
            .iter()
            .map(|&p| model.transform_point(p))
            .collect();
        let view_pos: Vec<Vec3> = world.iter().map(|&p| view.transform_point(p)).collect();

        for (ti, tri) in obj.mesh.indices.iter().enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= world.len() || i1 >= world.len() || i2 >= world.len() {
                continue;
            }
            let (w0, w1, w2) = (world[i0], world[i1], world[i2]);
            if !w0.is_finite() || !w1.is_finite() || !w2.is_finite() {
                continue;
            }
            let normal_raw = (w1 - w0).cross(w2 - w0);
            if normal_raw.length() < 1e-12 {
                continue;
            }
            let mut normal = normal_raw.normalize();
            let (v0, v1, v2) = (view_pos[i0], view_pos[i1], view_pos[i2]);
            let centroid = (v0 + v1 + v2) * (1.0 / 3.0);

            // Backface culling: normal ruang pandang harus menghadap kamera
            // (titik asal ruang pandang) agar muka terlihat.
            let normal_view = view.transform_dir(normal);
            let facing = normal_view.dot(centroid) < 0.0;
            if scene.cull_backfaces && !facing {
                continue;
            }
            if !facing {
                normal = -normal; // bidang dua sisi: cahaya dari sisi terlihat
            }

            let base = obj
                .mesh
                .face_colors
                .get(ti)
                .copied()
                .unwrap_or(rgb(255, 255, 255));
            let rgba = shade_color(base, obj.tint, &scene.light, normal, obj.emissive);
            if rgba.3 <= 0.001 {
                continue;
            }

            // Clip near & far di ruang pandang sebelum perspective divide —
            // tanpa ini geometri yang melewati kamera meledak/NaN.
            let fog_of = |p: Vec3| {
                scene.fog.as_ref().map(|f| fog_factor(f, -p.z)).unwrap_or(0.0)
            };
            let verts = [
                ClipVert { pos: v0, fog: fog_of(v0) },
                ClipVert { pos: v1, fog: fog_of(v1) },
                ClipVert { pos: v2, fog: fog_of(v2) },
            ];
            let poly = clip_plane(&verts, |p| -p.z - near);
            if poly.len() < 3 {
                continue;
            }
            let poly = clip_plane(&poly, |p| far + p.z);
            if poly.len() < 3 {
                continue;
            }

            // Proyeksi + fan triangulation hasil clip.
            let project = |v: ClipVert| {
                let p = v.pos;
                let inv_w = 1.0 / (-p.z).max(1e-6);
                let x_ndc = f / aspect * p.x * inv_w;
                let y_ndc = f * p.y * inv_w;
                (
                    (x_ndc * 0.5 + 0.5) * w as f32,
                    (0.5 - y_ndc * 0.5) * h as f32,
                    inv_w,
                    v.fog,
                )
            };
            let fog_rgb = scene.fog.as_ref().map(|fg| {
                (fg.color.red(), fg.color.green(), fg.color.blue())
            });
            let first = project(poly[0]);
            for k in 1..poly.len() - 1 {
                let tri = [first, project(poly[k]), project(poly[k + 1])];
                let pts = [
                    (tri[0].0, tri[0].1, tri[0].2),
                    (tri[1].0, tri[1].1, tri[1].2),
                    (tri[2].0, tri[2].1, tri[2].2),
                ];
                let fog = fog_rgb.map(|rgb| ([tri[0].3, tri[1].3, tri[2].3], rgb));
                raster_triangle(data, &mut depth, w, h, pts, rgba, fog);
            }
        }
    }
    // Outline siluet: gelapkan piksel yang jauh lebih dekat (1/w lebih
    // besar) dari tetangga kanan/bawah, atau berbatasan transparan.
    let outline = scene.outline.clamp(0.0, 1.0);
    if outline > 0.001 {
        let keep = 1.0 - outline;
        let data = pixmap.data_mut();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if data[idx * 4 + 3] == 0 {
                    continue;
                }
                let d = depth[idx];
                let edge = [(x + 1, y), (x, y + 1)].iter().any(|&(nx, ny)| {
                    if nx >= w || ny >= h {
                        return true;
                    }
                    let n = (ny * w + nx) as usize;
                    data[n * 4 + 3] == 0 || d > depth[n] * 1.09 + 0.002
                });
                if edge {
                    for c in 0..3 {
                        data[idx * 4 + c] = (data[idx * 4 + c] as f32 * keep) as u8;
                    }
                }
            }
        }
    }
    pixmap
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
}
