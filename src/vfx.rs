//! Sistem partikel VFX 3D deterministik untuk episode action (api,
//! ledakan, perisai, tukar tempat/teleport, pecahan batu, percikan).
//!
//! Pola pakai mengikuti konvensi engine: komposisi adalah fungsi murni
//! per frame, tanpa state antar-frame. Tiap efek adalah fungsi `sample`
//! murni `(origin, t, seed) -> Vec<Particle3D>`; `t` adalah umur efek
//! dalam detik sejak efek dimulai (bukan waktu absolut episode), dan
//! semua keacakan diturunkan dari `seed` lewat hash sendiri (tanpa
//! crate rand), sehingga frame yang sama selalu menghasilkan partikel
//! yang sama persis dan aman dirender paralel per chunk.
//!
//! Hasil sample diubah jadi objek scene lewat [`append_particles`]
//! (billboard `SoftDisc` emissive). Contoh:
//!
//! ```ignore
//! let quad = Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255));
//! let mut objects = Vec::new();
//! append_particles(&mut objects, &quad, &vfx::explosion(origin, t, 42));
//! append_particles(&mut objects, &quad, &vfx::fire(torch_pos, t, 7, 48));
//! ```
//!
//! Jendela umur tiap efek (di luar jendela hasilnya kosong, kecuali
//! efek berkelanjutan yang memang hidup selama `t >= 0`):
//!
//! - [`fire`]: berkelanjutan, hidup untuk semua `t >= 0` (tiap partikel
//!   berputar dalam siklusnya sendiri). Pemanggil yang mengatur kapan
//!   api menyala/padam, misalnya dengan berhenti memanggilnya.
//! - [`explosion`]: sekali ledak, `t` dalam `[0, EXPLOSION_DURATION]`
//!   (1,6 detik: kilat inti, bola api, lalu asap yang memudar).
//! - [`shield`]: berkelanjutan, hidup untuk semua `t >= 0` (kubah +
//!   cincin partikel berputar mengelilingi pusat).
//! - [`swap_burst`]: sekali tukar, `t` dalam `[0, SWAP_DURATION]`
//!   (1,2 detik: dua kolom spiral + jejak melengkung di antara titik).
//! - [`debris`]: sekali pecah, `t` dalam `[0, DEBRIS_DURATION]`
//!   (1,8 detik: pecahan balistik bergravitasi + debu).
//! - [`sparks`]: sekali percik, `t` dalam `[0, SPARKS_DURATION]`
//!   (0,9 detik: percikan kerucut searah `dir`).
//!
//! `t` negatif atau tidak finite selalu menghasilkan vec kosong.
//! Skala dunia mengikuti scene3d/cast (karakter ±1,8 satuan): ukuran
//! partikel di bawah ini dipilih untuk skala itu.

use crate::rgb;
use crate::scene3d::{Material3D, Mesh3D, Object3D, StyledObject3D, Texture3D, Transform3D, Vec3};
use crate::tiny_skia::Color;
use std::f32::consts::TAU;

/// Durasi total ledakan dalam detik (jendela [`explosion`]).
pub const EXPLOSION_DURATION: f32 = 1.6;
/// Durasi total tukar tempat dalam detik (jendela [`swap_burst`]).
pub const SWAP_DURATION: f32 = 1.2;
/// Durasi total pecahan batu dalam detik (jendela [`debris`]).
pub const DEBRIS_DURATION: f32 = 1.8;
/// Durasi total percikan dalam detik (jendela [`sparks`]).
pub const SPARKS_DURATION: f32 = 0.9;

/// Satu partikel hasil sample efek. `size` adalah diameter dunia quad
/// billboard-nya, `color` disimpan opak dan `alpha` (0..1) adalah
/// envelope umur partikel; keduanya digabung di [`append_particles`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle3D {
    pub position: Vec3,
    pub size: f32,
    pub color: Color,
    pub alpha: f32,
}

// ---------- hash deterministik & helper kecil ----------

/// Hash (seed, indeks partikel, salt) -> [0, 1). SplitMix64 finalizer:
/// murah, menyebar baik, dan stabil antar-platform/run karena murni
/// aritmetika integer. Salt membedakan kanal acak satu partikel
/// (arah, kecepatan, umur, ...) tanpa perlu state RNG berurutan,
/// sehingga jumlah partikel boleh berubah tanpa menggeser partikel lain.
fn hash01(seed: u32, index: u32, salt: u32) -> f32 {
    let mut x = (seed as u64)
        ^ ((index as u64) << 32)
        ^ (salt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // 24 bit teratas -> f32 eksak di [0, 1).
    (x >> 40) as f32 / 16_777_216.0
}

/// Acak deterministik di `[lo, hi)` untuk kanal `salt` partikel `index`.
fn range(seed: u32, index: u32, salt: u32, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * hash01(seed, index, salt)
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn smoothstep(edge0: f32, edge1: f32, v: f32) -> f32 {
    let u = clamp01((v - edge0) / (edge1 - edge0));
    u * u * (3.0 - 2.0 * u)
}

/// Envelope alpha dari umur ternormalisasi `u` (0 lahir, 1 mati):
/// fade-in cepat di awal, fade-out halus di akhir, tidak pernah
/// muncul/hilang mendadak di tengah jendela efek.
fn envelope(u: f32, fade_in: f32, fade_out_start: f32) -> f32 {
    smoothstep(0.0, fade_in, u) * (1.0 - smoothstep(fade_out_start, 1.0, u))
}

/// Campur dua warna di ruang sRGB byte seperti jalur render lain.
fn mix_color(a: Color, b: Color, u: f32) -> Color {
    let u = clamp01(u);
    Color::from_rgba(
        a.red() + (b.red() - a.red()) * u,
        a.green() + (b.green() - a.green()) * u,
        a.blue() + (b.blue() - a.blue()) * u,
        1.0,
    )
    .unwrap_or(b)
}

/// Ramp warna tiga pemberhentian: `a` di u=0, `b` di u=0,5, `c` di u=1.
fn ramp3(a: Color, b: Color, c: Color, u: f32) -> Color {
    if u < 0.5 {
        mix_color(a, b, u * 2.0)
    } else {
        mix_color(b, c, (u - 0.5) * 2.0)
    }
}

/// Arah satuan acak merata di bola dari dua kanal hash.
fn sphere_dir(seed: u32, index: u32, salt: u32) -> Vec3 {
    let y = range(seed, index, salt, -1.0, 1.0);
    let theta = range(seed, index, salt + 1, 0.0, TAU);
    let r = (1.0 - y * y).max(0.0).sqrt();
    Vec3::new(r * theta.cos(), y, r * theta.sin())
}

/// Basis ortonormal (u, v) tegak lurus `dir` (yang diasumsikan satuan),
/// untuk menyebar kerucut percikan di sekitar arah utama.
fn tangent_basis(dir: Vec3) -> (Vec3, Vec3) {
    let helper = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::new(1.0, 0.0, 0.0) };
    let u = dir.cross(helper).normalize();
    let v = dir.cross(u);
    (u, v)
}

/// `t` sah untuk disample: finite dan tidak sebelum efek dimulai.
fn t_valid(t: f32) -> bool {
    t.is_finite() && t >= 0.0
}

// ---------- api ----------

/// Api berkelanjutan di `origin` (titik pangkal/bawah api, mis. ujung
/// obor atau permukaan tanah). Hidup untuk semua `t >= 0`: tiap dari
/// `count` partikel berputar dalam siklus naiknya sendiri (periode
/// 0,55–0,95 detik, fase acak dari seed) sehingga apinya tidak pernah
/// serempak berkedip. Lidah api menyempit dan bergoyang saat naik,
/// warna putih-kuning di pangkal -> oranye -> merah gelap di ujung.
///
/// Tinggi lidah ±1,1–1,6 satuan, lebar pangkal ±0,7 satuan; skala
/// keseluruhan diatur pemanggil lewat posisi/jumlah, bukan parameter.
pub fn fire(origin: Vec3, t: f32, seed: u32, count: usize) -> Vec<Particle3D> {
    if !t_valid(t) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let i = i as u32;
        let period = range(seed, i, 1, 0.55, 0.95);
        let phase = hash01(seed, i, 2);
        // Umur ternormalisasi dalam siklus partikel ini.
        let u = (t / period + phase).fract();
        let height = range(seed, i, 3, 1.1, 1.6);
        // Posisi radial di pangkal, menyempit ke sumbu saat naik.
        let angle = range(seed, i, 4, 0.0, TAU);
        let radius = 0.35 * hash01(seed, i, 5).sqrt() * (1.0 - 0.75 * u);
        // Goyangan lidah api: makin besar di ujung, fase per partikel.
        let sway = 0.12 * u * (t * 6.0 + phase * TAU).sin();
        let position = origin
            + Vec3::new(
                angle.cos() * radius + sway,
                height * u,
                angle.sin() * radius + sway * 0.6,
            );
        let size = range(seed, i, 6, 0.34, 0.55) * (1.0 - 0.65 * u);
        let color = ramp3(
            rgb(255, 240, 190),
            rgb(255, 140, 30),
            rgb(160, 30, 10),
            u,
        );
        let alpha = 0.85 * envelope(u, 0.12, 0.55);
        out.push(Particle3D { position, size, color, alpha });
    }
    out
}

// ---------- ledakan ----------

/// Ledakan sekali jalan di `origin`, jendela `t` dalam
/// `[0, EXPLOSION_DURATION]` (1,6 detik); di luar itu kosong.
/// Tiga lapisan: kilat inti besar yang hanya hidup ±0,22 detik pertama,
/// ±70 partikel bola api melesat keluar (bias ke atas) lalu melambat
/// dan mendingin putih -> oranye -> merah gelap, dan ±26 partikel asap
/// abu yang naik perlahan, membesar, dan memudar sampai akhir jendela.
pub fn explosion(origin: Vec3, t: f32, seed: u32) -> Vec<Particle3D> {
    if !t_valid(t) || t > EXPLOSION_DURATION {
        return Vec::new();
    }
    let mut out = Vec::new();

    // Kilat inti: satu disc besar sangat terang di awal ledakan.
    if t < 0.22 {
        let u = t / 0.22;
        out.push(Particle3D {
            position: origin + Vec3::new(0.0, 0.25, 0.0),
            size: 1.2 + 2.2 * u,
            color: rgb(255, 246, 220),
            alpha: 0.95 * (1.0 - u),
        });
    }

    // Bola api: lahir serempak di t=0, kecepatan awal acak, gerak
    // melambat eksponensial (drag) agar tidak terbang tanpa batas.
    for i in 0..70u32 {
        let life = range(seed, i, 11, 0.45, 1.05);
        if t >= life {
            continue;
        }
        let u = t / life;
        let mut dir = sphere_dir(seed, i, 12);
        dir.y = dir.y * 0.7 + 0.45; // bias ke atas, jangan menembus tanah
        let dir = dir.normalize();
        let speed = range(seed, i, 14, 1.6, 4.2);
        // Jarak tempuh dengan drag k: v/k * (1 - e^{-k t}).
        let k = 2.6;
        let dist = speed / k * (1.0 - (-k * t).exp());
        let position = origin + dir * dist + Vec3::new(0.0, 0.55 * t * t, 0.0);
        let size = range(seed, i, 15, 0.30, 0.55) * (1.0 + 0.8 * u);
        let color = ramp3(
            rgb(255, 244, 200),
            rgb(255, 130, 25),
            rgb(120, 25, 8),
            u,
        );
        let alpha = 0.9 * envelope(u, 0.04, 0.5);
        out.push(Particle3D { position, size, color, alpha });
    }

    // Asap: lahir menyusul bola api, naik + mengembang, alpha rendah.
    // Umur dipilih agar birth+life selalu <= 1,55 < akhir jendela,
    // jadi tidak ada partikel terpotong mendadak di t=1,6.
    for i in 0..26u32 {
        let idx = 100 + i;
        let birth = range(seed, idx, 21, 0.05, 0.35);
        let life = range(seed, idx, 22, 0.8, 1.2).min(1.55 - birth);
        let age = t - birth;
        if age < 0.0 || age >= life {
            continue;
        }
        let u = age / life;
        let dir = sphere_dir(seed, idx, 23);
        let spread = range(seed, idx, 25, 0.3, 1.1);
        let position = origin
            + Vec3::new(dir.x * spread * (0.4 + u), 0.3 + 1.1 * u, dir.z * spread * (0.4 + u));
        let size = range(seed, idx, 26, 0.55, 0.9) * (1.0 + 1.3 * u);
        let grey = range(seed, idx, 27, 70.0, 115.0) as u8;
        let alpha = 0.38 * envelope(u, 0.18, 0.55);
        out.push(Particle3D {
            position,
            size,
            color: rgb(grey, grey, grey + 6),
            alpha,
        });
    }
    out
}

// ---------- perisai ----------

/// Perisai energi berkelanjutan: kubah/cincin partikel berputar di
/// sekitar `center` pada jarak ±`radius`. Hidup untuk semua `t >= 0`;
/// kosong bila `radius` tidak positif/finite. ±90 titik di kulit bola
/// (spiral sudut emas, deterministik tanpa seed pun tetap rapi — seed
/// menggeser fase kilau) berputar mengelilingi sumbu Y, ditambah
/// ±36 partikel cincin ekuator miring yang berputar lebih cepat.
/// Radius bernapas ±3% dan alpha berkelip halus per partikel.
pub fn shield(center: Vec3, radius: f32, t: f32, seed: u32) -> Vec<Particle3D> {
    if !t_valid(t) || !radius.is_finite() || radius <= 0.0 {
        return Vec::new();
    }
    let breathe = 1.0 + 0.03 * (t * 2.2).sin();
    let r = radius * breathe;
    let mut out = Vec::with_capacity(126);

    // Kulit kubah: spiral Fibonacci di bola, diputar mengelilingi Y.
    let shell = 90u32;
    let spin = t * 0.9;
    for i in 0..shell {
        // y tersebar merata -0,85..0,95 (kubah sedikit terbuka di bawah).
        let y = -0.85 + 1.8 * (i as f32 + 0.5) / shell as f32;
        let ring_r = (1.0 - y * y).max(0.0).sqrt();
        let theta = i as f32 * 2.399_963 + spin; // sudut emas
        let position = center
            + Vec3::new(ring_r * theta.cos(), y, ring_r * theta.sin()) * r;
        let twinkle = 0.55 + 0.45 * (t * 3.0 + hash01(seed, i, 31) * TAU).sin();
        let color = mix_color(rgb(70, 200, 255), rgb(220, 250, 255), hash01(seed, i, 32));
        out.push(Particle3D {
            position,
            size: range(seed, i, 33, 0.09, 0.16),
            color,
            alpha: 0.75 * twinkle,
        });
    }

    // Cincin ekuator miring 25 derajat, berputar berlawanan lebih cepat.
    let ring = 36u32;
    let tilt = 25.0f32.to_radians();
    for i in 0..ring {
        let idx = 200 + i;
        let theta = i as f32 / ring as f32 * TAU - t * 1.7;
        // Titik cincin di bidang XZ lalu dimiringkan mengelilingi sumbu X.
        let (x, z) = (theta.cos(), theta.sin());
        let position = center
            + Vec3::new(x, -z * tilt.sin(), z * tilt.cos()) * r;
        let twinkle = 0.6 + 0.4 * (t * 4.0 + hash01(seed, idx, 34) * TAU).sin();
        out.push(Particle3D {
            position,
            size: range(seed, idx, 35, 0.10, 0.17),
            color: rgb(140, 230, 255),
            alpha: 0.85 * twinkle,
        });
    }
    out
}

// ---------- tukar tempat / teleport ----------

/// Efek tukar tempat antara titik `a` dan `b`, jendela `t` dalam
/// `[0, SWAP_DURATION]` (1,2 detik); di luar itu kosong. Dua kolom
/// spiral naik setinggi ±2,2 satuan di kedua titik (sian di `a`,
/// ungu-magenta di `b`, berputar berlawanan arah) plus jejak partikel
/// melengkung yang mengalir `a -> b` lalu `b -> a` di antara keduanya,
/// seolah kedua sosok bertukar lewat jalur energi yang sama.
pub fn swap_burst(a: Vec3, b: Vec3, t: f32, seed: u32) -> Vec<Particle3D> {
    if !t_valid(t) || t > SWAP_DURATION {
        return Vec::new();
    }
    let mut out = Vec::new();

    // Kolom spiral di kedua titik. Seperti api, tiap partikel berputar
    // dalam siklus naiknya sendiri (periode 0,5–0,65 detik, fase acak)
    // sehingga selalu ada partikel muda dekat pangkal selama efek
    // berjalan; envelope global memudarkan seluruh kolom masuk/keluar
    // mengikuti jendela 1,2 detik.
    let global = envelope(t / SWAP_DURATION, 0.06, 0.78);
    for (side, base, color_a, color_b, spin_dir) in [
        (0u32, a, rgb(120, 240, 255), rgb(30, 140, 255), 1.0f32),
        (1u32, b, rgb(255, 150, 255), rgb(150, 60, 255), -1.0f32),
    ] {
        for i in 0..42u32 {
            let idx = side * 100 + i;
            let period = range(seed, idx, 41, 0.5, 0.65);
            let phase = hash01(seed, idx, 42);
            let u = (t / period + phase).fract();
            let angle = range(seed, idx, 43, 0.0, TAU) + spin_dir * u * period * 7.0;
            let radius = 0.30 * (1.0 - 0.45 * u) * range(seed, idx, 44, 0.6, 1.0);
            let position = base
                + Vec3::new(angle.cos() * radius, 2.2 * u, angle.sin() * radius);
            out.push(Particle3D {
                position,
                size: range(seed, idx, 45, 0.14, 0.26) * (1.0 - 0.4 * u),
                color: mix_color(color_a, color_b, u),
                alpha: 0.9 * global * envelope(u, 0.1, 0.6),
            });
        }
    }

    // Jejak di antara titik: dua arus berlawanan di busur yang sama.
    // Partikel di parameter s lahir saat gelombang arus mencapainya.
    for (flow, from, to, start) in [(0u32, a, b, 0.05f32), (1u32, b, a, 0.25f32)] {
        for i in 0..30u32 {
            let idx = 300 + flow * 100 + i;
            let s = (i as f32 + hash01(seed, idx, 51)) / 30.0;
            let birth = start + s * 0.4;
            let life = 0.45;
            let age = t - birth;
            if age < 0.0 || age >= life {
                continue;
            }
            let u = age / life;
            // Busur: naik di tengah lintasan, jitter kecil per partikel.
            let arc = (s * std::f32::consts::PI).sin() * 0.7;
            let jitter = Vec3::new(
                range(seed, idx, 52, -0.09, 0.09),
                range(seed, idx, 53, -0.09, 0.09) + arc,
                range(seed, idx, 54, -0.09, 0.09),
            );
            let position = from.lerp(to, s) + jitter;
            out.push(Particle3D {
                position,
                size: range(seed, idx, 55, 0.12, 0.22),
                color: mix_color(rgb(200, 245, 255), rgb(200, 140, 255), s),
                alpha: 0.85 * envelope(u, 0.15, 0.55),
            });
        }
    }
    out
}

// ---------- pecahan batu ----------

/// Pecahan batu/tanah sekali pecah dari `origin`, jendela `t` dalam
/// `[0, DEBRIS_DURATION]` (1,8 detik); di luar itu kosong. ±46 pecahan
/// balistik (kecepatan awal bias ke atas, gravitasi 9,8) berwarna
/// abu-cokelat yang mati saat menyentuh bidang tanah `y = origin.y`,
/// plus ±18 partikel debu cokelat muda yang mengembang dan memudar
/// lebih lama. Dirender sebagai SoftDisc, jadi pecahan terbaca sebagai
/// gumpalan kecil padat — ukuran sengaja kecil dan alpha tinggi.
pub fn debris(origin: Vec3, t: f32, seed: u32) -> Vec<Particle3D> {
    if !t_valid(t) || t > DEBRIS_DURATION {
        return Vec::new();
    }
    let gravity = 9.8;
    let mut out = Vec::new();

    for i in 0..46u32 {
        let angle = range(seed, i, 61, 0.0, TAU);
        let horizontal = range(seed, i, 62, 0.6, 3.2);
        let vy = range(seed, i, 63, 2.2, 6.2);
        // Waktu jatuh kembali ke bidang tanah origin.y.
        let t_hit = 2.0 * vy / gravity;
        if t >= t_hit {
            continue;
        }
        let u = t / t_hit;
        let position = origin
            + Vec3::new(
                angle.cos() * horizontal * t,
                vy * t - 0.5 * gravity * t * t,
                angle.sin() * horizontal * t,
            );
        // Warna batu: abu hangat bervariasi per pecahan.
        let base = range(seed, i, 64, 85.0, 150.0) as u8;
        let warm = range(seed, i, 65, 0.0, 28.0) as u8;
        out.push(Particle3D {
            position,
            size: range(seed, i, 66, 0.08, 0.28),
            color: rgb(base + warm, base + warm / 2, base),
            // Padat hampir sepanjang terbang, memudar sesaat sebelum mendarat.
            alpha: 0.95 * (1.0 - smoothstep(0.88, 1.0, u)),
        });
    }

    // Debu: menyebar rendah, mengembang, hidup sampai dekat akhir jendela.
    for i in 0..18u32 {
        let idx = 100 + i;
        let birth = range(seed, idx, 71, 0.0, 0.25);
        let life = range(seed, idx, 72, 0.9, 1.5).min(DEBRIS_DURATION - 0.05 - birth);
        let age = t - birth;
        if age < 0.0 || age >= life {
            continue;
        }
        let u = age / life;
        let angle = range(seed, idx, 73, 0.0, TAU);
        let spread = range(seed, idx, 74, 0.4, 1.6) * u;
        let position = origin
            + Vec3::new(angle.cos() * spread, 0.15 + 0.5 * u, angle.sin() * spread);
        out.push(Particle3D {
            position,
            size: range(seed, idx, 75, 0.4, 0.7) * (1.0 + 1.2 * u),
            color: rgb(178, 152, 120),
            alpha: 0.32 * envelope(u, 0.15, 0.5),
        });
    }
    out
}

// ---------- percikan ----------

/// Percikan (bunga api) sekali percik dari `origin` searah `dir`,
/// jendela `t` dalam `[0, SPARKS_DURATION]` (0,9 detik); di luar itu
/// kosong. ±60 percikan menyebar dalam kerucut ±25 derajat di sekitar
/// `dir` (vektor nol/tidak finite diperlakukan sebagai arah atas),
/// melesat cepat lalu melambat dan jatuh ringan, mendingin
/// putih -> kuning -> oranye. Cocok untuk benturan pedang/perisai:
/// arahkan `dir` menjauhi permukaan yang kena pukul.
pub fn sparks(origin: Vec3, dir: Vec3, t: f32, seed: u32) -> Vec<Particle3D> {
    if !t_valid(t) || t > SPARKS_DURATION {
        return Vec::new();
    }
    let main = if dir.length() > 1e-6 && dir.length().is_finite() {
        dir.normalize()
    } else {
        Vec3::Y
    };
    let (u_axis, v_axis) = tangent_basis(main);
    let mut out = Vec::new();

    for i in 0..60u32 {
        let birth = range(seed, i, 81, 0.0, 0.12);
        let life = range(seed, i, 82, 0.25, 0.75).min(SPARKS_DURATION - 0.02 - birth);
        let age = t - birth;
        if age < 0.0 || age >= life {
            continue;
        }
        let u = age / life;
        // Arah dalam kerucut: miring dari sumbu utama sebesar sudut acak.
        let cone = range(seed, i, 83, 0.0, 0.45); // radian, ±25 derajat
        let around = range(seed, i, 84, 0.0, TAU);
        let dir_i = (main * cone.cos()
            + (u_axis * around.cos() + v_axis * around.sin()) * cone.sin())
        .normalize();
        let speed = range(seed, i, 85, 3.0, 8.0);
        // Drag kuat khas percikan kecil + gravitasi ringan.
        let k = 3.2;
        let dist = speed / k * (1.0 - (-k * age).exp());
        let position = origin + dir_i * dist + Vec3::new(0.0, -2.2 * age * age, 0.0);
        out.push(Particle3D {
            position,
            size: range(seed, i, 86, 0.05, 0.11),
            color: ramp3(rgb(255, 252, 235), rgb(255, 205, 70), rgb(255, 110, 20), u),
            alpha: envelope(u, 0.05, 0.45),
        });
    }
    out
}

// ---------- jembatan ke scene ----------

/// Ubah partikel jadi objek billboard `SoftDisc` emissive dan tambahkan
/// ke `objects`. Jumlah objek yang ditambahkan selalu sama dengan
/// `particles.len()` (partikel degenerat dijepit ke nilai aman, bukan
/// dibuang, agar pemanggil bisa mengandalkan hitungannya).
///
/// `quad` dipinjam oleh semua objek hasil (lifetime `'a`): bangun
/// sekali per frame/scene, mis. `Mesh3D::quad(1.0, 1.0, rgb(255,255,255))`
/// — putih agar warna muka tidak mengalikan tint partikel. Ukuran
/// partikel menjadi skala x/y transform (diameter dunia untuk quad
/// 1×1), tint adalah warna partikel dengan alpha envelope-nya, dan
/// emissive penuh agar partikel menyala tanpa tergantung lampu scene.
pub fn append_particles<'a>(
    objects: &mut Vec<StyledObject3D<'a>>,
    quad: &'a Mesh3D,
    particles: &[Particle3D],
) {
    objects.reserve(particles.len());
    for p in particles {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let size = finite(p.size, 0.1).clamp(0.001, 64.0);
        let alpha = (p.color.alpha() * finite(p.alpha, 0.0)).clamp(0.0, 1.0);
        let tint = Color::from_rgba(p.color.red(), p.color.green(), p.color.blue(), alpha)
            .unwrap_or(p.color);
        let object = Object3D::new(
            quad,
            Transform3D::at(
                finite(p.position.x, 0.0),
                finite(p.position.y, 0.0),
                finite(p.position.z, 0.0),
            )
            .scaled(size, size, 1.0),
        )
        .with_tint(tint)
        .with_emissive(1.0);
        objects.push(
            StyledObject3D::new(object)
                .with_material(Material3D::textured(Texture3D::SoftDisc, 1.0))
                .billboard(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asal() -> Vec3 {
        Vec3::new(1.0, 2.0, -3.0)
    }

    /// Semua sample di beberapa t representatif, untuk tes lintas efek.
    fn semua_sample(t: f32, seed: u32) -> Vec<(&'static str, Vec<Particle3D>)> {
        vec![
            ("fire", fire(asal(), t, seed, 40)),
            ("explosion", explosion(asal(), t, seed)),
            ("shield", shield(asal(), 1.4, t, seed)),
            (
                "swap_burst",
                swap_burst(asal(), Vec3::new(5.0, 2.0, -3.0), t, seed),
            ),
            ("debris", debris(asal(), t, seed)),
            ("sparks", sparks(asal(), Vec3::new(1.0, 0.5, 0.0), t, seed)),
        ]
    }

    #[test]
    fn deterministik_seed_sama_hasil_sama_persis() {
        for t in [0.0, 0.13, 0.5, 0.9, 1.4] {
            for ((nama, a), (_, b)) in semua_sample(t, 42).iter().zip(semua_sample(t, 42).iter()) {
                assert_eq!(a, b, "{nama} t={t} harus deterministik");
            }
        }
        // Seed beda harus mengubah hasil (bukan sekadar mengabaikan seed).
        let a = explosion(asal(), 0.4, 1);
        let b = explosion(asal(), 0.4, 2);
        assert_ne!(a, b);
        let a = fire(asal(), 0.4, 1, 40);
        let b = fire(asal(), 0.4, 2, 40);
        assert_ne!(a, b);
    }

    #[test]
    fn jendela_umur_ledakan_kosong_di_luar() {
        assert!(explosion(asal(), -0.01, 7).is_empty(), "sebelum mulai kosong");
        assert!(
            explosion(asal(), EXPLOSION_DURATION + 0.01, 7).is_empty(),
            "sesudah selesai kosong"
        );
        assert!(!explosion(asal(), 0.05, 7).is_empty(), "awal ledakan hidup");
        assert!(!explosion(asal(), 0.8, 7).is_empty(), "tengah ledakan hidup");
        // Efek sekali jalan lain mengikuti jendelanya masing-masing.
        assert!(swap_burst(asal(), asal(), -0.1, 7).is_empty());
        assert!(swap_burst(asal(), asal(), SWAP_DURATION + 0.1, 7).is_empty());
        assert!(debris(asal(), -0.1, 7).is_empty());
        assert!(debris(asal(), DEBRIS_DURATION + 0.1, 7).is_empty());
        assert!(sparks(asal(), Vec3::Y, -0.1, 7).is_empty());
        assert!(sparks(asal(), Vec3::Y, SPARKS_DURATION + 0.1, 7).is_empty());
        // t tidak finite tidak pernah menghasilkan partikel.
        assert!(explosion(asal(), f32::NAN, 7).is_empty());
        assert!(fire(asal(), f32::INFINITY, 7, 10).is_empty());
        // Efek berkelanjutan hidup selama t >= 0, kosong sebelum mulai.
        assert!(fire(asal(), -0.1, 7, 10).is_empty());
        assert_eq!(fire(asal(), 30.0, 7, 10).len(), 10);
        assert!(shield(asal(), 1.4, -0.1, 7).is_empty());
        assert!(!shield(asal(), 1.4, 30.0, 7).is_empty());
        assert!(shield(asal(), 0.0, 0.5, 7).is_empty(), "radius nol kosong");
    }

    #[test]
    fn shield_partikel_di_sekitar_radius() {
        let center = asal();
        let radius = 1.4;
        for t in [0.0, 0.7, 2.3] {
            let ps = shield(center, radius, t, 9);
            assert!(ps.len() > 100, "kubah+cincin cukup rapat: {}", ps.len());
            for p in &ps {
                let d = (p.position - center).length();
                assert!(
                    (0.9 * radius..=1.1 * radius).contains(&d),
                    "jarak {d} harus di sekitar radius {radius} (t={t})"
                );
            }
        }
    }

    #[test]
    fn swap_burst_punya_partikel_dekat_kedua_titik() {
        let a = Vec3::new(-2.0, 0.0, 0.0);
        let b = Vec3::new(3.0, 0.0, 1.0);
        for t in [0.3, 0.6, 0.9] {
            let ps = swap_burst(a, b, t, 5);
            assert!(!ps.is_empty(), "swap hidup di t={t}");
            let dekat_a = ps.iter().any(|p| (p.position - a).length() < 0.8);
            let dekat_b = ps.iter().any(|p| (p.position - b).length() < 0.8);
            assert!(dekat_a, "ada partikel dekat titik a di t={t}");
            assert!(dekat_b, "ada partikel dekat titik b di t={t}");
            // Jejak di antara: ada partikel yang jauh dari kedua kolom.
            let di_tengah = ps.iter().any(|p| {
                (p.position - a).length() > 1.2 && (p.position - b).length() > 1.2
            });
            assert!(di_tengah, "ada jejak di antara titik di t={t}");
        }
    }

    #[test]
    fn alpha_dan_size_dalam_rentang_waras() {
        for t in [0.0, 0.1, 0.35, 0.7, 1.1, 1.55] {
            for (nama, ps) in semua_sample(t, 123) {
                for p in &ps {
                    assert!(
                        (0.0..=1.0).contains(&p.alpha),
                        "{nama} alpha {} di luar 0..1 (t={t})",
                        p.alpha
                    );
                    assert!(
                        p.size > 0.0 && p.size <= 4.0,
                        "{nama} size {} tidak waras (t={t})",
                        p.size
                    );
                    assert!(
                        p.position.x.is_finite()
                            && p.position.y.is_finite()
                            && p.position.z.is_finite(),
                        "{nama} posisi tidak finite (t={t})"
                    );
                }
            }
        }
    }

    #[test]
    fn append_menghasilkan_jumlah_objek_sama() {
        let quad = Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255));
        let mut objects: Vec<StyledObject3D> = Vec::new();
        let ps = explosion(asal(), 0.4, 3);
        append_particles(&mut objects, &quad, &ps);
        assert_eq!(objects.len(), ps.len());
        // Menambah lagi menumpuk, bukan mengganti.
        let api = fire(asal(), 0.4, 3, 25);
        append_particles(&mut objects, &quad, &api);
        assert_eq!(objects.len(), ps.len() + api.len());
        // Semua objek hasil adalah billboard SoftDisc emissive penuh,
        // berskala mengikuti size partikel dan ber-alpha envelope-nya.
        for (obj, p) in objects.iter().zip(ps.iter().chain(api.iter())) {
            assert!(obj.billboard);
            assert_eq!(obj.material.texture, Texture3D::SoftDisc);
            assert_eq!(obj.object.emissive, 1.0);
            assert_eq!(obj.object.transform.position, p.position);
            assert!((obj.object.transform.scale.x - p.size).abs() < 1e-6);
            assert!((obj.object.tint.alpha() - p.alpha).abs() < 1e-6);
        }
        // Daftar kosong tidak menambah apa-apa.
        append_particles(&mut objects, &quad, &[]);
        assert_eq!(objects.len(), ps.len() + api.len());
    }
}
