//! Artikulasi karakter hierarkis untuk scene3d — pengganti skinning
//! untuk karakter bloky episode action (tukar tempat, tim pahlawan
//! lawan monster gerbang, api/batu/terbang/perisai).
//!
//! Modelnya sengaja sederhana dan murni per frame seperti sisa engine:
//! - `Rig3D` = daftar `Joint3D` (nama, induk, offset dari induk).
//!   Induk **wajib** muncul sebelum anak (indeks induk < indeks anak),
//!   sehingga matriks dunia cukup dihitung satu lintasan berurutan.
//! - `Pose3D` = posisi root + rotasi Euler derajat per joint.
//!   Pose prosedural (`idle`, `run`, `fly`, `punch`, `shield_stance`,
//!   `cast_swap`, `monster_slam`) murni deterministik dari `t`:
//!   tanpa state, tanpa acak, aman dirender paralel per chunk.
//! - `RigPart` = mesh yang ditempel ke satu joint dengan transform
//!   lokal; `append_rig` mengubahnya jadi `StyledObject3D` siap render.
//!
//! Konvensi sumbu mengikuti `cast`/`scene3d`: Y ke atas, karakter
//! menghadap **+Z** pada yaw 0, rotasi Euler derajat x=pitch, y=yaw,
//! z=roll dengan urutan `Ry * Rx * Rz` (lihat `Mat4::from_trs`).
//! Akibatnya untuk anggota badan yang menggantung ke bawah:
//! - pitch **negatif** = ayun ke depan (+Z), pitch positif = ke belakang;
//! - torso/kepala pitch positif = mencondong ke depan;
//! - siku menekuk ke depan = pitch negatif, lutut menekuk (tumit ke
//!   belakang) = pitch positif;
//! - roll membuka lengan menjauhi badan: kiri z negatif, kanan z positif.
//!
//! Proporsi `humanoid()` disamakan dengan karakter `cast` (tinggi
//! ±3,12): pinggul di y=1,12, bahu y=2,20, pusat kepala y=2,72,
//! lengan/kaki dua segmen @0,56. Posisi root pose adalah **tanah di
//! bawah karakter** (seperti `pos` pada `cast::push_character`);
//! offset joint root yang mengangkatnya ke tinggi pinggul, jadi rotasi
//! root berputar di pinggul (condong terbang, terpental, dsb).
//! `monster()` memakai urutan indeks yang sama untuk joint bersama
//! (lebih besar, lengan jauh lebih panjang) ditambah tanduk + rahang,
//! sehingga pose humanoid tetap masuk akal dipakai monster dan
//! sebaliknya pose monster pada humanoid mengabaikan joint ekstra.
//!
//! Pemetaan part yang disarankan (mesh `cast::CastMeshes`):
//! torso di `TORSO` lokal identitas; kepala di `KEPALA` identitas;
//! lengan atas di `BAHU_*` lokal y=−0,28, lengan bawah di `SIKU_*`
//! lokal y=−0,28, tangan di `PERGELANGAN_*` identitas; paha di
//! `PINGGUL_*` lokal y=−0,28, betis di `LUTUT_*` lokal y=−0,28,
//! sepatu di `PERGELANGAN_KAKI_*` lokal (0, 0,08, 0,09). Perisai/
//! senjata/api ditempel di `PERGELANGAN_*`, efek tukar tempat di
//! `TORSO`, tanduk di `TANDUK_*`, rahang bawah di `RAHANG`.
//!
//! ```rust
//! use vox_engine::rig::{append_rig, joint, Pose3D, Rig3D, RigPart};
//! use vox_engine::scene3d::{Mesh3D, Transform3D, Vec3};
//! use vox_engine::rgb;
//!
//! let rig = Rig3D::humanoid();
//! let mesh = Mesh3D::cube_solid(0.8, rgb(255, 255, 255));
//! let pose = Pose3D::punch(0.5).translated(Vec3::new(1.0, 0.0, 2.0));
//! let parts = [RigPart::new(joint::KEPALA, &mesh)
//!     .with_local(Transform3D::identity())];
//! let mut objs = Vec::new();
//! append_rig(&mut objs, &rig, &pose, &parts);
//! assert_eq!(objs.len(), 1);
//! ```

use crate::rgb;
use crate::scene3d::{Mat4, Material3D, Mesh3D, Object3D, StyledObject3D, Transform3D, Vec3};
use crate::tiny_skia::Color;

/// Indeks joint bersama `humanoid()` dan `monster()` (urutan sama;
/// tanduk/rahang hanya ada di monster). Pakai konstanta ini atau
/// `Rig3D::joint_index("bahu_kiri")` agar tidak menebak angka.
pub mod joint {
    pub const ROOT: usize = 0;
    pub const TORSO: usize = 1;
    pub const KEPALA: usize = 2;
    pub const BAHU_KIRI: usize = 3;
    pub const SIKU_KIRI: usize = 4;
    pub const PERGELANGAN_KIRI: usize = 5;
    pub const BAHU_KANAN: usize = 6;
    pub const SIKU_KANAN: usize = 7;
    pub const PERGELANGAN_KANAN: usize = 8;
    pub const PINGGUL_KIRI: usize = 9;
    pub const LUTUT_KIRI: usize = 10;
    pub const PERGELANGAN_KAKI_KIRI: usize = 11;
    pub const PINGGUL_KANAN: usize = 12;
    pub const LUTUT_KANAN: usize = 13;
    pub const PERGELANGAN_KAKI_KANAN: usize = 14;
    /// Hanya monster.
    pub const TANDUK_KIRI: usize = 15;
    /// Hanya monster.
    pub const TANDUK_KANAN: usize = 16;
    /// Hanya monster: engsel rahang bawah (pitch positif = membuka).
    pub const RAHANG: usize = 17;
}

pub const HUMANOID_JOINT_COUNT: usize = 15;
pub const MONSTER_JOINT_COUNT: usize = 18;

/// Satu sendi: pivot di `offset` dari pivot induk (ruang induk saat
/// istirahat), berputar di pivotnya sendiri mengikuti pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint3D {
    pub name: &'static str,
    /// Indeks induk; wajib `<` indeks joint ini. `None` = root.
    pub parent: Option<usize>,
    pub offset: Vec3,
}

impl Joint3D {
    pub fn new(name: &'static str, parent: Option<usize>, offset: Vec3) -> Self {
        Self { name, parent, offset }
    }
}

/// Kerangka artikulasi: daftar joint berurutan induk-sebelum-anak.
#[derive(Clone, Debug)]
pub struct Rig3D {
    pub joints: Vec<Joint3D>,
}

impl Rig3D {
    /// Rig kustom; panik bila urutan induk tidak valid (lihat
    /// `validate` untuk versi yang mengembalikan `Result`).
    pub fn new(joints: Vec<Joint3D>) -> Self {
        let rig = Self { joints };
        if let Err(e) = rig.validate() {
            panic!("{e}");
        }
        rig
    }

    /// Periksa invariant: tidak kosong, tiap induk ada dan muncul
    /// sebelum anaknya. Nama duplikat tidak dilarang, tetapi
    /// `joint_index` mengembalikan yang pertama.
    pub fn validate(&self) -> Result<(), String> {
        if self.joints.is_empty() {
            return Err("rig: daftar joint kosong".to_string());
        }
        for (i, j) in self.joints.iter().enumerate() {
            if let Some(p) = j.parent {
                if p >= i {
                    return Err(format!(
                        "rig: induk joint {i} ({}) adalah {p}, wajib < {i} (induk sebelum anak)",
                        j.name
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.joints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Pahlawan bloky seproporsi `cast`: root/pinggul, torso, kepala,
    /// bahu–siku–pergelangan dan pinggul–lutut–pergelangan kaki
    /// kiri/kanan (15 joint, indeks di modul `joint`).
    pub fn humanoid() -> Self {
        use joint::*;
        let j = |name, parent, x, y, z| Joint3D::new(name, parent, Vec3::new(x, y, z));
        Self::new(vec![
            j("root", None, 0.0, 1.12, 0.0),
            j("torso", Some(ROOT), 0.0, 0.58, 0.0),
            j("kepala", Some(TORSO), 0.0, 1.02, 0.0),
            j("bahu_kiri", Some(TORSO), -0.80, 0.50, 0.0),
            j("siku_kiri", Some(BAHU_KIRI), 0.0, -0.56, 0.0),
            j("pergelangan_kiri", Some(SIKU_KIRI), 0.0, -0.56, 0.0),
            j("bahu_kanan", Some(TORSO), 0.80, 0.50, 0.0),
            j("siku_kanan", Some(BAHU_KANAN), 0.0, -0.56, 0.0),
            j("pergelangan_kanan", Some(SIKU_KANAN), 0.0, -0.56, 0.0),
            j("pinggul_kiri", Some(ROOT), -0.29, 0.0, 0.0),
            j("lutut_kiri", Some(PINGGUL_KIRI), 0.0, -0.56, 0.0),
            j("pergelangan_kaki_kiri", Some(LUTUT_KIRI), 0.0, -0.56, 0.0),
            j("pinggul_kanan", Some(ROOT), 0.29, 0.0, 0.0),
            j("lutut_kanan", Some(PINGGUL_KANAN), 0.0, -0.56, 0.0),
            j("pergelangan_kaki_kanan", Some(LUTUT_KANAN), 0.0, -0.56, 0.0),
        ])
    }

    /// Monster gerbang: indeks joint bersama sama seperti humanoid,
    /// tetapi badan jauh lebih besar (±4,3 tinggi), lengan dua segmen
    /// @1,00 sampai hampir menyentuh tanah, kaki pendek kekar, plus
    /// `tanduk_kiri`, `tanduk_kanan`, dan `rahang` (18 joint).
    pub fn monster() -> Self {
        use joint::*;
        let j = |name, parent, x, y, z| Joint3D::new(name, parent, Vec3::new(x, y, z));
        Self::new(vec![
            j("root", None, 0.0, 1.45, 0.0),
            j("torso", Some(ROOT), 0.0, 0.85, 0.0),
            j("kepala", Some(TORSO), 0.0, 1.35, 0.0),
            j("bahu_kiri", Some(TORSO), -1.15, 0.75, 0.0),
            j("siku_kiri", Some(BAHU_KIRI), 0.0, -1.00, 0.0),
            j("pergelangan_kiri", Some(SIKU_KIRI), 0.0, -1.00, 0.0),
            j("bahu_kanan", Some(TORSO), 1.15, 0.75, 0.0),
            j("siku_kanan", Some(BAHU_KANAN), 0.0, -1.00, 0.0),
            j("pergelangan_kanan", Some(SIKU_KANAN), 0.0, -1.00, 0.0),
            j("pinggul_kiri", Some(ROOT), -0.45, 0.0, 0.0),
            j("lutut_kiri", Some(PINGGUL_KIRI), 0.0, -0.72, 0.0),
            j("pergelangan_kaki_kiri", Some(LUTUT_KIRI), 0.0, -0.73, 0.0),
            j("pinggul_kanan", Some(ROOT), 0.45, 0.0, 0.0),
            j("lutut_kanan", Some(PINGGUL_KANAN), 0.0, -0.72, 0.0),
            j("pergelangan_kaki_kanan", Some(LUTUT_KANAN), 0.0, -0.73, 0.0),
            j("tanduk_kiri", Some(KEPALA), -0.42, 0.55, 0.0),
            j("tanduk_kanan", Some(KEPALA), 0.42, 0.55, 0.0),
            j("rahang", Some(KEPALA), 0.0, -0.45, 0.25),
        ])
    }

    /// Matriks dunia tiap joint untuk `pose`, satu lintasan berurutan
    /// (induk sebelum anak). Lokal joint = `T(offset) * R(euler)`;
    /// root ditambah `T(pose.root_position)` di depannya. Rotasi pose
    /// yang kurang dari jumlah joint dianggap nol, yang lebih diabaikan
    /// (pose monster aman dipakai humanoid). Panik bila ada induk
    /// yang tidak mendahului anaknya.
    pub fn world_matrices(&self, pose: &Pose3D) -> Vec<Mat4> {
        let mut out: Vec<Mat4> = Vec::with_capacity(self.joints.len());
        for (i, j) in self.joints.iter().enumerate() {
            let local = Mat4::from_trs(j.offset, pose.rotation(i), Vec3::new(1.0, 1.0, 1.0));
            let world = match j.parent {
                None => Mat4::translation(pose.root_position).mul(local),
                Some(p) if p < i => out[p].mul(local),
                Some(p) => panic!(
                    "rig: induk joint {i} ({}) adalah {p}, wajib < {i} (induk sebelum anak)",
                    j.name
                ),
            };
            out.push(world);
        }
        out
    }

    /// Posisi dunia pivot satu joint (untuk efek: titik api di tangan,
    /// pusat perisai, jejak tukar tempat, target kamera).
    pub fn joint_world_position(&self, pose: &Pose3D, joint: usize) -> Vec3 {
        self.world_matrices(pose)[joint].transform_point(Vec3::ZERO)
    }

    /// Posisi dunia semua pivot joint, seurutan dengan `joints`.
    pub fn joint_world_positions(&self, pose: &Pose3D) -> Vec<Vec3> {
        self.world_matrices(pose)
            .iter()
            .map(|m| m.transform_point(Vec3::ZERO))
            .collect()
    }
}

/// Pose satu frame: posisi root (tanah di bawah karakter, sebelum
/// offset pinggul) + rotasi Euler derajat per joint.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose3D {
    pub root_position: Vec3,
    pub rotations: Vec<Vec3>,
}

impl Pose3D {
    /// Pose istirahat (semua rotasi nol) untuk `joint_count` joint.
    pub fn new(joint_count: usize) -> Self {
        Self { root_position: Vec3::ZERO, rotations: vec![Vec3::ZERO; joint_count] }
    }

    /// Rotasi joint `i`; nol bila pose lebih pendek dari rig.
    pub fn rotation(&self, i: usize) -> Vec3 {
        self.rotations.get(i).copied().unwrap_or(Vec3::ZERO)
    }

    /// Pasang rotasi joint, memanjangkan daftar bila perlu.
    pub fn set_rotation(&mut self, i: usize, rotation_deg: Vec3) {
        if i >= self.rotations.len() {
            self.rotations.resize(i + 1, Vec3::ZERO);
        }
        self.rotations[i] = rotation_deg;
    }

    /// Geser root sejauh `delta` (menambah bob/lunge bawaan pose).
    /// Ini cara biasa menempatkan pose prosedural di dunia:
    /// `Pose3D::run(t).translated(pos_tanah)`.
    pub fn translated(mut self, delta: Vec3) -> Self {
        self.root_position = self.root_position + delta;
        self
    }

    /// Pasang posisi root absolut (mengganti bob/lunge bawaan pose).
    pub fn with_root_position(mut self, position: Vec3) -> Self {
        self.root_position = position;
        self
    }

    /// Arah hadap karakter: yaw root derajat (0 = +Z), pitch/roll
    /// root bawaan pose dipertahankan.
    pub fn with_yaw(mut self, yaw_deg: f32) -> Self {
        let mut r = self.rotation(joint::ROOT);
        r.y = yaw_deg;
        self.set_rotation(joint::ROOT, r);
        self
    }

    /// Campur dua pose (transisi antar-pose di episode): posisi dan
    /// rotasi di-lerp lurus per komponen, `t` di-clamp 0..1. Sudut
    /// tidak dibungkus ke jalur terpendek — jaga yaw kedua pose
    /// berdekatan bila tidak ingin berputar jauh.
    pub fn blend(&self, other: &Pose3D, t: f32) -> Pose3D {
        let t = t.clamp(0.0, 1.0);
        let n = self.rotations.len().max(other.rotations.len());
        Pose3D {
            root_position: self.root_position.lerp(other.root_position, t),
            rotations: (0..n).map(|i| self.rotation(i).lerp(other.rotation(i), t)).collect(),
        }
    }

    fn base() -> Self {
        // Selalu sepanjang monster agar pose yang sama utuh di kedua
        // rig; joint ekstra humanoid tidak ada, rotasinya diabaikan.
        Self::new(MONSTER_JOINT_COUNT)
    }

    /// Berdiri santai bernapas; `t` detik kontinu. Kepala menoleh
    /// pelan, lengan menggantung sedikit terbuka.
    pub fn idle(t: f32) -> Self {
        use joint::*;
        let breath = (t * 1.9).sin();
        let sway = (t * 0.9).sin();
        let mut p = Self::base();
        p.root_position.y = 0.012 * breath;
        rot(&mut p, TORSO, 2.0 + 1.2 * breath, 0.0, 1.5 * sway);
        rot(&mut p, KEPALA, -1.0 + breath, 7.0 * (t * 0.55).sin(), 0.0);
        rot(&mut p, BAHU_KIRI, 2.0 + 2.0 * breath, 0.0, -7.0 - 1.5 * breath);
        rot(&mut p, SIKU_KIRI, -9.0 - 2.0 * breath, 0.0, 0.0);
        rot(&mut p, BAHU_KANAN, 2.0 - 2.0 * breath, 0.0, 7.0 + 1.5 * breath);
        rot(&mut p, SIKU_KANAN, -9.0 + 2.0 * breath, 0.0, 0.0);
        for (hip, knee, ankle, side) in [
            (PINGGUL_KIRI, LUTUT_KIRI, PERGELANGAN_KAKI_KIRI, -1.0f32),
            (PINGGUL_KANAN, LUTUT_KANAN, PERGELANGAN_KAKI_KANAN, 1.0),
        ] {
            rot(&mut p, hip, -2.0, 0.0, side * 2.0);
            rot(&mut p, knee, 4.0, 0.0, 0.0);
            rot(&mut p, ankle, -2.0, 0.0, 0.0);
        }
        p
    }

    /// Lari heroik; `t` detik kontinu (satu siklus penuh ±0,63 dtk).
    /// Kaki kiri/kanan berlawanan fase, lengan melawan kaki sesisi,
    /// lutut menekuk paling dalam di tengah ayunan ke depan.
    pub fn run(t: f32) -> Self {
        use joint::*;
        let ph = t * 10.0;
        let (s, c) = ph.sin_cos();
        let mut p = Self::base();
        p.root_position.y = 0.04 + 0.07 * c.abs();
        rot(&mut p, ROOT, 6.0, 7.0 * s, 3.0 * s);
        rot(&mut p, TORSO, 10.0, -13.0 * s, 0.0);
        rot(&mut p, KEPALA, -12.0, 6.0 * s, 0.0);
        // Kaki: pitch negatif = ke depan; kiri −50·sin, kanan lawannya.
        let leg_l = -50.0 * s;
        let leg_r = 50.0 * s;
        let knee_l = 10.0 + 58.0 * c.max(0.0);
        let knee_r = 10.0 + 58.0 * (-c).max(0.0);
        rot(&mut p, PINGGUL_KIRI, leg_l, 0.0, -2.0);
        rot(&mut p, LUTUT_KIRI, knee_l, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, -(leg_l + knee_l) * 0.55, 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, leg_r, 0.0, 2.0);
        rot(&mut p, LUTUT_KANAN, knee_r, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, -(leg_r + knee_r) * 0.55, 0.0, 0.0);
        // Lengan melawan kaki sesisi, siku menekuk gaya pelari.
        rot(&mut p, BAHU_KIRI, 42.0 * s, 0.0, -8.0);
        rot(&mut p, SIKU_KIRI, -82.0 + 10.0 * s, 0.0, 0.0);
        rot(&mut p, BAHU_KANAN, -42.0 * s, 0.0, 8.0);
        rot(&mut p, SIKU_KANAN, -82.0 - 10.0 * s, 0.0, 0.0);
        p
    }

    /// Terbang diagonal gaya pahlawan: badan condong 40° di pinggul,
    /// tangan kanan terjulur ke depan-atas, tangan kiri menyapu
    /// belakang, kaki menjuntai tertinggal. `t` detik kontinu;
    /// ketinggian terbang diatur posisi root oleh pemanggil.
    pub fn fly(t: f32) -> Self {
        use joint::*;
        let bob = (t * 2.3).sin();
        let mut p = Self::base();
        p.root_position.y = 0.08 * bob;
        rot(&mut p, ROOT, 40.0 + 3.0 * (t * 1.7).sin(), 0.0, 6.0 * (t * 1.3).sin());
        rot(&mut p, TORSO, 8.0, -6.0, 0.0);
        rot(&mut p, KEPALA, -34.0, 4.0, 0.0);
        rot(&mut p, BAHU_KANAN, -168.0 + 4.0 * bob, 0.0, 6.0);
        rot(&mut p, SIKU_KANAN, -6.0, 0.0, 0.0);
        rot(&mut p, BAHU_KIRI, 38.0, 0.0, -28.0);
        rot(&mut p, SIKU_KIRI, -18.0, 0.0, 0.0);
        rot(&mut p, PINGGUL_KIRI, 6.0, 0.0, -4.0);
        rot(&mut p, LUTUT_KIRI, 8.0, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, 25.0, 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, 14.0, 0.0, 4.0);
        rot(&mut p, LUTUT_KANAN, 18.0, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, 25.0, 0.0, 0.0);
        p
    }

    /// Satu pukulan tangan kanan; `t` 0..1 (di-clamp): 0 sikap jaga,
    /// 0,25 ancang-ancang bahu tertarik, **0,5 ekstensi maksimum**
    /// (lengan lurus ke depan, torso memutar, badan meluncur +Z),
    /// 1 kembali jaga. Tangan kiri menjaga dagu, kaki kuda-kuda.
    pub fn punch(t: f32) -> Self {
        use joint::*;
        let t = t.clamp(0.0, 1.0);
        // Amplop: −0,35 ancang-ancang, 0 jaga, 1 hantaman.
        let e = if t < 0.25 {
            -0.35 * smooth(t / 0.25)
        } else if t < 0.5 {
            -0.35 + 1.35 * smooth((t - 0.25) / 0.25)
        } else {
            1.0 - smooth((t - 0.5) / 0.5)
        };
        let m = |windup: f32, guard: f32, strike: f32| mix3(windup, guard, strike, e);
        let mut p = Self::base();
        p.root_position = Vec3::new(0.0, m(0.02, 0.0, -0.05), m(-0.06, 0.0, 0.20));
        rot(&mut p, ROOT, 0.0, m(8.0, 0.0, -10.0), 0.0);
        rot(&mut p, TORSO, m(4.0, 8.0, 14.0), m(20.0, 6.0, -28.0), m(0.0, 2.0, -4.0));
        rot(&mut p, KEPALA, 4.0, m(-14.0, -3.0, 16.0), 0.0);
        rot(&mut p, BAHU_KANAN, m(28.0, -32.0, -90.0), m(0.0, -8.0, -4.0), m(14.0, 10.0, 2.0));
        rot(&mut p, SIKU_KANAN, m(-118.0, -96.0, -2.0), 0.0, 0.0);
        rot(&mut p, BAHU_KIRI, m(-48.0, -44.0, -38.0), 0.0, m(-16.0, -14.0, -10.0));
        rot(&mut p, SIKU_KIRI, m(-108.0, -104.0, -96.0), 0.0, 0.0);
        rot(&mut p, PINGGUL_KIRI, m(-14.0, -16.0, -22.0), 0.0, -3.0);
        rot(&mut p, LUTUT_KIRI, m(14.0, 16.0, 20.0), 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, m(-4.0, -4.0, -2.0), 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, m(16.0, 18.0, 26.0), 0.0, 3.0);
        rot(&mut p, LUTUT_KANAN, m(10.0, 10.0, 8.0), 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, m(14.0, 16.0, 20.0), 0.0, 0.0);
        p
    }

    /// Sikap perisai: jongkok kuda-kuda, lengan kiri lurus ke depan
    /// menahan perisai (tempel mesh perisai di `PERGELANGAN_KIRI`),
    /// tangan kanan siap membalas. `t` detik kontinu untuk napas dan
    /// getar kecil lengan perisai menahan tekanan.
    pub fn shield_stance(t: f32) -> Self {
        use joint::*;
        let sway = (t * 1.7).sin();
        let tremor = (t * 11.0).sin() * 0.8;
        let mut p = Self::base();
        p.root_position = Vec3::new(0.0, -0.27 + 0.01 * sway, -0.04);
        rot(&mut p, ROOT, 4.0, 0.0, 2.0 * sway);
        rot(&mut p, TORSO, 16.0 + 1.5 * sway, 12.0, -3.0);
        rot(&mut p, KEPALA, -12.0, -8.0, 0.0);
        rot(&mut p, BAHU_KIRI, -74.0 + tremor, 10.0, -6.0);
        rot(&mut p, SIKU_KIRI, -16.0, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KIRI, -6.0, 0.0, 0.0);
        rot(&mut p, BAHU_KANAN, 30.0, 0.0, 18.0);
        rot(&mut p, SIKU_KANAN, -88.0, 0.0, 0.0);
        rot(&mut p, PINGGUL_KIRI, -58.0, 0.0, -4.0);
        rot(&mut p, LUTUT_KIRI, 78.0, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, -24.0, 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, -44.0, 0.0, 4.0);
        rot(&mut p, LUTUT_KANAN, 84.0, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, -44.0, 0.0, 0.0);
        p
    }

    /// Mengaktifkan kekuatan tukar tempat; `t` 0..1 (di-clamp):
    /// kedua lengan terangkat menyilang di atas kepala membentuk X,
    /// badan melengkung dan sedikit terangkat, **puncak di t=0,5**
    /// (momen episode menukar posisi root kedua tokoh + efek),
    /// lalu kembali santai di t=1.
    pub fn cast_swap(t: f32) -> Self {
        use joint::*;
        let t = t.clamp(0.0, 1.0);
        let e = (std::f32::consts::PI * t).sin();
        let mut p = Self::base();
        p.root_position.y = 0.14 * e;
        rot(&mut p, ROOT, -2.0 * e, 14.0 * e, 0.0);
        rot(&mut p, TORSO, -6.0 * e, -10.0 * e, 0.0);
        rot(&mut p, KEPALA, -14.0 * e, 0.0, 0.0);
        // Roll besar + siku hampir lurus: pergelangan benar-benar
        // menyilang sumbu badan di depan-atas kepala, bukan di
        // belakangnya (siku menekuk dalam memutar lengan bawah
        // ke belakang saat bahu sudah terangkat penuh).
        rot(&mut p, BAHU_KIRI, 4.0 - 149.0 * e, 0.0, -7.0 + 69.0 * e);
        rot(&mut p, SIKU_KIRI, -8.0 - 10.0 * e, 0.0, 0.0);
        rot(&mut p, BAHU_KANAN, 4.0 - 149.0 * e, 0.0, 7.0 - 69.0 * e);
        rot(&mut p, SIKU_KANAN, -8.0 - 10.0 * e, 0.0, 0.0);
        rot(&mut p, PINGGUL_KIRI, -10.0 * e, 0.0, -5.0 * e);
        rot(&mut p, LUTUT_KIRI, 16.0 * e, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, -6.0 * e, 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, -10.0 * e, 0.0, 5.0 * e);
        rot(&mut p, LUTUT_KANAN, 16.0 * e, 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, -6.0 * e, 0.0, 0.0);
        p
    }

    /// Hantaman dua tangan monster; `t` 0..1 (di-clamp): 0 sikap
    /// mengancam, 0,35 kedua lengan terangkat ke belakang + rahang
    /// mengaum, **0,55 hantaman** (torso membungkuk, tinju menghujam
    /// ke depan-bawah, badan menekan turun), ditahan sampai 0,78,
    /// pulih di 1. Dirancang untuk `monster()`; di humanoid joint
    /// tanduk/rahang tidak ada dan rotasinya diabaikan.
    pub fn monster_slam(t: f32) -> Self {
        use joint::*;
        let t = t.clamp(0.0, 1.0);
        // Kunci amplop: −1 ancang-ancang, 0 mengancam, 1 hantaman.
        let e = track(t, &[(0.0, 0.0), (0.35, -1.0), (0.55, 1.0), (0.78, 1.0), (1.0, 0.0)]);
        let m = |windup: f32, guard: f32, slam: f32| mix3(windup, guard, slam, e);
        let mut p = Self::base();
        p.root_position = Vec3::new(0.0, m(0.16, 0.0, -0.34), m(-0.08, 0.0, 0.22));
        rot(&mut p, ROOT, m(-6.0, 6.0, 20.0), 0.0, 0.0);
        rot(&mut p, TORSO, m(-16.0, 10.0, 42.0), 0.0, 0.0);
        rot(&mut p, KEPALA, m(-18.0, -4.0, 18.0), 0.0, 0.0);
        rot(&mut p, RAHANG, m(34.0, 6.0, 30.0), 0.0, 0.0);
        rot(&mut p, TANDUK_KIRI, m(-10.0, 0.0, 14.0), 0.0, 0.0);
        rot(&mut p, TANDUK_KANAN, m(-10.0, 0.0, 14.0), 0.0, 0.0);
        rot(&mut p, BAHU_KIRI, m(-172.0, -24.0, -96.0), 0.0, m(-24.0, -14.0, -8.0));
        rot(&mut p, SIKU_KIRI, m(-28.0, -38.0, -4.0), 0.0, 0.0);
        rot(&mut p, BAHU_KANAN, m(-172.0, -24.0, -96.0), 0.0, m(24.0, 14.0, 8.0));
        rot(&mut p, SIKU_KANAN, m(-28.0, -38.0, -4.0), 0.0, 0.0);
        rot(&mut p, PINGGUL_KIRI, m(-8.0, -14.0, -38.0), 0.0, -5.0);
        rot(&mut p, LUTUT_KIRI, m(12.0, 20.0, 52.0), 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KIRI, m(-6.0, -8.0, -18.0), 0.0, 0.0);
        rot(&mut p, PINGGUL_KANAN, m(-8.0, -14.0, -38.0), 0.0, 5.0);
        rot(&mut p, LUTUT_KANAN, m(12.0, 20.0, 52.0), 0.0, 0.0);
        rot(&mut p, PERGELANGAN_KAKI_KANAN, m(-6.0, -8.0, -18.0), 0.0, 0.0);
        p
    }
}

/// Hasil kunci kaki stance (foot-locked grounding, kritik Gemini
/// atas showcase v0.9: sepatu depan melayang saat bob puncak
/// karena seluruh hero diangkat bob). `hip` adalah posisi panggul
/// yang sudah dikunci, `knee` hasil IK dua segmen, `ankle` persis
/// target yang diminta (tidak digeser).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootLockedLeg {
    pub hip: Vec3,
    pub knee: Vec3,
    pub ankle: Vec3,
}

/// Kunci `hip_y` dari kaki stance yang menapak: ankle target tetap
/// persis di tempatnya (mis. sol sepatu di y=0, ankle di tinggi
/// pergelangan), dan tinggi panggul yang diinginkan (`hip.y`)
/// di-clamp ke rentang yang benar-benar bisa dicapai dua segmen
/// kaki (`upper_len` paha, `lower_len` betis) dari ankle itu.
/// Bob yang masih dalam rentang diserap tekukan lutut, bukan
/// mengangkat kaki; bob berlebih berhenti di kaki hampir lurus
/// (sisa tekuk `1e-3` agar lutut tidak snap/terbalik), bukan
/// menyeret ankle dari tanah. `pole` = arah tekuk lutut yang
/// diinginkan (karakter menghadap +Z: `Vec3::new(0.0, 0.0, 1.0)`).
///
/// Ini kebalikan animasi bob naif (angkat root, kaki ikut
/// melayang): di sini tanah yang jadi acuan, panggul yang
/// menyesuaikan. Murni deterministik, tanpa state.
pub fn foot_locked_leg(
    hip: Vec3,
    ankle_target: Vec3,
    upper_len: f32,
    lower_len: f32,
    pole: Vec3,
) -> FootLockedLeg {
    let upper = upper_len.max(1e-4);
    let lower = lower_len.max(1e-4);
    let dx = hip.x - ankle_target.x;
    let dz = hip.z - ankle_target.z;
    let horizontal2 = dx * dx + dz * dz;
    // Jarak panggul-ankle wajib di [|upper-lower|, upper+lower];
    // terjemahkan ke batas hip_y pada offset horizontal ini.
    let max_reach = (upper + lower - 1e-3).max(1e-3);
    let min_reach = (upper - lower).abs() + 1e-3;
    let max_dy = (max_reach * max_reach - horizontal2).max(0.0).sqrt();
    let min_dy = (min_reach * min_reach - horizontal2).max(0.0).sqrt();
    let hip_y = hip
        .y
        .clamp(ankle_target.y + min_dy, ankle_target.y + max_dy);
    let hip = Vec3::new(hip.x, hip_y, hip.z);

    // IK dua segmen analitik: proyeksi lutut pada sumbu
    // panggul->ankle sejauh `a`, tinggi tegak lurus `h`.
    let axis = ankle_target - hip;
    let dist = axis.length().clamp(min_reach, max_reach);
    let dir = if axis.length() > 1e-9 {
        axis * (1.0 / axis.length())
    } else {
        Vec3::new(0.0, -1.0, 0.0)
    };
    let a = (upper * upper - lower * lower + dist * dist) / (2.0 * dist);
    let h = (upper * upper - a * a).max(0.0).sqrt();
    // Komponen pole yang tegak lurus sumbu kaki = arah lutut.
    let mut bend = pole - dir * pole.dot(dir);
    if bend.length() < 1e-6 {
        bend = Vec3::new(0.0, 0.0, 1.0) - dir * dir.z;
    }
    let bend = bend.normalize();
    let knee = hip + dir * a + bend * h;
    FootLockedLeg { hip, knee, ankle: ankle_target }
}

/// Parameter contact shadow dari ketinggian kaki/badan di atas
/// tanah (helper desain Gemini, putaran foot-locked grounding;
/// diberikan belum ter-compile di pihaknya, di sini diterapkan
/// dan dibuktikan tes): makin tinggi, bayangan kontak makin
/// pudar dan makin lebar, falloff kuadratik
/// `1 / (1 + (h/0,45)^2)` — di tanah opacity/radius persis
/// basis, di h=0,45 opacity separuh, jauh di atas tanah nyaris
/// hilang tapi tetap melebar terbatas (maks 1,9x radius basis),
/// tidak meledak. Pasangan alami `Material3D::contact_shadow`
/// (opacity -> strength, radius -> skala decal).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactShadowParams {
    pub opacity: f32,
    pub radius: f32,
}

pub fn contact_shadow_params(
    height_above_ground: f32,
    base_opacity: f32,
    base_radius: f32,
) -> ContactShadowParams {
    let h = height_above_ground.max(0.0);
    let falloff = 1.0 / (1.0 + (h / 0.45) * (h / 0.45));
    ContactShadowParams {
        opacity: base_opacity.clamp(0.0, 1.0) * falloff,
        radius: base_radius.max(0.0) * (1.0 + 0.9 * (1.0 - falloff)),
    }
}

fn rot(p: &mut Pose3D, joint: usize, x_deg: f32, y_deg: f32, z_deg: f32) {
    p.set_rotation(joint, Vec3::new(x_deg, y_deg, z_deg));
}

/// Smoothstep 0..1 (ujung landai, tengah cepat).
fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Campur tiga kunci pose: `e` −1 = ancang-ancang, 0 = sikap tengah,
/// 1 = puncak aksi. Di luar rentang di-clamp ke kunci terdekat.
fn mix3(windup: f32, guard: f32, strike: f32, e: f32) -> f32 {
    if e < 0.0 {
        guard + (windup - guard) * (-e).clamp(0.0, 1.0)
    } else {
        guard + (strike - guard) * e.clamp(0.0, 1.0)
    }
}

/// Interpolasi halus antar kunci `(t, nilai)` yang terurut naik.
fn track(t: f32, keys: &[(f32, f32)]) -> f32 {
    if t <= keys[0].0 {
        return keys[0].1;
    }
    for w in keys.windows(2) {
        let ((t0, v0), (t1, v1)) = (w[0], w[1]);
        if t <= t1 {
            return v0 + (v1 - v0) * smooth((t - t0) / (t1 - t0).max(1e-6));
        }
    }
    keys[keys.len() - 1].1
}

/// Mesh yang ditempel ke satu joint: `local` adalah transform mesh
/// relatif pivot joint (mis. lengan atas y=−0,28 dari bahu).
#[derive(Clone, Copy, Debug)]
pub struct RigPart<'a> {
    pub joint: usize,
    pub mesh: &'a Mesh3D,
    pub local: Transform3D,
    pub material: Material3D,
    pub tint: Color,
    /// Sama seperti `Object3D::emissive`: 0 shading penuh, 1 warna
    /// dasar (api, mata menyala, perisai energi).
    pub emissive: f32,
}

impl<'a> RigPart<'a> {
    pub fn new(joint: usize, mesh: &'a Mesh3D) -> Self {
        Self {
            joint,
            mesh,
            local: Transform3D::identity(),
            material: Material3D::default(),
            tint: rgb(255, 255, 255),
            emissive: 0.0,
        }
    }
    pub fn with_local(mut self, local: Transform3D) -> Self {
        self.local = local;
        self
    }
    pub fn with_material(mut self, material: Material3D) -> Self {
        self.material = material;
        self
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

/// Dekomposisi matriks jadi `Transform3D` (posisi + Euler derajat +
/// skala) dengan konvensi `Mat4::from_trs` = `T * Ry * Rx * Rz * S`.
///
/// Eksak selama bagian 3×3-nya rotasi × skala diagonal (kolom
/// ortogonal) — dan itu selalu benar untuk hasil `append_rig`,
/// karena joint tidak membawa skala: matriks part =
/// `R_joint_total * T_lokal * R_lokal * S_lokal`, kolomnya tetap
/// ortogonal berapa pun sumbu rotasi tiap joint, jadi tidak ada
/// pendekatan "satu sumbu dominan" di sini. Batasnya: matriks umum
/// bershear (mis. skala non-seragam leluhur yang diputar) tidak bisa
/// diwakili TRS Euler; shear-nya dibuang oleh normalisasi kolom.
/// Skala negatif (cermin) dipertahankan lewat tanda skala x.
/// Di gimbal lock (pitch ±90°) roll dipilih 0, rotasinya tetap sama.
pub fn decompose_trs(m: Mat4) -> Transform3D {
    let a = &m.0;
    let position = Vec3::new(a[3], a[7], a[11]);
    // Kolom 3×3 = sumbu lokal terskala.
    let col = [
        Vec3::new(a[0], a[4], a[8]),
        Vec3::new(a[1], a[5], a[9]),
        Vec3::new(a[2], a[6], a[10]),
    ];
    let mut scale = Vec3::new(col[0].length(), col[1].length(), col[2].length());
    let inv = |l: f32| if l > 1e-9 { 1.0 / l } else { 0.0 };
    let mut r = [col[0] * inv(scale.x), col[1] * inv(scale.y), col[2] * inv(scale.z)];
    // Determinan negatif = cermin: balik sumbu x agar sisa rotasinya
    // proper, tanda cermin pindah ke skala x.
    if r[0].dot(r[1].cross(r[2])) < 0.0 {
        r[0] = -r[0];
        scale.x = -scale.x;
    }
    // R = Ry * Rx * Rz, kolom r[0..3]:
    // r[2].y = −sin(pitch); r[2] = (sin yaw·cos pitch, ·, cos yaw·cos pitch);
    // r[0].y = cos pitch·sin roll, r[1].y = cos pitch·cos roll.
    let pitch = (-r[2].y).clamp(-1.0, 1.0).asin();
    let (yaw, roll) = if pitch.cos().abs() > 1e-4 {
        (r[2].x.atan2(r[2].z), r[0].y.atan2(r[1].y))
    } else {
        // Gimbal lock: roll = 0, yaw dari baris pertama (r[0].x = cos yaw,
        // r[0].z = −sin yaw saat roll 0).
        ((-r[0].z).atan2(r[0].x), 0.0)
    };
    Transform3D {
        position,
        rotation_deg: Vec3::new(pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()),
        scale,
    }
}

/// Tempel semua `parts` ke `rig` dalam `pose`, dorong hasilnya ke
/// `objects` sebagai `StyledObject3D` (satu objek per part, urutan
/// sama). Matriks dunia joint dihitung sekali untuk semua part.
/// Panik bila `part.joint` di luar rig.
pub fn append_rig<'a>(
    objects: &mut Vec<StyledObject3D<'a>>,
    rig: &Rig3D,
    pose: &Pose3D,
    parts: &[RigPart<'a>],
) {
    let world = rig.world_matrices(pose);
    for part in parts {
        let joint_world = world.get(part.joint).unwrap_or_else(|| {
            panic!(
                "rig: part menempel ke joint {}, rig hanya punya {} joint",
                part.joint,
                rig.len()
            )
        });
        let transform = decompose_trs(joint_world.mul(part.local.matrix()));
        objects.push(
            StyledObject3D::new(
                Object3D::new(part.mesh, transform)
                    .with_tint(part.tint)
                    .with_emissive(part.emissive),
            )
            .with_material(part.material),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn humanoid_joint_count_and_parents_valid() {
        let rig = Rig3D::humanoid();
        assert_eq!(rig.len(), HUMANOID_JOINT_COUNT);
        assert_eq!(rig.len(), 15);
        assert!(rig.validate().is_ok());
        for (i, j) in rig.joints.iter().enumerate() {
            if let Some(p) = j.parent {
                assert!(p < i, "induk {p} tidak sebelum anak {i} ({})", j.name);
            }
        }
        // Nama unik dan bisa dicari.
        let mut names: Vec<&str> = rig.joints.iter().map(|j| j.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), rig.len());
        assert_eq!(rig.joint_index("bahu_kiri"), Some(joint::BAHU_KIRI));
        assert_eq!(rig.joint_index("pergelangan_kaki_kanan"), Some(joint::PERGELANGAN_KAKI_KANAN));
        assert_eq!(rig.joint_index("tanduk_kiri"), None);
        // Proporsi cast: kepala di 2,72, pergelangan kaki menyentuh tanah.
        let pose = Pose3D::new(rig.len());
        assert!(approx(rig.joint_world_position(&pose, joint::KEPALA).y, 2.72, 1e-5));
        assert!(approx(rig.joint_world_position(&pose, joint::PERGELANGAN_KAKI_KIRI).y, 0.0, 1e-5));
    }

    #[test]
    fn monster_bigger_long_arms_horns_jaw() {
        let rig = Rig3D::monster();
        assert_eq!(rig.len(), MONSTER_JOINT_COUNT);
        assert_eq!(rig.len(), 18);
        assert!(rig.validate().is_ok());
        assert_eq!(rig.joints[joint::TANDUK_KIRI].parent, Some(joint::KEPALA));
        assert_eq!(rig.joints[joint::RAHANG].parent, Some(joint::KEPALA));
        let human = Rig3D::humanoid();
        let arm = |r: &Rig3D| {
            r.joints[joint::SIKU_KIRI].offset.length()
                + r.joints[joint::PERGELANGAN_KIRI].offset.length()
        };
        assert!(arm(&rig) > arm(&human) * 1.7, "lengan monster harus jauh lebih panjang");
        let pose = Pose3D::new(rig.len());
        assert!(rig.joint_world_position(&pose, joint::KEPALA).y > 3.5);
        // Pose monster di humanoid tidak panik (joint ekstra diabaikan).
        assert_eq!(human.world_matrices(&Pose3D::monster_slam(0.55)).len(), 15);
    }

    #[test]
    fn validate_rejects_parent_after_child() {
        let rig = Rig3D {
            joints: vec![
                Joint3D::new("anak", Some(1), Vec3::ZERO),
                Joint3D::new("induk", None, Vec3::ZERO),
            ],
        };
        assert!(rig.validate().is_err());
    }

    #[test]
    #[should_panic(expected = "induk sebelum anak")]
    fn world_matrices_panics_on_bad_order() {
        let rig = Rig3D {
            joints: vec![
                Joint3D::new("anak", Some(1), Vec3::ZERO),
                Joint3D::new("induk", None, Vec3::ZERO),
            ],
        };
        let _ = rig.world_matrices(&Pose3D::new(2));
    }

    #[test]
    fn child_follows_parent_rotation_distance_kept() {
        let rig = Rig3D::humanoid();
        let rest = Pose3D::new(rig.len());
        let shoulder0 = rig.joint_world_position(&rest, joint::BAHU_KIRI);
        let wrist0 = rig.joint_world_position(&rest, joint::PERGELANGAN_KIRI);

        // Putar bahu −90°: lengan lurus ke depan, siku tidak menekuk.
        let mut raised = Pose3D::new(rig.len());
        raised.set_rotation(joint::BAHU_KIRI, Vec3::new(-90.0, 0.0, 0.0));
        let shoulder1 = rig.joint_world_position(&raised, joint::BAHU_KIRI);
        let wrist1 = rig.joint_world_position(&raised, joint::PERGELANGAN_KIRI);

        assert!((shoulder1 - shoulder0).length() < 1e-5, "pivot bahu tidak boleh berpindah");
        assert!((wrist1 - wrist0).length() > 0.5, "tangan harus ikut berputar");
        assert!(wrist1.z > wrist0.z + 1.0, "tangan harus jauh ke depan: {wrist1:?}");
        assert!(approx(wrist1.y, shoulder1.y, 1e-4), "lengan horizontal setinggi bahu");
        // Jarak tangan–bahu tetap = panjang lengan 1,12 di kedua pose.
        assert!(approx((wrist0 - shoulder0).length(), 1.12, 1e-4));
        assert!(approx((wrist1 - shoulder1).length(), 1.12, 1e-4));
    }

    #[test]
    fn run_legs_opposite_phase() {
        // Fase sin = 1: kaki kiri paling depan, kanan paling belakang.
        let t = std::f32::consts::FRAC_PI_2 / 10.0;
        let pose = Pose3D::run(t);
        let l = pose.rotation(joint::PINGGUL_KIRI).x;
        let r = pose.rotation(joint::PINGGUL_KANAN).x;
        assert!(l < -40.0 && r > 40.0, "kaki harus berlawanan fase: {l} vs {r}");
        assert!(approx(l, -r, 1e-4));
        // Lengan melawan kaki sesisi.
        assert!(pose.rotation(joint::BAHU_KIRI).x > 30.0);
        assert!(pose.rotation(joint::BAHU_KANAN).x < -30.0);
        // Setengah siklus kemudian bertukar.
        let pose2 = Pose3D::run(t + std::f32::consts::PI / 10.0);
        assert!(pose2.rotation(joint::PINGGUL_KIRI).x > 40.0);
        assert!(pose2.rotation(joint::PINGGUL_KANAN).x < -40.0);
    }

    #[test]
    fn punch_max_extension_at_middle() {
        let rig = Rig3D::humanoid();
        let hand_z = |t: f32| {
            let pose = Pose3D::punch(t);
            rig.joint_world_position(&pose, joint::PERGELANGAN_KANAN).z - pose.root_position.z
        };
        let mid = hand_z(0.5);
        for t in [0.0, 0.25, 0.75, 1.0] {
            assert!(mid > hand_z(t), "ekstensi t=0,5 ({mid}) harus menang atas t={t} ({})", hand_z(t));
        }
        assert!(mid > hand_z(0.0) + 0.5, "hantaman jauh melampaui sikap jaga");
        assert!(mid > hand_z(0.25) + 0.8, "hantaman jauh melampaui ancang-ancang");
        // Di puncak siku hampir lurus; di ancang-ancang tangan tertarik.
        assert!(Pose3D::punch(0.5).rotation(joint::SIKU_KANAN).x.abs() < 5.0);
        assert!(hand_z(0.25) < hand_z(0.0), "ancang-ancang menarik tangan ke belakang");
        // Di luar 0..1 di-clamp, bukan meledak.
        assert_eq!(Pose3D::punch(2.0), Pose3D::punch(1.0));
    }

    #[test]
    fn append_rig_produces_one_object_per_part() {
        let rig = Rig3D::humanoid();
        let mesh = Mesh3D::cube_solid(0.8, rgb(255, 255, 255));
        let arm = Mesh3D::cuboid(0.42, 1.12, 0.42, [rgb(255, 255, 255); 6]);
        let parts = [
            RigPart::new(joint::TORSO, &mesh),
            RigPart::new(joint::KEPALA, &mesh).with_tint(rgb(246, 198, 152)),
            RigPart::new(joint::BAHU_KANAN, &arm)
                .with_local(Transform3D::at(0.0, -0.28, 0.0))
                .with_material(Material3D::glossy(0.5, 32.0))
                .with_emissive(0.25),
            RigPart::new(joint::PERGELANGAN_KIRI, &mesh).with_emissive(1.0),
        ];
        let pose = Pose3D::punch(0.5).translated(Vec3::new(1.0, 0.0, 2.0));
        let mut objs = Vec::new();
        append_rig(&mut objs, &rig, &pose, &parts);
        assert_eq!(objs.len(), parts.len());
        // Kepala mengikuti root yang digeser (plus condong/memutar
        // pose punch, jadi di depan titik tanahnya); tint/material/
        // emissive utuh.
        let head = objs[1].object.transform.position;
        assert!(head.x > 0.7 && head.x < 1.1 && head.z > 2.2 && head.z < 2.6 && head.y > 2.4,
            "kepala di {head:?}");
        assert!(approx(objs[2].object.emissive, 0.25, 1e-6));
        assert!(approx(objs[2].material.specular, 0.5, 1e-6));
        assert!(approx(objs[3].object.emissive, 1.0, 1e-6));
    }

    #[test]
    fn decompose_trs_roundtrip_including_gimbal_and_mirror() {
        for trs in [
            Transform3D::at(1.0, 2.0, 3.0).rotated(20.0, 35.0, -50.0).scaled(2.0, 0.5, 1.5),
            Transform3D::at(-1.0, 0.5, 0.0).rotated(90.0, 30.0, 10.0).scaled(1.0, 1.0, 1.0),
            Transform3D::at(0.0, 0.0, 0.0).rotated(-90.0, -45.0, 0.0).scaled(0.8, 0.8, 0.8),
            Transform3D::at(0.0, 1.0, 0.0).rotated(10.0, 80.0, 5.0).scaled(-1.0, 2.0, 1.0),
        ] {
            let m = trs.matrix();
            let back = decompose_trs(m).matrix();
            for i in 0..16 {
                assert!(approx(m.0[i], back.0[i], 1e-4), "elemen {i}: {} vs {}", m.0[i], back.0[i]);
            }
        }
    }

    #[test]
    fn poses_deterministic_and_finite() {
        assert_eq!(Pose3D::idle(1.23), Pose3D::idle(1.23));
        assert_eq!(Pose3D::run(0.7), Pose3D::run(0.7));
        for pose in [
            Pose3D::idle(3.1),
            Pose3D::run(3.1),
            Pose3D::fly(3.1),
            Pose3D::punch(0.4),
            Pose3D::shield_stance(3.1),
            Pose3D::cast_swap(0.5),
            Pose3D::monster_slam(0.55),
        ] {
            assert!(pose.root_position.x.is_finite() && pose.root_position.y.is_finite());
            for r in &pose.rotations {
                assert!(r.x.is_finite() && r.y.is_finite() && r.z.is_finite());
            }
        }
    }

    #[test]
    fn shield_cast_and_slam_read_as_intended() {
        let rig = Rig3D::humanoid();
        // Perisai: jongkok, tangan kiri jauh di depan dada.
        let shield = Pose3D::shield_stance(0.0);
        assert!(shield.root_position.y < -0.2);
        let hand = rig.joint_world_position(&shield, joint::PERGELANGAN_KIRI);
        assert!(hand.z > 0.6, "tangan perisai harus di depan: {hand:?}");

        // Tukar tempat: di puncak kedua pergelangan menyilang sumbu badan.
        let swap = Pose3D::cast_swap(0.5);
        let wl = rig.joint_world_position(&swap, joint::PERGELANGAN_KIRI);
        let wr = rig.joint_world_position(&swap, joint::PERGELANGAN_KANAN);
        assert!(wl.x > 0.05 && wr.x < -0.05, "lengan harus menyilang: kiri {wl:?} kanan {wr:?}");
        assert!(wl.y > 2.7, "lengan terangkat setinggi kepala: {wl:?}");
        assert_eq!(Pose3D::cast_swap(0.0).rotation(joint::BAHU_KIRI).x, 4.0);

        // Slam monster: tinju jauh lebih rendah saat hantaman daripada
        // ancang-ancang, rahang membuka di kedua momen.
        let monster = Rig3D::monster();
        let windup = Pose3D::monster_slam(0.35);
        let slam = Pose3D::monster_slam(0.55);
        let fist_y = |p: &Pose3D| monster.joint_world_position(p, joint::PERGELANGAN_KANAN).y;
        assert!(fist_y(&slam) < fist_y(&windup) - 2.0);
        assert!(windup.rotation(joint::RAHANG).x > 25.0);
        assert!(slam.rotation(joint::RAHANG).x > 25.0);
        assert!(slam.root_position.y < windup.root_position.y);
    }

    #[test]
    fn foot_locked_stance_ankle_never_leaves_ground_during_bob() {
        // Ankle stance menapak (sol y=0, ankle 0,13), panggul
        // ber-bob naik-turun: ankle persis tetap, panjang segmen
        // persis, lutut menekuk ke depan menyerap bob.
        let ankle = Vec3::new(-0.18, 0.13, 0.30);
        let mut knee_z_at_low = 0.0;
        let mut knee_z_at_high = 0.0;
        for (i, bob) in [0.0f32, 0.03, 0.06, 0.09, 0.20, 0.60].iter().enumerate() {
            let leg = foot_locked_leg(
                Vec3::new(-0.18, 1.02 + bob, 0.0),
                ankle,
                0.52,
                0.52,
                Vec3::new(0.0, 0.0, 1.0),
            );
            assert_eq!(leg.ankle, ankle, "ankle stance tidak boleh bergeser");
            assert!(approx((leg.knee - leg.hip).length(), 0.52, 1e-4), "paha tetap 0,52");
            assert!(approx((leg.ankle - leg.knee).length(), 0.52, 1e-4), "betis tetap 0,52");
            assert!(leg.knee.z > leg.hip.z, "lutut menekuk ke depan: {:?}", leg.knee);
            if i == 0 {
                knee_z_at_low = leg.knee.z;
            }
            if i == 3 {
                knee_z_at_high = leg.knee.z;
            }
            if *bob > 0.2 {
                // Bob berlebih: hip_y berhenti di jangkauan kaki,
                // bukan menyeret ankle naik.
                assert!(leg.hip.y < 1.02 + bob, "hip_y terkunci jangkauan: {}", leg.hip.y);
                assert!(leg.hip.y > 1.05, "tetap setinggi kaki hampir lurus");
            }
        }
        assert!(
            knee_z_at_low > knee_z_at_high,
            "bob rendah = lutut lebih menekuk ({knee_z_at_low}) daripada bob tinggi ({knee_z_at_high})"
        );
    }

    #[test]
    fn contact_shadow_params_quadratic_fade_and_widen() {
        // Di tanah: persis basis. Makin tinggi: opacity turun
        // kuadratik, radius melebar terbatas, monoton.
        let ground = contact_shadow_params(0.0, 0.9, 0.4);
        assert!(approx(ground.opacity, 0.9, 1e-6));
        assert!(approx(ground.radius, 0.4, 1e-6));
        let half = contact_shadow_params(0.45, 0.9, 0.4);
        assert!(approx(half.opacity, 0.45, 1e-6), "h=0,45 opacity separuh: {}", half.opacity);
        assert!(half.radius > ground.radius, "terangkat = melebar");
        let mut prev = ground;
        for h in [0.1f32, 0.25, 0.5, 1.0, 2.0, 10.0] {
            let p = contact_shadow_params(h, 0.9, 0.4);
            assert!(p.opacity < prev.opacity, "opacity monoton turun di h={h}");
            assert!(p.radius >= prev.radius, "radius monoton naik di h={h}");
            assert!(p.radius <= 0.4 * 1.9 + 1e-6, "radius terbatas 1,9x basis");
            prev = p;
        }
        assert!(prev.opacity < 0.01, "jauh di atas tanah nyaris hilang");
        // Negatif dianggap menapak, basis di-clamp.
        assert_eq!(contact_shadow_params(-1.0, 2.0, 0.4).opacity, 1.0);
    }

    #[test]
    fn blend_and_yaw_helpers() {
        let a = Pose3D::idle(0.0);
        let b = Pose3D::punch(0.5).translated(Vec3::new(2.0, 0.0, 0.0));
        let mid = a.blend(&b, 0.5);
        assert!(approx(mid.root_position.x, 1.0, 1e-5));
        assert_eq!(a.blend(&b, 0.0).rotations, a.rotations);
        let yawed = Pose3D::run(0.3).with_yaw(90.0);
        assert_eq!(yawed.rotation(joint::ROOT).y, 90.0);
        // Yaw 90°: karakter menghadap +X, tangan depan bergeser ke +X.
        let rig = Rig3D::humanoid();
        let pose = Pose3D::punch(0.5).with_yaw(90.0);
        let hand = rig.joint_world_position(&pose, joint::PERGELANGAN_KANAN);
        assert!(hand.x > 1.0 && hand.z.abs() < 0.6, "tangan harus ke +X: {hand:?}");
    }
}
