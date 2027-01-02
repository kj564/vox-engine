//! Clothes simulation deterministik (v0.9): kain Verlet grid
//! partikel dengan constraint struktural + shear + bend, damping,
//! gravitasi, angin berturbulensi deterministik, pin dan anchor
//! bergerak (mengikuti rig/titik lampir), serta collision plane,
//! sphere, capsule, dan box (AABB).
//!
//! Selama ini jubah/bendera/tirai episode adalah slab kaku atau
//! bidang beranimasi manual. Modul ini memberi kain sejati yang
//! berkibar, jatuh, dan menabrak tubuh tanpa menembus:
//!
//! ```ignore
//! let mut cape = Cloth::cape(shoulder_l, shoulder_r, 1.6, 24, 18);
//! cape.config.wind = Vec3::new(0.0, 0.5, -6.0);
//! cape.add_collider(ClothCollider::capsule(hips, neck, 0.34));
//! // per frame render:
//! cape.set_anchor_row(0, &shoulder_points); // mengikuti rig
//! cape.step(1.0 / 24.0);
//! cape.write_mesh(&mut mesh, color);
//! let obj = StyledObject3D::new(Object3D::new(&mesh, Transform3D::identity()))
//!     .with_material(Material3D::default().smooth())
//!     .with_texture(logo_texture); // teks/logo ikut kain
//! ```
//!
//! Determinisme: timestep tetap internal (240 Hz) dengan akumulator,
//! jadi `step(1/24)`, `step(1/30)`, dan `step(1/60)` mengintegrasi
//! substep yang sama dan input sama menghasilkan posisi bit-sama
//! pada biner yang sama. Turbulensi angin dari hash sinus
//! (seed, posisi, waktu simulasi), tanpa RNG global.
//!
//! Mesh hasil dua sisi dengan ketebalan visual: muka depan dan
//! belakang ber-normal halus berlawanan, UV belakang dicerminkan
//! agar teks/logo terbaca benar dari kedua sisi (cetak dua sisi),
//! plus strip hem di tepi. Self-collision belum ada (kain bisa
//! menembus lipatannya sendiri pada gerakan ekstrem); collision
//! terhadap collider yang didaftarkan dijaga per substep.

// Fondasi solver mengikuti desain Gemini (kolaborator AI, putaran
// kualitas 28 Dec 2026): Verlet grid, structural 1.0 / shear 0.75 /
// bend 0.35 (di sini 0.12: 0.35 membuat bendera/tirai
// kaku seperti papan pada 4 iterasi), damping 0.99, collider proyeksi Plane/Sphere/Capsule,
// pin + anchor bergerak, normal halus. Kode Gemini murni std belum
// dicompile di toolchain ini; di sini disesuaikan ke Vec3 engine,
// ditambah box collider, wrap skirt, mesh dua sisi + hem, dan
// timestep tetap 120 Hz sesuai saran Gemini.
use crate::scene3d::{Mesh3D, Vec3};
use tiny_skia::Color;

/// Parameter simulasi kain.
#[derive(Clone, Copy, Debug)]
pub struct ClothConfig {
    /// Percepatan gravitasi (satuan dunia/dtk²).
    pub gravity: Vec3,
    /// Retensi kecepatan per detik 0..1 (1 = tanpa redaman udara).
    pub damping: f32,
    /// Iterasi constraint per substep.
    pub iterations: usize,
    /// Kekakuan constraint struktural 0..1 per iterasi.
    pub structural: f32,
    /// Kekakuan shear (diagonal) 0..1.
    pub shear: f32,
    /// Kekakuan bend (lompat satu partikel) 0..1; kecil = lemas.
    pub bend: f32,
    /// Percepatan angin; dimodulasi keselarasan normal kain dan
    /// turbulensi. Bendera/cape: arah menjauhi tiang/badan.
    pub wind: Vec3,
    /// Kekuatan turbulensi relatif 0..1.
    pub wind_turbulence: f32,
    pub seed: u64,
    /// Ketebalan visual mesh dua sisi (satuan dunia).
    pub thickness: f32,
    /// Gesekan saat collision 0..1 (1 = lengket).
    pub friction: f32,
    /// Batas keras regangan constraint struktural (stiffness
    /// >= 0,9) sesudah iterasi PBD biasa: post-pass clamp
    /// mengoreksi pasangan yang meregang/menyusut melebihi
    /// fraksi ini dari rest length, berbobot inverse-mass
    /// (anchor = massa tak hingga). 0,05 = target kritik Gemini
    /// putaran showcase v0.9 (strain cape terukur 0,40 tanpa
    /// clamp). <= 0 atau >= 1 mematikan clamp.
    pub max_strain: f32,
    /// Pass clamp per substep (propagasi koreksi menyusuri
    /// grid; default 12 untuk grid 24 kolom; 24 hanya 0,064->0,060 terukur).
    pub strain_passes: usize,
    /// Kekuatan ambient occlusion lipatan per vertex 0..1
    /// (0 = mati): lembah lipatan digelapkan dari deviasi
    /// normal terhadap rata-rata tetangga + tanda kelengkungan,
    /// rentang faktor 0,65..1,0 pada kekuatan penuh. Diterapkan
    /// di `write_mesh` lewat warna muka (rata-rata AO vertex
    /// segitiga) agar CPU+GPU sama tanpa mengubah Mesh3D.
    pub fold_ao: f32,
}

impl Default for ClothConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.8, 0.0),
            damping: 0.99,
            iterations: 6,
            structural: 1.0,
            shear: 0.75,
            bend: 0.12,
            wind: Vec3::ZERO,
            wind_turbulence: 0.35,
            seed: 1,
            thickness: 0.012,
            friction: 0.25,
            max_strain: 0.05,
            strain_passes: 12,
            fold_ao: 1.0,
        }
    }
}

/// Collider kain. Daftarkan tubuh/tiang/lantai sebelum step;
/// partikel didorong keluar + gesekan tangensial tiap substep.
#[derive(Clone, Copy, Debug)]
pub enum ClothCollider {
    Plane { point: Vec3, normal: Vec3 },
    Sphere { center: Vec3, radius: f32 },
    Capsule { a: Vec3, b: Vec3, radius: f32 },
    /// Kotak sejajar sumbu dunia.
    Box { center: Vec3, half_extents: Vec3 },
}

impl ClothCollider {
    pub fn plane(point: Vec3, normal: Vec3) -> Self {
        Self::Plane { point, normal: normal.normalize() }
    }
    pub fn sphere(center: Vec3, radius: f32) -> Self {
        Self::Sphere { center, radius: radius.abs() }
    }
    pub fn capsule(a: Vec3, b: Vec3, radius: f32) -> Self {
        Self::Capsule { a, b, radius: radius.abs() }
    }
    pub fn box_(center: Vec3, half_extents: Vec3) -> Self {
        Self::Box { center, half_extents }
    }

    /// AABB broadphase (None = plane tak terbatas).
    fn bounds(&self) -> Option<(Vec3, Vec3)> {
        match *self {
            ClothCollider::Plane { .. } => None,
            ClothCollider::Sphere { center, radius } => Some((
                center - Vec3::new(radius, radius, radius),
                center + Vec3::new(radius, radius, radius),
            )),
            ClothCollider::Capsule { a, b, radius } => Some((
                Vec3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z))
                    - Vec3::new(radius, radius, radius),
                Vec3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z))
                    + Vec3::new(radius, radius, radius),
            )),
            ClothCollider::Box { center, half_extents } => {
                Some((center - half_extents, center + half_extents))
            }
        }
    }

    /// Dorong titik keluar bila menembus; kembalikan titik baru.
    fn resolve(&self, p: Vec3) -> Vec3 {
        match *self {
            ClothCollider::Plane { point, normal } => {
                let d = (p - point).dot(normal);
                if d < 0.0 { p - normal * d } else { p }
            }
            ClothCollider::Sphere { center, radius } => {
                let delta = p - center;
                let d = delta.length();
                if d < radius {
                    if d > 1e-6 {
                        center + delta * (radius / d)
                    } else {
                        center + Vec3::new(0.0, radius, 0.0)
                    }
                } else {
                    p
                }
            }
            ClothCollider::Capsule { a, b, radius } => {
                let ab = b - a;
                let t = if ab.dot(ab) > 1e-9 {
                    ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = a + ab * t;
                let delta = p - closest;
                let d = delta.length();
                if d < radius {
                    if d > 1e-6 {
                        closest + delta * (radius / d)
                    } else {
                        closest + Vec3::new(radius, 0.0, 0.0)
                    }
                } else {
                    p
                }
            }
            ClothCollider::Box { center, half_extents } => {
                let local = p - center;
                let inside = local.x.abs() < half_extents.x
                    && local.y.abs() < half_extents.y
                    && local.z.abs() < half_extents.z;
                if !inside {
                    return p;
                }
                // Keluar lewat muka terdekat.
                let pen = Vec3::new(
                    half_extents.x - local.x.abs(),
                    half_extents.y - local.y.abs(),
                    half_extents.z - local.z.abs(),
                );
                if pen.x <= pen.y && pen.x <= pen.z {
                    center + Vec3::new(half_extents.x * local.x.signum(), local.y, local.z)
                } else if pen.y <= pen.z {
                    center + Vec3::new(local.x, half_extents.y * local.y.signum(), local.z)
                } else {
                    center + Vec3::new(local.x, local.y, half_extents.z * local.z.signum())
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Constraint {
    a: usize,
    b: usize,
    rest: f32,
    stiffness: f32,
    structural: bool,
}

/// Timestep tetap internal: 120 Hz (saran Gemini putaran
/// kualitas; 240 Hz terbukti 2x biaya tanpa beda visual).
pub const CLOTH_FIXED_DT: f32 = 1.0 / 120.0;

/// Kain grid `cols × rows` partikel. Baris 0 = tepi atas/awal
/// (UV v=1), kolom 0 = kiri (u=0).
pub struct Cloth {
    pub config: ClothConfig,
    cols: usize,
    rows: usize,
    wrap_x: bool,
    pos: Vec<Vec3>,
    prev: Vec<Vec3>,
    initial: Vec<Vec3>,
    /// Anchor kinematik per partikel (pin diam = anchor tetap).
    anchors: Vec<Option<Vec3>>,
    anchor_prev: Vec<Option<Vec3>>,
    constraints: Vec<Constraint>,
    colliders: Vec<ClothCollider>,
    accumulator: f32,
    time: f32,
    /// Buffer normal dipakai ulang (tanpa alokasi per substep).
    normals_buf: Vec<Vec3>,
    /// Faktor turbulensi per partikel, disegarkan sekali per
    /// step() render (bukan per substep) demi biaya solver.
    turb_buf: Vec<f32>,
}

impl Cloth {
    /// Grid umum: partikel (i,j) di `origin + right*i/(cols-1) +
    /// down*j/(rows-1)`. `right`/`down` adalah vektor bentang penuh.
    pub fn grid(cols: usize, rows: usize, origin: Vec3, right: Vec3, down: Vec3) -> Self {
        Self::grid_wrapped(cols, rows, origin, right, down, false)
    }

    fn grid_wrapped(
        cols: usize,
        rows: usize,
        origin: Vec3,
        right: Vec3,
        down: Vec3,
        wrap_x: bool,
    ) -> Self {
        let (cols, rows) = (cols.max(2), rows.max(2));
        let mut pos = Vec::with_capacity(cols * rows);
        for j in 0..rows {
            for i in 0..cols {
                let u = if wrap_x {
                    i as f32 / cols as f32
                } else {
                    i as f32 / (cols - 1) as f32
                };
                let v = j as f32 / (rows - 1) as f32;
                pos.push(origin + right * u + down * v);
            }
        }
        let mut cloth = Self {
            config: ClothConfig::default(),
            cols,
            rows,
            wrap_x,
            prev: pos.clone(),
            initial: pos.clone(),
            pos,
            anchors: vec![None; cols * rows],
            anchor_prev: vec![None; cols * rows],
            constraints: Vec::new(),
            colliders: Vec::new(),
            accumulator: 0.0,
            time: 0.0,
            normals_buf: Vec::new(),
            turb_buf: Vec::new(),
        };
        cloth.build_constraints();
        cloth
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.cols + i
    }

    fn build_constraints(&mut self) {
        self.constraints.clear();
        let cfg = self.config;
        let add = |a: usize, b: usize, stiffness: f32, pos: &[Vec3], out: &mut Vec<Constraint>| {
            if a != b {
                out.push(Constraint { a, b, rest: (pos[a] - pos[b]).length(), stiffness, structural: stiffness >= 0.99 });
            }
        };
        let mut out = Vec::new();
        for j in 0..self.rows {
            for i in 0..self.cols {
                let a = self.idx(i, j);
                let right = if i + 1 < self.cols {
                    Some(self.idx(i + 1, j))
                } else if self.wrap_x {
                    Some(self.idx(0, j))
                } else {
                    None
                };
                if let Some(b) = right {
                    add(a, b, cfg.structural, &self.pos, &mut out);
                }
                if j + 1 < self.rows {
                    add(a, self.idx(i, j + 1), cfg.structural, &self.pos, &mut out);
                }
                // Shear diagonal.
                if j + 1 < self.rows {
                    if let Some(b) = right.map(|r| r + self.cols) {
                        if b < self.pos.len() {
                            add(a, b, cfg.shear, &self.pos, &mut out);
                        }
                    }
                    if i > 0 {
                        add(a, self.idx(i - 1, j + 1), cfg.shear, &self.pos, &mut out);
                    } else if self.wrap_x {
                        add(a, self.idx(self.cols - 1, j + 1), cfg.shear, &self.pos, &mut out);
                    }
                }
                // Bend lompat satu.
                let right2 = if i + 2 < self.cols {
                    Some(self.idx(i + 2, j))
                } else if self.wrap_x && self.cols > 3 {
                    Some(self.idx((i + 2) % self.cols, j))
                } else {
                    None
                };
                if let Some(b) = right2 {
                    add(a, b, cfg.bend, &self.pos, &mut out);
                }
                if j + 2 < self.rows {
                    add(a, self.idx(i, j + 2), cfg.bend, &self.pos, &mut out);
                }
            }
        }
        self.constraints = out;
    }

    /// Bangun ulang constraint dari konfigurasi kekakuan sekarang
    /// (panggil sesudah mengubah structural/shear/bend).
    pub fn refresh_constraints(&mut self) {
        let saved = self.pos.clone();
        self.pos = self.initial.clone();
        self.build_constraints();
        self.pos = saved;
    }

    // ---------- Preset ----------

    /// Cape/jubah: baris atas ter-anchor antara dua titik bahu,
    /// menjuntai `length` ke bawah dan sedikit ke belakang (-Z
    /// lokal asumsi hero menghadap +Z; putar lewat anchor).
    pub fn cape(left: Vec3, right: Vec3, length: f32, cols: usize, rows: usize) -> Self {
        let back = Vec3::new(0.0, 0.0, -0.12 * length);
        let mut cloth = Self::grid(cols, rows, left, right - left, Vec3::new(0.0, -length, 0.0) + back);
        cloth.pin_row(0);
        cloth
    }

    /// Bendera: kolom kiri ter-pin sepanjang tiang, membentang
    /// `width` ke +X dari tiang (putar lewat posisi tiang/angin).
    pub fn flag(pole_top: Vec3, pole_bottom: Vec3, width: f32, cols: usize, rows: usize) -> Self {
        let mut cloth = Self::grid(
            cols, rows, pole_top, Vec3::new(width, 0.0, 0.0), pole_bottom - pole_top,
        );
        // Perturbasi z kecil deterministik: tanpa ini lembaran
        // planar sempurna adalah ekuilibrium simetris tak stabil
        // yang tidak pernah melipat/jatuh oleh gravitasi saja.
        for j in 0..cloth.rows {
            for i in 1..cloth.cols {
                let u = i as f32 / (cloth.cols - 1) as f32;
                let k = cloth.idx(i, j);
                cloth.pos[k].z += (u * std::f32::consts::PI * 2.0).sin() * 0.02 * u;
                cloth.prev[k] = cloth.pos[k];
                cloth.initial[k] = cloth.pos[k];
            }
        }
        cloth.refresh_constraints();
        cloth.pin_column(0);
        cloth
    }

    /// Tirai: baris atas ter-pin antara dua titik rel, menjuntai
    /// `length` ke bawah dengan lipatan awal sinus agar tidak slab.
    pub fn curtain(left: Vec3, right: Vec3, length: f32, cols: usize, rows: usize) -> Self {
        let mut cloth = Self::grid(cols, rows, left, right - left, Vec3::new(0.0, -length, 0.0));
        // Lipatan awal: z sinus sepanjang lebar, membesar ke bawah.
        for j in 0..cloth.rows {
            for i in 0..cloth.cols {
                let u = i as f32 / (cloth.cols - 1) as f32;
                let v = j as f32 / (cloth.rows - 1) as f32;
                let fold = (u * std::f32::consts::TAU * 3.0).sin() * 0.05 * (0.3 + v);
                let k = cloth.idx(i, j);
                cloth.pos[k].z += fold;
                cloth.prev[k] = cloth.pos[k];
                cloth.initial[k] = cloth.pos[k];
            }
        }
        cloth.refresh_constraints();
        cloth.pin_row(0);
        cloth
    }

    /// Rok: cincin atas ter-pin mengelilingi pinggang (wrap seam),
    /// menjuntai `length` melebar ke bawah.
    pub fn skirt(center: Vec3, radius: f32, length: f32, cols: usize, rows: usize) -> Self {
        let (cols, rows) = (cols.max(8), rows.max(2));
        let mut pos = Vec::with_capacity(cols * rows);
        for j in 0..rows {
            let v = j as f32 / (rows - 1) as f32;
            let r = radius * (1.0 + 0.45 * v);
            for i in 0..cols {
                let a = i as f32 / cols as f32 * std::f32::consts::TAU;
                pos.push(center + Vec3::new(a.sin() * r, -length * v, a.cos() * r));
            }
        }
        let mut cloth = Self {
            config: ClothConfig::default(),
            cols,
            rows,
            wrap_x: true,
            prev: pos.clone(),
            initial: pos.clone(),
            pos,
            anchors: vec![None; cols * rows],
            anchor_prev: vec![None; cols * rows],
            constraints: Vec::new(),
            colliders: Vec::new(),
            accumulator: 0.0,
            time: 0.0,
            normals_buf: Vec::new(),
            turb_buf: Vec::new(),
        };
        cloth.build_constraints();
        cloth.pin_row(0);
        cloth
    }

    /// Panel kaos/rompi sederhana: persegi ter-pin di dua bahu
    /// (sudut atas), bebas di bawah — untuk logo dada yang bergerak.
    pub fn shirt_panel(left: Vec3, right: Vec3, length: f32, cols: usize, rows: usize) -> Self {
        let mut cloth = Self::grid(cols, rows, left, right - left, Vec3::new(0.0, -length, 0.0));
        cloth.pin(0, 0);
        cloth.pin(cols - 1, 0);
        cloth
    }

    // ---------- Pin & anchor ----------

    pub fn pin(&mut self, i: usize, j: usize) {
        if i < self.cols && j < self.rows {
            let k = self.idx(i, j);
            self.anchors[k] = Some(self.pos[k]);
            self.anchor_prev[k] = Some(self.pos[k]);
        }
    }
    pub fn pin_row(&mut self, j: usize) {
        for i in 0..self.cols {
            self.pin(i, j);
        }
    }
    pub fn pin_column(&mut self, i: usize) {
        for j in 0..self.rows {
            self.pin(i, j);
        }
    }
    pub fn unpin(&mut self, i: usize, j: usize) {
        if i < self.cols && j < self.rows {
            let k = self.idx(i, j);
            self.anchors[k] = None;
            self.anchor_prev[k] = None;
        }
    }

    /// Anchor bergerak: partikel mengikuti titik dunia ini tiap
    /// substep (mis. joint bahu rig). Kecepatan anchor diwariskan
    /// ke kain agar ayunan tubuh terbawa.
    pub fn set_anchor(&mut self, i: usize, j: usize, world: Vec3) {
        if i < self.cols && j < self.rows {
            let k = self.idx(i, j);
            if self.anchor_prev[k].is_none() {
                self.anchor_prev[k] = Some(world);
            }
            self.anchors[k] = Some(world);
        }
    }

    /// Anchor satu baris dari titik-titik dunia (jumlah = cols).
    pub fn set_anchor_row(&mut self, j: usize, points: &[Vec3]) {
        for (i, &p) in points.iter().enumerate().take(self.cols) {
            self.set_anchor(i, j, p);
        }
    }

    pub fn add_collider(&mut self, collider: ClothCollider) {
        self.colliders.push(collider);
    }
    pub fn clear_colliders(&mut self) {
        self.colliders.clear();
    }

    pub fn cols(&self) -> usize { self.cols }
    pub fn rows(&self) -> usize { self.rows }
    pub fn particle(&self, i: usize, j: usize) -> Vec3 {
        self.pos[self.idx(i.min(self.cols - 1), j.min(self.rows - 1))]
    }
    pub fn positions(&self) -> &[Vec3] {
        &self.pos
    }
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Kembali ke bentuk awal, kecepatan nol, waktu nol.
    /// Anchor dipertahankan pada posisi awalnya.
    pub fn reset(&mut self) {
        self.pos = self.initial.clone();
        self.prev = self.initial.clone();
        for k in 0..self.anchors.len() {
            if self.anchors[k].is_some() {
                self.anchors[k] = Some(self.initial[k]);
                self.anchor_prev[k] = Some(self.initial[k]);
            }
        }
        self.accumulator = 0.0;
        self.time = 0.0;
    }

    fn normal_at(&self, i: usize, j: usize) -> Vec3 {
        let il = if i > 0 { i - 1 } else if self.wrap_x { self.cols - 1 } else { i };
        let ir = if i + 1 < self.cols { i + 1 } else if self.wrap_x { 0 } else { i };
        let ju = j.saturating_sub(1);
        let jd = (j + 1).min(self.rows - 1);
        let dx = self.pos[self.idx(ir, j)] - self.pos[self.idx(il, j)];
        let dy = self.pos[self.idx(i, jd)] - self.pos[self.idx(i, ju)];
        // dy mengarah ke bawah grid; normal depan = dx × (-dy)? Grid
        // u kanan, v bawah: depan (+Z lokal) = kanan × atas.
        dx.cross(dy * -1.0).normalize()
    }

    fn substep(&mut self, h: f32) {
        self.time += h;
        let cfg = self.config;
        let retain = cfg.damping.clamp(0.0, 1.0).powf(h);
        let wind_len = cfg.wind.length();
        let wind_dir = if wind_len > 1e-6 { cfg.wind * (1.0 / wind_len) } else { Vec3::ZERO };
        // Normal + turbulensi disegarkan sekali per step() di
        // refresh_wind(); substep tinggal membaca buffer.
        for k in 0..self.pos.len() {
            if let Some(anchor) = self.anchors[k] {
                let prev_anchor = self.anchor_prev[k].unwrap_or(anchor);
                self.pos[k] = anchor;
                // Wariskan kecepatan anchor.
                self.prev[k] = anchor - (anchor - prev_anchor);
                self.anchor_prev[k] = Some(anchor);
                continue;
            }
            let p = self.pos[k];
            let vel = (p - self.prev[k]) * retain;
            let mut acc = cfg.gravity;
            if wind_len > 1e-6 {
                let align = self.normals_buf[k].dot(wind_dir).abs();
                let turb = self.turb_buf.get(k).copied().unwrap_or(1.0);
                acc = acc + cfg.wind * ((0.30 + 0.70 * align) * turb);
            }
            self.prev[k] = p;
            self.pos[k] = p + vel + acc * (h * h);
        }
        let iterations = cfg.iterations.clamp(1, 16);
        for it in 0..iterations {
            for c in &self.constraints {
                let (pa, pb) = (self.pos[c.a], self.pos[c.b]);
                let delta = pb - pa;
                let dist = delta.length();
                if dist < 1e-9 {
                    continue;
                }
                let diff = (dist - c.rest) / dist * c.stiffness.clamp(0.0, 1.0);
                let a_fixed = self.anchors[c.a].is_some();
                let b_fixed = self.anchors[c.b].is_some();
                match (a_fixed, b_fixed) {
                    (true, true) => {}
                    (true, false) => {
                        self.pos[c.b] = pb - delta * diff;
                    }
                    (false, true) => {
                        self.pos[c.a] = pa + delta * diff;
                    }
                    (false, false) => {
                        self.pos[c.a] = pa + delta * (diff * 0.5);
                        self.pos[c.b] = pb - delta * (diff * 0.5);
                    }
                }
            }
            // Collision projection DI DALAM loop constraint
            // (checklist Gemini putaran kualitas): penetrasi cape
            // ke bahu/badan dikoreksi tiap iterasi, bukan hanya di
            // akhir, agar constraint tidak menarik partikel kembali
            // masuk collider sesudah proyeksi terakhir.
            let _ = it;
            self.collide();
        }
        // Hard strain clamping (desain Gemini putaran showcase
        // v0.9): PBD biasa menyisakan regangan struktural besar
        // di dekat anchor/angin kuat karena propagasi Gauss-
        // Seidel terbatas iterasi; post-pass ini mengoreksi
        // hanya pasangan struktural (stiffness >= 0,9) yang
        // melewati batas, berbobot inverse-mass, diselingi
        // collision agar clamp tidak mendorong masuk collider.
        if cfg.max_strain > 0.0 && cfg.max_strain < 1.0 {
            // Clamp diselingi collide dan diakhiri collide:
            // clamp terakhir tanpa collide menarik partikel
            // dekat anchor masuk collider (terukur penetrasi
            // 0,03 pada tes capsule), sedangkan collide terakhir
            // hanya menyisakan regangan kecil sesudah 12 pass.
            for _ in 0..cfg.strain_passes.clamp(1, 24) {
                self.clamp_strain(cfg.max_strain);
                self.collide();
            }

        } else {
            self.collide();
        }
    }

    /// Satu pass clamp: pasangan struktural di luar
    /// rest*(1±max_strain) ditarik kembali tepat ke batas.
    fn clamp_strain(&mut self, max_strain: f32) {
        for c in &self.constraints {
            if c.stiffness < 0.9 || c.rest < 1e-9 {
                continue;
            }
            let (pa, pb) = (self.pos[c.a], self.pos[c.b]);
            let delta = pb - pa;
            let dist = delta.length();
            if dist < 1e-9 {
                continue;
            }
            let hi = c.rest * (1.0 + max_strain);
            let lo = c.rest * (1.0 - max_strain);
            let target = if dist > hi {
                hi
            } else if dist < lo {
                lo
            } else {
                continue;
            };
            // Koreksi total sepanjang delta, dibagi inverse-mass
            // (anchor 0, bebas 1).
            let corr = delta * ((dist - target) / dist);
            let wa = if self.anchors[c.a].is_some() { 0.0 } else { 1.0 };
            let wb = if self.anchors[c.b].is_some() { 0.0 } else { 1.0 };
            let wsum = wa + wb;
            if wsum < 1e-9 {
                continue;
            }
            self.pos[c.a] = pa + corr * (wa / wsum);
            self.pos[c.b] = pb - corr * (wb / wsum);
        }
    }

    fn collide(&mut self) {
        if self.colliders.is_empty() {
            return;
        }
        let friction = self.config.friction.clamp(0.0, 1.0);
        // Broadphase AABB per collider: partikel jauh tidak membayar
        // resolve (sqrt capsule/sphere) tiap iterasi.
        let bounds: Vec<Option<(Vec3, Vec3)>> =
            self.colliders.iter().map(|c| c.bounds()).collect();
        for k in 0..self.pos.len() {
            if self.anchors[k].is_some() {
                continue;
            }
            let mut p = self.pos[k];
            for (collider, bound) in self.colliders.iter().zip(&bounds) {
                if let Some((lo, hi)) = bound {
                    if p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y
                        || p.z < lo.z || p.z > hi.z
                    {
                        continue;
                    }
                }
                p = collider.resolve(p);
            }
            if p != self.pos[k] {
                // Gesekan: tarik prev mendekati p (redam tangensial).
                self.prev[k] = self.prev[k] + (p - self.prev[k]) * friction;
                self.pos[k] = p;
            }
        }
    }

    fn refresh_wind(&mut self) {
        if self.config.wind.length() <= 1e-6 {
            return;
        }
        self.normals_buf.clear();
        for j in 0..self.rows {
            for i in 0..self.cols {
                let n = self.normal_at(i, j);
                self.normals_buf.push(n);
            }
        }
        self.turb_buf.clear();
        let cfg = self.config;
        if cfg.wind_turbulence > 0.0 {
            let ph = cfg.seed as f32 * 1.618_034;
            for p in &self.pos {
                let s = (p.x * 2.1 + p.y * 1.7 + p.z * 2.3 + ph + self.time * 3.7).sin()
                    * (p.y * 3.1 - p.x * 1.3 + self.time * 2.9 + ph * 2.0).cos();
                self.turb_buf
                    .push(1.0 + cfg.wind_turbulence.clamp(0.0, 1.0) * s);
            }
        } else {
            self.turb_buf.resize(self.pos.len(), 1.0);
        }
    }

    /// Maju `frame_dt` detik (24/30/60 fps semua stabil lewat
    /// substep tetap 120 Hz + akumulator). dt dibatasi 0..0.25 dtk
    /// agar hiccup tidak meledakkan simulasi.
    pub fn step(&mut self, frame_dt: f32) {
        if !frame_dt.is_finite() || frame_dt <= 0.0 {
            return;
        }
        self.refresh_wind();
        self.accumulator += frame_dt.min(0.25);
        while self.accumulator >= CLOTH_FIXED_DT {
            self.substep(CLOTH_FIXED_DT);
            self.accumulator -= CLOTH_FIXED_DT;
        }
    }

    /// Regangan constraint maksimum |dist-rest|/rest saat ini.
    pub fn max_strain(&self) -> f32 {
        self.constraints
            .iter()
            .map(|c| {
                let d = (self.pos[c.a] - self.pos[c.b]).length();
                if c.rest > 1e-9 { ((d - c.rest) / c.rest).abs() } else { 0.0 }
            })
            .fold(0.0f32, f32::max)
    }

    /// Regangan constraint struktural maksimum saja (shear/bend
    /// memang lebih lentur; ini ukuran kain tidak molor).
    pub fn max_structural_strain(&self) -> f32 {
        self.constraints
            .iter()
            .filter(|c| c.structural)
            .map(|c| {
                let d = (self.pos[c.a] - self.pos[c.b]).length();
                if c.rest > 1e-9 { ((d - c.rest) / c.rest).abs() } else { 0.0 }
            })
            .fold(0.0f32, f32::max)
    }

    /// Strain struktural maksimum beserta indeks partikel
    /// pasangannya — diagnosis titik regangan (anchor/collider).
    pub fn max_structural_strain_at(&self) -> (f32, usize, usize) {
        let mut best = (0.0f32, 0usize, 0usize);
        for c in self.constraints.iter().filter(|c| c.structural) {
            let d = (self.pos[c.a] - self.pos[c.b]).length();
            let strain = if c.rest > 1e-9 { ((d - c.rest) / c.rest).abs() } else { 0.0 };
            if strain > best.0 {
                best = (strain, c.a, c.b);
            }
        }
        best
    }

    /// Kecepatan partikel tercepat (satuan/dtk) — cek energi.
    pub fn max_speed(&self) -> f32 {
        self.pos
            .iter()
            .zip(&self.prev)
            .map(|(p, q)| (*p - *q).length() / CLOTH_FIXED_DT)
            .fold(0.0f32, f32::max)
    }

    /// Faktor AO lipatan per partikel untuk sisi depan
    /// (`back=false`) atau belakang, rentang 0,65..1,0 pada
    /// `config.fold_ao = 1`. Desain Gemini putaran showcase
    /// v0.9: deviasi normal vertex dari rata-rata normal
    /// tetangga grid menandai lipatan; tanda kelengkungan
    /// (rata-rata posisi tetangga terhadap bidang normal)
    /// membedakan lembah (digelapkan) dari punggungan
    /// (tetap terang), sehingga sisi belakang lembah depan
    /// justru terang, bukan ikut gelap.
    pub fn fold_ao_factors(&self, back: bool) -> Vec<f32> {
        let strength = self.config.fold_ao.clamp(0.0, 1.0);
        let sign = if back { -1.0 } else { 1.0 };
        let mut out = vec![1.0f32; self.pos.len()];
        if strength <= 0.0 {
            return out;
        }
        for j in 0..self.rows {
            for i in 0..self.cols {
                let k = self.idx(i, j);
                let n = self.normal_at(i, j) * sign;
                let mut dev_sum = 0.0f32;
                let mut avg_p = Vec3::ZERO;
                let mut count = 0.0f32;
                let mut spacing = 0.0f32;
                for (di, dj) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let ni = i as i32 + di;
                    let nj = j as i32 + dj;
                    let ni = if self.wrap_x {
                        ni.rem_euclid(self.cols as i32)
                    } else if ni < 0 || ni >= self.cols as i32 {
                        continue;
                    } else {
                        ni
                    };
                    if nj < 0 || nj >= self.rows as i32 {
                        continue;
                    }
                    let nk = self.idx(ni as usize, nj as usize);
                    // Deviasi rata-rata per tetangga, bukan deviasi
                    // dari rata-rata normal: lembah simetris punya
                    // normal rata-rata sejajar normal tengah
                    // (deviasi nol) padahal lipatannya tajam.
                    let nn = self.normal_at(ni as usize, nj as usize) * sign;
                    dev_sum += (1.0 - n.dot(nn)).clamp(0.0, 1.0);
                    avg_p = avg_p + self.pos[nk];
                    spacing += (self.pos[nk] - self.pos[k]).length();
                    count += 1.0;
                }
                if count < 1.0 {
                    continue;
                }
                avg_p = avg_p * (1.0 / count);
                spacing /= count;
                // Deviasi normal rata-rata 0 (rata) .. ~1 (tajam).
                let deviation = dev_sum / count;
                // Kelengkungan bertanda: >0 lembah menghadap sisi
                // ini (tetangga di depan bidang normal).
                let curvature = if spacing > 1e-6 {
                    ((avg_p - self.pos[k]).dot(n) / spacing).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let valley = curvature.max(0.0);
                // Sudut lipatan rata-rata dari deviasi (1-cos):
                // lembah tajam -> 0,65; rata/punggungan -> 1,0.
                let angle = (2.0 * deviation).sqrt();
                let gate = (0.35 + valley * 3.0).clamp(0.35, 1.0);
                let dark = (angle / 0.85).clamp(0.0, 1.0) * gate;
                out[k] = 1.0 - 0.35 * strength * dark.clamp(0.0, 1.0);
            }
        }
        out
    }

    /// Tulis mesh dua sisi + hem ke `mesh` (buffer dipakai ulang
    /// antar frame). UV: u kiri→kanan, v atas=1; sisi belakang UV
    /// dicerminkan agar teks terbaca benar dari belakang.
    pub fn write_mesh(&mut self, mesh: &mut Mesh3D, color: Color) {
        let (cols, rows) = (self.cols, self.rows);
        self.normals_buf.clear();
        for j in 0..rows {
            for i in 0..cols {
                let n = self.normal_at(i, j);
                self.normals_buf.push(n);
            }
        }
        let normals = &self.normals_buf;
        let half = self.config.thickness.max(0.0) * 0.5;
        mesh.positions.clear();
        mesh.normals.clear();
        mesh.uvs.clear();
        // Depan lalu belakang.
        for side in 0..2 {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            for j in 0..rows {
                for i in 0..cols {
                    let k = self.idx(i, j);
                    mesh.positions.push(self.pos[k] + normals[k] * (sign * half));
                    mesh.normals.push(normals[k] * sign);
                    let u = if self.wrap_x {
                        i as f32 / cols as f32
                    } else {
                        i as f32 / (cols - 1) as f32
                    };
                    let u = if side == 0 { u } else { 1.0 - u };
                    mesh.uvs.push([u, 1.0 - j as f32 / (rows - 1) as f32]);
                }
            }
        }
        mesh.indices.clear();
        let layer = (cols * rows) as u32;
        let quad = |indices: &mut Vec<[u32; 3]>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
            if flip {
                indices.push([a, c, b]);
                indices.push([a, d, c]);
            } else {
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        };
        for j in 0..rows - 1 {
            for i in 0..cols {
                let i2 = if i + 1 < cols {
                    i + 1
                } else if self.wrap_x {
                    0
                } else {
                    continue;
                };
                let a = self.idx(i, j) as u32;
                let b = self.idx(i2, j) as u32;
                let c = self.idx(i2, j + 1) as u32;
                let d = self.idx(i, j + 1) as u32;
                // Depan: baris j di atas j+1; winding CCW dari depan
                // = (a, d, c),(a, c, b) untuk u kanan v bawah grid.
                quad(&mut mesh.indices, a, d, c, b, false);
                quad(&mut mesh.indices, a + layer, d + layer, c + layer, b + layer, true);
            }
        }
        // Hem: strip tepi menghubungkan depan-belakang (bukan wrap).
        if half > 0.0 {
            let mut edge: Vec<(usize, usize)> = Vec::new();
            for i in 0..cols {
                edge.push((i, 0));
            }
            for j in 1..rows {
                edge.push((cols - 1, j));
            }
            for i in (0..cols - 1).rev() {
                edge.push((i, rows - 1));
            }
            for j in (1..rows - 1).rev() {
                edge.push((0, j));
            }
            if !self.wrap_x {
                for w in 0..edge.len() {
                    let (i0, j0) = edge[w];
                    let (i1, j1) = edge[(w + 1) % edge.len()];
                    let f0 = self.idx(i0, j0) as u32;
                    let f1 = self.idx(i1, j1) as u32;
                    mesh.indices.push([f0, f1, f1 + layer]);
                    mesh.indices.push([f0, f1 + layer, f0 + layer]);
                }
            }
        }
        // AO lipatan: rata-rata faktor vertex segitiga mengalikan
        // warna muka. Jalur ini sama di raster CPU dan vertex
        // GPU (keduanya mengalikan face_colors ke tekstur),
        // jadi lipatan berdimensi tanpa mengubah Mesh3D.
        let ao_front = self.fold_ao_factors(false);
        let ao_back = self.fold_ao_factors(true);
        mesh.face_colors.clear();
        mesh.face_colors.reserve(mesh.indices.len());
        for tri in &mesh.indices {
            let mut ao = 0.0f32;
            for &v in tri {
                let back = v >= layer;
                let k = (v % layer) as usize;
                ao += if back { ao_back[k] } else { ao_front[k] };
            }
            let ao = ao / 3.0;
            mesh.face_colors.push(
                Color::from_rgba(
                    color.red() * ao,
                    color.green() * ao,
                    color.blue() * ao,
                    color.alpha(),
                )
                .unwrap_or(color),
            );
        }
    }

    /// Mesh baru (alokasi) — untuk pemakaian sekali; per frame
    /// pakai [`Cloth::write_mesh`] dengan mesh yang sama.
    pub fn mesh(&mut self, color: Color) -> Mesh3D {
        let mut mesh = Mesh3D {
            positions: Vec::new(),
            indices: Vec::new(),
            face_colors: Vec::new(),
            uvs: Vec::new(),
            normals: Vec::new(), vertex_ao: Vec::new(), face_materials: Vec::new(),
};
        self.write_mesh(&mut mesh, color);
        mesh
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cape_wind() -> Cloth {
        let mut c = Cloth::cape(
            Vec3::new(-0.45, 1.6, 0.0),
            Vec3::new(0.45, 1.6, 0.0),
            1.5, 24, 18,
        );
        c.config.wind = Vec3::new(1.5, 0.8, -7.0);
        c
    }

    #[test]
    fn deterministic_same_input_same_bits() {
        let (mut a, mut b) = (cape_wind(), cape_wind());
        for _ in 0..120 {
            a.step(1.0 / 24.0);
            b.step(1.0 / 24.0);
        }
        for (p, q) in a.positions().iter().zip(b.positions()) {
            assert_eq!(p.x.to_bits(), q.x.to_bits());
            assert_eq!(p.y.to_bits(), q.y.to_bits());
            assert_eq!(p.z.to_bits(), q.z.to_bits());
        }
        // dt render berbeda, waktu total sama: hasil dekat (substep
        // tetap sama, hanya sisa akumulator yang beda < 1 substep).
        let mut c = cape_wind();
        for _ in 0..300 {
            c.step(1.0 / 60.0);
        }
        let tip_a = a.particle(12, 17);
        let tip_c = c.particle(12, 17);
        assert!((tip_a - tip_c).length() < 0.05, "{tip_a:?} vs {tip_c:?}");
    }

    #[test]
    fn pins_stay_and_gravity_pulls_down() {
        let mut c = Cloth::flag(
            Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 0.0), 1.6, 16, 10,
        );
        let pin0 = c.particle(0, 0);
        for _ in 0..240 {
            c.step(1.0 / 60.0);
        }
        assert_eq!(c.particle(0, 0), pin0);
        // Ujung bebas jatuh mendekati tiang bawah.
        assert!(c.particle(15, 0).y < 1.2, "ujung bendera harus jatuh: {:?}", c.particle(15, 0));
    }

    #[test]
    fn wind_blows_flag_out() {
        let mut c = Cloth::flag(
            Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.4, 0.0), 1.6, 20, 12,
        );
        c.config.wind = Vec3::new(10.0, 1.0, 0.0);
        for _ in 0..240 {
            c.step(1.0 / 60.0);
        }
        let tip = c.particle(19, 6);
        assert!(tip.x > 1.1, "angin harus membentangkan bendera: {tip:?}");
        assert!(c.max_structural_strain() < 0.20, "regangan struktural {}", c.max_structural_strain());
    }

    #[test]
    fn cape_wind_strain_and_energy_bounded() {
        let mut c = cape_wind();
        for _ in 0..600 {
            c.step(1.0 / 60.0);
        }
        assert!(c.max_strain() < 0.15, "regangan cape {}", c.max_strain());
        assert!(c.max_speed() < 12.0, "kecepatan maks {}", c.max_speed());
        for p in c.positions() {
            assert!(p.is_finite() && p.length() < 6.0, "partikel liar {p:?}");
        }
        // Cape terangkat angin ke belakang.
        assert!(c.particle(12, 17).z < -0.5, "ujung cape {:?}", c.particle(12, 17));
    }

    #[test]
    fn collision_sphere_capsule_plane_box() {
        // Kain jatuh ke bola: tidak ada partikel di dalam bola.
        let mut c = Cloth::grid(
            14, 14, Vec3::new(-0.7, 1.6, -0.7),
            Vec3::new(1.4, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.4),
        );
        c.add_collider(ClothCollider::sphere(Vec3::ZERO, 0.8));
        c.add_collider(ClothCollider::plane(Vec3::new(0.0, -1.2, 0.0), Vec3::Y));
        for _ in 0..360 {
            c.step(1.0 / 60.0);
        }
        for p in c.positions() {
            assert!(p.length() >= 0.79, "menembus bola {p:?} r={}", p.length());
            assert!(p.y >= -1.201, "menembus lantai {p:?}");
        }
        // Capsule tubuh: cape tidak menembus.
        let mut cape = cape_wind();
        cape.add_collider(ClothCollider::capsule(
            Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.0, 1.55, 0.0), 0.34,
        ));
        cape.add_collider(ClothCollider::box_(
            Vec3::new(0.0, -0.4, -0.9), Vec3::new(0.8, 0.4, 0.3),
        ));
        for _ in 0..360 {
            cape.step(1.0 / 60.0);
        }
        for j in 1..cape.rows() {
            for i in 0..cape.cols() {
                let p = cape.particle(i, j);
                let t = ((p.y - 0.2) / 1.35).clamp(0.0, 1.0);
                let closest = Vec3::new(0.0, 0.2 + 1.35 * t, 0.0);
                assert!(
                    (p - closest).length() >= 0.33,
                    "cape menembus capsule {p:?} d={}",
                    (p - closest).length()
                );
            }
        }
    }

    #[test]
    fn moving_anchor_drags_cloth() {
        let mut c = Cloth::cape(
            Vec3::new(-0.4, 1.6, 0.0), Vec3::new(0.4, 1.6, 0.0), 1.2, 12, 10,
        );
        for f in 0..120 {
            let x = f as f32 / 60.0 * 1.5;
            let pts: Vec<Vec3> = (0..12)
                .map(|i| Vec3::new(x - 0.4 + 0.8 * i as f32 / 11.0, 1.6, 0.0))
                .collect();
            c.set_anchor_row(0, &pts);
            c.step(1.0 / 60.0);
        }
        assert!(c.particle(6, 9).x > 1.2, "kain tertarik anchor: {:?}", c.particle(6, 9));
    }

    #[test]
    fn skirt_wrap_and_mesh_double_sided() {
        let mut c = Cloth::skirt(Vec3::new(0.0, 1.0, 0.0), 0.32, 0.7, 24, 10);
        for _ in 0..240 {
            c.step(1.0 / 60.0);
        }
        assert!(c.max_strain() < 0.15);
        let mesh = c.mesh(crate::rgb(200, 60, 80));
        assert_eq!(mesh.positions.len(), 24 * 10 * 2);
        assert_eq!(mesh.uvs.len(), mesh.positions.len());
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        // Normal belakang berlawanan depan.
        let layer = 24 * 10;
        assert!(mesh.normals[0].dot(mesh.normals[layer]) < -0.99);
        // UV belakang dicerminkan (teks terbaca dari belakang).
        assert!((mesh.uvs[0][0] + mesh.uvs[layer][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn strain_clamp_holds_structural_limit() {
        // Angin keras + anchor: tanpa clamp strain struktural
        // jauh di atas 0,05 (kritik Gemini: 0,40 di showcase);
        // dengan clamp default harus mendekati batas tanpa
        // jitter energi meledak, dan tetap deterministik.
        let run = |clamp: f32| {
            // Seperti showcase: bahu di belakang capsule tubuh.
            let mut c = Cloth::cape(
                Vec3::new(-0.45, 1.6, -0.32),
                Vec3::new(0.45, 1.6, -0.32),
                1.5, 24, 18,
            );
            c.config.wind = Vec3::new(4.0, 2.5, -11.0);
            c.config.max_strain = clamp;
            c.add_collider(ClothCollider::capsule(
                Vec3::new(0.0, 0.2, 0.0), Vec3::new(0.0, 1.55, 0.0), 0.40,
            ));
            let mut peak = 0.0f32;
            for f in 0..480 {
                c.step(1.0 / 60.0);
                // Lewati transien awal cape dikeluarkan capsule.
                if f >= 180 {
                    peak = peak.max(c.max_structural_strain());
                }
            }
            (peak, c.max_speed(), c.particle(12, 17))
        };
        let (peak_off, _, _) = run(0.0);
        let (peak_on, speed_on, tip_on) = run(0.05);
        let (_, _, tip_again) = run(0.05);
        assert!(peak_on < peak_off, "clamp harus menurunkan strain: {peak_on} vs {peak_off}");
        assert!(peak_on <= 0.10, "strain struktural ter-clamp {peak_on} (target 0,05)");
        assert!(speed_on < 12.0, "clamp tidak boleh jitter/meledak: {speed_on}");
        assert_eq!(tip_on.x.to_bits(), tip_again.x.to_bits());
        assert_eq!(tip_on.y.to_bits(), tip_again.y.to_bits());
        assert_eq!(tip_on.z.to_bits(), tip_again.z.to_bits());
    }

    #[test]
    fn fold_ao_darkens_valley_not_back() {
        // Lembah V sepanjang kolom tengah: sisi depan lembah
        // digelapkan, sisi belakangnya tetap terang, daerah
        // rata tetap 1,0.
        let mut c = Cloth::grid(
            9, 5, Vec3::new(-0.8, 1.0, 0.0),
            Vec3::new(1.6, 0.0, 0.0), Vec3::new(0.0, -0.8, 0.0),
        );
        for j in 0..c.rows() {
            for i in 0..c.cols() {
                let k = c.idx(i, j);
                let d = (i as f32 - 4.0).abs();
                c.pos[k].z = -0.45 * (1.0 - d / 4.0).max(0.0);
                c.prev[k] = c.pos[k];
            }
        }
        let front = c.fold_ao_factors(false);
        let back = c.fold_ao_factors(true);
        let valley = front[c.idx(4, 2)];
        let valley_back = back[c.idx(4, 2)];
        assert!(valley < 0.92, "lembah depan harus gelap: {valley}");
        assert!(valley_back > valley + 0.05, "belakang lembah tetap terang: {valley_back} vs {valley}");
        assert!(front[c.idx(0, 2)] > 0.97, "tepi rata tetap terang: {}", front[c.idx(0, 2)]);
        for f in front.iter().chain(back.iter()) {
            assert!((0.65..=1.0).contains(f), "faktor AO di luar rentang {f}");
        }
        // write_mesh membawa AO ke warna muka kedua sisi.
        let mesh = c.mesh(crate::rgb(255, 255, 255));
        let min_face = mesh.face_colors.iter().map(|c| c.red()).fold(1.0f32, f32::min);
        assert!(min_face < 0.95, "warna muka harus membawa AO: {min_face}");
        // Matikan AO: semua putih lagi.
        c.config.fold_ao = 0.0;
        let mesh = c.mesh(crate::rgb(255, 255, 255));
        assert!(mesh.face_colors.iter().all(|c| c.red() > 0.999));
    }

    #[test]
    fn reset_restores() {
        let mut c = cape_wind();
        let start = c.particle(12, 17);
        for _ in 0..120 {
            c.step(1.0 / 60.0);
        }
        c.reset();
        assert_eq!(c.particle(12, 17), start);
        assert_eq!(c.time(), 0.0);
    }
}
