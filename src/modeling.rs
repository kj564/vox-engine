//! Modeling prosedural serius (v0.10): lathe, sweep, loft, extrude,
//! torus, bevel box, subdivision smoothing, merge/transform, baked
//! vertex AO, displacement noise deterministik.
//!
//! Terinspirasi permukaan modeling Bloodshot (anomalyco/bloodshot,
//! MIT: lathe/sweep/loft/subdivision/bevel) — implementasi ditulis
//! sendiri. Ini jawaban celah aset: disc gerinda, bantalan poles,
//! tangga semprot, syal/hood Kamja tidak lagi dirakit dari balok dan
//! ellipsoid mentah, tapi profil berputar/bergeser yang tracing-able.

use crate::scene3d::{Mat4, Mesh3D, Vec3};
use tiny_skia::Color;

fn mesh(positions: Vec<Vec3>, indices: Vec<[u32; 3]>, color: Color) -> Mesh3D {
    let face_colors = vec![color; indices.len()];
    let mut m = Mesh3D::new(positions, indices, face_colors);
    m.compute_smooth_normals();
    m
}

/// Lathe: profil (radius, y) diputar mengelilingi sumbu Y.
/// Profil bantalan poles/disc/truk tangki tinggal di-tracing.
pub fn lathe(profile: &[(f32, f32)], segments: u32, color: Color) -> Mesh3D {
    let seg = segments.max(3);
    // Profil radius ~0 = satu vertex pole + fan, bukan cincin seg
    // vertex berimpit yang melahirkan segitiga degenerate di tiap
    // tutup (cacat polishing_pad/grind_disc: 192 degenerate).
    let mut pos = Vec::new();
    let mut rings: Vec<(u32, bool)> = Vec::new(); // (base, is_pole)
    for &(r, y) in profile {
        rings.push((pos.len() as u32, r.abs() < 1e-6));
        if r.abs() < 1e-6 {
            pos.push(Vec3::new(0.0, y, 0.0));
        } else {
            for s in 0..seg {
                let a = std::f32::consts::TAU * s as f32 / seg as f32;
                pos.push(Vec3::new(r * a.cos(), y, r * a.sin()));
            }
        }
    }
    let mut idx = Vec::new();
    for p in 0..rings.len().saturating_sub(1) {
        let (a_base, a_pole) = rings[p];
        let (b_base, b_pole) = rings[p + 1];
        if a_pole && b_pole { continue; }
        for s in 0..seg {
            let sn = (s + 1) % seg;
            if a_pole {
                idx.push([a_base, b_base + s, b_base + sn]);
            } else if b_pole {
                idx.push([a_base + s, b_base, a_base + sn]);
            } else {
                let (a, b) = (a_base + s, a_base + sn);
                let (c, d) = (b_base + s, b_base + sn);
                idx.push([a, c, b]);
                idx.push([b, c, d]);
            }
        }
    }
    mesh(pos, idx, color)
}

/// Sweep: lingkaran radius `radius` digeser sepanjang path (tangga
/// semprot, kabel, syal, ekor, pipa). Frame paralel-transport agar
/// tidak memuntir.
pub fn sweep(path: &[Vec3], radius: f32, segments: u32, color: Color) -> Mesh3D {
    let seg = segments.max(3);
    if path.len() < 2 { return mesh(vec![], vec![], color); }
    let mut pos = Vec::new();
    let mut tangent = (path[1] - path[0]).normalize();
    let mut normal = if tangent.y.abs() < 0.9 { Vec3::Y.cross(tangent).normalize() }
        else { Vec3::new(1.0, 0.0, 0.0).cross(tangent).normalize() };
    for i in 0..path.len() {
        let t = if i + 1 < path.len() { (path[i + 1] - path[i]).normalize() }
            else { (path[i] - path[i - 1]).normalize() };
        // Parallel transport: proyeksikan normal lama ke bidang tegak t.
        normal = (normal - t * normal.dot(t)).normalize();
        if normal.length() < 0.5 { normal = Vec3::Y.cross(t).normalize(); }
        tangent = t;
        let binormal = tangent.cross(normal);
        for s in 0..seg {
            let a = std::f32::consts::TAU * s as f32 / seg as f32;
            pos.push(path[i] + (normal * a.cos() + binormal * a.sin()) * radius);
        }
    }
    let mut idx = Vec::new();
    for p in 0..path.len() - 1 {
        for s in 0..seg {
            let a = (p as u32) * seg + s;
            let b = (p as u32) * seg + (s + 1) % seg;
            idx.push([a, a + seg, b]);
            idx.push([b, a + seg, b + seg]);
        }
    }
    mesh(pos, idx, color)
}

/// Loft: cincin-cincin titik (jumlah sama) disambung jadi permukaan
/// (badan truk, hood, bob rambut, sangkar).
/// Loft M4 (v0.11): cap fan dua ujung, UV silindris (u keliling,
/// v sepanjang cincin), crease-split 45 derajat agar tepi cap tajam
/// tapi dinding halus. Cincin beda panjang ditolak (mesh kosong).
pub fn loft(rings: &[Vec<Vec3>], color: Color) -> Mesh3D {
    if rings.len() < 2 || rings[0].len() < 3 { return mesh(vec![], vec![], color); }
    let n = rings[0].len();
    if rings.iter().any(|r| r.len() != n) { return mesh(vec![], vec![], color); }
    let mut pos: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    // Seam UV diduplikasi: n+1 vertex per cincin.
    for (r, ring) in rings.iter().enumerate() {
        for s in 0..=n {
            pos.push(ring[s % n]);
            uvs.push([s as f32 / n as f32, r as f32 / (rings.len() - 1) as f32]);
        }
    }
    let stride = (n + 1) as u32;
    let mut idx = Vec::new();
    for r in 0..rings.len() - 1 {
        for s in 0..n as u32 {
            let a = r as u32 * stride + s;
            let b = a + 1;
            idx.push([a, a + stride, b]);
            idx.push([b, a + stride, b + stride]);
        }
    }
    // Cap fan: centroid cincin pertama/terakhir.
    let centroid = |ring: &[Vec3]| ring.iter().fold(Vec3::ZERO, |a, &p| a + p) * (1.0 / ring.len() as f32);
    let c0 = pos.len() as u32; pos.push(centroid(&rings[0])); uvs.push([0.5, 0.0]);
    let c1 = pos.len() as u32; pos.push(centroid(&rings[rings.len() - 1])); uvs.push([0.5, 1.0]);
    let last = (rings.len() - 1) as u32 * stride;
    for s in 0..n as u32 {
        idx.push([c0, s + 1, s]);
        idx.push([c1, last + s, last + s + 1]);
    }
    let mut m = mesh(pos, idx, color);
    m.uvs = uvs;
    m.recompute_crease_split_normals(45.0);
    m
}

/// Extrude poligon 2D (x,y) sepanjang Z sedalam `depth`, tutup dua sisi.
pub fn extrude(polygon: &[(f32, f32)], depth: f32, color: Color) -> Mesh3D {
    let n = polygon.len();
    if n < 3 { return mesh(vec![], vec![], color); }
    let mut pos = Vec::new();
    for &(x, y) in polygon { pos.push(Vec3::new(x, y, -depth / 2.0)); }
    for &(x, y) in polygon { pos.push(Vec3::new(x, y, depth / 2.0)); }
    let mut idx = Vec::new();
    for i in 1..n - 1 {
        idx.push([0, i as u32 + 1, i as u32]);
        idx.push([n as u32, n as u32 + i as u32, n as u32 + i as u32 + 1]);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        idx.push([i as u32, j as u32, n as u32 + j as u32]);
        idx.push([i as u32, n as u32 + j as u32, n as u32 + i as u32]);
    }
    mesh(pos, idx, color)
}

pub fn torus(major: f32, minor: f32, seg_major: u32, seg_minor: u32, color: Color) -> Mesh3D {
    let (sm, sn) = (seg_major.max(3), seg_minor.max(3));
    let mut pos = Vec::new();
    for i in 0..sm {
        let a = std::f32::consts::TAU * i as f32 / sm as f32;
        for j in 0..sn {
            let b = std::f32::consts::TAU * j as f32 / sn as f32;
            let r = major + minor * b.cos();
            pos.push(Vec3::new(r * a.cos(), minor * b.sin(), r * a.sin()));
        }
    }
    let mut idx = Vec::new();
    for i in 0..sm {
        for j in 0..sn {
            let a = i * sn + j;
            let b = ((i + 1) % sm) * sn + j;
            let c = i * sn + (j + 1) % sn;
            let d = ((i + 1) % sm) * sn + (j + 1) % sn;
            idx.push([a, b, c]);
            idx.push([c, b, d]);
        }
    }
    mesh(pos, idx, color)
}

/// Kotak ber-bevel: loft cincin superellipse bertingkat — tepi tidak
/// lagi tajam balok Roblox mentah, highlight menangkap bevel.
pub fn bevel_box(w: f32, h: f32, d: f32, bevel: f32, color: Color) -> Mesh3D {
    let b = bevel.min(w.min(h).min(d) * 0.49).max(0.0);
    let ring = |hw: f32, hd: f32, y: f32| -> Vec<Vec3> {
        let seg = 24;
        (0..seg).map(|s| {
            let a = std::f32::consts::TAU * s as f32 / seg as f32;
            let (c, sn) = (a.cos(), a.sin());
            let e = 0.35; // superellipse mendekati persegi
            Vec3::new(
                hw * c.signum() * c.abs().powf(e),
                y,
                hd * sn.signum() * sn.abs().powf(e),
            )
        }).collect()
    };
    let (hw, hd, hh) = (w / 2.0, d / 2.0, h / 2.0);
    loft(&[
        ring(hw - b, hd - b, -hh),
        ring(hw, hd, -hh + b),
        ring(hw, hd, hh - b),
        ring(hw - b, hd - b, hh),
    ], color)
}

/// Subdivision smoothing: tiap segitiga -> 4, vertex digeser ke
/// rata-rata tetangga (aproksimasi Loop tanpa crease).
pub fn subdivide(m: &Mesh3D, iterations: u32) -> Mesh3D {
    let mut cur = m.clone();
    for _ in 0..iterations {
        let mut pos = cur.positions.clone();
        let keep_uv = cur.uvs.len() == cur.positions.len() && !cur.uvs.is_empty();
        let mut uvs: Vec<[f32; 2]> = if keep_uv { cur.uvs.clone() } else { Vec::new() };
        let mut mid: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut get_mid = |a: u32, b: u32, pos: &mut Vec<Vec3>, uvs: &mut Vec<[f32; 2]>| -> u32 {
            let key = (a.min(b), a.max(b));
            *mid.entry(key).or_insert_with(|| {
                pos.push((cur.positions[a as usize] + cur.positions[b as usize]) * 0.5);
                if keep_uv {
                    let (ua, ub) = (cur.uvs[a as usize], cur.uvs[b as usize]);
                    uvs.push([(ua[0] + ub[0]) * 0.5, (ua[1] + ub[1]) * 0.5]);
                }
                pos.len() as u32 - 1
            })
        };
        let mut idx = Vec::new();
        let mut colors = Vec::new();
        let mut mats = Vec::new();
        for (ti, tri) in cur.indices.iter().enumerate() {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            let ab = get_mid(a, b, &mut pos, &mut uvs);
            let bc = get_mid(b, c, &mut pos, &mut uvs);
            let ca = get_mid(c, a, &mut pos, &mut uvs);
            let col = cur.face_colors.get(ti).copied().unwrap_or_else(|| Color::WHITE);
            for t in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                idx.push(t);
                colors.push(col);
                mats.push(cur.material_at(ti));
            }
        }
        // Smoothing vertex lama ke centroid tetangga (bobot 0.25).
        let mut acc = vec![Vec3::ZERO; pos.len()];
        let mut cnt = vec![0f32; pos.len()];
        for tri in &idx {
            for &i in tri {
                for &j in tri {
                    if i != j { acc[i as usize] = acc[i as usize] + pos[j as usize]; cnt[i as usize] += 1.0; }
                }
            }
        }
        for i in 0..cur.positions.len() {
            if cnt[i] > 0.0 {
                pos[i] = pos[i] * 0.75 + acc[i] * (0.25 / cnt[i]);
            }
        }
        let keep_ao = cur.vertex_ao.len() == cur.positions.len() && !cur.vertex_ao.is_empty();
        let mut ao: Vec<f32> = if keep_ao { cur.vertex_ao.clone() } else { Vec::new() };
        if keep_ao { ao.resize(pos.len(), 1.0); }
        let had_mats = !cur.face_materials.is_empty();
        cur = Mesh3D::new(pos, idx, colors);
        if keep_uv { cur.uvs = uvs; }
        if keep_ao { cur.vertex_ao = ao; }
        if had_mats { cur.face_materials = mats; }
        cur.compute_smooth_normals();
    }
    cur
}

/// Gabung banyak mesh (warna muka dipertahankan) jadi satu aset.
/// UV dipertahankan bila semua mesh ber-UV lengkap; bila ada yang
/// tanpa UV, hasil tanpa UV (kontrak: uvs kosong atau == vertices,
/// tidak pernah setengah). Dulu UV selalu dibuang diam-diam.
pub fn merge(meshes: &[Mesh3D]) -> Mesh3D {
    let (mut pos, mut idx, mut colors, mut uvs, mut normals, mut aos, mut mats) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let keep_ao = !meshes.is_empty()
        && meshes.iter().all(|m| m.vertex_ao.len() == m.positions.len());
    // Merge selalu menulis grup: tiap mesh sumber grup sendiri
    // (offset), jadi split_by_material selalu bisa memisah lagi.
    let any_mats = !meshes.is_empty();
    let mut mat_offset: u16 = 0;
    let keep_uv = !meshes.is_empty()
        && meshes.iter().all(|m| m.uvs.len() == m.positions.len());
    // Split-normal dipertahankan (usul Gemini): zona disc/pad yang
    // normalnya sudah benar tidak dihaluskan melintasi batas zona
    // oleh compute_smooth_normals gabungan.
    let keep_normals = !meshes.is_empty()
        && meshes.iter().all(|m| m.normals.len() == m.positions.len());
    for m in meshes {
        let base = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        if keep_uv { uvs.extend_from_slice(&m.uvs); }
        if keep_normals { normals.extend_from_slice(&m.normals); }
        if keep_ao { aos.extend_from_slice(&m.vertex_ao); }
        for (ti, tri) in m.indices.iter().enumerate() {
            idx.push([tri[0] + base, tri[1] + base, tri[2] + base]);
            colors.push(m.face_colors.get(ti).copied().unwrap_or(Color::WHITE));
            if any_mats { mats.push(m.material_at(ti).saturating_add(mat_offset)); }
        }
        // Grup material tiap mesh tidak bertabrakan sesudah merge.
        let max_mat = (0..m.indices.len()).map(|ti| m.material_at(ti)).max().unwrap_or(0);
        mat_offset = mat_offset.saturating_add(max_mat).saturating_add(1);
    }
    let mut out = Mesh3D::new(pos, idx, colors);
    if keep_uv { out.uvs = uvs; }
    if keep_ao { out.vertex_ao = aos; }
    if any_mats { out.face_materials = mats; }
    if keep_normals { out.normals = normals; } else { out.compute_smooth_normals(); }
    out
}

pub fn transformed(m: &Mesh3D, mat: Mat4) -> Mesh3D {
    let mut out = m.clone();
    out.positions = m.positions.iter().map(|&p| mat.transform_point(p)).collect();
    out.compute_smooth_normals();
    out
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263)
        ^ z.wrapping_mul(1274126177) ^ seed as i32).unsigned_abs() as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1103515245);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}

/// Value-noise fBm deterministik 3D, -1..1.
pub fn fbm(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let (mut amp, mut freq, mut sum, mut norm) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for _ in 0..octaves.max(1) {
        let q = p * freq;
        let (x0, y0, z0) = (q.x.floor(), q.y.floor(), q.z.floor());
        let (fx, fy, fz) = (q.x - x0, q.y - y0, q.z - z0);
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let (sx, sy, sz) = (s(fx), s(fy), s(fz));
        let mut v = 0.0;
        for dx in 0..2 { for dy in 0..2 { for dz in 0..2 {
            let w = (if dx == 0 { 1.0 - sx } else { sx })
                * (if dy == 0 { 1.0 - sy } else { sy })
                * (if dz == 0 { 1.0 - sz } else { sz });
            v += w * hash3(x0 as i32 + dx, y0 as i32 + dy, z0 as i32 + dz, seed);
        }}}
        sum += amp * (v * 2.0 - 1.0);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// Displacement permukaan sepanjang normal (pasir ripple, batu,
/// puing, kulit) — deterministik dari seed.
pub fn displace(m: &Mesh3D, amplitude: f32, frequency: f32, seed: u32) -> Mesh3D {
    let mut out = m.clone();
    if out.normals.len() != out.positions.len() { out.compute_smooth_normals(); }
    for i in 0..out.positions.len() {
        let d = fbm(out.positions[i] * frequency, 4, seed) * amplitude;
        out.positions[i] = out.positions[i] + out.normals[i] * d;
    }
    out.compute_smooth_normals();
    out
}

/// Baked AO per-vertex: raycast hemisferik melawan mesh sendiri.
/// Mengembalikan faktor 0..1 per vertex (1 = terbuka).
pub fn bake_vertex_ao(m: &Mesh3D, samples: u32, radius: f32, seed: u32) -> Vec<f32> {
    let mut normals = m.normals.clone();
    if normals.len() != m.positions.len() {
        let mut c = m.clone();
        c.compute_smooth_normals();
        normals = c.normals;
    }
    let tris: Vec<[Vec3; 3]> = m.indices.iter().map(|t| {
        [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]]
    }).collect();
    let mut rng = seed.max(1);
    let mut next = move || {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        (rng & 0xffffff) as f32 / 0xffffff as f32
    };
    m.positions.iter().enumerate().map(|(i, &p)| {
        let n = normals[i];
        let tangent = if n.y.abs() < 0.9 { Vec3::Y.cross(n).normalize() }
            else { Vec3::new(1.0, 0.0, 0.0).cross(n).normalize() };
        let bitangent = n.cross(tangent);
        let origin = p + n * 1e-3;
        let mut occluded = 0u32;
        for _ in 0..samples.max(1) {
            let (u, v) = (next(), next());
            let r = u.sqrt();
            let phi = std::f32::consts::TAU * v;
            let dir = (tangent * (r * phi.cos()) + bitangent * (r * phi.sin())
                + n * (1.0 - u).sqrt()).normalize();
            if tris.iter().any(|t| ray_tri(origin, dir, t, radius)) { occluded += 1; }
        }
        1.0 - occluded as f32 / samples.max(1) as f32
    }).collect()
}

/// Bake AO langsung ke kontrak vertex_ao mesh (v0.11).
pub fn bake_ao_into(m: &mut Mesh3D, samples: u32, radius: f32, seed: u32) {
    m.vertex_ao = bake_vertex_ao(m, samples, radius, seed);
}

/// Superellipsoid pole-fan (usul Claude mesh_prim, diadaptasi ke
/// modeling.rs): exponent <1 kotak membulat (badan Kamja/props),
/// =1 ellipsoid. Pole satu vertex + fan, tanpa degenerate.
pub fn superellipsoid(radii: Vec3, exponent: f32, seg: u32, rings: u32, color: Color) -> Mesh3D {
    let (seg, rings) = (seg.max(4), rings.max(3));
    let e = exponent.clamp(0.15, 2.0);
    let sp = |v: f32| v.signum() * v.abs().powf(e);
    let mut pos = vec![Vec3::new(0.0, radii.y, 0.0)];
    for j in 1..rings {
        let phi = j as f32 / rings as f32 * std::f32::consts::PI;
        for i in 0..seg {
            let th = i as f32 / seg as f32 * std::f32::consts::TAU;
            pos.push(Vec3::new(
                radii.x * sp(phi.sin()) * sp(th.sin()),
                radii.y * sp(phi.cos()),
                radii.z * sp(phi.sin()) * sp(th.cos()),
            ));
        }
    }
    let bottom = pos.len() as u32;
    pos.push(Vec3::new(0.0, -radii.y, 0.0));
    let ring = |j: u32| 1 + (j - 1) * seg;
    let mut idx = Vec::new();
    for i in 0..seg {
        idx.push([0, ring(1) + i, ring(1) + (i + 1) % seg]);
    }
    for j in 1..rings - 1 {
        for i in 0..seg {
            let a = ring(j) + i;
            let b = ring(j) + (i + 1) % seg;
            idx.push([a, a + seg, b]);
            idx.push([b, a + seg, b + seg]);
        }
    }
    let last = ring(rings - 1);
    for i in 0..seg {
        idx.push([last + i, bottom, last + (i + 1) % seg]);
    }
    mesh(pos, idx, color)
}

/// Bantalan poles berprofil tracing (remake piramida): fringe tipis
/// di tepi, ring terang, inti gelap besar, hub tengah — bukan cakram
/// datar/ellipsoid. Sumbu Y; putar mesh untuk menempel di muka miring.
/// `radius` satuan dunia, `thickness` kedalaman total.
pub fn polishing_pad(radius: f32, thickness: f32) -> Mesh3D {
    let (r, t) = (radius.max(0.01), thickness.max(0.01));
    let fringe = Color::from_rgba8(214, 226, 232, 255);
    let ring = Color::from_rgba8(126, 178, 205, 255);
    let core = Color::from_rgba8(52, 58, 66, 255);
    let hub = Color::from_rgba8(28, 30, 34, 255);
    // Profil lathe per zona warna, radius relatif terhadap r.
    let zone = |r0: f32, r1: f32, y0: f32, y1: f32, c: Color| {
        lathe(&[(r0 * r, y0 * t), (r1 * r, y0 * t), (r1 * r, y1 * t), (r0 * r, y1 * t)], 48, c)
    };
    merge(&[
        zone(0.00, 0.52, -0.50, 0.30, core),
        zone(0.52, 0.82, -0.50, 0.42, ring),
        zone(0.82, 1.00, -0.50, 0.18, fringe),
        zone(0.00, 0.16, 0.30, 0.50, hub),
        // Fringe berbulu: torus tipis ber-displace deterministik.
        displace(&torus(0.94 * r, 0.055 * r, 48, 8, fringe), 0.02 * r, 6.0 / r, 11),
    ])
}

/// Disc gerinda berprofil: badan abu hangat, tepi abrasif terang,
/// hub gelap kecil — menghindari bacaan "mata" (ring putih + inti
/// hitam besar) yang dikritik pada disc aerial remake.
pub fn grind_disc(radius: f32, thickness: f32) -> Mesh3D {
    let (r, t) = (radius.max(0.01), thickness.max(0.01));
    let body = Color::from_rgba8(168, 158, 146, 255);
    let edge = Color::from_rgba8(196, 188, 172, 255);
    let hub = Color::from_rgba8(70, 68, 64, 255);
    let zone = |r0: f32, r1: f32, y0: f32, y1: f32, c: Color| {
        lathe(&[(r0 * r, y0 * t), (r1 * r, y0 * t), (r1 * r, y1 * t), (r0 * r, y1 * t)], 48, c)
    };
    merge(&[
        zone(0.00, 0.86, -0.50, 0.50, body),
        zone(0.86, 1.00, -0.38, 0.38, edge),
        zone(0.00, 0.14, 0.50, 0.72, hub),
    ])
}

pub(crate) fn ray_tri(origin: Vec3, dir: Vec3, tri: &[Vec3; 3], max_t: f32) -> bool {
    let (e1, e2) = (tri[1] - tri[0], tri[2] - tri[0]);
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 { return false; }
    let inv = 1.0 / det;
    let tv = origin - tri[0];
    let u = tv.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) { return false; }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 { return false; }
    let t = e2.dot(q) * inv;
    t > 1e-4 && t < max_t
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lathe_disc_profile() {
        let m = lathe(&[(0.0, -0.1), (1.0, -0.1), (1.0, 0.1), (0.0, 0.1)], 32, Color::WHITE);
        assert_eq!(m.indices.len(), 32 * 4); // fan bawah + sisi + fan atas
        assert_eq!(m.audit().degenerate_triangles, 0, "{:?}", m.audit());
        let max_r = m.positions.iter().map(|p| (p.x * p.x + p.z * p.z).sqrt()).fold(0.0f32, f32::max);
        assert!((max_r - 1.0).abs() < 1e-5);
    }
    #[test]
    fn sweep_and_subdivide_grow() {
        let s = sweep(&[Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 2.0, 0.0)], 0.1, 8, Color::WHITE);
        assert_eq!(s.indices.len(), 2 * 8 * 2);
        let sub = subdivide(&s, 1);
        assert_eq!(sub.indices.len(), s.indices.len() * 4);
    }
    #[test]
    fn fbm_deterministic_bounded() {
        let a = fbm(Vec3::new(1.3, 2.7, 0.4), 4, 7);
        assert_eq!(a, fbm(Vec3::new(1.3, 2.7, 0.4), 4, 7));
        assert!(a.abs() <= 1.0);
    }
    #[test]
    fn pad_and_disc_profiles_bounded() {
        for m in [polishing_pad(2.0, 0.4), grind_disc(2.0, 0.3)] {
            assert!(m.indices.len() > 500);
            let max_r = m.positions.iter().map(|p| (p.x * p.x + p.z * p.z).sqrt()).fold(0.0f32, f32::max);
            assert!(max_r <= 2.05 && max_r > 1.9, "max_r {max_r}");
            // Multi-zona warna: bukan satu warna cakram datar.
            let mut colors: Vec<_> = m.face_colors.iter().map(|c| format!("{c:?}")).collect();
            colors.sort(); colors.dedup();
            assert!(colors.len() >= 3, "{colors:?}");
            assert_eq!(m.audit().degenerate_triangles, 0, "degenerate: {:?}", m.audit());
        }
    }
    #[test]
    fn ao_open_plane_near_one() {
        let m = crate::scene3d::Mesh3D::plane(4.0, Color::WHITE);
        let ao = bake_vertex_ao(&m, 16, 2.0, 3);
        assert!(ao.iter().all(|&v| v > 0.8), "{ao:?}");
    }

    #[test]
    fn superellipsoid_pole_fan_no_degenerate() {
        for e in [0.35, 1.0, 1.6] {
            let m = superellipsoid(Vec3::new(1.0, 0.7, 0.8), e, 24, 16, Color::WHITE);
            let a = m.audit();
            assert_eq!(a.degenerate_triangles, 0, "e={e}: {a:?}");
            assert!(a.signed_volume > 0.5, "e={e} vol {}", a.signed_volume);
            assert!(a.is_watertight(), "e={e}: {a:?}");
        }
    }
    #[test]
    fn sanitize_drops_degenerate_keeps_colors() {
        let mut m = Mesh3D::new(
            vec![Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::ZERO],
            vec![[0, 1, 2], [0, 3, 1], [0, 1, 99]],
            vec![Color::WHITE, Color::BLACK, Color::BLACK],
        );
        assert_eq!(m.sanitize_degenerates(), 2);
        assert_eq!(m.indices.len(), 1);
        assert_eq!(m.face_colors.len(), 1);
        assert_eq!(m.audit().degenerate_triangles, 0);
    }
    #[test]
    fn loft_m4_caps_uv_crease() {
        let ring = |y: f32, r: f32| (0..12).map(|i| {
            let a = i as f32 / 12.0 * std::f32::consts::TAU;
            Vec3::new(r * a.cos(), y, r * a.sin())
        }).collect::<Vec<_>>();
        let m = loft(&[ring(0.0, 1.0), ring(1.0, 0.8), ring(2.0, 0.5)], Color::WHITE);
        let a = m.audit();
        assert!(a.is_valid(), "{:?}", a.errors);
        assert_eq!(a.degenerate_triangles, 0);
        assert_eq!(m.uvs.len(), m.positions.len());
        assert!(a.signed_volume > 0.5, "vol {}", a.signed_volume);
        // Cincin beda panjang ditolak.
        assert!(loft(&[ring(0.0, 1.0), vec![Vec3::ZERO; 3]], Color::WHITE).indices.is_empty());
    }
    #[test]
    fn material_groups_and_ao_contract() {
        let mut a = Mesh3D::cuboid(1.0, 1.0, 1.0, [Color::WHITE; 6]);
        a.face_materials = vec![1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0];
        a.vertex_ao = vec![0.5; a.positions.len()];
        let groups = a.material_groups();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].material, 0);
        assert_eq!(groups[0].count + groups[1].count, 12);
        assert!(a.audit().is_valid());
        // Merge: grup mesh kedua tidak bertabrakan, AO dipertahankan.
        let mut b = a.clone();
        let merged = merge(&[a, b.clone()]);
        assert!(merged.audit().is_valid(), "{:?}", merged.audit().errors);
        assert_eq!(merged.vertex_ao.len(), merged.positions.len());
        let max_mat = *merged.face_materials.iter().max().unwrap();
        assert!(max_mat >= 2, "offset grup merge: {max_mat}");
        // AO di luar kontrak = error audit.
        b.vertex_ao[0] = 1.5;
        assert!(!b.audit().is_valid());
    }
    #[test]
    fn winding_fix_and_crease_split() {
        let mut m = Mesh3D::sphere(1.0, 16, 12, Color::WHITE);
        for t in &mut m.indices { t.swap(1, 2); }
        assert!(m.audit().signed_volume < 0.0);
        let flipped = m.fix_inverted_winding(Vec3::ZERO);
        assert_eq!(flipped, m.indices.len());
        assert!(m.audit().signed_volume > 0.0);
        // Dua quad tegak lurus berbagi tepi: crease 45 memisah normal.
        let mut c = Mesh3D::new(
            vec![Vec3::ZERO, Vec3::new(1.0,0.0,0.0), Vec3::new(0.0,0.0,-1.0), Vec3::new(0.0,-1.0,0.0)],
            vec![[0,2,1],[0,1,3]], vec![Color::WHITE; 2]);
        let before = c.positions.len();
        let splits = c.recompute_crease_split_normals(45.0);
        assert!(splits > 0 && c.positions.len() > before);
        assert!(c.audit().is_valid(), "{:?}", c.audit().errors);
        assert!(c.normals.iter().all(|n| (n.length() - 1.0).abs() < 1e-4));
    }
    #[test]
    fn split_material_render_parity_and_ao_deterministic() {
        use crate::scene3d::{render_scene3d_pixmap, Camera3D, Object3D, Scene3D, Transform3D};
        let mut m = merge(&[
            Mesh3D::cuboid(1.0, 1.0, 1.0, [Color::from_rgba8(200, 80, 60, 255); 6]),
            transformed(&Mesh3D::sphere(0.6, 16, 12, Color::from_rgba8(60, 120, 200, 255)),
                crate::scene3d::Mat4::from_trs(Vec3::new(1.2, 0.2, 0.0), Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0))),
        ]);
        // AO deterministik: bake dua kali seed sama = bit sama.
        let ao1 = bake_vertex_ao(&m, 16, 2.0, 42);
        let ao2 = bake_vertex_ao(&m, 16, 2.0, 42);
        assert_eq!(ao1, ao2);
        assert!(ao1.iter().all(|v| (0.0..=1.0).contains(v)));
        m.vertex_ao = ao1;
        assert!(m.audit().is_valid(), "{:?}", m.audit().errors);
        let parts = m.split_by_material();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts.iter().map(|(_, p)| p.indices.len()).sum::<usize>(), m.indices.len());
        // Paritas render: satu objek vs pecahan per material.
        let cam = Camera3D::new(Vec3::new(0.0, 1.5, 6.0), Vec3::ZERO).with_fov(50.0);
        let scene = Scene3D::new(cam);
        let whole = render_scene3d_pixmap(&scene,
            &[Object3D::new(&m, Transform3D::identity())], 160, 120);
        let objs: Vec<_> = parts.iter()
            .map(|(_, p)| Object3D::new(p, Transform3D::identity())).collect();
        let split = render_scene3d_pixmap(&scene, &objs, 160, 120);
        let d = crate::verify::diff_pixmaps(&whole, &split).unwrap();
        assert_eq!(d.mae, 0.0, "paritas split material MAE {}", d.mae);
        assert_eq!(crate::verify::proof_hash(&whole), crate::verify::proof_hash(&split));
    }
    #[test]
    fn merge_and_subdivide_preserve_uv_contract() {
        let c = Mesh3D::cuboid(1.0, 1.0, 1.0, [Color::WHITE; 6]);
        assert_eq!(c.uvs.len(), c.positions.len());
        let merged = merge(&[c.clone(), c.clone()]);
        assert_eq!(merged.uvs.len(), merged.positions.len());
        assert!(merged.audit().is_valid(), "{:?}", merged.audit().errors);
        let sub = subdivide(&c, 1);
        assert_eq!(sub.uvs.len(), sub.positions.len());
        assert!(sub.audit().is_valid());
        // Campuran ber-UV + tanpa UV: hasil tanpa UV, bukan setengah.
        let bare = lathe(&[(0.1, 0.0), (1.0, 1.0)], 8, Color::WHITE);
        let mixed = merge(&[c, bare]);
        assert!(mixed.uvs.is_empty() && mixed.audit().is_valid());
    }
}
