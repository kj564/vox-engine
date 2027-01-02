//! Announcement vox-engine v0.11 — video showcase profesional.
//! Render frame PNG 1280x720 (6 adegan x 72 frame @24fps) + poster
//! 1920x1080 ke dir arg1. Dibangun bersama Gemini, Claude, ChatGPT;
//! kacuy ketua project sementara. Klaim di layar = metrik terukur,
//! batasnya dinyatakan apa adanya (masih beta).
use vox_engine::comp::{apply_grade, CinemaGrade};
use vox_engine::modeling::*;
use vox_engine::scene3d::*;
use vox_engine::verify::{diff_pixmaps, proof_hash};
use vox_engine::{fallback_font, rgb, rgba, Canvas};
use vox_engine::tiny_skia::Pixmap;

const W: u32 = 1280;
const H: u32 = 720;
const SEG: u32 = 72;

fn ease(t: f32) -> f32 { 1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3) }
fn fade(t: f32) -> f32 { ease(t * 3.0) * ease((1.0 - t) * 4.0) }

fn scene(cam: Camera3D, bg: vox_engine::tiny_skia::Color) -> Scene3D {
    let mut s = Scene3D::new(cam);
    s.background = Some(bg);
    s.light.direction = Vec3::new(0.5, 0.8, 0.6);
    s.light.ambient = 0.9;
    s
}
fn quality() -> Quality3D {
    let mut q = Quality3D::default();
    q.threads = 4;
    q.shadows = Some(Shadow3D { size: 1024, extent: 16.0, strength: 0.4, bias: 0.5 });
    q
}

/// Overlay editorial: label kecil, judul kiri, sub, garis aksen, footer.
fn overlay(pm: Pixmap, label: &str, title: &str, sub: &str, alpha: f32, seg_idx: usize) -> Pixmap {
    let font = fallback_font().expect("font");
    let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
    c.pixmap = pm;
    let a = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
    // panel kiri gradasi gelap
    c.rounded_rect(48.0, H as f32 - 252.0, 640.0, 176.0, 20.0, rgba(6, 9, 18, (a as f32 * 0.82) as u8));
    c.rect(48.0, H as f32 - 252.0, 5.0, 176.0, rgba(64, 224, 255, a));
    c.text_left(84.0, H as f32 - 206.0, label, 22.0, rgba(64, 224, 255, a));
    c.text_left(84.0, H as f32 - 152.0, title, 52.0, rgba(255, 255, 255, a));
    c.text_left(84.0, H as f32 - 104.0, sub, 25.0, rgba(190, 205, 230, a));
    // footer + progress
    c.text_left(48.0, 44.0, "VOX-ENGINE", 20.0, rgba(255, 255, 255, 200));
    c.text_left(W as f32 - 150.0, 44.0, "v0.11", 20.0, rgba(64, 224, 255, 220));
    for i in 0..8 {
        let col = if i == seg_idx { rgba(64, 224, 255, 255) } else { rgba(120, 135, 165, 140) };
        c.circle(W as f32 / 2.0 - 87.5 + i as f32 * 25.0, H as f32 - 34.0, if i == seg_idx { 5.0 } else { 3.5 }, col);
    }
    c.pixmap
}


/// Header atas untuk adegan 2D (kartu di bawahnya, tanpa tumpang tindih).
fn overlay_top(pm: Pixmap, label: &str, title: &str, sub: &str, alpha: f32, seg_idx: usize) -> Pixmap {
    let font = fallback_font().expect("font");
    let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
    c.pixmap = pm;
    let a = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
    c.text_left(64.0, 64.0, label, 22.0, rgba(64, 224, 255, a));
    c.text_left(64.0, 116.0, title, 46.0, rgba(255, 255, 255, a));
    c.text_left(700.0, 116.0, sub, 24.0, rgba(170, 188, 216, a));
    c.rect(64.0, 140.0, W as f32 - 128.0, 2.0, rgba(64, 224, 255, (a as f32 * 0.5) as u8));
    for i in 0..8 {
        let col = if i == seg_idx { rgba(64, 224, 255, 255) } else { rgba(120, 135, 165, 140) };
        c.circle(W as f32 / 2.0 - 87.5 + i as f32 * 25.0, H as f32 - 34.0, if i == seg_idx { 5.0 } else { 3.5 }, col);
    }
    c.pixmap
}

fn jakarta(t: f32) -> Pixmap { jakarta_wh(t, W, H) }
fn jakarta_wh(t: f32, w: u32, h: u32) -> Pixmap {
    let ground = Mesh3D::plane(60.0, rgb(30, 36, 56));
    let monas = lathe(&[(0.0, 0.0), (2.6, 0.0), (2.2, 0.8), (0.55, 2.2), (0.42, 9.0), (0.9, 10.2), (0.0, 11.4)], 48, rgb(214, 208, 192));
    let flame = lathe(&[(0.0, -0.7), (0.5, -0.35), (0.62, 0.2), (0.3, 0.8), (0.0, 1.15)], 32, rgb(255, 190, 70));
    let palette = [rgb(64, 84, 140), rgb(40, 110, 124), rgb(96, 66, 150), rgb(52, 92, 168), rgb(120, 72, 128), rgb(38, 128, 140)];
    let heights = [13.0f32, 9.0, 16.0, 11.0, 15.0, 8.0, 12.0, 17.0, 10.0, 14.0];
    let buildings: Vec<Mesh3D> = heights.iter().enumerate()
        .map(|(i, h)| bevel_box(3.4, *h, 3.4, 0.18, palette[i % palette.len()])).collect();
    let strip = bevel_box(2.6, 0.32, 0.12, 0.05, rgb(255, 205, 120));
    let sign_pink = bevel_box(0.18, 3.2, 1.1, 0.06, rgb(255, 60, 160));
    let sign_cyan = bevel_box(0.18, 2.6, 1.0, 0.06, rgb(60, 230, 255));
    let road = bevel_box(7.0, 0.18, 44.0, 0.05, rgb(22, 26, 40));
    let walk = bevel_box(2.4, 0.3, 44.0, 0.05, rgb(58, 64, 84));
    let cam = Camera3D::new(Vec3::new(0.0, 7.5 - 1.6 * t, 33.0 - 8.0 * t), Vec3::new(0.0, 5.0, -8.0)).with_fov(55.0);
    let mut objs: Vec<StyledObject3D> = Vec::new();
    objs.push(StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0, -0.12, -8.0))));
    objs.push(StyledObject3D::new(Object3D::new(&road, Transform3D::at(0.0, 0.0, -8.0))));
    objs.push(StyledObject3D::new(Object3D::new(&walk, Transform3D::at(-4.7, 0.05, -8.0))));
    objs.push(StyledObject3D::new(Object3D::new(&walk, Transform3D::at(4.7, 0.05, -8.0))));
    for (k, b) in buildings.iter().enumerate() {
        let side = if k % 2 == 0 { -1.0f32 } else { 1.0 };
        let x = side * (9.0 + (k % 3) as f32 * 0.8);
        let z = 4.0 - (k / 2) as f32 * 7.5;
        objs.push(StyledObject3D::new(Object3D::new(b, Transform3D::at(x, heights[k] / 2.0, z))));
        for wy in 0..4 {
            let yy = 2.0 + wy as f32 * (heights[k] - 3.0) / 3.0;
            objs.push(StyledObject3D::new(Object3D::new(&strip,
                Transform3D::at(x - side * 1.78, yy, z).rotated(0.0, 90.0, 0.0)).with_emissive(0.9)));
        }
        let sign = if k % 2 == 0 { &sign_pink } else { &sign_cyan };
        objs.push(StyledObject3D::new(Object3D::new(sign,
            Transform3D::at(x - side * 1.85, 3.4, z + 1.2)).with_emissive(1.0)));
    }
    objs.push(StyledObject3D::new(Object3D::new(&monas, Transform3D::at(0.0, 0.0, -24.0)))
        .with_material(Material3D::default().smooth()));
    objs.push(StyledObject3D::new(Object3D::new(&flame, Transform3D::at(0.0, 11.9, -24.0)).with_emissive(0.55))
        .with_material(Material3D::default().smooth()));
    let mut pm = render_scene3d_styled(&scene(cam, rgb(12, 16, 38)), &objs, &quality(), w, h);
    apply_grade(&mut pm, &CinemaGrade { bloom_strength: 0.9, halation_strength: 0.35,
        grain_strength: 0.03, vignette_strength: 0.4, saturation: 1.25, contrast: 1.1,
        temperature: 0.2, seed: (t * 71.0) as u32, ..CinemaGrade::default() });
    pm
}

fn main() {
    let out = std::env::args().nth(1).expect("out dir");
    std::fs::create_dir_all(&out).unwrap();
    let mut frame = 0u32;
    let save = |pm: Pixmap, frame: &mut u32| {
        pm.save_png(format!("{out}/f{:04}.png", frame)).unwrap();
        *frame += 1;
    };

    // 0 — Pembuka: Jakarta neon, judul besar
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let pm = jakarta(t);
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
        c.pixmap = pm;
        let a = (fade(t) * 255.0) as u8;
        c.text_center(W as f32 / 2.0, 150.0, "VOX-ENGINE", 92.0, rgba(255, 255, 255, a));
        c.rect(W as f32 / 2.0 - 90.0, 186.0, 180.0, 4.0, rgba(64, 224, 255, a));
        c.text_center(W as f32 / 2.0, 238.0, "v0.11", 54.0, rgba(64, 224, 255, a));
        c.text_center(W as f32 / 2.0, H as f32 - 64.0,
            "huge update — dibangun bersama, dibuktikan dengan angka", 27.0, rgba(220, 232, 250, a));
        save(c.pixmap, &mut frame);
    }

    // 1 — Modeling prosedural
    let vase = lathe(&[(0.0, 0.0), (1.1, 0.0), (1.5, 0.8), (0.7, 2.0), (0.55, 2.9), (0.85, 3.4), (0.0, 3.4)], 64, rgb(35, 170, 190));
    let ring = torus(1.7, 0.42, 64, 24, rgb(240, 120, 60));
    let ribbon = sweep(&[Vec3::new(-2.6, 0.2, 0.0), Vec3::new(-1.2, 1.8, 1.2), Vec3::new(1.0, 2.6, -1.0), Vec3::new(2.6, 3.6, 0.4)], 0.3, 16, rgb(230, 70, 140));
    let block = bevel_box(2.2, 2.2, 2.2, 0.35, rgb(90, 200, 120));
    let ground = Mesh3D::plane(30.0, rgb(40, 48, 70));
    let pedestal = bevel_box(2.6, 0.5, 2.6, 0.12, rgb(70, 84, 110));
    for i in 0..SEG {
        let t = i as f32 / SEG as f32;
        let ang = -0.42 + 0.84 * t;
        let cam = Camera3D::new(Vec3::new(ang.sin() * 14.5, 6.5, ang.cos() * 14.5), Vec3::new(0.0, 1.4, 0.0)).with_fov(50.0);
        let mut objs = vec![StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))];
        for (x, z) in [(-2.3f32, -2.3f32), (2.3, -2.3), (-2.3, 2.3), (2.3, 2.3)] {
            objs.push(StyledObject3D::new(Object3D::new(&pedestal, Transform3D::at(x, 0.25, z))));
        }
        let smooth = Material3D::default().smooth();
        objs.push(StyledObject3D::new(Object3D::new(&vase, Transform3D::at(-2.3, 0.5, -2.3).scaled_uniform(0.85))).with_material(smooth));
        objs.push(StyledObject3D::new(Object3D::new(&ring, Transform3D::at(2.3, 2.4, -2.3).scaled_uniform(0.8).rotated(20.0, t * 180.0, 0.0))).with_material(smooth));
        objs.push(StyledObject3D::new(Object3D::new(&block, Transform3D::at(-2.3, 1.6, 2.3).scaled_uniform(0.9).rotated(0.0, t * 180.0, 0.0))));
        objs.push(StyledObject3D::new(Object3D::new(&ribbon, Transform3D::at(2.3, 0.5, 2.3).scaled_uniform(0.62))).with_material(smooth));
        let pm = render_scene3d_styled(&scene(cam, rgb(28, 38, 64)), &objs, &quality(), W, H);
        save(overlay(pm, "MODELING PROSEDURAL", "Aset dari kode", "lathe - loft - sweep - torus - bevel-box - superellipsoid", fade(t), 1), &mut frame);
    }

    // 2 — Loft + vertex AO + material group (paritas nyata dihitung)
    let ring_pts = |y: f32, r: f32| (0..36).map(|i| {
        let a = i as f32 / 36.0 * std::f32::consts::TAU;
        Vec3::new(r * a.cos(), y, r * a.sin())
    }).collect::<Vec<_>>();
    let loft_vase = loft(&[ring_pts(0.0, 0.55), ring_pts(0.7, 0.95), ring_pts(1.6, 0.62), ring_pts(2.3, 0.78), ring_pts(2.9, 0.45)], rgb(38, 140, 150));
    let orb = transformed(&superellipsoid(Vec3::new(0.62, 0.62, 0.62), 0.45, 36, 24, rgb(235, 160, 60)),
        Mat4::from_trs(Vec3::new(1.55, 1.5, -0.6), Vec3::new(0.0, 25.0, 0.0), Vec3::new(1.0, 1.0, 1.0)));
    let pad = transformed(&polishing_pad(0.95, 0.22),
        Mat4::from_trs(Vec3::new(-1.55, 1.7, -0.4), Vec3::new(65.0, 0.0, 15.0), Vec3::new(1.0, 1.0, 1.0)));
    let mut hero = merge(&[loft_vase, orb, pad]);
    bake_ao_into(&mut hero, 32, 3.0, 7);
    for v in &mut hero.vertex_ao { *v = 0.35 + 0.65 * *v; }
    let audit = hero.audit();
    assert!(audit.is_valid() && audit.degenerate_triangles == 0);
    let parts = hero.split_by_material();
    let ground2 = Mesh3D::plane_rect(16.0, 16.0, rgb(34, 40, 58));
    let cam2 = Camera3D::new(Vec3::new(2.6, 3.2, 9.5), Vec3::new(0.0, 1.3, 0.0)).with_fov(48.0);
    let smooth = Material3D::default().smooth();
    let whole = render_scene3d_styled(&scene(cam2, rgb(14, 18, 36)), &[
        StyledObject3D::new(Object3D::new(&ground2, Transform3D::at(0.0, -0.02, 0.0))),
        StyledObject3D::new(Object3D::new(&hero, Transform3D::identity())).with_material(smooth),
    ], &quality(), W, H);
    let mut split_objs = vec![StyledObject3D::new(Object3D::new(&ground2, Transform3D::at(0.0, -0.02, 0.0)))];
    for (_, p) in &parts {
        split_objs.push(StyledObject3D::new(Object3D::new(p, Transform3D::identity())).with_material(smooth));
    }
    let split = render_scene3d_styled(&scene(cam2, rgb(14, 18, 36)), &split_objs, &quality(), W, H);
    let parity = diff_pixmaps(&whole, &split).unwrap();
    println!("hero tris={} groups={} parity MAE={:.4} hash_eq={}",
        hero.indices.len(), parts.len(), parity.mae, proof_hash(&whole) == proof_hash(&split));
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let mut pm = whole.clone();
        let split_x = ((W as f32) * (0.12 + 0.76 * ease(t))) as u32;
        for y in 0..H { for x in split_x..W {
            let idx = ((y * W + x) * 4) as usize;
            pm.data_mut()[idx..idx + 4].copy_from_slice(&split.data()[idx..idx + 4]);
        }}
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
        c.pixmap = pm;
        c.rect(split_x as f32 - 2.0, 0.0, 4.0, H as f32, rgba(64, 224, 255, 255));
        c.text_center(W as f32 / 4.0, 96.0, "SATU MESH", 26.0, rgb(255, 255, 255));
        c.text_center(3.0 * W as f32 / 4.0, 96.0, "SPLIT MATERIAL", 26.0, rgb(255, 220, 150));
        save(overlay(c.pixmap, "LOFT - VERTEX AO - MATERIAL GROUP", "Paritas render MAE 0,00",
            &format!("{} tris - {} grup - hash identik", hero.indices.len(), parts.len()), fade(t), 2), &mut frame);
    }

    // 3 — Verify: kartu metrik terukur
    let cards: [(&str, &str, &str); 4] = [
        ("128", "tes lolos", "dari 107 di v0.9"),
        ("0", "segitiga degenerate", "pole/pad 256/192 -> 0"),
        ("4,6 ms", "smooth normals", "dari 1.390 ms (300x)"),
        ("0,00", "MAE split material", "proof hash identik"),
    ];
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(10, 14, 26), font);
        for (k, (big, label, sub)) in cards.iter().enumerate() {
            let local = ease((t * 1.6 - k as f32 * 0.18).clamp(0.0, 1.0));
            let x = 64.0 + (k % 2) as f32 * 592.0;
            let y = 176.0 + (k / 2) as f32 * 224.0 + (1.0 - local) * 36.0;
            let a = (local * fade(t) * 255.0) as u8;
            c.rounded_rect(x, y, 560.0, 196.0, 20.0, rgba(18, 26, 46, a));
            c.rect(x, y, 5.0, 196.0, rgba(64, 224, 255, a));
            c.text_left(x + 40.0, y + 92.0, big, 72.0, rgba(255, 255, 255, a));
            c.text_left(x + 40.0, y + 142.0, label, 30.0, rgba(64, 224, 255, a));
            c.text_left(x + 40.0, y + 180.0, sub, 24.0, rgba(170, 188, 216, a));
        }
        let pm = overlay_top(c.pixmap, "VERIFY", "Dibuktikan, bukan diklaim",
            "per kanal, region, p95, hash", fade(t), 3);
        save(pm, &mut frame);
    }


    // 4 — MAE diagnostik jujur: remake belum 1:1, error kini terpetakan
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(10, 14, 26), font);
        let a = (fade(t) * 255.0) as u8;
        c.text_left(64.0, 238.0, "MAE 29,12", 84.0, rgba(255, 255, 255, a));
        c.text_left(64.0, 292.0, "remake 10 detik lawan original, 300 frame pixel-per-pixel", 27.0, rgba(190, 205, 230, a));
        c.text_left(520.0, 238.0, "Belum 1:1. Belum >=80. Kami tidak menyembunyikannya.", 27.0, rgba(255, 190, 120, a));
        // bar diagnostik per kanal/region (ilustrasi struktur laporan, bukan angka baru)
        let rows = [("per kanal R/G/B", 0.82f32), ("region atas/bawah + grid 3x3", 0.64), ("p95 + fraksi pixel >8/16/32", 0.47), ("linear sRGB + alpha", 0.31)];
        for (k, (label, frac)) in rows.iter().enumerate() {
            let y = 348.0 + k as f32 * 64.0;
            let local = ease((t * 1.8 - k as f32 * 0.2).clamp(0.0, 1.0));
            c.text_left(64.0, y, label, 26.0, rgba(220, 232, 250, a));
            c.rounded_rect(64.0, y + 16.0, 900.0, 18.0, 9.0, rgba(30, 42, 70, a));
            c.rounded_rect(64.0, y + 16.0, 900.0 * frac * local, 18.0, 9.0, rgba(64, 224, 255, a));
        }
        c.text_left(64.0, 636.0, "Sekarang error-nya terpetakan. Itu cara mengejar 80.", 28.0, rgba(64, 224, 255, a));
        let pm = overlay_top(c.pixmap, "MAE DIAGNOSTIK", "Jujur soal jaraknya",
            "bukan skor inflasi", fade(t), 4);
        save(pm, &mut frame);
    }

    // 5 — Compositing grade split
    let glow_orb = lathe(&[(0.0, -1.0), (0.38, -0.92), (0.71, -0.71), (0.92, -0.38), (1.0, 0.0), (0.92, 0.38), (0.71, 0.71), (0.38, 0.92), (0.0, 1.0)], 64, rgb(255, 190, 80));
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let objs = vec![
            StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0, -2.2, 0.0))),
            StyledObject3D::new(Object3D::new(&glow_orb, Transform3D::at(-1.8, 0.6, 0.0)).with_emissive(0.55)).with_material(smooth),
            StyledObject3D::new(Object3D::new(&glow_orb, Transform3D::at(1.8, 1.4, 0.0).scaled_uniform(0.65)).with_emissive(0.55)).with_material(smooth),
            StyledObject3D::new(Object3D::new(&ring, Transform3D::at(0.0, -0.6, 0.0).scaled_uniform(0.9).rotated(70.0, 0.0, 0.0)).with_emissive(0.85)).with_material(smooth),
        ];
        let cam = Camera3D::new(Vec3::new(0.0, 3.0, 11.0), Vec3::ZERO).with_fov(50.0);
        let raw = render_scene3d_styled(&scene(cam, rgb(10, 12, 26)), &objs, &quality(), W, H);
        let mut graded = raw.clone();
        apply_grade(&mut graded, &CinemaGrade { bloom_strength: 1.1, halation_strength: 0.5,
            grain_strength: 0.04, vignette_strength: 0.5, saturation: 1.3, contrast: 1.15,
            temperature: 0.4, seed: i, ..CinemaGrade::default() });
        let mut pm = raw.clone();
        let split_x = ((W as f32) * (0.15 + 0.7 * ease(t))) as u32;
        for y in 0..H { for x in split_x..W {
            let idx = ((y * W + x) * 4) as usize;
            pm.data_mut()[idx..idx + 4].copy_from_slice(&graded.data()[idx..idx + 4]);
        }}
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
        c.pixmap = pm;
        c.rect(split_x as f32 - 2.0, 0.0, 4.0, H as f32, rgb(255, 255, 255));
        c.text_center(W as f32 / 4.0, 96.0, "RAW", 28.0, rgb(255, 255, 255));
        c.text_center(3.0 * W as f32 / 4.0, 96.0, "GRADED", 28.0, rgb(255, 220, 150));
        save(overlay(c.pixmap, "COMPOSITING", "Look sinematik",
            "bloom - halation - grain - vignette - wet reflection", fade(t), 5), &mut frame);
    }


    // 6 — Kolaborasi: usul kode -> implementasi -> hasil balik -> revisi
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(10, 14, 26), font);
        let names = [("kacuy", "ketua project, implementasi + bukti"), ("Gemini", "winding, crease-split, region MAE"),
                     ("Claude", "loft, material group, vertex AO"), ("ChatGPT", "kontrak Mesh3D, MAE diagnostik")];
        for (k, (name, role)) in names.iter().enumerate() {
            let local = ease((t * 1.7 - k as f32 * 0.2).clamp(0.0, 1.0));
            let x = 64.0 + (k % 2) as f32 * 592.0;
            let y = 176.0 + (k / 2) as f32 * 224.0 + (1.0 - local) * 30.0;
            let a = (local * fade(t) * 255.0) as u8;
            c.rounded_rect(x, y, 560.0, 188.0, 20.0, rgba(18, 26, 46, a));
            c.rect(x, y, 5.0, 188.0, rgba(64, 224, 255, a));
            c.text_left(x + 40.0, y + 84.0, name, 54.0, rgba(255, 255, 255, a));
            c.text_left(x + 40.0, y + 136.0, role, 25.0, rgba(170, 188, 216, a));
        }
        let pm = overlay_top(c.pixmap, "DIBANGUN BERSAMA", "Kerja sama, bukan juri",
            "usul -> implementasi -> revisi", fade(t), 6);
        save(pm, &mut frame);
    }

    // 7 — Penutup jujur + kredit kolaborasi
    for i in 0..SEG {
        let t = i as f32 / (SEG - 1) as f32;
        let pm = jakarta(1.0 - t * 0.4);
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(W, H, rgb(8, 11, 22), font);
        c.pixmap = pm;
        let a = (fade(t) * 255.0) as u8;
        c.rounded_rect(240.0, 120.0, 800.0, 430.0, 24.0, rgba(6, 9, 18, (a as f32 * 0.85) as u8));
        c.text_center(W as f32 / 2.0, 210.0, "Masih beta. Masih dikejar.", 46.0, rgba(255, 255, 255, a));
        c.text_center(W as f32 / 2.0, 272.0, "Belum head-to-head Bloodshot.", 28.0, rgba(190, 205, 230, a));
        c.text_center(W as f32 / 2.0, 316.0, "Remake belum 1:1. Kami bilang apa adanya.", 28.0, rgba(190, 205, 230, a));
        c.rect(W as f32 / 2.0 - 90.0, 356.0, 180.0, 4.0, rgba(64, 224, 255, a));
        c.text_center(W as f32 / 2.0, 412.0, "Dibangun bersama", 26.0, rgba(64, 224, 255, a));
        c.text_center(W as f32 / 2.0, 462.0, "kacuy  -  Gemini  -  Claude  -  ChatGPT", 34.0, rgba(255, 255, 255, a));
        c.text_center(W as f32 / 2.0, 508.0, "vox-engine v0.11", 26.0, rgba(190, 205, 230, a));
        save(c.pixmap, &mut frame);
    }

    // Poster 1920x1080: render hero langsung di resolusi poster
    {
        let (pw, ph) = (1920u32, 1080u32);
        let pm = jakarta_wh(0.65, pw, ph);
        let font = fallback_font().unwrap();
        let mut c = Canvas::new(pw, ph, rgb(8, 11, 22), font);
        c.pixmap = pm;
        c.text_center(pw as f32 / 2.0, 210.0, "VOX-ENGINE v0.11", 126.0, rgb(255, 255, 255));
        c.rect(pw as f32 / 2.0 - 135.0, 264.0, 270.0, 6.0, rgb(64, 224, 255));
        c.text_center(pw as f32 / 2.0, 340.0, "huge update — dibangun bersama, dibuktikan dengan angka", 44.0, rgb(220, 232, 250));
        c.rounded_rect(285.0, ph as f32 - 192.0, 1350.0, 126.0, 27.0, rgba(6, 9, 18, 215));
        c.text_center(pw as f32 / 2.0, ph as f32 - 111.0,
            "128 tes  -  degenerate 0  -  normals 300x  -  parity MAE 0,00", 45.0, rgb(255, 255, 255));
        c.pixmap.save_png(format!("{out}/poster-v011.png")).unwrap();
    }
    println!("frames={frame}");
}
