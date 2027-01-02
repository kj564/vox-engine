//! Bukti head-to-head v0.10: scene piramida + bantalan poles dibangun
//! dengan modeling baru (loft/lathe/sweep/bevel/displace), dirender
//! raster lama vs path tracer baru, konvergensi diukur verify::diff.
//! Jalankan: cargo run --release --example bloodshot_headtohead
use std::time::Instant;
use vox_engine::comp::{apply_grade, CinemaGrade};
use vox_engine::modeling::*;
use vox_engine::pathtrace::{PtMaterial, PtScene};
use vox_engine::scene3d::*;
use vox_engine::verify::{diff_pixmaps, proof_hash};
use vox_engine::{rgb, tiny_skia::Color};

fn pyramid(base: f32, height: f32, color: Color) -> Mesh3D {
    // Loft cincin persegi menyusut: muka piramida mulus hasil poles.
    let ring = |half: f32, y: f32| vec![
        Vec3::new(-half, y, -half), Vec3::new(half, y, -half),
        Vec3::new(half, y, half), Vec3::new(-half, y, half),
    ];
    let mut rings = Vec::new();
    for i in 0..=8 {
        let t = i as f32 / 8.0;
        rings.push(ring(base / 2.0 * (1.0 - t).max(0.001), height * t));
    }
    loft(&rings, color)
}

fn main() {
    let out_dir = std::env::args().nth(1)
        .unwrap_or_else(|| "../kamja/remake-jakarta/bloodshot-audit/proof".into());
    std::fs::create_dir_all(&out_dir).unwrap();
    let sand_c = rgb(222, 190, 140);
    let pyr_c = rgb(238, 232, 218);
    let pad_c = rgb(180, 205, 225);

    // Aset modeling baru.
    let pyr = displace(&pyramid(22.0, 14.0, pyr_c), 0.05, 0.8, 11);
    // Bantalan poles: profil lathe (fringe, ring biru, inti gelap).
    let pad = lathe(&[
        (0.0, -0.55), (1.5, -0.55), (2.6, -0.35), (3.1, 0.0),
        (2.6, 0.35), (1.5, 0.55), (0.0, 0.55),
    ], 64, pad_c);
    let pad_core = lathe(&[(0.0, 0.56), (1.1, 0.56), (1.3, 0.75), (0.0, 0.85)], 48, rgb(70, 80, 95));
    // Tangga semprot: sweep melengkung + truk bevel-box.
    let ladder = sweep(&[
        Vec3::new(-9.0, 0.8, 6.0), Vec3::new(-7.5, 3.5, 5.0),
        Vec3::new(-5.5, 6.5, 4.0), Vec3::new(-4.2, 8.6, 3.2),
    ], 0.22, 12, rgb(240, 240, 245));
    let truck = bevel_box(4.5, 1.8, 2.0, 0.25, rgb(200, 60, 50));
    let sand = displace(&subdivide(&Mesh3D::plane(90.0, sand_c), 4), 0.18, 0.35, 5);

    let cam = Camera3D::new(Vec3::new(20.0, 10.0, 38.0), Vec3::new(-1.0, 5.0, 0.0)).with_fov(50.0);
    let (w, h) = (270u32, 480u32);

    // --- Raster lama ---
    let t0 = Instant::now();
    let mut scene = Scene3D::new(cam);
    scene.background = Some(rgb(150, 190, 235));
    scene.light.direction = Vec3::new(0.5, 0.8, 0.6);
    scene.light.ambient = 0.4;
    let pad_t = Transform3D::at(2.5, 7.0, 9.5).rotated(52.0, 0.0, 0.0);
    let objs = vec![
        StyledObject3D::new(Object3D::new(&sand, Transform3D::identity()))
            .with_material(Material3D::textured(Texture3D::Noise, 0.6)),
        StyledObject3D::new(Object3D::new(&pyr, Transform3D::identity()))
            .with_pbr(Pbr3D::dielectric(0.55)),
        StyledObject3D::new(Object3D::new(&pad, pad_t)).with_material(Material3D::default().smooth()),
        StyledObject3D::new(Object3D::new(&pad_core, pad_t)).with_material(Material3D::default().smooth()),
        StyledObject3D::new(Object3D::new(&ladder, Transform3D::identity())),
        StyledObject3D::new(Object3D::new(&truck, Transform3D::at(-9.0, 0.9, 6.0))),
    ];
    let raster = render_scene3d_styled(&scene, &objs, &Quality3D::final_quality(), w, h);
    let raster_ms = t0.elapsed().as_secs_f64() * 1000.0;
    raster.save_png(format!("{out_dir}/raster.png")).unwrap();

    // --- Path tracer baru, konvergensi lawan referensi spp tinggi ---
    let build_pt = || {
        let mut s = PtScene::new();
        s.add_mesh(&sand, PtMaterial::diffuse(sand_c), Mat4::identity());
        s.add_mesh(&pyr, PtMaterial { roughness: 0.5, ..PtMaterial::diffuse(pyr_c) }, Mat4::identity());
        let pad_m = pad_t.matrix();
        s.add_mesh(&pad, PtMaterial { roughness: 0.85, ..PtMaterial::diffuse(pad_c) }, pad_m);
        s.add_mesh(&pad_core, PtMaterial::metal(rgb(120, 130, 145), 0.35), pad_m);
        s.add_mesh(&ladder, PtMaterial::metal(rgb(220, 225, 230), 0.3), Mat4::identity());
        s.add_mesh(&truck, PtMaterial { roughness: 0.4, ..PtMaterial::diffuse(rgb(200, 60, 50)) },
            Mat4::translation(Vec3::new(-9.0, 0.9, 6.0)));
        s
    };
    let tris = build_pt().triangle_count();
    let t0 = Instant::now();
    let reference = build_pt().render(&cam, w, h, 128, 5, 0.45);
    let ref_s = t0.elapsed().as_secs_f64();
    reference.save_png(format!("{out_dir}/pathtrace-128spp.png")).unwrap();
    println!("tris={tris} raster={raster_ms:.0}ms pt128={ref_s:.2}s proof={:016x}", proof_hash(&reference));
    for spp in [4u32, 16, 64] {
        let t0 = Instant::now();
        let img = build_pt().render(&cam, w, h, spp, 5, 0.45);
        let secs = t0.elapsed().as_secs_f64();
        let d = diff_pixmaps(&img, &reference).unwrap();
        img.save_png(format!("{out_dir}/pathtrace-{spp}spp.png")).unwrap();
        println!("pt spp={spp} {secs:.2}s MAE={:.2} PSNR={:.2}dB near32={:.3} SSIM={:.3}",
            d.mae, d.psnr_db, d.near32_frac, d.ssim_luma);
    }
    let d = diff_pixmaps(&raster, &reference).unwrap();
    println!("raster-vs-pt128 MAE={:.2} PSNR={:.2}dB near32={:.3} SSIM={:.3}",
        d.mae, d.psnr_db, d.near32_frac, d.ssim_luma);
    let mut graded = reference.clone();
    apply_grade(&mut graded, &CinemaGrade::default());
    graded.save_png(format!("{out_dir}/pathtrace-graded.png")).unwrap();
    // AO baked bukti angka.
    let ao = bake_vertex_ao(&merge(&[pad.clone(), pad_core.clone()]), 24, 6.0, 7);
    let (min, mean) = (ao.iter().cloned().fold(1.0f32, f32::min),
                       ao.iter().sum::<f32>() / ao.len() as f32);
    println!("pad vertex AO min={min:.3} mean={mean:.3} verts={}", ao.len());
}
