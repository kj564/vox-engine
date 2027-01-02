//! Bukti M1-M2 roadmap Gemini: hero Jakarta neon dengan
//! environment IBL gradient + refleksi jalan basah (M1), lalu
//! compositing split wipe RAW|GRADED terukur MAE>=4 (M2).
//! Jalankan: cargo run --release --example hero_m1_m2 -- <out_dir>
use vox_engine::comp::{apply_grade, split_wipe, wet_reflection, CinemaGrade};
use vox_engine::modeling::bevel_box;
use vox_engine::scene3d::*;
use vox_engine::verify::diff_pixmaps;
use vox_engine::rgb;

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "/tmp/hero-m1-m2".into());
    std::fs::create_dir_all(&out).unwrap();
    let (w, h) = (540u32, 960u32);
    let cam = Camera3D::new(Vec3::new(0.0, 5.5, 30.0), Vec3::new(0.0, 6.0, 0.0)).with_fov(52.0);
    let mut scene = Scene3D::new(cam);
    scene.background = Some(rgb(14, 18, 42));
    scene.light.direction = Vec3::new(0.4, 0.7, 0.6);
    scene.light.ambient = 0.55;
    scene.fog = Some(Fog3D { color: rgb(30, 34, 66), start: 34.0, end: 80.0 });

    // Gedung dua sisi + strip neon emissive, Monas tengah, jalan.
    let mut meshes: Vec<(Mesh3D, Transform3D, f32, Option<Pbr3D>)> = Vec::new();
    let road = Mesh3D::plane(70.0, rgb(18, 20, 30));
    meshes.push((road, Transform3D::identity(), 0.0, Some(Pbr3D::dielectric(0.22))));
    for side in [-1.0f32, 1.0] {
        for i in 0..5 {
            let z = -6.0 - i as f32 * 7.0;
            let bh = 9.0 + (i % 3) as f32 * 3.5;
            let body = bevel_box(6.0, bh, 5.0, 0.15, rgb(38, 44, 66));
            meshes.push((body, Transform3D::at(side * 10.5, bh / 2.0, z), 0.0, Some(Pbr3D::dielectric(0.6))));
            let neon_c = if (i + (side > 0.0) as usize) % 2 == 0 { rgb(255, 60, 190) } else { rgb(40, 220, 255) };
            let strip = bevel_box(0.28, bh * 0.92, 0.28, 0.05, neon_c);
            meshes.push((strip, Transform3D::at(side * 7.4, bh / 2.0, z + 2.4), 1.0, None));
            for wy in 0..4 {
                let win = bevel_box(1.1, 0.8, 0.15, 0.03, rgb(255, 205, 120));
                meshes.push((win, Transform3D::at(side * 7.45, 2.2 + wy as f32 * 2.4, z - 1.2), 0.85, None));
            }
        }
    }
    // Monas: tiang + cawan + api emissive.
    let shaft = bevel_box(1.6, 13.0, 1.6, 0.2, rgb(210, 205, 190));
    meshes.push((shaft, Transform3D::at(0.0, 6.5, -26.0), 0.0, Some(Pbr3D::dielectric(0.45))));
    let flame = bevel_box(1.5, 2.0, 1.5, 0.65, rgb(255, 190, 70));
    meshes.push((flame, Transform3D::at(0.0, 14.0, -26.0).rotated(0.0, 45.0, 0.0), 0.9, None));

    let objs: Vec<StyledObject3D> = meshes.iter().map(|(m, t, e, pbr)| {
        let mut o = StyledObject3D::new(Object3D::new(m, *t).with_emissive(*e))
            .with_material(Material3D::default().smooth());
        if let Some(p) = pbr { o = o.with_pbr(*p); }
        o
    }).collect();

    let quality = Quality3D::final_quality()
        .with_environment(Environment3D::jakarta_neon());
    let raw = render_scene3d_styled(&scene, &objs, &quality, w, h);
    raw.save_png(format!("{out}/hero-raw.png")).unwrap();
    // M1: jalan basah memantulkan neon (horizon kira-kira 62%).
    let wet = wet_reflection(&raw, 0.62, 0.48);
    wet.save_png(format!("{out}/hero-wet.png")).unwrap();
    let d_wet = diff_pixmaps(&raw, &wet).unwrap();
    println!("M1 wet MAE(raw,wet)={:.2} near32={:.3}", d_wet.mae, d_wet.near32_frac);
    // M2: grade sinematik di hero yang sama, split wipe, MAE>=4.
    let mut graded = wet.clone();
    apply_grade(&mut graded, &CinemaGrade {
        bloom_threshold: 0.68, bloom_strength: 0.45, halation_strength: 0.25,
        grain_strength: 0.025, vignette_strength: 0.30, saturation: 1.20,
        contrast: 1.08, temperature: 0.25, seed: 7,
    });
    graded.save_png(format!("{out}/hero-graded.png")).unwrap();
    let d = diff_pixmaps(&wet, &graded).unwrap();
    println!("M2 grade MAE(raw,graded)={:.2} PSNR={:.2} SSIM={:.3} gate4={}",
        d.mae, d.psnr_db, d.ssim_luma, d.mae >= 4.0);
    let wipe = split_wipe(&wet, &graded, 0.5).unwrap();
    wipe.save_png(format!("{out}/hero-split-raw-graded.png")).unwrap();
    assert!(d.mae >= 4.0, "M2 gagal: MAE {} < 4", d.mae);
}
