//! Showcase backend GPU penuh v0.8: adegan action yang sama dirender
//! CPU dan GPU, dibandingkan piksel (mean abs diff + PSNR), pass
//! clay/wire GPU, dan benchmark ms/frame keduanya.
//!
//! Jalankan: cargo run --release --features gpu --example gpu_showcase
//! Di Google Colab GPU: lihat docs/COLAB_GPU.md / notebook-nya.
//! Adapter software (llvmpipe/lavapipe) dilabeli apa adanya: bukti
//! pipeline jalan, bukan bukti kecepatan GPU asli.

use std::time::Instant;
use vox_engine::gpu::{gpu_feature_coverage, GpuRenderer};
use vox_engine::rig::*;
use vox_engine::scene3d::*;
use vox_engine::tiny_skia::Pixmap;
use vox_engine::vfx;
use vox_engine::*;

struct M {
    ground: Mesh3D,
    building: Mesh3D,
    pillar: Mesh3D,
    lintel: Mesh3D,
    portal: Mesh3D,
    torso: Mesh3D,
    head: Mesh3D,
    limb: Mesh3D,
    m_torso: Mesh3D,
    horn: Mesh3D,
    orb: Mesh3D,
    quad: Mesh3D,
    tex: TextureImage,
}

fn meshes() -> M {
    let w = [rgb(255, 255, 255); 6];
    // Tekstur gambar prosedural-dibuat-sekali (papan batu) untuk
    // membuktikan jalur tekstur gambar + mip di GPU.
    let mut pm = Pixmap::new(128, 128).unwrap();
    for y in 0..128u32 {
        for x in 0..128u32 {
            let cell = ((x / 32) + (y / 32)) % 2;
            let edge = x % 32 < 3 || y % 32 < 3;
            let v = if edge { 70 } else if cell == 0 { 168 } else { 128 };
            let o = ((y * 128 + x) * 4) as usize;
            pm.data_mut()[o..o + 4].copy_from_slice(&[v, v - 8, v - 24, 255]);
        }
    }
    M {
        ground: Mesh3D::plane_rect(60.0, 60.0, rgb(255, 255, 255)),
        building: Mesh3D::cuboid(4.0, 1.0, 4.0, w),
        pillar: Mesh3D::cuboid(1.1, 7.5, 1.1, w),
        lintel: Mesh3D::cuboid(9.5, 1.2, 1.3, w),
        portal: Mesh3D::quad(6.4, 6.6, rgb(255, 255, 255)),
        torso: Mesh3D::cuboid(1.16, 1.16, 0.6, w),
        head: Mesh3D::cube_solid(0.8, rgb(255, 255, 255)),
        limb: Mesh3D::cuboid(0.42, 0.56, 0.42, w),
        m_torso: Mesh3D::cuboid(2.3, 2.0, 1.3, w),
        horn: Mesh3D::cone(0.28, 1.1, 8, rgb(255, 255, 255)),
        orb: Mesh3D::sphere(0.42, 20, 14, rgb(255, 255, 255)),
        quad: Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255)),
        tex: TextureImage::new(pm),
    }
}

fn hero<'a>(m: &'a M, top: vox_engine::tiny_skia::Color) -> Vec<RigPart<'a>> {
    use joint::*;
    let skin = rgb(245, 196, 150);
    let pants = rgb(36, 44, 84);
    let seg = |j: usize, tint| {
        RigPart::new(j, &m.limb)
            .with_local(Transform3D::at(0.0, -0.28, 0.0))
            .with_tint(tint)
    };
    vec![
        RigPart::new(TORSO, &m.torso).with_tint(top),
        RigPart::new(KEPALA, &m.head)
            .with_local(Transform3D::at(0.0, -0.12, 0.0))
            .with_tint(skin),
        seg(BAHU_KIRI, top), seg(SIKU_KIRI, skin),
        seg(BAHU_KANAN, top), seg(SIKU_KANAN, skin),
        seg(PINGGUL_KIRI, pants), seg(LUTUT_KIRI, pants),
        seg(PINGGUL_KANAN, pants), seg(LUTUT_KANAN, pants),
    ]
}

fn build<'a>(m: &'a M, t: f32) -> (Scene3D, Vec<StyledObject3D<'a>>, Quality3D) {
    let mut o: Vec<StyledObject3D> = Vec::new();
    // Tanah bertekstur gambar + jalan pola prosedural.
    o.push(StyledObject3D::new(Object3D::new(&m.ground, Transform3D::at(0.0, -0.02, -8.0)))
        .with_texture(&m.tex));
    for i in 0..8 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let z = -4.0 - (i / 2) as f32 * 7.0;
        let h = 6.0 + (i as f32 * 1.7) % 5.0;
        o.push(StyledObject3D::new(
            Object3D::new(&m.building, Transform3D::at(side * 9.5, h / 2.0, z).scaled(1.0, h, 1.0))
                .with_tint(rgb(52, 58, 82)),
        ).with_material(Material3D::textured(Texture3D::Brick, 0.8)));
    }
    // Gerbang PBR batu + ornamen emas + portal transparan emissive.
    for side in [-1.0f32, 1.0] {
        o.push(StyledObject3D::new(
            Object3D::new(&m.pillar, Transform3D::at(side * 3.6, 3.75, -9.0))
                .with_tint(rgb(112, 104, 124)),
        ).with_pbr(Pbr3D::rock()));
        o.push(StyledObject3D::new(
            Object3D::new(&m.orb, Transform3D::at(side * 3.6, 7.9, -9.0))
                .with_tint(rgb(232, 178, 64)),
        ).with_material(Material3D::default().smooth()).with_pbr(Pbr3D::gold()));
    }
    o.push(StyledObject3D::new(
        Object3D::new(&m.lintel, Transform3D::at(0.0, 7.6, -9.0)).with_tint(rgb(96, 88, 112)),
    ).with_pbr(Pbr3D::rock()));
    o.push(StyledObject3D::new(
        Object3D::new(&m.portal, Transform3D::at(0.0, 3.5, -9.4))
            .with_tint(rgba(150, 70, 230, 150))
            .with_emissive(0.9),
    ));
    vfx::append_particles(&mut o, &m.quad, &vfx::shield(Vec3::new(0.0, 3.6, -9.0), 2.7, t * 0.7, 21));

    // Monster rig + pahlawan perisai/api/tukar tempat.
    let monster = Rig3D::monster();
    let mpose = Pose3D::monster_slam(0.38).translated(Vec3::new(1.9, 0.0, -6.2)).with_yaw(-14.0);
    let hide = rgb(96, 74, 120);
    let mparts = vec![
        RigPart::new(joint::TORSO, &m.m_torso).with_tint(hide),
        RigPart::new(joint::KEPALA, &m.head)
            .with_local(Transform3D::identity().scaled_uniform(1.8))
            .with_tint(hide),
        RigPart::new(joint::TANDUK_KIRI, &m.horn)
            .with_local(Transform3D::at(0.0, 0.5, 0.0).rotated(0.0, 0.0, 28.0).scaled_uniform(1.7))
            .with_tint(rgb(232, 220, 196)),
        RigPart::new(joint::TANDUK_KANAN, &m.horn)
            .with_local(Transform3D::at(0.0, 0.5, 0.0).rotated(0.0, 0.0, -28.0).scaled_uniform(1.7))
            .with_tint(rgb(232, 220, 196)),
    ];
    append_rig(&mut o, &monster, &mpose, &mparts);

    let human = Rig3D::humanoid();
    let shield_pos = Vec3::new(-2.7, 0.0, -3.6);
    append_rig(&mut o, &human,
        &Pose3D::shield_stance(t).translated(shield_pos).with_yaw(18.0),
        &hero(m, rgb(38, 140, 200)));
    vfx::append_particles(&mut o, &m.quad,
        &vfx::shield(shield_pos + Vec3::new(0.0, 1.5, 0.0), 1.75, t, 11));
    let fly_pos = Vec3::new(3.3, 4.3 + (t * 2.0).sin() * 0.18, -5.6);
    append_rig(&mut o, &human,
        &Pose3D::fly(t).translated(fly_pos).with_yaw(-24.0),
        &hero(m, rgb(224, 84, 44)));
    vfx::append_particles(&mut o, &m.quad,
        &vfx::fire(fly_pos + Vec3::new(-0.9, 1.9, 0.3), t, 7, 42));
    let swap_a = Vec3::new(-0.7, 0.0, -2.0);
    let swap_b = Vec3::new(2.9, 0.0, -5.4);
    append_rig(&mut o, &human,
        &Pose3D::cast_swap(0.82).translated(swap_a).with_yaw(30.0),
        &hero(m, rgb(44, 200, 190)));
    vfx::append_particles(&mut o, &m.quad, &vfx::swap_burst(swap_a, swap_b, 0.55, 5));
    vfx::append_particles(&mut o, &m.quad,
        &vfx::explosion(Vec3::new(0.6, 0.5, -7.6), 0.42, 9));

    let cam_move = CameraMove3D::new(
        Camera3D::new(Vec3::new(-4.2, 4.4, 14.5), Vec3::new(0.0, 2.6, -5.0)).with_fov(52.0),
        Camera3D::new(Vec3::new(2.0, 3.1, 10.8), Vec3::new(0.1, 2.6, -5.5)).with_fov(47.0),
    ).with_shake(0.06, 11.0, 3);
    let mut scene = Scene3D::new(cam_move.sample(0.55));
    scene.background = Some(rgb(24, 28, 52));
    scene.light = Light3D {
        direction: Vec3::new(0.55, 0.85, 0.65),
        color: rgb(255, 226, 190),
        ambient: 0.44,
    };
    scene.fog = Some(Fog3D { color: rgb(22, 24, 44), start: 18.0, end: 46.0 });
    scene.outline = 0.35;

    let mut quality = Quality3D::final_quality();
    quality.point_lights = vec![
        PointLight3D { position: Vec3::new(0.0, 3.6, -8.2), color: rgb(190, 110, 255), radius: 7.0, intensity: 1.1 },
        PointLight3D { position: Vec3::new(0.6, 1.0, -7.2), color: rgb(255, 150, 60), radius: 6.0, intensity: 1.3 },
        PointLight3D { position: Vec3::new(-2.5, 1.6, -1.6), color: rgb(90, 190, 255), radius: 4.0, intensity: 0.8 },
    ];
    quality = quality.with_rim(RimLight3D {
        direction: Vec3::new(0.0, 0.35, -1.0),
        color: rgb(170, 140, 255),
        strength: 0.55,
        power: 2.4,
    });
    (scene, o, quality)
}

fn compare(a: &Pixmap, b: &Pixmap) -> (f64, f64) {
    let mut abs = 0u64;
    let mut sq = 0f64;
    for (x, y) in a.data().iter().zip(b.data()) {
        let d = *x as i32 - *y as i32;
        abs += d.unsigned_abs() as u64;
        sq += (d * d) as f64;
    }
    let n = a.data().len() as f64;
    let mse = sq / n;
    let psnr = if mse <= 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };
    (abs as f64 / n, psnr)
}

fn save(pm: &Pixmap, path: &str) {
    std::fs::create_dir_all("out").ok();
    pm.save_png(path).expect("simpan png");
    println!("{path}: {}x{}", pm.width(), pm.height());
}

fn main() {
    let m = meshes();
    let renderer = match GpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("GPU tidak tersedia: {e}");
            std::process::exit(2);
        }
    };
    let info = renderer.adapter().clone();
    println!(
        "adapter: {} | backend {} | tipe {} | driver {} | software={}",
        info.name, info.backend, info.device_type, info.driver, info.is_software()
    );
    if info.is_software() {
        println!("CATATAN: ini software renderer — bukti pipeline, BUKAN GPU asli.");
    }
    println!("cakupan fitur GPU:");
    for (name, ok) in gpu_feature_coverage() {
        println!("  [{}] {name}", if *ok { "GPU" } else { "BELUM" });
    }

    let t = 1.25f32;
    let (scene, objs, quality) = build(&m, t);
    println!("objek showcase: {}", objs.len());

    let cpu = render_scene3d_styled(&scene, &objs, &quality, 540, 960);
    let gpu = renderer.render(&scene, &objs, &quality, 540, 960).expect("render GPU");
    let (mean, psnr) = compare(&cpu, &gpu.pixmap);
    println!(
        "final 540x960: segitiga {} draw {} | mean_abs_diff {mean:.2} PSNR {psnr:.1} dB",
        gpu.triangles, gpu.draw_calls
    );
    println!("measure CPU mean_luma={:.1} GPU mean_luma={:.1}",
        measure_pixmap(&cpu).mean_luma, measure_pixmap(&gpu.pixmap).mean_luma);
    save(&cpu, "out/gpu-showcase-cpu.png");
    save(&gpu.pixmap, "out/gpu-showcase-gpu.png");

    for (pass, name) in [(RenderPass3D::Clay, "clay"), (RenderPass3D::Wire, "wire")] {
        let q = Quality3D { pass, ..quality.clone() };
        let g = renderer.render(&scene, &objs, &q, 540, 960).expect("render pass GPU");
        let c = render_scene3d_styled(&scene, &objs, &q, 540, 960);
        let (mean, psnr) = compare(&c, &g.pixmap);
        println!("pass {name}: mean_abs_diff {mean:.2} PSNR {psnr:.1} dB");
        save(&g.pixmap, &format!("out/gpu-showcase-{name}.png"));
    }

    // Benchmark: frame bergerak, CPU threads=1 final_quality vs GPU
    // (GPU termasuk upload vertex + readback piksel tiap frame).
    let n = 30;
    let start = Instant::now();
    let mut checksum = 0u64;
    for i in 0..n {
        let (s, o, q) = build(&m, t + i as f32 * 0.04);
        let pm = render_scene3d_styled(&s, &o, &q, 540, 960);
        checksum = checksum.wrapping_add(pm.data()[12345] as u64);
    }
    let cpu_ms = start.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let start = Instant::now();
    for i in 0..n {
        let (s, o, q) = build(&m, t + i as f32 * 0.04);
        let f = renderer.render(&s, &o, &q, 540, 960).expect("bench GPU");
        checksum = checksum.wrapping_add(f.pixmap.data()[12345] as u64);
    }
    let gpu_ms = start.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!("benchmark 540x960 final_quality {n} frame: CPU {cpu_ms:.1} ms/frame | GPU {gpu_ms:.1} ms/frame (checksum {checksum})");

    // Jalur pipelined ring Gemini (in_flight=3) + timer tiga tahap:
    // angka inilah yang dibandingkan di T4 untuk utilisasi GPU.
    let mut pipe = renderer.pipeline(540, 960, 3);
    let mut drained = 0usize;
    for i in 0..n {
        let (s, o, q) = build(&m, t + i as f32 * 0.04);
        if let Some(f) = pipe.push(&s, &o, &q).expect("push pipeline") {
            checksum = checksum.wrapping_add(f.pixmap.data()[12345] as u64);
            drained += 1;
        }
    }
    let (rest, stats) = pipe.finish().expect("finish pipeline");
    drained += rest.len();
    println!("benchmark pipelined ring in_flight=3: {stats} | frame keluar {drained} (checksum {checksum})");
    // Environment satu run (Gemini putaran kelima): contoh ini
    // tidak memakai ffmpeg; encode di stats pipelined = 0 karena
    // showcase tidak mengukur callback encode.
    match std::env::var("VOX_FFMPEG_FLAGS") {
        Ok(flags) => println!("env ffmpeg_flags (VOX_FFMPEG_FLAGS): {flags}"),
        Err(_) => println!("env ffmpeg: tidak dipakai contoh showcase ini (tanpa flag ffmpeg)"),
    }
}
