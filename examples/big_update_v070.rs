//! Showcase v0.7.0: adegan action mini untuk episode kota kekuatan —
//! monster gerbang vs tim pahlawan (perisai, api, terbang, tukar
//! tempat) membuktikan rig artikulasi, VFX partikel, material PBR,
//! dan kamera sinematik dalam satu frame, plus pass QA REA
//! (final/clay/wire/siluet + measure luma).
//!
//! Jalankan: cargo run --release --example big_update_v070
//! Keluaran PNG di out/v070-*.png + angka measure/benchmark di stdout.

use std::time::Instant;
use vox_engine::rig::*;
use vox_engine::tiny_skia::{Color, Pixmap};
use vox_engine::scene3d::*;
use vox_engine::vfx;
use vox_engine::*;

struct Meshes {
    ground: Mesh3D,
    road: Mesh3D,
    building: Mesh3D,
    pillar: Mesh3D,
    lintel: Mesh3D,
    portal: Mesh3D,
    torso: Mesh3D,
    head: Mesh3D,
    arm: Mesh3D,
    leg: Mesh3D,
    m_torso: Mesh3D,
    m_head: Mesh3D,
    m_arm: Mesh3D,
    m_leg: Mesh3D,
    horn: Mesh3D,
    jaw: Mesh3D,
    shield_disc: Mesh3D,
    rock: Mesh3D,
    orb: Mesh3D,
    quad: Mesh3D,
    rubble: Mesh3D,
}

fn meshes() -> Meshes {
    let w = [rgb(255, 255, 255); 6];
    Meshes {
        ground: Mesh3D::plane_rect(60.0, 60.0, rgb(58, 66, 84)),
        road: Mesh3D::plane_rect(9.0, 60.0, rgb(40, 42, 54)),
        building: Mesh3D::cuboid(4.0, 1.0, 4.0, w),
        pillar: Mesh3D::cuboid(1.1, 7.5, 1.1, w),
        lintel: Mesh3D::cuboid(9.5, 1.2, 1.3, w),
        portal: Mesh3D::quad(6.4, 6.6, rgb(255, 255, 255)),
        torso: Mesh3D::cuboid(1.16, 1.16, 0.6, w),
        head: Mesh3D::cube_solid(0.8, rgb(255, 255, 255)),
        arm: Mesh3D::cuboid(0.42, 0.56, 0.42, w),
        leg: Mesh3D::cuboid(0.44, 0.56, 0.46, w),
        m_torso: Mesh3D::cuboid(2.3, 2.0, 1.3, w),
        m_head: Mesh3D::cuboid(1.5, 1.3, 1.4, w),
        m_arm: Mesh3D::cuboid(0.8, 1.0, 0.8, w),
        m_leg: Mesh3D::cuboid(0.9, 0.72, 0.95, w),
        horn: Mesh3D::cone(0.28, 1.1, 8, rgb(255, 255, 255)),
        jaw: Mesh3D::cuboid(1.2, 0.35, 0.9, w),
        shield_disc: Mesh3D::cylinder(0.95, 0.12, 24, rgb(255, 255, 255)),
        rock: Mesh3D::sphere(0.85, 18, 12, rgb(255, 255, 255)),
        orb: Mesh3D::sphere(0.42, 20, 14, rgb(255, 255, 255)),
        quad: Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255)),
        rubble: Mesh3D::cuboid(0.7, 0.5, 0.7, w),
    }
}

fn hero_parts<'a>(m: &'a Meshes, top: Color, pants: Color, skin: Color) -> Vec<RigPart<'a>> {
    use joint::*;
    let seg = |j: usize, mesh: &'a Mesh3D, tint: Color| {
        RigPart::new(j, mesh)
            .with_local(Transform3D::at(0.0, -0.28, 0.0))
            .with_tint(tint)
    };
    vec![
        RigPart::new(TORSO, &m.torso).with_tint(top),
        RigPart::new(KEPALA, &m.head)
            .with_local(Transform3D::at(0.0, -0.12, 0.0))
            .with_tint(skin),
        seg(BAHU_KIRI, &m.arm, top),
        seg(SIKU_KIRI, &m.arm, skin),
        seg(BAHU_KANAN, &m.arm, top),
        seg(SIKU_KANAN, &m.arm, skin),
        seg(PINGGUL_KIRI, &m.leg, pants),
        seg(LUTUT_KIRI, &m.leg, pants),
        seg(PINGGUL_KANAN, &m.leg, pants),
        seg(LUTUT_KANAN, &m.leg, pants),
    ]
}

fn monster_parts<'a>(m: &'a Meshes) -> Vec<RigPart<'a>> {
    use joint::*;
    let hide = rgb(96, 74, 120);
    let dark = rgb(64, 48, 88);
    let seg = |j: usize, mesh: &'a Mesh3D, tint: Color, dy: f32| {
        RigPart::new(j, mesh)
            .with_local(Transform3D::at(0.0, dy, 0.0))
            .with_tint(tint)
    };
    vec![
        RigPart::new(TORSO, &m.m_torso).with_tint(hide),
        RigPart::new(KEPALA, &m.m_head).with_tint(hide),
        RigPart::new(TANDUK_KIRI, &m.horn)
            .with_local(Transform3D::at(0.0, 0.5, 0.0).rotated(0.0, 0.0, 28.0).scaled_uniform(1.7))
            .with_tint(rgb(232, 220, 196)),
        RigPart::new(TANDUK_KANAN, &m.horn)
            .with_local(Transform3D::at(0.0, 0.5, 0.0).rotated(0.0, 0.0, -28.0).scaled_uniform(1.7))
            .with_tint(rgb(232, 220, 196)),
        RigPart::new(RAHANG, &m.jaw).with_tint(dark),
        seg(BAHU_KIRI, &m.m_arm, hide, -0.5),
        seg(SIKU_KIRI, &m.m_arm, dark, -0.5),
        seg(BAHU_KANAN, &m.m_arm, hide, -0.5),
        seg(SIKU_KANAN, &m.m_arm, dark, -0.5),
        seg(PINGGUL_KIRI, &m.m_leg, dark, -0.36),
        seg(LUTUT_KIRI, &m.m_leg, dark, -0.36),
        seg(PINGGUL_KANAN, &m.m_leg, dark, -0.36),
        seg(LUTUT_KANAN, &m.m_leg, dark, -0.36),
    ]
}

fn build_scene<'a>(m: &'a Meshes, t: f32) -> (Scene3D, Vec<StyledObject3D<'a>>, Quality3D) {
    let mut objs: Vec<StyledObject3D> = Vec::new();

    // Tanah + jalan kota malam.
    objs.push(StyledObject3D::new(Object3D::new(&m.ground, Transform3D::at(0.0, -0.02, -8.0)))
        .with_material(Material3D::textured(Texture3D::Noise, 0.35)));
    objs.push(StyledObject3D::new(Object3D::new(&m.road, Transform3D::at(0.0, 0.0, -8.0)))
        .with_material(Material3D { texture_strength: 0.4, ..Material3D::textured(Texture3D::Checker, 2.6) }));
    // Gedung latar dua sisi.
    for i in 0..8 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let z = -4.0 - (i / 2) as f32 * 7.0;
        let h = 6.0 + (i as f32 * 1.7) % 5.0;
        objs.push(StyledObject3D::new(
            Object3D::new(&m.building, Transform3D::at(side * 9.5, h / 2.0, z).scaled(1.0, h, 1.0))
                .with_tint(rgb(52, 58, 82)),
        ).with_material(Material3D::textured(Texture3D::Brick, 0.8)));
    }

    // Gerbang monster: pilar batu PBR kasar, ambang, ornamen emas PBR,
    // portal emissive berputar pelan (skala denyut).
    for side in [-1.0f32, 1.0] {
        objs.push(StyledObject3D::new(
            Object3D::new(&m.pillar, Transform3D::at(side * 3.6, 3.75, -9.0))
                .with_tint(rgb(112, 104, 124)),
        ).with_pbr(Pbr3D::rock()));
        objs.push(StyledObject3D::new(
            Object3D::new(&m.orb, Transform3D::at(side * 3.6, 7.9, -9.0))
                .with_tint(rgb(232, 178, 64)),
        ).with_material(Material3D::default().smooth()).with_pbr(Pbr3D::gold()));
    }
    objs.push(StyledObject3D::new(
        Object3D::new(&m.lintel, Transform3D::at(0.0, 7.6, -9.0))
            .with_tint(rgb(96, 88, 112)),
    ).with_pbr(Pbr3D::rock()));
    let pulse = 1.0 + (t * 2.4).sin() * 0.03;
    objs.push(StyledObject3D::new(
        Object3D::new(&m.portal, Transform3D::at(0.0, 3.5, -9.4).scaled(pulse, pulse, 1.0))
            .with_tint(rgba(150, 70, 230, 150))
            .with_emissive(0.9),
    ));

    vfx::append_particles(&mut objs, &m.quad,
        &vfx::shield(Vec3::new(0.0, 3.6, -9.0), 2.7, t * 0.7, 21));

    // Monster gerbang, pose slam di tengah ayunan.
    let monster = Rig3D::monster();
    let mpose = Pose3D::monster_slam(0.38).translated(Vec3::new(1.9, 0.0, -6.2)).with_yaw(-14.0);
    append_rig(&mut objs, &monster, &mpose, &monster_parts(m));

    // Pahlawan perisai (kiri depan) + cakram baja PBR + kubah partikel.
    let human = Rig3D::humanoid();
    let shield_pos = Vec3::new(-2.7, 0.0, -3.6);
    let spose = Pose3D::shield_stance(t).translated(shield_pos).with_yaw(18.0);
    append_rig(&mut objs, &human, &spose, &hero_parts(m, rgb(38, 140, 200), rgb(36, 44, 84), rgb(245, 196, 150)));
    objs.push(StyledObject3D::new(
        Object3D::new(&m.shield_disc,
            Transform3D::at(shield_pos.x + 0.5, 1.5, shield_pos.z + 0.7).rotated(68.0, 0.0, 0.0).scaled(0.78, 1.0, 0.78))
            .with_tint(rgb(190, 200, 214)),
    ).with_pbr(Pbr3D::new(0.35, 0.65)));
    vfx::append_particles(&mut objs, &m.quad,
        &vfx::shield(shield_pos + Vec3::new(0.0, 1.5, 0.0), 1.75, t, 11));

    // Pahlawan api terbang (kanan atas) + lidah api di tangan.
    let fly_pos = Vec3::new(3.3, 4.3 + (t * 2.0).sin() * 0.18, -5.6);
    let fpose = Pose3D::fly(t).translated(fly_pos).with_yaw(-24.0);
    append_rig(&mut objs, &human, &fpose, &hero_parts(m, rgb(224, 84, 44), rgb(70, 36, 40), rgb(240, 188, 142)));
    vfx::append_particles(&mut objs, &m.quad,
        &vfx::fire(fly_pos + Vec3::new(-0.9, 1.9, 0.3), t, 7, 42));
    vfx::append_particles(&mut objs, &m.quad,
        &vfx::sparks(fly_pos + Vec3::new(-0.9, 2.4, 0.3), Vec3::new(-0.4, 1.0, 0.2), t % 0.9, 3));

    // Tokoh tukar tempat: pose cast di titik A, kolom swap A<->B.
    let swap_a = Vec3::new(-0.7, 0.0, -2.0);
    let swap_b = Vec3::new(2.9, 0.0, -5.4);
    let cpose = Pose3D::cast_swap(0.82).translated(swap_a).with_yaw(30.0);
    append_rig(&mut objs, &human, &cpose, &hero_parts(m, rgb(44, 200, 190), rgb(30, 60, 66), rgb(245, 196, 150)));
    vfx::append_particles(&mut objs, &m.quad, &vfx::swap_burst(swap_a, swap_b, 0.55, 5));

    // Batu kekuatan melayang + ledakan/debris di kaki gerbang.
    objs.push(StyledObject3D::new(
        Object3D::new(&m.rubble,
            Transform3D::at(-3.6, 4.1 + (t * 1.6).sin() * 0.22, -5.8).rotated(t * 24.0, t * 40.0, 0.0).scaled_uniform(1.5))
            .with_tint(rgb(110, 92, 76)),
    ).with_material(Material3D::default().smooth()).with_pbr(Pbr3D::rock()));
    vfx::append_particles(&mut objs, &m.quad,
        &vfx::explosion(Vec3::new(0.6, 0.5, -7.6), 0.42, 9));
    vfx::append_particles(&mut objs, &m.quad,
        &vfx::debris(Vec3::new(0.6, 0.2, -7.6), 0.5, 4));
    for i in 0..6 {
        let x = -2.6 + i as f32 * 1.05;
        objs.push(StyledObject3D::new(
            Object3D::new(&m.rubble, Transform3D::at(x, 0.22, -6.9 + (i % 3) as f32 * 0.5)
                .rotated(0.0, i as f32 * 37.0, 0.0))
                .with_tint(rgb(104, 98, 112)),
        ).with_pbr(Pbr3D::rock()));
    }

    // Kamera sinematik: dolly masuk + shake ledakan meluruh.
    let cam_move = CameraMove3D::new(
        Camera3D::new(Vec3::new(-4.2, 4.4, 14.5), Vec3::new(0.0, 2.6, -5.0)).with_fov(52.0),
        Camera3D::new(Vec3::new(2.0, 3.1, 10.8), Vec3::new(0.1, 2.6, -5.5)).with_fov(47.0),
    ).with_shake(0.06, 11.0, 3);
    let mut scene = Scene3D::new(cam_move.sample(0.55));
    scene.background = Some(rgb(24, 28, 52));
    scene.light = Light3D { direction: Vec3::new(0.55, 0.85, 0.65), color: rgb(255, 226, 190), ambient: 0.44 };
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
    (scene, objs, quality)
}

fn save(pm: &Pixmap, path: &str) {
    std::fs::create_dir_all("out").ok();
    pm.save_png(path).expect("simpan png");
    println!("{path}: {}x{}", pm.width(), pm.height());
}

fn main() {
    let m = meshes();
    let t = 1.25f32;
    let (scene, objs, quality) = build_scene(&m, t);
    println!("objek showcase: {}", objs.len());

    let (fin, stats) = render_scene3d_styled_stats(&scene, &objs, &quality, 1080, 1920);
    println!("stats: {stats:?}");
    let meas = measure_pixmap(&fin);
    println!("measure final: mean_luma={:.1} dev={:.1} p1={:.0} p50={:.0} p99={:.0} dark={:.1}% white={:.2}% coverage={:.1}%",
        meas.mean_luma, meas.luma_deviation, meas.p1, meas.p50, meas.p99,
        meas.dark_pct, meas.white_pct, meas.coverage_pct);
    save(&fin, "out/v070-action-final.png");

    for (pass, name) in [(RenderPass3D::Clay, "clay"), (RenderPass3D::Wire, "wire")] {
        let q = Quality3D { pass, ..quality.clone() };
        let pm = render_scene3d_styled(&scene, &objs, &q, 540, 960);
        println!("measure {name}: mean_luma={:.1}", measure_pixmap(&pm).mean_luma);
        save(&pm, &format!("out/v070-action-{name}.png"));
    }
    let sil = silhouette_pixmap(&fin, 360);
    save(&sil, "out/v070-action-siluet.png");
    let qa = scene_qa(&scene, &objs, 540, 960);
    println!("scene_qa: segitiga={} lantai_offset={:.2} vertex_in_frame={:.1}%",
        qa.triangles, qa.floor_offset, qa.vertices_in_frame_pct);

    // Benchmark adegan showcase 540x960 final_quality threads1.
    let n = 12;
    let start = Instant::now();
    let mut checksum = 0u64;
    for i in 0..n {
        let (s, o, q) = build_scene(&m, t + i as f32 * 0.04);
        let pm = render_scene3d_styled(&s, &o, &q, 540, 960);
        checksum = checksum.wrapping_add(pm.data()[12345] as u64);
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!("benchmark showcase 540x960 final: {ms:.1} ms/frame (checksum {checksum})");
}
