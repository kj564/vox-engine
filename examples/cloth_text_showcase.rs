//! Showcase v0.9: teks menempel permukaan 3D + clothes simulation.
//!
//! Satu adegan vertikal: hero bercape kain berkibar berlogo "VOX"
//! (teks dibakar ke tekstur cape, ikut melengkung lipatan), dinding
//! silinder lengkung bertuliskan "MARTAPURA" (cylinder_patch),
//! papan datar "GERBANG" di pilar, dan bendera kain bertuliskan
//! "VOX" di tiang. Kamera bergerak perlahan; cape ter-anchor ke
//! bahu hero yang berlari di tempat, collision capsule tubuh.
//!
//! Jalankan: cargo run --release --example cloth_text_showcase -- [out_dir]
//! Keluaran: frame kunci PNG + contact sheet + video MP4 vertikal
//! (ffmpeg) + angka solver/render.

use std::path::PathBuf;
use std::time::Instant;
use vox_engine::cloth::{Cloth, ClothCollider};
use vox_engine::rig::{contact_shadow_params, foot_locked_leg};
use vox_engine::scene3d::*;
use vox_engine::surface_text::*;
use vox_engine::{fallback_font, rgb, Canvas};

const W: u32 = 720;
const H: u32 = 1280;
const FPS: u32 = 24;
const FRAMES: u32 = 96;

fn hero_parts() -> Vec<(Mesh3D, Transform3D, Material3D)> {
    // Hero bloky halus: torso, kepala, rambut, lengan, kaki, sabuk.
    let skin = rgb(232, 178, 138);
    let suit = rgb(36, 64, 120);
    let accent = rgb(245, 176, 65);
    let dark = rgb(28, 30, 44);
    let smooth = Material3D::default().smooth();
    let mut parts = Vec::new();
    let mut add = |mesh: Mesh3D, t: Transform3D, m: Material3D| parts.push((mesh, t, m));
    // Torso (silinder) + dada (bola pipih).
    add(Mesh3D::cylinder(0.34, 0.95, 24, suit), Transform3D::at(0.0, 1.55, 0.0), smooth);
    add(
        Mesh3D::sphere(0.36, 24, 16, suit),
        Transform3D::at(0.0, 1.95, 0.0).scaled(1.05, 0.72, 0.82),
        smooth,
    );
    // Sabuk + gesper.
    add(Mesh3D::cylinder(0.355, 0.16, 24, dark), Transform3D::at(0.0, 1.12, 0.0), smooth);
    add(Mesh3D::cuboid(0.2, 0.14, 0.06, [accent; 6]), Transform3D::at(0.0, 1.12, 0.34), Material3D::default());
    // Kepala + rambut + mata.
    add(Mesh3D::sphere(0.30, 28, 20, skin), Transform3D::at(0.0, 2.52, 0.0), smooth);
    add(
        Mesh3D::sphere(0.315, 28, 20, rgb(24, 22, 34)),
        Transform3D::at(0.0, 2.60, -0.045).scaled(1.0, 0.82, 1.0),
        smooth,
    );
    for sx in [-1.0f32, 1.0] {
        add(
            Mesh3D::sphere(0.035, 10, 8, dark),
            Transform3D::at(sx * 0.11, 2.54, 0.27),
            smooth,
        );
    }
    // Lengan ayun lari asimetris (kritik Gemini: pose Y simetris
    // kaku dan tangan menyatu bendera): kiri ke depan menekuk,
    // kanan ke belakang bawah, tangan jauh dari bendera.
    for (shoulder, hand) in [
        (Vec3::new(-0.40, 2.02, 0.02), Vec3::new(-0.66, 1.52, 0.42)),
        (Vec3::new(0.40, 2.02, 0.02), Vec3::new(0.70, 1.58, -0.38)),
    ] {
        // Sumbu silinder tak berarah: orientasikan dari tangan
        // ke bahu (ke atas) agar pitch/roll tidak terbalik.
        let dir = shoulder - hand;
        let len = dir.length();
        let pitch = (dir.z / len).asin().to_degrees();
        let roll = -(dir.x / (len * pitch.to_radians().cos())).asin().to_degrees();
        let mid = (shoulder + hand) * 0.5;
        add(
            Mesh3D::cylinder(0.105, len, 16, suit),
            Transform3D::at(mid.x, mid.y, mid.z).rotated(pitch, 0.0, roll),
            smooth,
        );
        add(
            Mesh3D::sphere(0.11, 14, 10, skin),
            Transform3D::at(hand.x, hand.y, hand.z),
            smooth,
        );
    }
    // Kaki TIDAK di sini: kaki digerakkan per frame oleh gait
    // foot-locked (lihat gait_foot + foot_locked_leg di main),
    // bukan part statis yang ikut terangkat bob.
    parts
}

/// Satu kaki dalam siklus lari di tempat (ruang lokal hero,
/// menghadap +Z). Fase stance (55% siklus): ankle menapak
/// persis di tinggi pergelangan (sol sepatu y=0) dan bergerak
/// mundur relatif panggul seperti treadmill — kaki terkunci
/// ke tanah, bukan melayang mengikuti bob. Fase swing: ankle
/// terangkat busur sinus dan meluncur ke depan. Kiri/kanan
/// beda fase setengah siklus.
struct GaitFoot {
    ankle: Vec3,
    shoe_pitch: f32,
    lift: f32,
    stance: bool,
}

const ANKLE_Y: f32 = 0.13;
const UPPER_LEN: f32 = 0.52;
const LOWER_LEN: f32 = 0.52;

fn gait_foot(t: f32, side_x: f32, phase_offset: f32) -> GaitFoot {
    let cycle = (t / 0.72 + phase_offset).fract();
    if cycle < 0.55 {
        let u = cycle / 0.55;
        // Heel-strike di awal, toe-off di akhir stance.
        let shoe_pitch = if u < 0.15 {
            10.0 * (1.0 - u / 0.15)
        } else if u > 0.8 {
            -40.0 * (u - 0.8) / 0.2
        } else {
            0.0
        };
        GaitFoot {
            ankle: Vec3::new(side_x, ANKLE_Y, 0.36 - 0.72 * u),
            shoe_pitch,
            lift: 0.0,
            stance: true,
        }
    } else {
        let u = (cycle - 0.55) / 0.45;
        let smooth = u * u * (3.0 - 2.0 * u);
        let lift = 0.36 * (std::f32::consts::PI * u).sin();
        GaitFoot {
            ankle: Vec3::new(side_x, ANKLE_Y + lift, -0.36 + 0.72 * smooth),
            shoe_pitch: -40.0 * (1.0 - u) + 10.0 * u,
            lift,
            stance: false,
        }
    }
}

/// Transform silinder segmen kaki dari titik `a` ke `b`
/// (mesh silinder sepanjang sumbu Y lokal).
fn limb_transform(a: Vec3, b: Vec3) -> Transform3D {
    let dir = a - b;
    let len = dir.length().max(1e-6);
    let pitch = (dir.z / len).asin().to_degrees();
    let roll = -(dir.x / (len * pitch.to_radians().cos())).asin().to_degrees();
    let mid = (a + b) * 0.5;
    Transform3D::at(mid.x, mid.y, mid.z).rotated(pitch, 0.0, roll)
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("out/cloth-text"));
    std::fs::create_dir_all(&out_dir).expect("buat out dir");
    let font = fallback_font().expect("font sistem");

    // ---- Teks permukaan ----
    // Dinding lengkung: patch silinder radius sama dinding + lift.
    let wall_text = SurfaceText::cylinder_patch(
        &font,
        "MARTAPURA",
        5.2,
        0.80,
        50.0,
        0.015,
        SurfaceTextStyle::new(rgb(255, 214, 90))
            .with_outline(rgb(70, 32, 8), 0.05)
            .bold()
            .resolution(220.0),
    );
    // Papan datar di pilar.
    let sign = SurfaceText::flat_sized(
        &font,
        "GERBANG\nVOX",
        1.15,
        0.72,
        SurfaceTextStyle::new(rgb(255, 244, 214))
            .with_background(rgb(94, 42, 24))
            .with_outline(rgb(40, 18, 6), 0.04)
            .bold(),
    );
    // Logo cape: teks dibakar ke tekstur kain (bukan decal terpisah,
    // anti z-fighting sesuai checklist Gemini).
    let cape_base = {
        let mut pm = vox_engine::tiny_skia::Pixmap::new(512, 640).unwrap();
        pm.fill(rgb(148, 26, 38));
        // Pita emas bawah.
        for y in 560..640u32 {
            for x in 0..512u32 {
                let o = ((y * 512 + x) * 4) as usize;
                pm.data_mut()[o] = 245;
                pm.data_mut()[o + 1] = 176;
                pm.data_mut()[o + 2] = 65;
                pm.data_mut()[o + 3] = 255;
            }
        }
        pm
    };
    let cape_tex = bake_text_into_texture(
        &cape_base,
        &font,
        "VOX",
        [0.08, 0.16, 0.92, 0.52],
        SurfaceTextStyle::new(rgb(255, 224, 130))
            .with_outline(rgb(80, 10, 16), 0.06)
            .bold(),
    );
    // Bendera: tekstur teks solid.
    let flag_tex = {
        let pm = render_text_pixmap(
            &font,
            "VOX",
            &SurfaceTextStyle { padding: 0.16, ..SurfaceTextStyle::new(rgb(255, 255, 255))
                .with_background(rgb(14, 116, 120))
                .bold() },
            640,
            400,
        );
        TextureImage::new(pm)
    };

    // ---- Geometri statis ----
    let ground = Mesh3D::plane_rect(26.0, 26.0, rgb(96, 104, 92));
    let wall = Mesh3D::cylinder(5.2, 4.6, 64, rgb(150, 104, 76));
    let pillar = Mesh3D::cuboid(0.55, 3.4, 0.55, [rgb(140, 108, 82); 6]);
    let pillar_cap = Mesh3D::cuboid(0.8, 0.22, 0.8, [rgb(94, 42, 24); 6]);
    let pole = Mesh3D::cylinder(0.045, 3.6, 12, rgb(70, 72, 84));
    let hero = hero_parts();
    // Mesh kaki dipakai ulang per frame; transformnya dari
    // IK foot-locked, panjang segmen tetap UPPER/LOWER_LEN.
    let thigh_mesh = Mesh3D::cylinder(0.145, UPPER_LEN, 16, rgb(28, 30, 44));
    let shin_mesh = Mesh3D::cylinder(0.115, LOWER_LEN, 16, rgb(28, 30, 44));
    let knee_mesh = Mesh3D::sphere(0.13, 14, 10, rgb(28, 30, 44));
    let shoe_mesh = Mesh3D::cuboid(0.17, 0.11, 0.36, [rgb(245, 176, 65); 6]);
    // Contact shadow lembut (fitur engine Texture3D::ContactShadow,
    // falloff kuadratik Gemini): decal plane 2x2, skala transform =
    // jari-jari elips, tepi alpha nol mulus (dulu cakram fan
    // berpinggiran tajam).
    let contact_shadow = Mesh3D::plane_rect(
        2.0, 2.0,
        vox_engine::tiny_skia::Color::from_rgba(0.04, 0.06, 0.05, 0.62)
            .unwrap_or(rgb(16, 22, 18)),
    );

    // ---- Kain ----
    let shoulder_y = 2.02;
    let mut cape = Cloth::cape(
        Vec3::new(-0.21, shoulder_y, -0.70),
        Vec3::new(0.28, shoulder_y, 0.35),
        1.60, 24, 18,
    );
    cape.config.wind = Vec3::new(9.0, 4.5, 0.0);
    cape.config.wind_turbulence = 0.45;
    cape.add_collider(ClothCollider::capsule(
        Vec3::new(-0.35, 0.55, 0.0),
        Vec3::new(-0.35, 2.05, 0.0),
        0.34,
    ));
    cape.add_collider(ClothCollider::plane(Vec3::new(0.0, 0.02, 0.0), Vec3::Y));

    let mut flag = Cloth::flag(
        Vec3::new(-1.95, 3.15, -2.2),
        Vec3::new(-1.95, 2.05, -2.2),
        1.45, 22, 14,
    );
    flag.config.wind = Vec3::new(6.5, 1.2, 2.5);
    flag.config.wind_turbulence = 0.55;
    flag.config.seed = 7;

    // Pemanasan simulasi 2 detik agar frame pertama sudah berkibar.
    for _ in 0..48 {
        cape.step(1.0 / FPS as f32);
        flag.step(1.0 / FPS as f32);
    }

    let mut cape_mesh = Mesh3D {
        positions: Vec::new(), indices: Vec::new(), face_colors: Vec::new(),
        uvs: Vec::new(), normals: Vec::new(), vertex_ao: Vec::new(), face_materials: Vec::new(),
};
    let mut flag_mesh = cape_mesh.clone();

    let quality = Quality3D {
        threads: 2,
        fxaa: true,
        shadows: Some(Shadow3D { size: 1024, extent: 9.0, strength: 0.5, bias: 0.05 }),
        hemisphere: Some((rgb(150, 180, 225), rgb(96, 82, 62))),
        point_lights: vec![PointLight3D {
            position: Vec3::new(-2.2, 3.2, 2.5),
            color: rgb(255, 196, 120),
            radius: 7.0,
            intensity: 0.55,
        }],
        ..Default::default()
    };

    let frames_dir = out_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    let mut solver_ms = 0.0f64;
    let mut render_ms = 0.0f64;
    // Bukti grounding: deviasi sol stance dari y=0, rentang
    // hip_y terkunci, lift swing maks, opacity shadow min.
    let mut stance_sole_dev_max = 0.0f32;
    let mut hip_y_min = f32::MAX;
    let mut hip_y_max = f32::MIN;
    let mut swing_lift_max = 0.0f32;
    let mut shadow_opacity_min = 1.0f32;
    let key_frames = [0u32, 24, 48, 72, 95];

    for frame in 0..FRAMES {
        let t = frame as f32 / FPS as f32;
        // Hero berlari di tempat, foot-locked (kritik Gemini):
        // bob TIDAK lagi mengangkat seluruh hero. Kaki stance
        // menapak sol y=0, hip_y dikunci dari jangkauan kaki
        // stance (foot_locked_leg), bob diserap tekukan lutut;
        // badan atas mengikuti hip_y terkunci itu.
        let sway = (t * 4.5).sin() * 0.05;
        let feet = [
            gait_foot(t, -0.18, 0.0),
            gait_foot(t, 0.18, 0.5),
        ];
        let bob = 0.032 * (0.5 + 0.5 * (t / 0.72 * std::f32::consts::TAU * 2.0).sin());
        let desired_hip_y = 1.03 + bob;
        let bend_dir = Vec3::new(0.0, 0.0, 1.0);
        // Hip_y aktual = yang paling ketat dari kaki stance.
        let mut hip_y = desired_hip_y;
        for (i, foot) in feet.iter().enumerate() {
            if foot.stance {
                let hip_x = if i == 0 { -0.18 } else { 0.18 };
                let locked = foot_locked_leg(
                    Vec3::new(hip_x, desired_hip_y, 0.0),
                    foot.ankle,
                    UPPER_LEN,
                    LOWER_LEN,
                    bend_dir,
                );
                hip_y = hip_y.min(locked.hip.y);
                stance_sole_dev_max =
                    stance_sole_dev_max.max((foot.ankle.y - ANKLE_Y).abs());
            }
            swing_lift_max = swing_lift_max.max(foot.lift);
        }
        hip_y_min = hip_y_min.min(hip_y);
        hip_y_max = hip_y_max.max(hip_y);
        let legs: Vec<_> = feet
            .iter()
            .enumerate()
            .map(|(i, foot)| {
                let hip_x = if i == 0 { -0.18 } else { 0.18 };
                foot_locked_leg(
                    Vec3::new(hip_x, hip_y, 0.0),
                    foot.ankle,
                    UPPER_LEN,
                    LOWER_LEN,
                    bend_dir,
                )
            })
            .collect();
        // Badan atas nominal hip 1,06: offset mengikuti hip_y.
        let hero_y = hip_y - 1.06;
        // Hero ber-yaw -52 derajat (lari ke kiri kamera): cape
        // tertinggal ke kanan dan logo terbaca dari belakang-samping.
        let hero_yaw = -65.0f32;
        let rot_y = Mat4::rotation_y(hero_yaw);
        let shoulder_pts: Vec<Vec3> = (0..cape.cols())
            .map(|i| {
                let u = i as f32 / (cape.cols() - 1) as f32;
                let local = Vec3::new(
                    -0.58 + 1.16 * u,
                    shoulder_y + (u - 0.5) * sway * 0.6,
                    -0.42,
                );
                rot_y.transform_point(local) + Vec3::new(-0.35 + sway, hero_y, 0.0)
            })
            .collect();
        cape.set_anchor_row(0, &shoulder_pts);

        let s0 = Instant::now();
        cape.step(1.0 / FPS as f32);
        flag.step(1.0 / FPS as f32);
        cape.write_mesh(&mut cape_mesh, rgb(255, 255, 255));
        flag.write_mesh(&mut flag_mesh, rgb(255, 255, 255));
        solver_ms += s0.elapsed().as_secs_f64() * 1000.0;

        // Kamera dolly-orbit halus.
        let yaw = -22.0 + 12.0 * (frame as f32 / (FRAMES - 1) as f32);
        let cam = Camera3D::orbit(Vec3::new(-0.2, 1.85, -0.4), 7.4, yaw, 5.0).with_fov(48.0);
        let mut scene = Scene3D::new(cam);
        scene.light = Light3D {
            direction: Vec3::new(-0.55, 0.85, 0.65),
            color: rgb(255, 238, 210),
            ambient: 0.38,
        };
        scene.background = None;
        scene.fog = Some(Fog3D { color: rgb(168, 186, 214), start: 11.0, end: 24.0 });
        scene.outline = 0.25;

        let mut objects: Vec<StyledObject3D> = Vec::new();
        objects.push(
            StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0, 0.0, -2.0)))
                // Ground checker halus 8% + fade fog (Gemini):
                // tanah tidak lagi mendominasi bawah frame.
                .with_material(Material3D { texture_strength: 0.85, ..Material3D::ground_checker(1.1) }),
        );
        // Contact shadow per kaki (contact_shadow_params
        // Gemini): kaki stance bayangannya pekat dan rapat di
        // bawah sol; kaki swing makin terangkat makin pudar
        // dan melebar, falloff kuadratik dari lift-nya.
        for foot in &feet {
            let params = contact_shadow_params(foot.lift, 0.95, 0.34);
            shadow_opacity_min = shadow_opacity_min.min(params.opacity);
            let ground_local = Vec3::new(foot.ankle.x, 0.0, foot.ankle.z + 0.07);
            let ground_world =
                rot_y.transform_point(ground_local) + Vec3::new(-0.35 + sway, 0.015, 0.0);
            objects.push(
                StyledObject3D::new(Object3D::new(
                    &contact_shadow,
                    Transform3D::at(ground_world.x, ground_world.y, ground_world.z)
                        .rotated(0.0, hero_yaw, 0.0)
                        .scaled(params.radius * 0.85, 1.0, params.radius * 1.35),
                ))
                .with_material(Material3D::contact_shadow(params.opacity)),
            );
        }
        // Dinding lengkung di belakang (pusat silinder di z=-8.6,
        // muka depan di z=-3.4) + teks patch sepusat.
        objects.push(
            StyledObject3D::new(Object3D::new(&wall, Transform3D::at(0.0, 2.3, -8.6)))
                .with_material(Material3D::default().smooth()),
        );
        objects.push(wall_text.styled(Transform3D::at(0.0, 3.42, -8.6)));
        // Pilar kanan + papan datar.
        objects.push(StyledObject3D::new(Object3D::new(
            &pillar,
            Transform3D::at(2.20, 1.7, -3.0),
        )));
        objects.push(StyledObject3D::new(Object3D::new(
            &pillar_cap,
            Transform3D::at(2.20, 3.5, -3.0),
        )));
        objects.push(sign.styled(
            Transform3D::at(2.20, 2.55, -2.56).rotated(0.0, -8.0, 0.0),
        ));
        // Tiang + bendera kain.
        objects.push(
            StyledObject3D::new(Object3D::new(&pole, Transform3D::at(-1.95, 1.8, -2.2)))
                .with_material(Material3D::default().smooth()),
        );
        objects.push(
            StyledObject3D::new(Object3D::new(&flag_mesh, Transform3D::identity()))
                .with_material(Material3D::default().smooth())
                .with_texture(&flag_tex)
                .with_pbr(Pbr3D::cloth()),
        );
        // Hero (offset bob/sway) lalu cape di belakangnya.
        for (mesh, tr, mat) in &hero {
            let mut t2 = *tr;
            t2.position = rot_y.transform_point(tr.position)
                + Vec3::new(-0.35 + sway, hero_y, 0.0);
            t2.rotation_deg.y += hero_yaw;
            objects.push(
                StyledObject3D::new(Object3D::new(mesh, t2)).with_material(*mat),
            );
        }
        // Kaki foot-locked: segmen paha/betis dari IK, sepatu di
        // ankle gait (stance sol y=0 persis, swing terangkat).
        let smooth_mat = Material3D::default().smooth();
        for (leg, foot) in legs.iter().zip(feet.iter()) {
            for (mesh, a, b) in [
                (&thigh_mesh, leg.hip, leg.knee),
                (&shin_mesh, leg.knee, leg.ankle),
            ] {
                let mut tr = limb_transform(a, b);
                tr.position = rot_y.transform_point(tr.position)
                    + Vec3::new(-0.35 + sway, 0.0, 0.0);
                tr.rotation_deg.y += hero_yaw;
                objects.push(
                    StyledObject3D::new(Object3D::new(mesh, tr)).with_material(smooth_mat),
                );
            }
            let knee_world = rot_y.transform_point(leg.knee)
                + Vec3::new(-0.35 + sway, 0.0, 0.0);
            objects.push(
                StyledObject3D::new(Object3D::new(
                    &knee_mesh,
                    Transform3D::at(knee_world.x, knee_world.y, knee_world.z),
                ))
                .with_material(smooth_mat),
            );
            let shoe_local = Vec3::new(
                foot.ankle.x,
                (foot.ankle.y - 0.06).max(0.055),
                foot.ankle.z + 0.07,
            );
            let shoe_world = rot_y.transform_point(shoe_local)
                + Vec3::new(-0.35 + sway, 0.0, 0.0);
            objects.push(StyledObject3D::new(Object3D::new(
                &shoe_mesh,
                Transform3D::at(shoe_world.x, shoe_world.y, shoe_world.z)
                    .rotated(foot.shoe_pitch, hero_yaw, 0.0),
            )));
        }
        objects.push(
            StyledObject3D::new(Object3D::new(&cape_mesh, Transform3D::identity()))
                .with_material(Material3D::default().smooth())
                .with_texture(&cape_tex)
                .with_pbr(Pbr3D::cloth()),
        );

        let r0 = Instant::now();
        let pm = render_scene3d_styled(&scene, &objects, &quality, W, H);
        // Langit gradasi senja di belakang (composite Canvas).
        let mut canvas = Canvas::new(W, H, rgb(126, 162, 205), font.clone());
        canvas.rect_fill(
            0.0, 0.0, W as f32, H as f32,
            vox_engine::Fill::linear(0.0, 0.0, 0.0, H as f32, &[
                (0.0, rgb(92, 132, 196)),
                (0.55, rgb(168, 196, 226)),
                (1.0, rgb(222, 216, 196)),
            ]),
        );
        canvas.image(&pm, W as f32 / 2.0, H as f32 / 2.0, H as f32, 1.0, 1.0, 0.0, false, 1.0);
        render_ms += r0.elapsed().as_secs_f64() * 1000.0;

        canvas
            .pixmap
            .save_png(frames_dir.join(format!("frame-{frame:03}.png")))
            .expect("simpan frame");
        if key_frames.contains(&frame) {
            canvas
                .pixmap
                .save_png(out_dir.join(format!("key-{frame:03}.png")))
                .expect("simpan key frame");
        }
    }

    // Contact sheet 5 key frame sejajar.
    {
        let (kw, kh) = (288u32, 512u32);
        let mut sheet = Canvas::new(kw * 5, kh, rgb(20, 20, 26), font.clone());
        for (i, kf) in key_frames.iter().enumerate() {
            let pm = vox_engine::tiny_skia::Pixmap::load_png(
                out_dir.join(format!("key-{kf:03}.png")),
            )
            .expect("muat key");
            sheet.image(
                &pm,
                kw as f32 * (i as f32 + 0.5),
                kh as f32 / 2.0,
                kh as f32,
                1.0, 1.0, 0.0, false, 1.0,
            );
        }
        sheet.pixmap.save_png(out_dir.join("contact-sheet.png")).unwrap();
    }

    // Video MP4 vertikal via ffmpeg.
    let video = out_dir.join("cloth-text-showcase.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-y", "-framerate", &FPS.to_string(),
            "-i", frames_dir.join("frame-%03d.png").to_str().unwrap(),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart",
            video.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    match status {
        Ok(s) if s.success() => println!("video: {}", video.display()),
        other => println!("ffmpeg gagal: {other:?}"),
    }
    println!(
        "grounding foot-locked: deviasi sol stance maks {stance_sole_dev_max:.6} | hip_y terkunci {hip_y_min:.3}..{hip_y_max:.3} | lift swing maks {swing_lift_max:.3} | opacity shadow min {shadow_opacity_min:.3} (stance 0,950)"
    );
    let (cape_peak, pa, pb) = cape.max_structural_strain_at();
    println!("strain cape terburuk {cape_peak:.3} partikel {pa} (kolom {}, baris {}) - {pb} (kolom {}, baris {})", pa % cape.cols(), pa / cape.cols(), pb % cape.cols(), pb / cape.cols());
    println!(
        "solver+mesh cape24x18+flag22x14: {:.3} ms/frame | render CPU {}x{}: {:.1} ms/frame | strain cape {:.3} (struktural {:.3}) flag {:.3} (struktural {:.3})",
        solver_ms / FRAMES as f64,
        W, H,
        render_ms / FRAMES as f64,
        cape.max_strain(),
        cape.max_structural_strain(),
        flag.max_strain(),
        flag.max_structural_strain(),
    );
}
