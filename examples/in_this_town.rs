//! Demo 3D vox-engine: "in this town..." — cerita kota bloky generik.
//!
//! Semua aset prosedural orisinal (kubus/balok + quad decal gambar sendiri),
//! bukan aset/nama/karakter Roblox maupun tokoh Shorts referensi. Gaya yang
//! diambil hanya grammar formatnya: karakter bloky besar terbaca cepat,
//! kota low-poly, kamera push-in/tracking/orbit, caption word-by-word besar
//! di tengah frame, golden hour, cut per kalimat.
//!
//! Jalankan: cargo run --release --example in_this_town
//! Output: ~/workspace/your_files/vox-engine-3d/in-this-town-demo.mp4
//!         ~/workspace/your_files/vox-engine-3d/in-this-town-poster.png
//! Override: VOX_TOWN_OUT, VOX_TOWN_POSTER, VOX_TOWN_SSAA (default 2),
//!           VOX_TOWN_POSTER_ONLY=1 (poster + still cek, tanpa video).

use std::path::PathBuf;
use vox_engine::scene3d::*;
use vox_engine::tiny_skia::Color;
use vox_engine::*;

const FPS: u32 = 24;
const DUR: f32 = 11.0;
const W: f32 = 1080.0;
const H: f32 = 1920.0;
// Batas shot (detik): push-in depan / tracking belakang / orbit / pull-back.
const SHOT2: f32 = 3.2;
const SHOT3: f32 = 6.4;
const SHOT4: f32 = 9.0;

fn hash(n: u32) -> f32 {
    ((n.wrapping_mul(2654435761) >> 8) as f32 / 16_777_216.0).fract()
}
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}
fn lerp_color(a: (u8, u8, u8), b: (u8, u8, u8), t: f32) -> Color {
    rgb(
        lerp(a.0 as f32, b.0 as f32, t) as u8,
        lerp(a.1 as f32, b.1 as f32, t) as u8,
        lerp(a.2 as f32, b.2 as f32, t) as u8,
    )
}
/// Rotasi offset lokal karakter oleh yaw (sumbu Y).
fn yaw_offset(yaw_deg: f32, o: Vec3) -> Vec3 {
    Mat4::rotation_y(yaw_deg).transform_dir(o)
}

struct Meshes {
    ground: Mesh3D,
    road: Mesh3D,
    sidewalk: Mesh3D,
    dash: Mesh3D,
    crosswalk: Mesh3D,
    building: Mesh3D,
    roof: Mesh3D,
    window: Mesh3D,
    shop_glass: Mesh3D,
    awning: Mesh3D,
    sign: Mesh3D,
    trunk: Mesh3D,
    foliage: Mesh3D,
    foliage_top: Mesh3D,
    pole: Mesh3D,
    lamp_head: Mesh3D,
    cloud: Mesh3D,
    shadow: Mesh3D,
    torso: Mesh3D,
    pocket: Mesh3D,
    head: Mesh3D,
    hair_cap: Mesh3D,
    hair_back: Mesh3D,
    arm: Mesh3D,
    leg: Mesh3D,
    shoe: Mesh3D,
    eye: Mesh3D,
    brow: Mesh3D,
    mouth: Mesh3D,
    car_body: Mesh3D,
    car_top: Mesh3D,
    wheel: Mesh3D,
    headlight: Mesh3D,
}

fn build_meshes() -> Meshes {
    let skin = rgb(246, 198, 152);
    let hoodie = rgb(36, 158, 166);
    let hoodie_dark = rgb(26, 122, 130);
    Meshes {
        ground: Mesh3D::plane_rect(170.0, 190.0, rgb(104, 152, 84)),
        road: Mesh3D::plane_rect(7.0, 160.0, rgb(40, 42, 54)),
        sidewalk: Mesh3D::cuboid(2.2, 0.18, 160.0, [rgb(218, 208, 190); 6]),
        dash: Mesh3D::plane_rect(0.22, 1.6, rgb(248, 210, 100)),
        crosswalk: Mesh3D::plane_rect(0.55, 2.6, rgb(238, 236, 228)),
        building: Mesh3D::cuboid(1.0, 1.0, 1.0, [rgb(255, 255, 255); 6]),
        roof: Mesh3D::cuboid(1.0, 0.34, 1.0, [rgb(255, 255, 255); 6]),
        window: Mesh3D::quad(0.62, 0.86, rgb(255, 255, 255)),
        shop_glass: Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255)),
        awning: Mesh3D::cuboid(1.15, 0.12, 3.2, [rgb(255, 255, 255); 6]),
        sign: Mesh3D::quad(2.6, 0.55, rgb(255, 255, 255)),
        trunk: Mesh3D::cylinder(0.14, 1.15, 10, rgb(112, 80, 54)),
        foliage: Mesh3D::cube_solid(1.22, rgb(76, 142, 78)),
        foliage_top: Mesh3D::cube_solid(0.86, rgb(92, 162, 86)),
        pole: Mesh3D::cylinder(0.075, 3.5, 10, rgb(58, 60, 72)),
        lamp_head: Mesh3D::cube_solid(0.36, rgb(255, 216, 134)),
        cloud: Mesh3D::cuboid(1.0, 0.8, 1.0, [rgb(255, 250, 244); 6]),
        shadow: Mesh3D::plane_rect(1.0, 1.0, rgba(28, 22, 34, 66)),
        // Urutan muka cuboid: [+Z, −Z, +X, −X, +Y, −Y]
        torso: Mesh3D::cuboid(1.16, 1.16, 0.6, [
            rgb(44, 170, 178), hoodie_dark, hoodie, hoodie,
            rgb(58, 184, 190), hoodie_dark,
        ]),
        pocket: Mesh3D::quad(0.62, 0.34, hoodie_dark),
        head: Mesh3D::cube_solid(0.8, skin),
        hair_cap: Mesh3D::cuboid(0.88, 0.34, 0.88, [rgb(98, 62, 40); 6]),
        hair_back: Mesh3D::cuboid(0.88, 0.6, 0.2, [rgb(88, 55, 36); 6]),
        arm: Mesh3D::cuboid(0.42, 1.12, 0.42, [
            hoodie, hoodie_dark, hoodie, hoodie, hoodie, skin,
        ]),
        leg: Mesh3D::cuboid(0.44, 1.12, 0.46, [rgb(68, 82, 134); 6]),
        shoe: Mesh3D::cuboid(0.46, 0.22, 0.68, [rgb(232, 96, 80); 6]),
        eye: Mesh3D::quad(0.11, 0.2, rgb(34, 27, 30)),
        brow: Mesh3D::quad(0.2, 0.05, rgb(70, 44, 30)),
        mouth: Mesh3D::quad(0.27, 0.08, rgb(158, 84, 72)),
        car_body: Mesh3D::cuboid(1.72, 0.56, 3.7, [rgb(255, 255, 255); 6]),
        car_top: Mesh3D::cuboid(1.52, 0.52, 1.95, [rgb(66, 88, 118); 6]),
        wheel: Mesh3D::cylinder(0.26, 0.3, 14, rgb(30, 30, 36)),
        headlight: Mesh3D::quad(0.34, 0.2, rgb(255, 232, 170)),
    }
}

const PASTEL: [(u8, u8, u8); 7] = [
    (244, 196, 162),
    (170, 206, 226),
    (247, 224, 172),
    (198, 222, 192),
    (233, 182, 198),
    (212, 202, 236),
    (250, 214, 188),
];
const ROOFS: [(u8, u8, u8); 4] = [(176, 96, 78), (110, 104, 124), (150, 84, 84), (96, 118, 128)];
const SIGNS: [(u8, u8, u8); 5] = [
    (255, 120, 96),
    (80, 200, 210),
    (255, 205, 84),
    (150, 220, 140),
    (240, 140, 200),
];

/// Posisi karakter (tanah) + yaw + amplitudo jalan per shot.
fn character_state(t: f32) -> (Vec3, f32, f32, f32) {
    // (posisi, yaw_deg, walk_amount 0..1, head_tilt_deg)
    if t < SHOT2 {
        let z = -13.5 + t * 1.5;
        (Vec3::new(4.5, 0.18, z), 0.0, 1.0, 2.0)
    } else if t < SHOT3 {
        let lt = t - SHOT2;
        let z = -8.7 - lt * 1.5;
        (Vec3::new(4.5, 0.18, z), 180.0, 1.0, 3.0)
    } else if t < SHOT4 {
        // Berhenti, menghadap kamera/matahari, menengadah.
        let lt = t - SHOT3;
        let settle = (lt / 0.5).min(1.0);
        (Vec3::new(4.5, 0.18, -13.5), -12.0, 1.0 - settle, lerp(2.0, -14.0, settle))
    } else {
        let lt = t - SHOT4;
        let x = lerp(4.5, 1.4, (lt / 1.2).min(1.0));
        let y = lerp(0.18, 0.02, (lt / 1.2).min(1.0));
        let z = -13.5 - lt * 1.7;
        (Vec3::new(x, y, z), 180.0, 1.0, 0.0)
    }
}

fn camera_state(t: f32, char_pos: Vec3) -> Camera3D {
    let hand = |f: f32, a: f32| (t * f).sin() * a;
    let cam = if t < SHOT2 {
        let p = easing::ease_in_out_cubic((t / SHOT2).clamp(0.0, 1.0));
        let dist = lerp(9.6, 6.9, p);
        Camera3D::new(
            Vec3::new(0.95 + hand(1.7, 0.04), 3.05 + hand(2.3, 0.03), char_pos.z + dist),
            Vec3::new(3.6, 1.9, char_pos.z - 0.6),
        )
    } else if t < SHOT3 {
        let lt = t - SHOT2;
        let p = easing::ease_in_out_cubic((lt / (SHOT3 - SHOT2)).clamp(0.0, 1.0));
        Camera3D::new(
            Vec3::new(lerp(0.6, 2.3, p), 3.15, char_pos.z + 6.8),
            Vec3::new(4.35, 1.7, char_pos.z - 1.2),
        )
    } else if t < SHOT4 {
        let lt = t - SHOT3;
        let p = easing::ease_in_out_cubic((lt / (SHOT4 - SHOT3)).clamp(0.0, 1.0));
        let center = Vec3::new(char_pos.x, 1.85, char_pos.z);
        Camera3D::orbit(center, lerp(7.0, 5.9, p), lerp(-40.0, 32.0, p), lerp(11.0, 17.0, p))
    } else {
        let lt = t - SHOT4;
        let p = easing::ease_out_cubic((lt / (DUR - SHOT4)).clamp(0.0, 1.0));
        Camera3D::new(
            Vec3::new(lerp(2.8, 0.2, p), lerp(3.4, 7.6, p), lerp(-6.2, -0.5, p)),
            Vec3::new(0.7, 1.5, -21.0),
        )
    };
    cam.with_fov(52.0)
}

fn push_character<'a>(
    objs: &mut Vec<Object3D<'a>>,
    m: &'a Meshes,
    t: f32,
    pos: Vec3,
    yaw: f32,
    walk: f32,
    head_tilt: f32,
) {
    // Fase langkah dari jarak tempuh kira-kira; idle sway saat berhenti.
    let phase = t * 7.4;
    let swing = phase.sin() * 27.0 * walk;
    let bob = (phase * 2.0).sin().abs() * 0.055 * walk + (t * 1.9).sin() * 0.012 * (1.0 - walk);
    let roll = phase.sin() * 2.4 * walk;
    let base = Vec3::new(pos.x, pos.y + bob, pos.z);
    let place = |objs: &mut Vec<Object3D<'a>>, mesh: &'a Mesh3D, local: Vec3,
                 rot: Vec3, scale: Vec3, emissive: f32| {
        let world = base + yaw_offset(yaw, local);
        objs.push(
            Object3D::new(
                mesh,
                Transform3D::at(world.x, world.y, world.z)
                    .rotated(rot.x, yaw + rot.y, rot.z)
                    .scaled(scale.x, scale.y, scale.z),
            )
            .with_emissive(emissive),
        );
    };
    let one = Vec3::new(1.0, 1.0, 1.0);

    // Kaki + sepatu (pivot pinggul y=1.12, ayun berlawanan).
    for (dx, s) in [(-0.29f32, swing), (0.29, -swing)] {
        let dir = Mat4::rotation_x(s).transform_dir(Vec3::new(0.0, -0.56, 0.0));
        place(objs, &m.leg, Vec3::new(dx, 1.12, 0.0) + dir, Vec3::new(s, 0.0, 0.0), one, 0.0);
        let foot = Mat4::rotation_x(s).transform_dir(Vec3::new(0.0, -1.04, 0.09));
        place(objs, &m.shoe, Vec3::new(dx, 1.12, 0.0) + foot, Vec3::new(s, 0.0, 0.0), one, 0.0);
    }
    // Torso + kantong hoodie.
    place(objs, &m.torso, Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 0.0, roll), one, 0.0);
    place(objs, &m.pocket, Vec3::new(0.0, 1.42, 0.315), Vec3::new(0.0, 0.0, roll), one, 0.25);
    // Lengan (pivot bahu y=2.2); saat berhenti sedikit terbuka.
    let open = (1.0 - walk) * 13.0;
    for (dx, s, side) in [(-0.8f32, -swing, -1.0f32), (0.8, swing, 1.0)] {
        let idle_sway = (t * 1.9 + side).sin() * 3.0 * (1.0 - walk);
        let dir = Mat4::rotation_x(s + idle_sway)
            .transform_dir(Vec3::new(side * open.to_radians().sin() * 0.56, -0.56, 0.0));
        place(
            objs, &m.arm,
            Vec3::new(dx, 2.2, 0.0) + dir,
            Vec3::new(s + idle_sway, 0.0, side * open),
            one, 0.0,
        );
    }
    // Kepala + rambut + wajah decal datar (mata pill, alis, mulut) gambar sendiri.
    let head_c = Vec3::new(0.0, 2.72, 0.0);
    let tilt = head_tilt + (phase * 2.0).sin() * 1.6 * walk;
    let head_local = |o: Vec3| head_c + Mat4::rotation_x(tilt).transform_dir(o);
    place(objs, &m.head, head_c, Vec3::new(tilt, 0.0, roll * 0.5), one, 0.16);
    place(objs, &m.hair_cap, head_local(Vec3::new(0.0, 0.34, -0.02)),
          Vec3::new(tilt, 0.0, 0.0), one, 0.0);
    place(objs, &m.hair_back, head_local(Vec3::new(0.0, 0.1, -0.37)),
          Vec3::new(tilt, 0.0, 0.0), one, 0.0);
    let blink = if (t / 2.8).fract() > 0.955 { 0.12 } else { 1.0 };
    for dx in [-0.18f32, 0.18] {
        place(objs, &m.eye, head_local(Vec3::new(dx, 0.05, 0.41)),
              Vec3::new(tilt, 0.0, 0.0), Vec3::new(1.0, blink, 1.0), 0.9);
        place(objs, &m.brow, head_local(Vec3::new(dx, 0.11, 0.415)),
              Vec3::new(tilt, 0.0, if dx < 0.0 { 7.0 } else { -7.0 }), one, 0.7);
    }
    let mouth_w = if t >= SHOT3 && t < SHOT4 { 1.35 } else { 1.0 };
    place(objs, &m.mouth, head_local(Vec3::new(0.0, -0.18, 0.41)),
          Vec3::new(tilt, 0.0, 0.0), Vec3::new(mouth_w, 1.0, 1.0), 0.8);
}

fn push_car<'a>(objs: &mut Vec<Object3D<'a>>, m: &'a Meshes, x: f32, z: f32, yaw: f32, tint: Color) {
    let place = |objs: &mut Vec<Object3D<'a>>, mesh: &'a Mesh3D, local: Vec3,
                 emissive: f32, tint: Color| {
        let world = Vec3::new(x, 0.0, z) + yaw_offset(yaw, local);
        objs.push(
            Object3D::new(
                mesh,
                Transform3D::at(world.x, world.y, world.z).rotated(0.0, yaw, 0.0),
            )
            .with_tint(tint)
            .with_emissive(emissive),
        );
    };
    let white = rgb(255, 255, 255);
    place(objs, &m.car_body, Vec3::new(0.0, 0.58, 0.0), 0.0, tint);
    place(objs, &m.car_top, Vec3::new(0.0, 1.1, -0.15), 0.1, white);
    for (dx, dz) in [(-0.8f32, 1.25f32), (0.8, 1.25), (-0.8, -1.25), (0.8, -1.25)] {
        let world = Vec3::new(x, 0.0, z) + yaw_offset(yaw, Vec3::new(dx, 0.27, dz));
        objs.push(Object3D::new(
            &m.wheel,
            Transform3D::at(world.x, world.y, world.z).rotated(0.0, yaw, 90.0),
        ));
    }
    for dx in [-0.55f32, 0.55] {
        place(objs, &m.headlight, Vec3::new(dx, 0.62, 1.87), 0.95, white);
    }
}

fn frame_objects<'a>(m: &'a Meshes, t: f32) -> Vec<Object3D<'a>> {
    let mut objs: Vec<Object3D> = Vec::with_capacity(560);
    let (char_pos, char_yaw, walk, head_tilt) = character_state(t);
    // Mobil: lajur kiri menjauh (−Z), lajur kanan mendekat (+Z), wrap panjang.
    let car_a_z = 16.0 - (t * 7.0 + 30.0) % 96.0;
    let car_b_z = -80.0 + (t * 6.2 + 52.0) % 96.0;

    // Tanah, jalan, trotoar, marka.
    objs.push(Object3D::new(&m.ground, Transform3D::at(0.0, -0.03, -32.0)));
    objs.push(Object3D::new(&m.road, Transform3D::at(0.0, 0.0, -32.0)));
    for side in [-1.0f32, 1.0] {
        objs.push(Object3D::new(&m.sidewalk, Transform3D::at(side * 4.6, 0.09, -32.0)));
    }
    for i in 0..40 {
        objs.push(
            Object3D::new(&m.dash, Transform3D::at(0.0, 0.015, 16.0 - i as f32 * 3.4))
                .with_emissive(0.3),
        );
    }
    for i in 0..6 {
        objs.push(
            Object3D::new(&m.crosswalk, Transform3D::at(-2.9 + i as f32 * 1.16, 0.015, -17.5))
                .with_emissive(0.25),
        );
    }
    // Bayangan blob (transparan, sesudah tanah agar blend di atasnya).
    objs.push(
        Object3D::new(&m.shadow, Transform3D::at(char_pos.x + 0.25, char_pos.y + 0.02, char_pos.z - 0.15)
            .scaled(1.7, 1.0, 1.25))
        .with_emissive(1.0),
    );
    for (cx, cz) in [(-1.8, car_a_z), (1.8, car_b_z)] {
        objs.push(
            Object3D::new(&m.shadow, Transform3D::at(cx + 0.3, 0.02, cz - 0.2)
                .scaled(2.3, 1.0, 4.4))
            .with_emissive(1.0),
        );
    }

    // Gedung pastel dua sisi + toko di lantai dasar + jendela menyala.
    let mut seed = 7u32;
    for side in [-1.0f32, 1.0] {
        for i in 0..15 {
            seed += 1;
            let z = 14.0 - i as f32 * 6.6;
            let h = 4.6 + hash(seed) * 7.6;
            let depth = 4.6 + hash(seed + 100) * 1.4;
            let width = 4.4;
            let x = side * (7.7 + width / 2.0);
            let face_x = side * 7.68;
            let yaw = if side < 0.0 { 90.0 } else { -90.0 };
            let (r, g, b) = PASTEL[(seed as usize) % PASTEL.len()];
            objs.push(
                Object3D::new(
                    &m.building,
                    Transform3D::at(x, h / 2.0, z).scaled(width, h, depth),
                )
                .with_tint(rgb(r, g, b)),
            );
            let (rr, rg, rb) = ROOFS[(seed as usize) % ROOFS.len()];
            objs.push(
                Object3D::new(
                    &m.roof,
                    Transform3D::at(x, h + 0.17, z).scaled(width + 0.45, 1.0, depth + 0.45),
                )
                .with_tint(rgb(rr, rg, rb)),
            );
            // Lantai dasar toko: kaca + awning miring + papan warna.
            if hash(seed + 200) > 0.3 {
                objs.push(
                    Object3D::new(
                        &m.shop_glass,
                        Transform3D::at(face_x, 1.25, z).rotated(0.0, yaw, 0.0)
                            .scaled(depth * 0.72, 2.1, 1.0),
                    )
                    .with_tint(rgb(96, 150, 158))
                    .with_emissive(0.55),
                );
                let (sr, sg, sb) = SIGNS[(seed as usize) % SIGNS.len()];
                objs.push(
                    Object3D::new(
                        &m.sign,
                        Transform3D::at(face_x - side * 0.04, 2.85, z).rotated(0.0, yaw, 0.0),
                    )
                    .with_tint(rgb(sr, sg, sb))
                    .with_emissive(0.7),
                );
                objs.push(
                    Object3D::new(
                        &m.awning,
                        Transform3D::at(face_x - side * 0.55, 2.42, z)
                            .rotated(0.0, 0.0, side * 20.0),
                    )
                    .with_tint(rgb(sr, sg, sb)),
                );
            }
            // Jendela grid di muka jalan.
            let floors = ((h - 3.2) / 1.75).max(0.0) as i32;
            for fl in 0..floors {
                for col in 0..3 {
                    seed += 1;
                    let lit = hash(seed) > 0.42;
                    let wz = z - depth / 2.0 + 1.0 + col as f32 * ((depth - 2.0) / 2.0);
                    let wy = 3.9 + fl as f32 * 1.75;
                    if wy > h - 0.65 {
                        continue;
                    }
                    objs.push(
                        Object3D::new(
                            &m.window,
                            Transform3D::at(face_x, wy, wz).rotated(0.0, yaw, 0.0),
                        )
                        .with_tint(if lit { rgb(255, 206, 122) } else { rgb(92, 112, 138) })
                        .with_emissive(if lit { 0.88 } else { 0.22 }),
                    );
                }
            }
            // Pohon di strip rumput, lampu di tepi trotoar luar.
            if i % 2 == 0 {
                let tx = side * 6.55;
                objs.push(Object3D::new(&m.trunk, Transform3D::at(tx, 0.58, z + 2.6)));
                objs.push(Object3D::new(
                    &m.foliage,
                    Transform3D::at(tx, 1.85, z + 2.6).rotated(0.0, hash(seed) * 50.0, 0.0),
                ));
                objs.push(Object3D::new(
                    &m.foliage_top,
                    Transform3D::at(tx, 2.75, z + 2.6).rotated(0.0, 30.0, 0.0),
                ));
            } else {
                let lx = side * 5.45;
                objs.push(Object3D::new(&m.pole, Transform3D::at(lx, 1.93, z + 2.6)));
                objs.push(
                    Object3D::new(&m.lamp_head, Transform3D::at(lx, 3.82, z + 2.6))
                        .with_emissive(0.95),
                );
            }
        }
    }

    // Awan balok jauh, drift pelan.
    for i in 0..7 {
        let cx = -34.0 + i as f32 * 11.0 + (t * 0.35 + i as f32 * 3.0) % 6.0;
        let cy = 17.0 + hash(i * 31 + 5) * 7.0;
        let cz = -46.0 - hash(i * 17 + 3) * 30.0;
        let s = 5.0 + hash(i * 13 + 9) * 5.0;
        objs.push(
            Object3D::new(&m.cloud, Transform3D::at(cx, cy, cz).scaled(s, 1.5, s * 0.55))
                .with_emissive(0.85),
        );
        objs.push(
            Object3D::new(&m.cloud, Transform3D::at(cx + s * 0.32, cy + 0.8, cz)
                .scaled(s * 0.6, 1.4, s * 0.45))
            .with_emissive(0.85),
        );
    }

    push_car(&mut objs, m, -1.8, car_a_z, 180.0, rgb(216, 88, 72));
    push_car(&mut objs, m, 1.8, car_b_z, 0.0, rgb(84, 140, 205));
    push_character(&mut objs, m, t, char_pos, char_yaw, walk, head_tilt);
    objs
}

fn draw_frame(m: &Meshes, ssaa: u32, t: f32, c: &mut Canvas) {
    // Langit golden hour 2D di belakang scene transparan; makin sore
    // makin dalam warnanya mengikuti t global.
    let dusk = (t / DUR).clamp(0.0, 1.0);
    c.rect_fill(0.0, 0.0, W, H, Fill::linear(0.0, 0.0, 0.0, H, &[
        (0.0, lerp_color((118, 164, 222), (92, 112, 186), dusk)),
        (0.45, lerp_color((248, 198, 150), (246, 166, 122), dusk)),
        (0.72, lerp_color((255, 214, 160), (252, 182, 128), dusk)),
        (1.0, lerp_color((240, 190, 140), (226, 156, 116), dusk)),
    ]));
    // Matahari: kanan atas di shot dekat, tengah horizon di pull-back.
    let (sun_x, sun_y, sun_r) = if t < SHOT4 {
        (W * 0.8, H * 0.27, 150.0)
    } else {
        (W * 0.5, H * 0.295, 235.0)
    };
    c.radial_light(sun_x, sun_y, sun_r * 2.6, rgba(255, 196, 120, 120), 0.85);
    c.circle(sun_x, sun_y, sun_r * 0.42, rgba(255, 238, 196, 235));

    let (char_pos, ..) = character_state(t);
    let mut scene = Scene3D::new(camera_state(t, char_pos));
    scene.light = Light3D {
        direction: Vec3::new(-0.55, 0.62, 0.38),
        color: lerp_color((255, 226, 190), (255, 206, 156), dusk),
        ambient: lerp(0.57, 0.5, dusk),
    };
    scene.ssaa = ssaa;
    scene.fog = Some(Fog3D { color: rgb(248, 198, 152), start: 24.0, end: 82.0 });
    scene.outline = 0.3;
    let objs = frame_objects(m, t);
    c.draw_scene3d(&scene, (0.0, 0.0, W, H), &objs);

    // Wash hangat tipis + vignette (finishing 2D di atas 3D).
    c.rect_fill(0.0, 0.0, W, H, rgba(255, 158, 84, 10));
    c.vignette(0.22, rgb(40, 24, 30));

    // Caption word-by-word besar di tengah frame, satu kalimat per shot.
    let style = CaptionStyle {
        size: 80.0,
        active: rgb(26, 22, 30),
        inactive: rgb(255, 255, 255),
        outline_w: 5.5,
        outline_color: rgba(16, 12, 20, 215),
        chip: Some(rgb(255, 210, 64)),
        max_width: Some(W * 0.9),
        respect_safe_zone: false,
        line_gap: 1.32,
    };
    let (text, start, per) = if t < SHOT2 {
        ("in this town...", 0.3, 0.62)
    } else if t < SHOT3 {
        ("everyone walks the same way home.", SHOT2 + 0.25, 0.42)
    } else if t < SHOT4 {
        ("except me. I take the long way.", SHOT3 + 0.25, 0.32)
    } else {
        ("and somehow, the town lets me.", SHOT4 + 0.25, 0.28)
    };
    let words = caption_words(text, start, per);
    c.karaoke_caption(&words, t, W / 2.0, H * 0.665, &style);

    // Tag penutup kecil, fade-in di shot terakhir.
    if t > DUR - 1.1 {
        let a = ((t - (DUR - 1.1)) / 0.7).clamp(0.0, 1.0);
        c.group("tag", a, |c| {
            c.text_center_styled(W / 2.0, H * 0.885, "vox-engine 3D · software renderer",
                                 38.0, rgb(255, 250, 240), 6.0, rgba(16, 10, 18, 225));
        });
    }
}

/// Arpeggio piano-ish sintesis (sine + harmonik, decay) di atas pad lembut:
/// C – Am – F – G, fade-out di detik terakhir. Pola sama dengan demo_v035.
fn synth_wav(path: &PathBuf) {
    let sr = 22050u32;
    let n = (DUR * sr as f32) as usize;
    // (root, [nada arpeggio]) per bar 2,75 dtk.
    let chords: [(f32, [f32; 4]); 4] = [
        (130.81, [261.63, 329.63, 392.0, 493.88]), // C  (C E G B)
        (110.0, [220.0, 261.63, 329.63, 392.0]),   // Am (A C E G)
        (87.31, [174.61, 220.0, 261.63, 329.63]),  // F  (F A C E)
        (98.0, [196.0, 246.94, 293.66, 392.0]),    // G  (G B D G)
    ];
    let pattern = [0usize, 1, 2, 3, 2, 1, 2, 3];
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let bar = ((t / 2.75) as usize).min(3);
        let (root, notes) = chords[bar];
        let step = (t / 0.34375) as usize; // nada kedelapan
        let f = notes[pattern[step % pattern.len()]];
        let lt = t - step as f32 * 0.34375;
        let env = (-lt * 5.5).exp();
        let arp = 0.30 * env
            * ((std::f32::consts::TAU * f * t).sin()
                + 0.35 * (std::f32::consts::TAU * f * 2.0 * t).sin());
        let pad = 0.07 * (std::f32::consts::TAU * root * t).sin()
            + 0.045 * (std::f32::consts::TAU * root * 1.5 * t).sin();
        let fade = if t > DUR - 1.0 { (DUR - t).max(0.0) } else { 1.0 };
        let v = ((arp + pad) * fade).clamp(-1.0, 1.0);
        data.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
    }
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).expect("tulis wav demo");
}

fn main() {
    let home = PathBuf::from(std::env::var("HOME").unwrap());
    let out = std::env::var("VOX_TOWN_OUT").map(PathBuf::from).unwrap_or_else(|_| {
        home.join("workspace/your_files/vox-engine-3d/in-this-town-demo.mp4")
    });
    let poster = std::env::var("VOX_TOWN_POSTER").map(PathBuf::from).unwrap_or_else(|_| {
        home.join("workspace/your_files/vox-engine-3d/in-this-town-poster.png")
    });
    let ssaa: u32 = std::env::var("VOX_TOWN_SSAA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::create_dir_all(poster.parent().unwrap()).unwrap();

    let meshes = build_meshes();
    let assets = Assets::load(
        &PathBuf::from("."),
        &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    let cfg = VideoConfig {
        width: W as u32,
        height: H as u32,
        fps: FPS,
        duration_in_frames: (DUR * FPS as f32) as u32,
    };
    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        draw_frame(&meshes, ssaa, ctx.time(), c);
    };

    // Poster dari shot push-in (caption "town..." aktif).
    render_still(cfg, (1.95 * FPS as f32) as u32, &assets, rgb(0, 0, 0), &comp, &poster);
    println!("poster -> {}", poster.display());

    if std::env::var("VOX_TOWN_POSTER_ONLY").is_ok() {
        for (name, t) in [("check-shot2", 5.0f32), ("check-shot3", 7.7), ("check-shot4", 10.2)] {
            let p = poster.with_file_name(format!("{name}.png"));
            render_still(cfg, (t * FPS as f32) as u32, &assets, rgb(0, 0, 0), &comp, &p);
            println!("still {name} t={t} -> {}", p.display());
        }
        return;
    }

    let wav = std::env::temp_dir().join("vox-in-this-town.wav");
    synth_wav(&wav);
    let opts = RenderOpts { out: out.clone(), audio_files: vec![wav], threads: 4, crf: 19 };
    let elapsed = render_video(cfg, &assets, rgb(0, 0, 0), &comp, &opts);
    println!(
        "in_this_town -> {} ({:.1}s render, {} frame {}x{} @{}fps, ssaa{})",
        out.display(),
        elapsed.as_secs_f32(),
        cfg.duration_in_frames,
        cfg.width,
        cfg.height,
        cfg.fps,
        ssaa
    );
}
