//! Demo 3D vox-engine v0.4.1: "in this town..." dengan kerumunan warga
//! dari preset `cast` (36 preset generik + colourway + auto).
//!
//! Semua karakter prosedural orisinal, bukan aset/nama/wajah Roblox.
//! Jalankan: cargo run --release --example in_this_town_crowd
//! Output: ~/workspace/your_files/vox-engine-3d/in-this-town-crowd.mp4
//! Override: VOX_CROWD_OUT, VOX_CROWD_POSTER, VOX_CROWD_SSAA (default 1),
//!           VOX_CROWD_POSTER_ONLY=1.

use std::path::PathBuf;
use vox_engine::cast::*;
use vox_engine::scene3d::*;
use vox_engine::tiny_skia::Color;
use vox_engine::*;

const FPS: u32 = 24;
const DUR: f32 = 12.0;
const W: f32 = 1080.0;
const H: f32 = 1920.0;
const SHOT2: f32 = 3.4;
const SHOT3: f32 = 6.8;
const SHOT4: f32 = 9.4;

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

struct Town {
    ground: Mesh3D, road: Mesh3D, sidewalk: Mesh3D, dash: Mesh3D,
    building: Mesh3D, roof: Mesh3D, window: Mesh3D, shop_glass: Mesh3D,
    sign: Mesh3D, trunk: Mesh3D, foliage: Mesh3D, pole: Mesh3D,
    lamp_head: Mesh3D, cloud: Mesh3D, shadow: Mesh3D,
    car_body: Mesh3D, car_top: Mesh3D, wheel: Mesh3D,
}
fn build_town() -> Town {
    let w = [rgb(255, 255, 255); 6];
    Town {
        ground: Mesh3D::plane_rect(170.0, 190.0, rgb(104, 152, 84)),
        road: Mesh3D::plane_rect(7.0, 160.0, rgb(40, 42, 54)),
        sidewalk: Mesh3D::cuboid(2.2, 0.18, 160.0, [rgb(218, 208, 190); 6]),
        dash: Mesh3D::plane_rect(0.22, 1.6, rgb(248, 210, 100)),
        building: Mesh3D::cuboid(1.0, 1.0, 1.0, w),
        roof: Mesh3D::cuboid(1.0, 0.34, 1.0, w),
        window: Mesh3D::quad(0.62, 0.86, rgb(255, 255, 255)),
        shop_glass: Mesh3D::quad(1.0, 1.0, rgb(255, 255, 255)),
        sign: Mesh3D::quad(2.6, 0.55, rgb(255, 255, 255)),
        trunk: Mesh3D::cylinder(0.14, 1.15, 10, rgb(112, 80, 54)),
        foliage: Mesh3D::cube_solid(1.22, rgb(76, 142, 78)),
        pole: Mesh3D::cylinder(0.075, 3.5, 10, rgb(58, 60, 72)),
        lamp_head: Mesh3D::cube_solid(0.36, rgb(255, 216, 134)),
        cloud: Mesh3D::cuboid(1.0, 0.8, 1.0, [rgb(255, 250, 244); 6]),
        shadow: Mesh3D::plane_rect(1.0, 1.0, rgba(28, 22, 34, 66)),
        car_body: Mesh3D::cuboid(1.72, 0.56, 3.7, w),
        car_top: Mesh3D::cuboid(1.52, 0.52, 1.95, [rgb(66, 88, 118); 6]),
        wheel: Mesh3D::cylinder(0.26, 0.3, 14, rgb(30, 30, 36)),
    }
}
const PASTEL: [(u8, u8, u8); 7] = [
    (244,196,162),(170,206,226),(247,224,172),(198,222,192),
    (233,182,198),(212,202,236),(250,214,188),
];
const ROOFS: [(u8, u8, u8); 4] = [(176,96,78),(110,104,124),(150,84,84),(96,118,128)];
const SIGNS: [(u8, u8, u8); 5] = [
    (255,120,96),(80,200,210),(255,205,84),(150,220,140),(240,140,200),
];

/// Warga bernama yang tampil: preset + colourway, lajur trotoar,
/// arah, kecepatan, offset awal. Hero terpisah di tengah jalan.
struct Citizen {
    preset: CharacterPreset,
    x: f32,
    dir: f32, // +1 ke +Z (mendekat kamera awal), -1 menjauh
    speed: f32,
    z0: f32,
    phase: f32,
}
fn citizens() -> Vec<Citizen> {
    let named: [(&str, u32); 18] = [
        ("farmer",1),("chef",1),("student_girl",1),("skater",1),
        ("grandma",1),("delivery_rider",1),("ninja",1),("cat_kid",1),
        ("office_worker",1),("baller",1),("wizard",1),("gamer",1),
        ("nurse",1),("cowboy",1),("princess",1),("robot",1),
        ("farmer",2),("skater",3),
    ];
    let mut v = Vec::new();
    for (i, (id, cw)) in named.iter().enumerate() {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        v.push(Citizen {
            preset: preset(id).unwrap().colourway(*cw),
            x: side * (3.95 + hash(i as u32 * 7 + 1) * 0.75),
            dir: if i % 3 == 0 { -1.0 } else { 1.0 },
            speed: 1.05 + hash(i as u32 * 13 + 2) * 0.65,
            z0: -38.0 + i as f32 * 2.05,
            phase: i as f32 * 1.37,
        });
    }
    // Warga auto mengisi celah kerumunan.
    for i in 0..10u32 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        v.push(Citizen {
            preset: auto(100 + i * 17),
            x: side * (4.0 + hash(i * 19 + 3) * 1.0),
            dir: if i % 2 == 0 { 1.0 } else { -1.0 },
            speed: 0.95 + hash(i * 23 + 4) * 0.6,
            z0: -30.0 + i as f32 * 4.1,
            phase: 20.0 + i as f32 * 2.11,
        });
    }
    v
}

fn wrap_z(z: f32) -> f32 {
    // Rentang jalan terlihat -46..14.
    -46.0 + (z + 46.0).rem_euclid(60.0)
}

/// Hero: jalan di tengah zebra cross menuju kamera, berhenti saat
/// kerumunan lewat, lalu lanjut.
fn hero_state(t: f32) -> (Vec3, f32, f32) {
    if t < SHOT3 {
        (Vec3::new(0.0, 0.02, -19.0 + t * 1.55), 0.0, 1.0)
    } else if t < SHOT4 {
        let lt = t - SHOT3;
        let settle = (lt / 0.45).min(1.0);
        (Vec3::new(0.0, 0.02, -8.46), (lt * 9.0).sin() * 14.0 * settle, 1.0 - settle)
    } else {
        let lt = t - SHOT4;
        (Vec3::new(lerp(0.0, 1.6, (lt / 1.4).min(1.0)), 0.02, -8.46 + lt * 1.7), 18.0, 1.0)
    }
}

fn camera_state(t: f32, hero: Vec3) -> Camera3D {
    let hand = |f: f32, a: f32| (t * f).sin() * a;
    let cam = if t < SHOT2 {
        // Wide jalan penuh warga, push-in pelan.
        let p = easing::ease_in_out_cubic((t / SHOT2).clamp(0.0, 1.0));
        Camera3D::new(
            Vec3::new(hand(1.5, 0.05), lerp(4.6, 3.6, p), lerp(7.5, 3.5, p)),
            Vec3::new(0.0, 1.8, -14.0),
        )
    } else if t < SHOT3 {
        // Tracking mundur di depan hero, warga mengalir di sisi.
        Camera3D::new(
            Vec3::new(2.6 + hand(1.7, 0.04), 3.1, hero.z + 7.6),
            Vec3::new(-0.4, 1.75, hero.z - 1.0),
        )
    } else if t < SHOT4 {
        // Orbit hero yang berhenti; kerumunan terus lewat.
        let lt = t - SHOT3;
        let p = easing::ease_in_out_cubic((lt / (SHOT4 - SHOT3)).clamp(0.0, 1.0));
        Camera3D::orbit(
            Vec3::new(hero.x, 1.85, hero.z),
            lerp(7.2, 5.8, p),
            lerp(-38.0, 34.0, p),
            lerp(10.0, 16.0, p),
        )
    } else {
        // Pull-back naik: kota + semua warga.
        let lt = t - SHOT4;
        let p = easing::ease_out_cubic((lt / (DUR - SHOT4)).clamp(0.0, 1.0));
        Camera3D::new(
            Vec3::new(lerp(2.4, 0.0, p), lerp(3.6, 8.4, p), lerp(0.5, 6.5, p)),
            Vec3::new(0.4, 1.4, -20.0),
        )
    };
    cam.with_fov(52.0)
}

fn frame_objects<'a>(town: &'a Town, cast: &'a CastMeshes, crowd: &[Citizen], t: f32) -> Vec<Object3D<'a>> {
    let mut objs: Vec<Object3D> = Vec::with_capacity(900);
    let (hero_pos, hero_yaw, hero_walk) = hero_state(t);
    let car_a_z = 16.0 - (t * 7.0 + 30.0) % 96.0;
    let car_b_z = -80.0 + (t * 6.2 + 52.0) % 96.0;

    objs.push(Object3D::new(&town.ground, Transform3D::at(0.0, -0.03, -32.0)));
    objs.push(Object3D::new(&town.road, Transform3D::at(0.0, 0.0, -32.0)));
    for side in [-1.0f32, 1.0] {
        objs.push(Object3D::new(&town.sidewalk, Transform3D::at(side * 4.6, 0.09, -32.0)));
    }
    for i in 0..40 {
        objs.push(Object3D::new(&town.dash, Transform3D::at(0.0, 0.015, 16.0 - i as f32 * 3.4)).with_emissive(0.3));
    }
    for i in 0..6 {
        objs.push(Object3D::new(&town.dash, Transform3D::at(-2.9 + i as f32 * 1.16, 0.015, -17.5)
            .scaled(2.5, 1.0, 1.6)).with_emissive(0.25));
    }
    // Bayangan blob hero + warga dekat.
    objs.push(Object3D::new(&town.shadow, Transform3D::at(hero_pos.x + 0.25, 0.04, hero_pos.z - 0.15)
        .scaled(1.7, 1.0, 1.25)).with_emissive(1.0));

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
            objs.push(Object3D::new(&town.building,
                Transform3D::at(x, h / 2.0, z).scaled(width, h, depth)).with_tint(rgb(r, g, b)));
            let (rr, rg, rb) = ROOFS[(seed as usize) % ROOFS.len()];
            objs.push(Object3D::new(&town.roof,
                Transform3D::at(x, h + 0.17, z).scaled(width + 0.45, 1.0, depth + 0.45))
                .with_tint(rgb(rr, rg, rb)));
            if hash(seed + 200) > 0.3 {
                objs.push(Object3D::new(&town.shop_glass,
                    Transform3D::at(face_x, 1.25, z).rotated(0.0, yaw, 0.0)
                        .scaled(depth * 0.72, 2.1, 1.0))
                    .with_tint(rgb(96, 150, 158)).with_emissive(0.55));
                let (sr, sg, sb) = SIGNS[(seed as usize) % SIGNS.len()];
                objs.push(Object3D::new(&town.sign,
                    Transform3D::at(face_x - side * 0.04, 2.85, z).rotated(0.0, yaw, 0.0))
                    .with_tint(rgb(sr, sg, sb)).with_emissive(0.7));
            }
            let floors = ((h - 3.2) / 1.75).max(0.0) as i32;
            for fl in 0..floors {
                for col in 0..3 {
                    seed += 1;
                    let lit = hash(seed) > 0.42;
                    let wz = z - depth / 2.0 + 1.0 + col as f32 * ((depth - 2.0) / 2.0);
                    let wy = 3.9 + fl as f32 * 1.75;
                    if wy > h - 0.65 { continue; }
                    objs.push(Object3D::new(&town.window,
                        Transform3D::at(face_x, wy, wz).rotated(0.0, yaw, 0.0))
                        .with_tint(if lit { rgb(255, 206, 122) } else { rgb(92, 112, 138) })
                        .with_emissive(if lit { 0.88 } else { 0.22 }));
                }
            }
            if i % 2 == 0 {
                let tx = side * 6.55;
                objs.push(Object3D::new(&town.trunk, Transform3D::at(tx, 0.58, z + 2.6)));
                objs.push(Object3D::new(&town.foliage,
                    Transform3D::at(tx, 1.85, z + 2.6).rotated(0.0, hash(seed) * 50.0, 0.0)));
            } else {
                let lx = side * 5.45;
                objs.push(Object3D::new(&town.pole, Transform3D::at(lx, 1.93, z + 2.6)));
                objs.push(Object3D::new(&town.lamp_head, Transform3D::at(lx, 3.82, z + 2.6)).with_emissive(0.95));
            }
        }
    }
    for i in 0..7 {
        let cx = -34.0 + i as f32 * 11.0 + (t * 0.35 + i as f32 * 3.0) % 6.0;
        let cy = 17.0 + hash(i * 31 + 5) * 7.0;
        let cz = -46.0 - hash(i * 17 + 3) * 30.0;
        let s = 5.0 + hash(i * 13 + 9) * 5.0;
        objs.push(Object3D::new(&town.cloud,
            Transform3D::at(cx, cy, cz).scaled(s, 1.5, s * 0.55)).with_emissive(0.85));
    }
    // Mobil sederhana dua arah (jauh dari hero di tengah).
    for (x, z, yaw, tint) in [(-1.8, car_a_z, 180.0, rgb(216, 88, 72)), (1.8, car_b_z, 0.0, rgb(84, 140, 205))] {
        if (z - hero_pos.z).abs() < 7.0 { continue; }
        objs.push(Object3D::new(&town.car_body,
            Transform3D::at(x, 0.58, z).rotated(0.0, yaw, 0.0)).with_tint(tint));
        objs.push(Object3D::new(&town.car_top,
            Transform3D::at(x, 1.1, z).rotated(0.0, yaw, 0.0)));
        for (dx, dz) in [(-0.8f32, 1.25f32), (0.8, 1.25), (-0.8, -1.25), (0.8, -1.25)] {
            let off = Mat4::rotation_y(yaw).transform_dir(Vec3::new(dx, 0.0, dz));
            objs.push(Object3D::new(&town.wheel,
                Transform3D::at(x + off.x, 0.27, z + off.z).rotated(0.0, yaw, 90.0)));
        }
    }

    // Kerumunan warga variasi preset/colourway/auto.
    for cit in crowd {
        let z = wrap_z(cit.z0 + cit.dir * cit.speed * t);
        let yaw = if cit.dir > 0.0 { 0.0 } else { 180.0 };
        if z > -30.0 {
            objs.push(Object3D::new(&town.shadow,
                Transform3D::at(cit.x + 0.22, 0.2, z - 0.13).scaled(1.45, 1.0, 1.1))
                .with_emissive(1.0));
        }
        push_character(&mut objs, cast, &cit.preset,
                       Vec3::new(cit.x, 0.18, z), yaw, t, 1.0, cit.phase, None);
    }
    // Hero menonjol: hoodie teal, wajah berubah per shot.
    let hero = preset("hero_hoodie").unwrap();
    let face = if t < SHOT2 {
        Face::Smile
    } else if t < SHOT3 {
        Face::Surprised
    } else if t < SHOT4 {
        Face::Happy
    } else {
        Face::Grin
    };
    push_character(&mut objs, cast, &hero, hero_pos, hero_yaw, t, hero_walk, 0.0, Some(face));
    objs
}

fn draw_frame(town: &Town, cast: &CastMeshes, crowd: &[Citizen], ssaa: u32, t: f32, c: &mut Canvas) {
    let dusk = (t / DUR).clamp(0.0, 1.0);
    c.rect_fill(0.0, 0.0, W, H, Fill::linear(0.0, 0.0, 0.0, H, &[
        (0.0, lerp_color((118, 164, 222), (92, 112, 186), dusk)),
        (0.45, lerp_color((248, 198, 150), (246, 166, 122), dusk)),
        (0.72, lerp_color((255, 214, 160), (252, 182, 128), dusk)),
        (1.0, lerp_color((240, 190, 140), (226, 156, 116), dusk)),
    ]));
    let (sun_x, sun_y, sun_r) = if t < SHOT4 { (W * 0.8, H * 0.27, 150.0) } else { (W * 0.5, H * 0.295, 235.0) };
    c.radial_light(sun_x, sun_y, sun_r * 2.6, rgba(255, 196, 120, 120), 0.85);
    c.circle(sun_x, sun_y, sun_r * 0.42, rgba(255, 238, 196, 235));

    let (hero_pos, ..) = hero_state(t);
    let mut scene = Scene3D::new(camera_state(t, hero_pos));
    scene.light = Light3D {
        direction: Vec3::new(-0.55, 0.62, 0.38),
        color: lerp_color((255, 226, 190), (255, 206, 156), dusk),
        ambient: lerp(0.57, 0.5, dusk),
    };
    scene.ssaa = ssaa;
    scene.fog = Some(Fog3D { color: rgb(248, 198, 152), start: 24.0, end: 82.0 });
    scene.outline = 0.3;
    let objs = frame_objects(town, cast, crowd, t);
    c.draw_scene3d(&scene, (0.0, 0.0, W, H), &objs);

    c.rect_fill(0.0, 0.0, W, H, rgba(255, 158, 84, 10));
    c.vignette(0.22, rgb(40, 24, 30));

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
        ("nobody here looks the same.", SHOT2 + 0.25, 0.42)
    } else if t < SHOT4 {
        ("every face tells a story.", SHOT3 + 0.25, 0.36)
    } else {
        ("and mine is just beginning.", SHOT4 + 0.25, 0.3)
    };
    let words = caption_words(text, start, per);
    c.karaoke_caption(&words, t, W / 2.0, H * 0.665, &style);

    if t > DUR - 1.1 {
        let a = ((t - (DUR - 1.1)) / 0.7).clamp(0.0, 1.0);
        c.group("tag", a, |c| {
            c.text_center_styled(W / 2.0, H * 0.885, "vox-engine 3D · cast presets",
                                 38.0, rgb(255, 250, 240), 6.0, rgba(16, 10, 18, 225));
        });
    }
}

fn synth_wav(path: &PathBuf) {
    let sr = 22050u32;
    let n = (DUR * sr as f32) as usize;
    let chords: [(f32, [f32; 4]); 4] = [
        (130.81, [261.63, 329.63, 392.0, 493.88]),
        (110.0, [220.0, 261.63, 329.63, 392.0]),
        (87.31, [174.61, 220.0, 261.63, 329.63]),
        (98.0, [196.0, 246.94, 293.66, 392.0]),
    ];
    let pattern = [0usize, 1, 2, 3, 2, 1, 2, 3];
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let bar = ((t / 3.0) as usize).min(3);
        let (root, notes) = chords[bar];
        let step = (t / 0.375) as usize;
        let f = notes[pattern[step % pattern.len()]];
        let lt = t - step as f32 * 0.375;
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
    let out = std::env::var("VOX_CROWD_OUT").map(PathBuf::from).unwrap_or_else(|_| {
        home.join("workspace/your_files/vox-engine-3d/in-this-town-crowd.mp4")
    });
    let poster = std::env::var("VOX_CROWD_POSTER").map(PathBuf::from).unwrap_or_else(|_| {
        home.join("workspace/your_files/vox-engine-3d/in-this-town-crowd-poster.png")
    });
    let ssaa: u32 = std::env::var("VOX_CROWD_SSAA").ok()
        .and_then(|v| v.parse().ok()).unwrap_or(1);
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    std::fs::create_dir_all(poster.parent().unwrap()).unwrap();

    let town = build_town();
    let cast = CastMeshes::new();
    let crowd = citizens();
    println!("warga: {} + hero, preset total {}", crowd.len(), PRESETS.len());
    let assets = Assets::load(
        &PathBuf::from("."),
        &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    let cfg = VideoConfig {
        width: W as u32, height: H as u32, fps: FPS,
        duration_in_frames: (DUR * FPS as f32) as u32,
    };
    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        draw_frame(&town, &cast, &crowd, ssaa, ctx.time(), c);
    };
    render_still(cfg, (2.2 * FPS as f32) as u32, &assets, rgb(0, 0, 0), &comp, &poster);
    println!("poster -> {}", poster.display());
    if std::env::var("VOX_CROWD_POSTER_ONLY").is_ok() {
        for (name, t) in [("crowd-check-shot2", 5.2f32), ("crowd-check-shot3", 8.2), ("crowd-check-shot4", 11.0)] {
            let p = poster.with_file_name(format!("{name}.png"));
            render_still(cfg, (t * FPS as f32) as u32, &assets, rgb(0, 0, 0), &comp, &p);
            println!("still {name} t={t} -> {}", p.display());
        }
        return;
    }
    let wav = std::env::temp_dir().join("vox-in-this-town-crowd.wav");
    synth_wav(&wav);
    let opts = RenderOpts { out: out.clone(), audio_files: vec![wav], threads: 4, crf: 19 };
    let elapsed = render_video(cfg, &assets, rgb(0, 0, 0), &comp, &opts);
    println!("in_this_town_crowd -> {} ({:.1}s render, {} frame {}x{} @{}fps, ssaa{})",
        out.display(), elapsed.as_secs_f32(), cfg.duration_in_frames,
        cfg.width, cfg.height, cfg.fps, ssaa);
}
