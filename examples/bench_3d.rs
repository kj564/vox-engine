//! Benchmark renderer 3D: scene kota bloky (gedung + jendela emissive,
//! jalan, lampu, pohon, karakter, mobil — hitungan objek mirip demo
//! in_this_town) dirender berulang dengan kamera bergerak.
//!
//! Jalankan: cargo run --release --example bench_3d
//! Melaporkan ms/frame murni `render_scene3d_pixmap` (tanpa composite 2D,
//! tanpa encode) untuk 540×960 ssaa1, 1080×1920 ssaa1, dan 1080×1920 ssaa2.

use std::time::Instant;
use vox_engine::scene3d::*;
use vox_engine::*;

fn hash(n: u32) -> f32 {
    // Deterministik, cukup untuk variasi layout bench.
    let x = (n.wrapping_mul(2654435761) >> 8) as f32 / 16_777_216.0;
    x.fract()
}

struct Town {
    ground: Mesh3D,
    road: Mesh3D,
    sidewalk: Mesh3D,
    dash: Mesh3D,
    building: Mesh3D,
    roof: Mesh3D,
    window: Mesh3D,
    trunk: Mesh3D,
    foliage: Mesh3D,
    pole: Mesh3D,
    lamp_head: Mesh3D,
    body: Mesh3D,
    head: Mesh3D,
    limb: Mesh3D,
    car_body: Mesh3D,
    car_top: Mesh3D,
}

fn build_town() -> Town {
    Town {
        ground: Mesh3D::plane_rect(160.0, 180.0, rgb(96, 140, 78)),
        road: Mesh3D::plane_rect(7.0, 150.0, rgb(52, 54, 66)),
        sidewalk: Mesh3D::cuboid(2.2, 0.18, 150.0, [rgb(196, 188, 172); 6]),
        dash: Mesh3D::plane_rect(0.22, 1.6, rgb(245, 205, 90)),
        building: Mesh3D::cuboid(5.0, 1.0, 5.0, [rgb(255, 255, 255); 6]),
        roof: Mesh3D::cuboid(5.4, 0.35, 5.4, [rgb(120, 84, 76); 6]),
        window: Mesh3D::quad(0.62, 0.85, rgb(255, 255, 255)),
        trunk: Mesh3D::cuboid(0.22, 1.1, 0.22, [rgb(110, 78, 52); 6]),
        foliage: Mesh3D::cube_solid(1.25, rgb(74, 138, 76)),
        pole: Mesh3D::cuboid(0.12, 3.4, 0.12, [rgb(60, 62, 72); 6]),
        lamp_head: Mesh3D::cube_solid(0.34, rgb(255, 214, 130)),
        body: Mesh3D::cuboid(1.15, 1.15, 0.58, [rgb(38, 140, 150); 6]),
        head: Mesh3D::cube_solid(0.78, rgb(245, 196, 150)),
        limb: Mesh3D::cuboid(0.42, 1.12, 0.42, [rgb(52, 62, 110); 6]),
        car_body: Mesh3D::cuboid(1.7, 0.55, 3.6, [rgb(214, 84, 70); 6]),
        car_top: Mesh3D::cuboid(1.5, 0.5, 1.9, [rgb(70, 90, 120); 6]),
    }
}

const PASTEL: [(u8, u8, u8); 6] = [
    (244, 194, 160),
    (168, 205, 225),
    (246, 222, 170),
    (196, 220, 190),
    (232, 180, 196),
    (210, 200, 235),
];

fn frame_objects<'a>(t: &'a Town, time: f32) -> Vec<Object3D<'a>> {
    let mut objs: Vec<Object3D> = Vec::with_capacity(420);
    objs.push(Object3D::new(&t.ground, Transform3D::at(0.0, -0.02, -30.0)));
    objs.push(Object3D::new(&t.road, Transform3D::at(0.0, 0.0, -30.0)));
    for side in [-1.0f32, 1.0] {
        objs.push(Object3D::new(&t.sidewalk, Transform3D::at(side * 4.6, 0.09, -30.0)));
    }
    for i in 0..36 {
        objs.push(Object3D::new(&t.dash, Transform3D::at(0.0, 0.015, 14.0 - i as f32 * 3.2)));
    }
    // Gedung dua sisi + jendela menghadap jalan.
    let mut seed = 1u32;
    for side in [-1.0f32, 1.0] {
        for i in 0..14 {
            seed += 1;
            let z = 12.0 - i as f32 * 6.4;
            let h = 4.5 + hash(seed) * 7.5;
            let (r, g, b) = PASTEL[(seed as usize) % PASTEL.len()];
            let x = side * 9.6;
            objs.push(
                Object3D::new(&t.building, Transform3D::at(x, h / 2.0, z).scaled(1.0, h, 1.0))
                    .with_tint(rgb(r, g, b)),
            );
            objs.push(Object3D::new(&t.roof, Transform3D::at(x, h + 0.17, z)));
            let face_x = x - side * 2.53;
            let yaw = if side < 0.0 { 90.0 } else { -90.0 };
            let floors = (h / 1.7) as i32;
            for fl in 0..floors {
                for col in 0..3 {
                    seed += 1;
                    let lit = hash(seed) > 0.45;
                    let wz = z - 1.5 + col as f32 * 1.5;
                    let wy = 1.4 + fl as f32 * 1.7;
                    if wy > h - 0.7 {
                        continue;
                    }
                    objs.push(
                        Object3D::new(
                            &t.window,
                            Transform3D::at(face_x, wy, wz).rotated(0.0, yaw, 0.0),
                        )
                        .with_tint(if lit { rgb(255, 205, 120) } else { rgb(70, 88, 110) })
                        .with_emissive(if lit { 0.85 } else { 0.15 }),
                    );
                }
            }
            // Pohon + lampu bergantian di trotoar.
            if i % 2 == 0 {
                objs.push(Object3D::new(&t.trunk, Transform3D::at(side * 5.3, 0.65, z + 2.4)));
                objs.push(Object3D::new(
                    &t.foliage,
                    Transform3D::at(side * 5.3, 1.85, z + 2.4).rotated(0.0, 24.0, 0.0),
                ));
            } else {
                objs.push(Object3D::new(&t.pole, Transform3D::at(side * 4.0, 1.85, z + 2.4)));
                objs.push(
                    Object3D::new(&t.lamp_head, Transform3D::at(side * 4.0, 3.65, z + 2.4))
                        .with_emissive(0.9),
                );
            }
        }
    }
    // Karakter berjalan + mobil lewat (bergerak mengikuti waktu).
    let cz = -4.0 - time * 1.4;
    let swing = (time * 7.0).sin() * 26.0;
    objs.push(Object3D::new(&t.body, Transform3D::at(3.9, 1.72, cz)));
    objs.push(Object3D::new(&t.head, Transform3D::at(3.9, 2.72, cz)));
    for (dx, s) in [(-0.3f32, swing), (0.3, -swing)] {
        objs.push(Object3D::new(
            &t.limb,
            Transform3D::at(3.9 + dx, 0.58, cz).rotated(s, 180.0, 0.0),
        ));
    }
    let car_z = 10.0 - (time * 7.0) % 70.0;
    objs.push(Object3D::new(&t.car_body, Transform3D::at(-1.8, 0.55, car_z)));
    objs.push(Object3D::new(&t.car_top, Transform3D::at(-1.8, 1.05, car_z)));
    objs
}

fn bench(town: &Town, w: u32, h: u32, ssaa: u32, frames: u32) -> f32 {
    bench_outline(town, w, h, ssaa, frames, 0.0)
}

fn bench_outline(town: &Town, w: u32, h: u32, ssaa: u32, frames: u32, outline: f32) -> f32 {
    // Pemanasan (alokasi pertama, cache CPU).
    let mut total_objects = 0usize;
    for i in 0..3 {
        let time = i as f32 / 24.0;
        let objs = frame_objects(town, time);
        total_objects = objs.len();
        let mut scene = scene_at(time, ssaa);
        scene.outline = outline;
        std::hint::black_box(render_scene3d_pixmap(&scene, &objs, w, h));
    }
    let start = Instant::now();
    for i in 0..frames {
        let time = i as f32 / 24.0;
        let objs = frame_objects(town, time);
        let mut scene = scene_at(time, ssaa);
        scene.outline = outline;
        std::hint::black_box(render_scene3d_pixmap(&scene, &objs, w, h));
    }
    let ms = start.elapsed().as_secs_f32() * 1000.0 / frames as f32;
    println!(
        "bench_3d {w}x{h} ssaa{ssaa} outline{outline}: {ms:.2} ms/frame ({frames} frame, {total_objects} objek, 1 thread)"
    );
    ms
}

fn scene_at(time: f32, ssaa: u32) -> Scene3D {
    let cz = -4.0 - time * 1.4;
    let mut scene = Scene3D::new(
        Camera3D::new(
            Vec3::new(2.6, 2.6, cz + 7.5),
            Vec3::new(3.4, 1.7, cz - 2.0),
        )
        .with_fov(52.0),
    );
    scene.light = Light3D {
        direction: Vec3::new(-0.55, 0.65, 0.35),
        color: rgb(255, 206, 150),
        ambient: 0.48,
    };
    scene.ssaa = ssaa;
    scene.fog = Some(Fog3D { color: rgb(246, 196, 150), start: 26.0, end: 85.0 });
    scene
}

fn main() {
    let town = build_town();
    if std::env::var("VOX_BENCH_PROFILE").is_ok() { profile_matrix(&town); return; }
    bench(&town, 540, 960, 1, 120);
    bench(&town, 1080, 1920, 1, 60);
    bench(&town, 1080, 1920, 2, 24);
    bench_outline(&town, 540, 960, 1, 120, 0.3);
}

// Matriks profil ditambahkan v0.5: dijalankan bila VOX_BENCH_PROFILE=1.
#[allow(dead_code)]
fn profile_matrix(town: &Town) {
    let run = |label: &str, mut scene: Scene3D, extra_alpha: usize, frames: u32| {
        let steam = Mesh3D::quad(1.6, 1.6, rgba(230, 235, 245, 70));
        let mut total = 0usize;
        let start = Instant::now();
        for i in 0..frames {
            let time = i as f32 / 24.0;
            let mut objs = frame_objects(town, time);
            for k in 0..extra_alpha {
                let z = -4.0 - (k % 12) as f32 * 2.2;
                objs.push(Object3D::new(&steam, Transform3D::at((k % 5) as f32 - 2.0, 1.6 + (k % 3) as f32, z)));
            }
            total = objs.len();
            scene.camera = scene_at(time, scene.ssaa).camera;
            std::hint::black_box(render_scene3d_pixmap(&scene, &objs, 1080, 1920));
        }
        println!("profile {label}: {:.2} ms/frame ({} frame, {} objek)", start.elapsed().as_secs_f32()*1000.0/frames as f32, frames, total);
    };
    let base = scene_at(0.0, 1);
    run("base fog ssaa1", base.clone(), 0, 40);
    let mut s = base.clone(); s.fog = None; run("tanpa fog", s, 0, 40);
    let mut s = base.clone(); s.cull_backfaces = false; run("tanpa backface cull", s, 0, 40);
    let mut s = base.clone(); s.outline = 0.3; run("outline 0.3", s, 0, 40);
    run("alpha steam x60", base.clone(), 60, 40);
    run("alpha steam x240", base.clone(), 240, 40);
    let mut s = base.clone(); s.ssaa = 2; run("ssaa2", s, 0, 12);
}
