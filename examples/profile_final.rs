//! Profil breakdown final_quality v0.5.1+ pada scene kota yang sama
//! dengan demo big_update_3d (1080x1920). Tiap varian: pemanasan 3,
//! lalu 5 putaran x 12 frame, dilaporkan median ms/frame + checksum
//! FNV-1a frame terakhir (determinisme antar-varian/thread terlihat).
//! Jalankan: cargo run --release --example profile_final
use vox_engine::scene3d::*;
use vox_engine::*;

fn hash(n: u32) -> f32 {
    let x = (n.wrapping_mul(2654435761) >> 8) as f32 / 16_777_216.0;
    x.fract()
}

struct Town {
    ground: Mesh3D,
    road: Mesh3D,
    sidewalk: Mesh3D,
    building: Mesh3D,
    roof: Mesh3D,
    window: Mesh3D,
    trunk: Mesh3D,
    foliage: Mesh3D,
    pole: Mesh3D,
    lamp: Mesh3D,
    body: Mesh3D,
    head: Mesh3D,
    limb: Mesh3D,
    steam: Mesh3D,
}

fn build() -> Town {
    Town {
        ground: Mesh3D::plane_rect(160.0, 180.0, rgb(70, 95, 62)),
        road: Mesh3D::plane_rect(7.0, 150.0, rgb(46, 48, 60)),
        sidewalk: Mesh3D::cuboid(2.2, 0.18, 150.0, [rgb(170, 162, 148); 6]),
        building: Mesh3D::cuboid(5.0, 1.0, 5.0, [rgb(255, 255, 255); 6]),
        roof: Mesh3D::cuboid(5.4, 0.35, 5.4, [rgb(105, 72, 64); 6]),
        window: Mesh3D::quad(0.62, 0.85, rgb(255, 255, 255)),
        trunk: Mesh3D::cuboid(0.22, 1.1, 0.22, [rgb(95, 66, 44); 6]),
        foliage: Mesh3D::sphere(0.85, 18, 12, rgb(58, 112, 62)),
        pole: Mesh3D::cuboid(0.12, 3.4, 0.12, [rgb(52, 54, 64); 6]),
        lamp: Mesh3D::cube_solid(0.34, rgb(255, 214, 130)),
        body: Mesh3D::cuboid(1.15, 1.15, 0.58, [rgb(38, 140, 150); 6]),
        head: Mesh3D::cube_solid(0.78, rgb(245, 196, 150)),
        limb: Mesh3D::cuboid(0.42, 1.12, 0.42, [rgb(52, 62, 110); 6]),
        steam: Mesh3D::quad(1.0, 1.0, rgba(225, 232, 245, 90)),
    }
}

const PASTEL: [(u8, u8, u8); 6] = [
    (232, 178, 142), (150, 188, 210), (230, 205, 150),
    (176, 208, 172), (214, 172, 190), (192, 184, 222),
];

fn objects<'a>(t: &'a Town, time: f32, styled: bool) -> Vec<StyledObject3D<'a>> {
    let mut objs: Vec<StyledObject3D> = Vec::with_capacity(560);
    let mut push = |o: Object3D<'a>, m: Material3D, bb: bool, objs: &mut Vec<StyledObject3D<'a>>| {
        let so = StyledObject3D::new(o);
        objs.push(if styled {
            let so = so.with_material(m);
            if bb { so.billboard() } else { so }
        } else {
            so
        });
    };
    push(Object3D::new(&t.ground, Transform3D::at(0.0, -0.02, -30.0)),
         Material3D::textured(Texture3D::Noise, 0.8), false, &mut objs);
    // Jalan basah: specular kuat + stripes halus.
    let mut road_mat = Material3D::glossy(0.55, 60.0);
    road_mat.texture = Texture3D::Noise;
    road_mat.texture_scale = 1.8;
    road_mat.texture_strength = 0.35;
    push(Object3D::new(&t.road, Transform3D::at(0.0, 0.0, -30.0)), road_mat, false, &mut objs);
    for side in [-1.0f32, 1.0] {
        push(Object3D::new(&t.sidewalk, Transform3D::at(side * 4.6, 0.09, -30.0)),
             { let mut m=Material3D::textured(Texture3D::Checker, 2.2); m.texture_strength=0.45; m }, false, &mut objs);
    }
    let mut seed = 1u32;
    for side in [-1.0f32, 1.0] {
        for i in 0..14 {
            seed += 1;
            let z = 12.0 - i as f32 * 6.4;
            let h = 4.5 + hash(seed) * 7.5;
            let (r, g, b) = PASTEL[(seed as usize) % PASTEL.len()];
            let x = side * 9.6;
            push(Object3D::new(&t.building, Transform3D::at(x, h / 2.0, z).scaled(1.0, h, 1.0))
                    .with_tint(rgb(r, g, b)),
                 { let mut m=Material3D::textured(Texture3D::Brick, 1.6); m.texture_strength=0.75; m }, false, &mut objs);
            push(Object3D::new(&t.roof, Transform3D::at(x, h + 0.17, z)),
                 Material3D::textured(Texture3D::Stripes, 2.2), false, &mut objs);
            let face_x = x - side * 2.53;
            let yaw = if side < 0.0 { 90.0 } else { -90.0 };
            let floors = (h / 1.7) as i32;
            for fl in 0..floors {
                for col in 0..3 {
                    seed += 1;
                    let lit = hash(seed) > 0.45;
                    let wz = z - 1.5 + col as f32 * 1.5;
                    let wy = 1.4 + fl as f32 * 1.7;
                    if wy > h - 0.7 { continue; }
                    push(Object3D::new(&t.window, Transform3D::at(face_x, wy, wz).rotated(0.0, yaw, 0.0))
                            .with_tint(if lit { rgb(255, 205, 120) } else { rgb(70, 88, 110) })
                            .with_emissive(if lit { 0.85 } else { 0.15 }),
                         Material3D::glossy(0.4, 30.0), false, &mut objs);
                }
            }
            if i % 2 == 0 {
                push(Object3D::new(&t.trunk, Transform3D::at(side * 5.3, 0.65, z + 2.4)),
                     Material3D::default(), false, &mut objs);
                push(Object3D::new(&t.foliage, Transform3D::at(side * 5.3, 1.85, z + 2.4).rotated(0.0, 24.0, 0.0)),
                     Material3D::textured(Texture3D::Noise, 2.5), false, &mut objs);
            } else {
                push(Object3D::new(&t.pole, Transform3D::at(side * 4.0, 1.85, z + 2.4)),
                     Material3D::default(), false, &mut objs);
                push(Object3D::new(&t.lamp, Transform3D::at(side * 4.0, 3.65, z + 2.4)).with_emissive(0.9),
                     Material3D::default(), false, &mut objs);
                // Glow lampu billboard SoftDisc.
                push(Object3D::new(&t.steam, Transform3D::at(side * 4.0, 3.65, z + 2.4).scaled(2.6, 2.6, 1.0))
                        .with_tint(rgba(255, 205, 130, 70)),
                     Material3D::textured(Texture3D::SoftDisc, 1.0), true, &mut objs);
            }
        }
    }
    // Karakter berjalan.
    let cz = -4.0 - time * 1.4;
    let swing = (time * 7.0).sin() * 26.0;
    push(Object3D::new(&t.body, Transform3D::at(3.9, 1.72, cz)), Material3D::default(), false, &mut objs);
    push(Object3D::new(&t.head, Transform3D::at(3.9, 2.72, cz)), Material3D::default(), false, &mut objs);
    for (dx, s) in [(-0.3f32, swing), (0.3, -swing)] {
        push(Object3D::new(&t.limb, Transform3D::at(3.9 + dx, 0.58, cz).rotated(s, 180.0, 0.0)),
             Material3D::default(), false, &mut objs);
    }
    // Uap selokan billboard naik perlahan (pengganti ellipsoid alpha mahal).
    for k in 0..36 {
        let phase = (time * 0.35 + hash(k as u32 * 7 + 3)) % 1.0;
        let x = -2.5 + hash(k as u32 * 13 + 1) * 5.0;
        let z = cz + 4.0 - hash(k as u32 * 17 + 2) * 26.0;
        let y = 0.5 + phase * 2.6;
        let s = 1.2 + phase * 2.4;
        push(Object3D::new(&t.steam, Transform3D::at(x, y, z).scaled(s, s, 1.0))
                .with_tint(rgba(225, 232, 245, (70.0 * (1.0 - phase)) as u8)),
             Material3D::textured(Texture3D::SoftDisc, 1.0), true, &mut objs);
    }
    objs
}

fn quality_final(time: f32) -> Quality3D {
    let mut q = Quality3D::final_quality();
    let cz = -4.0 - time * 1.4;
    for i in 0..4 {
        q.point_lights.push(PointLight3D {
            position: Vec3::new(if i % 2 == 0 { -4.0 } else { 4.0 }, 3.65, cz + 6.0 - i as f32 * 6.4),
            color: rgb(255, 190, 120), radius: 5.0, intensity: 0.9,
        });
    }
    q
}

fn scene_at(time: f32) -> Scene3D {
    let cz = -4.0 - time * 1.4;
    let mut scene = Scene3D::new(
        Camera3D::new(Vec3::new(2.6, 2.6, cz + 7.5), Vec3::new(3.4, 1.7, cz - 2.0)).with_fov(52.0),
    );
    scene.light = Light3D { direction: Vec3::new(-0.55, 0.65, 0.35), color: rgb(255, 206, 150), ambient: 0.48 };
    scene.fog = Some(Fog3D { color: rgb(246, 196, 150), start: 26.0, end: 85.0 });
    scene.outline = 0.25;
    scene.background = Some(rgb(246, 196, 150));
    scene
}

fn checksum(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}

fn bench(town: &Town, label: &str, styled: bool, outline: f32, q: &Quality3D) {
    if let Ok(only) = std::env::var("VOX_PROFILE_ONLY") {
        if !only.split(',').any(|k| label.starts_with(k.trim())) { return; }
    }
    let frames = 8u32;
    let mut times = Vec::new();
    let mut sum = 0u64;
    for round in 0..6 {
        let start = std::time::Instant::now();
        for i in 0..frames {
            let t = 1.0 + i as f32 / 24.0;
            let objs = objects(town, t, styled);
            let mut scene = scene_at(t);
            scene.outline = outline;
            let pm = render_scene3d_styled(&scene, &objs, q, 1080, 1920);
            sum = checksum(pm.data());
            std::hint::black_box(&pm);
        }
        if round > 0 { times.push(start.elapsed().as_secs_f32() * 1000.0 / frames as f32); }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("profile {label:38} min {:7.2} median {:7.2} ms/frame  checksum {sum:016x}", times[0], times[times.len() / 2]);
}

fn main() {
    let town = build();
    let plain = Quality3D::default();
    bench(&town, "A plain (tanpa material)", false, 0.0, &plain);
    bench(&town, "B styled tekstur+softdisc", true, 0.0, &plain);
    let mut hemi_point = Quality3D::default();
    hemi_point.hemisphere = Some((rgb(150, 175, 220), rgb(90, 75, 60)));
    hemi_point.point_lights = quality_final(1.0).point_lights;
    bench(&town, "C B + hemi + point4", true, 0.0, &hemi_point);
    let mut fx = hemi_point.clone(); fx.fxaa = true;
    bench(&town, "D C + fxaa", true, 0.0, &fx);
    bench(&town, "E C + outline0.25", true, 0.25, &hemi_point);
    for size in [256u32, 512, 1024] {
        let mut q = hemi_point.clone();
        q.shadows = Some(Shadow3D { size, ..Shadow3D::default() });
        bench(&town, &format!("F C + shadow{size}"), true, 0.0, &q);
    }
    bench(&town, "G final threads1 (outline+fxaa+shadow)", true, 0.25, &quality_final(1.0));
    for th in [2usize, 4] {
        let mut q = quality_final(1.0); q.threads = th;
        bench(&town, &format!("H final threads{th}"), true, 0.25, &q);
    }
    let (_, stats) = render_scene3d_styled_stats(&scene_at(1.0), &objects(&town, 1.0, true), &quality_final(1.0), 1080, 1920);
    println!("stats: {stats:?}");
}
