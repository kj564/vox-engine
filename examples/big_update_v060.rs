//! Demo big update v0.6.0: kota yang sama dengan demo v0.5 plus
//! loader OBJ (rumah low-poly ber-UV), tekstur gambar bilinear
//! (bata gedung + aspal), smooth shading pohon/kepala, dan jalur
//! final yang lebih cepat (PCF integer, FXAA ring, scratch reuse).
//!
//! Jalankan: cargo run --release --example big_update_v060
//! Output: ~/workspace/your_files/vox-engine-3d/big-update-v060-*

use std::path::PathBuf;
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
    house: Mesh3D,
    brick_tex: TextureImage,
    asphalt_tex: TextureImage,
}

/// Tekstur bata digambar prosedural ke Pixmap (pengganti file PNG).
fn brick_texture() -> tiny_skia::Pixmap {
    let mut pm = tiny_skia::Pixmap::new(128, 128).unwrap();
    for y in 0..128 {
        for x in 0..128 {
            let row = y / 16;
            let xx = x + if row % 2 == 0 { 0 } else { 16 };
            let mortar = xx % 32 < 3 || y % 16 < 3;
            let v = ((x * 31 + y * 17) % 23) as u8;
            let (r, g, b) = if mortar {
                (196, 186, 170)
            } else {
                (168 + v / 2, 92 + v / 3, 74 + v / 4)
            };
            let o = ((y * 128 + x) * 4) as usize;
            pm.data_mut()[o..o + 4].copy_from_slice(&[r, g, b, 255]);
        }
    }
    pm
}

fn asphalt_texture() -> tiny_skia::Pixmap {
    let mut pm = tiny_skia::Pixmap::new(128, 128).unwrap();
    for y in 0..128 {
        for x in 0..128 {
            let mut n = (x as u32).wrapping_mul(0x9E3779B1) ^ (y as u32).wrapping_mul(0x85EBCA6B);
            n ^= n >> 13;
            n = n.wrapping_mul(0xC2B2AE35);
            n ^= n >> 16;
            let base = 34 + (n % 20) as u8;
            let o = ((y * 128 + x) * 4) as usize;
            pm.data_mut()[o..o + 4].copy_from_slice(&[base, base + 2, base + 10, 255]);
        }
    }
    pm
}

/// Rumah low-poly sebagai teks OBJ (dinding + atap prisma) ber-UV:
/// bukti loader OBJ, bukan mesh prosedural engine.
const HOUSE_OBJ: &str = "v -1.2 0 -1
v 1.2 0 -1
v 1.2 1.4 -1
v -1.2 1.4 -1
v -1.2 0 1
v 1.2 0 1
v 1.2 1.4 1
v -1.2 1.4 1
v 0 2.2 -1.15
v 0 2.2 1.15
vt 0 0
vt 2 0
vt 2 1.2
vt 0 1.2
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 5/1 6/2 7/3 8/4
f 2/1 1/2 4/3 3/4
f 6/1 2/2 3/3 7/4
f 1/1 5/2 8/3 4/4
f 8/5 7/6 10/7 9/8
f 7/5 3/6 9/7 10/8
f 4/5 8/6 9/7
f 3/5 4/6 9/7
";


fn build() -> Town {
    Town {
        ground: Mesh3D::plane_rect(160.0, 180.0, rgb(70, 95, 62)),
        road: Mesh3D::plane_rect(7.0, 150.0, rgb(255, 255, 255))
            .with_uvs(vec![[0.0, 0.0], [3.0, 0.0], [3.0, 45.0], [0.0, 45.0]]),
        sidewalk: Mesh3D::cuboid(2.2, 0.18, 150.0, [rgb(170, 162, 148); 6]),
        building: {
            let mut m = Mesh3D::cuboid(5.0, 1.0, 5.0, [rgb(255, 255, 255); 6]);
            for uv in m.uvs.iter_mut() { uv[0] *= 6.0; uv[1] *= 8.0; }
            m
        },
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
        house: {
            let mut m = Mesh3D::from_obj_str(HOUSE_OBJ, rgb(255, 255, 255))
                .expect("OBJ rumah valid");
            m.compute_smooth_normals();
            m
        },
        brick_tex: TextureImage::new(brick_texture()),
        asphalt_tex: TextureImage::new(asphalt_texture()),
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
    let mut road_mat = Material3D::glossy(0.16, 60.0);
    road_mat.texture = Texture3D::Noise;
    road_mat.texture_scale = 1.8;
    road_mat.texture_strength = 0.35;
    push(Object3D::new(&t.road, Transform3D::at(0.0, 0.0, -30.0)), road_mat, false, &mut objs);
    if styled {
        let n = objs.len();
        objs[n - 1] = objs[n - 1].with_texture(&t.asphalt_tex);
    }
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
                 Material3D::default(), false, &mut objs);
            if styled {
                let n = objs.len();
                objs[n - 1] = objs[n - 1].with_texture(&t.brick_tex);
            }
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
                     Material3D::textured(Texture3D::Noise, 2.5).smooth(), false, &mut objs);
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
    // Rumah OBJ bertekstur bata di kedua sisi jalan (foreground).
    for (hx, hz, yaw) in [(-6.0f32, cz - 8.0, 90.0f32), (6.0, cz - 17.0, -90.0), (-6.0, cz - 27.0, 90.0)] {
        push(Object3D::new(&t.house, Transform3D::at(hx, 0.0, hz).rotated(0.0, yaw, 0.0).scaled(1.1, 1.7, 1.1)),
             Material3D::default(), false, &mut objs);
        if styled {
            let n = objs.len();
            objs[n - 1] = objs[n - 1].with_texture(&t.brick_tex);
        }
    }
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
    q.threads = 2;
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

fn main() {
    let town = build();
    let out_dir = PathBuf::from(std::env::var("HOME").unwrap())
        .join("workspace/your_files/vox-engine-3d");
    std::fs::create_dir_all(&out_dir).unwrap();

    // Still sebelum (jalur lama) vs sesudah (styled + final quality).
    let scene = scene_at(1.0);
    let old_objs: Vec<Object3D> = objects(&town, 1.0, false).iter().map(|s| s.object).collect();
    let before = render_scene3d_pixmap(&scene, &old_objs, 1080, 1920);
    before.save_png(out_dir.join("big-update-v060-before.png")).unwrap();
    let styled = objects(&town, 1.0, true);
    let (after, stats) = render_scene3d_styled_stats(
        &scene, &styled, &quality_final(1.0), 1080, 1920);
    after.save_png(out_dir.join("big-update-v060-after.png")).unwrap();
    println!("stats: {stats:?}");
    if std::env::var("VOX_DEMO_STILL_ONLY").is_ok() { return; }

    // Bench kualitas pada scene yang sama.
    for (label, q) in [
        ("lama ssaa1", Quality3D::default()),
        ("lama+fxaa", Quality3D { fxaa: true, ..Default::default() }),
        ("styled tanpa fxaa", Quality3D::default()),
        ("fxaa", Quality3D { fxaa: true, ..Default::default() }),
        ("final shadow+fxaa+hemi+point", quality_final(0.0)),
        ("preview threads4+fxaa", Quality3D::preview()),
    ] {
        let start = std::time::Instant::now();
        let frames = 30;
        for i in 0..frames {
            let t = i as f32 / 24.0;
            let objs = objects(&town, t, !label.starts_with("lama"));
            std::hint::black_box(render_scene3d_styled(&scene_at(t), &objs, &q, 1080, 1920));
        }
        println!("bench {label}: {:.2} ms/frame", start.elapsed().as_secs_f32() * 1000.0 / frames as f32);
    }

    // Video 6 detik lewat cache segmen: render 2x, kedua harus reuse penuh.
    let assets = Assets::load(&PathBuf::from("."), &[], &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"));
    let cfg = VideoConfig { width: 1080, height: 1920, fps: 24, duration_in_frames: 6 * 24 };
    let town_ref: &'static Town = Box::leak(Box::new(build()));
    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        let t = ctx.time();
        let objs = objects(town_ref, t, true);
        c.draw_scene3d_styled(&scene_at(t), (0.0, 0.0, ctx.config.width as f32, ctx.config.height as f32),
                              &objs, &quality_final(t));
    };
    let segments: Vec<SegmentSpec> = (0..6)
        .map(|i| SegmentSpec {
            id: format!("shot{}", i + 1),
            start_frame: i * 24,
            frames: 24,
            cache_key: format!("big-update-v060-shot{}", i + 1),
        })
        .collect();
    let cache = out_dir.join(".segment-cache");
    for run in 1..=2 {
        let opts = RenderOpts {
            out: out_dir.join("big-update-v060-demo.mp4"),
            audio_files: vec![],
            threads: 2,
            crf: 18,
        };
        let (dur, st) = render_video_segments(cfg, &assets, rgb(246, 196, 150), &comp, &opts, &segments, &cache);
        println!("segments run{run}: {:.1}s rendered={} reused={} frames_rendered={}/{}",
                 dur.as_secs_f32(), st.rendered, st.reused, st.frames_rendered, st.frames_total);
    }
    // Preview range + contact sheet audit.
    let d = render_preview_range(cfg, &assets, rgb(246, 196, 150), &comp, 24, 48, 0.5,
                                 &out_dir.join("big-update-v060-preview.mp4"));
    println!("preview 2s skala0.5: {:.1}s", d.as_secs_f32());
    render_contact_sheet(cfg, &assets, rgb(246, 196, 150), &comp,
                         &[12, 36, 60, 84, 108, 132], 3, 360,
                         &out_dir.join("big-update-v060-contact-sheet.png"));
    println!("selesai -> {}", out_dir.display());
}
