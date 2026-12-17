//! Demo API v2: maskot kepiting ala Duolingo, digambar murni dengan
//! polygon/path bebas, elips berotasi, gradient, stroke, clip, grup layer
//! semantik, teks melengkung, interpolateColors, Series/Loop, spring.
//! Jalankan: cargo run --release --example demo_kepiting -- <outdir>
use std::path::PathBuf;
use vox_engine::*;

fn claw(c: &mut Canvas, x: f32, y: f32, scale: f32, flip: f32, open: f32) {
    // Capit: dua path bezier bertemu, bukaan animasi.
    c.group("capit", 1.0, |c| {
        c.translate(x, y);
        c.scale(flip * scale, scale);
        let red = Fill::radial(0.0, 0.0, 90.0,
            &[(0.0, rgb(255, 122, 89)), (1.0, rgb(214, 48, 49))]);
        let outline = StrokeStyle::new(7.0, rgb(122, 24, 24));
        for dir in [-1.0f32, 1.0] {
            let a = dir * (0.22 + open * 0.34);
            c.save();
            c.rotate_deg(a.to_degrees());
            let mut p = Path2D::new();
            p.move_to(0.0, 0.0)
                .cubic_to(42.0, -54.0, 96.0, -52.0, 114.0, -8.0)
                .cubic_to(72.0, 4.0, 34.0, 10.0, 0.0, 14.0)
                .close();
            let path = p.build().unwrap();
            c.fill_path(&path, red.clone());
            c.stroke_path(&path, &outline);
            c.restore();
        }
        c.ellipse_fill(0.0, 6.0, 30.0, 26.0, 0.0, red);
        c.ellipse_stroke(0.0, 6.0, 30.0, 26.0, 0.0, &outline);
    });
}

fn crab(c: &mut Canvas, cx: f32, cy: f32, t: f32, pop: f32) {
    let bob = (t * 2.4).sin() * 8.0;
    let squash = 1.0 + (t * 2.4).cos() * 0.03;
    c.group("kepiting", 1.0, |c| {
        c.transform_pivot(cx, cy + 130.0, 0.0, pop / squash.sqrt(), pop * squash);
        c.translate(cx, cy + bob);
        let outline = StrokeStyle::new(8.0, rgb(122, 24, 24));
        // Kaki: polyline stroke round, menyebar kipas, gerak bergantian.
        for side in [-1.0f32, 1.0] {
            for i in 0..3 {
                let ph = t * 6.0 + i as f32 * 1.1 + if side > 0.0 { 1.6 } else { 0.0 };
                let lift = (ph.sin() * 0.5 + 0.5) * 22.0;
                let hip = (side * 120.0, 55.0 + i as f32 * 34.0);
                let knee = (side * 205.0, 30.0 + i as f32 * 44.0 - lift);
                let foot = (side * 262.0, 118.0 + i as f32 * 30.0 - lift * 0.4);
                c.polyline(&[hip, knee, foot], &StrokeStyle::new(17.0, rgb(214, 48, 49)));
                c.polyline(&[hip, knee, foot], &StrokeStyle::new(7.0, rgb(255, 122, 89)));
            }
        }
        // Lengan + capit berporos bahu (wave).
        for side in [-1.0f32, 1.0] {
            let wave = (t * 3.2 + if side > 0.0 { 0.9 } else { 0.0 }).sin() * 14.0;
            c.save();
            c.transform_pivot(side * 128.0, -28.0, side * (-18.0 + wave), 1.0, 1.0);
            c.bezier(side * 128.0, -28.0, side * 205.0, -95.0, side * 238.0, -128.0,
                     side * 268.0, -168.0, &StrokeStyle::new(26.0, rgb(214, 48, 49)));
            claw(c, side * 272.0, -176.0, 0.92, side, 0.5 + 0.5 * (t * 4.0).sin());
            c.restore();
        }
        // Badan: elips gradient + outline + perut + bintik elips berotasi.
        let body = Fill::radial(-40.0, -60.0, 300.0,
            &[(0.0, rgb(255, 140, 96)), (0.65, rgb(240, 74, 60)), (1.0, rgb(196, 38, 38))]);
        c.ellipse_fill(0.0, 0.0, 178.0, 138.0, 0.0, body);
        c.ellipse_stroke(0.0, 0.0, 178.0, 138.0, 0.0, &outline);
        c.ellipse_fill(0.0, 58.0, 112.0, 66.0, 0.0, rgba(255, 214, 165, 235));
        for (x, y, r, rot) in [(-118.0, -62.0, 17.0, -28.0), (122.0, -48.0, 13.0, 24.0),
                               (-88.0, -102.0, 11.0, 12.0), (70.0, -108.0, 15.0, -16.0)] {
            c.ellipse_fill(x, y, r, r * 0.55, rot, rgba(255, 190, 140, 190));
        }
        // Mata tangkai: bezier + bola mata, blink via Loop.
        let blink = if loop_frame((t * 30.0) as u32, 96) > 90 { 0.12 } else { 1.0 };
        for side in [-1.0f32, 1.0] {
            let sway = (t * 2.4 + side).sin() * 7.0;
            c.bezier(side * 52.0, -118.0, side * 58.0, -168.0, side * 62.0 + sway, -188.0,
                     side * 64.0 + sway, -214.0, &StrokeStyle::new(15.0, rgb(196, 38, 38)));
            c.group(if side < 0.0 { "mata-kiri" } else { "mata-kanan" }, 1.0, |c| {
                c.ellipse_fill(side * 64.0 + sway, -232.0, 37.0, 42.0 * blink, 0.0, rgb(255, 255, 255));
                c.ellipse_stroke(side * 64.0 + sway, -232.0, 37.0, 42.0 * blink, 0.0,
                                 &StrokeStyle::new(6.0, rgb(122, 24, 24)));
                if blink > 0.5 {
                    let look = (t * 0.9).sin() * 9.0;
                    c.circle(side * 64.0 + sway + look, -228.0, 17.0, rgb(35, 32, 48));
                    c.circle(side * 58.0 + sway + look, -236.0, 6.0, rgb(255, 255, 255));
                }
            });
        }
        // Mulut senyum (arc path) + blush elips berotasi.
        let mut mouth = Path2D::new();
        mouth.arc(0.0, -18.0, 46.0, 34.0, 18.0, 144.0);
        c.stroke_path(&mouth.build().unwrap(), &StrokeStyle::new(9.0, rgb(122, 24, 24)));
        c.ellipse_fill(-104.0, -6.0, 30.0, 15.0, -14.0, rgba(255, 120, 130, 170));
        c.ellipse_fill(104.0, -6.0, 30.0, 15.0, 14.0, rgba(255, 120, 130, 170));
    });
}

fn main() {
    let outdir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| ".".into()));
    std::fs::create_dir_all(&outdir).unwrap();
    let assets = Assets::load(&PathBuf::from("."), &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"));
    let cfg = VideoConfig { width: 1280, height: 720, fps: 30, duration_in_frames: 300 };
    let series = Series::new(&[45, 255]); // intro pop, lalu adegan utama
    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        let t = ctx.time();
        let sky_top = interpolate_colors(ctx.frame as f32, &[0.0, 300.0],
                                         &[rgb(64, 165, 245), rgb(94, 120, 235)]);
        c.rect_fill(0.0, 0.0, 1280.0, 720.0, Fill::linear(0.0, 0.0, 0.0, 720.0,
            &[(0.0, sky_top), (0.62, rgb(174, 226, 255)), (1.0, rgb(255, 240, 205))]));
        // Matahari radial + sinar polygon berputar pelan.
        c.group("matahari", 1.0, |c| {
            c.translate(1108.0, 118.0);
            c.rotate_deg(t * 7.0);
            for i in 0..12 {
                c.save();
                c.rotate_deg(i as f32 * 30.0);
                c.polygon(&[(58.0, -13.0), (104.0, 0.0), (58.0, 13.0)], rgba(255, 205, 70, 200));
                c.restore();
            }
            c.circle(0.0, 0.0, 56.0, rgb(255, 214, 80));
            c.ellipse_stroke(0.0, 0.0, 56.0, 56.0, 0.0, &StrokeStyle::new(6.0, rgb(240, 165, 40)));
        });
        // Awan: grup elips, melayang (random seed deterministik untuk posisi).
        for i in 0..4u64 {
            let base_x = random(i * 7 + 1) * 1400.0 - 100.0;
            let x = (base_x + t * (14.0 + i as f32 * 5.0)) % 1450.0 - 85.0;
            let y = 70.0 + random(i * 13 + 2) * 130.0;
            c.group("awan", 0.92, |c| {
                c.ellipse_fill(x, y, 74.0, 30.0, 0.0, rgb(255, 255, 255));
                c.ellipse_fill(x - 42.0, y + 8.0, 46.0, 22.0, -8.0, rgb(255, 255, 255));
                c.ellipse_fill(x + 46.0, y + 6.0, 50.0, 24.0, 7.0, rgb(255, 255, 255));
            });
        }
        // Laut: clip gelombang polygon + garis buih dashed.
        c.save();
        let mut wave = Path2D::new();
        wave.move_to(0.0, 720.0).line_to(0.0, 588.0);
        for x in (0..=1280).step_by(40) {
            wave.line_to(x as f32, 588.0 + ((x as f32 * 0.02) + t * 2.6).sin() * 10.0);
        }
        wave.line_to(1280.0, 720.0).close();
        c.clip_path(&wave.build().unwrap());
        c.rect_fill(0.0, 560.0, 1280.0, 160.0, Fill::linear(0.0, 560.0, 0.0, 720.0,
            &[(0.0, rgb(46, 196, 214)), (1.0, rgb(18, 110, 180))]));
        for row in 0..3 {
            let y = 618.0 + row as f32 * 34.0;
            let pts: Vec<(f32, f32)> = (0..=32).map(|i| {
                let x = i as f32 * 40.0;
                (x, y + ((x * 0.025) + t * 3.0 + row as f32).sin() * 5.0)
            }).collect();
            c.polyline(&pts, &StrokeStyle::new(5.0, rgba(255, 255, 255, 165)).dashed(&[26.0, 20.0]));
        }
        c.restore();
        // Pasir + bayangan lembut + kepiting pop spring di Series intro.
        c.ellipse_fill(640.0, 700.0, 560.0, 86.0, 0.0, rgb(250, 222, 160));
        let (scene, local) = series.at(ctx.frame).unwrap_or((1, ctx.frame));
        let pop = if scene == 0 {
            spring(local as f32, 30.0, SpringConfig::bouncy()).max(0.001)
        } else { 1.0 };
        c.soft_shadow(640.0, 646.0, 250.0 * pop, 34.0, 0.20);
        crab(c, 640.0, 452.0, t, pop);
        // Judul teks melengkung + subjudul chip.
        let title_in = spring((ctx.frame as f32 - 18.0).max(0.0), 30.0, SpringConfig::snappy());
        c.group("judul", title_in.clamp(0.0, 1.0), |c| {
            c.text_on_arc(640.0, 505.0, 438.0, -90.0, "VOX-ENGINE v2", 60.0, rgb(18, 64, 110));
            c.rounded_rect_fill(452.0, 648.0, 376.0, 48.0, 24.0, rgba(18, 64, 110, 225));
            c.text_center(640.0, 672.0, "polygon · gradient · clip · rig", 25.0, rgb(255, 255, 255));
        });
    };
    let still = outdir.join("demo-kepiting-still.png");
    render_still(cfg, 150, &assets, rgb(255, 255, 255), &comp, &still);
    let mp4 = outdir.join("demo-kepiting.mp4");
    let el = render_video(cfg, &assets, rgb(255, 255, 255), &comp,
        &RenderOpts { out: mp4.clone(), audio_files: vec![], threads: 4, crf: 18 });
    println!("demo 300 frame 1280x720 render+encode: {:.2}s ({:.1} fps) -> {}",
             el.as_secs_f32(), 300.0 / el.as_secs_f32(), mp4.display());
    // Bukti GIF + alpha video dari komposisi yang sama (60 frame).
    let short = VideoConfig { duration_in_frames: 60, ..cfg };
    render_gif(short, &assets, rgb(255, 255, 255), &comp,
               &outdir.join("demo-kepiting.gif"), 4);
    // Alpha: kepiting saja di atas transparan (bukti alpha terbawa).
    let alpha_comp = |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        crab(c, 640.0, 452.0, ctx.time(), 1.0);
        c.text_on_arc(640.0, 505.0, 438.0, -90.0, "VOX-ENGINE v2", 60.0, rgb(18, 64, 110));
    };
    render_alpha_video(short, &assets, rgba(0, 0, 0, 0), &alpha_comp,
                       &outdir.join("demo-kepiting-alpha.webm"), 4);
    println!("gif + alpha webm selesai");
}
