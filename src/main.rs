//! Demo segmen Materi 10 (adegan 25–27) di vox-engine.
//! Prinsip animasi dari referensi Jason Lee / Rive: karakter hidup karena
//! spring overshoot, anticipation, squash-and-stretch, follow-through,
//! stagger, idle breathing — bukan gerak linear kaku.

use std::path::PathBuf;
use vox_engine::*;

const BG: (u8, u8, u8) = (255, 246, 222);
const INK: (u8, u8, u8) = (19, 43, 51);
const TEAL: (u8, u8, u8) = (8, 122, 134);
const MAG: (u8, u8, u8) = (176, 32, 84);
const YEL: (u8, u8, u8) = (255, 196, 0);
const WHITE: (u8, u8, u8) = (255, 255, 255);
// Warna Key modul Kuliah 10: ektoderm biru, mesoderm merah, endoderm kuning
const ECTO: (u8, u8, u8) = (41, 171, 226);
const MESO: (u8, u8, u8) = (237, 28, 36);
const ENDO: (u8, u8, u8) = (255, 222, 89);

fn c(t: (u8, u8, u8)) -> tiny_skia::Color { rgb(t.0, t.1, t.2) }
fn ca(t: (u8, u8, u8), a: f32) -> tiny_skia::Color {
    rgba(t.0, t.1, t.2, (a.clamp(0.0, 1.0) * 255.0) as u8)
}

const PX: [f32; 2] = [470.0, 1190.0];
const PW: f32 = 690.0;
const PANEL_Y: f32 = 185.0;
const PANEL_H: f32 = 660.0;

/// Panel masuk dengan spring: overshoot naik, stagger antar panel.
fn panel(ctx: &FrameCtx, cv: &mut Canvas, i: usize, title: &str, sub: &str, color: (u8, u8, u8), active: bool, dim: f32) {
    let f = ctx.frame as f32 - i as f32 * 4.0;
    let s = spring(f, ctx.fps(), SpringConfig::bouncy());
    let y_off = (1.0 - s) * 90.0;
    let alpha = clamp01(s * 1.6) * (1.0 - dim * 0.55);
    if alpha <= 0.0 { return; }
    let x = PX[i];
    let y = PANEL_Y + y_off;
    if active {
        let pulse = 1.0 + 0.012 * (ctx.time() * 3.2).sin();
        let grow = (pulse - 1.0) * PW;
        cv.rounded_rect(x - 10.0 - grow / 2.0, y - 10.0, PW + 20.0 + grow, PANEL_H + 20.0, 48.0, ca(YEL, alpha));
    }
    cv.rounded_rect(x, y, PW, PANEL_H, 42.0, ca(WHITE, alpha));
    cv.rounded_rect(x, y, PW, 115.0, 42.0, ca(color, alpha));
    cv.rect(x, y + 73.0, PW, 42.0, ca(color, alpha));
    cv.text_center(x + PW / 2.0, y + 43.0, title, 50.0, ca(WHITE, alpha));
    cv.text_center(x + PW / 2.0, y + 87.0, sub, 33.0, ca(WHITE, alpha));
}

fn headline(ctx: &FrameCtx, cv: &mut Canvas, text: &str) {
    let t = ctx.time();
    if t > 2.5 { return; }
    let s = spring(ctx.frame as f32, ctx.fps(), SpringConfig::snappy());
    let fade = if t < 2.2 { 1.0 } else { (2.5 - t) / 0.3 };
    let w = cv.text_width(text, 60.0);
    let x = 470.0 - (1.0 - s) * 60.0;
    cv.rounded_rect(x, 42.0, w + 40.0, 98.0, 24.0, ca(WHITE, fade));
    cv.rect(x, 126.0, w + 40.0, 14.0, ca(YEL, fade));
    cv.text_left(x + 20.0, 91.0, text, 60.0, ca(INK, fade));
}

/// Chip label bawah: pop spring saat masuk, hilang total saat ganti.
fn label_chip(ctx: &FrameCtx, cv: &mut Canvas, items: &[(f32, f32, &str, (u8, u8, u8))]) {
    let t = ctx.time();
    for &(start, end, text, color) in items {
        if t >= start && t < end {
            let local = (t - start) * ctx.fps();
            let s = spring(local, ctx.fps(), SpringConfig::bouncy());
            let fade = clamp01((end - t) / 0.2);
            let w = cv.text_width(text, 54.0) + 68.0;
            let h = 96.0 * (0.7 + 0.3 * s);
            cv.rounded_rect(1175.0 - w / 2.0, 955.0 - h / 2.0, w, h, 28.0, ca(color, fade));
            cv.text_center(1175.0, 955.0, text, 54.0, ca(WHITE, fade));
        }
    }
}

/// Maskot ipayy: anticipation squash, spring masuk, idle breathing,
/// bob melengkung, tilt follow-through, bayangan sinkron.
fn mascot(ctx: &FrameCtx, cv: &mut Canvas, assets: &Assets, pose: &str, flip: bool) {
    let t = ctx.time();
    let enter = spring(ctx.frame as f32, ctx.fps(), SpringConfig::bouncy());
    let antic = interpolate(ctx.frame as f32, &[0.0, 6.0, 12.0], &[0.0, 1.0, 0.0], easing::ease_out_cubic);
    let breathe = 1.0 + 0.016 * (t * 2.1).sin();
    let bob = -14.0 * (t * 2.6).sin().abs() * enter;
    let tilt = 2.4 * (t * 1.8 - 0.6).sin() * enter;
    let squash_y = (1.0 - 0.10 * antic) * breathe * (0.85 + 0.15 * enter);
    let squash_x = (1.0 + 0.07 * antic) * (2.0 - breathe) * (0.85 + 0.15 * enter);
    let sh = 1.0 - (-bob) / 90.0;
    cv.ellipse(235.0, 935.0, 205.0 * sh, 52.0 * sh, ca((244, 226, 180), 1.0));
    let img = assets.image(&format!("ipayy-{pose}.png"));
    cv.image(&img, 262.0, 565.0 + bob + (1.0 - enter) * 120.0, 625.0, squash_x, squash_y, tilt, flip, clamp01(enter * 1.5));
}

fn scene25(ctx: &FrameCtx, cv: &mut Canvas, assets: &Assets) {
    let t = ctx.time();
    let windows = [(0.6, 2.6), (2.6, 4.4), (4.4, 6.3), (6.3, 8.4)];
    let active = windows.iter().position(|&(s, e)| t >= s && t < e);
    panel(ctx, cv, 0, "PROTOSTOMIA", "moluska, annelida", TEAL, matches!(active, Some(0 | 1)), 0.0);
    panel(ctx, cv, 1, "DEUTEROSTOMIA", "ekinodermata, kordata", MAG, matches!(active, Some(2 | 3)), 0.0);
    headline(ctx, cv, "SIAPA DI MANA");
    let items = [
        ("moluska-siput.png", 815.0, 450.0),
        ("annelida-cacing.png", 815.0, 700.0),
        ("ekinodermata-bintang.png", 1535.0, 450.0),
        ("kordata-ikan.png", 1535.0, 700.0),
    ];
    for (i, (name, x, y)) in items.iter().enumerate() {
        let local = ctx.frame as f32 - 9.0 - i as f32 * 13.0;
        let s = spring(local, ctx.fps(), SpringConfig::bouncy());
        if s <= 0.0 { continue; }
        let is_active = active == Some(i);
        if is_active {
            let hs = spring((t - windows[i].0) * ctx.fps(), ctx.fps(), SpringConfig::bouncy());
            cv.ellipse(*x, *y, 185.0 * hs, 150.0 * hs, ca((255, 240, 170), 1.0));
        }
        let hop = if is_active { -16.0 * ((t - windows[i].0) * 3.4).sin().abs() } else { 0.0 };
        let idle = 6.0 * (t * 2.4 + i as f32 * 1.7).sin();
        let img = assets.image(name);
        cv.image(&img, *x, y + idle + hop, 345.0, s, (2.0 - s).max(0.2), 2.0 * (t * 2.0 + i as f32).sin(), false, clamp01(s * 1.6));
    }
    label_chip(ctx, cv, &[
        (0.6, 2.6, "MOLUSKA", TEAL),
        (2.6, 4.4, "ANNELIDA", TEAL),
        (4.4, 6.3, "EKINODERMATA", MAG),
        (6.3, 8.4, "KORDATA", MAG),
    ]);
    mascot(ctx, cv, assets, "menunjuk", true);
}

fn eight_cell(ctx: &FrameCtx, cv: &mut Canvas, cx: f32, cy: f32, spiral: bool, dim: f32) {
    let t = ctx.time();
    let cell_w = 142.0f32;
    let cell_h = 122.0f32;
    let shift = if spiral {
        spring((t - 2.6) * ctx.fps(), ctx.fps(), SpringConfig::smooth()) * cell_w / 2.0
    } else {
        0.0
    };
    let alpha = 1.0 - dim * 0.55;
    for tier in 0..2 {
        let yy = if tier == 0 { cy + 72.0 } else { cy - 72.0 };
        let dx = if tier == 1 { shift } else { 0.0 };
        for i in 0..4 {
            let x = cx + (i as f32 - 1.5) * cell_w + dx;
            let local = ctx.frame as f32 - 9.0 - (tier * 4 + i) as f32 * 3.0;
            let s = spring(local, ctx.fps(), SpringConfig::bouncy());
            if s <= 0.0 { continue; }
            let col = if tier == 1 { (242, 205, 165) } else { (232, 190, 145) };
            cv.ellipse(x, yy, cell_w * 0.54 * s, cell_h * 0.58 * (2.0 - s).max(0.2), ca(col, alpha));
            cv.circle(x, yy, 13.0 * s, ca((190, 140, 200), alpha));
        }
    }
    cv.text_center(cx, cy - 215.0, "TAHAP 8 SEL", 36.0, ca(INK, alpha));
}

fn scene26(ctx: &FrameCtx, cv: &mut Canvas, assets: &Assets) {
    let t = ctx.time();
    panel(ctx, cv, 0, "PROTOSTOMIA", "pembelahan spiral", TEAL, t < 4.8, if t < 4.8 { 0.0 } else { 0.6 });
    panel(ctx, cv, 1, "DEUTEROSTOMIA", "pembelahan radial", MAG, t >= 4.8, if t >= 4.8 { 0.0 } else { 0.6 });
    headline(ctx, cv, "PEMBELAHAN BERBEDA");
    eight_cell(ctx, cv, 815.0, 545.0, true, if t < 4.8 { 0.0 } else { 0.6 });
    eight_cell(ctx, cv, 1535.0, 545.0, false, if t >= 4.8 { 0.0 } else { 0.6 });
    cv.text_center(815.0, 765.0, "SPIRAL • DETERMINAT", 40.0, ca(TEAL, if t < 4.8 { 1.0 } else { 0.45 }));
    cv.text_center(1535.0, 765.0, "RADIAL • INDETERMINAT", 40.0, ca(MAG, if t >= 4.8 { 1.0 } else { 0.45 }));
    label_chip(ctx, cv, &[
        (0.8, 4.8, "TIER ATAS BERGESER KE CELAH", TEAL),
        (4.8, 9.5, "TIER ATAS SEJAJAR TIER BAWAH", MAG),
    ]);
    mascot(ctx, cv, assets, "berpikir", false);
}

/// Anotasi bersih: pill putih + teks, leader pendek, muncul bertahap.
fn annotation(cv: &mut Canvas, x: f32, y: f32, text: &str, tx: f32, ty: f32, alpha: f32) {
    if alpha <= 0.0 { return; }
    cv.line(tx, ty, x, y, 4.0, ca(INK, alpha));
    cv.circle(tx, ty, 7.0, ca(INK, alpha));
    let w = cv.text_width(text, 30.0) + 36.0;
    cv.rounded_rect(x - w / 2.0, y - 27.0, w, 54.0, 27.0, ca(WHITE, alpha));
    cv.text_center(x, y, text, 30.0, ca(INK, alpha));
}

/// Gastrula coelom yang jernih: build-up bertahap tenang, satu panel aktif
/// beranotasi, panel lain redup tanpa anotasi. Akurat modul:
/// protostomia = massa padat mesoderm membelah; deuterostomia = lipatan
/// arkenteron membentuk kantong; warna Key ektoderm biru/mesoderm merah/
/// endoderm kuning; arkenteron + blastopore di dasar.
fn gastrula(ctx: &FrameCtx, cv: &mut Canvas, cx: f32, cy: f32, proto: bool, active: bool, stage_t: f32) {
    let dim = if active { 0.0 } else { 0.62 };
    let alpha = 1.0 - dim * 0.55;
    let fps = ctx.fps();
    let ring_sweep = easing::ease_out_cubic(progress(stage_t, 0.0, 0.9));
    let arch = spring((stage_t - 0.5) * fps, fps, SpringConfig::smooth());
    let meso = spring((stage_t - 1.4) * fps, fps, SpringConfig::bouncy());
    let coelom = spring((stage_t - 2.6) * fps, fps, SpringConfig::bouncy());

    let r = 198.0;
    cv.circle(cx, cy, r, ca((255, 251, 235), alpha));
    cv.ring(cx, cy, r - 17.0, 34.0, ca(ECTO, alpha), ring_sweep);
    let aw = 82.0 * arch.clamp(0.0, 1.05);
    let ah = 300.0 * arch.clamp(0.0, 1.05);
    if arch > 0.02 {
        cv.rounded_rect(cx - aw, cy + 168.0 - ah, aw * 2.0, ah, 82.0, ca(ENDO, alpha));
        cv.rounded_rect(cx - aw * 0.55, cy + 168.0 - ah * 0.88, aw * 1.1, ah * 0.88, 50.0, ca((255, 251, 235), alpha));
        cv.rect(cx - 26.0, cy + r - 36.0, 52.0, 40.0, ca(WHITE, alpha));
    }
    if proto {
        for sgn in [-1.0f32, 1.0] {
            let mx = cx + sgn * 138.0;
            let my = cy + 78.0;
            cv.ellipse(mx, my, 56.0 * meso, 80.0 * (2.0 - meso).max(0.2), ca(MESO, alpha));
            if coelom > 0.02 {
                cv.ellipse(mx, my, 30.0 * coelom, 48.0 * coelom, ca(WHITE, alpha));
            }
        }
    } else {
        for sgn in [-1.0f32, 1.0] {
            let grow = meso.clamp(0.0, 1.05);
            let px = cx + sgn * (72.0 + 52.0 * grow);
            let py = cy - 78.0;
            // leher pendek hanya dari dinding arkenteron ke kantong
            let wall_x = cx + sgn * 62.0;
            let (nx, nw) = if sgn < 0.0 { (px, wall_x - px) } else { (wall_x, px - wall_x) };
            cv.rounded_rect(nx, py - 13.0, nw.max(8.0), 26.0, 13.0, ca(MESO, alpha * clamp01(grow)));
            cv.ellipse(px, py, 54.0 * meso, 50.0 * (2.0 - meso).max(0.2), ca(MESO, alpha));
            if coelom > 0.02 {
                cv.ellipse(px, py, 31.0 * coelom, 28.0 * coelom, ca(WHITE, alpha));
            }
        }
    }
    if !active {
        return;
    }
    let a1 = clamp01((stage_t - 1.6) / 0.4) * clamp01((4.4 - stage_t) / 0.4);
    let a2 = clamp01((stage_t - 2.8) / 0.4);
    if proto {
        annotation(cv, cx - 195.0, cy - 10.0, "MESODERM", cx - 150.0, cy + 45.0, a1.min(1.0));
        annotation(cv, cx - 190.0, cy - 60.0, "COELOM", cx - 145.0, cy + 55.0, a2);
        annotation(cv, cx + 185.0, cy - 60.0, "ARKENTERON", cx + 60.0, cy - 45.0, a2);
    } else {
        annotation(cv, cx + 185.0, cy - 175.0, "ARKENTERON", cx + 50.0, cy - 110.0, a1.min(1.0));
        annotation(cv, cx - 190.0, cy - 175.0, "COELOM", cx - 128.0, cy - 85.0, a2);
        annotation(cv, cx - 185.0, cy + 30.0, "MESODERM", cx - 150.0, cy - 40.0, a2);
    }
    annotation(cv, cx + 175.0, cy + 205.0, "BLASTOPORE", cx + 20.0, cy + 178.0, a2);
}

fn scene27(ctx: &FrameCtx, cv: &mut Canvas, assets: &Assets) {
    let t = ctx.time();
    let proto_active = t < 4.8;
    panel(ctx, cv, 0, "PROTOSTOMIA", "massa mesoderm membelah", TEAL, proto_active, if proto_active { 0.0 } else { 0.62 });
    panel(ctx, cv, 1, "DEUTEROSTOMIA", "lipatan arkenteron", MAG, !proto_active, if !proto_active { 0.0 } else { 0.62 });
    headline(ctx, cv, "COELOM DUA CARA");
    gastrula(ctx, cv, 815.0, 540.0, true, proto_active, if proto_active { t } else { 9.0 });
    gastrula(ctx, cv, 1535.0, 540.0, false, !proto_active, if !proto_active { t - 4.8 } else { 9.0 });
    let mut lx = 620.0;
    for (col, lab) in [(ECTO, "Ektoderm"), (MESO, "Mesoderm"), (ENDO, "Endoderm")] {
        cv.rounded_rect(lx, 872.0, 44.0, 30.0, 8.0, c(col));
        cv.text_left(lx + 56.0, 887.0, lab, 32.0, c(INK));
        lx += 56.0 + cv.text_width(lab, 32.0) + 64.0;
    }
    label_chip(ctx, cv, &[
        (0.8, 4.8, "MASSA PADAT MESODERM MEMBELAH", TEAL),
        (4.8, 9.3, "LIPATAN ARKENTERON MEMBENTUK COELOM", MAG),
    ]);
    mascot(ctx, cv, assets, if proto_active { "menunjuk" } else { "senang" }, proto_active);
}

fn composition(ctx: &FrameCtx, assets: &Assets, cv: &mut Canvas) {
    let seqs = [(25u32, Sequence::new(0, 252)), (26, Sequence::new(252, 294)), (27, Sequence::new(546, 288))];
    for (scene, seq) in seqs {
        if let Some(local) = ctx.local(seq) {
            match scene {
                25 => scene25(&local, cv, assets),
                26 => scene26(&local, cv, assets),
                _ => scene27(&local, cv, assets),
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // Demo assets (PNG sprites + per-scene MP3s) live outside the repo.
    // Point VOX_DEMO_ASSETS at a directory containing them; output goes
    // to VOX_DEMO_OUT or ./demo-segmen-engine.mp4.
    let asset_dir = PathBuf::from(
        std::env::var("VOX_DEMO_ASSETS").unwrap_or_else(|_| "assets".to_string()),
    );
    let assets = Assets::load(
        &asset_dir,
        &[
            "ipayy-menunjuk.png", "ipayy-berpikir.png", "ipayy-senang.png",
            "moluska-siput.png", "annelida-cacing.png",
            "ekinodermata-bintang.png", "kordata-ikan.png",
        ],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    let cfg = VideoConfig { width: 1920, height: 1080, fps: 30, duration_in_frames: 834 };
    let bg = c(BG);

    if args.get(1).map(|s| s.as_str()) == Some("still") {
        let frame: u32 = args[2].parse().unwrap();
        let out = PathBuf::from(&args[3]);
        render_still(cfg, frame, &assets, bg, &composition, &out);
        println!("still frame {frame} -> {}", out.display());
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("bench") {
        let start = std::time::Instant::now();
        let threads = 4usize;
        let total = cfg.duration_in_frames;
        let chunk = total / threads as u32;
        std::thread::scope(|scope| {
            for i in 0..threads {
                let assets = &assets;
                scope.spawn(move || {
                    let s = i as u32 * chunk;
                    let e = if i == threads - 1 { total } else { s + chunk };
                    let mut bytes = 0usize;
                    for f in s..e {
                        bytes += render_frame_rgb(cfg, f, assets, bg, &composition).len();
                    }
                    bytes
                });
            }
        });
        let el = start.elapsed();
        println!("bench raster {} frame: {:.2}s ({:.1} fps)", total, el.as_secs_f32(), total as f32 / el.as_secs_f32());
        return;
    }

    let out = PathBuf::from(
        std::env::var("VOX_DEMO_OUT").unwrap_or_else(|_| "demo-segmen-engine.mp4".to_string()),
    );
    let elapsed = render_video(
        cfg,
        &assets,
        bg,
        &composition,
        &RenderOpts {
            out: out.clone(),
            audio_files: vec![
                asset_dir.join("scene_25.mp3"),
                asset_dir.join("scene_26.mp3"),
                asset_dir.join("scene_27.mp3"),
            ],
            threads: 4,
            crf: 18,
        },
    );
    println!("render {} frame dalam {:.2}s ({:.1} fps) -> {}", cfg.duration_in_frames, elapsed.as_secs_f32(), cfg.duration_in_frames as f32 / elapsed.as_secs_f32(), out.display());
}
