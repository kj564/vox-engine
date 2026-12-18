//! Demo bukti vox-engine v0.3.5 (fine-tuning dari v0.3.0 74/100):
//! 1. shadow/glow/blur ruang dunia ikut kamera zoom,
//! 2. blur gaussian/Kovesi + panel frosted ruang dunia,
//! 3. caption karaoke dari file SRT (parse_srt + caption_at),
//! 4. pattern tile dari file gambar (load_pattern_tile) +
//!    caption dari word-timing JSON (parse_word_timing_json).
//!
//! Jalankan: cargo run --release --example demo_v035
//! Output: $VOX_V035_OUT atau ~/workspace/your_files/vox-engine-v3/demo-v035.mp4

use std::path::PathBuf;
use std::sync::Arc;
use vox_engine::tiny_skia::Pixmap;
use vox_engine::*;

const FPS: u32 = 24;
const SCENE: f32 = 3.5;
const SCENES: usize = 4;
const DUR: f32 = SCENE * SCENES as f32;
const W: f32 = 1080.0;
const H: f32 = 1920.0;

fn label(c: &mut Canvas, text: &str) {
    let w = c.text_width(text, 42.0) + 64.0;
    c.rounded_rect_fill(W / 2.0 - w / 2.0, 240.0, w, 78.0, 39.0, rgba(10, 12, 24, 215));
    c.text_center(W / 2.0, 281.0, text, 42.0, rgb(255, 255, 255));
}

fn bg(c: &mut Canvas, top: (u8, u8, u8), bottom: (u8, u8, u8)) {
    c.rect_fill(0.0, 0.0, W, H, Fill::linear(0.0, 0.0, 0.0, H, &[
        (0.0, rgb(top.0, top.1, top.2)),
        (1.0, rgb(bottom.0, bottom.1, bottom.2)),
    ]));
}

/// Tile batik sederhana ditulis ke file PNG, lalu dimuat lagi lewat
/// load_pattern_tile — membuktikan jalur pattern-dari-file ujung ke ujung.
fn make_tile_file() -> PathBuf {
    let path = std::env::temp_dir().join("vox-v035-tile.png");
    let mut img = image::RgbaImage::new(128, 128);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let (cx, cy) = (x as i32 - 64, y as i32 - 64);
        let diamond = cx.abs() + cy.abs();
        let ring = (diamond / 16) % 2 == 0;
        *px = if diamond < 10 {
            image::Rgba([255, 210, 60, 255])
        } else if ring {
            image::Rgba([16, 90, 110, 255])
        } else {
            image::Rgba([240, 235, 220, 255])
        };
    }
    img.save(&path).expect("tulis tile demo");
    path
}

fn synth_wav(path: &PathBuf) {
    let sr = 22050u32;
    let n = (DUR * sr as f32) as usize;
    let notes = [329.63f32, 392.0, 493.88, 587.33, 493.88, 392.0];
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let f = notes[(t * 2.0) as usize % notes.len()];
        let env = (-(t * 2.0).fract() * 2.5).exp();
        let v = (0.4 * env * (std::f32::consts::TAU * f * t).sin()).clamp(-1.0, 1.0);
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
    let out = std::env::var("VOX_V035_OUT").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap())
            .join("workspace/your_files/vox-engine-v3/demo-v035.mp4")
    });
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    let wav = std::env::temp_dir().join("vox-v035-demo.wav");
    synth_wav(&wav);
    let tile: Arc<Pixmap> = load_pattern_tile(&make_tile_file()).unwrap();

    // Caption adegan 3 dari SRT, adegan 4 dari word-timing JSON.
    let srt = "1\n00:00:00,200 --> 00:00:01,700\nCaption ini datang dari file SRT\n\n\
               2\n00:00:01,800 --> 00:00:03,300\nkata aktifnya mengikuti timing asli\n";
    let srt_cues = parse_srt(srt).unwrap();
    let json = r#"{"words":[
        {"text":"Pattern","start":0.2,"end":0.8},
        {"text":"dari","start":0.85,"end":1.15},
        {"text":"file","start":1.2,"end":1.6},
        {"text":"gambar.","start":1.65,"end":2.2},
        {"text":"vox-engine","start":2.4,"end":3.0},
        {"text":"v0.3.5","start":3.05,"end":3.45}]}"#;
    let json_cues = caption_cues_from_words(&parse_word_timing_json(json).unwrap(), 0.5);

    let assets = Assets::load(
        &PathBuf::from("."),
        &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    let cfg = ExportPreset::Shorts.config(FPS, (DUR * FPS as f32) as u32);

    let scene: Arc<dyn Fn(usize, f32, &mut Canvas) + Send + Sync> =
        Arc::new(move |idx: usize, lt: f32, c: &mut Canvas| {
        match idx {
            0 => {
                // Kamera zoom-in: shadow + glow ruang dunia ikut membesar.
                bg(c, (24, 28, 58), (10, 12, 30));
                let cam = camera_move(
                    Camera::identity(W, H),
                    Camera::new(W / 2.0, H * 0.52, 1.9),
                    lt, 0.2, 2.8, easing::ease_in_out_cubic);
                c.with_camera(cam, |c| {
                    c.glow(rgb(255, 170, 40), 46.0, 1.6, |c| {
                        c.circle(W / 2.0, H * 0.46, 130.0, rgb(255, 214, 90));
                    });
                    c.drop_shadow_rounded_rect(
                        W / 2.0 - 300.0, H * 0.58, 600.0, 300.0, 48.0,
                        Fill::linear(0.0, H * 0.58, 0.0, H * 0.58 + 300.0, &[
                            (0.0, rgb(255, 255, 255)), (1.0, rgb(215, 228, 245))]),
                        ShadowStyle { dx: 26.0, dy: 34.0, blur: 22.0,
                                      color: rgb(0, 0, 10), opacity: 0.65 });
                    c.text_center(W / 2.0, H * 0.58 + 150.0, "shadow ikut kamera",
                                  54.0, rgb(24, 28, 58));
                });
                label(c, "1 · efek ruang dunia + kamera");
            }
            1 => {
                // Blur gaussian/Kovesi + panel frosted ruang dunia.
                c.rect_fill(0.0, 0.0, W, H,
                    Fill::pattern(pattern_checker(rgb(235, 90, 60), rgb(30, 120, 200), 90),
                                  1.0, (lt * 24.0, 0.0)));
                c.circle(W * 0.3, H * 0.4, 200.0, rgb(255, 210, 60));
                c.circle(W * 0.72, H * 0.62, 160.0, rgb(60, 220, 170));
                let cam = camera_move(
                    Camera::identity(W, H), Camera::new(W / 2.0, H / 2.0, 1.25),
                    lt, 0.0, SCENE, easing::ease_in_out_cubic);
                c.with_camera(cam, |c| {
                    c.blur_region_world(W / 2.0 - 380.0, H * 0.42, 760.0, 430.0,
                                        26.0, 56.0);
                    c.rounded_rect_stroke(W / 2.0 - 380.0, H * 0.42, 760.0, 430.0,
                        56.0, &StrokeStyle::new(4.0, rgba(255, 255, 255, 200)));
                    c.text_center_styled(W / 2.0, H * 0.42 + 215.0,
                        "frosted gaussian", 64.0, rgb(255, 255, 255),
                        6.0, rgba(0, 0, 0, 170));
                });
                label(c, "2 · blur gaussian + frosted dunia");
            }
            2 => {
                bg(c, (12, 60, 54), (8, 34, 40));
                let pop = spring(lt * FPS as f32, FPS as f32, SpringConfig::bouncy());
                c.save();
                c.transform_pivot(W / 2.0, H * 0.42, 0.0, pop, pop);
                c.text_center_styled(W / 2.0, H * 0.42, "SRT", 300.0,
                                     rgb(255, 210, 60), 10.0, rgba(0, 0, 0, 190));
                c.restore();
                let style = CaptionStyle { size: 58.0, ..Default::default() };
                c.caption_at(&srt_cues, lt, W / 2.0, H * 0.72, &style);
                label(c, "3 · caption import SRT");
            }
            _ => {
                bg(c, (240, 235, 220), (222, 212, 190));
                let drift = lt * 18.0;
                c.rounded_rect_fill(90.0, 420.0, W - 180.0, 760.0, 64.0,
                    Fill::Pattern(PatternFill::new(tile.clone(), 1.6, (drift, drift * 0.6))
                        .rotated(8.0)));
                c.rounded_rect_stroke(90.0, 420.0, W - 180.0, 760.0, 64.0,
                    &StrokeStyle::new(6.0, rgb(16, 90, 110)));
                let style = CaptionStyle { size: 58.0, ..Default::default() };
                c.caption_at(&json_cues, lt, W / 2.0, H * 0.74, &style);
                label(c, "4 · pattern file + timing JSON");
            }
        }
    });

    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        let t = ctx.time();
        let idx = ((t / SCENE) as usize).min(SCENES - 1);
        let lt = t - idx as f32 * SCENE;
        // transisi fade 0,4 dtk di akhir tiap adegan (kecuali terakhir)
        if idx + 1 < SCENES && lt > SCENE - 0.4 {
            let p = (lt - (SCENE - 0.4)) / 0.4;
            let (s1, s2) = (scene.clone(), scene.clone());
            render_transition(c, p, Transition::Fade,
                move |c| s1(idx, lt, c),
                move |c| s2(idx + 1, lt - SCENE, c));
        } else {
            scene(idx, lt, c);
        }
    };

    let opts = RenderOpts { out: out.clone(), audio_files: vec![wav], threads: 4, crf: 20 };
    let elapsed = render_video(cfg, &assets, rgb(0, 0, 0), &comp, &opts);
    println!("demo v0.3.5 -> {} ({:.1}s render, {} frame {}x{})",
             out.display(), elapsed.as_secs_f32(),
             cfg.duration_in_frames, cfg.width, cfg.height);
}
