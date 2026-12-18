//! Demo bukti vox-engine v0.3.0: satu komposisi showcase vertikal
//! (preset Shorts 1080x1920, 24 fps, 21 dtk) memperlihatkan tiap fitur
//! baru: pattern, shadow/lighting, blur/glow, mesh warp, partikel,
//! kamera, teks outline + font bernama, caption karaoke, transisi,
//! audio-reactive (dari file wav yang disintesis contoh ini), preset.
//!
//! Jalankan: cargo run --release --example demo_v030
//! Output: $VOX_V3_OUT atau ~/workspace/your_files/vox-engine-v3/demo-v030.mp4

use std::path::PathBuf;
use std::sync::Arc;
use vox_engine::*;
use vox_engine::tiny_skia::Color;

const FPS: u32 = 24;
const SCENE: f32 = 3.0;
const SCENES: usize = 7;
const DUR: f32 = SCENE * SCENES as f32;

fn label(c: &mut Canvas, text: &str) {
    let w = c.text_width(text, 40.0) + 56.0;
    c.rounded_rect_fill(540.0 - w / 2.0, 250.0, w, 72.0, 36.0, rgba(10, 12, 24, 205));
    c.text_center(540.0, 288.0, text, 40.0, rgb(255, 255, 255));
}

fn bg_gradient(c: &mut Canvas, top: Color, bottom: Color) {
    c.rect_fill(0.0, 0.0, 1080.0, 1920.0,
                Fill::linear(0.0, 0.0, 0.0, 1920.0, &[(0.0, top), (1.0, bottom)]));
}

/// Sintesis musik sederhana (arpeggio + beat) ke wav 16-bit mono.
fn synth_wav(path: &PathBuf) {
    let sr = 22050u32;
    let n = (DUR * sr as f32) as usize;
    let notes = [261.63f32, 329.63, 392.0, 523.25, 392.0, 329.63, 440.0, 587.33];
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let step = (t * 2.0) as usize;
        let f = notes[step % notes.len()];
        let env = (-(t * 2.0).fract() * 3.0).exp();
        let beat = if (t * 2.0).fract() < 0.08 { 0.9 } else { 0.0 };
        let v = (0.45 * env * (std::f32::consts::TAU * f * t).sin()
            + 0.2 * env * (std::f32::consts::TAU * f * 2.0 * t).sin()
            + beat * 0.5 * (std::f32::consts::TAU * 65.0 * t).sin())
            .clamp(-1.0, 1.0);
        data.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
    }
    let mut wav = Vec::new();
    let byte_rate = sr * 2;
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).expect("tulis wav demo");
}

fn main() {
    let out = std::env::var("VOX_V3_OUT").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap())
            .join("workspace/your_files/vox-engine-v3/demo-v030.mp4")
    });
    std::fs::create_dir_all(out.parent().unwrap()).unwrap();
    let wav = std::env::temp_dir().join("vox-v030-demo.wav");
    synth_wav(&wav);
    let waveform = smooth_levels(&audio_waveform(&wav, (DUR * FPS as f32) as usize), 5);
    let spectra = audio_spectrum_series(&wav, 18, 0.25, (DUR / 0.25) as usize);

    let mut assets = Assets::load(
        &PathBuf::from("."),
        &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    assets.add_font("serif",
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")).unwrap();
    assets.add_font("mono",
        &PathBuf::from("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf")).unwrap();

    // Sprite untuk mesh warp: bendera prosedural.
    let sprite = {
        let font = load_font_file(
            &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")).unwrap();
        let mut c = Canvas::new(760, 500, rgb(255, 255, 255), font);
        c.rect_fill(0.0, 0.0, 760.0, 500.0,
                    Fill::linear(0.0, 0.0, 760.0, 500.0,
                                 &[(0.0, rgb(255, 120, 60)), (0.5, rgb(240, 60, 110)),
                                   (1.0, rgb(90, 60, 220))]));
        c.rect_fill(0.0, 0.0, 760.0, 500.0,
                    Fill::pattern(pattern_dots(rgba(0, 0, 0, 0), rgba(255, 255, 255, 90),
                                               7.0, 64), 1.0, (0.0, 0.0)));
        c.circle(380.0, 215.0, 105.0, rgb(255, 220, 80));
        c.text_center_styled(380.0, 400.0, "MESH WARP", 72.0, rgb(255, 255, 255),
                             6.0, rgba(30, 10, 60, 220));
        Arc::new(c.pixmap)
    };

    let cfg = ExportPreset::Shorts.config(FPS, (DUR * FPS as f32) as u32);
    let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        let t = ctx.time();
        let scene = ((t / SCENE) as usize).min(SCENES - 1);
        let lt = t - scene as f32 * SCENE;
        let draw_scene = |c: &mut Canvas, idx: usize, lt: f32, gt: f32| {
            match idx {
                0 => {
                    // Pattern + kamera zoom/pan + teks outline + font bernama
                    let cam = camera_move(
                        Camera::new(540.0, 1050.0, 0.92),
                        Camera::new(540.0, 900.0, 1.16),
                        lt, 0.0, SCENE, easing::ease_in_out_cubic);
                    c.with_camera(cam, |c| {
                        c.rect_fill(-200.0, -200.0, 1480.0, 2320.0,
                            Fill::Pattern(PatternFill::new(
                                pattern_dots(rgb(16, 22, 52), rgb(52, 80, 160), 9.0, 72),
                                1.0, (lt * 14.0, lt * 9.0))));
                        c.circle(540.0, 760.0, 215.0, rgb(255, 200, 60));
                        c.highlight_ellipse(465.0, 680.0, 120.0, 55.0, -25.0, 0.55);
                        c.text_center_styled(540.0, 770.0, "vox", 190.0,
                                             rgb(20, 24, 60), 0.0, rgb(0, 0, 0));
                    });
                    c.text_center_styled(540.0, 1180.0, "vox-engine", 128.0,
                                         rgb(255, 255, 255), 10.0, rgb(10, 14, 40));
                    c.text_center_styled(540.0, 1330.0, "v0.3.0", 92.0,
                                         rgb(255, 210, 60), 8.0, rgb(10, 14, 40));
                    c.with_font("serif", |c| {
                        c.text_center(540.0, 1470.0, "pattern · kamera · outline", 46.0,
                                      rgb(190, 210, 255));
                    });
                    c.vignette(0.55, rgb(4, 6, 20));
                    label(c, "1 · PATTERN + KAMERA");
                }
                1 => {
                    // Pattern fill + drop shadow berwarna + inner glow + light
                    bg_gradient(c, rgb(240, 244, 255), rgb(205, 220, 250));
                    c.drop_shadow_rounded_rect(110.0, 470.0, 860.0, 430.0, 48.0,
                        Fill::Pattern(PatternFill::new(
                            pattern_checker(rgb(255, 110, 90), rgb(255, 240, 230), 54),
                            1.0, (lt * 30.0, 0.0))),
                        ShadowStyle::new(0.0, 34.0, 26.0, rgb(220, 70, 60)));
                    c.drop_shadow_rounded_rect(110.0, 1010.0, 860.0, 430.0, 48.0,
                        Fill::Pattern(PatternFill::new(
                            pattern_stripes(rgb(30, 90, 200), rgb(120, 200, 255), 42),
                            1.0, (0.0, 0.0)).rotated(24.0)),
                        ShadowStyle::new(0.0, 34.0, 26.0, rgb(40, 80, 200)));
                    c.rounded_rect_fill(190.0, 1540.0, 700.0, 190.0, 40.0, rgb(18, 24, 48));
                    c.inner_glow_rounded_rect(190.0, 1540.0, 700.0, 190.0, 40.0,
                                              rgb(0, 220, 255), 1.0);
                    c.text_center(540.0, 1638.0, "inner glow", 58.0, rgb(220, 250, 255));
                    let lx = 540.0 + 360.0 * (lt * 1.6).cos();
                    let ly = 700.0 + 260.0 * (lt * 1.6).sin();
                    c.radial_light(lx, ly, 520.0, rgb(255, 230, 170), 0.85);
                    label(c, "2 · SHADOW + LIGHTING");
                }
                2 => {
                    // Blur layer + glow neon + frosted blur_region
                    bg_gradient(c, rgb(8, 10, 30), rgb(26, 10, 52));
                    c.blur_layer(22.0, |c| {
                        for i in 0..7 {
                            let x = 140.0 + (i as f32 * 137.0 + lt * 40.0) % 820.0;
                            let y = 480.0 + (i as f32 * 211.0) % 760.0;
                            c.circle(x, y, 95.0,
                                     [rgb(255, 80, 160), rgb(60, 200, 255),
                                      rgb(255, 200, 60)][i % 3]);
                        }
                    });
                    c.glow(rgb(0, 230, 255), 26.0, 2.2, |c| {
                        c.text_center_styled(540.0, 880.0, "GLOW", 210.0,
                                             rgb(230, 255, 255), 0.0, rgb(0, 0, 0));
                    });
                    c.glow(rgb(255, 60, 180), 20.0, 2.0, |c| {
                        c.ring(540.0, 1240.0, 130.0, 16.0, rgb(255, 220, 245), 1.0);
                    });
                    c.rect_fill(90.0, 1480.0, 900.0, 300.0,
                        Fill::pattern(pattern_checker(rgb(255, 140, 60), rgb(60, 60, 160), 46),
                                      1.0, (lt * 22.0, 0.0)));
                    c.blur_region(150.0, 1530.0, 780.0, 200.0, 14.0, 36.0);
                    c.rounded_rect_stroke(150.0, 1530.0, 780.0, 200.0, 36.0,
                                          &StrokeStyle::new(3.0, rgba(255, 255, 255, 160)));
                    c.text_center_styled(540.0, 1632.0, "frosted blur", 56.0,
                                         rgb(255, 255, 255), 5.0, rgba(0, 0, 0, 180));
                    label(c, "3 · BLUR + GLOW");
                }
                3 => {
                    // Mesh warp bendera
                    bg_gradient(c, rgb(150, 215, 255), rgb(235, 248, 255));
                    c.circle(880.0, 430.0, 90.0, rgb(255, 225, 110));
                    c.rect(196.0, 560.0, 16.0, 980.0, rgb(90, 70, 60));
                    let mesh = MeshWarp::wave(12, 7, 0.055, lt * 5.2);
                    c.mesh_warp_image(&sprite, 212.0, 590.0, 760.0, 500.0, &mesh, 1.0);
                    c.text_center_styled(540.0, 1330.0, "grid titik kontrol", 52.0,
                                         rgb(20, 50, 90), 0.0, rgb(0, 0, 0));
                    c.with_font("mono", |c| {
                        c.text_center(540.0, 1430.0, "MeshWarp::wave(12, 7, ..)", 42.0,
                                      rgb(60, 90, 130));
                    });
                    label(c, "4 · MESH WARP");
                }
                4 => {
                    // Partikel deterministik
                    bg_gradient(c, rgb(30, 16, 70), rgb(90, 30, 110));
                    let mut confetti = ParticleEmitter::confetti((540.0, 380.0));
                    confetti.count = 110;
                    confetti.spread = (980.0, 60.0);
                    confetti.seed = 7;
                    confetti.size = 22.0;
                    confetti.draw(c, lt);
                    let mut sparkle = ParticleEmitter::sparkle((540.0, 950.0));
                    sparkle.count = 90;
                    sparkle.spread = (940.0, 900.0);
                    sparkle.seed = 11;
                    sparkle.draw(c, lt);
                    let mut bubble = ParticleEmitter::bubble((540.0, 1760.0));
                    bubble.count = 42;
                    bubble.spread = (920.0, 80.0);
                    bubble.seed = 13;
                    bubble.draw(c, lt);
                    c.text_center_styled(540.0, 980.0, "confetti · sparkle · bubble",
                                         54.0, rgb(255, 255, 255), 6.0,
                                         rgba(20, 8, 40, 200));
                    label(c, "5 · PARTIKEL SEEDED");
                }
                5 => {
                    // Audio-reactive dari wav demo
                    bg_gradient(c, rgb(10, 14, 34), rgb(16, 40, 60));
                    let spec = &spectra[((gt / 0.25) as usize).min(spectra.len() - 1)];
                    let ar = AudioReactive::new(
                        audio_level_at(&waveform, gt, DUR), spec.clone());
                    let r = ar.scale(190.0, 0.55);
                    c.glow(rgb(80, 255, 190), 24.0, 1.6, |c| {
                        c.circle(540.0, 780.0, r, rgb(40, 230, 170));
                    });
                    c.text_center_styled(540.0, 782.0, "♪", 150.0,
                                         rgb(8, 40, 34), 0.0, rgb(0, 0, 0));
                    for i in 0..18 {
                        let h = 60.0 + ar.bar(i) * 430.0;
                        let x = 105.0 + i as f32 * 50.0;
                        c.rounded_rect_fill(x, 1520.0 - h, 34.0, h, 14.0,
                            Fill::linear(0.0, 1520.0 - h, 0.0, 1520.0,
                                         &[(0.0, rgb(255, 210, 60)),
                                           (1.0, rgb(255, 90, 120))]));
                    }
                    c.text_center(540.0, 1630.0, "level + spektrum menggerakkan skala",
                                  42.0, rgb(190, 230, 255));
                    label(c, "6 · AUDIO-REACTIVE");
                }
                _ => {
                    // Caption karaoke + zona aman + preset; hard cut di tengah
                    let second = lt >= 1.5;
                    if second {
                        bg_gradient(c, rgb(255, 180, 70), rgb(255, 110, 90));
                    } else {
                        bg_gradient(c, rgb(70, 160, 255), rgb(40, 90, 220));
                    }
                    let (sx, sy, sw, sh) = ExportPreset::Shorts.safe_zone();
                    c.rounded_rect_stroke(sx, sy, sw, sh, 28.0,
                        &StrokeStyle::new(4.0, rgba(255, 255, 255, 190))
                            .dashed(&[26.0, 18.0]));
                    c.text_center_styled(540.0, sy + 70.0, "zona aman UI", 44.0,
                                         rgb(255, 255, 255), 5.0, rgba(0, 0, 0, 160));
                    let words = caption_words(
                        "caption kata per kata menyorot kata yang sedang dibaca sekarang",
                        0.15, 0.27);
                    let style = CaptionStyle { size: 66.0, ..Default::default() };
                    c.karaoke_caption(&words, lt, 540.0, 1080.0, &style);
                    c.text_center_styled(540.0, 1420.0, "Shorts 1080×1920", 58.0,
                                         rgb(255, 255, 255), 6.0, rgba(0, 0, 0, 170));
                    c.text_center_styled(540.0, 1520.0, "16:9 · 1:1 · 720p juga ada",
                                         44.0, rgb(255, 255, 255), 5.0,
                                         rgba(0, 0, 0, 160));
                    label(c, "7 · KARAOKE + PRESET");
                }
            }
        };
        // Transisi 0,45 dtk di awal adegan (kecuali adegan pertama);
        // jenis bergilir, adegan terakhir masuk dengan hard cut.
        let kinds = [Transition::Fade, Transition::SlideLeft,
                     Transition::WipeDiagonal, Transition::Zoom,
                     Transition::SlideUp, Transition::HardCut];
        if scene > 0 && lt < 0.45 {
            let prev = scene - 1;
            render_transition(c, lt / 0.45, kinds[prev],
                |c| draw_scene(c, prev, SCENE + lt, t),
                |c| draw_scene(c, scene, lt, t));
        } else {
            draw_scene(c, scene, lt, t);
        }
    };

    if let Ok(spec) = std::env::var("VOX_V3_STILL") {
        let (frame, path) = spec.split_once(':').unwrap();
        render_still(cfg, frame.parse().unwrap(), &assets, rgb(0, 0, 0),
                     &comp, &PathBuf::from(path));
        println!("still {frame} -> {path}");
        return;
    }
    let opts = RenderOpts {
        out: out.clone(),
        audio_files: vec![wav.clone()],
        threads: 4,
        crf: 20,
    };
    let elapsed = render_video(cfg, &assets, rgb(0, 0, 0), &comp, &opts);
    println!("demo v0.3.0 -> {} ({:.1}s render, {} frame {}x{})",
             out.display(), elapsed.as_secs_f32(),
             cfg.duration_in_frames, cfg.width, cfg.height);
}
