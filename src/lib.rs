//! vox-engine — alternatif Remotion yang efisien untuk produksi kita.
//!
//! Pemetaan API Remotion -> vox-engine:
//! - `<Composition>`        -> `VideoConfig` + fungsi komposisi `fn(&FrameCtx, &mut Canvas)`
//! - `useCurrentFrame()`    -> `ctx.frame`
//! - `useVideoConfig()`     -> `ctx.config`
//! - `<Sequence from durationInFrames>` -> `Sequence::new(from, duration)` + `ctx.local(seq)`
//! - `spring()`             -> `spring(frame, fps, SpringConfig)` (osilator teredam analitik)
//! - `interpolate()`        -> `interpolate(frame, input, output, easing)`
//! - `Easing.*`             -> modul `easing`
//! - `<Img src={staticFile()}>` -> `Assets::image(name)` + `canvas.image(...)`
//! - `<Audio>`              -> trek audio di-mux ffmpeg saat render (concat per Sequence)
//! - renderMedia (Chrome screenshot/frame) -> raster tiny-skia langsung, paralel, pipe ke ffmpeg
//! - renderStill            -> `render_still()`
//! - render GIF             -> `render_gif()` (palettegen ffmpeg)

use ab_glyph::{Font, FontArc, Glyph, PxScale, ScaleFont};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use tiny_skia::{
    Color, FillRule, Paint, PathBuilder, Pixmap, PixmapPaint, Rect, Stroke, Transform,
};

#[derive(Clone, Copy, Debug)]
pub struct VideoConfig {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub duration_in_frames: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameCtx {
    pub frame: u32,
    pub config: VideoConfig,
}

impl FrameCtx {
    pub fn fps(&self) -> f32 {
        self.config.fps as f32
    }
    pub fn time(&self) -> f32 {
        self.frame as f32 / self.fps()
    }
    /// Frame lokal di dalam Sequence (seperti useCurrentFrame di dalam <Sequence>).
    pub fn local(&self, seq: Sequence) -> Option<FrameCtx> {
        if self.frame >= seq.from && self.frame < seq.from + seq.duration_in_frames {
            Some(FrameCtx {
                frame: self.frame - seq.from,
                config: self.config,
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub from: u32,
    pub duration_in_frames: u32,
}
impl Sequence {
    pub fn new(from: u32, duration_in_frames: u32) -> Self {
        Self { from, duration_in_frames }
    }
}

// ---------- Animasi: spring & interpolate (inti Remotion) ----------

#[derive(Clone, Copy, Debug)]
pub struct SpringConfig {
    pub damping: f32,
    pub stiffness: f32,
    pub mass: f32,
}
impl Default for SpringConfig {
    fn default() -> Self {
        Self { damping: 10.0, stiffness: 100.0, mass: 1.0 }
    }
}
impl SpringConfig {
    pub fn bouncy() -> Self { Self { damping: 8.0, stiffness: 180.0, mass: 1.0 } }
    pub fn smooth() -> Self { Self { damping: 26.0, stiffness: 120.0, mass: 1.0 } }
    pub fn snappy() -> Self { Self { damping: 18.0, stiffness: 260.0, mass: 1.0 } }
}

/// Spring analitik osilator teredam dari 0 -> 1 (setara spring() Remotion).
/// Overshoot alami bila underdamped; inilah yang membuat gerak terasa hidup,
/// bukan easing linear/kubik yang kaku.
pub fn spring(frame: f32, fps: f32, cfg: SpringConfig) -> f32 {
    if frame <= 0.0 {
        return 0.0;
    }
    let t = frame / fps;
    let omega = (cfg.stiffness / cfg.mass).sqrt();
    let zeta = cfg.damping / (2.0 * (cfg.stiffness * cfg.mass).sqrt());
    if zeta < 1.0 {
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        let env = (-zeta * omega * t).exp();
        1.0 - env * ((wd * t).cos() + (zeta * omega / wd) * (wd * t).sin())
    } else {
        let r1 = -omega * (zeta - (zeta * zeta - 1.0).sqrt());
        let r2 = -omega * (zeta + (zeta * zeta - 1.0).sqrt());
        1.0 - (r2 * (r1 * t).exp() - r1 * (r2 * t).exp()) / (r2 - r1)
    }
}

pub mod easing {
    pub fn linear(t: f32) -> f32 { t }
    pub fn ease_out_cubic(t: f32) -> f32 { 1.0 - (1.0 - t).powi(3) }
    pub fn ease_in_out_cubic(t: f32) -> f32 {
        if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 }
    }
    pub fn ease_out_back(t: f32) -> f32 {
        let c1 = 1.70158f32;
        let c3 = c1 + 1.0;
        1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
    }
    pub fn ease_out_elastic(t: f32) -> f32 {
        if t <= 0.0 { return 0.0; }
        if t >= 1.0 { return 1.0; }
        let c4 = (2.0 * std::f32::consts::PI) / 3.0;
        2f32.powf(-10.0 * t) * ((t * 10.0 - 0.75) * c4).sin() + 1.0
    }
}

/// interpolate() Remotion: petakan frame ke rentang output, clamp di ujung.
pub fn interpolate(frame: f32, input: &[f32], output: &[f32], ease: fn(f32) -> f32) -> f32 {
    assert_eq!(input.len(), output.len());
    if frame <= input[0] {
        return output[0];
    }
    for i in 1..input.len() {
        if frame <= input[i] {
            let t = (frame - input[i - 1]) / (input[i] - input[i - 1]);
            return output[i - 1] + (output[i] - output[i - 1]) * ease(t.clamp(0.0, 1.0));
        }
    }
    *output.last().unwrap()
}

pub fn clamp01(t: f32) -> f32 { t.clamp(0.0, 1.0) }
/// Progres 0..1 dari detik `start` selama `dur` detik.
pub fn progress(t: f32, start: f32, dur: f32) -> f32 {
    clamp01((t - start) / dur)
}

// ---------- Aset (staticFile) ----------

pub struct Assets {
    dir: PathBuf,
    images: HashMap<String, Arc<Pixmap>>,
    layers: HashMap<String, Arc<LayerImage>>,
    font: FontArc,
}

/// Layer full-canvas (mis. hasil VectorCraft) yang border transparannya
/// sudah dipangkas saat load. `offset`/`orig_size` menjaga koordinat
/// aslinya, jadi pivot dan posisi tidak berubah — yang dibuang hanya
/// piksel transparan yang selama ini ikut diraster tiap frame.
/// Pada demo refimg Materi 10 (45 layer 1920x1080) ini menyisakan
/// ~14% piksel dari total full-canvas.
pub struct LayerImage {
    pub pixmap: Arc<Pixmap>,
    pub offset: (f32, f32),
    pub orig_size: (f32, f32),
}

fn premultiplied_pixmap(img: &image::RgbaImage) -> Pixmap {
    let (w, h) = img.dimensions();
    let mut pm = Pixmap::new(w.max(1), h.max(1)).expect("pixmap aset");
    // tiny-skia menyimpan premultiplied alpha
    for (dst, src) in pm.data_mut().chunks_exact_mut(4).zip(img.pixels()) {
        let a = src[3] as u32;
        dst[0] = (src[0] as u32 * a / 255) as u8;
        dst[1] = (src[1] as u32 * a / 255) as u8;
        dst[2] = (src[2] as u32 * a / 255) as u8;
        dst[3] = src[3];
    }
    pm
}

/// Pangkas border transparan (alpha == 0); kembalikan (gambar, offset).
fn trim_transparent(img: &image::RgbaImage) -> (image::RgbaImage, (u32, u32)) {
    let (w, h) = img.dimensions();
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for (x, y, px) in img.enumerate_pixels() {
        if px[3] > 0 {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x + 1);
            max_y = max_y.max(y + 1);
        }
    }
    if max_x == 0 {
        // Sepenuhnya transparan: 1x1 kosong, offset 0.
        return (image::RgbaImage::new(1, 1), (0, 0));
    }
    let cropped = image::imageops::crop_imm(img, min_x, min_y, max_x - min_x, max_y - min_y)
        .to_image();
    (cropped, (min_x, min_y))
}

impl Assets {
    pub fn load(dir: &Path, image_names: &[&str], font_path: &Path) -> Self {
        let mut images = HashMap::new();
        for name in image_names {
            let path = dir.join(name);
            let img = image::open(&path)
                .unwrap_or_else(|e| panic!("gagal buka aset {}: {e}", path.display()))
                .to_rgba8();
            images.insert(name.to_string(), Arc::new(premultiplied_pixmap(&img)));
        }
        let font_data = std::fs::read(font_path).expect("font tidak ditemukan");
        let font = FontArc::try_from_vec(font_data).expect("font tidak valid");
        Self { dir: dir.to_path_buf(), images, layers: HashMap::new(), font }
    }
    pub fn image(&self, name: &str) -> Arc<Pixmap> {
        self.images.get(name).unwrap_or_else(|| panic!("aset {name} belum dimuat")).clone()
    }
    /// Muat layer full-canvas dengan border transparan terpangkas.
    /// Gambar dengan `Canvas::layer`, koordinat tetap koordinat canvas asal.
    pub fn add_layers(&mut self, layer_names: &[&str]) {
        for name in layer_names {
            let path = self.dir.join(name);
            let img = image::open(&path)
                .unwrap_or_else(|e| panic!("gagal buka layer {}: {e}", path.display()))
                .to_rgba8();
            let orig_size = (img.width() as f32, img.height() as f32);
            let (cropped, offset) = trim_transparent(&img);
            self.layers.insert(
                name.to_string(),
                Arc::new(LayerImage {
                    pixmap: Arc::new(premultiplied_pixmap(&cropped)),
                    offset: (offset.0 as f32, offset.1 as f32),
                    orig_size,
                }),
            );
        }
    }
    pub fn layer(&self, name: &str) -> Arc<LayerImage> {
        self.layers
            .get(name)
            .unwrap_or_else(|| panic!("layer {name} belum dimuat (add_layers)"))
            .clone()
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

// ---------- Canvas ----------

pub fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgba8(r, g, b, 255)
}
pub fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::from_rgba8(r, g, b, a)
}

pub struct Canvas {
    pub pixmap: Pixmap,
    font: FontArc,
}

impl Canvas {
    pub fn new(w: u32, h: u32, bg: Color, font: FontArc) -> Self {
        let mut pixmap = Pixmap::new(w, h).expect("pixmap canvas");
        pixmap.fill(bg);
        Self { pixmap, font }
    }

    fn paint(color: Color) -> Paint<'static> {
        let mut p = Paint::default();
        p.set_color(color);
        p.anti_alias = true;
        p
    }

    pub fn rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, color: Color) {
        let r = r.min(w / 2.0).min(h / 2.0);
        let mut pb = PathBuilder::new();
        pb.move_to(x + r, y);
        pb.line_to(x + w - r, y);
        pb.quad_to(x + w, y, x + w, y + r);
        pb.line_to(x + w, y + h - r);
        pb.quad_to(x + w, y + h, x + w - r, y + h);
        pb.line_to(x + r, y + h);
        pb.quad_to(x, y + h, x, y + h - r);
        pb.line_to(x, y + r);
        pb.quad_to(x, y, x + r, y);
        pb.close();
        if let Some(path) = pb.finish() {
            self.pixmap.fill_path(&path, &Self::paint(color), FillRule::Winding, Transform::identity(), None);
        }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color) {
        if let Some(rect) = Rect::from_xywh(x, y, w, h) {
            self.pixmap.fill_rect(rect, &Self::paint(color), Transform::identity(), None);
        }
    }

    pub fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, color: Color) {
        if rx <= 0.0 || ry <= 0.0 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.push_oval(Rect::from_xywh(cx - rx, cy - ry, rx * 2.0, ry * 2.0).unwrap());
        if let Some(path) = pb.finish() {
            self.pixmap.fill_path(&path, &Self::paint(color), FillRule::Winding, Transform::identity(), None);
        }
    }

    pub fn circle(&mut self, cx: f32, cy: f32, r: f32, color: Color) {
        self.ellipse(cx, cy, r, r, color);
    }

    /// Cincin (ring) dengan ketebalan stroke; `sweep` 0..1 untuk arc draw-on.
    pub fn ring(&mut self, cx: f32, cy: f32, r: f32, thickness: f32, color: Color, sweep: f32) {
        if sweep <= 0.0 {
            return;
        }
        let mut pb = PathBuilder::new();
        let steps = 96;
        let total = sweep.clamp(0.0, 1.0) * std::f32::consts::TAU;
        for i in 0..=steps {
            let a = -std::f32::consts::FRAC_PI_2 + total * i as f32 / steps as f32;
            let (x, y) = (cx + r * a.cos(), cy + r * a.sin());
            if i == 0 { pb.move_to(x, y) } else { pb.line_to(x, y) }
        }
        if let Some(path) = pb.finish() {
            let stroke = Stroke { width: thickness, ..Default::default() };
            self.pixmap.stroke_path(&path, &Self::paint(color), &stroke, Transform::identity(), None);
        }
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, width: f32, color: Color) {
        let mut pb = PathBuilder::new();
        pb.move_to(x1, y1);
        pb.line_to(x2, y2);
        if let Some(path) = pb.finish() {
            let stroke = Stroke { width, ..Default::default() };
            self.pixmap.stroke_path(&path, &Self::paint(color), &stroke, Transform::identity(), None);
        }
    }

    pub fn text_width(&self, text: &str, size: f32) -> f32 {
        let scaled = self.font.as_scaled(PxScale::from(size));
        text.chars().map(|c| scaled.h_advance(self.font.glyph_id(c))).sum()
    }

    /// Teks rata tengah di (cx, cy).
    pub fn text_center(&mut self, cx: f32, cy: f32, text: &str, size: f32, color: Color) {
        let w = self.text_width(text, size);
        self.text_left(cx - w / 2.0, cy, text, size, color);
    }

    pub fn text_left(&mut self, x: f32, cy: f32, text: &str, size: f32, color: Color) {
        let scale = PxScale::from(size);
        let scaled = self.font.as_scaled(scale);
        let ascent = scaled.ascent();
        let descent = scaled.descent();
        let baseline = cy + (ascent + descent) / 2.0;
        let (cr, cg, cb, ca) = (
            (color.red() * 255.0) as f32,
            (color.green() * 255.0) as f32,
            (color.blue() * 255.0) as f32,
            color.alpha(),
        );
        let mut pen_x = x;
        let (pw, ph) = (self.pixmap.width() as i32, self.pixmap.height() as i32);
        let data = self.pixmap.data_mut();
        for ch in text.chars() {
            let gid = self.font.glyph_id(ch);
            let advance = scaled.h_advance(gid);
            let glyph: Glyph = gid.with_scale_and_position(scale, ab_glyph::point(pen_x, baseline));
            if let Some(outlined) = self.font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, coverage| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px < 0 || py < 0 || px >= pw || py >= ph {
                        return;
                    }
                    let idx = ((py * pw + px) * 4) as usize;
                    let a = coverage * ca;
                    // composite over premultiplied
                    data[idx] = (cr * a + data[idx] as f32 * (1.0 - a)) as u8;
                    data[idx + 1] = (cg * a + data[idx + 1] as f32 * (1.0 - a)) as u8;
                    data[idx + 2] = (cb * a + data[idx + 2] as f32 * (1.0 - a)) as u8;
                    data[idx + 3] = (255.0 * a + data[idx + 3] as f32 * (1.0 - a)) as u8;
                });
            }
            pen_x += advance;
        }
    }

    /// Gambar PNG berpusat di (cx, cy) dengan tinggi target, rotasi derajat,
    /// skala x/y terpisah (squash-and-stretch), flip horizontal, opacity.
    #[allow(clippy::too_many_arguments)]
    pub fn image(
        &mut self,
        img: &Pixmap,
        cx: f32,
        cy: f32,
        height: f32,
        scale_x: f32,
        scale_y: f32,
        rotate_deg: f32,
        flip: bool,
        opacity: f32,
    ) {
        if opacity <= 0.0 || height <= 0.0 {
            return;
        }
        let s = height / img.height() as f32;
        let sx = s * scale_x * if flip { -1.0 } else { 1.0 };
        let sy = s * scale_y;
        let transform = Transform::from_translate(cx, cy)
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(
                -(img.width() as f32) / 2.0,
                -(img.height() as f32) / 2.0,
            ));
        let paint = PixmapPaint { opacity: opacity.clamp(0.0, 1.0), ..Default::default() };
        self.pixmap.draw_pixmap(0, 0, img.as_ref(), &paint, transform, None);
    }

    /// Seperti `image`, tapi rotasi/skala berporos pada `pivot`
    /// (koordinat piksel gambar asal, mis. bahu/leher/antena rig maskot —
    /// setara bone Rive/Lottie). (`px`, `py`) adalah posisi pivot itu di
    /// canvas; `height` tinggi target gambar utuh.
    #[allow(clippy::too_many_arguments)]
    pub fn image_pivot(
        &mut self,
        img: &Pixmap,
        px: f32,
        py: f32,
        height: f32,
        scale_x: f32,
        scale_y: f32,
        rotate_deg: f32,
        flip: bool,
        opacity: f32,
        pivot: (f32, f32),
    ) {
        if opacity <= 0.0 || height <= 0.0 {
            return;
        }
        let s = height / img.height() as f32;
        let sx = s * scale_x * if flip { -1.0 } else { 1.0 };
        let sy = s * scale_y;
        let transform = Transform::from_translate(px, py)
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(-pivot.0, -pivot.1));
        let paint = PixmapPaint { opacity: opacity.clamp(0.0, 1.0), ..Default::default() };
        self.pixmap.draw_pixmap(0, 0, img.as_ref(), &paint, transform, None);
    }

    /// Gambar `LayerImage` terpangkas dengan poros `pivot` dalam koordinat
    /// canvas asal layer (mis. 1920x1080). (`px`, `py`) posisi pivot di
    /// canvas tujuan; `height` tinggi target canvas asal layer.
    /// Hasil visual sama dengan menggambar layer full-canvas, tanpa
    /// meraster border transparannya.
    #[allow(clippy::too_many_arguments)]
    pub fn layer(
        &mut self,
        layer: &LayerImage,
        px: f32,
        py: f32,
        height: f32,
        scale_x: f32,
        scale_y: f32,
        rotate_deg: f32,
        flip: bool,
        opacity: f32,
        pivot: (f32, f32),
    ) {
        if opacity <= 0.0 || height <= 0.0 {
            return;
        }
        let s = height / layer.orig_size.1;
        let sx = s * scale_x * if flip { -1.0 } else { 1.0 };
        let sy = s * scale_y;
        // Pivot dalam koordinat pixmap terpangkas = pivot asal - offset.
        let transform = Transform::from_translate(px, py)
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(
                -(pivot.0 - layer.offset.0),
                -(pivot.1 - layer.offset.1),
            ));
        let paint = PixmapPaint { opacity: opacity.clamp(0.0, 1.0), ..Default::default() };
        self.pixmap
            .draw_pixmap(0, 0, layer.pixmap.as_ref().as_ref(), &paint, transform, None);
    }
}

// ---------- Render ----------

pub type Composition = dyn Fn(&FrameCtx, &Assets, &mut Canvas) + Sync;

/// Render satu frame ke buffer RGB.
pub fn render_frame_rgb(
    cfg: VideoConfig,
    frame: u32,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
) -> Vec<u8> {
    let ctx = FrameCtx { frame, config: cfg };
    let mut canvas = Canvas::new(cfg.width, cfg.height, bg, assets.font.clone());
    comp(&ctx, assets, &mut canvas);
    let mut rgb = Vec::with_capacity((cfg.width * cfg.height * 3) as usize);
    for px in canvas.pixmap.data().chunks_exact(4) {
        rgb.extend_from_slice(&px[0..3]);
    }
    rgb
}

pub fn render_still(
    cfg: VideoConfig,
    frame: u32,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    out: &Path,
) {
    let ctx = FrameCtx { frame, config: cfg };
    let mut canvas = Canvas::new(cfg.width, cfg.height, bg, assets.font.clone());
    comp(&ctx, assets, &mut canvas);
    canvas.pixmap.save_png(out).expect("simpan still");
}

pub struct RenderOpts {
    pub out: PathBuf,
    /// File audio per Sequence, di-concat berurutan (setara <Audio> per Sequence).
    pub audio_files: Vec<PathBuf>,
    pub threads: usize,
    pub crf: u32,
}

/// Render video: frame diraster paralel (chunk per thread), di-stream urut ke ffmpeg.
/// Tanpa browser, tanpa screenshot — inilah beda efisiensinya dari Remotion.
pub fn render_video(
    cfg: VideoConfig,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    opts: &RenderOpts,
) -> std::time::Duration {
    let start = std::time::Instant::now();
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{}x{}", cfg.width, cfg.height)])
        .args(["-r", &cfg.fps.to_string(), "-i", "-"]);
    for a in &opts.audio_files {
        cmd.arg("-i").arg(a);
    }
    if !opts.audio_files.is_empty() {
        let inputs: String = (1..=opts.audio_files.len())
            .map(|i| format!("[{i}:a]"))
            .collect::<Vec<_>>()
            .join("");
        cmd.args([
            "-filter_complex",
            &format!("{inputs}concat=n={}:v=0:a=1,apad[aout]", opts.audio_files.len()),
            "-map", "0:v", "-map", "[aout]",
            "-t", &format!("{:.3}", cfg.duration_in_frames as f32 / cfg.fps as f32),
        ]);
    }
    cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", &opts.crf.to_string(), "-preset", "veryfast"]);
    if !opts.audio_files.is_empty() {
        cmd.args(["-c:a", "aac"]);
    }
    cmd.arg(&opts.out).stdin(Stdio::piped()).stderr(Stdio::inherit());
    let mut child: Child = cmd.spawn().expect("jalankan ffmpeg");
    let mut stdin = child.stdin.take().unwrap();

    let total = cfg.duration_in_frames;
    let threads = opts.threads.max(1);
    let chunk = 30u32; // 1 detik per chunk
    let mut frame = 0;
    while frame < total {
        // render beberapa chunk paralel, tulis berurutan
        let batch_end = (frame + chunk * threads as u32).min(total);
        let ranges: Vec<(u32, u32)> = (frame..batch_end)
            .step_by(chunk as usize)
            .map(|s| (s, (s + chunk).min(batch_end)))
            .collect();
        let buffers: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .map(|&(s, e)| {
                    scope.spawn(move || {
                        let mut buf = Vec::new();
                        for f in s..e {
                            buf.extend_from_slice(&render_frame_rgb(cfg, f, assets, bg, comp));
                        }
                        buf
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for buf in buffers {
            stdin.write_all(&buf).expect("tulis frame ke ffmpeg");
        }
        frame = batch_end;
    }
    drop(stdin);
    let status = child.wait().expect("tunggu ffmpeg");
    assert!(status.success(), "ffmpeg gagal: {status}");
    start.elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_keeps_only_opaque_bbox_and_offset() {
        let mut img = image::RgbaImage::new(10, 8);
        img.put_pixel(3, 2, image::Rgba([255, 0, 0, 255]));
        img.put_pixel(6, 5, image::Rgba([0, 255, 0, 128]));
        let (cropped, offset) = trim_transparent(&img);
        assert_eq!(offset, (3, 2));
        assert_eq!(cropped.dimensions(), (4, 4));
        assert_eq!(cropped.get_pixel(0, 0)[3], 255);
        assert_eq!(cropped.get_pixel(3, 3)[3], 128);
    }

    #[test]
    fn trim_fully_transparent_is_1x1() {
        let img = image::RgbaImage::new(4, 4);
        let (cropped, offset) = trim_transparent(&img);
        assert_eq!(cropped.dimensions(), (1, 1));
        assert_eq!(offset, (0, 0));
    }
}
