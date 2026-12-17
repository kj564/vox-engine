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
    Color, FillRule, GradientStop, LinearGradient, Mask, Paint, Path as SkiaPath, PathBuilder, Pixmap,
    PixmapPaint, Point, RadialGradient, Rect, SpreadMode, Stroke, Transform,
};
/// Re-export tiny-skia: komposisi boleh memakai tipe raster tingkat rendah
/// (Path, Transform, Paint) tanpa menambah dependensi sendiri.
pub use tiny_skia;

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

#[derive(Clone)]
struct CanvasState {
    transform: Transform,
    mask: Option<Mask>,
    alpha: f32,
}

pub struct Canvas {
    pub pixmap: Pixmap,
    font: FontArc,
    state: CanvasState,
    stack: Vec<CanvasState>,
}

impl Canvas {
    pub fn new(w: u32, h: u32, bg: Color, font: FontArc) -> Self {
        let mut pixmap = Pixmap::new(w, h).expect("pixmap canvas");
        pixmap.fill(bg);
        Self {
            pixmap,
            font,
            state: CanvasState { transform: Transform::identity(), mask: None, alpha: 1.0 },
            stack: Vec::new(),
        }
    }

    fn paint(&self, color: Color) -> Paint<'static> {
        let mut p = Paint::default();
        p.set_color(scale_alpha(color, self.state.alpha));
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
            self.pixmap.fill_path(&path, &self.paint(color), FillRule::Winding, self.state.transform, self.state.mask.as_ref());
        }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color) {
        if let Some(rect) = Rect::from_xywh(x, y, w, h) {
            self.pixmap.fill_rect(rect, &self.paint(color), self.state.transform, self.state.mask.as_ref());
        }
    }

    pub fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, color: Color) {
        if rx <= 0.0 || ry <= 0.0 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.push_oval(Rect::from_xywh(cx - rx, cy - ry, rx * 2.0, ry * 2.0).unwrap());
        if let Some(path) = pb.finish() {
            self.pixmap.fill_path(&path, &self.paint(color), FillRule::Winding, self.state.transform, self.state.mask.as_ref());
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
            self.pixmap.stroke_path(&path, &self.paint(color), &stroke, self.state.transform, self.state.mask.as_ref());
        }
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, width: f32, color: Color) {
        let mut pb = PathBuilder::new();
        pb.move_to(x1, y1);
        pb.line_to(x2, y2);
        if let Some(path) = pb.finish() {
            let stroke = Stroke { width, ..Default::default() };
            self.pixmap.stroke_path(&path, &self.paint(color), &stroke, self.state.transform, self.state.mask.as_ref());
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
            color.alpha() * self.state.alpha,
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
                    if let Some(mask) = &self.state.mask {
                        if mask.data()[(py * pw + px) as usize] == 0 { return; }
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
        let transform = self.state.transform.pre_concat(Transform::from_translate(cx, cy))
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(
                -(img.width() as f32) / 2.0,
                -(img.height() as f32) / 2.0,
            ));
        let paint = PixmapPaint { opacity: (opacity * self.state.alpha).clamp(0.0, 1.0), ..Default::default() };
        self.pixmap.draw_pixmap(0, 0, img.as_ref(), &paint, transform, self.state.mask.as_ref());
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
        let transform = self.state.transform.pre_concat(Transform::from_translate(px, py))
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(-pivot.0, -pivot.1));
        let paint = PixmapPaint { opacity: (opacity * self.state.alpha).clamp(0.0, 1.0), ..Default::default() };
        self.pixmap.draw_pixmap(0, 0, img.as_ref(), &paint, transform, self.state.mask.as_ref());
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
        let transform = self.state.transform.pre_concat(Transform::from_translate(px, py))
            .pre_concat(Transform::from_rotate(rotate_deg))
            .pre_concat(Transform::from_scale(sx, sy))
            .pre_concat(Transform::from_translate(
                -(pivot.0 - layer.offset.0),
                -(pivot.1 - layer.offset.1),
            ));
        let paint = PixmapPaint { opacity: (opacity * self.state.alpha).clamp(0.0, 1.0), ..Default::default() };
        self.pixmap
            .draw_pixmap(0, 0, layer.pixmap.as_ref().as_ref(), &paint, transform, self.state.mask.as_ref());
    }
}

// ---------- API gambar v2: path, gradient, stroke, clip, transform ----------

fn scale_alpha(color: Color, alpha: f32) -> Color {
    Color::from_rgba(
        color.red(),
        color.green(),
        color.blue(),
        (color.alpha() * alpha).clamp(0.0, 1.0),
    )
    .unwrap_or(color)
}

/// Isian bentuk: warna solid atau gradient linear/radial multi-stop.
#[derive(Clone, Debug)]
pub enum Fill {
    Solid(Color),
    Linear { x1: f32, y1: f32, x2: f32, y2: f32, stops: Vec<(f32, Color)> },
    Radial { cx: f32, cy: f32, r: f32, stops: Vec<(f32, Color)> },
}
impl From<Color> for Fill {
    fn from(c: Color) -> Self { Fill::Solid(c) }
}
impl Fill {
    pub fn linear(x1: f32, y1: f32, x2: f32, y2: f32, stops: &[(f32, Color)]) -> Self {
        Fill::Linear { x1, y1, x2, y2, stops: stops.to_vec() }
    }
    pub fn radial(cx: f32, cy: f32, r: f32, stops: &[(f32, Color)]) -> Self {
        Fill::Radial { cx, cy, r, stops: stops.to_vec() }
    }
    fn paint(&self, alpha: f32) -> Paint<'static> {
        let mut p = Paint::default();
        p.anti_alias = true;
        let stops = |stops: &[(f32, Color)]| -> Vec<GradientStop> {
            stops.iter().map(|&(pos, c)| GradientStop::new(pos, scale_alpha(c, alpha))).collect()
        };
        match self {
            Fill::Solid(c) => p.set_color(scale_alpha(*c, alpha)),
            Fill::Linear { x1, y1, x2, y2, stops: s } => {
                if let Some(shader) = LinearGradient::new(
                    Point::from_xy(*x1, *y1), Point::from_xy(*x2, *y2),
                    stops(s), SpreadMode::Pad, Transform::identity(),
                ) { p.shader = shader; }
            }
            Fill::Radial { cx, cy, r, stops: s } => {
                if let Some(shader) = RadialGradient::new(
                    Point::from_xy(*cx, *cy), Point::from_xy(*cx, *cy), *r, stops(s),
                    SpreadMode::Pad, Transform::identity(),
                ) { p.shader = shader; }
            }
        }
        p
    }
}

/// Gaya garis tepi (stroke/outline): lebar, warna, cap/join, dash.
#[derive(Clone, Debug)]
pub struct StrokeStyle {
    pub width: f32,
    pub color: Color,
    pub round_cap: bool,
    pub round_join: bool,
    pub dash: Option<Vec<f32>>,
}
impl StrokeStyle {
    pub fn new(width: f32, color: Color) -> Self {
        Self { width, color, round_cap: true, round_join: true, dash: None }
    }
    pub fn dashed(mut self, dash: &[f32]) -> Self { self.dash = Some(dash.to_vec()); self }
    fn stroke(&self) -> Stroke {
        Stroke {
            width: self.width,
            line_cap: if self.round_cap { tiny_skia::LineCap::Round } else { tiny_skia::LineCap::Butt },
            line_join: if self.round_join { tiny_skia::LineJoin::Round } else { tiny_skia::LineJoin::Miter },
            dash: self.dash.as_ref().and_then(|d| tiny_skia::StrokeDash::new(d.clone(), 0.0)),
            ..Default::default()
        }
    }
}

/// Pembangun path bebas (polygon, kurva bezier, arc) — setara Path2D canvas.
#[derive(Default)]
pub struct Path2D {
    pb: PathBuilder,
}
impl Path2D {
    pub fn new() -> Self { Self::default() }
    pub fn move_to(&mut self, x: f32, y: f32) -> &mut Self { self.pb.move_to(x, y); self }
    pub fn line_to(&mut self, x: f32, y: f32) -> &mut Self { self.pb.line_to(x, y); self }
    pub fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) -> &mut Self {
        self.pb.quad_to(cx, cy, x, y); self
    }
    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) -> &mut Self {
        self.pb.cubic_to(c1x, c1y, c2x, c2y, x, y); self
    }
    /// Arc elips dari sudut `start_deg` sejauh `sweep_deg` (searah jarum jam).
    pub fn arc(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, start_deg: f32, sweep_deg: f32) -> &mut Self {
        let steps = ((sweep_deg.abs() / 6.0).ceil() as i32).max(2);
        for i in 0..=steps {
            let a = (start_deg + sweep_deg * i as f32 / steps as f32).to_radians();
            let (x, y) = (cx + rx * a.cos(), cy + ry * a.sin());
            if i == 0 { self.pb.move_to(x, y) } else { self.pb.line_to(x, y) }
        }
        self
    }
    pub fn close(&mut self) -> &mut Self { self.pb.close(); self }
    pub fn build(self) -> Option<SkiaPath> { self.pb.finish() }
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<SkiaPath> {
    let r = r.min(w / 2.0).min(h / 2.0).max(0.0);
    let mut p = Path2D::new();
    p.move_to(x + r, y).line_to(x + w - r, y).quad_to(x + w, y, x + w, y + r)
        .line_to(x + w, y + h - r).quad_to(x + w, y + h, x + w - r, y + h)
        .line_to(x + r, y + h).quad_to(x, y + h, x, y + h - r)
        .line_to(x, y + r).quad_to(x, y, x + r, y).close();
    p.build()
}
fn ellipse_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<SkiaPath> {
    if rx <= 0.0 || ry <= 0.0 { return None; }
    let mut pb = PathBuilder::new();
    pb.push_oval(Rect::from_xywh(cx - rx, cy - ry, rx * 2.0, ry * 2.0)?);
    pb.finish()
}

impl Canvas {
    // --- state: transform umum, alpha, clip (save/restore seperti canvas) ---
    pub fn save(&mut self) { self.stack.push(self.state.clone()); }
    pub fn restore(&mut self) {
        if let Some(s) = self.stack.pop() { self.state = s; }
    }
    pub fn translate(&mut self, x: f32, y: f32) {
        self.state.transform = self.state.transform.pre_concat(Transform::from_translate(x, y));
    }
    pub fn rotate_deg(&mut self, deg: f32) {
        self.state.transform = self.state.transform.pre_concat(Transform::from_rotate(deg));
    }
    pub fn scale(&mut self, sx: f32, sy: f32) {
        self.state.transform = self.state.transform.pre_concat(Transform::from_scale(sx, sy));
    }
    pub fn skew_deg(&mut self, x_deg: f32, y_deg: f32) {
        let t = Transform::from_row(1.0, y_deg.to_radians().tan(), x_deg.to_radians().tan(), 1.0, 0.0, 0.0);
        self.state.transform = self.state.transform.pre_concat(t);
    }
    /// Transform berporos pada pivot (bahahu/leher/sendiri rig): rotasi+skala
    /// mengelilingi titik itu, bukan origin.
    pub fn transform_pivot(&mut self, px: f32, py: f32, rotate_deg: f32, sx: f32, sy: f32) {
        self.translate(px, py);
        self.rotate_deg(rotate_deg);
        self.scale(sx, sy);
        self.translate(-px, -py);
    }
    pub fn set_alpha(&mut self, alpha: f32) {
        self.state.alpha = (self.state.alpha * alpha).clamp(0.0, 1.0);
    }
    /// Grup layer semantik bernama (mis. "earphone-kiri", "mata-kanan"):
    /// transform/alpha/clip di dalam closure tidak bocor keluar grup.
    pub fn group(&mut self, _name: &str, opacity: f32, draw: impl FnOnce(&mut Canvas)) {
        self.save();
        self.set_alpha(opacity);
        draw(self);
        self.restore();
    }
    /// Potong gambar berikutnya ke dalam path (intersect dengan clip aktif).
    pub fn clip_path(&mut self, path: &SkiaPath) {
        let (w, h) = (self.pixmap.width(), self.pixmap.height());
        let Some(mut mask) = Mask::new(w, h) else { return };
        mask.fill_path(path, FillRule::Winding, true, self.state.transform);
        if let Some(existing) = &self.state.mask {
            for (dst, src) in mask.data_mut().iter_mut().zip(existing.data()) {
                *dst = (*dst as u32 * *src as u32 / 255) as u8;
            }
        }
        self.state.mask = Some(mask);
    }
    pub fn clip_rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let mut p = Path2D::new();
        p.move_to(x, y).line_to(x + w, y).line_to(x + w, y + h).line_to(x, y + h).close();
        if let Some(path) = p.build() { self.clip_path(&path); }
    }
    pub fn clip_rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32) {
        if let Some(path) = rounded_rect_path(x, y, w, h, r) { self.clip_path(&path); }
    }
    pub fn clip_circle(&mut self, cx: f32, cy: f32, r: f32) {
        if let Some(path) = ellipse_path(cx, cy, r, r) { self.clip_path(&path); }
    }

    // --- bentuk bebas: path & polygon, fill gradient + stroke ---
    pub fn fill_path(&mut self, path: &SkiaPath, fill: impl Into<Fill>) {
        let paint = fill.into().paint(self.state.alpha);
        self.pixmap.fill_path(path, &paint, FillRule::Winding, self.state.transform, self.state.mask.as_ref());
    }
    pub fn stroke_path(&mut self, path: &SkiaPath, style: &StrokeStyle) {
        let paint = self.paint(style.color);
        self.pixmap.stroke_path(path, &paint, &style.stroke(), self.state.transform, self.state.mask.as_ref());
    }
    pub fn polygon(&mut self, points: &[(f32, f32)], fill: impl Into<Fill>) {
        if points.len() < 3 { return; }
        let mut p = Path2D::new();
        p.move_to(points[0].0, points[0].1);
        for &(x, y) in &points[1..] { p.line_to(x, y); }
        p.close();
        if let Some(path) = p.build() { self.fill_path(&path, fill); }
    }
    pub fn polygon_stroke(&mut self, points: &[(f32, f32)], style: &StrokeStyle) {
        if points.len() < 2 { return; }
        let mut p = Path2D::new();
        p.move_to(points[0].0, points[0].1);
        for &(x, y) in &points[1..] { p.line_to(x, y); }
        p.close();
        if let Some(path) = p.build() { self.stroke_path(&path, style); }
    }
    pub fn polyline(&mut self, points: &[(f32, f32)], style: &StrokeStyle) {
        if points.len() < 2 { return; }
        let mut p = Path2D::new();
        p.move_to(points[0].0, points[0].1);
        for &(x, y) in &points[1..] { p.line_to(x, y); }
        if let Some(path) = p.build() { self.stroke_path(&path, style); }
    }
    /// Kurva bezier kubik satu segmen, untuk ekor/lengan/tali organik.
    pub fn bezier(&mut self, x1: f32, y1: f32, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x2: f32, y2: f32, style: &StrokeStyle) {
        let mut p = Path2D::new();
        p.move_to(x1, y1).cubic_to(c1x, c1y, c2x, c2y, x2, y2);
        if let Some(path) = p.build() { self.stroke_path(&path, style); }
    }

    // --- primitif v2: rotasi elips, gradient, stroke ---
    pub fn ellipse_fill(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, rotate_deg: f32, fill: impl Into<Fill>) {
        let Some(path) = ellipse_path(cx, cy, rx, ry) else { return };
        self.save();
        self.transform_pivot(cx, cy, rotate_deg, 1.0, 1.0);
        self.fill_path(&path, fill);
        self.restore();
    }
    pub fn ellipse_stroke(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, rotate_deg: f32, style: &StrokeStyle) {
        let Some(path) = ellipse_path(cx, cy, rx, ry) else { return };
        self.save();
        self.transform_pivot(cx, cy, rotate_deg, 1.0, 1.0);
        self.stroke_path(&path, style);
        self.restore();
    }
    pub fn rect_fill(&mut self, x: f32, y: f32, w: f32, h: f32, fill: impl Into<Fill>) {
        self.polygon(&[(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fill);
    }
    pub fn rounded_rect_fill(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, fill: impl Into<Fill>) {
        if let Some(path) = rounded_rect_path(x, y, w, h, r) { self.fill_path(&path, fill); }
    }
    pub fn rounded_rect_stroke(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, style: &StrokeStyle) {
        if let Some(path) = rounded_rect_path(x, y, w, h, r) { self.stroke_path(&path, style); }
    }
    /// Bayangan lembut sederhana: elips gelap transparan berlapis menyusut.
    pub fn soft_shadow(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, alpha: f32) {
        for i in (0..5).rev() {
            let f = 1.0 + i as f32 * 0.10;
            self.ellipse_fill(cx, cy, rx * f, ry * f, 0.0,
                rgba(0, 0, 0, (alpha * 255.0 / 5.0) as u8));
        }
    }

    /// Teks melengkung mengikuti busur lingkaran; `start_deg` sudut tengah
    /// teks (-90 = atas), teks berjalan searah jarum jam. Tiap glyph
    /// diraster ke pixmap kecil lalu dirotasi bilinear agar tidak berbintik.
    pub fn text_on_arc(&mut self, cx: f32, cy: f32, radius: f32, start_deg: f32,
                       text: &str, size: f32, color: Color) {
        let scale = PxScale::from(size);
        let scaled = self.font.as_scaled(scale);
        let total_w = self.text_width(text, size);
        let mut angle = start_deg.to_radians() - (total_w / radius) / 2.0;
        let (cr, cg, cb) = ((color.red() * 255.0) as u8, (color.green() * 255.0) as u8,
                            (color.blue() * 255.0) as u8);
        for ch in text.chars() {
            let gid = self.font.glyph_id(ch);
            let advance = scaled.h_advance(gid);
            let mid = angle + (advance / radius) / 2.0;
            if ch != ' ' {
                let (gw, gh) = ((advance.ceil() as u32).max(1), (size * 1.5).ceil() as u32);
                let baseline = size * 1.1;
                if let Some(mut glyph_pm) = Pixmap::new(gw, gh) {
                    let glyph: Glyph = gid.with_scale_and_position(
                        scale, ab_glyph::point(0.0, baseline));
                    if let Some(outlined) = self.font.outline_glyph(glyph) {
                        let bounds = outlined.px_bounds();
                        outlined.draw(|gx, gy, coverage| {
                            let px = bounds.min.x as i32 + gx as i32;
                            let py = bounds.min.y as i32 + gy as i32;
                            if px < 0 || py < 0 || px >= gw as i32 || py >= gh as i32 { return; }
                            let idx = ((py * gw as i32 + px) * 4) as usize;
                            let a = (coverage * 255.0) as u32;
                            let d = glyph_pm.data_mut();
                            d[idx] = (cr as u32 * a / 255) as u8;
                            d[idx + 1] = (cg as u32 * a / 255) as u8;
                            d[idx + 2] = (cb as u32 * a / 255) as u8;
                            d[idx + 3] = a as u8;
                        });
                    }
                    let (gx0, gy0) = (cx + radius * mid.cos(), cy + radius * mid.sin());
                    let rot_deg = mid.to_degrees() + 90.0;
                    let transform = self.state.transform
                        .pre_concat(Transform::from_translate(gx0, gy0))
                        .pre_concat(Transform::from_rotate(rot_deg))
                        .pre_concat(Transform::from_translate(
                            -advance / 2.0, -(baseline - size * 0.35)));
                    let paint = PixmapPaint {
                        opacity: (color.alpha() * self.state.alpha).clamp(0.0, 1.0),
                        quality: tiny_skia::FilterQuality::Bilinear,
                        ..Default::default()
                    };
                    self.pixmap.draw_pixmap(0, 0, glyph_pm.as_ref(), &paint,
                                            transform, self.state.mask.as_ref());
                }
            }
            angle += advance / radius;
        }
    }
}

// ---------- Helper animasi v2 (Remotion: Series/Loop/colors/random) ----------

/// interpolateColors() Remotion: interpolasi warna antar stop.
pub fn interpolate_colors(frame: f32, input: &[f32], colors: &[Color]) -> Color {
    assert_eq!(input.len(), colors.len());
    if frame <= input[0] { return colors[0]; }
    for i in 1..input.len() {
        if frame <= input[i] {
            let t = clamp01((frame - input[i - 1]) / (input[i] - input[i - 1]));
            let (a, b) = (colors[i - 1], colors[i]);
            return Color::from_rgba(
                a.red() + (b.red() - a.red()) * t,
                a.green() + (b.green() - a.green()) * t,
                a.blue() + (b.blue() - a.blue()) * t,
                a.alpha() + (b.alpha() - a.alpha()) * t,
            ).unwrap_or(b);
        }
    }
    *colors.last().unwrap()
}

/// <Series>: Sequence berurutan tanpa menghitung offset manual.
#[derive(Clone, Debug)]
pub struct Series {
    pub durations: Vec<u32>,
}
impl Series {
    pub fn new(durations: &[u32]) -> Self { Self { durations: durations.to_vec() } }
    pub fn total(&self) -> u32 { self.durations.iter().sum() }
    pub fn sequence(&self, index: usize) -> Sequence {
        let from: u32 = self.durations[..index].iter().sum();
        Sequence::new(from, self.durations[index])
    }
    /// (indeks adegan, frame lokal) pada frame global, bila di dalam series.
    pub fn at(&self, frame: u32) -> Option<(usize, u32)> {
        let mut from = 0;
        for (i, &d) in self.durations.iter().enumerate() {
            if frame < from + d { return Some((i, frame - from)); }
            from += d;
        }
        None
    }
}

/// <Loop>: frame lokal berulang tiap `duration` frame.
pub fn loop_frame(frame: u32, duration: u32) -> u32 {
    if duration == 0 { 0 } else { frame % duration }
}

/// random(seed) Remotion: deterministik 0..1 dari seed (splitmix64).
pub fn random(seed: u64) -> f32 {
    let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

// ---------- Audio visualization (useAudioData offline) ----------

fn decode_audio_mono(path: &Path, sample_rate: u32) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"]).arg(path)
        .args(["-ac", "1", "-ar", &sample_rate.to_string(), "-f", "f32le", "-"])
        .output().expect("jalankan ffmpeg untuk analisis audio");
    out.stdout.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Puncak amplitudo per bucket (0..1) untuk waveform/bar visualisasi.
pub fn audio_waveform(path: &Path, buckets: usize) -> Vec<f32> {
    let samples = decode_audio_mono(path, 8000);
    if samples.is_empty() || buckets == 0 { return vec![0.0; buckets]; }
    (0..buckets).map(|i| {
        let (s, e) = (i * samples.len() / buckets, ((i + 1) * samples.len() / buckets).max(i * samples.len() / buckets + 1));
        samples[s..e.min(samples.len())].iter().fold(0f32, |m, v| m.max(v.abs())).min(1.0)
    }).collect()
}

/// Magnitudo spektrum kasar (Goertzel) di sekitar detik `at_seconds`,
/// `bins` pita log 60 Hz–4 kHz, ternormalisasi 0..1. Untuk bar musik.
pub fn audio_spectrum(path: &Path, at_seconds: f32, bins: usize) -> Vec<f32> {
    let sr = 8000u32;
    let samples = decode_audio_mono(path, sr);
    let start = (at_seconds * sr as f32) as usize;
    let window = 1024usize;
    if start >= samples.len() { return vec![0.0; bins]; }
    let seg = &samples[start..(start + window).min(samples.len())];
    let mut mags: Vec<f32> = (0..bins).map(|i| {
        let freq = 60.0 * (4000.0f32 / 60.0).powf(i as f32 / bins.max(1) as f32);
        let w = std::f32::consts::TAU * freq / sr as f32;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0f32, 0f32);
        for &x in seg {
            let s0 = x + coeff * s1 - s2;
            s2 = s1; s1 = s0;
        }
        ((s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)).sqrt() / window as f32
    }).collect();
    let max = mags.iter().fold(0f32, |m, v| m.max(*v)).max(1e-6);
    for m in &mut mags { *m = (*m / max).min(1.0); }
    mags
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

/// Render satu frame ke buffer RGBA (unpremultiply) untuk video transparan.
pub fn render_frame_rgba(cfg: VideoConfig, frame: u32, assets: &Assets, bg: Color,
                         comp: &Composition) -> Vec<u8> {
    let ctx = FrameCtx { frame, config: cfg };
    let mut canvas = Canvas::new(cfg.width, cfg.height, bg, assets.font.clone());
    comp(&ctx, assets, &mut canvas);
    let mut out = Vec::with_capacity(canvas.pixmap.data().len());
    for px in canvas.pixmap.data().chunks_exact(4) {
        let a = px[3] as u32;
        if a == 0 { out.extend_from_slice(&[0, 0, 0, 0]); }
        else {
            out.push((px[0] as u32 * 255 / a).min(255) as u8);
            out.push((px[1] as u32 * 255 / a).min(255) as u8);
            out.push((px[2] as u32 * 255 / a).min(255) as u8);
            out.push(px[3]);
        }
    }
    out
}

fn stream_frames(cfg: VideoConfig, assets: &Assets, bg: Color, comp: &Composition,
                 threads: usize, rgba: bool, stdin: &mut impl Write) {
    let total = cfg.duration_in_frames;
    let chunk = 30u32;
    let mut frame = 0;
    while frame < total {
        let batch_end = (frame + chunk * threads.max(1) as u32).min(total);
        let ranges: Vec<(u32, u32)> = (frame..batch_end).step_by(chunk as usize)
            .map(|s| (s, (s + chunk).min(batch_end))).collect();
        let buffers: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges.iter().map(|&(s, e)| scope.spawn(move || {
                let mut buf = Vec::new();
                for f in s..e {
                    buf.extend_from_slice(&if rgba {
                        render_frame_rgba(cfg, f, assets, bg, comp)
                    } else {
                        render_frame_rgb(cfg, f, assets, bg, comp)
                    });
                }
                buf
            })).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for buf in buffers { stdin.write_all(&buf).expect("tulis frame ke ffmpeg"); }
        frame = batch_end;
    }
}

/// Render GIF (palettegen satu pass) — setara renderMedia codec gif Remotion.
pub fn render_gif(cfg: VideoConfig, assets: &Assets, bg: Color, comp: &Composition,
                  out: &Path, threads: usize) -> std::time::Duration {
    let start = std::time::Instant::now();
    let mut child = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{}x{}", cfg.width, cfg.height)])
        .args(["-r", &cfg.fps.to_string(), "-i", "-"])
        .args(["-filter_complex",
               "[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer"])
        .arg(out).stdin(Stdio::piped()).stderr(Stdio::inherit())
        .spawn().expect("jalankan ffmpeg");
    let mut stdin = child.stdin.take().unwrap();
    stream_frames(cfg, assets, bg, comp, threads, false, &mut stdin);
    drop(stdin);
    assert!(child.wait().expect("tunggu ffmpeg").success());
    start.elapsed()
}

/// Video transparan (alpha): .webm -> VP9 yuva420p, .mov -> ProRes 4444.
/// Latar `bg` harus alpha 0 agar transparansi terbawa.
pub fn render_alpha_video(cfg: VideoConfig, assets: &Assets, bg: Color, comp: &Composition,
                          out: &Path, threads: usize) -> std::time::Duration {
    let start = std::time::Instant::now();
    let is_mov = out.extension().map(|e| e == "mov").unwrap_or(false);
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba"])
        .args(["-s", &format!("{}x{}", cfg.width, cfg.height)])
        .args(["-r", &cfg.fps.to_string(), "-i", "-"]);
    if is_mov {
        cmd.args(["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]);
    } else {
        cmd.args(["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "30"]);
    }
    let mut child = cmd.arg(out).stdin(Stdio::piped()).stderr(Stdio::inherit())
        .spawn().expect("jalankan ffmpeg");
    let mut stdin = child.stdin.take().unwrap();
    stream_frames(cfg, assets, bg, comp, threads, true, &mut stdin);
    drop(stdin);
    assert!(child.wait().expect("tunggu ffmpeg").success());
    start.elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;


    fn test_canvas() -> Canvas {
        let font = FontArc::try_from_vec(
            std::fs::read("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf").unwrap(),
        ).unwrap();
        Canvas::new(200, 200, rgb(255, 255, 255), font)
    }
    fn px(c: &Canvas, x: usize, y: usize) -> [u8; 4] {
        let i = (y * 200 + x) * 4;
        c.pixmap.data()[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn polygon_and_gradient_fill() {
        let mut c = test_canvas();
        c.polygon(&[(20.0, 20.0), (180.0, 20.0), (100.0, 180.0)],
                  Fill::linear(0.0, 0.0, 200.0, 0.0,
                               &[(0.0, rgb(255, 0, 0)), (1.0, rgb(0, 0, 255))]));
        assert!(px(&c, 40, 40)[0] > 150, "kiri kemerahan: {:?}", px(&c, 40, 40));
        assert!(px(&c, 160, 40)[2] > 100, "kanan kebiruan: {:?}", px(&c, 160, 40));
        assert_eq!(px(&c, 10, 190), [255, 255, 255, 255]);
    }

    #[test]
    fn rotated_ellipse_and_clip() {
        let mut c = test_canvas();
        c.ellipse_fill(100.0, 100.0, 80.0, 20.0, 90.0, rgb(0, 180, 0));
        assert!(px(&c, 100, 170)[1] > 120, "sumbu panjang jadi vertikal");
        assert_eq!(px(&c, 170, 100), [255, 255, 255, 255]);
        let mut c = test_canvas();
        c.save();
        c.clip_circle(100.0, 100.0, 40.0);
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(200, 0, 0));
        c.restore();
        assert!(px(&c, 100, 100)[0] > 150);
        assert_eq!(px(&c, 10, 10), [255, 255, 255, 255], "di luar clip bersih");
    }

    #[test]
    fn transform_group_and_alpha_restore() {
        let mut c = test_canvas();
        c.group("mata-kanan", 0.5, |c| {
            c.translate(100.0, 100.0);
            c.rotate_deg(45.0);
            c.rect_fill(-40.0, -10.0, 80.0, 20.0, rgb(0, 0, 0));
        });
        // alpha grup 0.5 di atas putih -> abu-abu, dan state pulih sesudahnya
        let v = px(&c, 100, 100)[0];
        assert!((100..=160).contains(&v), "abu alpha grup: {v}");
        c.rect_fill(0.0, 0.0, 20.0, 20.0, rgb(0, 0, 0));
        assert_eq!(px(&c, 10, 10)[0], 0, "transform tidak bocor");
    }

    #[test]
    fn colors_series_loop_random() {
        let mid = interpolate_colors(5.0, &[0.0, 10.0], &[rgb(0, 0, 0), rgb(255, 255, 255)]);
        assert!((mid.red() - 0.5).abs() < 0.01);
        let s = Series::new(&[30, 60, 30]);
        assert_eq!(s.total(), 120);
        assert_eq!(s.sequence(1).from, 30);
        assert_eq!(s.at(45), Some((1, 15)));
        assert_eq!(loop_frame(75, 30), 15);
        assert_eq!(random(42), random(42));
        assert!((0.0..1.0).contains(&random(7)));
    }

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
