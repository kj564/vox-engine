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

/// Renderer 3D software (rasterizer segitiga CPU, z-buffer, flat Lambert).
/// Sengaja tidak di-glob-re-export ke root agar namespace 2D tidak ambigu
/// (`Camera` 2D vs `Camera3D`): pakai `use vox_engine::scene3d::*;`.
pub mod scene3d;

/// Preset karakter bloky generik (palet/rambut/topi/aksesori/wajah)
/// untuk scene3d: `use vox_engine::cast::*;`.
pub mod cast;

/// Artikulasi karakter hierarkis + pose prosedural action (v0.7):
/// `use vox_engine::rig::*;`.
pub mod rig;

/// Teks menempel permukaan 3D (v0.9): decal ber-UV di bidang/
/// silinder/bola + bakar ke tekstur UV, ikut cahaya/bayangan/
/// oklusi CPU+GPU. `use vox_engine::surface_text::*;`.
pub mod surface_text;

/// Clothes simulation deterministik (v0.9): kain Verlet
/// struktural+shear+bend, angin, anchor rig, collision
/// plane/sphere/capsule/box, mesh dua sisi ber-UV.
/// `use vox_engine::cloth::*;`.
pub mod cloth;

/// Partikel VFX deterministik kekuatan (api/perisai/tukar tempat/
/// ledakan/debris/percikan, v0.7): `use vox_engine::vfx::*;`.
pub mod vfx;

/// Modeling prosedural (v0.10): lathe/sweep/loft/extrude/torus/
/// bevel-box/subdivision/baked-AO/displacement. Terinspirasi
/// permukaan modeling Bloodshot (anomalyco/bloodshot, MIT),
/// implementasi sendiri: `use vox_engine::modeling::*;`.
pub mod modeling;

/// Path tracer CPU deterministik (v0.10): BVH, GI multi-bounce,
/// metal roughness, emissive, sun NEE. Jalur hero-still/lookdev.
pub mod pathtrace;

/// Import glTF 2.0/GLB tanpa dependensi (v0.10): node transform,
/// PBR metallic-roughness, UV/normal.
pub mod gltf;

/// Compositing/LRCV engine (v0.10): bloom/halation/grain/vignette/
/// grade, motion-blur accumulation, depth of field.
pub mod comp;

/// Verifikasi frame (v0.10): MAE/PSNR/SSIM/exact/near pixel-per-
/// pixel, proof hash, gerbang golden regression.
pub mod verify;

/// Backend GPU penuh (v0.8, feature `gpu`): seluruh permukaan render
/// scene3d (mesh/tekstur/PBR/rim/point/shadow PCF/fog/outline/
/// billboard/pass clay-wire/FXAA/SSAA) di wgpu — Vulkan/Metal/DX12/
/// GLES. Default mati; jalur CPU tetap backend alternatif utuh.
#[cfg(feature = "gpu")]
pub mod gpu;

/// Ring buffer readback asinkron (triple-buffering) untuk jalur GPU
/// pipelined — ditulis Gemini, kolaborator AI, putaran pertama
/// kolaborasi upgrade pipeline (28 Dec 2026). Bagian murni std
/// (layout + scheduler) selalu tersedia dan teruji tanpa GPU;
/// implementasi wgpu-nya di balik feature `gpu`.
pub mod readback_ring;

/// Cache persisten pipeline GPU (buffer pool per slot in-flight,
/// texture cache LRU dua fase, frame buffer pool) — desain
/// Gemini, kolaborator AI, putaran kedua dan keempat kolaborasi
/// upgrade pipeline (28 Dec 2026). Bagian murni std selalu
/// tersedia; implementasi wgpu di balik feature `gpu`.
pub mod gpu_cache;

/// Pool render target per slot in-flight (shadow/color/depth/
/// depth-packed/out) — desain Gemini, kolaborator AI, putaran
/// ketiga kolaborasi upgrade pipeline (28 Dec 2026). Bagian
/// murni std selalu tersedia; implementasi wgpu di balik
/// feature `gpu`.
pub mod render_targets;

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
    patterns: HashMap<String, Arc<Pixmap>>,
    font: FontArc,
    fonts: HashMap<String, FontArc>,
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
        Self { dir: dir.to_path_buf(), images, layers: HashMap::new(),
               patterns: HashMap::new(), font, fonts: HashMap::new() }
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
    /// Muat tile pattern dari file gambar (PNG/JPEG) di direktori aset
    /// (v0.3.5). Pakai dengan `Fill::pattern(assets.pattern("kain.png"), …)`.
    pub fn add_pattern(&mut self, name: &str) -> Result<(), String> {
        let tile = load_pattern_tile(&self.dir.join(name))?;
        self.patterns.insert(name.to_string(), tile);
        Ok(())
    }
    pub fn pattern(&self, name: &str) -> Arc<Pixmap> {
        self.patterns.get(name)
            .unwrap_or_else(|| panic!("pattern {name} belum dimuat (add_pattern)"))
            .clone()
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
    /// Muat font tambahan bernama (v0.3): `canvas.with_font("serif", ...)`
    /// memakainya; nama tak dikenal = fallback font utama, bukan panic.
    pub fn add_font(&mut self, name: &str, path: &Path) -> Result<(), String> {
        let f = load_font_file(path)?;
        self.fonts.insert(name.to_string(), f);
        Ok(())
    }
    pub fn font_named(&self, name: &str) -> Option<FontArc> {
        self.fonts.get(name).cloned()
    }
}

/// Muat font dari file dengan error jelas (bukan panic) — v0.3.
pub fn load_font_file(path: &Path) -> Result<FontArc, String> {
    let data = std::fs::read(path)
        .map_err(|e| format!("font tidak terbaca {}: {e}", path.display()))?;
    FontArc::try_from_vec(data)
        .map_err(|_| format!("file bukan font valid: {}", path.display()))
}

/// Font sistem cadangan bila font utama gagal dimuat: coba daftar path
/// umum (DejaVu/Liberation/Noto), kembalikan yang pertama berhasil.
pub fn fallback_font() -> Option<FontArc> {
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ] {
        if let Ok(f) = load_font_file(Path::new(p)) { return Some(f); }
    }
    None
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
    fonts: HashMap<String, FontArc>,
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
            fonts: HashMap::new(),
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
        // Di bawah transform kamera/grup (v0.3), raster teks ke pixmap lalu
        // gambar bertransformasi; jalur identity lama tetap langsung (cepat).
        if !is_identity(self.state.transform) {
            self.draw_text_pixmap(x, cy, text, size, color, 0.0, color);
            return;
        }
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
    /// Tekstur/pattern tile berulang (v0.3).
    Pattern(PatternFill),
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
    /// Pattern dari tile gambar (PNG aset / pixmap prosedural), berulang.
    pub fn pattern(tile: Arc<Pixmap>, scale: f32, offset: (f32, f32)) -> Self {
        Fill::Pattern(PatternFill::new(tile, scale, offset))
    }
    fn paint(&self, alpha: f32) -> Paint<'_> {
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
            Fill::Pattern(pat) => {
                let t = Transform::from_translate(pat.offset.0, pat.offset.1)
                    .pre_concat(Transform::from_rotate(pat.rotation_deg))
                    .pre_concat(Transform::from_scale(pat.scale, pat.scale));
                p.shader = tiny_skia::Pattern::new(
                    (*pat.tile).as_ref(), pat.repeat.spread(),
                    tiny_skia::FilterQuality::Bilinear,
                    (pat.opacity * alpha).clamp(0.0, 1.0), t);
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
        let fill = fill.into();
        let paint = fill.paint(self.state.alpha);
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
    spectrum_from_samples(&samples, sr, at_seconds, bins)
}

/// Spektrum berkala sepanjang file dengan satu kali decode (v0.3) —
/// untuk audio-reactive per frame tanpa menjalankan ffmpeg berulang.
pub fn audio_spectrum_series(path: &Path, bins: usize, step_seconds: f32,
                             count: usize) -> Vec<Vec<f32>> {
    let sr = 8000u32;
    let samples = decode_audio_mono(path, sr);
    (0..count).map(|i| spectrum_from_samples(
        &samples, sr, i as f32 * step_seconds, bins)).collect()
}

fn spectrum_from_samples(samples: &[f32], sr: u32, at_seconds: f32,
                         bins: usize) -> Vec<f32> {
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


// ---------- API v0.3: pattern, lighting, blur/glow, warp, partikel,
// kamera, teks outline/font, caption karaoke, transisi, audio-reactive,
// preset ekspor. Semua aditif: primitif lama tidak berubah jalur cepatnya.

fn is_identity(t: Transform) -> bool {
    t.sx == 1.0 && t.sy == 1.0 && t.kx == 0.0 && t.ky == 0.0 && t.tx == 0.0 && t.ty == 0.0
}

/// Cara tile pattern diulang di luar batas tile-nya.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RepeatMode { Repeat, Mirror, Pad }
impl RepeatMode {
    fn spread(&self) -> SpreadMode {
        match self {
            RepeatMode::Repeat => SpreadMode::Repeat,
            RepeatMode::Mirror => SpreadMode::Reflect,
            RepeatMode::Pad => SpreadMode::Pad,
        }
    }
}

/// Isian tekstur: tile gambar berulang dengan skala/offset/rotasi.
/// Pakai lewat `Fill::Pattern(...)` / `Fill::pattern(tile, scale, offset)`
/// pada semua bentuk fill yang sudah ada (rect/rounded/polygon/elips/path).
#[derive(Clone, Debug)]
pub struct PatternFill {
    pub tile: Arc<Pixmap>,
    pub scale: f32,
    pub offset: (f32, f32),
    pub rotation_deg: f32,
    pub opacity: f32,
    pub repeat: RepeatMode,
}
impl PatternFill {
    pub fn new(tile: Arc<Pixmap>, scale: f32, offset: (f32, f32)) -> Self {
        Self { tile, scale: scale.max(0.01), offset, rotation_deg: 0.0,
               opacity: 1.0, repeat: RepeatMode::Repeat }
    }
    pub fn rotated(mut self, deg: f32) -> Self { self.rotation_deg = deg; self }
    pub fn opacity(mut self, o: f32) -> Self { self.opacity = o.clamp(0.0, 1.0); self }
    pub fn repeat(mut self, r: RepeatMode) -> Self { self.repeat = r; self }
}

fn tile_pixmap(w: u32, h: u32, bg: Color) -> Pixmap {
    let mut pm = Pixmap::new(w.max(1), h.max(1)).expect("tile pattern");
    pm.fill(bg);
    pm
}
fn tile_rect(pm: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, color: Color) {
    if let Some(r) = Rect::from_xywh(x, y, w, h) {
        let mut p = Paint::default();
        p.set_color(color);
        pm.fill_rect(r, &p, Transform::identity(), None);
    }
}
/// Tile papan catur prosedural (tanpa aset file).
pub fn pattern_checker(c1: Color, c2: Color, cell: u32) -> Arc<Pixmap> {
    let mut pm = tile_pixmap(cell * 2, cell * 2, c1);
    tile_rect(&mut pm, cell as f32, 0.0, cell as f32, cell as f32, c2);
    tile_rect(&mut pm, 0.0, cell as f32, cell as f32, cell as f32, c2);
    Arc::new(pm)
}
/// Tile titik-titik (polka) prosedural.
pub fn pattern_dots(bg: Color, dot: Color, radius: f32, spacing: u32) -> Arc<Pixmap> {
    let mut pm = tile_pixmap(spacing, spacing, bg);
    let s = spacing as f32;
    for (cx, cy) in [(0.0, 0.0), (s, 0.0), (0.0, s), (s, s), (s / 2.0, s / 2.0)] {
        if let Some(path) = ellipse_path(cx, cy, radius, radius) {
            let mut p = Paint::default();
            p.set_color(dot);
            p.anti_alias = true;
            pm.fill_path(&path, &p, FillRule::Winding, Transform::identity(), None);
        }
    }
    Arc::new(pm)
}
/// Tile garis-garis vertikal; miringkan lewat `PatternFill::rotated`.
pub fn pattern_stripes(c1: Color, c2: Color, stripe_w: u32) -> Arc<Pixmap> {
    let mut pm = tile_pixmap(stripe_w * 2, stripe_w * 2, c1);
    tile_rect(&mut pm, stripe_w as f32, 0.0, stripe_w as f32, (stripe_w * 2) as f32, c2);
    Arc::new(pm)
}

/// Blur kotak 3 pass lama (v0.3.0), dipertahankan untuk perbandingan
/// kualitas/biaya di `examples/bench_blur.rs`. Kode baru pakai
/// `blur_pixmap` (gaussian sejati / Kovesi).
pub fn blur_pixmap_box3(src: &Pixmap, radius: f32) -> Pixmap {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let mut cur = src.data().to_vec();
    let r = radius.round() as i32;
    if r < 1 || w == 0 || h == 0 {
        let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
        pm.data_mut().copy_from_slice(&cur);
        return pm;
    }
    let mut tmp = vec![0u8; cur.len()];
    let div = 2 * r + 1;
    for _ in 0..3 {
        box_blur_h(&cur, &mut tmp, w, h, r, div);
        std::mem::swap(&mut cur, &mut tmp);
        box_blur_v(&cur, &mut tmp, w, h, r, div);
        std::mem::swap(&mut cur, &mut tmp);
    }
    let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
    pm.data_mut().copy_from_slice(&cur);
    pm
}

fn box_blur_h(cur: &[u8], tmp: &mut [u8], w: usize, h: usize, r: i32, div: i32) {
    let half = div / 2;
    for y in 0..h {
        let row = y * w * 4;
        let mut acc = [0i32; 4];
        for x in -r..=r {
            let i = row + x.clamp(0, w as i32 - 1) as usize * 4;
            for ch in 0..4 { acc[ch] += cur[i + ch] as i32; }
        }
        for x in 0..w {
            let i = row + x * 4;
            for ch in 0..4 { tmp[i + ch] = ((acc[ch] + half) / div) as u8; }
            let out_i = row + (x as i32 - r).clamp(0, w as i32 - 1) as usize * 4;
            let in_i = row + (x as i32 + r + 1).clamp(0, w as i32 - 1) as usize * 4;
            for ch in 0..4 {
                acc[ch] += cur[in_i + ch] as i32 - cur[out_i + ch] as i32;
            }
        }
    }
}
fn box_blur_v(cur: &[u8], tmp: &mut [u8], w: usize, h: usize, r: i32, div: i32) {
    let half = div / 2;
    for x in 0..w {
        let mut acc = [0i32; 4];
        for y in -r..=r {
            let i = (y.clamp(0, h as i32 - 1) as usize * w + x) * 4;
            for ch in 0..4 { acc[ch] += cur[i + ch] as i32; }
        }
        for y in 0..h {
            let i = (y * w + x) * 4;
            for ch in 0..4 { tmp[i + ch] = ((acc[ch] + half) / div) as u8; }
            let out_i = ((y as i32 - r).clamp(0, h as i32 - 1) as usize * w + x) * 4;
            let in_i = ((y as i32 + r + 1).clamp(0, h as i32 - 1) as usize * w + x) * 4;
            for ch in 0..4 {
                acc[ch] += cur[in_i + ch] as i32 - cur[out_i + ch] as i32;
            }
        }
    }
}

/// Muat tile pattern dari file gambar PNG/JPEG (v0.3.5) — tekstur foto/
/// kain/kertas asli, bukan hanya tile prosedural. Error jelas, bukan panic.
pub fn load_pattern_tile(path: &Path) -> Result<Arc<Pixmap>, String> {
    let img = image::open(path)
        .map_err(|e| format!("tile pattern tidak terbaca {}: {e}", path.display()))?
        .to_rgba8();
    Ok(Arc::new(premultiplied_pixmap(&img)))
}

impl Fill {
    /// Pattern langsung dari file gambar (PNG/JPEG), berulang.
    pub fn pattern_file(path: &Path, scale: f32, offset: (f32, f32))
        -> Result<Fill, String> {
        Ok(Fill::pattern(load_pattern_tile(path)?, scale, offset))
    }
}

/// Ukuran 3 kotak Kovesi untuk sigma gaussian tertentu: aproksimasi
/// gaussian terbaik dari 3 box blur (variansi total = sigma^2 persis),
/// biaya O(1) per piksel berapa pun radiusnya.
fn kovesi_box_sizes(sigma: f32) -> [i32; 3] {
    let n = 3.0f32;
    let w_ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i32;
    if wl % 2 == 0 { wl -= 1; }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - n * (wl * wl) as f32
        - 4.0 * n * wl as f32 - 3.0 * n)
        / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round().clamp(0.0, n) as usize;
    let mut sizes = [wu; 3];
    for s in sizes.iter_mut().take(m) { *s = wl; }
    sizes
}

/// Blur gaussian sejati terpisah (kernel terpotong 3 sigma, akumulasi
/// f32): referensi kualitas. Biaya O(radius) per piksel per sumbu.
pub fn blur_pixmap_gaussian(src: &Pixmap, sigma: f32) -> Pixmap {
    let (w, h) = (src.width() as usize, src.height() as usize);
    if sigma < 0.3 || w == 0 || h == 0 {
        let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
        pm.data_mut().copy_from_slice(src.data());
        return pm;
    }
    let r = (sigma * 3.0).ceil() as i32;
    let mut kernel: Vec<f32> = (-r..=r)
        .map(|x| (-(x * x) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let ksum: f32 = kernel.iter().sum();
    for k in &mut kernel { *k /= ksum; }
    let mut cur: Vec<f32> = src.data().iter().map(|&v| v as f32).collect();
    let mut tmp = vec![0f32; cur.len()];
    for y in 0..h {
        let row = y * w * 4;
        for x in 0..w {
            let mut acc = [0f32; 4];
            for (ki, k) in kernel.iter().enumerate() {
                let sx = (x as i32 + ki as i32 - r).clamp(0, w as i32 - 1) as usize;
                let i = row + sx * 4;
                for ch in 0..4 { acc[ch] += cur[i + ch] * k; }
            }
            let i = row + x * 4;
            tmp[i..i + 4].copy_from_slice(&acc);
        }
    }
    std::mem::swap(&mut cur, &mut tmp);
    for x in 0..w {
        for y in 0..h {
            let mut acc = [0f32; 4];
            for (ki, k) in kernel.iter().enumerate() {
                let sy = (y as i32 + ki as i32 - r).clamp(0, h as i32 - 1) as usize;
                let i = (sy * w + x) * 4;
                for ch in 0..4 { acc[ch] += cur[i + ch] * k; }
            }
            let i = (y * w + x) * 4;
            tmp[i..i + 4].copy_from_slice(&acc);
        }
    }
    let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
    for (dst, v) in pm.data_mut().iter_mut().zip(tmp.iter()) {
        *dst = v.round().clamp(0.0, 255.0) as u8;
    }
    pm
}

/// Blur utama (v0.3.5). `radius` dibaca sebagai sigma gaussian — setara
/// kasar dengan lebar blur v0.3.0 (box r 3-pass punya sigma ~sqrt(r(r+1))).
/// Jalur hibrida kualitas/biaya, terukur di `examples/bench_blur.rs`:
/// crop kecil -> gaussian sejati f32; selebihnya
/// -> 3 kotak Kovesi O(1) (variansi persis sigma^2, pembulatan benar).
pub fn blur_pixmap(src: &Pixmap, radius: f32) -> Pixmap {
    let (w, h) = (src.width() as usize, src.height() as usize);
    if radius < 0.5 || w == 0 || h == 0 {
        let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
        pm.data_mut().copy_from_slice(src.data());
        return pm;
    }
    // tap-ops gaussian ~ piksel * (6*radius+1) * 2 sumbu; ambang 8 jt:
    // crop shadow/glow kecil dapat gaussian persis, sisanya Kovesi
    let tap_ops = w as f64 * h as f64 * (6.0 * radius as f64 + 1.0) * 2.0;
    if tap_ops <= 8_000_000.0 {
        return blur_pixmap_gaussian(src, radius);
    }
    let mut cur = src.data().to_vec();
    let mut tmp = vec![0u8; cur.len()];
    for size in kovesi_box_sizes(radius) {
        let r = (size - 1) / 2;
        if r < 1 { continue; }
        box_blur_h(&cur, &mut tmp, w, h, r, size);
        std::mem::swap(&mut cur, &mut tmp);
        box_blur_v(&cur, &mut tmp, w, h, r, size);
        std::mem::swap(&mut cur, &mut tmp);
    }
    let mut pm = Pixmap::new(src.width(), src.height()).expect("blur");
    pm.data_mut().copy_from_slice(&cur);
    pm
}

/// Recolor alpha pixmap menjadi warna solid (untuk shadow/glow berwarna).
fn tint_alpha(src: &Pixmap, color: Color, opacity: f32) -> Pixmap {
    let mut pm = Pixmap::new(src.width(), src.height()).expect("tint");
    let (r, g, b) = (color.red(), color.green(), color.blue());
    for (dst, s) in pm.data_mut().chunks_exact_mut(4).zip(src.data().chunks_exact(4)) {
        let a = s[3] as f32 / 255.0 * color.alpha() * opacity;
        dst[0] = (r * a * 255.0) as u8;
        dst[1] = (g * a * 255.0) as u8;
        dst[2] = (b * a * 255.0) as u8;
        dst[3] = (a * 255.0) as u8;
    }
    pm
}

/// Gaya bayangan jatuh berwarna (drop shadow).
#[derive(Clone, Copy, Debug)]
pub struct ShadowStyle {
    pub dx: f32,
    pub dy: f32,
    pub blur: f32,
    pub color: Color,
    pub opacity: f32,
}
impl ShadowStyle {
    pub fn new(dx: f32, dy: f32, blur: f32, color: Color) -> Self {
        Self { dx, dy, blur, color, opacity: 0.55 }
    }
}

/// Kamera 2D per adegan: titik dunia (x, y) jadi pusat layar, zoom + rotasi.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub rotation_deg: f32,
}
impl Camera {
    pub fn new(x: f32, y: f32, zoom: f32) -> Self {
        Self { x, y, zoom: zoom.max(0.01), rotation_deg: 0.0 }
    }
    pub fn identity(w: f32, h: f32) -> Self { Self::new(w / 2.0, h / 2.0, 1.0) }
    pub fn lerp(a: Camera, b: Camera, t: f32) -> Camera {
        let t = clamp01(t);
        Camera {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
            // zoom diinterpolasi logaritmik agar terasa merata
            zoom: (a.zoom.ln() + (b.zoom.ln() - a.zoom.ln()) * t).exp(),
            rotation_deg: a.rotation_deg + (b.rotation_deg - a.rotation_deg) * t,
        }
    }
}
/// Gerak kamera dengan easing dari detik `start` selama `dur` detik.
pub fn camera_move(from: Camera, to: Camera, t: f32, start: f32, dur: f32,
                   ease: fn(f32) -> f32) -> Camera {
    Camera::lerp(from, to, ease(progress(t, start, dur)))
}

impl Canvas {
    fn offscreen(&self, draw: impl FnOnce(&mut Canvas)) -> Pixmap {
        let mut c = Canvas::new(self.pixmap.width(), self.pixmap.height(),
                                rgba(0, 0, 0, 0), self.font.clone());
        c.fonts = self.fonts.clone();
        c.state = self.state.clone();
        draw(&mut c);
        c.pixmap
    }
    /// Crop pixmap ke bbox alpha>0 plus padding; kembalikan (crop, x, y).
    /// Efek blur/glow/shadow hanya memproses area berisi, bukan full-screen.
    fn crop_to_alpha(pm: &Pixmap, pad: i32) -> Option<(Pixmap, i32, i32)> {
        let (w, h) = (pm.width() as i32, pm.height() as i32);
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, -1i32, -1i32);
        for y in 0..h {
            let row = (y * w * 4) as usize;
            for x in 0..w {
                if pm.data()[row + (x * 4 + 3) as usize] > 0 {
                    min_x = min_x.min(x); max_x = max_x.max(x);
                    min_y = min_y.min(y); max_y = max_y.max(y);
                }
            }
        }
        if max_x < 0 { return None; }
        let x0 = (min_x - pad).max(0);
        let y0 = (min_y - pad).max(0);
        let x1 = (max_x + pad).min(w - 1);
        let y1 = (max_y + pad).min(h - 1);
        let rect = tiny_skia::IntRect::from_xywh(
            x0, y0, (x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32)?;
        pm.clone_rect(rect).map(|crop| (crop, x0, y0))
    }
    /// Skala efektif transform aktif (sqrt |det|): pengali ruang dunia ->
    /// layar. Efek shadow/glow/blur memakai ini (v0.3.5) sehingga radius
    /// dan offset-nya ikut zoom kamera, bukan tetap di ruang layar.
    fn world_scale(&self) -> f32 {
        let t = self.state.transform;
        (t.sx * t.sy - t.kx * t.ky).abs().sqrt().max(0.01)
    }
    /// Vektor ruang dunia -> vektor layar (rotasi+skala kamera diterapkan).
    fn world_vec(&self, dx: f32, dy: f32) -> (f32, f32) {
        let t = self.state.transform;
        (t.sx * dx + t.kx * dy, t.ky * dx + t.sy * dy)
    }
    fn composite(&mut self, pm: &Pixmap, dx: f32, dy: f32, opacity: f32) {
        let paint = PixmapPaint {
            opacity: opacity.clamp(0.0, 1.0),
            quality: tiny_skia::FilterQuality::Bilinear,
            ..Default::default()
        };
        self.pixmap.draw_pixmap(0, 0, pm.as_ref(), &paint,
                                Transform::from_translate(dx, dy), self.state.mask.as_ref());
    }

    // --- font bernama + teks outline (v0.3) ---
    pub fn add_font(&mut self, name: &str, font: FontArc) {
        self.fonts.insert(name.to_string(), font);
    }
    /// Gambar dengan font bernama; nama tak dikenal memakai font aktif
    /// sebagai fallback (tetap menggambar) dan mengembalikan `false`.
    pub fn with_font(&mut self, name: &str, draw: impl FnOnce(&mut Canvas)) -> bool {
        match self.fonts.get(name).cloned() {
            Some(f) => {
                let old = std::mem::replace(&mut self.font, f);
                draw(self);
                self.font = old;
                true
            }
            None => { draw(self); false }
        }
    }

    fn text_pixmap(&self, text: &str, size: f32, fill: Color,
                   outline_w: f32, outline_color: Color) -> (Pixmap, f32) {
        let scale = PxScale::from(size);
        let scaled = self.font.as_scaled(scale);
        let pad = outline_w.ceil() + 2.0;
        let w = (self.text_width(text, size) + pad * 2.0).ceil().max(1.0) as u32;
        let h = (size * 1.7 + pad * 2.0).ceil().max(1.0) as u32;
        let baseline = pad + scaled.ascent();
        let mut cov = vec![0f32; (w * h) as usize];
        let mut pen_x = pad;
        for ch in text.chars() {
            let gid = self.font.glyph_id(ch);
            let advance = scaled.h_advance(gid);
            let glyph: Glyph = gid.with_scale_and_position(
                scale, ab_glyph::point(pen_x, baseline));
            if let Some(outlined) = self.font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, coverage| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px >= 0 && py >= 0 && px < w as i32 && py < h as i32 {
                        let i = (py * w as i32 + px) as usize;
                        cov[i] = cov[i].max(coverage);
                    }
                });
            }
            pen_x += advance;
        }
        // dilasi coverage untuk outline
        let mut ocov = cov.clone();
        if outline_w > 0.0 {
            let r = outline_w.ceil() as i32;
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let c = cov[(y * w as i32 + x) as usize];
                    if c <= 0.0 { continue; }
                    for dy in -r..=r {
                        for dx in -r..=r {
                            if (dx * dx + dy * dy) as f32 > outline_w * outline_w + 0.5 {
                                continue;
                            }
                            let (nx, ny) = (x + dx, y + dy);
                            if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                                let i = (ny * w as i32 + nx) as usize;
                                ocov[i] = ocov[i].max(c);
                            }
                        }
                    }
                }
            }
        }
        let mut pm = Pixmap::new(w, h).expect("teks pixmap");
        for (i, dst) in pm.data_mut().chunks_exact_mut(4).enumerate() {
            let oa = ocov[i] * outline_color.alpha();
            let fa = cov[i] * fill.alpha();
            // outline dulu, fill di atasnya (premultiplied)
            let mut px = [
                outline_color.red() * oa,
                outline_color.green() * oa,
                outline_color.blue() * oa,
                oa,
            ];
            px[0] = fill.red() * fa + px[0] * (1.0 - fa);
            px[1] = fill.green() * fa + px[1] * (1.0 - fa);
            px[2] = fill.blue() * fa + px[2] * (1.0 - fa);
            px[3] = fa + px[3] * (1.0 - fa);
            dst[0] = (px[0] * 255.0) as u8;
            dst[1] = (px[1] * 255.0) as u8;
            dst[2] = (px[2] * 255.0) as u8;
            dst[3] = (px[3] * 255.0) as u8;
        }
        (pm, pad)
    }

    fn draw_text_pixmap(&mut self, x: f32, cy: f32, text: &str, size: f32,
                        fill: Color, outline_w: f32, outline_color: Color) {
        let (pm, pad) = self.text_pixmap(text, size, fill, outline_w, outline_color);
        let scaled = self.font.as_scaled(PxScale::from(size));
        let baseline = cy + (scaled.ascent() + scaled.descent()) / 2.0;
        let top = baseline - (pad + scaled.ascent());
        let transform = self.state.transform
            .pre_concat(Transform::from_translate(x - pad, top));
        let paint = PixmapPaint {
            opacity: self.state.alpha.clamp(0.0, 1.0),
            quality: tiny_skia::FilterQuality::Bilinear,
            ..Default::default()
        };
        self.pixmap.draw_pixmap(0, 0, pm.as_ref(), &paint, transform,
                                self.state.mask.as_ref());
    }

    /// Teks rata kiri dengan outline (stroke) — untuk caption/judul di atas
    /// latar ramai. `outline_w` dalam piksel pada ukuran font ini.
    pub fn text_left_styled(&mut self, x: f32, cy: f32, text: &str, size: f32,
                            fill: Color, outline_w: f32, outline_color: Color) {
        if outline_w <= 0.0 && is_identity(self.state.transform) {
            self.text_left(x, cy, text, size, fill);
        } else {
            self.draw_text_pixmap(x, cy, text, size, fill, outline_w, outline_color);
        }
    }
    /// Teks rata tengah dengan outline.
    pub fn text_center_styled(&mut self, cx: f32, cy: f32, text: &str, size: f32,
                              fill: Color, outline_w: f32, outline_color: Color) {
        let w = self.text_width(text, size);
        self.text_left_styled(cx - w / 2.0, cy, text, size, fill,
                              outline_w, outline_color);
    }

    // --- bayangan & lighting 2D (v0.3) ---
    /// Gambar `draw` dengan drop shadow berwarna di belakangnya.
    /// v0.3.5: offset + radius blur dalam satuan RUANG DUNIA — ikut
    /// zoom/rotasi kamera (sebelumnya ruang layar, shadow menyusut
    /// relatif bentuk saat kamera zoom-in).
    pub fn with_shadow(&mut self, style: ShadowStyle, draw: impl Fn(&mut Canvas)) {
        let scale = self.world_scale();
        let blur_px = style.blur * scale;
        let (odx, ody) = self.world_vec(style.dx, style.dy);
        let layer = self.offscreen(|c| draw(c));
        if let Some((crop, cx, cy)) =
            Self::crop_to_alpha(&layer, (blur_px * 3.0).ceil() as i32 + 2) {
            let shadow = blur_pixmap(
                &tint_alpha(&crop, style.color, style.opacity), blur_px);
            self.composite(&shadow, cx as f32 + odx, cy as f32 + ody, 1.0);
        }
        draw(self);
    }
    pub fn drop_shadow_rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32,
                                    r: f32, fill: Fill, style: ShadowStyle) {
        self.with_shadow(style, |c| c.rounded_rect_fill(x, y, w, h, r, fill.clone()));
    }
    pub fn drop_shadow_circle(&mut self, cx: f32, cy: f32, r: f32,
                              fill: Fill, style: ShadowStyle) {
        self.with_shadow(style, |c| c.ellipse_fill(cx, cy, r, r, 0.0, fill.clone()));
    }
    /// Inner glow: cahaya merembes dari tepi dalam rounded rect.
    pub fn inner_glow_rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32,
                                   r: f32, color: Color, strength: f32) {
        self.save();
        self.clip_rounded_rect(x, y, w, h, r);
        for i in 0..7 {
            let inset = i as f32 * 4.0;
            let a = (strength * (1.0 - i as f32 / 7.0) * 90.0) as u8;
            if a == 0 { continue; }
            let c = rgba((color.red() * 255.0) as u8, (color.green() * 255.0) as u8,
                         (color.blue() * 255.0) as u8, a);
            self.rounded_rect_stroke(x + inset, y + inset, w - inset * 2.0,
                                     h - inset * 2.0, (r - inset).max(0.0),
                                     &StrokeStyle::new(7.0, c));
        }
        self.restore();
    }
    /// Highlight glossy elips (pantulan cahaya di permukaan bentuk).
    pub fn highlight_ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32,
                             rotate_deg: f32, alpha: f32) {
        self.ellipse_fill(cx, cy, rx, ry, rotate_deg,
            Fill::radial(cx, cy, rx.max(ry), &[
                (0.0, rgba(255, 255, 255, (alpha.clamp(0.0, 1.0) * 255.0) as u8)),
                (1.0, rgba(255, 255, 255, 0)),
            ]));
    }
    /// Cahaya radial aditif (blend Screen): menerangi area sekitar titik.
    pub fn radial_light(&mut self, cx: f32, cy: f32, r: f32, color: Color,
                        intensity: f32) {
        let Some(path) = ellipse_path(cx, cy, r, r) else { return };
        let mut paint = Paint::default();
        paint.anti_alias = true;
        paint.blend_mode = tiny_skia::BlendMode::Screen;
        let a = (intensity.clamp(0.0, 1.0) * color.alpha() * self.state.alpha * 255.0) as u8;
        let (r8, g8, b8) = ((color.red() * 255.0) as u8, (color.green() * 255.0) as u8,
                            (color.blue() * 255.0) as u8);
        let c = rgba(r8, g8, b8, a);
        if let Some(shader) = RadialGradient::new(
            Point::from_xy(cx, cy), Point::from_xy(cx, cy), r,
            vec![GradientStop::new(0.0, c),
                 GradientStop::new(1.0, rgba(r8, g8, b8, 0))],
            SpreadMode::Pad, Transform::identity(),
        ) { paint.shader = shader; }
        self.pixmap.fill_path(&path, &paint, FillRule::Winding,
                              self.state.transform, self.state.mask.as_ref());
    }
    /// Vignette layar penuh (mengabaikan kamera): tepi digelapkan/diwarnai.
    pub fn vignette(&mut self, strength: f32, color: Color) {
        let (w, h) = (self.pixmap.width() as f32, self.pixmap.height() as f32);
        self.save();
        self.state.transform = Transform::identity();
        self.state.mask = None;
        self.state.alpha = 1.0;
        let a = (strength.clamp(0.0, 1.0) * color.alpha() * 255.0) as u8;
        let (r8, g8, b8) = ((color.red() * 255.0) as u8, (color.green() * 255.0) as u8,
                            (color.blue() * 255.0) as u8);
        let edge = rgba(r8, g8, b8, a);
        let clear = rgba(r8, g8, b8, 0);
        self.rect_fill(0.0, 0.0, w, h,
            Fill::radial(w / 2.0, h / 2.0, (w * w + h * h).sqrt() / 2.0,
                         &[(0.45, clear), (1.0, edge)]));
        self.restore();
    }

    // --- blur & glow (v0.3) ---
    /// Gambar layer lalu blur hasilnya (gaussian aproksimasi) sebelum
    /// dikomposit — untuk latar lembut / depth-of-field sederhana.
    /// `radius` dalam satuan ruang dunia (ikut kamera, v0.3.5).
    pub fn blur_layer(&mut self, radius: f32, draw: impl FnOnce(&mut Canvas)) {
        let radius = radius * self.world_scale();
        let layer = self.offscreen(draw);
        if let Some((crop, cx, cy)) =
            Self::crop_to_alpha(&layer, (radius * 3.0).ceil() as i32 + 2) {
            let blurred = blur_pixmap(&crop, radius);
            self.composite(&blurred, cx as f32, cy as f32, 1.0);
        }
    }
    /// Glow neon: halo warna dari bentuk `draw`, lalu bentuknya sendiri.
    /// `radius` halo dalam satuan ruang dunia (ikut kamera, v0.3.5).
    pub fn glow(&mut self, color: Color, radius: f32, strength: f32,
                draw: impl Fn(&mut Canvas)) {
        let radius = radius * self.world_scale();
        let layer = self.offscreen(|c| draw(c));
        let Some((crop, cx, cy)) =
            Self::crop_to_alpha(&layer, (radius * 3.0).ceil() as i32 + 2) else {
            draw(self);
            return;
        };
        let mut tinted = tint_alpha(&crop, color, 1.0);
        for px in tinted.data_mut().chunks_exact_mut(4) {
            let a = px[3] as f32 / 255.0;
            if a > 0.0 {
                let boost = a.sqrt() / a;
                px[0] = (px[0] as f32 * boost).min(255.0) as u8;
                px[1] = (px[1] as f32 * boost).min(255.0) as u8;
                px[2] = (px[2] as f32 * boost).min(255.0) as u8;
                px[3] = (a.sqrt() * 255.0) as u8;
            }
        }
        let mut halo = blur_pixmap(&tinted, radius);
        // kurva alpha pasca-blur: ekor halo yang sangat tipis tetap terlihat
        for px in halo.data_mut().chunks_exact_mut(4) {
            let a = px[3] as f32 / 255.0;
            if a > 0.0 && a < 1.0 {
                let boost = a.powf(0.55) / a;
                px[0] = (px[0] as f32 * boost).min(255.0) as u8;
                px[1] = (px[1] as f32 * boost).min(255.0) as u8;
                px[2] = (px[2] as f32 * boost).min(255.0) as u8;
                px[3] = (a.powf(0.55) * 255.0) as u8;
            }
        }
        let passes = strength.ceil().max(1.0) as i32;
        for i in 0..passes {
            let o = if i == passes - 1 { strength - (passes - 1) as f32 } else { 1.0 };
            self.composite(&halo, cx as f32, cy as f32, o.clamp(0.0, 1.0));
        }
        draw(self);
    }
    /// Blur area yang sudah tergambar (frosted glass di bawah panel).
    /// Ruang layar: panggil sebelum transform kamera / sesudah restore.
    pub fn blur_region(&mut self, x: f32, y: f32, w: f32, h: f32,
                       radius: f32, corner: f32) {
        let rect = tiny_skia::IntRect::from_xywh(
            x.max(0.0) as i32, y.max(0.0) as i32, w.max(0.0) as u32, h.max(0.0) as u32);
        let Some(rect) = rect else { return };
        let Some(crop) = self.pixmap.clone_rect(rect) else { return };
        let blurred = blur_pixmap(&crop, radius);
        self.save();
        self.state.transform = Transform::identity();
        self.state.mask = None;
        self.clip_rounded_rect(x, y, w, h, corner);
        let paint = PixmapPaint { quality: tiny_skia::FilterQuality::Bilinear,
                                  ..Default::default() };
        self.pixmap.draw_pixmap(x as i32, y as i32, blurred.as_ref(), &paint,
                                Transform::identity(), self.state.mask.as_ref());
        self.restore();
    }

    /// Seperti `blur_region`, tapi rect + radius + corner dalam satuan
    /// RUANG DUNIA (v0.3.5): panel frosted ikut kamera. Area layar yang
    /// diblur adalah bbox hasil transform rect dunia; clip-nya mengikuti
    /// rounded-rect dunia yang tertransformasi (rotasi kamera dihormati).
    pub fn blur_region_world(&mut self, x: f32, y: f32, w: f32, h: f32,
                             radius: f32, corner: f32) {
        let t = self.state.transform;
        let corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)];
        let screen: Vec<(f32, f32)> = corners.iter().map(|&(px, py)| {
            (t.sx * px + t.kx * py + t.tx, t.ky * px + t.sy * py + t.ty)
        }).collect();
        let min_x = screen.iter().fold(f32::MAX, |m, p| m.min(p.0)).floor();
        let min_y = screen.iter().fold(f32::MAX, |m, p| m.min(p.1)).floor();
        let max_x = screen.iter().fold(f32::MIN, |m, p| m.max(p.0)).ceil();
        let max_y = screen.iter().fold(f32::MIN, |m, p| m.max(p.1)).ceil();
        let rect = tiny_skia::IntRect::from_xywh(
            min_x.max(0.0) as i32, min_y.max(0.0) as i32,
            (max_x - min_x).max(0.0) as u32, (max_y - min_y).max(0.0) as u32);
        let Some(rect) = rect else { return };
        let Some(crop) = self.pixmap.clone_rect(rect) else { return };
        let blurred = blur_pixmap(&crop, radius * self.world_scale());
        self.save();
        // clip dalam ruang dunia aktif, komposit dalam ruang layar
        self.clip_rounded_rect(x, y, w, h, corner);
        let mask = self.state.mask.clone();
        self.state.transform = Transform::identity();
        self.state.mask = mask;
        let paint = PixmapPaint { quality: tiny_skia::FilterQuality::Bilinear,
                                  ..Default::default() };
        self.pixmap.draw_pixmap(rect.x(), rect.y(), blurred.as_ref(), &paint,
                                Transform::identity(), self.state.mask.as_ref());
        self.restore();
    }

    // --- kamera (v0.3) ---
    /// Terapkan kamera ke state saat ini (di dalam save/restore).
    pub fn camera(&mut self, cam: Camera) {
        let (w, h) = (self.pixmap.width() as f32, self.pixmap.height() as f32);
        self.translate(w / 2.0, h / 2.0);
        self.scale(cam.zoom, cam.zoom);
        self.rotate_deg(cam.rotation_deg);
        self.translate(-cam.x, -cam.y);
    }
    pub fn with_camera(&mut self, cam: Camera, draw: impl FnOnce(&mut Canvas)) {
        self.save();
        self.camera(cam);
        draw(self);
        self.restore();
    }

    // --- caption karaoke kata-per-kata (v0.3) ---
    /// Caption dengan kata aktif disorot (chip + membesar), wrap otomatis,
    /// dan (bila `respect_safe_zone`) blok teks dijepit ke zona aman UI.
    /// Mengembalikan indeks kata aktif pada detik `t`.
    pub fn karaoke_caption(&mut self, words: &[CaptionWord], t: f32,
                           cx: f32, cy: f32, style: &CaptionStyle) -> Option<usize> {
        if words.is_empty() { return None; }
        let space = self.text_width(" ", style.size);
        let max_w = style.max_width.unwrap_or(self.pixmap.width() as f32 * 0.86);
        // Lebar slot diukur pada ukuran kata aktif (1.12x) untuk semua
        // kata: kata aktif membesar di dalam slotnya sendiri, tidak
        // menimpa tetangga, layout stabil (v0.3.5).
        let slot_w = |c: &Canvas, text: &str| c.text_width(text, style.size * 1.12);
        let mut lines: Vec<Vec<usize>> = vec![Vec::new()];
        let mut line_w = 0.0f32;
        for (i, word) in words.iter().enumerate() {
            let ww = slot_w(self, &word.text);
            let add = if lines.last().unwrap().is_empty() { ww } else { ww + space };
            if line_w + add > max_w && !lines.last().unwrap().is_empty() {
                lines.push(Vec::new());
                line_w = ww;
            } else {
                line_w += add;
            }
            lines.last_mut().unwrap().push(i);
        }
        let line_h = style.size * style.line_gap;
        let block_h = line_h * lines.len() as f32;
        let mut top = cy - block_h / 2.0;
        if style.respect_safe_zone {
            let (_, sy, _, sh) = safe_zone(self.pixmap.width(), self.pixmap.height());
            top = top.clamp(sy, (sy + sh - block_h).max(sy));
        }
        let active = words.iter().position(|w| t >= w.start && t < w.end);
        for (li, line) in lines.iter().enumerate() {
            let widths: Vec<f32> = line.iter()
                .map(|&i| slot_w(self, &words[i].text)).collect();
            let total: f32 = widths.iter().sum::<f32>()
                + space * (line.len().saturating_sub(1)) as f32;
            let mut x = cx - total / 2.0;
            let y = top + line_h * (li as f32 + 0.5);
            for (k, &i) in line.iter().enumerate() {
                let is_active = active == Some(i);
                if is_active {
                    if let Some(chip) = style.chip {
                        let pad_x = style.size * 0.22;
                        self.rounded_rect_fill(x - pad_x, y - style.size * 0.72,
                            widths[k] + pad_x * 2.0, style.size * 1.44,
                            style.size * 0.32, chip);
                    }
                }
                let size = if is_active { style.size * 1.12 } else { style.size };
                let color = if is_active { style.active } else { style.inactive };
                self.text_center_styled(x + widths[k] / 2.0, y, &words[i].text,
                                        size, color, style.outline_w,
                                        style.outline_color);
                x += widths[k] + space;
            }
        }
        active
    }
}

/// Satu kata caption dengan timing detik.
#[derive(Clone, Debug)]
pub struct CaptionWord {
    pub text: String,
    pub start: f32,
    pub end: f32,
}
/// Bagi kalimat jadi kata bertiming rata mulai detik `start`.
pub fn caption_words(text: &str, start: f32, per_word: f32) -> Vec<CaptionWord> {
    text.split_whitespace().enumerate().map(|(i, w)| CaptionWord {
        text: w.to_string(),
        start: start + i as f32 * per_word,
        end: start + (i + 1) as f32 * per_word,
    }).collect()
}
/// Satu cue caption (satu kalimat/blok subtitle) dengan kata bertiming.
#[derive(Clone, Debug)]
pub struct CaptionCue {
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub words: Vec<CaptionWord>,
}
impl CaptionCue {
    fn new(start: f32, end: f32, text: String) -> Self {
        // Kata dibagi proporsional panjang karakter di dalam rentang cue:
        // kata panjang dapat waktu lebih lama daripada kata pendek.
        let parts: Vec<&str> = text.split_whitespace().collect();
        let total: usize = parts.iter().map(|w| w.chars().count() + 1).sum();
        let mut words = Vec::new();
        let mut t = start;
        for (i, w) in parts.iter().enumerate() {
            let share = if total == 0 { 0.0 }
                else { (w.chars().count() + 1) as f32 / total as f32 };
            let wend = if i + 1 == parts.len() { end }
                       else { t + (end - start) * share };
            words.push(CaptionWord { text: w.to_string(), start: t, end: wend });
            t = wend;
        }
        Self { start, end, text, words }
    }
}

/// Cue yang aktif pada detik `t`, bila ada.
pub fn caption_cue_at(cues: &[CaptionCue], t: f32) -> Option<&CaptionCue> {
    cues.iter().find(|c| t >= c.start && t < c.end)
}

fn parse_srt_time(s: &str) -> Option<f32> {
    // "HH:MM:SS,mmm" (koma atau titik)
    let s = s.trim().replace(',', ".");
    let mut it = s.split(':');
    let h: f32 = it.next()?.parse().ok()?;
    let m: f32 = it.next()?.parse().ok()?;
    let sec: f32 = it.next()?.parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec)
}

fn strip_srt_tags(line: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in line.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_string()
}

/// Parse subtitle SRT (v0.3.5): blok bernomor, timing
/// `HH:MM:SS,mmm --> HH:MM:SS,mmm`, teks multi-baris, tag HTML dibuang.
/// Kata di dalam cue bertiming proporsional panjangnya; untuk timing
/// per-kata yang persis dari ASR/TTS pakai `parse_word_timing_json`.
pub fn parse_srt(content: &str) -> Result<Vec<CaptionCue>, String> {
    let mut cues = Vec::new();
    for block in content.replace("\r\n", "\n").split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
        let Some(ti) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let mut parts = lines[ti].splitn(2, "-->");
        let start = parts.next().and_then(parse_srt_time)
            .ok_or_else(|| format!("timing SRT tidak valid: {}", lines[ti]))?;
        let end_str = parts.next().unwrap_or("").split_whitespace().next().unwrap_or("");
        let end = parse_srt_time(end_str)
            .ok_or_else(|| format!("timing SRT tidak valid: {}", lines[ti]))?;
        let text = lines[ti + 1..].iter()
            .map(|l| strip_srt_tags(l))
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>().join(" ");
        if !text.is_empty() && end > start {
            cues.push(CaptionCue::new(start, end, text));
        }
    }
    if cues.is_empty() {
        return Err("tidak ada cue SRT yang terbaca".to_string());
    }
    cues.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    Ok(cues)
}

/// Ambil field string JSON sederhana dari satu objek datar.
fn json_string_field(obj: &str, keys: &[&str]) -> Option<String> {
    for key in keys {
        let pat = format!("\"{key}\"");
        if let Some(pos) = obj.find(&pat) {
            let rest = &obj[pos + pat.len()..];
            let rest = rest.trim_start().strip_prefix(':')?.trim_start();
            let rest = rest.strip_prefix('"')?;
            let mut out = String::new();
            let mut chars = rest.chars();
            while let Some(ch) = chars.next() {
                match ch {
                    '"' => return Some(out),
                    '\\' => match chars.next() {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('u') => {
                            let hex: String = chars.by_ref().take(4).collect();
                            if let Some(c) = u32::from_str_radix(&hex, 16)
                                .ok().and_then(char::from_u32) { out.push(c); }
                        }
                        Some(c) => out.push(c),
                        None => return None,
                    },
                    _ => out.push(ch),
                }
            }
        }
    }
    None
}
fn json_number_field(obj: &str, keys: &[&str]) -> Option<f32> {
    for key in keys {
        let pat = format!("\"{key}\"");
        if let Some(pos) = obj.find(&pat) {
            let rest = &obj[pos + pat.len()..];
            let rest = rest.trim_start().strip_prefix(':')?.trim_start();
            let num: String = rest.chars()
                .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+'))
                .collect();
            if let Ok(v) = num.parse::<f32>() { return Some(v); }
        }
    }
    None
}

/// Parse word-timing JSON dari ASR/TTS (v0.3.5), tanpa dependensi serde.
/// Bentuk yang diterima: array objek datar, atau `{"words": [...]}` /
/// `{"segments": [{"words": [...]}]}`, dengan field teks `text`|`word`
/// dan timing detik `start`/`end` (atau `start_time`/`end_time`), atau
/// milidetik `start_ms`/`end_ms`. Hasil terurut menurut waktu mulai.
pub fn parse_word_timing_json(content: &str) -> Result<Vec<CaptionWord>, String> {
    let mut words = Vec::new();
    // Pindai objek datar {...} tanpa nesting di dalamnya.
    let bytes: Vec<char> = content.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == '{' {
            let mut depth = 0;
            let mut j = i;
            let mut in_str = false;
            let mut has_nested = false;
            while j < bytes.len() {
                match bytes[j] {
                    '"' if j == 0 || bytes[j - 1] != '\\' => in_str = !in_str,
                    '{' if !in_str => { depth += 1; if depth > 1 { has_nested = true; } }
                    '}' if !in_str => { depth -= 1; if depth == 0 { break; } }
                    _ => {}
                }
                j += 1;
            }
            if j >= bytes.len() { break; }
            if !has_nested {
                let obj: String = bytes[i..=j].iter().collect();
                if let Some(text) = json_string_field(&obj, &["text", "word"]) {
                    let start = json_number_field(&obj, &["start", "start_time"])
                        .or_else(|| json_number_field(&obj, &["start_ms"]).map(|v| v / 1000.0));
                    let end = json_number_field(&obj, &["end", "end_time"])
                        .or_else(|| json_number_field(&obj, &["end_ms"]).map(|v| v / 1000.0));
                    if let (Some(start), Some(end)) = (start, end) {
                        let text = text.trim().to_string();
                        if !text.is_empty() && end > start {
                            words.push(CaptionWord { text, start, end });
                        }
                    }
                }
            }
            // Objek bersarang: masuk ke dalamnya, jangan lewati isinya.
            i = if has_nested { i + 1 } else { j + 1 };
        } else {
            i += 1;
        }
    }
    if words.is_empty() {
        return Err("tidak ada word timing yang terbaca dari JSON".to_string());
    }
    words.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
    Ok(words)
}

/// Kelompokkan kata bertiming jadi cue per kalimat (jeda > `gap` detik
/// atau tanda akhir kalimat memutus cue) untuk karaoke per blok.
pub fn caption_cues_from_words(words: &[CaptionWord], gap: f32) -> Vec<CaptionCue> {
    let mut cues = Vec::new();
    let mut cur: Vec<CaptionWord> = Vec::new();
    for w in words {
        let break_before = cur.last().map(|p: &CaptionWord| {
            w.start - p.end > gap
                || p.text.ends_with(['.', '!', '?'])
        }).unwrap_or(false);
        if break_before && !cur.is_empty() {
            cues.push(cue_from_words(std::mem::take(&mut cur)));
        }
        cur.push(w.clone());
    }
    if !cur.is_empty() { cues.push(cue_from_words(cur)); }
    cues
}
fn cue_from_words(words: Vec<CaptionWord>) -> CaptionCue {
    let start = words.first().map(|w| w.start).unwrap_or(0.0);
    let end = words.last().map(|w| w.end).unwrap_or(0.0);
    let text = words.iter().map(|w| w.text.as_str())
        .collect::<Vec<_>>().join(" ");
    CaptionCue { start, end, text, words }
}

impl Canvas {
    /// Gambar caption cue yang aktif pada detik `t` (dari SRT/JSON);
    /// tidak menggambar apa pun di jeda antar-cue.
    pub fn caption_at(&mut self, cues: &[CaptionCue], t: f32,
                      cx: f32, cy: f32, style: &CaptionStyle) -> Option<usize> {
        let cue = caption_cue_at(cues, t)?;
        self.karaoke_caption(&cue.words, t, cx, cy, style)
    }
}

#[derive(Clone, Debug)]
pub struct CaptionStyle {
    pub size: f32,
    pub active: Color,
    pub inactive: Color,
    pub outline_w: f32,
    pub outline_color: Color,
    pub chip: Option<Color>,
    pub max_width: Option<f32>,
    pub respect_safe_zone: bool,
    pub line_gap: f32,
}
impl Default for CaptionStyle {
    fn default() -> Self {
        Self {
            size: 54.0,
            active: rgb(20, 20, 30),
            inactive: rgb(255, 255, 255),
            outline_w: 5.0,
            outline_color: rgba(0, 0, 0, 200),
            chip: Some(rgb(255, 210, 60)),
            max_width: None,
            respect_safe_zone: true,
            line_gap: 1.35,
        }
    }
}
/// Zona aman UI (x, y, w, h): area yang tidak tertutup tombol/caption
/// platform. Vertikal (Shorts/Reels): atas 11%, bawah 18%, kanan 13%.
pub fn safe_zone(w: u32, h: u32) -> (f32, f32, f32, f32) {
    let (w, h) = (w as f32, h as f32);
    if h > w {
        (w * 0.06, h * 0.11, w * (1.0 - 0.06 - 0.13), h * (1.0 - 0.11 - 0.18))
    } else {
        (w * 0.05, h * 0.06, w * 0.90, h * 0.88)
    }
}

/// Grid titik kontrol mesh warp: posisi ternormalisasi 0..1 yang sudah
/// terdisplace, row-major (cols+1) x (rows+1) titik.
#[derive(Clone, Debug)]
pub struct MeshWarp {
    pub cols: usize,
    pub rows: usize,
    pub points: Vec<(f32, f32)>,
}
impl MeshWarp {
    pub fn identity(cols: usize, rows: usize) -> Self {
        let mut points = Vec::new();
        for j in 0..=rows {
            for i in 0..=cols {
                points.push((i as f32 / cols as f32, j as f32 / rows as f32));
            }
        }
        Self { cols, rows, points }
    }
    /// Gelombang bendera/air: displace y sinusoidal menurut x + fase,
    /// amplitudo membesar ke kanan (tepi kiri tertambat).
    pub fn wave(cols: usize, rows: usize, amp: f32, phase: f32) -> Self {
        let mut m = Self::identity(cols, rows);
        for p in &mut m.points {
            p.1 += amp * p.0 * (p.0 * std::f32::consts::TAU * 1.25 + phase).sin();
            p.0 += amp * 0.3 * (p.1 * std::f32::consts::PI + phase).sin() * p.0;
        }
        m
    }
    pub fn point(&self, i: usize, j: usize) -> (f32, f32) {
        self.points[j * (self.cols + 1) + i]
    }
}

fn affine_from_triangles(src: [(f32, f32); 3], dst: [(f32, f32); 3]) -> Option<Transform> {
    let (x0, y0) = src[0];
    let (dx1, dy1) = (src[1].0 - x0, src[1].1 - y0);
    let (dx2, dy2) = (src[2].0 - x0, src[2].1 - y0);
    let det = dx1 * dy2 - dx2 * dy1;
    if det.abs() < 1e-6 { return None; }
    let (ux1, uy1) = (dst[1].0 - dst[0].0, dst[1].1 - dst[0].1);
    let (ux2, uy2) = (dst[2].0 - dst[0].0, dst[2].1 - dst[0].1);
    let a = (ux1 * dy2 - ux2 * dy1) / det;
    let c = (ux2 * dx1 - ux1 * dx2) / det;
    let b = (uy1 * dy2 - uy2 * dy1) / det;
    let d = (uy2 * dx1 - uy1 * dx2) / det;
    Some(Transform::from_row(a, b, c, d,
                             dst[0].0 - a * x0 - c * y0,
                             dst[0].1 - b * x0 - d * y0))
}

impl Canvas {
    fn mesh_warp_manual(&mut self, img: &Pixmap, x: f32, y: f32,
                        w: f32, h: f32, mesh: &MeshWarp, opacity: f32) {
        let (iw, ih) = (img.width() as f32, img.height() as f32);
        let (pw, ph) = (self.pixmap.width() as i32, self.pixmap.height() as i32);
        let alpha = (opacity * self.state.alpha).clamp(0.0, 1.0);
        let dst = |i: usize, j: usize| {
            let p = mesh.point(i, j);
            (x + p.0 * w, y + p.1 * h)
        };
        let src = |i: usize, j: usize| {
            (i as f32 / mesh.cols as f32 * (iw - 1.0),
             j as f32 / mesh.rows as f32 * (ih - 1.0))
        };
        let sample = |u: f32, v: f32| -> [f32; 4] {
            let u = u.clamp(0.0, iw - 1.0);
            let v = v.clamp(0.0, ih - 1.0);
            let (x0, y0) = (u.floor() as i32, v.floor() as i32);
            let (fx, fy) = (u - x0 as f32, v - y0 as f32);
            let mut out = [0f32; 4];
            for (dx, dy, wt) in [(0, 0, (1.0 - fx) * (1.0 - fy)),
                                 (1, 0, fx * (1.0 - fy)),
                                 (0, 1, (1.0 - fx) * fy),
                                 (1, 1, fx * fy)] {
                let sx = (x0 + dx).clamp(0, iw as i32 - 1) as usize;
                let sy = (y0 + dy).clamp(0, ih as i32 - 1) as usize;
                let i = (sy * iw as usize + sx) * 4;
                for ch in 0..4 {
                    out[ch] += img.data()[i + ch] as f32 * wt;
                }
            }
            out
        };
        for j in 0..mesh.rows {
            for i in 0..mesh.cols {
                let tris = [
                    ([src(i, j), src(i + 1, j), src(i, j + 1)],
                     [dst(i, j), dst(i + 1, j), dst(i, j + 1)]),
                    ([src(i + 1, j), src(i + 1, j + 1), src(i, j + 1)],
                     [dst(i + 1, j), dst(i + 1, j + 1), dst(i, j + 1)]),
                ];
                for (s, d) in tris {
                    let area = (d[1].0 - d[0].0) * (d[2].1 - d[0].1)
                             - (d[1].1 - d[0].1) * (d[2].0 - d[0].0);
                    if area.abs() < 1e-6 { continue; }
                    let min_x = d.iter().map(|p| p.0).fold(f32::MAX, f32::min)
                        .floor() as i32;
                    let max_x = d.iter().map(|p| p.0).fold(f32::MIN, f32::max)
                        .ceil() as i32;
                    let min_y = d.iter().map(|p| p.1).fold(f32::MAX, f32::min)
                        .floor() as i32;
                    let max_y = d.iter().map(|p| p.1).fold(f32::MIN, f32::max)
                        .ceil() as i32;
                    for py in min_y.max(0)..=max_y.min(ph - 1) {
                        for px in min_x.max(0)..=max_x.min(pw - 1) {
                            let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                            let w0 = ((d[1].0 - fx) * (d[2].1 - fy)
                                    - (d[1].1 - fy) * (d[2].0 - fx)) / area;
                            let w1 = ((d[2].0 - fx) * (d[0].1 - fy)
                                    - (d[2].1 - fy) * (d[0].0 - fx)) / area;
                            let w2 = 1.0 - w0 - w1;
                            if w0 < -0.001 || w1 < -0.001 || w2 < -0.001 {
                                continue;
                            }
                            let u = w0 * s[0].0 + w1 * s[1].0 + w2 * s[2].0;
                            let v = w0 * s[0].1 + w1 * s[1].1 + w2 * s[2].1;
                            let c = sample(u, v);
                            let a = c[3] / 255.0 * alpha;
                            if a <= 0.0 { continue; }
                            let idx = ((py * pw + px) * 4) as usize;
                            let data = self.pixmap.data_mut();
                            for ch in 0..3 {
                                data[idx + ch] = (c[ch] * alpha
                                    + data[idx + ch] as f32 * (1.0 - a)) as u8;
                            }
                            data[idx + 3] = (255.0 * a
                                + data[idx + 3] as f32 * (1.0 - a)) as u8;
                        }
                    }
                }
            }
        }
    }
    /// Warp gambar mengikuti mesh titik kontrol ke rect tujuan (x, y, w, h):
    /// tiap sel ditriangulasi, tekstur dipetakan afin per segitiga.
    pub fn mesh_warp_image(&mut self, img: &Pixmap, x: f32, y: f32,
                           w: f32, h: f32, mesh: &MeshWarp, opacity: f32) {
        if opacity <= 0.0 { return; }
        // Jalur cepat ruang layar: raster segitiga manual bilinear, tanpa
        // mask full-screen per segitiga. Di bawah transform/clip memakai
        // jalur clip+affine di bawah.
        if is_identity(self.state.transform) && self.state.mask.is_none() {
            self.mesh_warp_manual(img, x, y, w, h, mesh, opacity);
            return;
        }
        let (iw, ih) = (img.width() as f32, img.height() as f32);
        let dst = |i: usize, j: usize| {
            let p = mesh.point(i, j);
            (x + p.0 * w, y + p.1 * h)
        };
        let src = |i: usize, j: usize| {
            (i as f32 / mesh.cols as f32 * iw, j as f32 / mesh.rows as f32 * ih)
        };
        for j in 0..mesh.rows {
            for i in 0..mesh.cols {
                let tris = [
                    ([src(i, j), src(i + 1, j), src(i, j + 1)],
                     [dst(i, j), dst(i + 1, j), dst(i, j + 1)]),
                    ([src(i + 1, j), src(i + 1, j + 1), src(i, j + 1)],
                     [dst(i + 1, j), dst(i + 1, j + 1), dst(i, j + 1)]),
                ];
                for (s, d) in tris {
                    let Some(affine) = affine_from_triangles(s, d) else { continue };
                    // lebarkan segitiga clip sedikit agar tidak ada celah seam
                    let cen = ((d[0].0 + d[1].0 + d[2].0) / 3.0,
                               (d[0].1 + d[1].1 + d[2].1) / 3.0);
                    let grown: Vec<(f32, f32)> = d.iter().map(|p| {
                        let (vx, vy) = (p.0 - cen.0, p.1 - cen.1);
                        let len = (vx * vx + vy * vy).sqrt().max(1e-3);
                        (p.0 + vx / len * 0.7, p.1 + vy / len * 0.7)
                    }).collect();
                    self.save();
                    self.clip_path(&{
                        let mut p = Path2D::new();
                        p.move_to(grown[0].0, grown[0].1)
                            .line_to(grown[1].0, grown[1].1)
                            .line_to(grown[2].0, grown[2].1).close();
                        match p.build() { Some(path) => path, None => { self.restore(); continue; } }
                    });
                    let paint = PixmapPaint {
                        opacity: (opacity * self.state.alpha).clamp(0.0, 1.0),
                        quality: tiny_skia::FilterQuality::Bilinear,
                        ..Default::default()
                    };
                    let transform = self.state.transform.pre_concat(affine);
                    self.pixmap.draw_pixmap(0, 0, img.as_ref(), &paint,
                                            transform, self.state.mask.as_ref());
                    self.restore();
                }
            }
        }
    }
}

/// Jenis partikel bawaan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParticleKind { Confetti, Sparkle, Bubble }
/// Emitter partikel deterministik (seeded): posisi murni fungsi waktu,
/// jadi scrub/render paralel menghasilkan frame yang sama persis.
#[derive(Clone, Debug)]
pub struct ParticleEmitter {
    pub kind: ParticleKind,
    pub seed: u64,
    pub count: usize,
    pub origin: (f32, f32),
    pub spread: (f32, f32),
    pub velocity: (f32, f32),
    pub velocity_spread: (f32, f32),
    pub gravity: f32,
    pub life: f32,
    pub size: f32,
    pub colors: Vec<Color>,
}
impl ParticleEmitter {
    fn base(kind: ParticleKind, origin: (f32, f32)) -> Self {
        Self {
            kind, seed: 1, count: 80, origin, spread: (600.0, 40.0),
            velocity: (0.0, 60.0), velocity_spread: (120.0, 80.0),
            gravity: 260.0, life: 3.0, size: 14.0,
            colors: vec![rgb(255, 90, 90), rgb(255, 200, 60), rgb(80, 200, 160),
                         rgb(90, 150, 255), rgb(200, 120, 255)],
        }
    }
    pub fn confetti(origin: (f32, f32)) -> Self { Self::base(ParticleKind::Confetti, origin) }
    pub fn sparkle(origin: (f32, f32)) -> Self {
        let mut e = Self::base(ParticleKind::Sparkle, origin);
        e.spread = (700.0, 500.0);
        e.velocity = (0.0, -30.0);
        e.velocity_spread = (40.0, 40.0);
        e.gravity = 0.0;
        e.life = 1.6;
        e.colors = vec![rgb(255, 220, 120), rgb(255, 255, 255), rgb(160, 220, 255)];
        e
    }
    pub fn bubble(origin: (f32, f32)) -> Self {
        let mut e = Self::base(ParticleKind::Bubble, origin);
        e.velocity = (0.0, -140.0);
        e.velocity_spread = (50.0, 70.0);
        e.gravity = -30.0;
        e.life = 4.0;
        e.size = 26.0;
        e.colors = vec![rgb(170, 220, 255), rgb(200, 240, 255)];
        e
    }
    pub fn draw(&self, c: &mut Canvas, t: f32) {
        for i in 0..self.count {
            let s = self.seed.wrapping_mul(0x2545F491).wrapping_add(i as u64 * 0x9E3779B9);
            let (r1, r2, r3, r4, r5) = (random(s), random(s + 1), random(s + 2),
                                        random(s + 3), random(s + 4));
            let life = self.life * (0.7 + 0.6 * r3);
            let age = (t + r1 * life).rem_euclid(life);
            let p = age / life;
            let fade = (p * 6.0).min(1.0) * ((1.0 - p) * 4.0).min(1.0);
            if fade <= 0.0 { continue; }
            let x0 = self.origin.0 + (r2 - 0.5) * self.spread.0;
            let y0 = self.origin.1 + (r4 - 0.5) * self.spread.1;
            let vx = self.velocity.0 + (r5 - 0.5) * self.velocity_spread.0;
            let vy = self.velocity.1 + (r3 - 0.5) * self.velocity_spread.1;
            let sway = (age * (2.0 + r2 * 3.0) + r1 * 6.28).sin();
            let x = x0 + vx * age + sway * 22.0;
            let y = y0 + vy * age + 0.5 * self.gravity * age * age;
            let color = self.colors[i % self.colors.len().max(1)];
            let a = (fade * 255.0) as u8;
            let col = rgba((color.red() * 255.0) as u8, (color.green() * 255.0) as u8,
                           (color.blue() * 255.0) as u8, a);
            let size = self.size * (0.6 + 0.8 * r4);
            match self.kind {
                ParticleKind::Confetti => {
                    c.save();
                    c.translate(x, y);
                    c.rotate_deg(age * (180.0 + r2 * 360.0) + r1 * 360.0);
                    let flip = (age * (4.0 + r5 * 4.0)).cos().abs().max(0.15);
                    c.rect_fill(-size / 2.0, -size * flip / 4.0, size,
                                size * flip / 2.0, col);
                    c.restore();
                }
                ParticleKind::Sparkle => {
                    let tw = 0.35 + 0.65 * (age * 9.0 + r1 * 6.28).sin().abs();
                    let r = size * tw;
                    let mut pts = Vec::new();
                    for k in 0..8 {
                        let ang = k as f32 * std::f32::consts::FRAC_PI_4;
                        let rad = if k % 2 == 0 { r } else { r * 0.28 };
                        pts.push((x + rad * ang.cos(), y + rad * ang.sin()));
                    }
                    c.polygon(&pts, col);
                }
                ParticleKind::Bubble => {
                    let r = size * (0.5 + 0.5 * p);
                    c.ellipse_stroke(x, y, r, r, 0.0,
                        &StrokeStyle::new(2.5, col));
                    c.circle(x - r * 0.35, y - r * 0.35, r * 0.18,
                             rgba(255, 255, 255, (fade * 200.0) as u8));
                }
            }
        }
    }
}

/// Transisi bawaan antar adegan (helper Sequence).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transition { HardCut, Fade, SlideLeft, SlideRight, SlideUp,
                      WipeDiagonal, Zoom }
/// Render transisi: `draw_out` adegan lama, `draw_in` adegan baru,
/// `progress` 0..1. Selama transisi kedua adegan dirender offscreen.
pub fn render_transition(c: &mut Canvas, progress: f32, kind: Transition,
                         draw_out: impl Fn(&mut Canvas),
                         draw_in: impl Fn(&mut Canvas)) {
    let p = clamp01(progress);
    if kind == Transition::HardCut || p <= 0.0 {
        if kind == Transition::HardCut && p >= 0.5 { draw_in(c) } else { draw_out(c) }
        return;
    }
    if p >= 1.0 { draw_in(c); return; }
    let (w, h) = (c.pixmap.width() as f32, c.pixmap.height() as f32);
    let out_pm = c.offscreen(|cc| { cc.state = CanvasState {
        transform: Transform::identity(), mask: None, alpha: 1.0 }; draw_out(cc) });
    let in_pm = c.offscreen(|cc| { cc.state = CanvasState {
        transform: Transform::identity(), mask: None, alpha: 1.0 }; draw_in(cc) });
    let e = easing::ease_in_out_cubic(p);
    match kind {
        Transition::Fade => {
            c.composite(&out_pm, 0.0, 0.0, 1.0);
            c.composite(&in_pm, 0.0, 0.0, e);
        }
        Transition::SlideLeft | Transition::SlideRight | Transition::SlideUp => {
            let (dx, dy) = match kind {
                Transition::SlideLeft => ((1.0 - e) * w, 0.0),
                Transition::SlideRight => (-(1.0 - e) * w, 0.0),
                _ => (0.0, (1.0 - e) * h),
            };
            c.composite(&out_pm, -dx * 0.25, -dy * 0.25, 1.0);
            c.composite(&in_pm, dx, dy, 1.0);
        }
        Transition::WipeDiagonal => {
            c.composite(&out_pm, 0.0, 0.0, 1.0);
            let d = e * (w + h);
            c.save();
            c.state.transform = Transform::identity();
            c.state.mask = None;
            let mut path = Path2D::new();
            path.move_to(0.0, 0.0).line_to(d, 0.0).line_to(0.0, d).close();
            if let Some(path) = path.build() { c.clip_path(&path); }
            c.composite(&in_pm, 0.0, 0.0, 1.0);
            c.restore();
            c.line(d, 0.0, 0.0, d, 6.0, rgba(255, 255, 255, 220));
        }
        Transition::Zoom => {
            c.composite(&out_pm, 0.0, 0.0, 1.0);
            let s = 0.75 + 0.25 * e;
            c.save();
            c.translate(w / 2.0, h / 2.0);
            c.scale(s, s);
            c.translate(-w / 2.0, -h / 2.0);
            let paint = PixmapPaint { opacity: e,
                quality: tiny_skia::FilterQuality::Bilinear, ..Default::default() };
            c.pixmap.draw_pixmap(0, 0, in_pm.as_ref(), &paint,
                                 c.state.transform, None);
            c.restore();
        }
        Transition::HardCut => unreachable!(),
    }
}
impl Sequence {
    /// Alpha fade masuk/keluar di ujung Sequence (0 di luar rentang).
    pub fn fade_alpha(&self, frame: u32, fade_frames: u32) -> f32 {
        if frame < self.from || frame >= self.from + self.duration_in_frames {
            return 0.0;
        }
        let local = frame - self.from;
        let fade = fade_frames.max(1) as f32;
        (local as f32 / fade).min(1.0)
            .min((self.duration_in_frames - local) as f32 / fade)
            .clamp(0.0, 1.0)
    }
}

/// Level audio pada detik `t` dari waveform bucket `audio_waveform()`.
pub fn audio_level_at(waveform: &[f32], t: f32, duration: f32) -> f32 {
    if waveform.is_empty() || duration <= 0.0 { return 0.0; }
    let pos = (t / duration).clamp(0.0, 1.0) * (waveform.len() - 1) as f32;
    let i = pos.floor() as usize;
    let frac = pos - i as f32;
    let a = waveform[i];
    let b = waveform[(i + 1).min(waveform.len() - 1)];
    a + (b - a) * frac
}
/// Haluskan deret level (moving average) agar gerak tidak jitter.
pub fn smooth_levels(levels: &[f32], window: usize) -> Vec<f32> {
    if window <= 1 { return levels.to_vec(); }
    let half = window / 2;
    (0..levels.len()).map(|i| {
        let (s, e) = (i.saturating_sub(half), (i + half + 1).min(levels.len()));
        levels[s..e].iter().sum::<f32>() / (e - s) as f32
    }).collect()
}
/// Penggerak visual dari audio: level + spektrum (dari `audio_waveform` /
/// `audio_spectrum`) menjadi skala/opacity/bar.
#[derive(Clone, Debug)]
pub struct AudioReactive {
    pub level: f32,
    pub spectrum: Vec<f32>,
}
impl AudioReactive {
    pub fn new(level: f32, spectrum: Vec<f32>) -> Self {
        Self { level: level.clamp(0.0, 1.0), spectrum }
    }
    pub fn from_waveform(waveform: &[f32], t: f32, duration: f32) -> Self {
        Self::new(audio_level_at(waveform, t, duration), Vec::new())
    }
    /// Skala berdenyut mengikuti level: base * (1 + amount*level).
    pub fn scale(&self, base: f32, amount: f32) -> f32 {
        base * (1.0 + amount * self.level)
    }
    pub fn opacity(&self, base: f32, amount: f32) -> f32 {
        (base + amount * self.level).clamp(0.0, 1.0)
    }
    /// Tinggi bar ke-i (0..1) dari spektrum; fallback ke level.
    pub fn bar(&self, i: usize) -> f32 {
        self.spectrum.get(i).copied().unwrap_or(self.level).clamp(0.0, 1.0)
    }
}

/// Preset ekspor ukuran kanvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExportPreset { Shorts, Landscape16x9, Square1x1, Hd720 }
impl ExportPreset {
    pub fn size(&self) -> (u32, u32) {
        match self {
            ExportPreset::Shorts => (1080, 1920),
            ExportPreset::Landscape16x9 => (1920, 1080),
            ExportPreset::Square1x1 => (1080, 1080),
            ExportPreset::Hd720 => (1280, 720),
        }
    }
    pub fn config(&self, fps: u32, duration_in_frames: u32) -> VideoConfig {
        let (width, height) = self.size();
        VideoConfig { width, height, fps, duration_in_frames }
    }
    pub fn safe_zone(&self) -> (f32, f32, f32, f32) {
        let (w, h) = self.size();
        safe_zone(w, h)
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
    canvas.fonts = assets.fonts.clone();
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
    canvas.fonts = assets.fonts.clone();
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
    canvas.fonts = assets.fonts.clone();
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
    // --- v0.3 ---
    fn count_where(c: &Canvas, f: impl Fn([u8; 4]) -> bool) -> usize {
        c.pixmap.data().chunks_exact(4)
            .filter(|p| f([p[0], p[1], p[2], p[3]])).count()
    }

    #[test]
    fn pattern_fill_repeats_and_offsets() {
        let tile = pattern_checker(rgb(255, 0, 0), rgb(0, 0, 255), 20);
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, Fill::pattern(tile.clone(), 1.0, (0.0, 0.0)));
        assert!(px(&c, 10, 10)[0] > 200, "sel pertama merah {:?}", px(&c, 10, 10));
        assert!(px(&c, 30, 10)[2] > 200, "sel kedua biru");
        assert!(px(&c, 50, 10)[0] > 200, "tile berulang");
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, Fill::pattern(tile, 1.0, (20.0, 0.0)));
        assert!(px(&c, 10, 10)[2] > 200, "offset menggeser pattern");
        // tile prosedural lain tidak panik dan menghasilkan variasi
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0,
                    Fill::Pattern(PatternFill::new(
                        pattern_dots(rgb(255, 255, 255), rgb(0, 0, 0), 6.0, 40),
                        1.0, (0.0, 0.0)).rotated(15.0)));
        assert!(count_where(&c, |p| p[0] < 60) > 100, "titik tergambar");
        let _ = pattern_stripes(rgb(0, 0, 0), rgb(255, 255, 255), 10);
    }

    #[test]
    fn colored_drop_shadow_and_inner_glow() {
        let mut c = test_canvas();
        c.drop_shadow_circle(90.0, 100.0, 40.0, Fill::Solid(rgb(255, 255, 255)),
            ShadowStyle { dx: 30.0, dy: 0.0, blur: 4.0,
                          color: rgb(255, 0, 255), opacity: 0.9 });
        let s = px(&c, 145, 100);
        assert!(s[0] > 150 && s[1] < 140 && s[2] > 150,
                "bayangan magenta di kanan bentuk: {s:?}");
        assert_eq!(px(&c, 10, 10), [255, 255, 255, 255]);
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(20, 20, 30));
        c.inner_glow_rounded_rect(30.0, 30.0, 140.0, 140.0, 24.0,
                                  rgb(0, 220, 255), 1.0);
        assert!(px(&c, 34, 100)[2] > px(&c, 100, 100)[2] + 30,
                "tepi dalam lebih bercahaya dari tengah");
        c.highlight_ellipse(100.0, 70.0, 50.0, 18.0, -15.0, 0.8);
        assert!(px(&c, 100, 70)[0] > 120, "highlight glossy");
    }

    #[test]
    fn vignette_and_radial_light() {
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(160, 160, 160));
        c.vignette(0.9, rgb(0, 0, 0));
        assert!(px(&c, 4, 4)[0] < px(&c, 100, 100)[0] - 60,
                "sudut jauh lebih gelap: {:?} vs {:?}", px(&c, 4, 4), px(&c, 100, 100));
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(30, 30, 40));
        c.radial_light(100.0, 100.0, 90.0, rgb(255, 200, 120), 1.0);
        assert!(px(&c, 100, 100)[0] > 150, "pusat cahaya terang");
        assert!(px(&c, 6, 6)[0] < 80, "jauh dari cahaya tetap gelap");
    }

    #[test]
    fn blur_and_glow_spread_light() {
        let mut src = Pixmap::new(100, 100).unwrap();
        src.fill(rgba(0, 0, 0, 0));
        tile_rect(&mut src, 48.0, 48.0, 4.0, 4.0, rgb(255, 255, 255));
        let blurred = blur_pixmap(&src, 6.0);
        let at = |x: usize, y: usize| blurred.data()[(y * 100 + x) * 4 + 3];
        assert!(at(50, 50) > at(62, 50) && at(62, 50) > 0,
                "blur menyebar alpha: {} vs {}", at(50, 50), at(62, 50));
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(5, 5, 15));
        c.glow(rgb(0, 220, 255), 14.0, 2.0, |c| {
            c.circle(100.0, 100.0, 20.0, rgb(200, 250, 255));
        });
        assert!(px(&c, 138, 100)[2] > 60, "halo glow di luar bentuk: {:?}", px(&c, 138, 100));
        assert!(px(&c, 100, 100)[0] > 150, "bentuk inti tetap terang");
        // blur_region melembutkan kontras checker
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0,
                    Fill::pattern(pattern_checker(rgb(255, 0, 0), rgb(0, 0, 255), 10),
                                  1.0, (0.0, 0.0)));
        c.blur_region(0.0, 0.0, 200.0, 200.0, 6.0, 0.0);
        let p = px(&c, 100, 100);
        assert!(p[0] > 40 && p[0] < 220 && p[2] > 40,
                "frosted: warna tercampur {p:?}");
    }

    #[test]
    fn mesh_warp_identity_and_wave() {
        let mut img = Pixmap::new(100, 100).unwrap();
        img.fill(rgb(220, 40, 40));
        let mut c = test_canvas();
        c.mesh_warp_image(&img, 50.0, 50.0, 100.0, 100.0,
                          &MeshWarp::identity(4, 4), 1.0);
        assert!(px(&c, 100, 100)[0] > 180, "identity warp menempel");
        assert_eq!(px(&c, 20, 20), [255, 255, 255, 255]);
        let wave = MeshWarp::wave(8, 4, 0.18, 0.0);
        assert!((wave.point(8, 0).1 - 0.0).abs() > 0.05, "titik kontrol terdisplace");
        let mut c = test_canvas();
        c.mesh_warp_image(&img, 50.0, 60.0, 100.0, 80.0, &wave, 1.0);
        assert!(count_where(&c, |p| p[0] > 180 && p[1] < 90) > 4000,
                "gambar terwarp tetap tergambar luas");
    }

    #[test]
    fn particles_are_deterministic() {
        for kind in [ParticleKind::Confetti, ParticleKind::Sparkle, ParticleKind::Bubble] {
            let mut e = match kind {
                ParticleKind::Confetti => ParticleEmitter::confetti((100.0, 20.0)),
                ParticleKind::Sparkle => ParticleEmitter::sparkle((100.0, 100.0)),
                ParticleKind::Bubble => ParticleEmitter::bubble((100.0, 180.0)),
            };
            e.seed = 42;
            e.spread = (160.0, 60.0);
            let mut a = test_canvas();
            e.draw(&mut a, 1.25);
            let mut b = test_canvas();
            e.draw(&mut b, 1.25);
            assert_eq!(a.pixmap.data(), b.pixmap.data(), "{kind:?} deterministik");
            let mut d = test_canvas();
            e.draw(&mut d, 2.1);
            assert_ne!(a.pixmap.data(), d.pixmap.data(), "{kind:?} bergerak");
            assert!(count_where(&a, |p| p != [255, 255, 255, 255]) > 50,
                    "{kind:?} tergambar");
        }
    }

    #[test]
    fn camera_zoom_pan_and_move() {
        let mut c = test_canvas();
        c.with_camera(Camera::new(100.0, 100.0, 2.0), |c| {
            c.rect_fill(90.0, 90.0, 20.0, 20.0, rgb(255, 0, 0));
            c.text_center(100.0, 60.0, "ZOOM", 20.0, rgb(0, 0, 0));
        });
        assert!(px(&c, 100, 100)[0] > 200, "pusat kamera di tengah layar");
        assert!(px(&c, 85, 100)[0] > 200, "zoom 2x memperlebar bentuk");
        assert_eq!(px(&c, 60, 100), [255, 255, 255, 255], "di luar bentuk");
        assert!(count_where(&c, |p| p[0] < 60 && p[1] < 60) > 50,
                "teks ikut transform kamera");
        let cam = camera_move(Camera::identity(200.0, 200.0),
                              Camera::new(50.0, 50.0, 2.0),
                              1.0, 0.0, 2.0, easing::linear);
        assert!((cam.x - 75.0).abs() < 0.1 && cam.zoom > 1.3 && cam.zoom < 1.5,
                "kamera tengah jalan: {cam:?}");
    }

    #[test]
    fn text_outline_and_named_fonts() {
        let mut c = test_canvas();
        c.text_center_styled(100.0, 100.0, "I", 90.0, rgb(255, 255, 255),
                             7.0, rgb(0, 0, 0));
        assert!(count_where(&c, |p| p[0] < 60) > 200,
                "outline hitam mengelilingi huruf putih");
        assert!(load_font_file(Path::new("/tidak/ada/font.ttf")).is_err(),
                "font hilang = error jelas, bukan panic");
        assert!(fallback_font().is_some());
        let serif = load_font_file(
            Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")).unwrap();
        let mut c = test_canvas();
        c.add_font("serif", serif);
        let w_sans = c.text_width("WWWW", 40.0);
        let mut w_serif = 0.0;
        assert!(c.with_font("serif", |c| w_serif = c.text_width("WWWW", 40.0)));
        assert!((w_sans - w_serif).abs() > 1.0, "font bernama benar-benar berganti");
        assert!(!c.with_font("tidak-ada", |_| {}), "fallback dilaporkan false");
    }

    #[test]
    fn karaoke_caption_active_word_and_safe_zone() {
        let words = caption_words("satu dua tiga empat", 0.0, 0.5);
        assert_eq!(words.len(), 4);
        assert!((words[1].start - 0.5).abs() < 1e-6);
        let mut c = test_canvas();
        let style = CaptionStyle { size: 28.0, ..Default::default() };
        let active = c.karaoke_caption(&words, 0.6, 100.0, 100.0, &style);
        assert_eq!(active, Some(1), "kata kedua aktif di 0.6 dtk");
        assert!(count_where(&c, |p| p[0] > 220 && p[1] > 180 && p[2] < 110) > 200,
                "chip kuning kata aktif tergambar");
        // cy di luar zona aman dijepit masuk
        let mut c = test_canvas();
        c.karaoke_caption(&words, 0.1, 100.0, 199.0, &style);
        let bottom_yellow = (190..200).any(|y| (0..200).any(|x| {
            let p = px(&c, x, y); p[0] > 220 && p[1] > 180 && p[2] < 110
        }));
        assert!(!bottom_yellow, "caption tidak menempel tepi bawah");
    }

    #[test]
    fn transitions_fade_wipe_slide_hardcut() {
        let red = |c: &mut Canvas| c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(255, 0, 0));
        let blue = |c: &mut Canvas| c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(0, 0, 255));
        let mut c = test_canvas();
        render_transition(&mut c, 0.5, Transition::Fade, red, blue);
        let p = px(&c, 100, 100);
        assert!(p[0] > 90 && p[0] < 170 && p[2] > 90 && p[2] < 170,
                "fade tengah = campuran {p:?}");
        let mut c = test_canvas();
        render_transition(&mut c, 0.5, Transition::WipeDiagonal, red, blue);
        assert!(px(&c, 12, 12)[2] > 200, "wipe: kiri-atas adegan baru");
        assert!(px(&c, 190, 190)[0] > 200, "wipe: kanan-bawah adegan lama");
        let mut c = test_canvas();
        render_transition(&mut c, 0.5, Transition::SlideLeft, red, blue);
        assert!(px(&c, 160, 100)[2] > 200 && px(&c, 40, 100)[0] > 200,
                "slide: baru masuk dari kanan");
        let mut c = test_canvas();
        render_transition(&mut c, 0.4, Transition::HardCut, red, blue);
        assert!(px(&c, 100, 100)[0] > 200, "hard cut sebelum titik potong");
        let mut c = test_canvas();
        render_transition(&mut c, 0.6, Transition::HardCut, red, blue);
        assert!(px(&c, 100, 100)[2] > 200, "hard cut sesudah titik potong");
        let seq = Sequence::new(10, 100);
        assert_eq!(seq.fade_alpha(5, 10), 0.0);
        assert!(seq.fade_alpha(15, 10) > 0.4 && seq.fade_alpha(60, 10) == 1.0);
    }

    #[test]
    fn audio_reactive_drives_scale_and_bars() {
        let wave = vec![0.0, 0.5, 1.0, 0.5, 0.0];
        assert!((audio_level_at(&wave, 2.0, 4.0) - 1.0).abs() < 0.01);
        assert!((audio_level_at(&wave, 1.0, 4.0) - 0.5).abs() < 0.01);
        let loud = AudioReactive::new(1.0, vec![0.2, 0.9]);
        let quiet = AudioReactive::new(0.0, vec![]);
        assert!(loud.scale(100.0, 0.5) > quiet.scale(100.0, 0.5));
        assert!(loud.opacity(0.4, 0.6) > quiet.opacity(0.4, 0.6));
        assert!((loud.bar(1) - 0.9).abs() < 1e-6);
        assert_eq!(smooth_levels(&wave, 3).len(), wave.len());
    }

    // --- v0.3.5 ---
    #[test]
    fn shadow_and_glow_follow_camera_zoom() {
        // Tanpa kamera: shadow dx=20 dari lingkaran putih di (90,100).
        // Dengan kamera zoom 2x berpusat di (100,100), bentuk yang sama
        // di dunia (90,100) tampil di layar (80,100) radius 80, dan
        // shadow dx dunia 20 harus jadi offset layar 40 (bukan 20):
        // tepi kanan shadow mencapai ~80+80+40=200, jadi piksel (185,100)
        // kena magenta; bila offset ruang layar, tepi hanya ~180 dan
        // blur kecil tidak sampai 185 dengan kuat.
        let mut c = test_canvas();
        c.with_camera(Camera::new(100.0, 100.0, 2.0), |c| {
            c.drop_shadow_circle(90.0, 100.0, 40.0, Fill::Solid(rgb(255, 255, 255)),
                ShadowStyle { dx: 20.0, dy: 0.0, blur: 3.0,
                              color: rgb(255, 0, 255), opacity: 0.95 });
        });
        let s = px(&c, 188, 100);
        assert!(s[0] > 130 && s[1] < 170 && s[2] > 130,
                "shadow ikut zoom kamera: {s:?}");
        // blur_layer radius dunia ikut zoom: bentuk kecil di-zoom 2x,
        // blur radius 10 dunia = 20 layar, alpha menyebar jauh.
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(0, 0, 0));
        c.with_camera(Camera::new(100.0, 100.0, 2.0), |c| {
            c.blur_layer(10.0, |c| c.circle(100.0, 100.0, 6.0, rgb(255, 255, 255)));
        });
        let zoomed = px(&c, 140, 100)[0];
        let mut c1 = test_canvas();
        c1.rect_fill(0.0, 0.0, 200.0, 200.0, rgb(0, 0, 0));
        c1.blur_layer(10.0, |c| c.circle(100.0, 100.0, 6.0, rgb(255, 255, 255)));
        assert!(zoomed > px(&c1, 140, 100)[0] + 4,
                "blur ikut zoom: zoom {zoomed} vs polos {:?}", px(&c1, 140, 100));
    }

    #[test]
    fn gaussian_blur_quality_and_kovesi() {
        // Kovesi: variansi total 3 kotak = sigma^2
        for sigma in [2.0f32, 6.0, 12.0, 25.0] {
            let sizes = kovesi_box_sizes(sigma);
            let var: f32 = sizes.iter()
                .map(|&w| ((w * w - 1) as f32) / 12.0).sum();
            assert!((var.sqrt() - sigma).abs() < sigma * 0.06 + 0.15,
                    "sigma {sigma}: kotak {sizes:?} var {var}");
        }
        // blur_pixmap (gaussian) lebih dekat ke referensi gaussian
        // sigma sama daripada box3 lama pada pola tepi tajam.
        let mut src = Pixmap::new(120, 120).unwrap();
        src.fill(rgb(0, 0, 0));
        tile_rect(&mut src, 60.0, 0.0, 60.0, 120.0, rgb(255, 255, 255));
        tile_rect(&mut src, 20.0, 50.0, 25.0, 25.0, rgb(255, 80, 0));
        let reference = blur_pixmap_gaussian(&src, 6.0);
        let mse = |a: &Pixmap| -> f64 {
            a.data().iter().zip(reference.data())
                .map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>()
                / a.data().len() as f64
        };
        let new_mse = mse(&blur_pixmap(&src, 6.0));
        let old_mse = mse(&blur_pixmap_box3(&src, 6.0));
        assert!(new_mse < old_mse * 0.25,
                "gaussian jauh lebih akurat: baru {new_mse:.2} lama {old_mse:.2}");
        // energi total terjaga (tidak ada banding truncasi)
        let sum = |a: &Pixmap| a.data().iter().map(|&v| v as u64).sum::<u64>();
        let (s0, s1) = (sum(&src), sum(&blur_pixmap(&src, 8.0)));
        assert!((s0 as f64 - s1 as f64).abs() / s0 as f64 <= 0.02,
                "energi blur terjaga {s0} -> {s1}");
    }

    #[test]
    fn srt_and_word_timing_json_import() {
        let srt = "1\n00:00:00,500 --> 00:00:02,500\nHalo <b>dunia</b> vox\nengine kita\n\n\
                   2\n00:00:03,000 --> 00:00:04,000\nBaris kedua.\n";
        let cues = parse_srt(srt).unwrap();
        assert_eq!(cues.len(), 2);
        assert!((cues[0].start - 0.5).abs() < 1e-6);
        assert_eq!(cues[0].text, "Halo dunia vox engine kita");
        assert_eq!(cues[0].words.len(), 5);
        assert!((cues[0].words[4].end - 2.5).abs() < 1e-6);
        assert!(caption_cue_at(&cues, 1.0).is_some());
        assert!(caption_cue_at(&cues, 2.8).is_none(), "jeda antar-cue");
        assert!(parse_srt("bukan srt").is_err());

        let json = r#"{"words":[
            {"text":"Halo","start":0.5,"end":0.9},
            {"word":"dunia","start_ms":950,"end_ms":1400},
            {"text":"vox.","start_time":1.45,"end_time":1.9},
            {"text":"Lanjut","start":3.0,"end":3.4}]}"#;
        let words = parse_word_timing_json(json).unwrap();
        assert_eq!(words.len(), 4);
        assert!((words[1].start - 0.95).abs() < 1e-4, "start_ms dikonversi");
        let cues = caption_cues_from_words(&words, 0.6);
        assert_eq!(cues.len(), 2, "titik + jeda memutus cue");
        assert_eq!(cues[0].words.len(), 3);
        // segments bersarang juga terbaca
        let nested = r#"{"segments":[{"words":[
            {"text":"satu","start":0.0,"end":0.4}]}]}"#;
        assert_eq!(parse_word_timing_json(nested).unwrap().len(), 1);
        assert!(parse_word_timing_json("{}").is_err());
        // caption_at menggambar hanya saat cue aktif
        let mut c = test_canvas();
        let style = CaptionStyle { size: 26.0, ..Default::default() };
        let cues = parse_srt(srt).unwrap();
        assert!(c.caption_at(&cues, 1.0, 100.0, 100.0, &style).is_some());
        assert!(c.caption_at(&cues, 2.8, 100.0, 100.0, &style).is_none());
    }

    #[test]
    fn pattern_tile_from_file() {
        let dir = std::env::temp_dir().join("vox-v035-pattern-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tile.png");
        let mut img = image::RgbaImage::new(20, 20);
        for (x, y, px_) in img.enumerate_pixels_mut() {
            *px_ = if (x < 10) == (y < 10) {
                image::Rgba([255, 0, 0, 255])
            } else {
                image::Rgba([0, 0, 255, 255])
            };
        }
        img.save(&path).unwrap();
        let tile = load_pattern_tile(&path).unwrap();
        assert_eq!((tile.width(), tile.height()), (20, 20));
        let mut c = test_canvas();
        c.rect_fill(0.0, 0.0, 200.0, 200.0, Fill::pattern(tile, 1.0, (0.0, 0.0)));
        assert!(px(&c, 5, 5)[0] > 200, "tile file merah");
        assert!(px(&c, 15, 5)[2] > 200, "tile file biru");
        assert!(px(&c, 25, 5)[0] > 200, "tile file berulang");
        assert!(Fill::pattern_file(&path, 1.0, (0.0, 0.0)).is_ok());
        assert!(load_pattern_tile(Path::new("/tidak/ada/tile.png")).is_err());
    }

    #[test]
    fn export_presets_and_safe_zone() {
        assert_eq!(ExportPreset::Shorts.size(), (1080, 1920));
        assert_eq!(ExportPreset::Landscape16x9.size(), (1920, 1080));
        assert_eq!(ExportPreset::Square1x1.size(), (1080, 1080));
        let cfg = ExportPreset::Shorts.config(30, 900);
        assert_eq!((cfg.width, cfg.height, cfg.fps), (1080, 1920, 30));
        let (x, y, w, h) = ExportPreset::Shorts.safe_zone();
        assert!(x > 0.0 && y > 150.0 && x + w < 1080.0 && y + h < 1920.0 - 250.0,
                "zona aman Shorts menjauhi UI: {:?}", (x, y, w, h));
    }

}

// ---------- Pipeline segmen + preview + audit (v0.5) ----------
//
// Pelajaran pipeline dari vibe-edit (MIT, Payton Bilodeau — metode
// cache segmen closed-GOP + preview range diadaptasi, bukan kode disalin):
// episode dipecah per shot, tiap shot di-encode sekali ke segmen cache
// ber-hash parameter, revisi satu shot hanya me-render segmen itu lalu
// join `-c:v copy`. Render pertama sama mahalnya; iterasi berikutnya
// runtuh biayanya — persis pola perbaikan episode kita.

/// Satu segmen (shot) episode. `cache_key` harus memuat semua yang
/// memengaruhi piksel shot ini: parameter scene/kamera/cast/FX/subtitle
/// + versi subsistem yang relevan. Berubah = segmen dirender ulang.
#[derive(Clone, Debug)]
pub struct SegmentSpec {
    pub id: String,
    pub start_frame: u32,
    pub frames: u32,
    pub cache_key: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SegmentStats {
    pub rendered: usize,
    pub reused: usize,
    pub frames_rendered: u32,
    pub frames_total: u32,
}

fn fnv1a128(data: &[u8]) -> String {
    // Dua FNV-1a 64 beda offset basis: cukup untuk nama cache lokal.
    let mut out = String::new();
    for seed in [0xcbf29ce484222325u64, 0x84222325cbf29ce4u64] {
        let mut h = seed;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        out.push_str(&format!("{h:016x}"));
    }
    out
}

fn segment_cache_path(cache_dir: &Path, cfg: VideoConfig, crf: u32, seg: &SegmentSpec) -> PathBuf {
    let key = format!(
        "vox{}|{}x{}@{}|crf{}|{}|{}|{}",
        env!("CARGO_PKG_VERSION"),
        cfg.width, cfg.height, cfg.fps, crf, seg.start_frame, seg.frames, seg.cache_key
    );
    cache_dir.join(format!("seg-{}-{}.mp4", seg.id, fnv1a128(key.as_bytes())))
}

fn probe_frame_count(path: &Path) -> Option<u32> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-count_packets", "-select_streams", "v:0",
               "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Render episode per segmen dengan cache antar-revisi, lalu join copy +
/// mux audio. Segmen cache yang jumlah frame-nya terverifikasi ffprobe
/// dipakai ulang; join gagal -> panic dengan pesan jelas (fallback:
/// `render_video` monolitik lama tetap tersedia).
pub fn render_video_segments(
    cfg: VideoConfig,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    opts: &RenderOpts,
    segments: &[SegmentSpec],
    cache_dir: &Path,
) -> (std::time::Duration, SegmentStats) {
    let start = std::time::Instant::now();
    std::fs::create_dir_all(cache_dir).expect("buat cache dir segmen");
    let mut stats = SegmentStats::default();
    let mut seg_paths: Vec<PathBuf> = Vec::with_capacity(segments.len());

    for seg in segments {
        stats.frames_total += seg.frames;
        let path = segment_cache_path(cache_dir, cfg, opts.crf, seg);
        let hit = path.exists()
            && probe_frame_count(&path).map(|n| n == seg.frames).unwrap_or(false);
        if hit {
            stats.reused += 1;
            seg_paths.push(path);
            continue;
        }
        // Render segmen ini saja: frame paralel, encode closed-GOP
        // (keyframe hanya frame pertama) agar join copy bersih.
        let seg_cfg = VideoConfig { duration_in_frames: seg.frames, ..cfg };
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-s", &format!("{}x{}", cfg.width, cfg.height)])
            .args(["-r", &cfg.fps.to_string(), "-i", "-"])
            .args(["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-crf", &opts.crf.to_string(), "-preset", "veryfast",
                   "-g", &seg.frames.max(1).to_string(),
                   "-keyint_min", &seg.frames.max(1).to_string(),
                   "-sc_threshold", "0", "-flags", "+cgop"])
            .arg(&path)
            .stdin(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd.spawn().expect("jalankan ffmpeg segmen");
        let mut stdin = child.stdin.take().unwrap();
        stream_frames_offset(seg_cfg, seg.start_frame, assets, bg, comp, opts.threads, &mut stdin);
        drop(stdin);
        assert!(child.wait().expect("tunggu ffmpeg segmen").success(),
                "ffmpeg segmen {} gagal", seg.id);
        stats.rendered += 1;
        stats.frames_rendered += seg.frames;
        seg_paths.push(path);
    }

    // Join concat demuxer -c:v copy + audio concat seperti render_video.
    let list_path = cache_dir.join("concat-list.txt");
    let mut list = String::new();
    for p in &seg_paths {
        list.push_str(&format!("file '{}'\n", p.canonicalize().unwrap_or(p.clone()).display()));
    }
    std::fs::write(&list_path, list).expect("tulis concat list");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path);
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
            "-t", &format!("{:.3}", stats.frames_total as f32 / cfg.fps as f32),
        ]);
    }
    cmd.args(["-c:v", "copy"]);
    if !opts.audio_files.is_empty() {
        cmd.args(["-c:a", "aac"]);
    }
    cmd.arg(&opts.out).stderr(Stdio::inherit());
    let status = cmd.status().expect("jalankan ffmpeg join");
    assert!(status.success(), "ffmpeg join segmen gagal: {status}");
    (start.elapsed(), stats)
}

fn stream_frames_offset(
    cfg: VideoConfig,
    offset: u32,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    threads: usize,
    stdin: &mut impl Write,
) {
    let total = cfg.duration_in_frames;
    let chunk = 30u32;
    let mut frame = 0;
    while frame < total {
        let batch_end = (frame + chunk * threads.max(1) as u32).min(total);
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
                            // FrameCtx memakai nomor frame episode asli agar
                            // animasi/timing shot tidak bergeser.
                            let ctx = FrameCtx { frame: offset + f, config: cfg };
                            let mut canvas = Canvas::new(cfg.width, cfg.height, bg, assets.font.clone());
                            canvas.fonts = assets.fonts.clone();
                            comp(&ctx, assets, &mut canvas);
                            for px in canvas.pixmap.data().chunks_exact(4) {
                                buf.extend_from_slice(&px[0..3]);
                            }
                        }
                        buf
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for buf in buffers {
            stdin.write_all(&buf).expect("tulis frame segmen ke ffmpeg");
        }
        frame = batch_end;
    }
}

/// Preview murah: render rentang frame pada skala `scale` (0,5 = 540×960
/// dari 1080×1920) dengan encoder draft. Komposisi menerima cfg berskala,
/// jadi layout/font mengikuti faktor skala seperti pola px vibe-edit.
pub fn render_preview_range(
    cfg: VideoConfig,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    start_frame: u32,
    frames: u32,
    scale: f32,
    out: &Path,
) -> std::time::Duration {
    let start = std::time::Instant::now();
    let w = ((cfg.width as f32 * scale).round() as u32).max(2) & !1;
    let h = ((cfg.height as f32 * scale).round() as u32).max(2) & !1;
    let pcfg = VideoConfig { width: w, height: h, duration_in_frames: frames, ..cfg };
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{w}x{h}")])
        .args(["-r", &cfg.fps.to_string(), "-i", "-"])
        .args(["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "26", "-preset", "ultrafast"])
        .arg(out)
        .stdin(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd.spawn().expect("jalankan ffmpeg preview");
    let mut stdin = child.stdin.take().unwrap();
    stream_frames_offset(pcfg, start_frame, assets, bg, comp, 4, &mut stdin);
    drop(stdin);
    assert!(child.wait().expect("tunggu ffmpeg preview").success());
    start.elapsed()
}

/// Benchmark biaya frame sampel sebelum render penuh (pelajaran Rumah
/// Kentang diformalkan): ms/frame rata-rata frame sampel yang diberikan.
pub fn bench_frame_cost(
    cfg: VideoConfig,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    sample_frames: &[u32],
) -> f32 {
    if sample_frames.is_empty() {
        return 0.0;
    }
    // Pemanasan satu frame.
    std::hint::black_box(render_frame_rgb(cfg, sample_frames[0], assets, bg, comp));
    let start = std::time::Instant::now();
    for &f in sample_frames {
        std::hint::black_box(render_frame_rgb(cfg, f, assets, bg, comp));
    }
    start.elapsed().as_secs_f32() * 1000.0 / sample_frames.len() as f32
}

/// Contact sheet audit: still frame-frame terpilih (tengah shot + transisi)
/// dalam satu grid PNG untuk gerbang QA visual sekali lihat.
pub fn render_contact_sheet(
    cfg: VideoConfig,
    assets: &Assets,
    bg: Color,
    comp: &Composition,
    frames: &[u32],
    cols: u32,
    thumb_w: u32,
    out: &Path,
) {
    let cols = cols.max(1);
    let thumb_h = (thumb_w as f32 * cfg.height as f32 / cfg.width as f32).round() as u32;
    let rows = (frames.len() as u32).div_ceil(cols).max(1);
    let mut sheet = Pixmap::new(cols * thumb_w, rows * thumb_h).expect("pixmap contact sheet");
    sheet.fill(rgb(24, 24, 28));
    let tcfg = VideoConfig { width: thumb_w, height: thumb_h, ..cfg };
    for (i, &f) in frames.iter().enumerate() {
        let ctx = FrameCtx { frame: f, config: tcfg };
        let mut canvas = Canvas::new(thumb_w, thumb_h, bg, assets.font.clone());
        canvas.fonts = assets.fonts.clone();
        comp(&ctx, assets, &mut canvas);
        let x = (i as u32 % cols) * thumb_w;
        let y = (i as u32 / cols) * thumb_h;
        sheet.draw_pixmap(
            x as i32, y as i32, canvas.pixmap.as_ref(),
            &PixmapPaint::default(), Transform::identity(), None,
        );
    }
    sheet.save_png(out).expect("simpan contact sheet");
}
