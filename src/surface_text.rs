//! Teks yang benar-benar menempel ke model 3D (v0.9).
//!
//! Selama ini teks episode digambar sebagai overlay 2D di atas frame
//! (subtitle, papan nama tempelan layar): tidak ikut perspektif, tidak
//! teroklusi objek di depannya, tidak kena cahaya/bayangan/fog, dan
//! melayang saat kamera bergerak. Modul ini menutup celah itu dengan
//! jalur decal permukaan sejati:
//!
//! 1. Teks dirender sekali ke tekstur ber-mip ([`TextureImage`])
//!    memakai font engine yang sama (`ab_glyph`), dengan warna,
//!    outline, bold semu, alignment, padding, dan latar transparan
//!    atau solid.
//! 2. Tekstur ditempel ke mesh permukaan ber-UV dan normal benar:
//!    bidang datar berorientasi bebas ([`SurfaceText::flat`]),
//!    patch silinder ([`SurfaceText::cylinder_patch`], dinding
//!    lengkung/gelas/tiang), dan patch bola
//!    ([`SurfaceText::sphere_patch`]). Mesh disubdivisi agar
//!    interpolasi UV raster CPU (linear per span) tetap
//!    perspective-correct secara visual pada sudut miring; GPU
//!    menginterpolasi per piksel secara eksak.
//! 3. Hasilnya objek scene biasa ([`SurfaceText::styled`]): ikut
//!    depth/oklusi, cahaya, shadow-map, fog, dan pass clay/wire di
//!    renderer CPU maupun GPU. Alpha tekstur dihormati kedua
//!    renderer (latar transparan = decal, bukan kotak), dan decal
//!    ber-alpha tidak melempar bayangan kotak penuh.
//! 4. [`bake_text_into_texture`] membakar teks ke tekstur UV mesh
//!    yang sudah ada (mis. colormap Kenney/OBJ) pada rect UV pilihan,
//!    untuk permukaan yang UV-nya sudah jadi.
//!
//! Konvensi UV sama dengan renderer: u kiri→kanan, v bawah=0
//! (gaya OBJ); teks terbaca benar (tidak mirror) dilihat dari luar
//! permukaan. Mip chain dipilih dari turunan UV per span (CPU) /
//! derivatif per piksel (GPU, trilinear). Anisotropy sejati belum
//! ada: pada sudut sangat miring teks melunak oleh mip isotropik —
//! naikkan `resolution` untuk kompensasi.

use crate::scene3d::{Material3D, Mesh3D, Object3D, StyledObject3D, TextureImage, Transform3D, Vec3};
use ab_glyph::{Font, FontArc, Glyph, PxScale, ScaleFont};
use tiny_skia::{Color, Pixmap};

/// Perataan baris teks di dalam tekstur permukaan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextAlign3D {
    Left,
    #[default]
    Center,
    Right,
}

/// Gaya teks permukaan. `Default`: putih di atas transparan,
/// rata tengah, padding 6% lebar tekstur, 256 px per satuan dunia.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceTextStyle {
    pub color: Color,
    /// `None` = latar transparan (decal); `Some` = papan solid.
    pub background: Option<Color>,
    /// (warna, ketebalan relatif terhadap ukuran font 0..0.25).
    pub outline: Option<(Color, f32)>,
    /// Bold semu: glyph digambar berulang dengan offset subpiksel.
    pub bold: bool,
    pub align: TextAlign3D,
    /// Padding tepi sebagai fraksi dimensi tekstur terkecil.
    pub padding: f32,
    /// Jarak antar baris relatif terhadap ukuran font.
    pub line_spacing: f32,
    /// Resolusi tekstur: piksel per satuan dunia permukaan.
    pub resolution: f32,
}

impl Default for SurfaceTextStyle {
    fn default() -> Self {
        Self {
            color: crate::rgb(255, 255, 255),
            background: None,
            outline: None,
            bold: false,
            align: TextAlign3D::Center,
            padding: 0.06,
            line_spacing: 1.15,
            resolution: 256.0,
        }
    }
}

impl SurfaceTextStyle {
    pub fn new(color: Color) -> Self {
        Self { color, ..Default::default() }
    }
    pub fn with_background(mut self, bg: Color) -> Self {
        self.background = Some(bg);
        self
    }
    pub fn with_outline(mut self, color: Color, thickness: f32) -> Self {
        self.outline = Some((color, thickness.clamp(0.0, 0.25)));
        self
    }
    pub fn bold(mut self) -> Self {
        self.bold = true;
        self
    }
    pub fn align(mut self, align: TextAlign3D) -> Self {
        self.align = align;
        self
    }
    pub fn resolution(mut self, px_per_unit: f32) -> Self {
        self.resolution = px_per_unit.clamp(16.0, 2048.0);
        self
    }
}

fn text_width(font: &FontArc, text: &str, size: f32) -> f32 {
    let scaled = font.as_scaled(PxScale::from(size));
    text.chars().map(|c| scaled.h_advance(font.glyph_id(c))).sum()
}

/// Composite satu glyph coverage ke pixmap premultiplied.
#[allow(clippy::too_many_arguments)]
fn draw_glyph(
    pm: &mut Pixmap,
    font: &FontArc,
    ch: char,
    pen_x: f32,
    baseline: f32,
    size: f32,
    color: Color,
) {
    let scale = PxScale::from(size);
    let glyph: Glyph = font
        .glyph_id(ch)
        .with_scale_and_position(scale, ab_glyph::point(pen_x, baseline));
    let Some(outlined) = font.outline_glyph(glyph) else { return };
    let bounds = outlined.px_bounds();
    let (pw, ph) = (pm.width() as i32, pm.height() as i32);
    let (cr, cg, cb, ca) = (
        color.red() * 255.0,
        color.green() * 255.0,
        color.blue() * 255.0,
        color.alpha(),
    );
    let data = pm.data_mut();
    outlined.draw(|gx, gy, coverage| {
        let px = bounds.min.x as i32 + gx as i32;
        let py = bounds.min.y as i32 + gy as i32;
        if px < 0 || py < 0 || px >= pw || py >= ph {
            return;
        }
        let idx = ((py * pw + px) * 4) as usize;
        let a = coverage * ca;
        data[idx] = (cr * a + data[idx] as f32 * (1.0 - a)).round() as u8;
        data[idx + 1] = (cg * a + data[idx + 1] as f32 * (1.0 - a)).round() as u8;
        data[idx + 2] = (cb * a + data[idx + 2] as f32 * (1.0 - a)).round() as u8;
        data[idx + 3] = (255.0 * a + data[idx + 3] as f32 * (1.0 - a)).round() as u8;
    });
}

fn draw_line(
    pm: &mut Pixmap,
    font: &FontArc,
    line: &str,
    x: f32,
    baseline: f32,
    size: f32,
    style: &SurfaceTextStyle,
) {
    let scaled = font.as_scaled(PxScale::from(size));
    // Outline dulu: glyph digeser melingkar (dilasi aproksimasi).
    if let Some((ocolor, thick)) = style.outline {
        let r = (thick * size).max(0.75);
        let steps = 12;
        for s in 0..steps {
            let a = s as f32 / steps as f32 * std::f32::consts::TAU;
            let (ox, oy) = (a.cos() * r, a.sin() * r);
            let mut pen = x + ox;
            for ch in line.chars() {
                draw_glyph(pm, font, ch, pen, baseline + oy, size, ocolor);
                pen += scaled.h_advance(font.glyph_id(ch));
            }
        }
    }
    let offsets: &[(f32, f32)] = if style.bold {
        &[(0.0, 0.0), (size * 0.03, 0.0), (0.0, size * 0.02), (size * 0.03, size * 0.02)]
    } else {
        &[(0.0, 0.0)]
    };
    for &(ox, oy) in offsets {
        let mut pen = x + ox;
        for ch in line.chars() {
            draw_glyph(pm, font, ch, pen, baseline + oy, size, style.color);
            pen += scaled.h_advance(font.glyph_id(ch));
        }
    }
}

/// Render teks multi-baris (`\n`) ke pixmap `px_w × px_h`
/// premultiplied. Ukuran font dipilih terbesar yang muat di dalam
/// padding; teks tidak pernah terpotong tepi.
pub fn render_text_pixmap(
    font: &FontArc,
    text: &str,
    style: &SurfaceTextStyle,
    px_w: u32,
    px_h: u32,
) -> Pixmap {
    let (px_w, px_h) = (px_w.clamp(8, 4096), px_h.clamp(8, 4096));
    let mut pm = Pixmap::new(px_w, px_h).expect("pixmap teks permukaan");
    if let Some(bg) = style.background {
        pm.fill(bg);
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let pad = style.padding.clamp(0.0, 0.45) * px_w.min(px_h) as f32;
    let avail_w = (px_w as f32 - pad * 2.0).max(8.0);
    let avail_h = (px_h as f32 - pad * 2.0).max(8.0);
    let outline_extra = style.outline.map(|(_, t)| t * 2.0).unwrap_or(0.0);
    // Ukuran font: muat lebar baris terpanjang dan tinggi semua baris.
    let unit_w = lines
        .iter()
        .map(|l| text_width(font, l, 100.0) / 100.0)
        .fold(0.0f32, f32::max)
        .max(0.01);
    let size_by_w = avail_w / (unit_w + outline_extra);
    let n = lines.len() as f32;
    let size_by_h = avail_h / (n * style.line_spacing.max(0.8) + outline_extra);
    let size = size_by_w.min(size_by_h).max(6.0);
    let line_h = size * style.line_spacing.max(0.8);
    let total_h = line_h * n;
    let scaled = font.as_scaled(PxScale::from(size));
    let (ascent, descent) = (scaled.ascent(), scaled.descent());
    for (i, line) in lines.iter().enumerate() {
        let w = text_width(font, line, size);
        let x = match style.align {
            TextAlign3D::Left => pad,
            TextAlign3D::Center => (px_w as f32 - w) / 2.0,
            TextAlign3D::Right => px_w as f32 - pad - w,
        };
        let cy = (px_h as f32 - total_h) / 2.0 + line_h * (i as f32 + 0.5);
        let baseline = cy + (ascent + descent) / 2.0;
        draw_line(&mut pm, font, line, x, baseline, size, style);
    }
    pm
}

/// Aspek alami teks (lebar/tinggi) pada ukuran font satuan, untuk
/// menentukan tinggi permukaan dari lebar yang diminta.
fn text_aspect(font: &FontArc, text: &str, style: &SurfaceTextStyle) -> f32 {
    let lines: Vec<&str> = text.split('\n').collect();
    let w = lines
        .iter()
        .map(|l| text_width(font, l, 100.0) / 100.0)
        .fold(0.0f32, f32::max)
        .max(0.01);
    let h = lines.len() as f32 * style.line_spacing.max(0.8);
    let pad = style.padding.clamp(0.0, 0.45);
    (w + pad * 2.0 * h) / (h + pad * 2.0 * h)
}

fn texture_for(
    font: &FontArc,
    text: &str,
    style: &SurfaceTextStyle,
    world_w: f32,
    world_h: f32,
) -> TextureImage {
    let res = style.resolution.clamp(16.0, 2048.0);
    let px_w = (world_w * res).round().clamp(64.0, 2048.0) as u32;
    let px_h = (world_h * res).round().clamp(32.0, 2048.0) as u32;
    TextureImage::new(render_text_pixmap(font, text, style, px_w, px_h))
}

/// Grid permukaan generik: `pos(u,v)` dengan u,v 0..1 (v=1 atas),
/// normal analitik per vertex, winding CCW dari luar.
fn grid_mesh(
    cols: usize,
    rows: usize,
    mut pos: impl FnMut(f32, f32) -> (Vec3, Vec3),
) -> Mesh3D {
    let mut positions = Vec::with_capacity((cols + 1) * (rows + 1));
    let mut normals = Vec::with_capacity((cols + 1) * (rows + 1));
    let mut uvs = Vec::with_capacity((cols + 1) * (rows + 1));
    for j in 0..=rows {
        let v = j as f32 / rows as f32;
        for i in 0..=cols {
            let u = i as f32 / cols as f32;
            let (p, n) = pos(u, v);
            positions.push(p);
            normals.push(n.normalize());
            uvs.push([u, v]);
        }
    }
    let mut indices = Vec::with_capacity(cols * rows * 2);
    let stride = (cols + 1) as u32;
    for j in 0..rows {
        for i in 0..cols {
            let a = j as u32 * stride + i as u32;
            let (b, c, d) = (a + 1, a + stride + 1, a + stride);
            // v naik ke atas: (a,b,c),(a,c,d) CCW dari luar bila
            // u ke kanan dan permukaan menghadap penonton.
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }
    let face_colors = vec![crate::rgb(255, 255, 255); indices.len()];
    Mesh3D { positions, indices, face_colors, uvs, normals, vertex_ao: Vec::new(), face_materials: Vec::new() }
}

/// Teks permukaan siap tempel: mesh ber-UV + tekstur ber-mip.
/// Pasang dengan [`SurfaceText::styled`] pada transform pilihan;
/// permukaan lokal berpusat di origin menghadap +Z (patch silinder/
/// bola berpusat pada sumbu/bola di origin, teks menghadap +Z).
pub struct SurfaceText {
    mesh: Mesh3D,
    texture: TextureImage,
    /// Ukuran dunia permukaan (lebar busur × tinggi).
    pub width: f32,
    pub height: f32,
}

impl SurfaceText {
    /// Bidang datar lebar `width`, tinggi mengikuti aspek teks.
    /// Papan nama/dinding: orientasikan bebas lewat transform.
    pub fn flat(font: &FontArc, text: &str, width: f32, style: SurfaceTextStyle) -> Self {
        let height = width / text_aspect(font, text, &style);
        Self::flat_sized(font, text, width, height, style)
    }

    /// Bidang datar ukuran eksplisit `width × height`.
    pub fn flat_sized(
        font: &FontArc,
        text: &str,
        width: f32,
        height: f32,
        style: SurfaceTextStyle,
    ) -> Self {
        let mesh = grid_mesh(24, 6, |u, v| {
            (
                Vec3::new((u - 0.5) * width, (v - 0.5) * height, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            )
        });
        let texture = texture_for(font, text, &style, width, height);
        Self { mesh, texture, width, height }
    }

    /// Patch silinder sumbu Y radius `radius`, tinggi `height`,
    /// membentang `arc_deg` derajat berpusat menghadap +Z. Teks
    /// mengikuti lengkung dinding/gelas/tiang; lebar busur =
    /// radius × arc. Offset `lift` mengangkat permukaan dari
    /// silinder induk agar tidak z-fight (mis. 0.01).
    pub fn cylinder_patch(
        font: &FontArc,
        text: &str,
        radius: f32,
        height: f32,
        arc_deg: f32,
        lift: f32,
        style: SurfaceTextStyle,
    ) -> Self {
        let arc = arc_deg.clamp(1.0, 350.0).to_radians();
        let r = radius + lift.max(0.0);
        let cols = ((arc_deg / 3.0).ceil() as usize).clamp(8, 128);
        let mesh = grid_mesh(cols, 6, |u, v| {
            let a = (u - 0.5) * arc;
            let n = Vec3::new(a.sin(), 0.0, a.cos());
            (Vec3::new(n.x * r, (v - 0.5) * height, n.z * r), n)
        });
        let width = r * arc;
        let texture = texture_for(font, text, &style, width, height);
        Self { mesh, texture, width, height }
    }

    /// Patch bola radius `radius` membentang `width_deg ×
    /// height_deg`, berpusat pada ekuator menghadap +Z (geser lewat
    /// transform untuk titik lain). Untuk bola/globe/helm.
    pub fn sphere_patch(
        font: &FontArc,
        text: &str,
        radius: f32,
        width_deg: f32,
        height_deg: f32,
        lift: f32,
        style: SurfaceTextStyle,
    ) -> Self {
        let w_rad = width_deg.clamp(1.0, 300.0).to_radians();
        let h_rad = height_deg.clamp(1.0, 170.0).to_radians();
        let r = radius + lift.max(0.0);
        let cols = ((width_deg / 3.0).ceil() as usize).clamp(8, 128);
        let rows = ((height_deg / 3.0).ceil() as usize).clamp(4, 64);
        let mesh = grid_mesh(cols, rows, |u, v| {
            let lon = (u - 0.5) * w_rad;
            let lat = (v - 0.5) * h_rad;
            let n = Vec3::new(
                lon.sin() * lat.cos(),
                lat.sin(),
                lon.cos() * lat.cos(),
            );
            (n * r, n)
        });
        let width = r * w_rad;
        let height = r * h_rad;
        let texture = texture_for(font, text, &style, width, height);
        Self { mesh, texture, width, height }
    }

    pub fn mesh(&self) -> &Mesh3D {
        &self.mesh
    }
    pub fn texture(&self) -> &TextureImage {
        &self.texture
    }

    /// Objek scene siap render: material smooth (normal permukaan
    /// analitik) + tekstur teks. Cahaya/bayangan/fog/oklusi berlaku
    /// penuh; `emissive` pada Object3D bisa dinaikkan untuk papan
    /// menyala lewat `styled.object.emissive = ..`.
    pub fn styled(&self, transform: Transform3D) -> StyledObject3D<'_> {
        StyledObject3D::new(Object3D::new(&self.mesh, transform))
            .with_material(Material3D::default().smooth())
            .with_texture(&self.texture)
    }
}

/// Bakar teks ke tekstur UV yang sudah ada pada rect UV
/// `[u0, v0, u1, v1]` (v bawah=0 gaya OBJ). Mengembalikan
/// [`TextureImage`] baru ber-mip; tekstur dasar tidak diubah.
/// Untuk mesh ber-UV jadi (OBJ/colormap) yang permukaannya tidak
/// bisa diganti patch: teks ikut UV mesh apa adanya.
pub fn bake_text_into_texture(
    base: &Pixmap,
    font: &FontArc,
    text: &str,
    uv_rect: [f32; 4],
    style: SurfaceTextStyle,
) -> TextureImage {
    let (bw, bh) = (base.width(), base.height());
    let mut out = base.clone();
    let u0 = uv_rect[0].clamp(0.0, 1.0);
    let v0 = uv_rect[1].clamp(0.0, 1.0);
    let u1 = uv_rect[2].clamp(0.0, 1.0);
    let v1 = uv_rect[3].clamp(0.0, 1.0);
    let x0 = (u0.min(u1) * bw as f32).round() as i32;
    let x1 = (u0.max(u1) * bw as f32).round() as i32;
    // v bawah=0 -> baris gambar atas = (1-v1)*h.
    let y0 = ((1.0 - v0.max(v1)) * bh as f32).round() as i32;
    let y1 = ((1.0 - v0.min(v1)) * bh as f32).round() as i32;
    let (rw, rh) = ((x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32);
    let text_pm = render_text_pixmap(font, text, &style, rw, rh);
    let (tw, th) = (text_pm.width() as i32, text_pm.height() as i32);
    let src = text_pm.data().to_vec();
    let data = out.data_mut();
    for y in 0..th {
        let dy = y0 + y;
        if dy < 0 || dy >= bh as i32 {
            continue;
        }
        for x in 0..tw {
            let dx = x0 + x;
            if dx < 0 || dx >= bw as i32 {
                continue;
            }
            let so = ((y * tw + x) * 4) as usize;
            let a = src[so + 3] as u32;
            if a == 0 {
                continue;
            }
            let do_ = ((dy * bw as i32 + dx) * 4) as usize;
            let ia = 255 - a;
            for ch in 0..4 {
                data[do_ + ch] =
                    (src[so + ch] as u32 + (data[do_ + ch] as u32 * ia + 127) / 255) as u8;
            }
        }
    }
    TextureImage::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene3d::{render_scene3d_styled, Quality3D, Scene3D};

    fn font() -> FontArc {
        crate::fallback_font().expect("font sistem untuk tes")
    }

    fn face_normal(mesh: &Mesh3D, tri: [u32; 3]) -> Vec3 {
        let (a, b, c) = (
            mesh.positions[tri[0] as usize],
            mesh.positions[tri[1] as usize],
            mesh.positions[tri[2] as usize],
        );
        (b - a).cross(c - a).normalize()
    }

    #[test]
    fn flat_geometry_uv_normal() {
        let st = SurfaceText::flat(&font(), "HALO", 2.0, SurfaceTextStyle::default());
        assert!(st.height > 0.2 && st.height < 2.0);
        for n in &st.mesh.normals {
            assert!((n.z - 1.0).abs() < 1e-6);
        }
        let uvs = &st.mesh.uvs;
        assert_eq!(uvs.first().copied(), Some([0.0, 0.0]));
        assert_eq!(uvs.last().copied(), Some([1.0, 1.0]));
        for tri in &st.mesh.indices {
            assert!(face_normal(&st.mesh, *tri).z > 0.99, "winding harus CCW dari +Z");
        }
        assert!(st.texture.mip_levels() > 3);
        assert!(st.texture.has_alpha(), "latar transparan harus terdeteksi");
    }

    #[test]
    fn cylinder_patch_follows_curve() {
        let st = SurfaceText::cylinder_patch(
            &font(), "MARTAPURA", 1.5, 0.6, 120.0, 0.01, SurfaceTextStyle::default(),
        );
        for (p, n) in st.mesh.positions.iter().zip(&st.mesh.normals) {
            let r = (p.x * p.x + p.z * p.z).sqrt();
            assert!((r - 1.51).abs() < 1e-4, "jari-jari patch {r}");
            assert!((n.length() - 1.0).abs() < 1e-5);
            // Normal radial keluar: sejajar posisi horizontal.
            assert!(n.dot(Vec3::new(p.x, 0.0, p.z).normalize()) > 0.999);
        }
        for tri in &st.mesh.indices {
            let c = (st.mesh.positions[tri[0] as usize]
                + st.mesh.positions[tri[1] as usize]
                + st.mesh.positions[tri[2] as usize])
                * (1.0 / 3.0);
            let radial = Vec3::new(c.x, 0.0, c.z).normalize();
            assert!(face_normal(&st.mesh, *tri).dot(radial) > 0.9);
        }
        // Tepi patch benar-benar melengkung ke belakang.
        let zmax = st.mesh.positions.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        let zmin = st.mesh.positions.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        assert!(zmax - zmin > 0.7, "patch 120 derajat harus melengkung");
    }

    #[test]
    fn sphere_patch_on_sphere() {
        let st = SurfaceText::sphere_patch(
            &font(), "VOX", 2.0, 90.0, 40.0, 0.02, SurfaceTextStyle::default(),
        );
        for (p, n) in st.mesh.positions.iter().zip(&st.mesh.normals) {
            assert!((p.length() - 2.02).abs() < 1e-4);
            assert!(n.dot(p.normalize()) > 0.999);
        }
        for tri in &st.mesh.indices {
            let c = (st.mesh.positions[tri[0] as usize]
                + st.mesh.positions[tri[1] as usize]
                + st.mesh.positions[tri[2] as usize])
                * (1.0 / 3.0);
            assert!(face_normal(&st.mesh, *tri).dot(c.normalize()) > 0.85);
        }
    }

    #[test]
    fn text_pixmap_ink_transparent_outline_not_mirrored() {
        let style = SurfaceTextStyle::new(crate::rgb(255, 0, 0))
            .with_outline(crate::rgb(0, 0, 255), 0.08);
        // "L" asimetris: tinta berat di kiri.
        let pm = render_text_pixmap(&font(), "L", &style, 256, 256);
        let (mut left, mut right, mut blue, mut corner_a) = (0u64, 0u64, 0u64, 0u32);
        for y in 0..256u32 {
            for x in 0..256u32 {
                let o = ((y * 256 + x) * 4) as usize;
                let d = pm.data();
                if d[o + 3] > 40 {
                    if x < 128 { left += 1 } else { right += 1 }
                }
                if d[o + 2] > 100 && d[o] < 80 {
                    blue += 1;
                }
            }
        }
        corner_a += pm.data()[3] as u32;
        assert!(left * 2 > right * 3, "L harus berat kiri: {left} vs {right}");
        assert!(blue > 50, "outline biru harus ada: {blue}");
        assert_eq!(corner_a, 0, "sudut latar transparan");
    }

    #[test]
    fn bake_into_uv_rect_only() {
        let mut base = Pixmap::new(256, 256).unwrap();
        base.fill(crate::rgb(30, 30, 30));
        let tex = bake_text_into_texture(
            &base, &font(), "OK", [0.25, 0.25, 0.75, 0.75],
            SurfaceTextStyle::new(crate::rgb(255, 255, 0)),
        );
        assert!(!tex.has_alpha());
        // Di luar rect tidak berubah; di dalam ada tinta kuning.
        let lvl = &tex.levels()[0];
        assert_eq!(lvl.data()[0..4], [30, 30, 30, 255]);
        let mut yellow = 0;
        for px in lvl.data().chunks_exact(4) {
            if px[0] > 180 && px[1] > 180 && px[2] < 90 {
                yellow += 1;
            }
        }
        assert!(yellow > 100, "tinta bakar {yellow}");
    }

    fn ink_pixels(pm: &Pixmap, pred: impl Fn(&[u8]) -> bool) -> usize {
        pm.data().chunks_exact(4).filter(|px| pred(px)).count()
    }

    #[test]
    fn decal_occluded_and_lit_in_scene() {
        // Dinding biru, decal teks kuning transparan di depannya,
        // kotak merah di depan tengah: tengah harus merah (oklusi),
        // tinta kuning terlihat di sisi, biru terlihat lewat latar
        // transparan decal (bukan kotak hitam).
        let wall = Mesh3D::quad(6.0, 3.0, crate::rgb(40, 80, 200));
        let blocker = Mesh3D::cube_solid(0.9, crate::rgb(220, 40, 40));
        let st = SurfaceText::flat_sized(
            &font(), "VOX VOX", 4.4, 1.1,
            SurfaceTextStyle::new(crate::rgb(255, 220, 0)).bold(),
        );
        let scene = Scene3D::new(crate::scene3d::Camera3D::new(
            Vec3::new(0.0, 0.0, 7.0), Vec3::ZERO,
        ));
        let objects = vec![
            StyledObject3D::new(Object3D::new(&wall, Transform3D::at(0.0, 0.0, -0.05))),
            st.styled(Transform3D::at(0.0, 0.0, 0.0)),
            StyledObject3D::new(Object3D::new(&blocker, Transform3D::at(0.0, 0.0, 1.2))),
        ];
        let pm = render_scene3d_styled(&scene, &objects, &Quality3D::default(), 320, 240);
        let center = ((120 * 320 + 160) * 4) as usize;
        let d = pm.data();
        assert!(d[center] > 120 && d[center + 1] < 90, "tengah teroklusi kotak merah: {:?}", &d[center..center + 4]);
        let yellow = ink_pixels(&pm, |px| px[0] > 150 && px[1] > 120 && px[2] < 90);
        let blue = ink_pixels(&pm, |px| px[2] > 110 && px[0] < 90);
        assert!(yellow > 200, "tinta decal terlihat {yellow}");
        assert!(blue > 2000, "dinding terlihat lewat latar transparan {blue}");
    }

    #[test]
    fn curved_text_changes_with_camera() {
        let drum = Mesh3D::cylinder(1.5, 2.2, 48, crate::rgb(90, 90, 100));
        let st = SurfaceText::cylinder_patch(
            &font(), "MARTAPURA", 1.5, 0.7, 130.0, 0.012,
            SurfaceTextStyle::new(crate::rgb(255, 220, 0)).bold(),
        );
        let render_at = |yaw: f32| {
            let scene = Scene3D::new(crate::scene3d::Camera3D::orbit(Vec3::ZERO, 6.0, yaw, 8.0));
            let objects = vec![
                StyledObject3D::new(Object3D::new(&drum, Transform3D::identity()))
                    .with_material(Material3D::default().smooth()),
                st.styled(Transform3D::identity()),
            ];
            render_scene3d_styled(&scene, &objects, &Quality3D::default(), 320, 240)
        };
        let front = render_at(0.0);
        let side = render_at(55.0);
        let yellow = |pm: &Pixmap| ink_pixels(pm, |px| px[0] > 140 && px[1] > 110 && px[2] < 100);
        assert!(yellow(&front) > 300, "depan {}", yellow(&front));
        assert!(yellow(&side) > 80, "miring tetap terbaca sebagian {}", yellow(&side));
        let diff: u64 = front.data().iter().zip(side.data())
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as u64).sum();
        assert!(diff > 100_000, "teks lengkung harus berubah mengikuti kamera");
    }
}
