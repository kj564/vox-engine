//! Compositing/LRCV di engine (v0.10): bloom + halation, grain
//! deterministik, vignette, grade (S-curve/saturasi/temperature),
//! motion-blur accumulation, depth-of-field dari depth map.
//!
//! Terinspirasi CinemaGrade/AOV Bloodshot (anomalyco/bloodshot,
//! MIT) — implementasi sendiri. Sebelumnya grade/bloom hidup di
//! lapisan contoh per produksi; sekarang satu jalur teruji.

use tiny_skia::Pixmap;

#[derive(Clone, Copy, Debug)]
pub struct CinemaGrade {
    pub bloom_threshold: f32,
    pub bloom_strength: f32,
    pub halation_strength: f32,
    pub grain_strength: f32,
    pub vignette_strength: f32,
    pub saturation: f32,
    pub contrast: f32,
    /// -1 dingin .. +1 hangat.
    pub temperature: f32,
    pub seed: u32,
}
impl Default for CinemaGrade {
    fn default() -> Self {
        Self { bloom_threshold: 0.75, bloom_strength: 0.35, halation_strength: 0.15,
               grain_strength: 0.03, vignette_strength: 0.25, saturation: 1.05,
               contrast: 1.05, temperature: 0.0, seed: 1 }
    }
}

fn blur_rgb(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut tmp = vec![0f32; src.len()];
    let mut out = vec![0f32; src.len()];
    let r = radius as i32;
    for y in 0..h {
        for x in 0..w {
            let (mut acc, mut n) = ([0f32; 3], 0f32);
            for dx in -r..=r {
                let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                let o = (y * w + xx) * 3;
                for c in 0..3 { acc[c] += src[o + c]; }
                n += 1.0;
            }
            let o = (y * w + x) * 3;
            for c in 0..3 { tmp[o + c] = acc[c] / n; }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let (mut acc, mut n) = ([0f32; 3], 0f32);
            for dy in -r..=r {
                let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                let o = (yy * w + x) * 3;
                for c in 0..3 { acc[c] += tmp[o + c]; }
                n += 1.0;
            }
            let o = (y * w + x) * 3;
            for c in 0..3 { out[o + c] = acc[c] / n; }
        }
    }
    out
}

/// Terapkan grade sinematik in-place. Deterministik dari seed
/// (grain sama untuk frame+seed sama).
pub fn apply_grade(pm: &mut Pixmap, grade: &CinemaGrade) {
    let (w, h) = (pm.width() as usize, pm.height() as usize);
    let mut base = vec![0f32; w * h * 3];
    for i in 0..w * h {
        for c in 0..3 { base[i * 3 + c] = pm.data()[i * 4 + c] as f32 / 255.0; }
    }
    // Bloom: bagian terang di-blur dua skala, halation = bloom merah lebar.
    let mut bright = vec![0f32; w * h * 3];
    for i in 0..w * h {
        let lum = 0.2126 * base[i * 3] + 0.7152 * base[i * 3 + 1] + 0.0722 * base[i * 3 + 2];
        let k = ((lum - grade.bloom_threshold) / (1.0 - grade.bloom_threshold).max(0.01)).clamp(0.0, 1.0);
        for c in 0..3 { bright[i * 3 + c] = base[i * 3 + c] * k; }
    }
    let bloom = blur_rgb(&bright, w, h, (w / 160).max(2));
    let halation = blur_rgb(&bright, w, h, (w / 60).max(4));
    let mut rng = grade.seed.max(1);
    let mut next = move || {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        (rng & 0xffffff) as f32 / 0xffffff as f32
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut rgb = [base[i * 3], base[i * 3 + 1], base[i * 3 + 2]];
            for c in 0..3 { rgb[c] += bloom[i * 3 + c] * grade.bloom_strength; }
            rgb[0] += halation[i * 3] * grade.halation_strength;
            // Grade: temperature, saturasi, kontras S-curve halus.
            rgb[0] *= 1.0 + grade.temperature * 0.08;
            rgb[2] *= 1.0 - grade.temperature * 0.08;
            let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            for c in 0..3 {
                rgb[c] = lum + (rgb[c] - lum) * grade.saturation;
                rgb[c] = ((rgb[c] - 0.5) * grade.contrast + 0.5).clamp(0.0, 1.0);
                rgb[c] = rgb[c] * rgb[c] * (3.0 - 2.0 * rgb[c]) * 0.25 + rgb[c] * 0.75;
            }
            // Vignette + grain.
            let (dx, dy) = (x as f32 / w as f32 - 0.5, y as f32 / h as f32 - 0.5);
            let vig = 1.0 - grade.vignette_strength * (dx * dx + dy * dy) * 2.2;
            let grain = (next() - 0.5) * grade.grain_strength;
            for c in 0..3 {
                pm.data_mut()[i * 4 + c] =
                    ((rgb[c] * vig + grain).clamp(0.0, 1.0) * 255.0) as u8;
            }
        }
    }
}

/// Motion blur shutter: rata-rata sub-frame (render scene di
/// t, t+dt/n, ...) — fungsi murni timestamp, deterministik.
pub fn accumulate_motion_blur(frames: &[Pixmap]) -> Option<Pixmap> {
    let first = frames.first()?;
    let (w, h) = (first.width(), first.height());
    let mut acc = vec![0u32; (w * h * 4) as usize];
    for f in frames {
        if f.width() != w || f.height() != h { return None; }
        for (a, &v) in acc.iter_mut().zip(f.data()) { *a += v as u32; }
    }
    let mut out = Pixmap::new(w, h)?;
    let n = frames.len() as u32;
    for (o, &a) in out.data_mut().iter_mut().zip(&acc) { *o = (a / n) as u8; }
    Some(out)
}

/// Depth of field: blur radius proporsional |depth - focus|.
/// `depth` per pixel (jarak pandang), ukuran sama dengan pixmap.
pub fn apply_dof(pm: &Pixmap, depth: &[f32], focus: f32, max_radius: usize) -> Pixmap {
    let (w, h) = (pm.width() as usize, pm.height() as usize);
    assert_eq!(depth.len(), w * h);
    let mut base = vec![0f32; w * h * 3];
    for i in 0..w * h {
        for c in 0..3 { base[i * 3 + c] = pm.data()[i * 4 + c] as f32 / 255.0; }
    }
    let blurred = blur_rgb(&base, w, h, max_radius.max(1));
    let mut out = pm.clone();
    for i in 0..w * h {
        let coc = ((depth[i] - focus).abs() / focus.max(0.01)).clamp(0.0, 1.0);
        let k = coc * coc;
        for c in 0..3 {
            let v = base[i * 3 + c] * (1.0 - k) + blurred[i * 3 + c] * k;
            out.data_mut()[i * 4 + c] = (v.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grade_deterministic_and_bloom_lifts() {
        let build = || {
            let mut pm = Pixmap::new(64, 64).unwrap();
            for c in pm.data_mut().chunks_exact_mut(4) { c.copy_from_slice(&[20, 20, 30, 255]); }
            for y in 28..36 { for x in 28..36 {
                let o = ((y * 64 + x) * 4) as usize;
                pm.data_mut()[o..o + 4].copy_from_slice(&[255, 240, 220, 255]);
            }}
            pm
        };
        let (mut a, mut b) = (build(), build());
        apply_grade(&mut a, &CinemaGrade::default());
        apply_grade(&mut b, &CinemaGrade::default());
        assert_eq!(a.data(), b.data());
        // Tetangga titik terang terangkat bloom di atas latar.
        let o = ((32 * 64 + 37) * 4) as usize;
        assert!(a.data()[o] > 30, "bloom: {}", a.data()[o]);
    }
    #[test]
    fn motion_blur_averages() {
        let mut a = Pixmap::new(2, 2).unwrap();
        let mut b = Pixmap::new(2, 2).unwrap();
        for c in a.data_mut().chunks_exact_mut(4) { c.copy_from_slice(&[0, 0, 0, 255]); }
        for c in b.data_mut().chunks_exact_mut(4) { c.copy_from_slice(&[100, 100, 100, 255]); }
        let out = accumulate_motion_blur(&[a, b]).unwrap();
        assert_eq!(out.data()[0], 50);
    }
}
