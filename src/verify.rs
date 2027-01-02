//! Verifikasi frame deterministik (v0.10).
//!
//! Terinspirasi konsep `verify`/`measure`/`proof` Bloodshot
//! (anomalyco/bloodshot, MIT) — implementasi ditulis sendiri untuk
//! vox-engine, bukan salinan kode. Metrik pixel-per-pixel yang selama
//! ini dihitung skrip Python eksternal (remake piramida Jakarta)
//! kini hidup di engine: MAE, RMSE, PSNR, pixel exact/near, SSIM
//! global per kanal, proof hash, dan gerbang golden regression.

use tiny_skia::Pixmap;

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameDiff {
    pub pixels: u64,
    /// Mean absolute error per kanal RGB, skala 0..255.
    pub mae: f64,
    pub rmse: f64,
    /// PSNR RGB global (dB); tak hingga bila identik.
    pub psnr_db: f64,
    /// Fraksi pixel R=G=B persis sama.
    pub exact_frac: f64,
    /// Fraksi pixel dengan max |diff| kanal <= 32.
    pub near32_frac: f64,
    pub max_diff: u8,
    /// SSIM global kanal luma aproksimasi (mean/var/cov satu jendela).
    pub ssim_luma: f64,
}

/// Bandingkan dua pixmap sama ukuran, pixel per pixel.
pub fn diff_pixmaps(a: &Pixmap, b: &Pixmap) -> Result<FrameDiff, String> {
    if a.width() != b.width() || a.height() != b.height() {
        return Err(format!(
            "ukuran beda: {}x{} vs {}x{}",
            a.width(), a.height(), b.width(), b.height()
        ));
    }
    let (da, db) = (a.data(), b.data());
    let pixels = (a.width() as u64) * (a.height() as u64);
    let (mut sum_abs, mut sum_sq) = (0f64, 0f64);
    let (mut exact, mut near) = (0u64, 0u64);
    let mut max_diff = 0u8;
    let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..pixels as usize {
        let o = i * 4;
        let mut px_max = 0u8;
        for ch in 0..3 {
            let d = (da[o + ch] as i32 - db[o + ch] as i32).unsigned_abs() as u8;
            px_max = px_max.max(d);
            sum_abs += d as f64;
            sum_sq += (d as f64) * (d as f64);
        }
        max_diff = max_diff.max(px_max);
        if px_max == 0 { exact += 1; }
        if px_max <= 32 { near += 1; }
        let la = 0.2126 * da[o] as f64 + 0.7152 * da[o + 1] as f64 + 0.0722 * da[o + 2] as f64;
        let lb = 0.2126 * db[o] as f64 + 0.7152 * db[o + 1] as f64 + 0.0722 * db[o + 2] as f64;
        sa += la; sb += lb; saa += la * la; sbb += lb * lb; sab += la * lb;
    }
    let n = pixels as f64;
    let mae = sum_abs / (n * 3.0);
    let mse = sum_sq / (n * 3.0);
    let psnr_db = if mse <= 0.0 { f64::INFINITY } else { 10.0 * (255.0f64.powi(2) / mse).log10() };
    let (ma, mb) = (sa / n, sb / n);
    let va = (saa / n - ma * ma).max(0.0);
    let vb = (sbb / n - mb * mb).max(0.0);
    let cov = sab / n - ma * mb;
    let (c1, c2) = ((0.01 * 255.0f64).powi(2), (0.03 * 255.0f64).powi(2));
    let ssim_luma = ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
        / ((ma * ma + mb * mb + c1) * (va + vb + c2));
    Ok(FrameDiff {
        pixels, mae, rmse: mse.sqrt(), psnr_db,
        exact_frac: exact as f64 / n, near32_frac: near as f64 / n,
        max_diff, ssim_luma,
    })
}

/// Proof hash deterministik isi RGBA (FNV-1a 64) — frame sama di
/// mesin mana pun harus hash sama untuk jalur CPU.
pub fn proof_hash(pm: &Pixmap) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in pm.data() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ ((pm.width() as u64) << 32 | pm.height() as u64)
}

/// Gerbang golden: lolos hanya bila MAE dan near32 memenuhi ambang.
pub fn golden_gate(diff: &FrameDiff, max_mae: f64, min_near32: f64) -> bool {
    diff.mae <= max_mae && diff.near32_frac >= min_near32
}

/// Rata-rata diff banyak frame (bobot pixel sama per frame).
pub fn mean_diff(diffs: &[FrameDiff]) -> FrameDiff {
    if diffs.is_empty() { return FrameDiff::default(); }
    let n = diffs.len() as f64;
    let mut out = FrameDiff { pixels: diffs.iter().map(|d| d.pixels).sum(), ..Default::default() };
    for d in diffs {
        out.mae += d.mae / n;
        out.rmse += d.rmse / n;
        out.psnr_db += d.psnr_db.min(60.0) / n;
        out.exact_frac += d.exact_frac / n;
        out.near32_frac += d.near32_frac / n;
        out.ssim_luma += d.ssim_luma / n;
        out.max_diff = out.max_diff.max(d.max_diff);
    }
    out
}

/// Gerbang kesamaan jujur dua lapis: metrik semua frame DAN
/// checklist mata. Skor >=80 tidak boleh diklaim dari MAE saja
/// (pasir/langit luas menggelembungkan metrik) — definisi yang
/// ditulis sebelum iterasi remake 10 detik pertama.
#[derive(Clone, Copy, Debug)]
pub struct SimilarityGate {
    pub max_mae: f64,
    pub min_near32: f64,
    pub min_eye_pass: u32,
    pub eye_total: u32,
}
impl SimilarityGate {
    /// Preset remake piramida 10 detik pertama >=80:
    /// MAE <=32, pixel<=32 >=50%, mata >=16/20 still cocok.
    pub fn remake_10s_80() -> Self {
        Self { max_mae: 32.0, min_near32: 0.50, min_eye_pass: 16, eye_total: 20 }
    }
    pub fn metric_pass(&self, diff: &FrameDiff) -> bool {
        diff.mae <= self.max_mae && diff.near32_frac >= self.min_near32
    }
    pub fn pass(&self, diff: &FrameDiff, eye_pass: u32) -> bool {
        self.metric_pass(diff) && eye_pass >= self.min_eye_pass && eye_pass <= self.eye_total
    }
}


/// Diagnostik error per kanal/wilayah (v0.11; usul ChatGPT
/// image_error + Gemini region MAE, diadaptasi ke Pixmap asli).
/// MAE skalar tidak bilang apakah error dari geometri, warna,
/// alpha, atau wilayah mana — ini yang membedahnya.
#[derive(Clone, Debug, Default)]
pub struct ImageErrorReport {
    pub rgb_mae: f64,
    pub channel_mae: [f64; 3],
    pub alpha_mae: f64,
    /// MAE RGB sesudah sRGB->linear (0..1).
    pub linear_rgb_mae: f64,
    pub p95_max_err: u8,
    /// Fraksi pixel max-err > 8/16/32.
    pub over: [f64; 3],
    /// MAE separuh atas/bawah (wilayah divergensi).
    pub top_mae: f64,
    pub bottom_mae: f64,
    /// MAE grid 3x3 (baris mayor) untuk lokalisasi error.
    pub grid_mae: [f64; 9],
    /// Kanal penyumbang terbesar: 0=R 1=G 2=B.
    pub worst_channel: usize,
}
fn srgb_lin(v: u8) -> f64 {
    let c = v as f64 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
pub fn image_error(a: &Pixmap, b: &Pixmap) -> Result<ImageErrorReport, String> {
    if a.width() != b.width() || a.height() != b.height() {
        return Err(format!("ukuran beda: {}x{} vs {}x{}", a.width(), a.height(), b.width(), b.height()));
    }
    let (w, h) = (a.width() as usize, a.height() as usize);
    let (da, db) = (a.data(), b.data());
    let mut rep = ImageErrorReport::default();
    let mut hist = [0u64; 256];
    let (mut top, mut bot, mut grid, mut grid_n) = (0f64, 0f64, [0f64; 9], [0u64; 9]);
    let mut lin = 0f64;
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let mut px_max = 0u8;
            let mut px_sum = 0f64;
            for ch in 0..3 {
                let d = da[o + ch].abs_diff(db[o + ch]);
                px_max = px_max.max(d);
                px_sum += d as f64;
                rep.channel_mae[ch] += d as f64;
                lin += (srgb_lin(da[o + ch]) - srgb_lin(db[o + ch])).abs();
            }
            rep.alpha_mae += da[o + 3].abs_diff(db[o + 3]) as f64;
            hist[px_max as usize] += 1;
            for (i, t) in [8u8, 16, 32].iter().enumerate() {
                if px_max > *t { rep.over[i] += 1.0; }
            }
            let px_mae = px_sum / 3.0;
            if y < h / 2 { top += px_mae; } else { bot += px_mae; }
            let g = (y * 3 / h.max(1)).min(2) * 3 + (x * 3 / w.max(1)).min(2);
            grid[g] += px_mae; grid_n[g] += 1;
        }
    }
    let n = (w * h) as f64;
    for ch in 0..3 { rep.channel_mae[ch] /= n; }
    rep.rgb_mae = rep.channel_mae.iter().sum::<f64>() / 3.0;
    rep.alpha_mae /= n;
    rep.linear_rgb_mae = lin / (n * 3.0);
    for v in &mut rep.over { *v /= n; }
    rep.top_mae = top / ((h / 2).max(1) * w) as f64;
    rep.bottom_mae = bot / ((h - h / 2).max(1) * w) as f64;
    for g in 0..9 { rep.grid_mae[g] = if grid_n[g] > 0 { grid[g] / grid_n[g] as f64 } else { 0.0 }; }
    let target = (n * 0.95).ceil() as u64;
    let mut acc = 0u64;
    for (v, c) in hist.iter().enumerate() {
        acc += c;
        if acc >= target.max(1) { rep.p95_max_err = v as u8; break; }
    }
    rep.worst_channel = (0..3).max_by(|&i, &j| rep.channel_mae[i].total_cmp(&rep.channel_mae[j])).unwrap_or(0);
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pm(px: [u8; 4]) -> Pixmap {
        let mut p = Pixmap::new(2, 2).unwrap();
        for c in p.data_mut().chunks_exact_mut(4) { c.copy_from_slice(&px); }
        p
    }
    #[test]
    fn identical_is_exact() {
        let d = diff_pixmaps(&pm([10, 20, 30, 255]), &pm([10, 20, 30, 255])).unwrap();
        assert_eq!(d.mae, 0.0);
        assert_eq!(d.exact_frac, 1.0);
        assert!(d.psnr_db.is_infinite());
        assert!((d.ssim_luma - 1.0).abs() < 1e-9);
    }
    #[test]
    fn known_mae() {
        let d = diff_pixmaps(&pm([0, 0, 0, 255]), &pm([30, 60, 90, 255])).unwrap();
        assert!((d.mae - 60.0).abs() < 1e-9);
        assert_eq!(d.max_diff, 90);
        assert_eq!(d.near32_frac, 0.0);
    }
    #[test]
    fn similarity_gate_needs_both_layers() {
        let gate = SimilarityGate::remake_10s_80();
        // Visual40 10s: MAE 29,41 near32 53,1% lolos metrik,
        // mata 13-14/20 -> tetap BUKAN >=80.
        let d = FrameDiff { mae: 29.41, near32_frac: 0.531, ..Default::default() };
        assert!(gate.metric_pass(&d));
        assert!(!gate.pass(&d, 14));
        assert!(gate.pass(&d, 16));
        let bad = FrameDiff { mae: 40.0, near32_frac: 0.38, ..Default::default() };
        assert!(!gate.pass(&bad, 20));
    }
    #[test]
    fn image_error_diagnoses_channel_and_region() {
        let mut a = Pixmap::new(4, 4).unwrap();
        let mut b = Pixmap::new(4, 4).unwrap();
        for c in a.data_mut().chunks_exact_mut(4) { c.copy_from_slice(&[100, 100, 100, 255]); }
        for (i, c) in b.data_mut().chunks_exact_mut(4).enumerate() {
            // Separuh bawah: merah +60 saja.
            let r = if i >= 8 { 160 } else { 100 };
            c.copy_from_slice(&[r, 100, 100, 255]);
        }
        let r = image_error(&a, &b).unwrap();
        assert!((r.channel_mae[0] - 30.0).abs() < 1e-9);
        assert_eq!(r.channel_mae[1], 0.0);
        assert_eq!(r.worst_channel, 0);
        assert_eq!(r.top_mae, 0.0);
        assert!((r.bottom_mae - 20.0).abs() < 1e-9);
        assert!((r.rgb_mae - 10.0).abs() < 1e-9);
        assert_eq!(r.alpha_mae, 0.0);
        assert!(r.linear_rgb_mae > 0.0 && r.linear_rgb_mae < 1.0);
        assert_eq!(r.p95_max_err, 60);
    }
    #[test]
    fn hash_stable_and_sensitive() {
        assert_eq!(proof_hash(&pm([1, 2, 3, 255])), proof_hash(&pm([1, 2, 3, 255])));
        assert_ne!(proof_hash(&pm([1, 2, 3, 255])), proof_hash(&pm([1, 2, 4, 255])));
    }
}
