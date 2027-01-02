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
    fn hash_stable_and_sensitive() {
        assert_eq!(proof_hash(&pm([1, 2, 3, 255])), proof_hash(&pm([1, 2, 3, 255])));
        assert_ne!(proof_hash(&pm([1, 2, 3, 255])), proof_hash(&pm([1, 2, 4, 255])));
    }
}
