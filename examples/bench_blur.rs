//! Bench kualitas vs biaya blur v0.3.5 vs box3 v0.3.0.
//! Referensi kualitas: gaussian sejati sigma = radius.
//! Jalankan: cargo run --release --example bench_blur

use std::time::Instant;
use vox_engine::tiny_skia::Pixmap;
use vox_engine::*;

fn test_image(w: u32, h: u32) -> Pixmap {
    let mut pm = Pixmap::new(w, h).unwrap();
    pm.fill(rgb(16, 18, 34));
    // tepi tajam + lingkaran + checker halus: pola yang menampakkan
    // banding dan overshoot aproksimasi blur
    let font = fallback_font().unwrap();
    let mut c = Canvas::new(w, h, rgb(16, 18, 34), font);
    c.rect_fill(w as f32 * 0.5, 0.0, w as f32 * 0.5, h as f32, rgb(240, 240, 235));
    c.circle(w as f32 * 0.3, h as f32 * 0.4, w as f32 * 0.16, rgb(255, 110, 40));
    c.rect_fill(0.0, h as f32 * 0.72, w as f32, h as f32 * 0.28,
        Fill::pattern(pattern_checker(rgb(0, 0, 0), rgb(255, 255, 255), 8),
                      1.0, (0.0, 0.0)));
    c.text_center(w as f32 / 2.0, h as f32 * 0.16, "BLUR", w as f32 * 0.14,
                  rgb(255, 210, 60));
    pm.data_mut().copy_from_slice(c.pixmap.data());
    pm
}

fn psnr(a: &Pixmap, b: &Pixmap) -> f64 {
    let mse: f64 = a.data().iter().zip(b.data())
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>()
        / a.data().len() as f64;
    if mse <= 0.0 { return f64::INFINITY; }
    10.0 * (255.0f64.powi(2) / mse).log10()
}

fn time_ms(mut f: impl FnMut() -> Pixmap, reps: usize) -> f64 {
    let mut times: Vec<f64> = (0..reps).map(|_| {
        let t = Instant::now();
        let pm = f();
        std::hint::black_box(pm.data()[0]);
        t.elapsed().as_secs_f64() * 1000.0
    }).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[times.len() / 2]
}

fn main() {
    println!("blur kualitas vs biaya (referensi: gaussian sejati sigma=radius)");
    println!("{:>12} {:>6} | {:>22} | {:>22} | {:>22}",
             "ukuran", "radius", "box3 v0.3.0", "blur_pixmap v0.3.5", "gaussian sejati");
    for (w, h) in [(512u32, 512u32), (1080, 1920)] {
        let src = test_image(w, h);
        for radius in [4.0f32, 12.0, 24.0] {
            let reference = blur_pixmap_gaussian(&src, radius);
            let reps = if w > 600 { 3 } else { 7 };
            let old = blur_pixmap_box3(&src, radius);
            let new = blur_pixmap(&src, radius);
            let t_old = time_ms(|| blur_pixmap_box3(&src, radius), reps);
            let t_new = time_ms(|| blur_pixmap(&src, radius), reps);
            let t_ref = time_ms(|| blur_pixmap_gaussian(&src, radius), reps);
            println!("{:>12} {:>6.0} | {:>8.2} ms {:>6.1} dB | {:>8.2} ms {:>6.1} dB | {:>8.2} ms {:>6.1} dB",
                     format!("{w}x{h}"), radius,
                     t_old, psnr(&old, &reference),
                     t_new, psnr(&new, &reference),
                     t_ref, psnr(&reference, &reference));
        }
    }
    println!("catatan: PSNR tak-hingga = identik dengan referensi gaussian;");
    println!("jalur v0.3.5 memilih gaussian sejati untuk crop kecil dan");
    println!("3 kotak Kovesi O(1) untuk area besar x radius besar.");
}
