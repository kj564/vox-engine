//! Bench raster canvas: 300 frame 1280x720, bentuk primitif + teks.
use std::path::PathBuf;
use vox_engine::*;

fn main() {
    let assets = Assets::load(
        &PathBuf::from("."),
        &[],
        &PathBuf::from("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    );
    let cfg = VideoConfig { width: 1280, height: 720, fps: 30, duration_in_frames: 300 };
    let comp = |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
        let t = ctx.time();
        for i in 0..60 {
            let x = (i as f32 * 97.0 + t * 60.0) % 1280.0;
            let y = 80.0 + (i as f32 * 53.0) % 560.0;
            c.ellipse(x, y, 60.0, 34.0, rgb(230, 90, 60));
            c.rounded_rect(x - 40.0, y + 30.0, 80.0, 26.0, 12.0, rgb(40, 140, 200));
            c.ring(x, y, 44.0, 6.0, rgb(250, 200, 60), 0.75);
            c.line(x - 50.0, y + 60.0, x + 50.0, y + 20.0, 5.0, rgb(30, 160, 90));
        }
        c.text_center(640.0, 60.0, "vox-engine bench", 44.0, rgb(20, 20, 30));
    };
    let start = std::time::Instant::now();
    let mut checksum = 0u64;
    for f in 0..300 {
        let buf = render_frame_rgb(cfg, f, &assets, rgb(245, 240, 230), &comp);
        checksum += buf[1000] as u64;
    }
    let el = start.elapsed();
    println!("bench_canvas 300 frame 1280x720: {:.2}s ({:.1} fps) checksum={}",
        el.as_secs_f32(), 300.0 / el.as_secs_f32(), checksum);
}
