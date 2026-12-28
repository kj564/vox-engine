//! Benchmark jalur readback pipelined (ring Gemini) lawan jalur
//! sinkron lama, 30 frame berurutan 540x960 final_quality.
//!
//! Jalankan: cargo run --release --features gpu --example gpu_pipeline_bench
//! Adapter software (llvmpipe) = bukti pipeline, BUKAN kecepatan
//! GPU asli; angka T4 hanya sah dari Colab.

use std::time::Instant;
use vox_engine::gpu::{GpuFrameInput, GpuRenderer, StageStats, COLD_START_FRAMES};
use vox_engine::scene3d::*;
use vox_engine::*;

fn main() {
    let renderer = match GpuRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("GPU tidak tersedia: {e}");
            std::process::exit(2);
        }
    };
    let info = renderer.adapter().clone();
    println!(
        "adapter: {} | backend {} | tipe {} | software={}",
        info.name,
        info.backend,
        info.device_type,
        info.is_software()
    );
    if info.is_software() {
        println!("CATATAN: software renderer — bukan bukti kecepatan GPU asli.");
    }

    let ground = Mesh3D::plane_rect(60.0, 60.0, rgb(255, 255, 255));
    let building = Mesh3D::cuboid(4.0, 1.0, 4.0, [rgb(255, 255, 255); 6]);
    let orb = Mesh3D::sphere(0.42, 20, 14, rgb(255, 255, 255));
    let cam = Camera3D::new(Vec3::new(-4.2, 4.4, 14.5), Vec3::new(0.0, 2.6, -5.0)).with_fov(52.0);
    let mut scene = Scene3D::new(cam);
    scene.background = Some(rgb(24, 28, 52));
    scene.outline = 0.35;
    let quality = Quality3D::final_quality();

    let n = 30usize;
    let frames: Vec<Vec<StyledObject3D>> = (0..n)
        .map(|i| {
            let t = i as f32 * 0.04;
            let mut o = vec![StyledObject3D::new(Object3D::new(
                &ground,
                Transform3D::at(0.0, -0.02, -8.0),
            ))];
            for j in 0..40 {
                let side = if j % 2 == 0 { -1.0 } else { 1.0 };
                let z = -4.0 - (j / 2) as f32 * 2.5;
                let h = 6.0 + (j as f32 * 1.7) % 5.0;
                o.push(
                    StyledObject3D::new(
                        Object3D::new(
                            &building,
                            Transform3D::at(side * 9.5, h / 2.0, z).scaled(1.0, h, 1.0),
                        )
                        .with_tint(rgb(52, 58, 82)),
                    )
                    .with_material(Material3D::textured(Texture3D::Brick, 0.8)),
                );
            }
            o.push(StyledObject3D::new(
                Object3D::new(&orb, Transform3D::at((t * 2.0).sin() * 3.0, 3.0, -6.0))
                    .with_tint(rgb(232, 178, 64)),
            ));
            o
        })
        .collect();

    // Pemanasan satu frame tiap jalur (pipeline/adapter dingin).
    let _ = renderer.render(&scene, &frames[0], &quality, 540, 960).unwrap();

    // Sebelum: sinkron, poll(Wait) frame yang sama.
    let start = Instant::now();
    let (mut rec, mut wait, mut checksum) = (0.0, 0.0, 0u64);
    let (mut rec_s, mut wait_s, mut poll_s, mut strip_s) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for o in &frames {
        let f = renderer.render(&scene, o, &quality, 540, 960).expect("sinkron");
        rec += f.cpu_record_ms;
        wait += f.gpu_wait_ms;
        rec_s.push(f.cpu_record_ms);
        wait_s.push(f.gpu_wait_ms);
        poll_s.push(f.poll_wait_ms);
        strip_s.push(f.strip_padding_ms);
        checksum = checksum.wrapping_add(f.pixmap.data()[12345] as u64);
        // Buffer frame kembali ke pool sesudah "encode"
        // (Gemini putaran keempat).
        renderer.recycle_frame(f);
    }
    let sync_wall = start.elapsed().as_secs_f64() * 1000.0;
    let (fb_alloc, fb_reuse) = renderer.frame_buffer_stats();
    println!(
        "sinkron   {n} frame 540x960: dinding {sync_wall:.1} ms ({:.2} ms/frame) | cpu_record {rec:.1} ms | gpu_wait {wait:.1} ms | frame buffer alokasi {fb_alloc} pakai ulang {fb_reuse} (checksum {checksum})",
        sync_wall / n as f64
    );

    // Sesudah: pipelined ring in_flight=3, encode = sentuh piksel
    // (checksum penuh) sebagai proksi tahap encode CPU.
    let inputs: Vec<GpuFrameInput> = frames
        .iter()
        .map(|o| GpuFrameInput { scene: &scene, objects: o, quality: &quality })
        .collect();
    let mut checksum2 = 0u64;
    let stats = renderer
        .render_sequence(&inputs, 540, 960, 3, |_i, pm| {
            checksum2 = checksum2.wrapping_add(pm.data().iter().map(|b| *b as u64).sum::<u64>());
            Ok(())
        })
        .expect("pipelined");
    // Persentil steady-state jalur sinkron (cold start dibuang,
    // sama seperti stats pipelined) + throughput dinding.
    let cold = COLD_START_FRAMES.min(n.saturating_sub(1));
    let stage = |name: &str, v: &[f64]| {
        let st = StageStats::from_samples(&v[cold..]);
        println!(
            "sinkron {name} steady n={} mean {:.2} p50 {:.2} p95 {:.2} max {:.2} ms | cold_start {cold} frame {:.1} ms",
            st.samples, st.mean_ms, st.p50_ms, st.p95_ms, st.max_ms,
            v[..cold].iter().sum::<f64>()
        );
    };
    stage("cpu_record", &rec_s);
    stage("gpu_wait", &wait_s);
    stage("poll_wait", &poll_s);
    stage("strip_padding_memcpy", &strip_s);
    println!(
        "sinkron throughput: {:.1} fps | readback {:.1} MB/s",
        n as f64 / (sync_wall / 1000.0),
        n as f64 * 540.0 * 960.0 * 4.0 / (sync_wall / 1000.0) / 1_000_000.0
    );
    println!("pipelined {stats} (checksum {checksum2})");
    match std::env::var("VOX_FFMPEG_FLAGS") {
        Ok(flags) => println!("env ffmpeg_flags (VOX_FFMPEG_FLAGS): {flags}"),
        Err(_) => println!(
            "env ffmpeg: tidak dipakai contoh bench ini; encode pipelined = proksi checksum piksel CPU, bukan ffmpeg/NVENC"
        ),
    }
}
