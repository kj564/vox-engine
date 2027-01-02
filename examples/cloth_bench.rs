//! Benchmark solver kain 24x18 (target Gemini putaran kualitas:
//! solver 0,15-0,35 ms/frame, upload <0,1 ms, total <0,5 ms di T4;
//! di sini solver CPU lokal diukur jujur apa adanya).
use std::time::Instant;
use vox_engine::cloth::{Cloth, ClothCollider};
use vox_engine::scene3d::{Mesh3D, Vec3};
use vox_engine::rgb;

fn main() {
    let mut cape = Cloth::cape(
        Vec3::new(-0.58, 2.0, -0.3),
        Vec3::new(0.58, 2.0, -0.3),
        1.6, 24, 18,
    );
    cape.config.wind = Vec3::new(2.0, 1.5, -6.0);
    cape.add_collider(ClothCollider::capsule(
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        0.4,
    ));
    cape.add_collider(ClothCollider::plane(Vec3::ZERO, Vec3::Y));
    for _ in 0..60 {
        cape.step(1.0 / 60.0);
    }
    let mut mesh = Mesh3D {
        positions: Vec::new(), indices: Vec::new(), face_colors: Vec::new(),
        uvs: Vec::new(), normals: Vec::new(), vertex_ao: Vec::new(), face_materials: Vec::new(),
};
    for (label, dt) in [("24fps", 1.0 / 24.0), ("30fps", 1.0 / 30.0), ("60fps", 1.0 / 60.0)] {
        let n = 600;
        let t0 = Instant::now();
        for _ in 0..n {
            cape.step(dt);
        }
        let solver = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let t1 = Instant::now();
        for _ in 0..n {
            cape.write_mesh(&mut mesh, rgb(255, 255, 255));
        }
        let mesh_ms = t1.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!(
            "cape 24x18 {label}: solver {solver:.3} ms/frame, write_mesh {mesh_ms:.3} ms, strain maks {:.3}, vertex {} segitiga {}",
            cape.max_strain(),
            mesh.positions.len(),
            mesh.indices.len()
        );
    }
    // Strain clamp (kritik Gemini showcase v0.9: strain 0,40):
    // angin keras yang sama, clamp mati vs default 0,05.
    for (label, clamp) in [("clamp mati", 0.0f32), ("clamp 0,05", 0.05)] {
        let mut c = Cloth::cape(
            Vec3::new(-0.45, 1.6, -0.32),
            Vec3::new(0.45, 1.6, -0.32),
            1.5, 24, 18,
        );
        c.config.wind = Vec3::new(4.0, 2.5, -11.0);
        c.config.max_strain = clamp;
        c.add_collider(ClothCollider::capsule(
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(0.0, 1.55, 0.0),
            0.40,
        ));
        let mut peak = 0.0f32;
        let t0 = Instant::now();
        for f in 0..480 {
            c.step(1.0 / 60.0);
            if f >= 180 {
                peak = peak.max(c.max_structural_strain());
            }
        }
        println!(
            "strain struktural puncak steady {label}: {peak:.3} (solver {:.3} ms/frame @60fps, kecepatan maks {:.2})",
            t0.elapsed().as_secs_f64() * 1000.0 / 480.0,
            c.max_speed()
        );
    }
}
