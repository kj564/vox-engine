//! Benchmark bottleneck Mesh3D/geometry contract (P0 kolaborasi
//! Gemini+Claude+ChatGPT, 2027-01-02). Deterministik, tanpa aset
//! eksternal: `cargo run --release --example mesh_contract_bench`
use std::hint::black_box;
use std::time::Instant;
use vox_engine::comp::{apply_grade, CinemaGrade};
use vox_engine::modeling::{lathe, merge, polishing_pad, subdivide, torus};
use vox_engine::rgb;
use vox_engine::scene3d::*;

fn median_ms(mut f: impl FnMut() -> usize, reps: usize) -> (f64, usize) {
    let mut times = Vec::new();
    let mut checksum = 0usize;
    for _ in 0..reps {
        let t = Instant::now();
        checksum = checksum.wrapping_add(f());
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (times[times.len() / 2], checksum)
}

fn main() {
    println!("mesh_contract_bench (median ms, release)");
    for (label, mesh) in [
        ("sphere_48x32", Mesh3D::sphere(1.0, 48, 32, rgb(220, 180, 120))),
        ("sphere_128x96", Mesh3D::sphere(1.0, 128, 96, rgb(220, 180, 120))),
        ("sphere_256x192", Mesh3D::sphere(1.0, 256, 192, rgb(220, 180, 120))),
        ("torus_96x48", torus(1.0, 0.35, 96, 48, rgb(200, 120, 80))),
        ("pad_1", polishing_pad(1.0, 0.2)),
    ] {
        let (v, t) = (mesh.positions.len(), mesh.indices.len());
        let mut m = mesh.clone();
        m.normals.clear();
        let (ms, _) = median_ms(|| { m.compute_smooth_normals(); black_box(m.normals.len()) }, 5);
        let audit = mesh.audit();
        let (ams, _) = median_ms(|| black_box(mesh.audit().triangles), 5);
        println!("{label:16} verts={v:7} tris={t:7} smooth_normals={ms:9.3}ms audit={ams:8.3}ms \
                  dup_pos={} degenerate={} open_edges={} nonmanifold={} valid={}",
                 audit.duplicate_position_vertices, audit.degenerate_triangles,
                 audit.open_edges, audit.nonmanifold_edges, audit.is_valid());
    }

    // Merge banyak aset kecil (pola kota/crowd): UV harus selamat.
    let parts: Vec<Mesh3D> = (0..200).map(|i| {
        let mut c = Mesh3D::cuboid(1.0, 1.0, 1.0, [rgb(200, 200, 200); 6]);
        for p in &mut c.positions { p.x += i as f32 * 1.1; }
        c
    }).collect();
    let (ms, _) = median_ms(|| black_box(merge(&parts).indices.len()), 5);
    let merged = merge(&parts);
    println!("merge_200_cuboid verts={} tris={} {ms:.3}ms uvs={} audit_valid={}",
             merged.positions.len(), merged.indices.len(), merged.uvs.len(), merged.audit().is_valid());

    let base = lathe(&[(0.01, 0.0), (0.8, 0.2), (1.0, 0.8), (0.4, 1.4), (0.01, 1.6)], 64, rgb(180, 200, 220));
    let (ms, _) = median_ms(|| black_box(subdivide(&base, 2).indices.len()), 3);
    let sub = subdivide(&base, 2);
    println!("subdivide_lathe2 verts={} tris={} {ms:.3}ms audit_valid={}",
             sub.positions.len(), sub.indices.len(), sub.audit().is_valid());

    // Raster jalur video: scene padat 360x640.
    let big = Mesh3D::sphere(1.6, 128, 96, rgb(220, 180, 120));
    let scene = Scene3D::new(Camera3D::new(Vec3::new(0.0, 1.2, 6.0), Vec3::new(0.0, 0.4, 0.0)));
    let objs = [StyledObject3D::new(Object3D::new(&big, Transform3D::default()))
        .with_material(Material3D::default().smooth())];
    let (ms, _) = median_ms(|| black_box(
        render_scene3d_styled(&scene, &objs, &Quality3D::preview(), 360, 640).data().len()), 5);
    println!("raster_360x640_sphere128 tris={} {ms:.3}ms", big.indices.len());

    // Compositing deterministic: grade sama dua kali = hash sama.
    let mut pm = render_scene3d_styled(&scene, &objs, &Quality3D::preview(), 180, 320);
    let raw = pm.clone();
    let (ms, _) = median_ms(|| { let mut p = raw.clone(); apply_grade(&mut p, &CinemaGrade::default());
                                 black_box(p.data().len()) }, 5);
    apply_grade(&mut pm, &CinemaGrade::default());
    let mut pm2 = raw.clone();
    apply_grade(&mut pm2, &CinemaGrade::default());
    println!("comp_grade_180x320 {ms:.3}ms deterministic={}",
             vox_engine::verify::proof_hash(&pm) == vox_engine::verify::proof_hash(&pm2));
}
