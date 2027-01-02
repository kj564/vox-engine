//! Showcase v0.11: loft M4, vertex AO, material group split,
//! winding/crease guard, comp grade, verify diagnostik.
use vox_engine::comp::{apply_grade, split_wipe, CinemaGrade};
use vox_engine::modeling::*;
use vox_engine::scene3d::*;
use vox_engine::verify::{diff_pixmaps, image_error, proof_hash};
use vox_engine::{fallback_font, rgb, Canvas};
use vox_engine::tiny_skia::Pixmap;

const W: u32 = 540;
const H: u32 = 960;

fn main() {
    let out = std::env::args().nth(1).expect("out dir");
    std::fs::create_dir_all(&out).unwrap();
    // Loft vas berprofil tracing + superellipsoid + pad/disc.
    let ring = |y: f32, r: f32| (0..36).map(|i| {
        let a = i as f32 / 36.0 * std::f32::consts::TAU;
        Vec3::new(r * a.cos(), y, r * a.sin())
    }).collect::<Vec<_>>();
    let vase = loft(&[ring(0.0, 0.55), ring(0.7, 0.95), ring(1.6, 0.62), ring(2.3, 0.78), ring(2.9, 0.45)],
        rgb(38, 140, 150));
    let orb = transformed(&superellipsoid(Vec3::new(0.62, 0.62, 0.62), 0.45, 36, 24, rgb(235, 160, 60)),
        Mat4::from_trs(Vec3::new(1.55, 1.5, -0.6), Vec3::new(0.0, 25.0, 0.0), Vec3::new(1.0, 1.0, 1.0)));
    let pad = transformed(&polishing_pad(0.95, 0.22),
        Mat4::from_trs(Vec3::new(-1.55, 1.7, -0.4), Vec3::new(65.0, 0.0, 15.0), Vec3::new(1.0, 1.0, 1.0)));
    let ground = Mesh3D::plane_rect(16.0, 16.0, rgb(34, 40, 58));
    let mut hero = merge(&[vase, orb, pad]);
    // winding guard per objek, bukan gabungan offset (pusat salah = muka benar ikut dibalik)
    bake_ao_into(&mut hero, 32, 3.0, 7);
    for v in &mut hero.vertex_ao { *v = 0.35 + 0.65 * *v; } // lantai AO: kontak gelap, bukan hitam bolong
    let audit = hero.audit();
    assert!(audit.is_valid(), "{:?}", audit.errors);
    assert_eq!(audit.degenerate_triangles, 0);
    let groups = hero.clone().material_groups();
    let parts = hero.split_by_material();
    println!("hero tris={} verts={} groups={:?} ao_min={:.3}",
        hero.indices.len(), hero.positions.len(),
        groups.iter().map(|g| (g.material, g.count)).collect::<Vec<_>>(),
        hero.vertex_ao.iter().fold(1.0f32, |a, &b| a.min(b)));

    let cam = Camera3D::new(Vec3::new(2.6, 3.2, 9.5), Vec3::new(0.0, 1.3, 0.0)).with_fov(48.0);
    let mut scene = Scene3D::new(cam);
    scene.background = Some(rgb(14, 18, 36));
    scene.light.direction = Vec3::new(0.5, 0.85, 0.6);
    scene.light.ambient = 0.85;
    let q = Quality3D::default();
    let render = |objs: &[StyledObject3D]| render_scene3d_styled(&scene, objs, &q, W, H);
    let smooth = Material3D::default().smooth();
    let whole = render(&[
        StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0, -0.02, 0.0))),
        StyledObject3D::new(Object3D::new(&hero, Transform3D::identity())).with_material(smooth),
    ]);
    let mut split_objs = vec![StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0, -0.02, 0.0)))];
    for (_, p) in &parts {
        split_objs.push(StyledObject3D::new(Object3D::new(p, Transform3D::identity())).with_material(smooth));
    }
    let split = render(&split_objs);
    let parity = diff_pixmaps(&whole, &split).unwrap();
    println!("split parity MAE={:.4} hash_eq={}", parity.mae, proof_hash(&whole) == proof_hash(&split));

    let mut graded = whole.clone();
    apply_grade(&mut graded, &CinemaGrade::default());
    let diag = image_error(&whole, &graded).unwrap();
    println!("grade diag MAE={:.2} channel={:?} worst={} top={:.2} bottom={:.2} p95={}",
        diag.rgb_mae, diag.channel_mae, diag.worst_channel, diag.top_mae, diag.bottom_mae, diag.p95_max_err);
    let wipe = split_wipe(&whole, &graded, 0.5).unwrap();
    let font = fallback_font().expect("font");
    let mut c = Canvas::new(W, H, rgb(10, 12, 20), font);
    c.pixmap = wipe;
    c.rounded_rect(24.0, 28.0, W as f32 - 48.0, 118.0, 18.0, vox_engine::rgba(8, 10, 18, 210));
    c.text_center(W as f32 / 2.0, 68.0, "vox-engine v0.11", 34.0, rgb(255, 255, 255));
    c.text_center(W as f32 / 2.0, 112.0, "loft AO material verify", 21.0, rgb(170, 220, 255));
    c.text_center(W as f32 / 2.0, H as f32 - 36.0,
        &format!("tris {} parity MAE {:.2}", hero.indices.len(), parity.mae), 22.0, rgb(255, 255, 255));
    let pm: Pixmap = c.pixmap;
    pm.save_png(format!("{out}/showcase-v011.png")).unwrap();
    whole.save_png(format!("{out}/showcase-v011-raw.png")).unwrap();
    println!("saved {out}/showcase-v011.png");
}
