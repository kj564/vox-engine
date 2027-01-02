//! Showcase vox-engine v0.10: modeling, glTF, pathtrace, comp, verify.
//! Render frame PNG ke dir arg1. Pathtrace pakai still bukti terukur.
use vox_engine::comp::{apply_grade, CinemaGrade};
use vox_engine::gltf::load_glb;
use vox_engine::modeling::*;
use vox_engine::scene3d::*;
use vox_engine::verify::{diff_pixmaps, proof_hash};
use vox_engine::{fallback_font, rgb, Canvas};
use vox_engine::tiny_skia::{Pixmap, PixmapPaint, Transform};

const W: u32 = 540; const H: u32 = 960; const SEG: u32 = 60;

fn overlay(mut pm: Pixmap, title: &str, sub: &str) -> Pixmap {
    let font = fallback_font().expect("font");
    let mut c = Canvas::new(W, H, rgb(10,12,20), font);
    c.pixmap = pm.clone();
    c.rounded_rect(24.0, 28.0, W as f32-48.0, 118.0, 18.0, vox_engine::rgba(8,10,18,210));
    c.text_center(W as f32/2.0, 68.0, title, 34.0, rgb(255,255,255));
    c.text_center(W as f32/2.0, 112.0, sub, 21.0, rgb(170,220,255));
    c.text_center(W as f32/2.0, H as f32-36.0, "vox-engine v0.10", 22.0, rgb(255,255,255));
    pm = c.pixmap; pm
}
fn scene(cam: Camera3D, bg: vox_engine::tiny_skia::Color) -> Scene3D {
    let mut s = Scene3D::new(cam); s.background = Some(bg);
    s.light.direction = Vec3::new(0.5,0.8,0.6); s.light.ambient = 0.9; s
}
fn orbit(t: f32, r: f32, y: f32, ty: f32) -> Camera3D {
    let a = t*std::f32::consts::TAU;
    Camera3D::new(Vec3::new(a.sin()*r, y, a.cos()*r), Vec3::new(0.0,ty,0.0)).with_fov(50.0)
}
fn gem_glb() -> Vec<u8> {
    // Oktahedron: 6 vertex, 8 segitiga, material emas metalik.
    let pos: [f32;18] = [0.,2.2,0., 0.,-2.2,0., 1.6,0.,0., -1.6,0.,0., 0.,0.,1.6, 0.,0.,-1.6];
    let idx: [u16;24] = [0,2,4, 0,4,3, 0,3,5, 0,5,2, 1,4,2, 1,3,4, 1,5,3, 1,2,5];
    let mut bin = Vec::new();
    for v in pos { bin.extend(v.to_le_bytes()); }
    for v in idx { bin.extend(v.to_le_bytes()); }
    while bin.len()%4!=0 { bin.push(0); }
    let json = format!(r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
      "nodes":[{{"name":"gem","mesh":0}}],
      "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],
      "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.95,0.72,0.25,1],"metallicFactor":0.9,"roughnessFactor":0.25}}}}],
      "accessors":[{{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3"}},
                   {{"bufferView":1,"componentType":5123,"count":24,"type":"SCALAR"}}],
      "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":72}},
                     {{"buffer":0,"byteOffset":72,"byteLength":48}}],
      "buffers":[{{"byteLength":{}}}]}}"#, bin.len());
    let mut jb = json.into_bytes(); while jb.len()%4!=0 { jb.push(b' '); }
    let total = 12+8+jb.len()+8+bin.len(); let mut out = Vec::new();
    out.extend(b"glTF"); out.extend(2u32.to_le_bytes()); out.extend((total as u32).to_le_bytes());
    out.extend((jb.len() as u32).to_le_bytes()); out.extend(b"JSON"); out.extend(&jb);
    out.extend((bin.len() as u32).to_le_bytes()); out.extend(b"BIN\0"); out.extend(&bin); out
}
fn scaled(src: &Pixmap) -> Pixmap {
    let mut pm = Pixmap::new(W,H).unwrap(); pm.fill(rgb(12,16,28));
    pm.draw_pixmap(0, 0, src.as_ref(), &PixmapPaint::default(), Transform::from_scale(2.0,2.0), None);
    pm
}
fn main() {
    let out = std::env::args().nth(1).expect("out dir");
    let proof = std::env::args().nth(2).expect("proof dir");
    std::fs::create_dir_all(&out).unwrap();
    // Aset modeling
    let vase = lathe(&[(0.0,0.0),(1.1,0.0),(1.5,0.8),(0.7,2.0),(0.55,2.9),(0.85,3.4),(0.0,3.4)], 64, rgb(35,170,190));
    let ring = torus(1.7, 0.42, 64, 24, rgb(240,120,60));
    let ribbon = sweep(&[Vec3::new(-2.6,0.2,0.0),Vec3::new(-1.2,1.8,1.2),Vec3::new(1.0,2.6,-1.0),Vec3::new(2.6,3.6,0.4)], 0.3, 16, rgb(230,70,140));
    let block = bevel_box(2.2,2.2,2.2,0.35, rgb(90,200,120));
    let ground = Mesh3D::plane(30.0, rgb(40,48,70));
    // glTF
    let parts = load_glb(&gem_glb()).expect("glb");
    let gem = &parts[0].mesh;
    println!("gltf part={} tris={} metal={:.2} rough={:.2}", parts[0].name, gem.indices.len(), parts[0].material.metalness, parts[0].material.roughness);
    // Pathtrace stills + verify nyata
    let load = |n:&str| Pixmap::load_png(format!("{proof}/{n}")).unwrap();
    let (p4,p16,p64,p128,raster) = (load("pathtrace-4spp.png"),load("pathtrace-16spp.png"),load("pathtrace-64spp.png"),load("pathtrace-128spp.png"),load("raster.png"));
    for (n,p) in [("4spp",&p4),("16spp",&p16),("64spp",&p64)] {
        let d = diff_pixmaps(p,&p128).unwrap();
        println!("verify {n} vs 128spp MAE={:.2} PSNR={:.2} near32={:.3}", d.mae, d.psnr_db, d.near32_frac);
    }
    println!("proof_hash_128={:016x}", proof_hash(&p128));
    let d_raster = diff_pixmaps(&raster,&p128).unwrap();
    println!("verify raster vs 128spp MAE={:.2} PSNR={:.2}", d_raster.mae, d_raster.psnr_db);

    let mut frame = 0u32;
    let mut save = |pm: Pixmap, frame: &mut u32| { pm.save_png(format!("{out}/f{:04}.png", frame)).unwrap(); *frame+=1; };
    // 0 HERO: Jakarta/Kamja neon penuh - skyline, Monas, jalan neon
    let monas = lathe(&[(0.0,0.0),(2.6,0.0),(2.2,0.8),(0.55,2.2),(0.42,9.0),(0.9,10.2),(0.0,11.4)], 48, rgb(210,205,190));
    let flame = lathe(&[(0.0,-0.7),(0.5,-0.35),(0.62,0.2),(0.3,0.8),(0.0,1.15)], 32, rgb(255,190,70));
    let mut buildings: Vec<Mesh3D> = Vec::new();
    let palette = [rgb(64,84,140),rgb(40,110,124),rgb(96,66,150),rgb(52,92,168),rgb(120,72,128),rgb(38,128,140)];
    let heights = [13.0f32,9.0,16.0,11.0,15.0,8.0,12.0,17.0,10.0,14.0];
    for (i,h) in heights.iter().enumerate() { buildings.push(bevel_box(3.4,*h,3.4,0.18,palette[i%palette.len()])); }
    let window_strip = bevel_box(2.6,0.32,0.12,0.05,rgb(255,205,120));
    let sign_pink = bevel_box(0.18,3.2,1.1,0.06,rgb(255,60,160));
    let sign_cyan = bevel_box(0.18,2.6,1.0,0.06,rgb(60,230,255));
    let road = bevel_box(7.0,0.18,44.0,0.05,rgb(22,26,40));
    let walk = bevel_box(2.4,0.3,44.0,0.05,rgb(58,64,84));
    for i in 0..SEG { let t=i as f32/(SEG-1) as f32;
        let cam = Camera3D::new(Vec3::new(0.0, 8.0-2.0*t, 34.0-9.0*t), Vec3::new(0.0,5.0,-8.0)).with_fov(55.0);
        let mut objs: Vec<StyledObject3D> = Vec::new();
        objs.push(StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0,-0.12,-8.0))));
        objs.push(StyledObject3D::new(Object3D::new(&road, Transform3D::at(0.0,0.0,-8.0))));
        objs.push(StyledObject3D::new(Object3D::new(&walk, Transform3D::at(-4.7,0.05,-8.0))));
        objs.push(StyledObject3D::new(Object3D::new(&walk, Transform3D::at(4.7,0.05,-8.0))));
        for (k,b) in buildings.iter().enumerate() {
            let side = if k%2==0 {-1.0f32} else {1.0};
            let row = (k/2) as f32;
            let x = side*(9.0 + (k%3) as f32*0.8); let z = 4.0 - row*7.5;
            objs.push(StyledObject3D::new(Object3D::new(b, Transform3D::at(x, heights[k]/2.0, z))));
            for wy in 0..4 {
                let yy = 2.0 + wy as f32*(heights[k]-3.0)/3.0;
                objs.push(StyledObject3D::new(Object3D::new(&window_strip, Transform3D::at(x-side*1.78, yy, z).rotated(0.0,90.0,0.0)).with_emissive(0.9)));
            }
            let sign = if k%2==0 {&sign_pink} else {&sign_cyan};
            objs.push(StyledObject3D::new(Object3D::new(sign, Transform3D::at(x-side*1.85, 3.4, z+1.2)).with_emissive(1.0)));
        }
        objs.push(StyledObject3D::new(Object3D::new(&monas, Transform3D::at(0.0,0.0,-24.0))).with_material(Material3D::default().smooth()));
        objs.push(StyledObject3D::new(Object3D::new(&flame, Transform3D::at(0.0,11.9,-24.0)).with_emissive(0.55)).with_material(Material3D::default().smooth()));
        let mut q = Quality3D::final_quality(); q.shadows = Some(Shadow3D{size:1024,extent:22.0,strength:0.35,bias:0.5});
        let mut pm = render_scene3d_styled(&scene(cam, rgb(12,16,38)), &objs, &q, W, H);
        apply_grade(&mut pm, &CinemaGrade{ bloom_strength:0.9, halation_strength:0.35, grain_strength:0.03,
            vignette_strength:0.4, saturation:1.25, contrast:1.1, temperature:0.2, seed:i, ..CinemaGrade::default() });
        save(overlay(pm,"JAKARTA NEON","hero scene - skyline - Monas - bloom"), &mut frame);
    }
    // 1 Modeling: terpisah di pedestal, tanpa interseksi, arc kamera kecil
    let pedestal = bevel_box(2.6,0.5,2.6,0.12, rgb(70,84,110));
    for i in 0..SEG { let t=i as f32/SEG as f32;
        let a = -0.42 + 0.84*t;
        let cam = Camera3D::new(Vec3::new(a.sin()*18.5, 9.0, a.cos()*18.5), Vec3::new(0.0,1.4,0.0)).with_fov(50.0);
        let mut objs = vec![StyledObject3D::new(Object3D::new(&ground, Transform3D::identity()))];
        for (x,z) in [(-2.3f32,-2.3f32),(2.3,-2.3),(-2.3,2.3),(2.3,2.3)] { objs.push(StyledObject3D::new(Object3D::new(&pedestal, Transform3D::at(x,0.25,z)))); }
        objs.push(StyledObject3D::new(Object3D::new(&vase, Transform3D::at(-2.3,0.5,-2.3).scaled_uniform(0.85))).with_material(Material3D::default().smooth()));
        objs.push(StyledObject3D::new(Object3D::new(&ring, Transform3D::at(2.3,2.4,-2.3).scaled_uniform(0.8).rotated(20.0,t*180.0,0.0))).with_material(Material3D::default().smooth()));
        objs.push(StyledObject3D::new(Object3D::new(&block, Transform3D::at(-2.3,1.6,2.3).scaled_uniform(0.9).rotated(0.0,t*180.0,0.0))));
        objs.push(StyledObject3D::new(Object3D::new(&ribbon, Transform3D::at(2.3,0.5,2.3).scaled_uniform(0.62))).with_material(Material3D::default().smooth()));
        let mut q = Quality3D::final_quality(); q.shadows = Some(Shadow3D{size:1024,extent:12.0,strength:0.45,bias:0.35});
        let pm = render_scene3d_styled(&scene(cam, rgb(28,38,64)), &objs, &q, W, H);
        save(overlay(pm,"MODELING","lathe - torus - bevel-box - sweep"), &mut frame);
    }
    // 2 glTF
    for i in 0..SEG { let t=i as f32/SEG as f32;
        let objs = vec![
            StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0,-2.6,0.0))),
            StyledObject3D::new(Object3D::new(gem, Transform3D::at(0.0,0.3,0.0).scaled_uniform(0.72).rotated(18.0,t*360.0,0.0)))
                .with_material(Material3D::default().smooth()),
        ];
        let mut q = Quality3D::final_quality(); q.shadows = Some(Shadow3D{size:1024,extent:6.0,strength:0.35,bias:1.1});
        let pm = render_scene3d_styled(&scene(orbit(0.0,10.5,2.8,0.0), rgb(36,28,54)), &objs, &q, W, H);
        save(overlay(pm,"glTF 2.0 / GLB","import PBR - metallic 0.90 - roughness 0.25"), &mut frame);
    }
    // 3 Pathtrace konvergensi
    let stills = [(&p4,"4 spp"),(&p16,"16 spp"),(&p64,"64 spp"),(&p128,"128 spp")];
    for i in 0..SEG { let k = ((i as usize)*4/SEG as usize).min(3);
        save(overlay(scaled(stills[k].0),"PATH TRACING", &format!("CPU BVH deterministik - {}", stills[k].1)), &mut frame);
    }
    // 4 Comp: split wipe raw|graded, sumber emissive terlihat bloom-nya
    let orb = lathe(&[(0.0,-1.0),(0.38,-0.92),(0.71,-0.71),(0.92,-0.38),(1.0,0.0),(0.92,0.38),(0.71,0.71),(0.38,0.92),(0.0,1.0)], 64, rgb(255,190,80));
    for i in 0..SEG { let t=i as f32/(SEG-1) as f32;
        let objs = vec![
            StyledObject3D::new(Object3D::new(&ground, Transform3D::at(0.0,-2.2,0.0))),
            StyledObject3D::new(Object3D::new(&orb, Transform3D::at(-1.8,0.6,0.0)).with_emissive(0.55)).with_material(Material3D::default().smooth()),
            StyledObject3D::new(Object3D::new(&orb, Transform3D::at(1.8,1.4,0.0).scaled_uniform(0.65)).with_emissive(0.55)).with_material(Material3D::default().smooth()),
            StyledObject3D::new(Object3D::new(&ring, Transform3D::at(0.0,-0.6,0.0).scaled_uniform(0.9).rotated(70.0,0.0,0.0)).with_emissive(0.85)).with_material(Material3D::default().smooth()),
        ];
        let raw = render_scene3d_styled(&scene(orbit(0.0,11.0,3.0,0.0), rgb(10,12,26)), &objs, &Quality3D::final_quality(), W, H);
        let mut graded = raw.clone();
        apply_grade(&mut graded, &CinemaGrade{ bloom_strength:1.1, halation_strength:0.5,
            grain_strength:0.04, vignette_strength:0.5, saturation:1.3,
            contrast:1.15, temperature:0.4, seed:i, ..CinemaGrade::default() });
        // wipe: kiri raw, kanan graded, garis pemisah bergerak
        let mut pm = raw.clone();
        let split = ((W as f32) * (0.15 + 0.7*t)) as u32;
        for y in 0..H { for x in split..W {
            let idx = ((y*W+x)*4) as usize;
            pm.data_mut()[idx..idx+4].copy_from_slice(&graded.data()[idx..idx+4]);
        }}
        let font = fallback_font().unwrap(); let mut c = Canvas::new(W,H,rgb(0,0,0),font); c.pixmap = pm;
        c.rect(split as f32-2.0, 0.0, 4.0, H as f32, rgb(255,255,255));
        c.text_center(W as f32/4.0, 190.0, "RAW", 28.0, rgb(255,255,255));
        c.text_center(3.0*W as f32/4.0, 190.0, "GRADED", 28.0, rgb(255,220,150));
        save(overlay(c.pixmap,"COMPOSITING","split wipe - bloom emissive - halation - grade"), &mut frame);
    }
    // 5 Verify: strip 4/16/64/128 spp, metrik persis hasil diff
    let metrics: Vec<(u32,f64,f64)> = [(4,&p4),(16,&p16),(64,&p64),(128,&p128)].iter()
        .map(|(spp,p)| { let d = diff_pixmaps(p,&p128).unwrap(); (*spp, d.mae, d.psnr_db) }).collect();
    for i in 0..SEG { let _ = i;
        let mut pm = Pixmap::new(W,H).unwrap(); pm.fill(rgb(10,14,24));
        let font = fallback_font().unwrap(); let mut c = Canvas::new(W,H,rgb(0,0,0),font);
        for (k,(spp,mae,psnr)) in metrics.iter().enumerate() {
            let src = stills[k].0;
            let x = (k%2) as i32 * (W/2) as i32; let y = 155 + (k/2) as i32 * 345;
            pm.draw_pixmap(x, y*2, src.as_ref(), &PixmapPaint::default(), Transform::from_scale(1.0,0.5), None);
            c.pixmap = pm.clone();
            let (l1,l2) = if *spp==128 { ("128 spp".to_string(),"referensi".to_string()) } else { (format!("{spp} spp  MAE {mae:.2}"), format!("PSNR {psnr:.2} dB")) };
            c.text_center(x as f32 + W as f32/4.0, y as f32 + 268.0, &l1, 20.0, rgb(170,255,200));
            c.text_center(x as f32 + W as f32/4.0, y as f32 + 294.0, &l2, 20.0, rgb(170,255,200));
            pm = c.pixmap.clone();
        }
        save(overlay(pm,"VERIFY","strip spp - MAE/PSNR persis vs 128 spp"), &mut frame);
    }
    println!("frames={frame}");
}
