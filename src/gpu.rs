//! Backend GPU penuh vox-engine (v0.8, feature `gpu`, wgpu).
//!
//! Seluruh permukaan render scene3d v0.7 jalan di GPU, tanpa fallback
//! CPU diam-diam di jalur ini:
//! mesh bertekstur gambar + mip chain, tekstur prosedural
//! (Checker/Brick/Stripes/Noise/SoftDisc), material specular
//! Blinn-Phong, PBR roughness/metalness (GGX + Fresnel Schlick +
//! refleksi hemisferik), rim light, point lights (maks 8), shadow-map
//! PCF 3x3, fog, outline siluet dari depth, billboard partikel VFX,
//! rig artikulasi (pose dihitung CPU, geometri dirender GPU), kamera
//! sinematik (matriks dari `Camera3D`/`CameraMove3D` yang sama),
//! pass Final/Clay/Wire, FXAA-lite, dan SSAA (render skala lalu
//! downscale di pass post GPU).
//!
//! Yang BUKAN bagian engine dan tetap di contoh/komposisi: bloom,
//! color grade, subtitle/teks 2D, latar Canvas — itu lapisan contoh
//! di atas `Pixmap` hasil, sama seperti jalur CPU.
//!
//! Determinisme: masukan scene sama menghasilkan geometri, urutan
//! draw (opak depan-ke-belakang per objek, transparan
//! belakang-ke-depan), dan uniform yang sama persis. Rasterisasi GPU
//! sendiri tidak bit-identik antar vendor/driver (presisi interpolasi,
//! MSAA tidak dipakai, blending float), jadi frame GPU vs CPU
//! dibandingkan dengan PSNR/selisih piksel, bukan kesamaan bit.
//! Shading GPU per-piksel; CPU per-muka (smooth per-vertex), jadi
//! highlight specular/PBR GPU lebih halus dari CPU pada segitiga besar.
//!
//! Jalur CPU lama tetap backend alternatif utuh, bukan penambal:
//! `render` di modul ini tidak pernah memanggil rasterizer CPU.
//!
//! Backend wgpu yang dipakai hanya yang primer: Linux Vulkan
//! (wajib; error jelas bila ICD Vulkan tidak ada), macOS Metal,
//! Windows DX12/Vulkan. GLES/GL sengaja dikeluarkan — di Colab
//! Tesla T4 backend GLES terpilih diam-diam dan GLSL-nya menolak
//! textureLoad depth. Depth untuk outline kini ditulis fragmen
//! opak ke attachment warna RGBA8 terpaket 24-bit (MRT), jadi
//! shader post portabel bahkan bila suatu saat GL diaktifkan.

use crate::scene3d::*;
use crate::tiny_skia::{Color, Pixmap};
use std::time::Instant;

/// Info adapter yang benar-benar dipakai (untuk label jujur:
/// GPU asli vs software seperti llvmpipe/lavapipe).
#[derive(Clone, Debug)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
}

impl GpuAdapterInfo {
    /// Heuristik label software renderer (llvmpipe/lavapipe/SwiftShader
    /// /WARP): bukti pipeline jalan, bukan bukti GPU asli.
    pub fn is_software(&self) -> bool {
        let n = self.name.to_lowercase();
        self.device_type == "Cpu"
            || n.contains("llvmpipe")
            || n.contains("lavapipe")
            || n.contains("swiftshader")
            || n.contains("warp")
            || n.contains("software")
    }
}

/// Hasil satu frame GPU.
pub struct GpuFrame {
    pub pixmap: Pixmap,
    pub adapter: GpuAdapterInfo,
    pub triangles: usize,
    pub draw_calls: usize,
    /// Waktu dinding submit+readback frame ini (ms). Termasuk baca
    /// balik piksel ke CPU; render murni tanpa readback lebih cepat.
    pub ms: f64,
}

/// Daftar cakupan fitur GPU v0.8 — satu per satu, untuk laporan
/// paritas. Semua `true` berarti terimplementasi di shader/pipeline
/// GPU modul ini (bukan fallback CPU).
pub fn gpu_feature_coverage() -> &'static [(&'static str, bool)] {
    &[
        ("mesh segitiga + depth", true),
        ("tekstur gambar + mip chain", true),
        ("tekstur prosedural Checker/Brick/Stripes/Noise", true),
        ("billboard SoftDisc / partikel VFX", true),
        ("material specular Blinn-Phong", true),
        ("smooth shading per-vertex", true),
        ("PBR roughness/metalness GGX+Fresnel+hemisferik", true),
        ("rim light fresnel", true),
        ("point lights (maks 8)", true),
        ("shadow-map PCF 3x3", true),
        ("fog jarak", true),
        ("outline siluet dari depth", true),
        ("rig artikulasi (pose CPU, geometri GPU)", true),
        ("kamera sinematik dolly/shake/dolly-zoom", true),
        ("pass Final/Clay/Wire", true),
        ("FXAA-lite", true),
        ("SSAA downscale", true),
        ("transparansi premultiplied terurut", true),
    ]
}

const MAX_POINT_LIGHTS: usize = 8;
/// Float per vertex: pos3 normal3 color4 uv2 local3 mat0(4) mat1(4) mat2(4).
const VERT_FLOATS: usize = 27;

struct DrawRange {
    start: u32,
    count: u32,
    texture: Option<usize>,
    transparent: bool,
    billboard: bool,
}

struct BuiltScene {
    vertices: Vec<f32>,
    ranges: Vec<DrawRange>,
    /// (pixmap mip chain) per tekstur gambar unik.
    textures: Vec<Vec<Pixmap>>,
    triangles: usize,
}

fn tex_kind(t: Texture3D) -> f32 {
    match t {
        Texture3D::None => 0.0,
        Texture3D::Checker => 1.0,
        Texture3D::Brick => 2.0,
        Texture3D::Stripes => 3.0,
        Texture3D::Noise => 4.0,
        Texture3D::SoftDisc => 5.0,
    }
}

/// Bangun triangle soup dunia dari API scene yang sama persis dengan
/// CPU: transform, billboard menghadap kamera, warna muka × tint,
/// normal muka atau smooth per-vertex, material/PBR per objek.
/// Urutan: opak dulu (depan-ke-belakang per centroid objek untuk
/// early-z), transparan terakhir belakang-ke-depan.
fn build_scene(scene: &Scene3D, objects: &[StyledObject3D], quality: &Quality3D) -> BuiltScene {
    let cam = &scene.camera;
    let cam_forward = (cam.target - cam.position).normalize();
    let cam_right = cam_forward.cross(cam.up).normalize();
    let cam_up = cam_right.cross(cam_forward);
    let clay = quality.pass != RenderPass3D::Final;

    // Kunci urut per objek: jarak centroid mesh ke kamera.
    let mut order: Vec<(bool, f32, usize)> = objects
        .iter()
        .enumerate()
        .map(|(i, so)| {
            let c = so.object.transform.position;
            let d = (c - cam.position).length();
            let alpha = so.object.tint.alpha()
                * so.object.mesh.face_colors.iter().map(|c| c.alpha()).fold(1.0f32, f32::min);
            (alpha < 0.999, d, i)
        })
        .collect();
    order.sort_by(|a, b| {
        a.0.cmp(&b.0).then(if a.0 {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        } else {
            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let mut vertices: Vec<f32> = Vec::new();
    let mut ranges: Vec<DrawRange> = Vec::new();
    let mut textures: Vec<Vec<Pixmap>> = Vec::new();
    let mut tex_keys: Vec<*const ()> = Vec::new();
    let mut triangles = 0usize;

    for &(transparent, _, oi) in &order {
        let so = &objects[oi];
        let obj = &so.object;
        let mesh = obj.mesh;
        // Tekstur gambar unik per pointer (mip chain utuh).
        let texture = if clay {
            None
        } else if let Some(t) = so.texture {
            let key = t as *const TextureImage as *const ();
            Some(match tex_keys.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    tex_keys.push(key);
                    textures.push(t.levels().to_vec());
                    textures.len() - 1
                }
            })
        } else if let Some(p) = so.texture_image {
            let key = p as *const Pixmap as *const ();
            Some(match tex_keys.iter().position(|k| *k == key) {
                Some(i) => i,
                None => {
                    tex_keys.push(key);
                    textures.push(vec![p.clone()]);
                    textures.len() - 1
                }
            })
        } else {
            None
        };

        let start = (vertices.len() / VERT_FLOATS) as u32;
        let model = obj.transform.matrix();
        let world: Vec<Vec3> = if so.billboard {
            let (sx, sy) = (obj.transform.scale.x, obj.transform.scale.y);
            mesh.positions
                .iter()
                .map(|p| obj.transform.position + cam_right * (p.x * sx) + cam_up * (p.y * sy))
                .collect()
        } else {
            mesh.positions.iter().map(|p| model.transform_point(*p)).collect()
        };
        let smooth = so.material.smooth
            && mesh.normals.len() == mesh.positions.len()
            && !so.billboard;
        let material = if clay {
            Material3D { smooth: so.material.smooth, ..Default::default() }
        } else {
            so.material
        };
        let emissive = if clay { 0.0 } else { obj.emissive };
        let (rough, metal, has_pbr) = match (clay, so.pbr) {
            (false, Some(p)) => (p.roughness, p.metalness, 1.0),
            _ => (1.0, 0.0, 0.0),
        };

        for (ti, tri) in mesh.indices.iter().enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= world.len() || i1 >= world.len() || i2 >= world.len() {
                continue;
            }
            let (w0, w1, w2) = (world[i0], world[i1], world[i2]);
            if !w0.is_finite() || !w1.is_finite() || !w2.is_finite() {
                continue;
            }
            let n_raw = (w1 - w0).cross(w2 - w0);
            if n_raw.length() < 1e-12 {
                continue;
            }
            let face_n = n_raw.normalize();
            let (base, tint) = if clay {
                let a = mesh.face_colors.get(ti).map(|c| c.alpha()).unwrap_or(1.0)
                    * obj.tint.alpha();
                (
                    Color::from_rgba(0.80, 0.78, 0.74, a).unwrap_or(crate::rgb(204, 199, 189)),
                    crate::rgb(255, 255, 255),
                )
            } else {
                (
                    mesh.face_colors.get(ti).copied().unwrap_or(crate::rgb(255, 255, 255)),
                    obj.tint,
                )
            };
            let alpha = base.alpha() * tint.alpha();
            if alpha <= 0.001 {
                continue;
            }
            triangles += 1;
            for &i in &[i0, i1, i2] {
                let n = if smooth {
                    let n = model.transform_dir(mesh.normals[i]).normalize();
                    if n == Vec3::ZERO { face_n } else { n }
                } else if so.billboard {
                    cam_forward * -1.0
                } else {
                    face_n
                };
                let uv = mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                let local = mesh.positions[i];
                vertices.extend_from_slice(&[
                    world[i].x, world[i].y, world[i].z,
                    n.x, n.y, n.z,
                    base.red() * tint.red(),
                    base.green() * tint.green(),
                    base.blue() * tint.blue(),
                    alpha,
                    uv[0], uv[1],
                    local.x, local.y, local.z,
                    emissive, material.specular, material.shininess, tex_kind(material.texture),
                    material.texture_scale, material.texture_strength, rough, metal,
                    has_pbr, if texture.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0,
                ]);
            }
        }
        let count = (vertices.len() / VERT_FLOATS) as u32 - start;
        if count > 0 {
            // Gabung range berurutan bertekstur+transparansi sama.
            if let Some(last) = ranges.last_mut() {
                if last.texture == texture
                    && last.transparent == transparent
                    && last.billboard == so.billboard
                    && last.start + last.count == start
                {
                    last.count += count;
                    continue;
                }
            }
            ranges.push(DrawRange { start, count, texture, transparent, billboard: so.billboard });
        }
    }
    BuiltScene { vertices, ranges, textures, triangles }
}

/// Matriks view-projection gaya wgpu (clip z 0..1) dari kamera yang
/// sama dengan CPU. Row-major Mat4 -> kolom WGSL ditranspos saat upload.
fn view_proj(scene: &Scene3D, aspect: f32) -> Mat4 {
    let cam = &scene.camera;
    let view = Mat4::look_at(cam.position, cam.target, cam.up);
    let f = 1.0 / (cam.fov_y_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
    let (n, fa) = (cam.near.max(1e-3), cam.far.max(cam.near + 1e-3));
    // Perspektif wgpu/WebGPU: z_ndc 0..1.
    let proj = Mat4([
        f / aspect.max(1e-4), 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, fa / (n - fa), fa * n / (n - fa),
        0.0, 0.0, -1.0, 0.0,
    ]);
    proj.mul(view)
}

/// Matriks shadow ortho: sama persis penempatan CPU (eye di
/// target + arah cahaya * extent*2.5, kotak extent), z 0..1 wgpu.
fn shadow_view_proj(scene: &Scene3D, cfg: &Shadow3D) -> (Mat4, f32) {
    let center = scene.camera.target;
    let dir = scene.light.direction.normalize();
    let dist = cfg.extent * 2.5;
    let eye = center + dir * dist;
    let view = Mat4::look_at(eye, center, Vec3::Y);
    let e = cfg.extent.max(0.01);
    let (n, fa) = ((dist - e * 2.0).max(0.01), dist + e * 2.0);
    let proj = Mat4([
        1.0 / e, 0.0, 0.0, 0.0,
        0.0, 1.0 / e, 0.0, 0.0,
        0.0, 0.0, 1.0 / (n - fa), n / (n - fa),
        0.0, 0.0, 0.0, 1.0,
    ]);
    (proj.mul(view), cfg.bias / (fa - n))
}

fn push_mat4(out: &mut Vec<f32>, m: Mat4) {
    // Transpos row-major -> column-major WGSL.
    for c in 0..4 {
        for r in 0..4 {
            out.push(m.0[r * 4 + c]);
        }
    }
}

fn uniform_data(
    scene: &Scene3D,
    quality: &Quality3D,
    aspect: f32,
    shadow: Option<(&Shadow3D, Mat4, f32)>,
) -> Vec<f32> {
    let clay = quality.pass != RenderPass3D::Final;
    let pass = match quality.pass {
        RenderPass3D::Final => 0.0,
        RenderPass3D::Clay => 1.0,
        RenderPass3D::Wire => 2.0,
    };
    let mut u: Vec<f32> = Vec::with_capacity(136);
    push_mat4(&mut u, view_proj(scene, aspect));
    let cam = &scene.camera;
    u.extend_from_slice(&[cam.position.x, cam.position.y, cam.position.z, pass]);
    let ld = scene.light.direction.normalize();
    u.extend_from_slice(&[ld.x, ld.y, ld.z, scene.light.ambient.clamp(0.0, 1.0)]);
    let lc = scene.light.color;
    u.extend_from_slice(&[lc.red(), lc.green(), lc.blue(), if scene.fog.is_some() { 1.0 } else { 0.0 }]);
    let (fog_c, fog_s, fog_e) = match &scene.fog {
        Some(f) => (f.color, f.start, f.end),
        None => (crate::rgb(0, 0, 0), 0.0, 1.0),
    };
    u.extend_from_slice(&[fog_c.red(), fog_c.green(), fog_c.blue(), fog_s]);
    let (hemi_on, sky, ground) = match quality.hemisphere {
        Some((s, g)) => (1.0, s, g),
        None => (0.0, crate::rgb(0, 0, 0), crate::rgb(0, 0, 0)),
    };
    let rim = if clay { None } else { quality.rim_light };
    u.extend_from_slice(&[
        fog_e,
        hemi_on,
        rim.map(|r| r.strength.max(0.0)).unwrap_or(0.0),
        rim.map(|r| r.power.max(0.5)).unwrap_or(2.0),
    ]);
    u.extend_from_slice(&[sky.red(), sky.green(), sky.blue(), if shadow.is_some() { 1.0 } else { 0.0 }]);
    u.extend_from_slice(&[
        ground.red(),
        ground.green(),
        ground.blue(),
        shadow.map(|(c, _, _)| c.strength.clamp(0.0, 1.0)).unwrap_or(0.0),
    ]);
    let rim_dir = rim.map(|r| r.direction.normalize()).unwrap_or(Vec3::new(0.0, 0.0, -1.0));
    u.extend_from_slice(&[rim_dir.x, rim_dir.y, rim_dir.z, shadow.map(|(_, _, b)| b).unwrap_or(0.0)]);
    let rim_c = rim.map(|r| r.color).unwrap_or(crate::rgb(0, 0, 0));
    let points: &[PointLight3D] = if clay { &[] } else { &quality.point_lights };
    u.extend_from_slice(&[
        rim_c.red(),
        rim_c.green(),
        rim_c.blue(),
        points.len().min(MAX_POINT_LIGHTS) as f32,
    ]);
    match shadow {
        Some((_, m, _)) => push_mat4(&mut u, m),
        None => push_mat4(&mut u, Mat4::identity()),
    }
    let shadow_size = shadow.map(|(c, _, _)| c.size.clamp(128, 2048) as f32).unwrap_or(1024.0);
    u.extend_from_slice(&[1.0 / shadow_size, 0.0, 0.0, 0.0]);
    for i in 0..MAX_POINT_LIGHTS {
        if let Some(pl) = points.get(i) {
            u.extend_from_slice(&[pl.position.x, pl.position.y, pl.position.z, pl.radius.max(0.01)]);
            u.extend_from_slice(&[pl.color.red(), pl.color.green(), pl.color.blue(), pl.intensity]);
        } else {
            u.extend_from_slice(&[0.0; 8]);
        }
    }
    debug_assert_eq!(u.len(), 136);
    u
}

const SHADER: &str = r#"
struct PointLight { pos: vec4<f32>, color: vec4<f32> }
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,       // xyz, pass
    light_dir: vec4<f32>,     // xyz, ambient
    light_color: vec4<f32>,   // rgb, fog_enabled
    fog_color: vec4<f32>,     // rgb, fog_start
    fog_end: vec4<f32>,       // fog_end, hemi_on, rim_strength, rim_power
    hemi_sky: vec4<f32>,      // rgb, shadow_enabled
    hemi_ground: vec4<f32>,   // rgb, shadow_strength
    rim_dir: vec4<f32>,       // xyz, shadow_bias_ndc
    rim_color: vec4<f32>,     // rgb, point_count
    shadow_vp: mat4x4<f32>,
    shadow_params: vec4<f32>, // texel, -, -, -
    points: array<PointLight, 8>,
}
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(0) var img_tex: texture_2d<f32>;
@group(1) @binding(1) var img_samp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) local: vec3<f32>,
    @location(5) mat0: vec4<f32>, // emissive, specular, shininess, tex_kind
    @location(6) mat1: vec4<f32>, // tex_scale, tex_strength, rough, metal
    @location(7) mat2: vec4<f32>, // has_pbr, has_image, -, -
}
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) local: vec3<f32>,
    @location(5) mat0: vec4<f32>,
    @location(6) mat1: vec4<f32>,
    @location(7) mat2: vec4<f32>,
}
@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.world = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    out.uv = in.uv;
    out.local = in.local;
    out.mat0 = in.mat0;
    out.mat1 = in.mat1;
    out.mat2 = in.mat2;
    return out;
}
@vertex
fn vs_shadow(in: VsIn) -> @builtin(position) vec4<f32> {
    return u.shadow_vp * vec4<f32>(in.pos, 1.0);
}

fn hash_cell(x: i32, y: i32, z: i32) -> f32 {
    var h = (x * 374761393) ^ (y * 668265263) ^ (z * 1274126177);
    h = (h ^ (h >> 13)) * 1103515245;
    return f32((h ^ (h >> 16)) & 0xffff) / 65535.0;
}
fn pattern(kind: f32, uv: vec2<f32>) -> f32 {
    let k = i32(kind + 0.5);
    if (k == 1) { // Checker
        let s = i32(floor(uv.x)) + i32(floor(uv.y));
        if ((s & 1) == 0) { return 1.0; } return 0.72;
    }
    if (k == 2) { // Brick
        let row = floor(uv.y);
        var uu = uv.x;
        if ((i32(row) & 1) != 0) { uu = uu + 0.5; }
        if (fract(uu) < 0.06 || fract(uv.y) < 0.10) { return 0.55; }
        return 0.96;
    }
    if (k == 3) { // Stripes
        if (fract(uv.x) < 0.5) { return 1.0; } return 0.78;
    }
    if (k == 4) { // Noise
        return 0.82 + 0.30 * hash_cell(i32(floor(uv.x)), i32(floor(uv.y)), 13);
    }
    return 1.0;
}
fn pattern_uv(kind: f32, scale: f32, world: vec3<f32>, local: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    if (i32(kind + 0.5) == 5) { return local.xy; } // SoftDisc
    var uv: vec2<f32>;
    let an = abs(n);
    if (an.x >= an.y && an.x >= an.z) { uv = vec2<f32>(world.z, world.y); }
    else if (an.y >= an.z) { uv = vec2<f32>(world.x, world.z); }
    else { uv = vec2<f32>(world.x, world.y); }
    return uv * scale;
}
fn shadow_factor(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (u.hemi_sky.w < 0.5) { return 1.0; }
    let p = world + normal * 0.06;
    let clip = u.shadow_vp * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 1.0; }
    let ref_depth = ndc.z - u.rim_dir.w;
    let texel = u.shadow_params.x;
    var lit = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            lit = lit + textureSampleCompare(
                shadow_tex, shadow_samp,
                uv + vec2<f32>(f32(dx) * texel, f32(dy) * texel), ref_depth);
        }
    }
    let strength = u.hemi_ground.w;
    return 1.0 - strength * (9.0 - lit) / 9.0;
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) depth_packed: vec4<f32>,
}
// Depth 0..1 dipaket 24-bit ke RGB attachment warna biasa, supaya
// pass post tidak perlu textureLoad pada depth texture (ditolak
// GLSL/GLES). Attachment ini hanya ditulis fragmen opak.
fn pack_depth(d: f32) -> vec4<f32> {
    let scaled = clamp(d, 0.0, 1.0) * 16777215.0;
    let r = floor(scaled / 65536.0);
    let g = floor((scaled - r * 65536.0) / 256.0);
    let b = scaled - r * 65536.0 - g * 256.0;
    return vec4<f32>(r, g, b, 255.0) / 255.0;
}
@fragment
fn fs_main(in: VsOut) -> FsOut {
    let pass_mode = u.cam_pos.w;
    var normal = normalize(in.normal);
    // Dua sisi: muka belakang (cull mati / billboard) dibalik seperti CPU.
    let view_dir = normalize(u.cam_pos.xyz - in.world);
    if (dot(normal, view_dir) < 0.0) { normal = -normal; }
    let base = in.color.rgb;
    var alpha = in.color.a;
    let emissive = in.mat0.x;
    let light_dir = normalize(u.light_dir.xyz);
    let ambient = u.light_dir.w;
    let diffuse = max(dot(normal, light_dir), 0.0);
    let lc = u.light_color.rgb;
    var amb = vec3<f32>(ambient);
    if (u.fog_end.y > 0.5) {
        let t = normal.y * 0.5 + 0.5;
        amb = mix(u.hemi_ground.rgb, u.hemi_sky.rgb, t) * ambient;
    }
    let has_pbr = in.mat2.x > 0.5;
    let metal = select(0.0, in.mat1.w, has_pbr);
    let diffuse_scale = 1.0 - metal * 0.85;
    let kd = (1.0 - ambient) * diffuse * diffuse_scale;
    var rgb = base * ((amb * diffuse_scale + lc * kd) * (1.0 - emissive) + emissive);
    // Point lights
    let n_points = i32(u.rim_color.w + 0.5);
    for (var i = 0; i < 8; i = i + 1) {
        if (i >= n_points) { break; }
        let pl = u.points[i];
        let to_light = pl.pos.xyz - in.world;
        let dist = max(length(to_light), 1e-4);
        let atten = pl.color.w / (1.0 + pow(dist / max(pl.pos.w, 0.01), 2.0));
        let diff = max(dot(normal, to_light / dist), 0.0) * atten
            * (1.0 - emissive) * diffuse_scale;
        rgb = rgb + base * pl.color.rgb * diff;
    }
    // Rim light fresnel
    if (u.fog_end.z > 0.0) {
        let fres = pow(clamp(1.0 - abs(dot(normal, view_dir)), 0.0, 1.0), u.fog_end.w);
        let facing = max(dot(normal, normalize(u.rim_dir.xyz)), 0.0);
        rgb = rgb + u.rim_color.rgb * (fres * facing * u.fog_end.z * (1.0 - emissive));
    }
    if (has_pbr) {
        let rough = in.mat1.z;
        let ndv = max(dot(normal, view_dir), 0.0);
        let ndl = diffuse;
        if (ndl > 0.0 && ndv > 0.0) {
            let half = normalize(light_dir + view_dir);
            let ndh = max(dot(normal, half), 0.0);
            let vdh = max(dot(view_dir, half), 0.0);
            let alpha_r = max(rough * rough, 0.001);
            let alpha2 = alpha_r * alpha_r;
            let denom = ndh * ndh * (alpha2 - 1.0) + 1.0;
            let d_ggx = alpha2 / (3.14159265 * denom * denom);
            let k = alpha_r * 0.5;
            let g_smith = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
            let fres5 = pow(1.0 - vdh, 5.0);
            let f0 = vec3<f32>(0.04) + (base - vec3<f32>(0.04)) * metal;
            var spec = d_ggx * g_smith / max(4.0 * ndv * ndl, 1e-4) * ndl * (1.0 - emissive);
            spec = spec / (1.0 + spec * 0.35);
            rgb = rgb + lc * spec * (f0 + (vec3<f32>(1.0) - f0) * fres5);
        }
        if (u.fog_end.y > 0.5) {
            let refl = reflect(-view_dir, normal);
            let t = refl.y * 0.5 + 0.5;
            let env = mix(u.hemi_ground.rgb, u.hemi_sky.rgb, t);
            let fres = 0.04 + 0.96 * pow(1.0 - max(dot(normal, view_dir), 0.0), 5.0);
            let k = fres * (1.0 - rough * 0.75) * (0.25 + metal * 0.75)
                * ambient * 1.6 * (1.0 - emissive);
            rgb = rgb + env * k * max(vec3<f32>(0.04) + (base - vec3<f32>(0.04)) * metal,
                                      vec3<f32>(0.04)) * 4.0;
        }
    } else if (in.mat0.y > 0.001 && diffuse > 0.0) {
        let half = normalize(light_dir + view_dir);
        let spec = pow(max(dot(normal, half), 0.0), in.mat0.z)
            * in.mat0.y * (1.0 - emissive);
        rgb = rgb + lc * spec;
    }
    // Tekstur gambar (UV OBJ v bawah=0 -> gambar atas=0)
    if (in.mat2.y > 0.5) {
        let img = textureSample(img_tex, img_samp, vec2<f32>(in.uv.x, 1.0 - in.uv.y));
        rgb = rgb * img.rgb;
    }
    // Fog jarak pandang
    if (u.light_color.w > 0.5) {
        let dist = length(u.cam_pos.xyz - in.world);
        var ft = clamp((dist - u.fog_color.w)
            / max(u.fog_end.x - u.fog_color.w, 1e-4), 0.0, 1.0);
        ft = ft * ft * (3.0 - 2.0 * ft);
        rgb = rgb + (u.fog_color.rgb - rgb) * ft;
    }
    // Pola prosedural / SoftDisc
    let kind = i32(in.mat0.w + 0.5);
    if (kind != 0) {
        let puv = pattern_uv(in.mat0.w, in.mat1.x, in.world, in.local, normal);
        if (kind == 5) {
            let r2 = pow(puv.x * 2.0, 2.0) + pow(puv.y * 2.0, 2.0);
            if (r2 >= 1.0) { discard; }
            let aa = 1.0 - r2;
            alpha = alpha * (aa * aa * (3.0 - 2.0 * aa));
        } else {
            let m0 = pattern(in.mat0.w, puv);
            let m = 1.0 - (1.0 - m0) * clamp(in.mat1.y, 0.0, 1.0);
            rgb = rgb * m;
        }
    }
    // Shadow-map PCF (pass clay/wire tetap menerima bayangan, CPU sama)
    rgb = rgb * shadow_factor(in.world, normal);
    if (pass_mode > 1.5) { rgb = rgb * vec3<f32>(0.45, 0.45, 0.5); } // Wire: clay gelap
    if (alpha <= 0.001) { discard; }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    // Premultiplied keluar, sama seperti Pixmap CPU.
    var out: FsOut;
    out.color = vec4<f32>(rgb * alpha, alpha);
    out.depth_packed = pack_depth(in.clip.z);
    return out;
}

@fragment
fn fs_wire(in: VsOut) -> FsOut {
    // Tepi wireframe oranye ala CPU (240,180,110), alpha muka dipertahankan.
    if (in.color.a < 0.5) { discard; }
    var out: FsOut;
    out.color = vec4<f32>(vec3<f32>(240.0, 180.0, 110.0) / 255.0, 1.0);
    out.depth_packed = pack_depth(in.clip.z);
    return out;
}
"#;

const POST_SHADER: &str = r#"
struct PostUniforms {
    params: vec4<f32>, // outline, fxaa, ssaa, -
    size: vec4<f32>,   // src_w, src_h, dst_w, dst_h
}
@group(0) @binding(0) var<uniform> pu: PostUniforms;
@group(0) @binding(1) var color_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>; // depth terpaket 24-bit (MRT)
@group(0) @binding(3) var samp: sampler;

struct PostOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@vertex
fn vs_post(@builtin(vertex_index) idx: u32) -> PostOut {
    var out: PostOut;
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32(idx >> 1u) * 4 - 1);
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}
fn unpack_depth(c: vec4<f32>) -> f32 {
    let v = round(c.rgb * 255.0);
    return (v.r * 65536.0 + v.g * 256.0 + v.b) / 16777215.0;
}
fn lum(c: vec4<f32>) -> f32 {
    return (c.r * 77.0 + c.g * 150.0 + c.b * 29.0) / 256.0;
}
@fragment
fn fs_post(in: PostOut) -> @location(0) vec4<f32> {
    let src_size = pu.size.xy;
    let texel = vec2<f32>(1.0) / src_size;
    var c = textureSample(color_tex, samp, in.uv);
    // FXAA-lite CPU: range luminansi tetangga >= 24/255 -> campur
    // rata-rata pasangan arah gradien dominan (2:1 dengan pusat).
    if (pu.params.y > 0.5) {
        let l = textureSample(color_tex, samp, in.uv + vec2<f32>(-texel.x, 0.0));
        let r = textureSample(color_tex, samp, in.uv + vec2<f32>(texel.x, 0.0));
        let up = textureSample(color_tex, samp, in.uv + vec2<f32>(0.0, -texel.y));
        let dn = textureSample(color_tex, samp, in.uv + vec2<f32>(0.0, texel.y));
        let cc = lum(c);
        let range = max(max(max(cc, lum(l)), lum(r)), max(lum(up), lum(dn)))
            - min(min(min(cc, lum(l)), lum(r)), min(lum(up), lum(dn)));
        if (range >= 24.0 / 255.0) {
            var avg: vec4<f32>;
            if (abs(lum(up) - lum(dn)) >= abs(lum(l) - lum(r))) {
                avg = (up + dn) * 0.5;
            } else {
                avg = (l + r) * 0.5;
            }
            c = (c * 2.0 + avg) / 3.0;
        }
    }
    // Outline siluet CPU: piksel opak yang tetangga kanan/bawahnya
    // transparan atau jauh lebih jauh (inv_w lebih kecil) digelapkan.
    // Depth GPU 0..1: inv_w sebanding 1/z; bandingkan terbalik.
    if (pu.params.x > 0.001 && c.a > 0.0) {
        let px = vec2<i32>(in.uv * src_size);
        let max_px = vec2<i32>(src_size) - vec2<i32>(1);
        let d = unpack_depth(textureLoad(depth_tex, min(px, max_px), 0));
        let inv_w = 1.0 - d;
        let thresh = inv_w * 0.9174 - 0.0018;
        var edge = false;
        let rx = px + vec2<i32>(1, 0);
        let by = px + vec2<i32>(0, 1);
        if (rx.x > max_px.x) { edge = true; }
        else {
            let ca = textureLoad(color_tex, rx, 0).a;
            let dd = 1.0 - unpack_depth(textureLoad(depth_tex, rx, 0));
            if (ca == 0.0 || dd < thresh) { edge = true; }
        }
        if (by.y > max_px.y) { edge = true; }
        else {
            let ca = textureLoad(color_tex, by, 0).a;
            let dd = 1.0 - unpack_depth(textureLoad(depth_tex, by, 0));
            if (ca == 0.0 || dd < thresh) { edge = true; }
        }
        if (edge) {
            let keep = 1.0 - pu.params.x;
            c = vec4<f32>(c.rgb * keep, c.a);
        }
    }
    return c;
}
"#;

/// Renderer GPU headless: device/queue/pipeline dibuat sekali,
/// `render` per frame. Aman dipakai berulang untuk video.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: GpuAdapterInfo,
    pipeline_opaque: wgpu::RenderPipeline,
    pipeline_opaque_nocull: wgpu::RenderPipeline,
    pipeline_transparent: wgpu::RenderPipeline,
    pipeline_transparent_nocull: wgpu::RenderPipeline,
    pipeline_wire: wgpu::RenderPipeline,
    pipeline_shadow: wgpu::RenderPipeline,
    pipeline_post: wgpu::RenderPipeline,
    bind_layout_main: wgpu::BindGroupLayout,
    bind_layout_img: wgpu::BindGroupLayout,
    bind_layout_post: wgpu::BindGroupLayout,
    sampler_img: wgpu::Sampler,
    sampler_shadow: wgpu::Sampler,
    sampler_post: wgpu::Sampler,
    dummy_texture_view: wgpu::TextureView,
    dummy_shadow: wgpu::Texture,
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    use wgpu::VertexFormat::*;
    wgpu::VertexBufferLayout {
        array_stride: (VERT_FLOATS * 4) as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute { offset: 0, shader_location: 0, format: Float32x3 },
            wgpu::VertexAttribute { offset: 12, shader_location: 1, format: Float32x3 },
            wgpu::VertexAttribute { offset: 24, shader_location: 2, format: Float32x4 },
            wgpu::VertexAttribute { offset: 40, shader_location: 3, format: Float32x2 },
            wgpu::VertexAttribute { offset: 48, shader_location: 4, format: Float32x3 },
            wgpu::VertexAttribute { offset: 60, shader_location: 5, format: Float32x4 },
            wgpu::VertexAttribute { offset: 76, shader_location: 6, format: Float32x4 },
            wgpu::VertexAttribute { offset: 92, shader_location: 7, format: Float32x4 },
        ],
    }
}

impl GpuRenderer {
    /// Minta adapter performa tinggi (GPU asli bila ada; software
    /// renderer bila hanya itu yang tersedia — label di `adapter()`).
    pub fn new() -> Result<Self, String> {
        // Backend primer saja, TANPA GLES/GL: di Colab T4 (27 Dec)
        // Backends::all() memilih GLES dan pipeline post panic karena
        // GLSL menolak textureLoad depth. Linux wajib Vulkan (error
        // jelas bila ICD tidak ada), macOS Metal, Windows DX12/Vulkan.
        #[cfg(target_os = "linux")]
        let backends = wgpu::Backends::VULKAN;
        #[cfg(target_os = "macos")]
        let backends = wgpu::Backends::METAL;
        #[cfg(target_os = "windows")]
        let backends = wgpu::Backends::DX12 | wgpu::Backends::VULKAN;
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        let backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| {
            "tidak ada adapter pada backend primer (Linux: Vulkan wajib — periksa ICD Vulkan/driver GPU; macOS: Metal; Windows: DX12/Vulkan). GLES/GL sengaja tidak dipakai".to_string()
        })?;
        let info = adapter.get_info();
        let adapter_info = GpuAdapterInfo {
            name: info.name.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vox-engine gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))
        .map_err(|e| format!("request_device gagal: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vox gpu scene"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vox gpu post"),
            source: wgpu::ShaderSource::Wgsl(POST_SHADER.into()),
        });

        let bind_layout_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox main"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let bind_layout_img = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox img"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_layout_post = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vox post"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vox scene layout"),
            bind_group_layouts: &[&bind_layout_main, &bind_layout_img],
            push_constant_ranges: &[],
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vox post layout"),
            bind_group_layouts: &[&bind_layout_post],
            push_constant_ranges: &[],
        });

        let premul_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let make_pipeline = |label: &str,
                             fragment: Option<&str>,
                             topology: wgpu::PrimitiveTopology,
                             cull: Option<wgpu::Face>,
                             blend: Option<wgpu::BlendState>,
                             depth_write: bool,
                             depth_compare: wgpu::CompareFunction,
                             color: bool,
                             depth_packed_write: bool| {
            let targets = [
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend,
                    write_mask: if color { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() },
                }),
                // Depth terpaket untuk outline post; hanya opak menulis.
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: if depth_packed_write {
                        wgpu::ColorWrites::ALL
                    } else {
                        wgpu::ColorWrites::empty()
                    },
                }),
            ];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: if fragment.is_none() { "vs_shadow" } else { "vs_main" },
                    compilation_options: Default::default(),
                    buffers: &[vertex_layout()],
                },
                fragment: fragment.map(|entry| wgpu::FragmentState {
                    module: &shader,
                    entry_point: entry,
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: depth_write,
                    depth_compare,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let pipeline_opaque = make_pipeline(
            "vox opaque", Some("fs_main"), wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::Face::Back), None, true, wgpu::CompareFunction::Less, true, true,
        );
        let pipeline_opaque_nocull = make_pipeline(
            "vox opaque nocull", Some("fs_main"), wgpu::PrimitiveTopology::TriangleList,
            None, None, true, wgpu::CompareFunction::Less, true, true,
        );
        let pipeline_transparent = make_pipeline(
            "vox transparent", Some("fs_main"), wgpu::PrimitiveTopology::TriangleList,
            Some(wgpu::Face::Back), Some(premul_blend), false, wgpu::CompareFunction::LessEqual, true, false,
        );
        let pipeline_transparent_nocull = make_pipeline(
            "vox transparent nocull", Some("fs_main"), wgpu::PrimitiveTopology::TriangleList,
            None, Some(premul_blend), false, wgpu::CompareFunction::LessEqual, true, false,
        );
        let pipeline_wire = make_pipeline(
            "vox wire", Some("fs_wire"), wgpu::PrimitiveTopology::LineList,
            None, None, false, wgpu::CompareFunction::LessEqual, true, false,
        );
        let pipeline_shadow = make_pipeline(
            "vox shadow", None, wgpu::PrimitiveTopology::TriangleList,
            None, None, true, wgpu::CompareFunction::Less, false, false,
        );
        let pipeline_post = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vox post"),
            layout: Some(&post_layout),
            vertex: wgpu::VertexState {
                module: &post_shader,
                entry_point: "vs_post",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_shader,
                entry_point: "fs_post",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let sampler_img = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vox img sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_shadow = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vox shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let sampler_post = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vox post sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Tekstur dummy 1x1 putih + depth dummy agar bind group selalu sah.
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox dummy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &dummy,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let dummy_texture_view = dummy.create_view(&Default::default());
        let dummy_shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox dummy shadow"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        

        Ok(Self {
            device,
            queue,
            adapter: adapter_info,
            pipeline_opaque,
            pipeline_opaque_nocull,
            pipeline_transparent,
            pipeline_transparent_nocull,
            pipeline_wire,
            pipeline_shadow,
            pipeline_post,
            bind_layout_main,
            bind_layout_img,
            bind_layout_post,
            sampler_img,
            sampler_shadow,
            sampler_post,
            dummy_texture_view,
            dummy_shadow,
        })
    }

    pub fn adapter(&self) -> &GpuAdapterInfo {
        &self.adapter
    }

    fn upload_texture(&self, levels: &[Pixmap]) -> wgpu::TextureView {
        let base = &levels[0];
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox image texture"),
            size: wgpu::Extent3d {
                width: base.width().max(1),
                height: base.height().max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (level, pm) in levels.iter().enumerate() {
            self.queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pm.data(),
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(pm.width() * 4),
                    rows_per_image: Some(pm.height()),
                },
                wgpu::Extent3d {
                    width: pm.width().max(1),
                    height: pm.height().max(1),
                    depth_or_array_layers: 1,
                },
            );
        }
        texture.create_view(&Default::default())
    }

    /// Render satu frame penuh di GPU (termasuk shadow + post
    /// outline/FXAA/SSAA), baca balik jadi `Pixmap` premultiplied
    /// seukuran `width × height` — bentuk hasil sama dengan CPU.
    pub fn render(
        &self,
        scene: &Scene3D,
        objects: &[StyledObject3D],
        quality: &Quality3D,
        width: u32,
        height: u32,
    ) -> Result<GpuFrame, String> {
        let started = Instant::now();
        let (width, height) = (width.max(1), height.max(1));
        let ssaa = scene.ssaa.clamp(1, 4);
        let (rw, rh) = (width * ssaa, height * ssaa);
        let built = build_scene(scene, objects, quality);

        // Shadow-map GPU (hanya opak melempar bayangan, sama CPU).
        let shadow_cfg = quality.shadows.as_ref();
        let shadow_vp_bias = shadow_cfg.map(|cfg| shadow_view_proj(scene, cfg));
        let uniform = uniform_data(
            scene,
            quality,
            rw as f32 / rh as f32,
            shadow_cfg.zip(shadow_vp_bias).map(|(c, (m, b))| (c, m, b)),
        );
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox uniforms"),
            size: (uniform.len() * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform_buf, 0, bytemuck::cast_slice(&uniform));

        let vertex_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox vertices"),
            size: (built.vertices.len().max(1) * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !built.vertices.is_empty() {
            self.queue
                .write_buffer(&vertex_buf, 0, bytemuck::cast_slice(&built.vertices));
        }

        let shadow_view = if let Some(cfg) = shadow_cfg {
            let size = cfg.size.clamp(128, 2048);
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vox shadow map"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            tex.create_view(&Default::default())
        } else {
            self.dummy_shadow.create_view(&Default::default())
        };

        let main_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox main bind"),
            layout: &self.bind_layout_main,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_shadow),
                },
            ],
        });
        // Bind group pass shadow: tekstur shadow tidak boleh sekaligus
        // dibaca (RESOURCE) dan ditulis (DEPTH_STENCIL_WRITE) dalam
        // satu pass, jadi pass shadow membaca dummy.
        let shadow_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox shadow bind"),
            layout: &self.bind_layout_main,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &self.dummy_shadow.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_shadow),
                },
            ],
        });
        let img_binds: Vec<wgpu::BindGroup> = built
            .textures
            .iter()
            .map(|levels| {
                let view = self.upload_texture(levels);
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vox img bind"),
                    layout: &self.bind_layout_img,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_img),
                        },
                    ],
                })
            })
            .collect();
        let dummy_img_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox img dummy bind"),
            layout: &self.bind_layout_img,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_img),
                },
            ],
        });

        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox color"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox depth"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());
        // Attachment warna kedua: depth terpaket 24-bit untuk outline
        // post (pengganti sampling depth texture, portabel ke GLSL).
        let depth_packed_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox depth packed"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_packed_view = depth_packed_tex.create_view(&Default::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("vox frame") });
        let mut draw_calls = 0usize;

        // Pass shadow: depth dari arah cahaya, hanya range opak.
        if shadow_cfg.is_some() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox shadow pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline_shadow);
            pass.set_bind_group(0, &shadow_bind, &[]);
            pass.set_bind_group(1, &dummy_img_bind, &[]);
            pass.set_vertex_buffer(0, vertex_buf.slice(..));
            for range in built.ranges.iter().filter(|r| !r.transparent) {
                pass.draw(range.start..range.start + range.count, 0..1);
                draw_calls += 1;
            }
        }

        // Pass scene utama.
        let bg = scene.background;
        {
            let clear = match bg {
                Some(c) => wgpu::Color {
                    r: (c.red() * c.alpha()) as f64,
                    g: (c.green() * c.alpha()) as f64,
                    b: (c.blue() * c.alpha()) as f64,
                    a: c.alpha() as f64,
                },
                None => wgpu::Color::TRANSPARENT,
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox scene pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &depth_packed_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            // Putih = depth terpaket 1.0 (terjauh).
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &main_bind, &[]);
            pass.set_vertex_buffer(0, vertex_buf.slice(..));
            let cull = scene.cull_backfaces;
            for range in &built.ranges {
                let pipeline = match (range.transparent, cull && !range.billboard) {
                    (false, true) => &self.pipeline_opaque,
                    (false, false) => &self.pipeline_opaque_nocull,
                    (true, true) => &self.pipeline_transparent,
                    (true, false) => &self.pipeline_transparent_nocull,
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(
                    1,
                    range.texture.map(|i| &img_binds[i]).unwrap_or(&dummy_img_bind),
                    &[],
                );
                pass.draw(range.start..range.start + range.count, 0..1);
                draw_calls += 1;
            }
            // Pass Wire: garis tepi di atas clay gelap (hidden-line
            // aproksimasi depth LessEqual, sama semangat CPU).
            if quality.pass == RenderPass3D::Wire {
                pass.set_pipeline(&self.pipeline_wire);
                pass.set_bind_group(1, &dummy_img_bind, &[]);
                // Garis dari segitiga yang sama: vertex buffer segitiga
                // dibaca LineList (pasangan berurutan) tidak memberi
                // semua tepi; bangun buffer garis terpisah di bawah.
                // (Diisi oleh wire_buf bila ada.)
                if let Some(wire) = &wire_buffer(self, &built) {
                    pass.set_vertex_buffer(0, wire.slice(..));
                    pass.draw(0..(built.triangles as u32 * 6), 0..1);
                    draw_calls += 1;
                }
            }
        }

        // Pass post: outline + FXAA + downscale SSAA ke ukuran akhir.
        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vox out"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());
        let post_uniform: [f32; 8] = [
            scene.outline.clamp(0.0, 1.0),
            if quality.fxaa { 1.0 } else { 0.0 },
            ssaa as f32,
            0.0,
            rw as f32,
            rh as f32,
            width as f32,
            height as f32,
        ];
        let post_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox post uniforms"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&post_buf, 0, bytemuck::cast_slice(&post_uniform));
        let post_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox post bind"),
            layout: &self.bind_layout_post,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: post_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_packed_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_post),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox post pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline_post);
            pass.set_bind_group(0, &post_bind, &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // Baca balik piksel (baris diratakan ke kelipatan 256).
        let bytes_per_row = (width * 4).div_ceil(256) * 256;
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox readback"),
            size: (bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &read_buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "readback GPU terputus".to_string())?
            .map_err(|e| format!("map readback gagal: {e:?}"))?;
        let mut pixmap = Pixmap::new(width, height).ok_or("pixmap hasil tidak valid")?;
        {
            let data = slice.get_mapped_range();
            for y in 0..height as usize {
                let src = &data[y * bytes_per_row as usize..y * bytes_per_row as usize + width as usize * 4];
                pixmap.data_mut()[y * width as usize * 4..(y + 1) * width as usize * 4]
                    .copy_from_slice(src);
            }
        }
        read_buf.unmap();

        Ok(GpuFrame {
            pixmap,
            adapter: self.adapter.clone(),
            triangles: built.triangles,
            draw_calls,
            ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Buffer garis tepi untuk pass Wire: 3 tepi per segitiga dari
/// triangle soup yang sama (atribut vertex identik).
fn wire_buffer(renderer: &GpuRenderer, built: &BuiltScene) -> Option<wgpu::Buffer> {
    if built.triangles == 0 {
        return None;
    }
    let mut lines: Vec<f32> = Vec::with_capacity(built.triangles * 6 * VERT_FLOATS);
    for tri in built.vertices.chunks_exact(VERT_FLOATS * 3) {
        for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            lines.extend_from_slice(&tri[a * VERT_FLOATS..(a + 1) * VERT_FLOATS]);
            lines.extend_from_slice(&tri[b * VERT_FLOATS..(b + 1) * VERT_FLOATS]);
        }
    }
    let buf = renderer.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vox wire lines"),
        size: (lines.len() * 4) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    renderer.queue.write_buffer(&buf, 0, bytemuck::cast_slice(&lines));
    Some(buf)
}

/// Jalan pintas satu frame: buat renderer lalu render. Untuk video
/// pakai `GpuRenderer` sekali dan `render` berulang.
pub fn render_scene3d_gpu(
    scene: &Scene3D,
    objects: &[StyledObject3D],
    quality: &Quality3D,
    width: u32,
    height: u32,
) -> Result<GpuFrame, String> {
    GpuRenderer::new()?.render(scene, objects, quality, width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_scene() -> (Scene3D, Vec<Mesh3D>) {
        let cam = Camera3D::new(Vec3::new(0.0, 2.0, 8.0), Vec3::new(0.0, 1.0, 0.0));
        let mut scene = Scene3D::new(cam);
        scene.background = Some(crate::rgb(20, 24, 40));
        scene.outline = 0.5;
        scene.fog = Some(Fog3D { color: crate::rgb(30, 30, 50), start: 10.0, end: 40.0 });
        (scene, vec![Mesh3D::cube_solid(2.0, crate::rgb(200, 80, 60))])
    }

    #[test]
    fn cakupan_fitur_gpu_penuh() {
        assert!(gpu_feature_coverage().iter().all(|(_, ok)| *ok));
        assert!(gpu_feature_coverage().len() >= 18);
    }

    #[test]
    fn bangun_scene_transparan_terakhir() {
        let (scene, meshes) = sample_scene();
        let quad = Mesh3D::quad(1.0, 1.0, crate::rgb(255, 255, 255));
        let objects = vec![
            StyledObject3D::new(
                Object3D::new(&quad, Transform3D::at(0.0, 1.0, 2.0))
                    .with_tint(crate::rgba(255, 120, 40, 90)),
            )
            .with_material(Material3D::textured(Texture3D::SoftDisc, 1.0))
            .billboard(),
            StyledObject3D::new(Object3D::new(&meshes[0], Transform3D::at(0.0, 1.0, 0.0))),
        ];
        let built = build_scene(&scene, &objects, &Quality3D::final_quality());
        assert!(built.triangles >= 14);
        assert!(!built.ranges[0].transparent, "opak harus digambar dulu");
        assert!(built.ranges.last().unwrap().transparent);
    }

    #[test]
    fn uniform_ukuran_tetap() {
        let (scene, _) = sample_scene();
        let q = Quality3D::final_quality();
        let cfg = q.shadows.as_ref().unwrap();
        let (m, b) = shadow_view_proj(&scene, cfg);
        let u = uniform_data(&scene, &q, 0.5, Some((cfg, m, b)));
        assert_eq!(u.len(), 136);
    }

    /// Paritas CPU vs GPU pada adapter apa pun yang tersedia
    /// (software renderer di VM = bukti pipeline, bukan GPU asli).
    /// Dilewati bila tidak ada adapter sama sekali.
    #[test]
    fn paritas_cpu_gpu_bila_adapter_ada() {
        let renderer = match GpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("lewati paritas GPU: {e}");
                return;
            }
        };
        let (scene, meshes) = sample_scene();
        let objects = vec![
            StyledObject3D::new(Object3D::new(&meshes[0], Transform3D::at(0.0, 1.0, 0.0)))
                .with_pbr(Pbr3D::steel()),
        ];
        let q = Quality3D::final_quality();
        let cpu = render_scene3d_styled(&scene, &objects, &q, 160, 160);
        let gpu = renderer.render(&scene, &objects, &q, 160, 160).expect("render GPU");
        assert_eq!(gpu.pixmap.width(), 160);
        let mut diff = 0u64;
        for (a, b) in cpu.data().iter().zip(gpu.pixmap.data()) {
            diff += (*a as i32 - *b as i32).unsigned_abs() as u64;
        }
        let mean = diff as f64 / cpu.data().len() as f64;
        eprintln!(
            "adapter {} ({}) software={} mean_abs_diff={mean:.2}",
            gpu.adapter.name,
            gpu.adapter.backend,
            gpu.adapter.is_software()
        );
        assert!(mean < 24.0, "paritas CPU/GPU meleset jauh: mean {mean}");
    }
}
