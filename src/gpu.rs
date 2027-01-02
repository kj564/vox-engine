//! Backend GPU penuh vox-engine (v0.8, feature `gpu`, wgpu).
//!
//! Seluruh permukaan render scene3d v0.7 jalan di GPU, tanpa fallback
//! CPU diam-diam di jalur ini:
//! mesh bertekstur gambar + mip chain, tekstur prosedural
//! (Checker/Brick/Stripes/Noise/SoftDisc/GroundChecker/
//! ContactShadow), material specular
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
    /// Tahap 1 timer Gemini: CPU membangun geometri, mengunggah
    /// buffer/tekstur, dan merekam command buffer (ms).
    pub cpu_record_ms: f64,
    /// Tahap 2 timer Gemini: menunggu GPU + readback piksel (ms).
    /// Di jalur pipelined ini waktu drain frame tertua, bukan frame
    /// yang baru disubmit.
    pub gpu_wait_ms: f64,
    /// Bagian gpu_wait yang murni menunggu GPU/map (poll_wait,
    /// Gemini putaran kelima).
    pub poll_wait_ms: f64,
    /// Bagian gpu_wait yang menyalin baris readback tanpa
    /// padding di CPU (strip_padding_memcpy).
    pub strip_padding_ms: f64,
}

/// Frame awal yang dianggap cold start (alokasi pool/cache,
/// kompilasi pipeline driver) dan dibuang dari persentil
/// steady-state, dilaporkan terpisah (Gemini putaran kelima).
pub const COLD_START_FRAMES: usize = 5;

/// Persentil nearest-rank atas sampel ms (murni std, teruji):
/// p50 median, p95 ekor, p100 max. Sampel kosong = 0.
pub fn percentile_ms(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Ringkasan satu tahap timer: rata-rata + p50/p95/max atas
/// sampel steady-state (cold start dibuang).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageStats {
    pub samples: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

impl StageStats {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        Self {
            samples: samples.len(),
            mean_ms: samples.iter().sum::<f64>() / samples.len() as f64,
            p50_ms: percentile_ms(samples, 50.0),
            p95_ms: percentile_ms(samples, 95.0),
            max_ms: percentile_ms(samples, 100.0),
        }
    }
}

/// Timer tiga tahap saran Gemini untuk render berurutan, supaya
/// bottleneck Colab berikutnya terukur jujur per tahap, bukan satu
/// angka dinding yang menyembunyikan siapa menunggu siapa.
#[derive(Clone, Debug, Default)]
pub struct GpuSequenceStats {
    pub frames: usize,
    /// Jumlah tahap CPU record (bangun + upload + rekam pass).
    pub cpu_record_ms: f64,
    /// Jumlah tahap tunggu GPU + readback (drain ring).
    pub gpu_wait_ms: f64,
    /// Jumlah tahap encode/post di CPU (callback pemanggil, mis.
    /// kirim frame ke pipe ffmpeg/NVENC). Nol bila pemanggil tidak
    /// mengukurnya.
    pub encode_ms: f64,
    /// Waktu dinding total urutan.
    pub wall_ms: f64,
    /// `create_buffer` sungguhan di pool persisten selama urutan
    /// (putaran kedua Gemini; idealnya jauh di bawah jumlah frame).
    pub buffer_creations: u64,
    /// Upload tekstur sungguhan vs hit texture cache selama urutan.
    pub texture_uploads: u64,
    pub texture_hits: u64,
    /// `create_texture` render target sungguhan di pool per slot
    /// selama urutan (putaran ketiga Gemini; idealnya 4-5 per
    /// slot, bukan 4-5 per frame).
    pub render_target_creations: u64,
    /// `create_bind_group` sungguhan selama urutan: main/shadow/
    /// post dari cache per slot generation + img dari
    /// TextureCache dua fase (sekali per upload tekstur).
    pub bind_group_creations: u64,
    /// Alokasi vs pakai ulang FrameBufferPool selama urutan
    /// (putaran keempat Gemini; idealnya alokasi << frame).
    pub frame_buffer_allocations: u64,
    pub frame_buffer_reuses: u64,
    /// Pemecahan gpu_wait (Gemini putaran kelima): menunggu
    /// GPU/map vs memcpy strip padding di CPU.
    pub poll_wait_ms: f64,
    pub strip_padding_ms: f64,
    /// Rasio TextureCache selama urutan: eviction sungguhan dan
    /// temporary capacity bump (working set frame > max_entries).
    pub texture_evictions: u64,
    pub texture_capacity_bumps: u64,
    /// Ukuran frame urutan ini (dasar MB/s readback).
    pub width: u32,
    pub height: u32,
    /// Environment run ini, agar satu output Colab cukup dibaca
    /// tanpa menebak adapter/driver (Gemini putaran kelima).
    pub adapter_name: String,
    pub adapter_backend: String,
    pub adapter_device_type: String,
    pub adapter_driver: String,
    pub adapter_software: bool,
    /// Flag ffmpeg aktual bila pemanggil memakainya (diisi dari
    /// env VOX_FFMPEG_FLAGS oleh pipeline; contoh showcase/bench
    /// tidak memakai ffmpeg dan mencetaknya apa adanya).
    pub ffmpeg_flags: Option<String>,
    /// Sampel per frame per tahap (urutan frame) untuk
    /// persentil steady-state + cold start terpisah.
    pub cpu_record_samples_ms: Vec<f64>,
    pub gpu_wait_samples_ms: Vec<f64>,
    pub poll_wait_samples_ms: Vec<f64>,
    pub strip_padding_samples_ms: Vec<f64>,
    pub encode_samples_ms: Vec<f64>,
}

impl GpuSequenceStats {
    pub fn ms_per_frame(&self) -> f64 {
        if self.frames == 0 {
            0.0
        } else {
            self.wall_ms / self.frames as f64
        }
    }

    /// Throughput dinding urutan penuh (frame/detik).
    pub fn fps(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            0.0
        } else {
            self.frames as f64 / (self.wall_ms / 1000.0)
        }
    }

    /// Byte piksel rapat per frame (width*height*4).
    pub fn readback_bytes_per_frame(&self) -> u64 {
        self.width as u64 * self.height as u64 * 4
    }

    /// Throughput readback dinding dalam MB/detik desimal
    /// (1 MB = 1.000.000 byte), frame penuh termasuk cold start.
    pub fn readback_mb_per_s(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            0.0
        } else {
            self.frames as f64 * self.readback_bytes_per_frame() as f64
                / (self.wall_ms / 1000.0)
                / 1_000_000.0
        }
    }

    /// Jumlah frame cold start yang dibuang dari steady-state:
    /// 5 frame pertama, tapi sisakan minimal 1 frame steady.
    pub fn cold_start_frames(&self) -> usize {
        COLD_START_FRAMES.min(self.frames.saturating_sub(1))
    }

    fn steady<'a>(&self, samples: &'a [f64]) -> &'a [f64] {
        let cold = self.cold_start_frames().min(samples.len());
        &samples[cold..]
    }

    fn cold<'a>(&self, samples: &'a [f64]) -> &'a [f64] {
        let cold = self.cold_start_frames().min(samples.len());
        &samples[..cold]
    }

    pub fn cpu_record_stage(&self) -> StageStats {
        StageStats::from_samples(self.steady(&self.cpu_record_samples_ms))
    }
    pub fn gpu_wait_stage(&self) -> StageStats {
        StageStats::from_samples(self.steady(&self.gpu_wait_samples_ms))
    }
    pub fn poll_wait_stage(&self) -> StageStats {
        StageStats::from_samples(self.steady(&self.poll_wait_samples_ms))
    }
    pub fn strip_padding_stage(&self) -> StageStats {
        StageStats::from_samples(self.steady(&self.strip_padding_samples_ms))
    }
    pub fn encode_stage(&self) -> StageStats {
        StageStats::from_samples(self.steady(&self.encode_samples_ms))
    }

    /// (cpu_record, gpu_wait, encode) jumlah cold start terpisah.
    pub fn cold_start_totals_ms(&self) -> (f64, f64, f64) {
        (
            self.cold(&self.cpu_record_samples_ms).iter().sum(),
            self.cold(&self.gpu_wait_samples_ms).iter().sum(),
            self.cold(&self.encode_samples_ms).iter().sum(),
        )
    }

    /// (rasio upload, rasio hit) atas upload+hit; (0,0) bila
    /// tidak ada akses tekstur gambar.
    pub fn texture_upload_hit_ratios(&self) -> (f64, f64) {
        let total = self.texture_uploads + self.texture_hits;
        if total == 0 {
            (0.0, 0.0)
        } else {
            (
                self.texture_uploads as f64 / total as f64,
                self.texture_hits as f64 / total as f64,
            )
        }
    }

    /// Eviction per upload (0 bila tidak ada upload).
    pub fn texture_eviction_ratio(&self) -> f64 {
        if self.texture_uploads == 0 {
            0.0
        } else {
            self.texture_evictions as f64 / self.texture_uploads as f64
        }
    }
}

fn fmt_stage(name: &str, st: StageStats) -> String {
    format!(
        "{name} steady n={} mean {:.2} p50 {:.2} p95 {:.2} max {:.2} ms",
        st.samples, st.mean_ms, st.p50_ms, st.p95_ms, st.max_ms
    )
}

impl std::fmt::Display for GpuSequenceStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.frames.max(1) as f64;
        let (up_ratio, hit_ratio) = self.texture_upload_hit_ratios();
        let (cold_cpu, cold_gpu, cold_enc) = self.cold_start_totals_ms();
        write!(
            f,
            "{} frame {}x{} | dinding {:.1} ms ({:.2} ms/frame, {:.1} fps) | readback {:.1} MB/s ({} byte/frame) | cpu_record {:.1} ms ({:.2}/frame) | gpu_wait {:.1} ms ({:.2}/frame) = poll_wait {:.1} + strip_padding_memcpy {:.1} | encode {:.1} ms ({:.2}/frame) | {} | {} | {} | {} | {} | cold_start {} frame terpisah: cpu_record {:.1} gpu_wait {:.1} encode {:.1} ms | buffer dibuat {} | tekstur upload {} ({:.1}%) hit {} ({:.1}%) evict {} (rasio {:.2}/upload) capacity_bump {} | render target dibuat {} | bind group dibuat {} | frame buffer alokasi {} pakai ulang {} | env adapter {} backend {} tipe {} driver {} software={} ffmpeg_flags {}",
            self.frames,
            self.width,
            self.height,
            self.wall_ms,
            self.ms_per_frame(),
            self.fps(),
            self.readback_mb_per_s(),
            self.readback_bytes_per_frame(),
            self.cpu_record_ms,
            self.cpu_record_ms / n,
            self.gpu_wait_ms,
            self.gpu_wait_ms / n,
            self.poll_wait_ms,
            self.strip_padding_ms,
            self.encode_ms,
            self.encode_ms / n,
            fmt_stage("cpu_record", self.cpu_record_stage()),
            fmt_stage("gpu_wait", self.gpu_wait_stage()),
            fmt_stage("poll_wait", self.poll_wait_stage()),
            fmt_stage("strip_padding_memcpy", self.strip_padding_stage()),
            fmt_stage("encode", self.encode_stage()),
            self.cold_start_frames(),
            cold_cpu,
            cold_gpu,
            cold_enc,
            self.buffer_creations,
            self.texture_uploads,
            up_ratio * 100.0,
            self.texture_hits,
            hit_ratio * 100.0,
            self.texture_evictions,
            self.texture_eviction_ratio(),
            self.texture_capacity_bumps,
            self.render_target_creations,
            self.bind_group_creations,
            self.frame_buffer_allocations,
            self.frame_buffer_reuses,
            if self.adapter_name.is_empty() { "-" } else { &self.adapter_name },
            if self.adapter_backend.is_empty() { "-" } else { &self.adapter_backend },
            if self.adapter_device_type.is_empty() { "-" } else { &self.adapter_device_type },
            if self.adapter_driver.is_empty() { "-" } else { &self.adapter_driver },
            self.adapter_software,
            self.ffmpeg_flags.as_deref().unwrap_or("tidak dipakai/tidak dicatat"),
        )
    }
}

/// Satu frame masukan untuk `render_sequence`.
pub struct GpuFrameInput<'a> {
    pub scene: &'a Scene3D,
    pub objects: &'a [StyledObject3D<'a>],
    pub quality: &'a Quality3D,
}

/// Frame yang sudah direkam ke encoder, belum submit/readback.
/// `out_tex` meminjam render target pool slot (putaran ketiga
/// Gemini): target tidak lagi dimiliki frame, melainkan pool
/// per slot yang memakainya ulang frame berikutnya di slot itu.
struct EncodedFrame<'a> {
    encoder: wgpu::CommandEncoder,
    out_tex: &'a wgpu::Texture,
    triangles: usize,
    draw_calls: usize,
    cpu_record_ms: f64,
    /// Bind group img yang dibuat frame ini (Fase 1 ensure;
    /// nol pada hit cache).
    img_bind_creations: u64,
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
        ("ground checker halus + fade fog (Gemini)", true),
        ("contact shadow falloff kuadratik (Gemini)", true),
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
        ("alpha tekstur decal teks/logo permukaan", true),
        ("mesh kain dua sisi ber-UV (cloth)", true),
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
        Texture3D::GroundChecker => 6.0,
        Texture3D::ContactShadow => 7.0,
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
            // Decal ber-alpha (teks/logo permukaan v0.9): jalur
            // transparan agar blend per piksel dan tidak melempar
            // bayangan kotak penuh, sama seperti CPU.
            let tex_alpha = !clay
                && (so.texture.map(|t| t.has_alpha()).unwrap_or(false)
                    || so.texture_image
                        .map(|pm| pm.data().chunks_exact(4).any(|px| px[3] < 255))
                        .unwrap_or(false));
            (alpha < 0.999 || tex_alpha, d, i)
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
    u.extend_from_slice(&[1.0 / shadow_size, shadow.map(|(c, _, _)| c.normal_offset()).unwrap_or(0.0), 0.0, 0.0]);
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
    shadow_params: vec4<f32>, // texel, normal_offset, -, -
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
    if (k == 6) { // GroundChecker: sel gelap 0,92 (8%, Gemini)
        let s = i32(floor(uv.x)) + i32(floor(uv.y));
        if ((s & 1) == 0) { return 1.0; } return 0.92;
    }
    if (k == 4) { // Noise
        return 0.82 + 0.30 * hash_cell(i32(floor(uv.x)), i32(floor(uv.y)), 13);
    }
    return 1.0;
}
fn pattern_uv(kind: f32, scale: f32, world: vec3<f32>, local: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    if (i32(kind + 0.5) == 5) { return local.xy; } // SoftDisc
    if (i32(kind + 0.5) == 7) { return local.xz; } // ContactShadow
    var uv: vec2<f32>;
    let an = abs(n);
    if (an.x >= an.y && an.x >= an.z) { uv = vec2<f32>(world.z, world.y); }
    else if (an.y >= an.z) { uv = vec2<f32>(world.x, world.z); }
    else { uv = vec2<f32>(world.x, world.y); }
    return uv * scale;
}
fn shadow_factor(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (u.hemi_sky.w < 0.5) { return 1.0; }
    let p = world + normal * u.shadow_params.y;
    let clip = u.shadow_vp * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 1.0; }
    let slope = 1.0 + 3.0 * (1.0 - clamp(dot(normal, normalize(u.light_dir.xyz)), 0.0, 1.0));
    let ref_depth = ndc.z - u.rim_dir.w * slope;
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
    // Tekstur gambar (UV OBJ v bawah=0 -> gambar atas=0).
    // Alpha tekstur dihormati (decal teks/logo v0.9): RGB tekstur
    // premultiplied di-unpremultiply agar tepi glyph tidak
    // menghitam, alpha mengalikan alpha muka.
    if (in.mat2.y > 0.5) {
        let img = textureSample(img_tex, img_samp, vec2<f32>(in.uv.x, 1.0 - in.uv.y));
        rgb = rgb * clamp(img.rgb / max(img.a, 0.004), vec3<f32>(0.0), vec3<f32>(1.0));
        alpha = alpha * img.a;
    }
    // Fog jarak pandang
    var fog_t = 0.0;
    if (u.light_color.w > 0.5) {
        let dist = length(u.cam_pos.xyz - in.world);
        var ft = clamp((dist - u.fog_color.w)
            / max(u.fog_end.x - u.fog_color.w, 1e-4), 0.0, 1.0);
        ft = ft * ft * (3.0 - 2.0 * ft);
        fog_t = ft;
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
        } else if (kind == 7) {
            // ContactShadow: falloff kuadratik Gemini, sama CPU.
            let t = clamp(1.0 - (puv.x * puv.x + puv.y * puv.y), 0.0, 1.0);
            alpha = alpha * t * t * clamp(in.mat1.y, 0.0, 1.0);
        } else {
            let m0 = pattern(in.mat0.w, puv);
            // GroundChecker memudar mengikuti fog (Gemini).
            let fade = select(1.0, 1.0 - fog_t, kind == 6);
            let m = 1.0 - (1.0 - m0) * clamp(in.mat1.y, 0.0, 1.0) * fade;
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
/// Pool buffer persisten satu slot in-flight (desain Gemini
/// putaran kedua): vertex/uniform/post/wire tidak dibuat ulang
/// tiap frame, dan satu slot tidak pernah ditimpa selagi GPU
/// masih membaca frame sebelumnya di slot yang sama — jalur
/// pipelined men-drain slot dulu, jalur sinkron sudah poll.
struct FrameCache {
    vertex: crate::gpu_cache::gpu::PersistentBufferPool,
    uniform: crate::gpu_cache::gpu::PersistentBufferPool,
    post_uniform: crate::gpu_cache::gpu::PersistentBufferPool,
    wire: crate::gpu_cache::gpu::PersistentBufferPool,
    /// Pool render target slot ini (desain Gemini putaran ketiga).
    targets: crate::render_targets::gpu::RenderTargetPool,
    /// Bind group cache per slot generation (Gemini putaran
    /// ketiga): hanya dipakai ulang bila identitas buffer dan
    /// target yang diikat belum berubah. Kunci main =
    /// (generasi uniform, generasi target, sisi shadow),
    /// shadow = generasi uniform, post = (generasi post-uniform,
    /// generasi target).
    main_bind: Option<((u64, u64, Option<u32>), wgpu::BindGroup)>,
    shadow_bind: Option<(u64, wgpu::BindGroup)>,
    post_bind: Option<((u64, u64), wgpu::BindGroup)>,
    /// `create_bind_group` main/shadow/post sungguhan di slot ini.
    bind_creations: u64,
}

impl FrameCache {
    fn new() -> Self {
        use crate::gpu_cache::gpu::PersistentBufferPool;
        Self {
            vertex: PersistentBufferPool::new("vox vertices (pool)", wgpu::BufferUsages::VERTEX),
            uniform: PersistentBufferPool::new("vox uniforms (pool)", wgpu::BufferUsages::UNIFORM),
            post_uniform: PersistentBufferPool::new(
                "vox post uniforms (pool)",
                wgpu::BufferUsages::UNIFORM,
            ),
            wire: PersistentBufferPool::new("vox wire lines (pool)", wgpu::BufferUsages::VERTEX),
            targets: crate::render_targets::gpu::RenderTargetPool::new(),
            main_bind: None,
            shadow_bind: None,
            post_bind: None,
            bind_creations: 0,
        }
    }

    fn creations(&self) -> u64 {
        self.vertex.creations
            + self.uniform.creations
            + self.post_uniform.creations
            + self.wire.creations
    }
}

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
    bind_layout_post: wgpu::BindGroupLayout,
    sampler_shadow: wgpu::Sampler,
    sampler_post: wgpu::Sampler,
    // Disimpan agar tekstur dummy tetap hidup selama view/bind
    // group-nya dipakai (wgpu handle memang refcount, tapi
    // kepemilikan eksplisit lebih jelas).
    #[allow(dead_code)]
    dummy_texture_view: wgpu::TextureView,
    #[allow(dead_code)]
    dummy_shadow: wgpu::Texture,
    dummy_shadow_view: wgpu::TextureView,
    /// Bind group img dummy konstan (view+sampler tidak pernah
    /// berubah): dibuat sekali, bukan per frame.
    dummy_img_bind: wgpu::BindGroup,
    /// Slot cache jalur sinkron `render` (aman ditimpa: poll tiap
    /// frame). Jalur pipelined punya slotnya sendiri per in-flight.
    sync_cache: std::cell::RefCell<FrameCache>,
    /// Pool buffer frame jalur sinkron (Gemini putaran keempat):
    /// `render` mengambil buffer dari sini, pemanggil
    /// mengembalikannya lewat `recycle_frame` sesudah encode.
    sync_frame_pool: std::cell::RefCell<Option<crate::gpu_cache::FrameBufferPool>>,
    /// Texture cache LRU bersama (isi tidak pernah ditimpa).
    texture_cache: std::cell::RefCell<crate::gpu_cache::gpu::TextureCache>,
    frame_counter: std::cell::Cell<u64>,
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
            // Anisotropy untuk teks permukaan sudut miring (v0.9);
            // CPU hanya mip isotropik, batas dicatat di surface_text.
            anisotropy_clamp: 8,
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
        let dummy_shadow_view = dummy_shadow.create_view(&Default::default());
        let dummy_img_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox img dummy bind"),
            layout: &bind_layout_img,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&dummy_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler_img),
                },
            ],
        });

        // TextureCache dua fase (Gemini putaran keempat): layout+
        // sampler img disimpan di cache agar Fase 1 ensure bisa
        // membuat bind group sekali per upload. Arc karena handle
        // wgpu 22 tidak Clone.
        let bind_layout_img = std::sync::Arc::new(bind_layout_img);
        let sampler_img = std::sync::Arc::new(sampler_img);
        let texture_cache = std::cell::RefCell::new(
            crate::gpu_cache::gpu::TextureCache::with_bind_resources(
                64,
                bind_layout_img.clone(),
                sampler_img.clone(),
            ),
        );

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
            bind_layout_post,
            sampler_shadow,
            sampler_post,
            dummy_texture_view,
            dummy_shadow,
            dummy_shadow_view,
            dummy_img_bind,
            sync_cache: std::cell::RefCell::new(FrameCache::new()),
            sync_frame_pool: std::cell::RefCell::new(None),
            texture_cache,
            frame_counter: std::cell::Cell::new(0),
        })
    }

    pub fn adapter(&self) -> &GpuAdapterInfo {
        &self.adapter
    }

    /// Rekam satu frame penuh ke command encoder (shadow + scene +
    /// post outline/FXAA/SSAA) TANPA submit dan TANPA readback.
    /// Inilah tahap `cpu_record` pada timer tiga tahap saran Gemini:
    /// bangun geometri, upload buffer/tekstur, rekam pass. Hasilnya
    /// tekstur akhir seukuran `width × height` siap di-copy ke
    /// staging ring buffer oleh jalur pipelined, atau dibaca sinkron
    /// oleh `render` lama.
    fn encode_frame<'c>(
        &self,
        cache: &'c mut FrameCache,
        frame_id: u64,
        protect_frames: u64,
        scene: &Scene3D,
        objects: &[StyledObject3D],
        quality: &Quality3D,
        width: u32,
        height: u32,
    ) -> EncodedFrame<'c> {
        let started = Instant::now();
        let (width, height) = (width.max(1), height.max(1));
        let ssaa = scene.ssaa.clamp(1, 4);
        let (rw, rh) = (width * ssaa, height * ssaa);
        let built = build_scene(scene, objects, quality);

        // Shadow-map GPU (hanya opak melempar bayangan, sama CPU).
        let shadow_cfg = quality.shadows.as_ref();
        let shadow_size = shadow_cfg.map(|cfg| cfg.size.clamp(128, 2048));
        let shadow_vp_bias = shadow_cfg.map(|cfg| shadow_view_proj(scene, cfg));
        let uniform = uniform_data(
            scene,
            quality,
            rw as f32 / rh as f32,
            shadow_cfg.zip(shadow_vp_bias).map(|(c, (m, b))| (c, m, b)),
        );

        // Pisah field cache agar pool target, pool buffer, dan
        // bind group cache bisa dipinjam bersamaan (disjoint).
        let FrameCache {
            vertex,
            uniform: uniform_pool,
            post_uniform: post_pool,
            wire,
            targets: target_pool,
            main_bind: main_bind_cache,
            shadow_bind: shadow_bind_cache,
            post_bind: post_bind_cache,
            bind_creations,
        } = cache;

        // Render target pool per slot (Gemini putaran ketiga):
        // shadow/color/depth/depth-packed/out dipakai ulang
        // selama ukuran sama; semua di-clear di awal pass-nya.
        let targets = target_pool.get_or_create(
            &self.device,
            crate::render_targets::TargetSize {
                render_width: rw,
                render_height: rh,
                out_width: width,
                out_height: height,
                shadow: shadow_size,
            },
        );
        let target_gen = targets.generation;
        let shadow_view: &wgpu::TextureView = match &targets.shadow {
            Some((_, view)) => view,
            None => &self.dummy_shadow_view,
        };
        let color_view = &targets.color_view;
        let depth_view = &targets.depth_view;
        let depth_packed_view = &targets.depth_packed_view;
        let out_view = &targets.out_view;
        let out_tex = &targets.out;

        // Buffer persisten per slot (Gemini putaran kedua):
        // create_buffer hanya bila kapasitas pool kurang.
        let (uniform_buf, uniform_gen) = uniform_pool.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&uniform),
        );
        let vertex_bytes: &[u8] = if built.vertices.is_empty() {
            &[0, 0, 0, 0]
        } else {
            bytemuck::cast_slice(&built.vertices)
        };
        let (vertex_buf, _) = vertex.write(&self.device, &self.queue, vertex_bytes);
        // Garis wire disiapkan sebelum pass agar pool-nya tidak
        // dipinjam di tengah render pass.
        let wire_lines = if quality.pass == RenderPass3D::Wire {
            wire_lines(&built)
        } else {
            Vec::new()
        };
        let wire_buf = if wire_lines.is_empty() {
            None
        } else {
            Some(
                wire.write(
                    &self.device,
                    &self.queue,
                    bytemuck::cast_slice(&wire_lines),
                )
                .0,
            )
        };

        // Bind group cache per slot generation (Gemini putaran
        // ketiga): dipakai ulang hanya bila buffer/target yang
        // diikat identitasnya belum berubah.
        let main_key = (uniform_gen, target_gen, shadow_size);
        if main_bind_cache.as_ref().map(|(k, _)| *k) != Some(main_key) {
            *main_bind_cache = Some((
                main_key,
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vox main bind"),
                    layout: &self.bind_layout_main,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(shadow_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_shadow),
                        },
                    ],
                }),
            ));
            *bind_creations += 1;
        }
        let main_bind = &main_bind_cache.as_ref().expect("main bind ada").1;
        // Bind group pass shadow: tekstur shadow tidak boleh sekaligus
        // dibaca (RESOURCE) dan ditulis (DEPTH_STENCIL_WRITE) dalam
        // satu pass, jadi pass shadow membaca dummy.
        if shadow_bind_cache.as_ref().map(|(k, _)| *k) != Some(uniform_gen) {
            *shadow_bind_cache = Some((
                uniform_gen,
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vox shadow bind"),
                    layout: &self.bind_layout_main,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &self.dummy_shadow_view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_shadow),
                        },
                    ],
                }),
            ));
            *bind_creations += 1;
        }
        let shadow_bind = &shadow_bind_cache.as_ref().expect("shadow bind ada").1;
        // TextureCache dua fase (Gemini putaran keempat). Fase 1
        // ensure (&mut, sebelum pass): upload + bind group sekali
        // per tekstur unik, eviction aman jendela in-flight +
        // used_this_frame. Fase 2 get_bind_group (&self) dipinjam
        // immutable di dalam pass scene di bawah.
        let img_bind_before = self.texture_cache.borrow().bind_creations;
        let img_keys: Vec<u64> = built
            .textures
            .iter()
            .map(|levels| {
                self.texture_cache.borrow_mut().ensure(
                    &self.device,
                    &self.queue,
                    levels,
                    frame_id,
                    protect_frames,
                )
            })
            .collect();
        let img_bind_creations =
            self.texture_cache.borrow().bind_creations - img_bind_before;
        let dummy_img_bind = &self.dummy_img_bind;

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
                    view: shadow_view,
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
            pass.set_bind_group(0, shadow_bind, &[]);
            pass.set_bind_group(1, dummy_img_bind, &[]);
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
            // Fase 2: pinjam cache immutable selama pass; bind
            // group img dari entri cache (dummy bila tidak ada).
            let texture_cache = self.texture_cache.borrow();
            let img_binds: Vec<Option<&wgpu::BindGroup>> = img_keys
                .iter()
                .map(|k| texture_cache.get_bind_group(*k))
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox scene pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: depth_packed_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            // Putih = depth terpaket 1.0 (terjauh).
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, main_bind, &[]);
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
                    range
                        .texture
                        .and_then(|i| img_binds[i])
                        .unwrap_or(dummy_img_bind),
                    &[],
                );
                pass.draw(range.start..range.start + range.count, 0..1);
                draw_calls += 1;
            }
            // Pass Wire: garis tepi di atas clay gelap (hidden-line
            // aproksimasi depth LessEqual, sama semangat CPU).
            if quality.pass == RenderPass3D::Wire {
                pass.set_pipeline(&self.pipeline_wire);
                pass.set_bind_group(1, dummy_img_bind, &[]);
                // Garis dari segitiga yang sama: vertex buffer segitiga
                // dibaca LineList (pasangan berurutan) tidak memberi
                // semua tepi; bangun buffer garis terpisah di bawah.
                // (Diisi oleh wire_buf bila ada.)
                if let Some(wire) = &wire_buf {
                    pass.set_vertex_buffer(0, wire.slice(..));
                    pass.draw(0..(built.triangles as u32 * 6), 0..1);
                    draw_calls += 1;
                }
            }
        }

        // Pass post: outline + FXAA + downscale SSAA ke ukuran akhir.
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
        let (post_buf, post_gen) = post_pool.write(
            &self.device,
            &self.queue,
            bytemuck::cast_slice(&post_uniform),
        );
        let post_key = (post_gen, target_gen);
        if post_bind_cache.as_ref().map(|(k, _)| *k) != Some(post_key) {
            *post_bind_cache = Some((
                post_key,
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vox post bind"),
                    layout: &self.bind_layout_post,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: post_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(color_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(depth_packed_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(&self.sampler_post),
                        },
                    ],
                }),
            ));
            *bind_creations += 1;
        }
        let post_bind = &post_bind_cache.as_ref().expect("post bind ada").1;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vox post pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_view,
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
            pass.set_bind_group(0, post_bind, &[]);
            pass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        EncodedFrame {
            encoder,
            out_tex,
            triangles: built.triangles,
            draw_calls,
            cpu_record_ms: started.elapsed().as_secs_f64() * 1000.0,
            img_bind_creations,
        }
    }

    /// Render satu frame penuh di GPU (termasuk shadow + post
    /// outline/FXAA/SSAA), baca balik jadi `Pixmap` premultiplied
    /// seukuran `width × height` — bentuk hasil sama dengan CPU.
    /// Jalur sinkron lama: submit lalu `poll(Wait)` frame yang sama.
    /// Untuk video berurutan pakai `pipeline`/`render_sequence`
    /// (readback ring Gemini) agar CPU/GPU tidak bergantian diam.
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
        // Slot sinkron sendiri: pool target/buffer-nya aman
        // dipakai ulang karena jalur ini poll tiap frame.
        // Pinjaman cache ditahan sampai readback selesai karena
        // out_tex kini milik pool slot itu.
        let frame_id = self.frame_counter.get();
        self.frame_counter.set(frame_id + 1);
        let mut cache = self.sync_cache.borrow_mut();
        let EncodedFrame {
            mut encoder,
            out_tex,
            triangles,
            draw_calls,
            cpu_record_ms,
            img_bind_creations: _,
        } = self.encode_frame(&mut cache, frame_id, 1, scene, objects, quality, width, height);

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
                texture: out_tex,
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
        let wait_started = Instant::now();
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
        let poll_wait_ms = wait_started.elapsed().as_secs_f64() * 1000.0;
        let strip_started = Instant::now();
        // Buffer frame dari pool reusable (Gemini putaran
        // keempat), bukan alokasi Pixmap baru tiap frame.
        let mut buf = {
            let mut pool = self.sync_frame_pool.borrow_mut();
            let frame_bytes = width as usize * height as usize * 4;
            let pool = pool.get_or_insert_with(|| {
                crate::gpu_cache::FrameBufferPool::new(frame_bytes, 4)
            });
            pool.resize_frame(frame_bytes);
            pool.acquire()
        };
        {
            let data = slice.get_mapped_range();
            for y in 0..height as usize {
                let src = &data[y * bytes_per_row as usize..y * bytes_per_row as usize + width as usize * 4];
                buf[y * width as usize * 4..(y + 1) * width as usize * 4]
                    .copy_from_slice(src);
            }
        }
        read_buf.unmap();
        let strip_padding_ms = strip_started.elapsed().as_secs_f64() * 1000.0;
        let pixmap = Pixmap::from_vec(
            buf,
            crate::tiny_skia::IntSize::from_wh(width, height)
                .ok_or("pixmap hasil tidak valid")?,
        )
        .ok_or("pixmap hasil tidak valid")?;
        let gpu_wait_ms = wait_started.elapsed().as_secs_f64() * 1000.0;

        Ok(GpuFrame {
            pixmap,
            adapter: self.adapter.clone(),
            triangles,
            draw_calls,
            ms: started.elapsed().as_secs_f64() * 1000.0,
            cpu_record_ms,
            gpu_wait_ms,
            poll_wait_ms,
            strip_padding_ms,
        })
    }
}

impl GpuRenderer {
    /// Kembalikan buffer frame jalur sinkron ke pool sesudah
    /// encode selesai (Gemini putaran keempat), agar `render`
    /// berikutnya memakainya ulang alih-alih mengalokasi
    /// 8,3 MB baru di 1080x1920.
    pub fn recycle_frame(&self, frame: GpuFrame) {
        if let Some(pool) = self.sync_frame_pool.borrow_mut().as_mut() {
            pool.release(frame.pixmap.take());
        }
    }

    /// (alokasi, pakai ulang) pool buffer frame sinkron.
    pub fn frame_buffer_stats(&self) -> (u64, u64) {
        self.sync_frame_pool
            .borrow()
            .as_ref()
            .map(|p| (p.allocations, p.reuses))
            .unwrap_or((0, 0))
    }

    /// Mulai jalur pipelined untuk render berurutan (video): frame
    /// direkam dan disubmit tanpa menunggu readback-nya sendiri;
    /// yang di-drain adalah frame tertua di ring Gemini
    /// (`readback_ring::gpu::ReadbackRing`, triple-buffering
    /// bawaan `in_flight = 3`). Hasil piksel identik jalur sinkron
    /// `render` — yang berubah hanya kapan CPU menunggu.
    pub fn pipeline(&self, width: u32, height: u32, in_flight: usize) -> GpuPipeline<'_> {
        GpuPipeline::new(self, width, height, in_flight)
    }

    /// Render urutan frame lewat pipeline ring, memanggil `encode`
    /// untuk tiap frame hasil (urutan asli terjaga) dan mengukur
    /// tahap encode itu sebagai tahap ketiga timer Gemini.
    pub fn render_sequence<E>(
        &self,
        inputs: &[GpuFrameInput],
        width: u32,
        height: u32,
        in_flight: usize,
        mut encode: E,
    ) -> Result<GpuSequenceStats, String>
    where
        E: FnMut(usize, &Pixmap) -> Result<(), String>,
    {
        let mut pipe = self.pipeline(width, height, in_flight);
        let mut index = 0usize;
        for input in inputs {
            if let Some(frame) = pipe.push(input.scene, input.objects, input.quality)? {
                let t = Instant::now();
                encode(index, &frame.pixmap)?;
                let enc_ms = t.elapsed().as_secs_f64() * 1000.0;
                pipe.stats.encode_ms += enc_ms;
                pipe.stats.encode_samples_ms.push(enc_ms);
                // Buffer frame kembali ke pool sesudah encode
                // (Gemini putaran keempat).
                pipe.recycle(frame);
                index += 1;
            }
        }
        let (rest, mut stats) = pipe.finish()?;
        for frame in &rest {
            let t = Instant::now();
            encode(index, &frame.pixmap)?;
            let enc_ms = t.elapsed().as_secs_f64() * 1000.0;
            stats.encode_ms += enc_ms;
            stats.encode_samples_ms.push(enc_ms);
            index += 1;
        }
        Ok(stats)
    }
}

/// Jalur readback pipelined: `push` per frame, frame hasil keluar
/// tertunda `in_flight` frame, `finish` menguras sisanya.
pub struct GpuPipeline<'r> {
    renderer: &'r GpuRenderer,
    ring: crate::readback_ring::gpu::ReadbackRing,
    /// Satu FrameCache per slot ring (catatan Gemini: jangan
    /// timpa buffer yang masih dibaca frame in-flight lain).
    slots: Vec<FrameCache>,
    in_flight: usize,
    texture_uploads_start: u64,
    texture_hits_start: u64,
    texture_evictions_start: u64,
    texture_capacity_bumps_start: u64,
    width: u32,
    height: u32,
    next_id: u64,
    /// (frame_id, triangles, draw_calls, cpu_record_ms, mulai push)
    pending: std::collections::VecDeque<(u64, usize, usize, f64, Instant)>,
    stats: GpuSequenceStats,
    started: Instant,
    scratch: Vec<u8>,
    /// Pool buffer frame hasil (Gemini putaran keempat):
    /// frame_from_scratch mengambil dari sini, `recycle`
    /// mengembalikan sesudah encode.
    frame_pool: crate::gpu_cache::FrameBufferPool,
}

impl<'r> GpuPipeline<'r> {
    fn new(renderer: &'r GpuRenderer, width: u32, height: u32, in_flight: usize) -> Self {
        let (width, height) = (width.max(1), height.max(1));
        let in_flight = in_flight.max(2);
        let (uploads, hits, evictions, bumps) = {
            let tc = renderer.texture_cache.borrow();
            (tc.uploads, tc.hits, tc.evictions, tc.capacity_overflows)
        };
        Self {
            ring: crate::readback_ring::gpu::ReadbackRing::new(
                &renderer.device,
                width,
                height,
                in_flight,
            ),
            slots: (0..in_flight).map(|_| FrameCache::new()).collect(),
            in_flight,
            texture_uploads_start: uploads,
            texture_hits_start: hits,
            texture_evictions_start: evictions,
            texture_capacity_bumps_start: bumps,
            renderer,
            width,
            height,
            next_id: 0,
            pending: std::collections::VecDeque::new(),
            stats: GpuSequenceStats {
                width,
                height,
                adapter_name: renderer.adapter.name.clone(),
                adapter_backend: renderer.adapter.backend.clone(),
                adapter_device_type: renderer.adapter.device_type.clone(),
                adapter_driver: renderer.adapter.driver.clone(),
                adapter_software: renderer.adapter.is_software(),
                ffmpeg_flags: std::env::var("VOX_FFMPEG_FLAGS").ok(),
                ..GpuSequenceStats::default()
            },
            started: Instant::now(),
            scratch: Vec::new(),
            frame_pool: crate::gpu_cache::FrameBufferPool::new(
                width as usize * height as usize * 4,
                4,
            ),
        }
    }

    fn frame_from_scratch(
        &mut self,
        meta: (u64, usize, usize, f64, Instant),
        timing: crate::readback_ring::gpu::DrainTiming,
    ) -> Result<GpuFrame, String> {
        let mut buf = self.frame_pool.acquire();
        buf.copy_from_slice(&self.scratch);
        let pixmap = Pixmap::from_vec(
            buf,
            crate::tiny_skia::IntSize::from_wh(self.width, self.height)
                .ok_or("pixmap hasil tidak valid")?,
        )
        .ok_or("pixmap hasil tidak valid")?;
        Ok(GpuFrame {
            pixmap,
            adapter: self.renderer.adapter.clone(),
            triangles: meta.1,
            draw_calls: meta.2,
            ms: meta.4.elapsed().as_secs_f64() * 1000.0,
            cpu_record_ms: meta.3,
            gpu_wait_ms: timing.total_ms(),
            poll_wait_ms: timing.poll_wait_ms,
            strip_padding_ms: timing.strip_padding_ms,
        })
    }

    /// Kembalikan buffer frame ke pool sesudah encode selesai
    /// (Gemini putaran keempat).
    pub fn recycle(&mut self, frame: GpuFrame) {
        self.frame_pool.release(frame.pixmap.take());
    }

    fn record_drain(&mut self, timing: crate::readback_ring::gpu::DrainTiming) {
        self.stats.gpu_wait_ms += timing.total_ms();
        self.stats.poll_wait_ms += timing.poll_wait_ms;
        self.stats.strip_padding_ms += timing.strip_padding_ms;
        self.stats.gpu_wait_samples_ms.push(timing.total_ms());
        self.stats.poll_wait_samples_ms.push(timing.poll_wait_ms);
        self.stats.strip_padding_samples_ms.push(timing.strip_padding_ms);
    }

    /// Rekam + submit satu frame; mengembalikan frame tertua yang
    /// selesai di-drain dari ring, atau `None` selama ring belum
    /// penuh. Urutan hasil sama dengan urutan push.
    pub fn push(
        &mut self,
        scene: &Scene3D,
        objects: &[StyledObject3D],
        quality: &Quality3D,
    ) -> Result<Option<GpuFrame>, String> {
        let push_started = Instant::now();
        let frame_id = self.next_id;

        // Drain slot tertua DULU (gpu_wait): sesudah ini GPU pasti
        // selesai membaca pool buffer slot tersebut, jadi aman
        // ditimpa frame ini (catatan Gemini putaran kedua).
        let drained = self
            .ring
            .drain_oldest(&self.renderer.device, &mut self.scratch)
            .map_err(|e| e.to_string())?;
        let drained_frame = match drained {
            Some((old_id, timing)) => {
                self.record_drain(timing);
                let meta = self.pending.pop_front().expect("meta frame tertua ada");
                debug_assert_eq!(meta.0, old_id);
                Some(self.frame_from_scratch(meta, timing)?)
            }
            None => None,
        };

        let slot = (frame_id as usize) % self.in_flight;
        let EncodedFrame {
            mut encoder,
            out_tex,
            triangles,
            draw_calls,
            cpu_record_ms,
            img_bind_creations,
        } = self.renderer.encode_frame(
            &mut self.slots[slot],
            frame_id,
            self.in_flight as u64,
            scene,
            objects,
            quality,
            self.width,
            self.height,
        );
        self.stats.cpu_record_ms += cpu_record_ms;
        self.stats.cpu_record_samples_ms.push(cpu_record_ms);
        self.stats.bind_group_creations += img_bind_creations;
        self.next_id += 1;
        self.pending
            .push_back((frame_id, triangles, draw_calls, cpu_record_ms, push_started));

        let write_slot = self.ring.enqueue_copy(&mut encoder, out_tex, frame_id);
        debug_assert_eq!(write_slot, slot);
        self.renderer.queue.submit(Some(encoder.finish()));
        self.ring.mark_submitted(write_slot);
        self.stats.frames += 1;

        Ok(drained_frame)
    }

    /// Kuras semua frame sisa di ring, urutan asli.
    pub fn finish(mut self) -> Result<(Vec<GpuFrame>, GpuSequenceStats), String> {
        let mut out = Vec::new();
        loop {
            let drained = self
                .ring
                .flush_next(&self.renderer.device, &mut self.scratch)
                .map_err(|e| e.to_string())?;
            let Some((old_id, timing)) = drained else { break };
            self.record_drain(timing);
            let meta = self.pending.pop_front().expect("meta frame sisa ada");
            debug_assert_eq!(meta.0, old_id);
            out.push(self.frame_from_scratch(meta, timing)?);
        }
        self.stats.wall_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        self.stats.buffer_creations = self.slots.iter().map(|c| c.creations()).sum();
        self.stats.render_target_creations =
            self.slots.iter().map(|c| c.targets.creations).sum();
        self.stats.bind_group_creations +=
            self.slots.iter().map(|c| c.bind_creations).sum::<u64>();
        self.stats.frame_buffer_allocations = self.frame_pool.allocations;
        self.stats.frame_buffer_reuses = self.frame_pool.reuses;
        let tc = self.renderer.texture_cache.borrow();
        self.stats.texture_uploads = tc.uploads - self.texture_uploads_start;
        self.stats.texture_hits = tc.hits - self.texture_hits_start;
        self.stats.texture_evictions = tc.evictions - self.texture_evictions_start;
        self.stats.texture_capacity_bumps =
            tc.capacity_overflows - self.texture_capacity_bumps_start;
        Ok((out, self.stats))
    }
}

/// Garis tepi untuk pass Wire: 3 tepi per segitiga dari triangle
/// soup yang sama (atribut vertex identik). Ditulis ke pool wire
/// per slot oleh `encode_frame`.
fn wire_lines(built: &BuiltScene) -> Vec<f32> {
    let mut lines: Vec<f32> = Vec::with_capacity(built.triangles * 6 * VERT_FLOATS);
    for tri in built.vertices.chunks_exact(VERT_FLOATS * 3) {
        for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            lines.extend_from_slice(&tri[a * VERT_FLOATS..(a + 1) * VERT_FLOATS]);
            lines.extend_from_slice(&tri[b * VERT_FLOATS..(b + 1) * VERT_FLOATS]);
        }
    }
    lines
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

    /// Persentil/steady-state/rasio metrik putaran kelima murni
    /// std: nearest-rank, cold start dibuang dari steady dan
    /// dilaporkan terpisah, rasio cache dari hitungan.
    #[test]
    fn persentil_steady_state_dan_rasio_cache() {
        let samples: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        assert_eq!(percentile_ms(&samples, 50.0), 50.0);
        assert_eq!(percentile_ms(&samples, 95.0), 95.0);
        assert_eq!(percentile_ms(&samples, 100.0), 100.0);
        assert_eq!(percentile_ms(&[], 95.0), 0.0);
        let st = StageStats::from_samples(&samples);
        assert_eq!((st.samples, st.mean_ms, st.p50_ms, st.max_ms), (100, 50.5, 50.0, 100.0));

        let mut stats = GpuSequenceStats {
            frames: 30,
            width: 1080,
            height: 1920,
            wall_ms: 1000.0,
            texture_uploads: 1,
            texture_hits: 29,
            texture_evictions: 0,
            ..GpuSequenceStats::default()
        };
        stats.cpu_record_samples_ms = (0..30).map(|i| if i < 5 { 100.0 } else { 2.0 }).collect();
        assert_eq!(stats.cold_start_frames(), 5);
        assert_eq!(stats.cpu_record_stage().samples, 25);
        assert_eq!(stats.cpu_record_stage().p95_ms, 2.0);
        assert_eq!(stats.cold_start_totals_ms().0, 500.0);
        assert_eq!(stats.fps(), 30.0);
        assert!((stats.readback_mb_per_s() - 248.832).abs() < 0.001);
        let (up, hit) = stats.texture_upload_hit_ratios();
        assert!((up - 1.0 / 30.0).abs() < 1e-9 && (hit - 29.0 / 30.0).abs() < 1e-9);
        assert_eq!(stats.texture_eviction_ratio(), 0.0);
    }

    /// Jalur pipelined ring Gemini harus menghasilkan piksel yang
    /// sama persis dengan jalur sinkron lama, urutan terjaga, dan
    /// timer tiga tahap terisi. Dilewati bila tidak ada adapter.
    #[test]
    fn pipelined_sama_persis_dengan_sinkron() {
        let renderer = match GpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("lewati paritas pipeline GPU: {e}");
                return;
            }
        };
        let (scene, meshes) = sample_scene();
        let q = Quality3D::final_quality();
        // Lima frame bergerak: kubus bergeser, ring isi 3.
        let frames: Vec<Vec<StyledObject3D>> = (0..5)
            .map(|i| {
                vec![StyledObject3D::new(Object3D::new(
                    &meshes[0],
                    Transform3D::at(-0.8 + i as f32 * 0.4, 1.0, 0.0),
                ))]
            })
            .collect();
        let sync: Vec<Pixmap> = frames
            .iter()
            .map(|o| renderer.render(&scene, o, &q, 160, 160).expect("sinkron").pixmap)
            .collect();

        let mut pipe = renderer.pipeline(160, 160, 3);
        let mut piped: Vec<Pixmap> = Vec::new();
        for o in &frames {
            if let Some(f) = pipe.push(&scene, o, &q).expect("push pipeline") {
                piped.push(f.pixmap);
            }
        }
        let (rest, stats) = pipe.finish().expect("finish pipeline");
        piped.extend(rest.into_iter().map(|f| f.pixmap));

        assert_eq!(piped.len(), sync.len());
        for (i, (a, b)) in sync.iter().zip(&piped).enumerate() {
            assert_eq!(a.data(), b.data(), "frame {i} pipelined beda dari sinkron");
        }
        assert_eq!(stats.frames, 5);
        assert!(stats.cpu_record_ms > 0.0 && stats.gpu_wait_ms > 0.0);
        assert!(stats.wall_ms > 0.0);
        // Metrik putaran kelima: sampel per frame lengkap,
        // poll+strip = gpu_wait, throughput + env terisi.
        assert_eq!(stats.cpu_record_samples_ms.len(), 5);
        assert_eq!(stats.gpu_wait_samples_ms.len(), 5);
        assert_eq!(stats.poll_wait_samples_ms.len(), 5);
        assert_eq!(stats.strip_padding_samples_ms.len(), 5);
        assert!((stats.poll_wait_ms + stats.strip_padding_ms - stats.gpu_wait_ms).abs() < 0.01);
        assert!(stats.fps() > 0.0 && stats.readback_mb_per_s() > 0.0);
        assert_eq!(stats.readback_bytes_per_frame(), 160 * 160 * 4);
        assert!(!stats.adapter_name.is_empty() && !stats.adapter_backend.is_empty());
        assert_eq!(stats.cold_start_frames(), 4); // sisakan 1 steady
        assert_eq!(stats.cpu_record_stage().samples, 1);
        eprintln!("pipeline stats: {stats}");
    }
    /// Putaran keempat Gemini: TextureCache dua fase (bind group
    /// img sekali per upload, bukan per frame), FrameBufferPool
    /// recycle, generation monoton. Scene bertekstur gambar
    /// bergerak: pipelined identik bit-per-bit dengan sinkron.
    #[test]
    fn tekstur_dua_fase_dan_pool_frame() {
        let renderer = match GpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("lewati tes dua fase GPU: {e}");
                return;
            }
        };
        let (scene, _) = sample_scene();
        let q = Quality3D::final_quality();
        let mut tex = Pixmap::new(4, 4).unwrap();
        for (i, pxb) in tex.data_mut().chunks_exact_mut(4).enumerate() {
            pxb.copy_from_slice(&[(i * 37 % 256) as u8, (i * 91 % 256) as u8, 200, 255]);
        }
        let quad = Mesh3D::quad(2.0, 2.0, crate::rgb(255, 255, 255));
        let frames: Vec<Vec<StyledObject3D>> = (0..6)
            .map(|i| {
                vec![StyledObject3D::new(Object3D::new(
                    &quad,
                    Transform3D::at(-0.5 + i as f32 * 0.2, 1.0, 0.0),
                ))
                .with_texture_image(&tex)]
            })
            .collect();

        // Sinkron + recycle: satu alokasi buffer frame untuk
        // enam frame, sisanya pakai ulang.
        let mut sync: Vec<Vec<u8>> = Vec::new();
        for o in &frames {
            let f = renderer.render(&scene, o, &q, 160, 160).expect("sinkron");
            sync.push(f.pixmap.data().to_vec());
            renderer.recycle_frame(f);
        }
        assert_eq!(renderer.frame_buffer_stats(), (1, 5));

        // Generation monoton (audit risiko pertama Gemini):
        // counter u64 naik hanya saat pembuatan ulang, tidak
        // pernah reset/mundur; resize menaikkan generasi target.
        let (target_gen, uniform_gen) = {
            let cache = renderer.sync_cache.borrow();
            (cache.targets.generation, cache.uniform.generation)
        };
        assert!(target_gen >= 1 && uniform_gen >= 1);
        let _ = renderer
            .render(&scene, &frames[0], &q, 80, 80)
            .expect("resize");
        let cache = renderer.sync_cache.borrow();
        assert!(cache.targets.generation > target_gen, "generasi target naik saat resize");
        assert!(cache.uniform.generation >= uniform_gen, "generasi uniform tidak mundur");
        drop(cache);

        // Pipelined renderer segar: tekstur diunggah + di-bind
        // sekali, lima frame berikutnya hit cache.
        let renderer2 = GpuRenderer::new().expect("renderer kedua");
        let inputs: Vec<GpuFrameInput> = frames
            .iter()
            .map(|o| GpuFrameInput { scene: &scene, objects: o, quality: &q })
            .collect();
        let mut piped: Vec<Vec<u8>> = Vec::new();
        let stats = renderer2
            .render_sequence(&inputs, 160, 160, 3, |_i, pm| {
                piped.push(pm.data().to_vec());
                Ok(())
            })
            .expect("pipelined bertekstur");
        assert_eq!(piped, sync, "pipelined bertekstur beda dari sinkron");
        assert_eq!(stats.texture_uploads, 1);
        assert_eq!(stats.texture_hits, 5);
        // 3 slot x main/shadow/post + 1 img = 10, bukan 9 + 6.
        assert_eq!(stats.bind_group_creations, 10);
        assert!(stats.frame_buffer_allocations < 6);
        assert!(stats.frame_buffer_reuses >= 3);
        eprintln!("dua fase stats: {stats}");
    }

    /// Paritas decal teks permukaan + kain berlogo CPU vs GPU
    /// (v0.9): alpha tekstur, teks lengkung, mesh kain dua sisi.
    #[test]
    fn paritas_decal_teks_dan_kain_cpu_gpu() {
        let renderer = match GpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("lewati paritas decal/kain GPU: {e}");
                return;
            }
        };
        let font = crate::fallback_font().expect("font");
        let drum = Mesh3D::cylinder(1.5, 2.4, 40, crate::rgb(120, 90, 70));
        let text = crate::surface_text::SurfaceText::cylinder_patch(
            &font, "VOX", 1.5, 0.8, 110.0, 0.012,
            crate::surface_text::SurfaceTextStyle::new(crate::rgb(255, 220, 0)).bold(),
        );
        let mut cape = crate::cloth::Cloth::cape(
            Vec3::new(-0.5, 1.9, -0.4), Vec3::new(0.5, 1.9, -0.4), 1.5, 18, 14,
        );
        cape.config.wind = Vec3::new(1.0, 1.2, -6.0);
        for _ in 0..90 {
            cape.step(1.0 / 60.0);
        }
        let cape_mesh = cape.mesh(crate::rgb(170, 30, 44));
        let cam = Camera3D::orbit(Vec3::new(0.0, 1.2, 0.0), 7.0, 24.0, 10.0);
        let mut scene = Scene3D::new(cam);
        scene.background = Some(crate::rgb(24, 30, 48));
        let objects = vec![
            StyledObject3D::new(Object3D::new(&drum, Transform3D::at(0.0, 0.4, -1.2)))
                .with_material(Material3D::default().smooth()),
            text.styled(Transform3D::at(0.0, 0.7, -1.2)),
            StyledObject3D::new(Object3D::new(&cape_mesh, Transform3D::identity()))
                .with_material(Material3D::default().smooth()),
        ];
        let q = Quality3D::final_quality();
        let cpu = render_scene3d_styled(&scene, &objects, &q, 200, 260);
        let gpu = renderer.render(&scene, &objects, &q, 200, 260).expect("render GPU");
        let mut diff = 0u64;
        for (a, b) in cpu.data().iter().zip(gpu.pixmap.data()) {
            diff += (*a as i32 - *b as i32).unsigned_abs() as u64;
        }
        let mean = diff as f64 / cpu.data().len() as f64;
        let psnr = if mean > 0.0 {
            let mse = cpu.data().iter().zip(gpu.pixmap.data())
                .map(|(a, b)| { let d = *a as f64 - *b as f64; d * d })
                .sum::<f64>() / cpu.data().len() as f64;
            10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10()
        } else { 99.0 };
        eprintln!(
            "decal+kain adapter {} software={} mean_abs_diff={mean:.2} PSNR={psnr:.1} dB",
            gpu.adapter.name, gpu.adapter.is_software()
        );
        assert!(mean < 20.0, "paritas decal/kain meleset: mean {mean}");
        // Tinta kuning decal harus ada di kedua renderer.
        for (label, pm) in [("cpu", &cpu), ("gpu", &gpu.pixmap)] {
            let yellow = pm.data().chunks_exact(4)
                .filter(|px| px[0] > 140 && px[1] > 110 && px[2] < 100)
                .count();
            assert!(yellow > 60, "{label} tinta decal {yellow}");
        }
    }
}
