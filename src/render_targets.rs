//! Pool render target per slot in-flight: shadow/color/depth/
//! depth-packed/out tidak lagi dibuat ulang tiap frame, hanya
//! bila ukurannya berubah.
//!
//! Kredit: desain modul ini dari Gemini (kolaborator AI) pada
//! putaran ketiga kolaborasi upgrade pipeline GPU vox-engine,
//! 28 Dec 2026 — komponen `TargetSize`, `ReuseDecision`,
//! `should_recreate`, `FrameTargets` (color/depth/out), dan
//! `RenderTargetPool::get_or_create` per slot berdasarkan
//! (width, height), dengan prioritas pool ini sebelum bind group
//! cache dan dedicated encoder thread menunggu angka T4. Gemini
//! jujur belum meng-compile kodenya dan meminta format/usage
//! disesuaikan repo; di sini format/usage persis render target
//! yang sebelumnya dibuat per frame di `gpu.rs`, ditambah target
//! shadow dan depth-packed MRT yang memang ada di repo ini.
//! Kode ditulis ipayy mengikuti desain itu (teks asli Gemini
//! tidak tersimpan sebagai file di workspace), lalu diuji/
//! diintegrasikan di sini. Lihat docs/KOLABORASI_GEMINI.md.
//!
//! Satu pool per slot in-flight, sama seperti buffer pool
//! putaran kedua: frame yang masih dibaca GPU tidak boleh
//! targetnya ditimpa frame berikutnya. Jalur sinkron memakai
//! pool slotnya sendiri (aman: poll tiap frame). Audit risiko
//! kedua Gemini putaran keempat: kelima attachment yang dipakai
//! ulang — shadow depth, color, depth-packed MRT, scene depth,
//! post out — semuanya `LoadOp::Clear` di awal pass masing-
//! masing (tidak ada `LoadOp::Load` di gpu.rs), jadi isi lama
//! tidak pernah bocor ke frame berikutnya.

/// Ukuran seluruh render target satu frame. `render_*` adalah
/// ukuran scene sesudah SSAA (color/depth/depth-packed),
/// `out_*` ukuran akhir sesudah post, `shadow` sisi shadow-map
/// persegi bila shadow aktif.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetSize {
    pub render_width: u32,
    pub render_height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub shadow: Option<u32>,
}

/// Keputusan pool untuk frame berikutnya.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReuseDecision {
    /// Target yang ada persis seukuran yang diminta: pakai lagi.
    Reuse,
    /// Belum ada target, atau ukurannya beda: buat ulang.
    Recreate,
}

/// Murni std: target hanya dibuat ulang bila belum ada atau
/// ukurannya (termasuk shadow aktif/tidak dan sisinya) berubah.
pub fn should_recreate(current: Option<TargetSize>, wanted: TargetSize) -> ReuseDecision {
    match current {
        Some(size) if size == wanted => ReuseDecision::Reuse,
        _ => ReuseDecision::Recreate,
    }
}

// ============================================================================
// Implementasi GPU (wgpu)
// ============================================================================
#[cfg(feature = "gpu")]
pub mod gpu {
    use super::{should_recreate, ReuseDecision, TargetSize};

    /// Seluruh render target satu slot, format/usage persis yang
    /// dulu dibuat per frame di `encode_frame`:
    /// shadow Depth32Float binding+attachment, color Rgba8
    /// attachment+binding, depth Depth32Float attachment saja,
    /// depth-packed Rgba8 attachment+binding (MRT outline),
    /// out Rgba8 attachment+copy-src (readback).
    pub struct FrameTargets {
        pub size: TargetSize,
        /// Generasi pool saat target ini dibuat: counter
        /// monoton u64, naik tepat satu tiap pembuatan ulang,
        /// tidak pernah reset/mundur, bukan pointer/ID
        /// internal (audit risiko pertama Gemini putaran
        /// keempat). Kunci bind group cache per slot.
        pub generation: u64,
        pub shadow: Option<(wgpu::Texture, wgpu::TextureView)>,
        pub color: wgpu::Texture,
        pub color_view: wgpu::TextureView,
        pub depth: wgpu::Texture,
        pub depth_view: wgpu::TextureView,
        pub depth_packed: wgpu::Texture,
        pub depth_packed_view: wgpu::TextureView,
        pub out: wgpu::Texture,
        pub out_view: wgpu::TextureView,
    }

    fn make_target(
        device: &wgpu::Device,
        label: &'static str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    /// Pool satu slot in-flight. `get_or_create` mengembalikan
    /// target yang ada bila ukurannya sama; pembuatan ulang
    /// menaikkan `generation` (kunci bind group cache per slot:
    /// bind group lama menunjuk view target lama) dan
    /// `creations` menghitung `create_texture` sungguhan.
    pub struct RenderTargetPool {
        targets: Option<FrameTargets>,
        pub creations: u64,
        pub generation: u64,
    }

    impl Default for RenderTargetPool {
        fn default() -> Self {
            Self::new()
        }
    }

    impl RenderTargetPool {
        pub fn new() -> Self {
            Self { targets: None, creations: 0, generation: 0 }
        }

        pub fn get_or_create(
            &mut self,
            device: &wgpu::Device,
            size: TargetSize,
        ) -> &FrameTargets {
            let current = self.targets.as_ref().map(|t| t.size);
            if should_recreate(current, size) == ReuseDecision::Recreate {
                let shadow = size.shadow.map(|side| {
                    make_target(
                        device,
                        "vox shadow map (pool)",
                        side,
                        side,
                        wgpu::TextureFormat::Depth32Float,
                        wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    )
                });
                let (color, color_view) = make_target(
                    device,
                    "vox color (pool)",
                    size.render_width,
                    size.render_height,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let (depth, depth_view) = make_target(
                    device,
                    "vox depth (pool)",
                    size.render_width,
                    size.render_height,
                    wgpu::TextureFormat::Depth32Float,
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                );
                let (depth_packed, depth_packed_view) = make_target(
                    device,
                    "vox depth packed (pool)",
                    size.render_width,
                    size.render_height,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                );
                let (out, out_view) = make_target(
                    device,
                    "vox out (pool)",
                    size.out_width,
                    size.out_height,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                );
                self.creations += if shadow.is_some() { 5 } else { 4 };
                self.generation += 1;
                self.targets = Some(FrameTargets {
                    size,
                    generation: self.generation,
                    shadow,
                    color,
                    color_view,
                    depth,
                    depth_view,
                    depth_packed,
                    depth_packed_view,
                    out,
                    out_view,
                });
            }
            self.targets.as_ref().expect("target baru dibuat")
        }
    }
}

// ============================================================================
// Unit Tests (murni std, bisa jalan di `cargo test` tanpa GPU)
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    fn ukuran() -> TargetSize {
        TargetSize {
            render_width: 1080,
            render_height: 1920,
            out_width: 1080,
            out_height: 1920,
            shadow: Some(1024),
        }
    }

    #[test]
    fn reuse_hanya_bila_ukuran_persis_sama() {
        // Belum ada target: buat.
        assert_eq!(should_recreate(None, ukuran()), ReuseDecision::Recreate);
        // Ukuran sama persis: pakai lagi, frame demi frame.
        assert_eq!(
            should_recreate(Some(ukuran()), ukuran()),
            ReuseDecision::Reuse
        );
        // SSAA naik (render membesar, out sama): buat ulang.
        let ssaa = TargetSize { render_width: 2160, render_height: 3840, ..ukuran() };
        assert_eq!(should_recreate(Some(ukuran()), ssaa), ReuseDecision::Recreate);
        // Shadow mati atau sisi shadow berubah: buat ulang.
        let tanpa_shadow = TargetSize { shadow: None, ..ukuran() };
        assert_eq!(
            should_recreate(Some(ukuran()), tanpa_shadow),
            ReuseDecision::Recreate
        );
        let shadow_kecil = TargetSize { shadow: Some(512), ..ukuran() };
        assert_eq!(
            should_recreate(Some(ukuran()), shadow_kecil),
            ReuseDecision::Recreate
        );
        // Out berubah saja (resize jendela): buat ulang.
        let out_beda = TargetSize { out_width: 540, out_height: 960, ..ukuran() };
        assert_eq!(
            should_recreate(Some(ukuran()), out_beda),
            ReuseDecision::Recreate
        );
    }
}
