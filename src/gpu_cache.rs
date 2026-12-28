//! Cache persisten untuk pipeline GPU: buffer pool per slot in-flight
//! dan texture cache LRU, agar `encode_frame` tidak lagi memanggil
//! `create_buffer`/`create_texture` + upload ulang tiap frame.
//!
//! Putaran keempat (28 Dec 2026, desain Gemini): TextureCache
//! direstrukturisasi dua fase — Fase 1 `ensure` (&mut, sebelum
//! pass: upload tekstur + buat BindGroup sekali, simpan
//! `CachedImage { texture, bind_group }`), Fase 2
//! `get_bind_group` (&self immutable di dalam pass). Eviction
//! hanya di luar jendela in-flight dan tidak pernah menyentuh
//! `used_this_frame`; bila satu frame memakai tekstur unik
//! melebihi `max_entries`, kapasitas efektif naik sementara
//! sebesar working set frame itu (bukan panic/OOM/leak), lalu
//! eviction kembali ke `max_entries` sesudah jendela lewat.
//! Ditambah `FrameBufferPool` murni std: pool 3-4 `Vec<u8>`
//! seukuran frame yang di-recycle sesudah encode, menghemat
//! alokasi 8,3 MB/frame di 1080x1920 dan menyiapkan transisi
//! encoder thread nanti (yang sendiri menunggu angka T4).
//!
//! Kredit: desain modul ini dari Gemini (kolaborator AI) pada putaran
//! kedua kolaborasi upgrade pipeline GPU vox-engine, 28 Dec 2026 —
//! komponen `next_aligned_capacity`, `ArenaCursor` append-only,
//! `LruTracker` frame-stamp, `texture_key_rgba8` FNV-1a,
//! `PersistentBufferPool`, dan `TextureCache` LRU, termasuk catatan
//! desain pentingnya: dengan pipelining in_flight=3 jangan timpa
//! uniform/vertex yang masih dibaca GPU frame N-1; pakai satu arena
//! per slot ring dan reset sesudah slot selesai di-drain. Kode
//! ditulis ipayy mengikuti spesifikasi itu (teks asli Gemini tidak
//! tersimpan sebagai file di workspace), lalu diuji/diintegrasikan
//! di sini. Lihat docs/KOLABORASI_GEMINI.md.

/// Kapasitas berikutnya untuk buffer persisten: tumbuh geometris
/// (pangkat dua dari kapasitas lama) sampai menampung `needed`,
/// lalu dibulatkan ke kelipatan `align`. `create_buffer` hanya
/// dipanggil bila hasil fungsi ini melebihi kapasitas sekarang.
pub fn next_aligned_capacity(current: u64, needed: u64, align: u64) -> u64 {
    let align = align.max(1);
    let mut cap = current.max(align);
    while cap < needed {
        cap = cap.saturating_mul(2);
    }
    cap.div_ceil(align) * align
}

/// Kursor arena append-only murni std: alokasi berurutan dengan
/// alignment di dalam satu buffer besar, `reset` mengembalikan
/// kursor ke awal. Dipakai per slot in-flight — reset hanya sah
/// sesudah slot selesai di-drain (GPU tidak lagi membaca isinya).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaCursor {
    capacity: u64,
    offset: u64,
}

impl ArenaCursor {
    pub fn new(capacity: u64) -> Self {
        Self { capacity, offset: 0 }
    }

    /// Alokasikan `size` byte selaras `align`; `None` bila tidak
    /// muat (caller menumbuhkan buffer lewat
    /// `next_aligned_capacity` lalu mencoba lagi).
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        let start = self.offset.div_ceil(align) * align;
        let end = start.checked_add(size)?;
        if end > self.capacity {
            return None;
        }
        self.offset = end;
        Some(start)
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    pub fn used(&self) -> u64 {
        self.offset
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn set_capacity(&mut self, capacity: u64) {
        self.capacity = capacity;
    }
}

/// Pelacak LRU murni std dengan stempel frame: tiap `touch`
/// mencatat frame terakhir kunci dipakai; `evict_candidates`
/// mengembalikan kunci tertua yang sudah tidak disentuh melewati
/// jendela perlindungan (frame in-flight yang mungkin masih
/// membacanya di GPU), sampai jumlah entri <= kapasitas.
#[derive(Debug, Clone)]
pub struct LruTracker<K: Clone + Eq + std::hash::Hash> {
    capacity: usize,
    last_used: std::collections::HashMap<K, u64>,
}

impl<K: Clone + Eq + std::hash::Hash> LruTracker<K> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            last_used: std::collections::HashMap::new(),
        }
    }

    /// Catat pemakaian kunci pada frame ini. Mengembalikan true
    /// bila kunci baru (caller perlu mengunggah isinya).
    pub fn touch(&mut self, key: &K, frame_id: u64) -> bool {
        self.last_used.insert(key.clone(), frame_id).is_none()
    }

    pub fn contains(&self, key: &K) -> bool {
        self.last_used.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.last_used.len()
    }

    pub fn is_empty(&self) -> bool {
        self.last_used.is_empty()
    }

    /// Kapasitas dasar (`max_entries`) pelacak ini.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Kunci yang boleh dibuang sekarang: tertua dulu, hanya yang
    /// terakhir dipakai sebelum `frame_id - protect_frames`
    /// (tidak mungkin masih dibaca frame in-flight), tidak pernah
    /// yang dipakai frame ini sendiri (`used_this_frame`, audit
    /// risiko putaran keempat Gemini — eksplisit, bukan hanya
    /// efek samping cutoff), dan hanya sebanyak kelebihan di
    /// atas kapasitas. Kunci terpilih langsung dikeluarkan dari
    /// pelacak.
    pub fn evict_candidates(&mut self, frame_id: u64, protect_frames: u64) -> Vec<K> {
        self.evict_candidates_with_capacity(frame_id, protect_frames, self.capacity)
    }

    /// Seperti `evict_candidates`, tetapi dengan kapasitas
    /// efektif sekali pakai. Dipakai fallback kapasitas Gemini:
    /// bila `used_this_frame` melebihi `max_entries`, kapasitas
    /// efektif = ukuran working set frame itu, jadi tidak ada
    /// entri frame ini yang dipaksa keluar (dan tidak ada panic/
    /// OOM/leak); frame berikutnya eviction kembali ke kapasitas
    /// dasar sesudah jendela in-flight lewat.
    pub fn evict_candidates_with_capacity(
        &mut self,
        frame_id: u64,
        protect_frames: u64,
        effective_capacity: usize,
    ) -> Vec<K> {
        let excess = self.last_used.len().saturating_sub(effective_capacity.max(1));
        if excess == 0 {
            return Vec::new();
        }
        let cutoff = frame_id.saturating_sub(protect_frames);
        let mut sorted: Vec<(u64, K)> = self
            .last_used
            .iter()
            .filter(|(_, &used)| used < cutoff && used != frame_id)
            .map(|(k, &used)| (used, k.clone()))
            .collect();
        sorted.sort_by_key(|(used, _)| *used);
        let evicted: Vec<K> = sorted.into_iter().take(excess).map(|(_, k)| k).collect();
        for k in &evicted {
            self.last_used.remove(k);
        }
        evicted
    }
}

/// Pool buffer frame reusable murni std (desain Gemini putaran
/// keempat): 3-4 `Vec<u8>` seukuran satu frame RGBA8 yang
/// di-recycle sesudah encode, menggantikan alokasi baru
/// 8,3 MB/frame di 1080x1920. `acquire` mengambil dari free
/// list bila ada, `release` mengembalikan (kelebihan di atas
/// `max_buffers` dibuang, jadi pool tidak tumbuh tanpa batas).
/// Menyiapkan transisi encoder thread nanti: buffer yang sama
/// kelak dikirim ke thread encode lalu kembali ke pool ini.
#[derive(Debug, Clone)]
pub struct FrameBufferPool {
    frame_bytes: usize,
    max_buffers: usize,
    free: Vec<Vec<u8>>,
    /// Alokasi sungguhan vs pakai ulang (bukti, dicetak stats).
    pub allocations: u64,
    pub reuses: u64,
}

impl FrameBufferPool {
    pub fn new(frame_bytes: usize, max_buffers: usize) -> Self {
        Self {
            frame_bytes,
            max_buffers: max_buffers.max(1),
            free: Vec::new(),
            allocations: 0,
            reuses: 0,
        }
    }

    /// Buffer seukuran frame siap ditimpa penuh oleh pemanggil
    /// (isi lama tidak dibersihkan — pemanggil wajib menulis
    /// seluruh `frame_bytes`).
    pub fn acquire(&mut self) -> Vec<u8> {
        match self.free.pop() {
            Some(mut buf) => {
                buf.resize(self.frame_bytes, 0);
                self.reuses += 1;
                buf
            }
            None => {
                self.allocations += 1;
                vec![0u8; self.frame_bytes]
            }
        }
    }

    /// Kembalikan buffer sesudah encode selesai. Buffer yang
    /// kapasitasnya kurang dari satu frame tidak disimpan
    /// (tidak berguna untuk frame berikutnya).
    pub fn release(&mut self, buf: Vec<u8>) {
        if buf.capacity() >= self.frame_bytes && self.free.len() < self.max_buffers {
            self.free.push(buf);
        }
    }

    pub fn pooled(&self) -> usize {
        self.free.len()
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Ukuran frame berubah: buang buffer lama (ukurannya salah
    /// untuk frame baru), hitungan alokasi/pakai ulang tetap
    /// berlanjut monoton.
    pub fn resize_frame(&mut self, frame_bytes: usize) {
        if frame_bytes != self.frame_bytes {
            self.frame_bytes = frame_bytes;
            self.free.clear();
        }
    }
}

/// Kunci tekstur RGBA8: FNV-1a 64-bit atas dimensi tiap level mip
/// dan seluruh byte pikselnya. Tekstur sama persis (isi + ukuran +
/// jumlah level) menghasilkan kunci sama; beda satu byte saja
/// hampir pasti beda kunci.
pub fn texture_key_rgba8(levels: &[(u32, u32, &[u8])]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(PRIME);
        }
    };
    mix(&(levels.len() as u64).to_le_bytes());
    for (w, h, data) in levels {
        mix(&w.to_le_bytes());
        mix(&h.to_le_bytes());
        mix(&(data.len() as u64).to_le_bytes());
        mix(data);
    }
    hash
}

// ============================================================================
// Implementasi GPU (wgpu)
// ============================================================================
#[cfg(feature = "gpu")]
pub mod gpu {
    use super::{next_aligned_capacity, texture_key_rgba8, LruTracker};
    use crate::tiny_skia::Pixmap;

    /// Satu buffer GPU persisten yang hanya dibuat ulang bila
    /// kapasitasnya kurang (tumbuh geometris). Satu pool per
    /// (slot in-flight, peran buffer) — lihat catatan Gemini di
    /// header modul: jangan berbagi pool antar frame in-flight.
    pub struct PersistentBufferPool {
        label: &'static str,
        usage: wgpu::BufferUsages,
        buffer: Option<wgpu::Buffer>,
        capacity: u64,
        /// Berapa kali `create_buffer` benar-benar dipanggil
        /// (bukti cache bekerja, dicetak benchmark).
        pub creations: u64,
        /// Counter monoton u64 (audit risiko pertama Gemini
        /// putaran keempat): naik tepat satu tiap buffer dibuat
        /// ulang, tidak pernah reset/mundur, bukan pointer/ID
        /// internal wgpu. Kunci bind group cache per slot —
        /// bind group lama menunjuk buffer lama.
        pub generation: u64,
    }

    impl PersistentBufferPool {
        pub fn new(label: &'static str, usage: wgpu::BufferUsages) -> Self {
            Self {
                label,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                buffer: None,
                capacity: 0,
                creations: 0,
                generation: 0,
            }
        }

        /// Tulis `bytes` ke awal buffer (menumbuhkannya dulu bila
        /// perlu) dan kembalikan referensi buffer siap bind/draw
        /// beserta generasinya (berubah hanya bila buffer dibuat
        /// ulang; bind group cache memakai ini sebagai kunci).
        /// Pemanggil wajib memastikan GPU sudah selesai membaca isi
        /// lama (slot sudah di-drain / jalur sinkron sudah poll).
        pub fn write<'a>(
            &'a mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            bytes: &[u8],
        ) -> (&'a wgpu::Buffer, u64) {
            let needed = (bytes.len() as u64).max(4);
            if self.buffer.is_none() || self.capacity < needed {
                self.capacity = next_aligned_capacity(self.capacity, needed, 256);
                self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(self.label),
                    size: self.capacity,
                    usage: self.usage,
                    mapped_at_creation: false,
                }));
                self.creations += 1;
                self.generation += 1;
            }
            let buffer = self.buffer.as_ref().expect("buffer baru dibuat");
            if !bytes.is_empty() {
                queue.write_buffer(buffer, 0, bytes);
            }
            (buffer, self.generation)
        }

        pub fn capacity(&self) -> u64 {
            self.capacity
        }
    }

    /// Satu entri cache: tekstur + bind group-nya dibuat sekali
    /// saat upload (Fase 1), lalu dipinjam immutable di dalam
    /// pass (Fase 2). Bind group ikut ter-evict bersama
    /// teksturnya — tidak ada bind group yatim menunjuk view
    /// yang sudah dibuang.
    struct CachedImage {
        // Disimpan agar tekstur tetap hidup selama bind group
        // (yang memegang view-nya) dipakai.
        #[allow(dead_code)]
        texture: wgpu::Texture,
        bind_group: Option<wgpu::BindGroup>,
    }

    /// Cache tekstur gambar LRU dua fase (restrukturisasi desain
    /// Gemini putaran keempat): tekstur yang sama antar frame
    /// (aset episode yang sama) diunggah dan di-bind sekali.
    /// Aman dibagi antar slot in-flight karena isinya tidak
    /// pernah ditimpa sesudah upload; eviction hanya membuang
    /// entri di luar jendela frame in-flight dan bukan
    /// `used_this_frame`.
    ///
    /// Layout+sampler bind group img disimpan saat konstruksi
    /// (`with_bind_resources`, handle wgpu 22 tidak Clone jadi
    /// dibagi lewat Arc) agar Fase 1
    /// bisa membuat bind group tanpa meminjam renderer di tengah
    /// pass — inilah yang menunda bind group img di putaran
    /// ketiga.
    pub struct TextureCache {
        tracker: LruTracker<u64>,
        entries: std::collections::HashMap<u64, CachedImage>,
        layout: Option<std::sync::Arc<wgpu::BindGroupLayout>>,
        sampler: Option<std::sync::Arc<wgpu::Sampler>>,
        /// Frame yang sedang di-ensure + kunci uniknya: dasar
        /// perlindungan `used_this_frame` dan fallback kapasitas.
        used_frame: Option<u64>,
        overflow_frame: Option<u64>,
        used_this_frame: std::collections::HashSet<u64>,
        /// Upload sungguhan vs hit cache (bukti, dicetak benchmark).
        pub uploads: u64,
        pub hits: u64,
        /// `create_bind_group` img sungguhan (sekali per upload).
        pub bind_creations: u64,
        /// Entri yang benar-benar ter-evict.
        pub evictions: u64,
        /// Berapa kali working set satu frame melebihi
        /// `max_entries` dan kapasitas efektif dinaikkan
        /// sementara (fallback risiko ketiga Gemini).
        pub capacity_overflows: u64,
    }

    impl TextureCache {
        pub fn new(capacity: usize) -> Self {
            Self {
                tracker: LruTracker::new(capacity),
                entries: std::collections::HashMap::new(),
                layout: None,
                sampler: None,
                used_frame: None,
                overflow_frame: None,
                used_this_frame: std::collections::HashSet::new(),
                uploads: 0,
                hits: 0,
                bind_creations: 0,
                evictions: 0,
                capacity_overflows: 0,
            }
        }

        /// Cache dengan layout+sampler bind group img renderer:
        /// Fase 1 membuat bind group sekali per upload.
        pub fn with_bind_resources(
            capacity: usize,
            layout: std::sync::Arc<wgpu::BindGroupLayout>,
            sampler: std::sync::Arc<wgpu::Sampler>,
        ) -> Self {
            let mut cache = Self::new(capacity);
            cache.layout = Some(layout);
            cache.sampler = Some(sampler);
            cache
        }

        /// Fase 1 (&mut, SEBELUM pass): pastikan tekstur level
        /// mip ini ada di cache — upload + buat bind group hanya
        /// pada miss — catat sebagai `used_this_frame`, evict
        /// yang aman, dan kembalikan kuncinya untuk Fase 2.
        /// `protect_frames` = jumlah frame in-flight yang mungkin
        /// masih membaca tekstur lama di GPU.
        pub fn ensure(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            levels: &[Pixmap],
            frame_id: u64,
            protect_frames: u64,
        ) -> u64 {
            if self.used_frame != Some(frame_id) {
                self.used_frame = Some(frame_id);
                self.used_this_frame.clear();
            }
            let key_levels: Vec<(u32, u32, &[u8])> = levels
                .iter()
                .map(|pm| (pm.width(), pm.height(), pm.data()))
                .collect();
            let key = texture_key_rgba8(&key_levels);
            self.used_this_frame.insert(key);
            let is_new = self.tracker.touch(&key, frame_id);
            if !is_new && self.entries.contains_key(&key) {
                self.hits += 1;
                self.evict(frame_id, protect_frames);
                return key;
            }
            // Miss: upload seperti jalur lama persis, lalu bind
            // group dibuat sekali di sini (bukan per frame).
            let base = &levels[0];
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vox image texture (cache)"),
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
                queue.write_texture(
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
            let bind_group = match (&self.layout, &self.sampler) {
                (Some(layout), Some(sampler)) => {
                    let view = texture.create_view(&Default::default());
                    self.bind_creations += 1;
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("vox img bind (cache)"),
                        layout: &**layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&**sampler),
                            },
                        ],
                    }))
                }
                _ => None,
            };
            self.entries.insert(key, CachedImage { texture, bind_group });
            self.uploads += 1;
            self.evict(frame_id, protect_frames);
            key
        }

        /// Fase 2 (&self immutable, DI DALAM pass): bind group
        /// untuk kunci hasil Fase 1. `None` hanya bila cache
        /// dibuat tanpa layout+sampler atau kunci sudah
        /// ter-evict — pemanggil jatuh ke bind group dummy,
        /// tidak panic.
        pub fn get_bind_group(&self, key: u64) -> Option<&wgpu::BindGroup> {
            self.entries.get(&key).and_then(|e| e.bind_group.as_ref())
        }

        /// Eviction aman: hanya di luar jendela in-flight, tidak
        /// pernah `used_this_frame`. Bila working set frame ini
        /// melebihi `max_entries`, kapasitas efektif naik
        /// sementara sebesar working set itu (fallback Gemini:
        /// jangan panic/OOM/leak); entri berlebih di-trim frame
        /// berikutnya sesudah jendela lewat.
        fn evict(&mut self, frame_id: u64, protect_frames: u64) {
            let working_set = self.used_this_frame.len();
            if working_set > self.tracker.capacity()
                && self.overflow_frame != Some(frame_id)
            {
                self.overflow_frame = Some(frame_id);
                self.capacity_overflows += 1;
            }
            let effective = self.tracker.capacity().max(working_set);
            for evicted in self
                .tracker
                .evict_candidates_with_capacity(frame_id, protect_frames, effective)
            {
                if self.entries.remove(&evicted).is_some() {
                    self.evictions += 1;
                }
            }
        }

        pub fn len(&self) -> usize {
            self.entries.len()
        }

        pub fn is_empty(&self) -> bool {
            self.entries.is_empty()
        }
    }
}

// ============================================================================
// Unit Tests (murni std, bisa jalan di `cargo test` tanpa GPU)
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kapasitas_tumbuh_geometris_selaras() {
        // Muat: kapasitas lama dipertahankan (dibulatkan alignment).
        assert_eq!(next_aligned_capacity(1024, 512, 256), 1024);
        // Kurang: ganda sampai muat, lalu selaras 256.
        assert_eq!(next_aligned_capacity(1024, 1025, 256), 2048);
        assert_eq!(next_aligned_capacity(0, 100, 256), 256);
        assert_eq!(next_aligned_capacity(256, 100_000, 256) % 256, 0);
        assert!(next_aligned_capacity(256, 100_000, 256) >= 100_000);
    }

    #[test]
    fn arena_append_only_dan_reset() {
        let mut arena = ArenaCursor::new(1024);
        assert_eq!(arena.alloc(100, 256), Some(0));
        assert_eq!(arena.alloc(100, 256), Some(256));
        assert_eq!(arena.alloc(600, 1), Some(356));
        assert_eq!(arena.alloc(100, 1), None); // 956+100 > 1024
        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.alloc(1024, 1), Some(0));
    }

    #[test]
    fn lru_frame_stamp_dan_kunci_tekstur() {
        let mut lru = LruTracker::new(2);
        assert!(lru.touch(&"a", 0));
        assert!(lru.touch(&"b", 1));
        assert!(!lru.touch(&"a", 2)); // hit, stempel diperbarui
        assert!(lru.touch(&"c", 3));
        // Kelebihan 1; yang tertua "b" (frame 1), tapi jendela
        // perlindungan 3 frame menahannya di frame 3.
        assert!(lru.evict_candidates(3, 3).is_empty());
        assert_eq!(lru.evict_candidates(10, 3), vec!["b"]);
        assert_eq!(lru.len(), 2);

        let px = [255u8, 0, 0, 255];
        let sama = texture_key_rgba8(&[(1, 1, &px)]);
        assert_eq!(sama, texture_key_rgba8(&[(1, 1, &px)]));
        let beda_byte = [254u8, 0, 0, 255];
        assert_ne!(sama, texture_key_rgba8(&[(1, 1, &beda_byte)]));
        assert_ne!(sama, texture_key_rgba8(&[(2, 1, &px)]));
    }

    #[test]
    fn used_this_frame_dan_fallback_kapasitas() {
        // Risiko ketiga Gemini: satu frame memakai tekstur unik
        // melebihi max_entries — kapasitas efektif naik sebesar
        // working set, tidak ada entri frame ini yang ter-evict,
        // dan sesudah jendela in-flight lewat eviction kembali
        // ke kapasitas dasar.
        let mut lru = LruTracker::new(2);
        for k in ["a", "b", "c", "d"] {
            lru.touch(&k, 10);
        }
        // Working set frame 10 = 4 > kapasitas 2: efektif 4.
        assert!(lru.evict_candidates_with_capacity(10, 3, 4).is_empty());
        assert_eq!(lru.len(), 4);
        // Bahkan dengan kapasitas dasar pun used_this_frame
        // (frame 10) tidak pernah jadi kandidat, protect=0.
        assert!(lru.evict_candidates(10, 0).is_empty());
        // Frame 20, jendela 3 lewat: trim kembali ke 2, tertua
        // dulu (semua frame 10, urutan antar mereka bebas).
        let evicted = lru.evict_candidates(20, 3);
        assert_eq!(evicted.len(), 2);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.capacity(), 2);
    }

    #[test]
    fn frame_buffer_pool_recycle_terbatas() {
        let mut pool = FrameBufferPool::new(8_294_400, 4); // 1080x1920 RGBA8
        let a = pool.acquire();
        assert_eq!(a.len(), 8_294_400);
        assert_eq!((pool.allocations, pool.reuses), (1, 0));
        pool.release(a);
        let b = pool.acquire();
        assert_eq!((pool.allocations, pool.reuses), (1, 1));
        // Isi lama boleh tersisa; pemanggil menimpa penuh.
        pool.release(b);
        // Pool tidak tumbuh melewati max_buffers.
        let bufs: Vec<Vec<u8>> = (0..6).map(|_| pool.acquire()).collect();
        for buf in bufs {
            pool.release(buf);
        }
        assert_eq!(pool.pooled(), 4);
        // Buffer kekecilan tidak disimpan.
        let mut kecil = FrameBufferPool::new(1024, 2);
        kecil.release(vec![0u8; 16]);
        assert_eq!(kecil.pooled(), 0);
    }
}
