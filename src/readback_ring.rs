//! Async triple-buffered staging ring buffer untuk wgpu readback tanpa stall per frame.
//!
//! Kredit: modul ini ditulis Gemini (kolaborator AI) pada putaran pertama
//! kolaborasi upgrade pipeline GPU vox-engine, 28 Dec 2026, dan diuji /
//! diintegrasikan ipayy. Lihat docs/KOLABORASI_GEMINI.md.
//!
//! Catatan alignment wgpu: `bytes_per_row` pada `copy_texture_to_buffer` wajib
//! kelipatan `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256 byte).

pub const WGPU_ROW_ALIGNMENT: u32 = 256;

/// Menghitung layout byte untuk readback RGBA8 (4 byte/piksel) yang selaras 256 byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadbackLayout {
    pub width: u32,
    pub height: u32,
    pub unpadded_bytes_per_row: u32,
    pub padded_bytes_per_row: u32,
    pub buffer_size: u64,
}

impl ReadbackLayout {
    pub fn rgba8(width: u32, height: u32) -> Self {
        let unpadded_bytes_per_row = width.checked_mul(4).expect("width overflow");
        let align = WGPU_ROW_ALIGNMENT;
        let padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) / align) * align;
        let buffer_size = (padded_bytes_per_row as u64)
            .checked_mul(height as u64)
            .expect("buffer size overflow");

        Self {
            width,
            height,
            unpadded_bytes_per_row,
            padded_bytes_per_row,
            buffer_size,
        }
    }

    /// Membuang padding row dari mapped buffer GPU menjadi Vec<u8> rapat (width * height * 4).
    /// Aman dipanggil dari thread encoder/post-process.
    pub fn strip_padding_into(&self, mapped: &[u8], out: &mut Vec<u8>) {
        let row_len = self.unpadded_bytes_per_row as usize;
        let stride = self.padded_bytes_per_row as usize;
        let needed = row_len * self.height as usize;

        out.clear();
        out.reserve(needed);

        for y in 0..self.height as usize {
            let start = y * stride;
            out.extend_from_slice(&mapped[start..start + row_len]);
        }
    }
}

/// Mesin status murni (tanpa wgpu) untuk mengatur giliran slot ring buffer.
/// Memastikan tidak ada `map_async` pada slot yang masih belum di-unmap.
#[derive(Debug, Clone)]
pub struct RingScheduler {
    capacity: usize,
    write_cursor: usize,
    in_flight_frames: std::collections::VecDeque<(usize, u64)>, // (slot_index, frame_id)
}

impl RingScheduler {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity >= 2, "Ring buffer minimal butuh 2 slot untuk pipelining");
        Self {
            capacity,
            write_cursor: 0,
            in_flight_frames: std::collections::VecDeque::with_capacity(capacity),
        }
    }

    /// Mengembalikan slot yang harus dipakai untuk `copy_texture_to_buffer` frame ini,
    /// dan opsional mengembalikan `(slot_siap_baca, frame_id)` jika ring sudah penuh
    /// dan slot tertua harus di-drain terlebih dahulu.
    pub fn begin_frame(&mut self, frame_id: u64) -> (usize, Option<(usize, u64)>) {
        let to_drain = if self.in_flight_frames.len() >= self.capacity {
            self.in_flight_frames.pop_front()
        } else {
            None
        };

        let slot = self.write_cursor;
        self.write_cursor = (self.write_cursor + 1) % self.capacity;
        self.in_flight_frames.push_back((slot, frame_id));

        (slot, to_drain)
    }

    /// Ambil sisa frame yang masih di dalam antrean saat episode selesai (flush akhir).
    pub fn drain_remaining(&mut self) -> Option<(usize, u64)> {
        self.in_flight_frames.pop_front()
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight_frames.len()
    }
}

// ============================================================================
// Implementasi GPU (wgpu)
// ============================================================================
#[cfg(feature = "gpu")]
pub mod gpu {
    use super::{ReadbackLayout, RingScheduler};
    use std::sync::mpsc;

    /// Kegagalan readback sebagai nilai, bukan panic (putaran kedua
    /// kolaborasi Gemini): diteruskan `enqueue_and_poll` /
    /// `flush_next` / `drain_oldest` ke pemanggil.
    #[derive(Debug)]
    pub enum ReadbackError {
        /// Slot di-drain sebelum `mark_submitted` dipanggil.
        SlotNotSubmitted,
        /// Channel callback `map_async` terputus.
        ChannelDropped,
        /// `map_async` sendiri gagal di sisi wgpu.
        BufferAsync(wgpu::BufferAsyncError),
    }

    impl std::fmt::Display for ReadbackError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::SlotNotSubmitted => {
                    write!(f, "slot readback di-drain sebelum mark_submitted")
                }
                Self::ChannelDropped => write!(f, "channel map_async readback terputus"),
                Self::BufferAsync(e) => write!(f, "map_async readback gagal: {e:?}"),
            }
        }
    }

    impl std::error::Error for ReadbackError {}

    /// Pemecahan waktu drain (Gemini putaran kelima): menunggu
    /// GPU/map selesai vs menyalin baris tanpa padding di CPU.
    /// Keduanya dulu tercampur di satu angka gpu_wait.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct DrainTiming {
        pub poll_wait_ms: f64,
        pub strip_padding_ms: f64,
    }

    impl DrainTiming {
        pub fn total_ms(&self) -> f64 {
            self.poll_wait_ms + self.strip_padding_ms
        }
    }

    pub struct ReadbackRing {
        layout: ReadbackLayout,
        scheduler: RingScheduler,
        buffers: Vec<wgpu::Buffer>,
        pending_rx: Vec<Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>>,
    }

    impl ReadbackRing {
        /// `in_flight` idealnya 3 (triple buffering) di Tesla T4.
        pub fn new(device: &wgpu::Device, width: u32, height: u32, in_flight: usize) -> Self {
            let layout = ReadbackLayout::rgba8(width, height);
            let mut buffers = Vec::with_capacity(in_flight);
            let mut pending_rx = Vec::with_capacity(in_flight);

            for i in 0..in_flight {
                buffers.push(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("vox_readback_slot_{}", i)),
                    size: layout.buffer_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }));
                pending_rx.push(None);
            }

            Self {
                layout,
                scheduler: RingScheduler::new(in_flight),
                buffers,
                pending_rx,
            }
        }

        pub fn layout(&self) -> ReadbackLayout {
            self.layout
        }

        /// Mencatat perintah `copy_texture_to_buffer` ke slot ring berikutnya.
        /// Mengembalikan `(write_slot, frame_tertua_yang_di_drain)`;
        /// `write_slot` wajib diteruskan ke `mark_submitted` sesudah
        /// `queue.submit`. (Penyesuaian integrasi ipayy dari catatan
        /// Gemini sendiri di akhir jawabannya: versi aslinya hanya
        /// mengembalikan frame yang di-drain, sehingga caller tidak
        /// tahu slot mana yang harus di-`mark_submitted`.)
        pub fn enqueue_and_poll(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            color_texture: &wgpu::Texture,
            frame_id: u64,
            out_buf: &mut Vec<u8>,
        ) -> Result<(usize, Option<(u64, DrainTiming)>), ReadbackError> {
            let drained_frame = self.drain_oldest(device, out_buf)?;
            let write_slot = self.enqueue_copy(encoder, color_texture, frame_id);
            Ok((write_slot, drained_frame))
        }

        /// Drain frame tertua bila ring penuh, TANPA mencatat copy
        /// baru. Dipakai jalur pipelined agar slot yang bebas
        /// diketahui (dan pool buffer per slot aman ditimpa)
        /// sebelum frame berikutnya di-encode — catatan Gemini
        /// putaran kedua.
        pub fn drain_oldest(
            &mut self,
            device: &wgpu::Device,
            out_buf: &mut Vec<u8>,
        ) -> Result<Option<(u64, DrainTiming)>, ReadbackError> {
            // Ring penuh berarti frame berikutnya akan memakai ulang
            // slot tertua; scheduler baru memutuskannya di
            // begin_frame, jadi di sini cukup periksa kepenuhan.
            if self.scheduler.in_flight_count() < self.buffers.len() {
                return Ok(None);
            }
            match self.scheduler.drain_remaining() {
                Some((read_slot, old_frame_id)) => {
                    let timing = self.drain_slot(device, read_slot, out_buf)?;
                    Ok(Some((old_frame_id, timing)))
                }
                None => Ok(None),
            }
        }

        /// Catat copy tekstur hasil ke slot ring berikutnya;
        /// kembalikan slot untuk `mark_submitted` sesudah submit.
        /// Panggil `drain_oldest` dulu bila ring mungkin penuh.
        pub fn enqueue_copy(
            &mut self,
            encoder: &mut wgpu::CommandEncoder,
            color_texture: &wgpu::Texture,
            frame_id: u64,
        ) -> usize {
            let (write_slot, to_drain) = self.scheduler.begin_frame(frame_id);
            debug_assert!(
                to_drain.is_none(),
                "enqueue_copy tanpa drain_oldest saat ring penuh"
            );
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: color_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &self.buffers[write_slot],
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(self.layout.padded_bytes_per_row),
                        rows_per_image: Some(self.layout.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.layout.width,
                    height: self.layout.height,
                    depth_or_array_layers: 1,
                },
            );

            write_slot
        }

        /// Panggil SETELAH `queue.submit(...)` untuk memicu `map_async` pada slot yang baru diisi.
        pub fn mark_submitted(&mut self, slot: usize) {
            let slice = self.buffers[slot].slice(..);
            let (tx, rx) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.pending_rx[slot] = Some(rx);
        }

        /// Flush semua frame sisa di akhir render shot/episode.
        pub fn flush_next(
            &mut self,
            device: &wgpu::Device,
            out_buf: &mut Vec<u8>,
        ) -> Result<Option<(u64, DrainTiming)>, ReadbackError> {
            match self.scheduler.drain_remaining() {
                Some((slot, frame_id)) => {
                    let timing = self.drain_slot(device, slot, out_buf)?;
                    Ok(Some((frame_id, timing)))
                }
                None => Ok(None),
            }
        }

        fn drain_slot(
            &mut self,
            device: &wgpu::Device,
            slot: usize,
            out_buf: &mut Vec<u8>,
        ) -> Result<DrainTiming, ReadbackError> {
            let rx = self.pending_rx[slot]
                .take()
                .ok_or(ReadbackError::SlotNotSubmitted)?;

            // Hanya menunggu slot TERTUA (yang sudah dikirim 2-3 frame sebelumnya)
            let poll_started = std::time::Instant::now();
            device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| ReadbackError::ChannelDropped)?
                .map_err(ReadbackError::BufferAsync)?;
            let poll_wait_ms = poll_started.elapsed().as_secs_f64() * 1000.0;

            let strip_started = std::time::Instant::now();
            {
                let view = self.buffers[slot].slice(..).get_mapped_range();
                self.layout.strip_padding_into(&view, out_buf);
            }
            self.buffers[slot].unmap();
            Ok(DrainTiming {
                poll_wait_ms,
                strip_padding_ms: strip_started.elapsed().as_secs_f64() * 1000.0,
            })
        }
    }
}

// ============================================================================
// Unit Tests (murni std, bisa jalan di `cargo test` tanpa GPU / feature gpu)
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_1080x1920() {
        let layout = ReadbackLayout::rgba8(1080, 1920);
        // 1080 * 4 = 4320 byte. Kelipatan 256 di atas 4320 adalah 4352 (17 * 256).
        assert_eq!(layout.unpadded_bytes_per_row, 4320);
        assert_eq!(layout.padded_bytes_per_row, 4352);
        assert_eq!(layout.padded_bytes_per_row % WGPU_ROW_ALIGNMENT, 0);
        assert_eq!(layout.buffer_size, 4352u64 * 1920u64);
    }

    #[test]
    fn strip_padding_removes_extra_bytes() {
        let layout = ReadbackLayout::rgba8(2, 2); // unpadded 8, padded 256
        let mut fake_mapped = vec![0xAAu8; layout.buffer_size as usize];
        // Isi 2 baris pertama dengan pola berbeda
        for i in 0..8 {
            fake_mapped[i] = i as u8;
            fake_mapped[256 + i] = (10 + i) as u8;
        }
        let mut out = Vec::new();
        layout.strip_padding_into(&fake_mapped, &mut out);
        assert_eq!(out, vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17]);
    }

    #[test]
    fn scheduler_triple_buffer_order() {
        let mut sched = RingScheduler::new(3);
        assert_eq!(sched.begin_frame(0), (0, None));
        assert_eq!(sched.begin_frame(1), (1, None));
        assert_eq!(sched.begin_frame(2), (2, None));
        // Frame ke-3 harus me-drain frame 0 (slot 0) dan menulis balik ke slot 0
        assert_eq!(sched.begin_frame(3), (0, Some((0, 0))));
        assert_eq!(sched.begin_frame(4), (1, Some((1, 1))));
        assert_eq!(sched.drain_remaining(), Some((2, 2)));
        assert_eq!(sched.drain_remaining(), Some((0, 3)));
        assert_eq!(sched.drain_remaining(), Some((1, 4)));
        assert_eq!(sched.drain_remaining(), None);
    }
}
