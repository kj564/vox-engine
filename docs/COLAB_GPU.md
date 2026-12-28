# Membuktikan backend GPU vox-engine di Google Colab

VM pengembangan vox-engine tidak punya GPU asli, jadi bukti perangkat
dilakukan di Colab GPU milik pengguna. Jalur ini manual dan sah:
notebook dijalankan sendiri di browser, tanpa SSH/remote-control.

## Langkah

1. Buka Google Colab, buat notebook baru, pilih
   **Runtime → Change runtime type → GPU** (T4/L4 apa pun yang
   diberikan gratis).
2. Upload `docs/colab-gpu.ipynb` dari repo ini, atau salin sel-selnya.
3. Jalankan semua sel berurutan. Sel patch menanam base64 semua file
   yang berubah sejak v0.7 ter-push (99b48d7) — `src/gpu.rs`,
   `src/readback_ring.rs`, `src/gpu_cache.rs`,
   `src/render_targets.rs`, `src/lib.rs`,
   `src/scene3d.rs`, `Cargo.toml`, `Cargo.lock`,
   `examples/gpu_showcase.rs`, `examples/gpu_pipeline_bench.rs`,
   README dan docs — identik byte-per-byte dengan working tree,
   karena `gpu.rs` kini bergantung modul readback ring + cache +
   render target pool (kolaborasi Gemini putaran 1–5: ring
   triple-buffering, buffer pool + texture cache dua fase
   ensure/get_bind_group, RenderTargetPool per slot in-flight,
   FrameBufferPool, metrik persentil steady-state satu run). Sel pemeriksaan Vulkan memasang
   userspace Vulkan NVIDIA yang tidak ada di image Colab (driver-nya
   compute-only: tanpa loader, tanpa `libGLX_nvidia`/`nvidia_icd.json`;
   backend Linux wajib Vulkan, GLES/GL sengaja dikeluarkan karena
   GLSL-nya menolak textureLoad depth — depth outline kini lewat
   attachment warna terpaket). Dua lapis: pertama
   `apt-get install libvulkan1 vulkan-tools libnvidia-gl-<seri driver>`
   (paket Ubuntu resmi berisi Vulkan ICD; seri dibaca dari
   `nvidia-smi`, mis. 580), lalu bila `vulkaninfo --summary` belum
   menyebut GPU-nya, installer `.run` NVIDIA resmi versi persis
   driver diekstrak saja (`--extract-only`, tanpa kernel module) ke
   `/opt/nvidia-vulkan`, ICD ditulis menunjuk `libEGL_nvidia.so.0`
   (headless tanpa X11), dan `VK_ICD_FILENAMES` + `LD_LIBRARY_PATH`
   diteruskan ke sel cargo. Sel itu berhenti dengan diagnostik persis
   (isi ICD, `ldconfig`, stderr `vulkaninfo`) bila GPU tetap tidak
   muncul; output `vulkaninfo` harus menyebut Tesla T4. Sel terakhir
   menampilkan frame hasil
   CPU vs GPU dan mencetak:
   - nama adapter + backend (harus GPU NVIDIA, bukan llvmpipe),
   - mean_abs_diff + PSNR paritas,
   - benchmark ms/frame CPU vs GPU 540×960,
   - dari `gpu_pipeline_bench`: persentil steady-state
     p50/p95/max per tahap cpu_record/gpu_wait/poll_wait/
     strip_padding_memcpy/encode (cold start 5 frame terpisah),
     throughput fps + readback MB/s, rasio upload/hit/eviction
     TextureCache + capacity bump, statistik render target +
     bind group per slot, frame buffer alokasi/pakai ulang, dan
     environment adapter/driver/ffmpeg_flags; checksum sinkron
     dan pipelined harus sama (paritas bit-per-bit).
   - ringkasan `nvidia-smi dmon -s u` yang jalan di background
     selama `gpu_pipeline_bench`: kolom sm + enc (rata-rata dan
     maks persen), supaya utilisasi GPU dan NVENC terbaca satu
     run dengan metrik engine. Encode bench adalah proksi
     checksum CPU, jadi enc wajar mendekati nol sampai jalur
     NVENC dipakai contoh episode.
4. Unduh `out/gpu-showcase-*.png` dari panel Files bila mau bukti
   visual; kirim output teks sel terakhir untuk dicatat.

## Yang dibuktikan dan yang tidak

- Terbukti bila adapter NVIDIA muncul dan showcase selesai:
  backend wgpu Vulkan (bukan GLES) jalan di GPU asli, paritas frame terukur,
  angka ms/frame perangkat itu.
- Angka benchmark termasuk upload vertex + readback piksel tiap
  frame (jalur video butuh piksel kembali ke CPU untuk ffmpeg),
  jadi itu angka jujur ujung-ke-ujung, bukan render murni.
- Sesi Colab gratis bisa terputus dan GPU-nya berganti; catat nama
  adapter dari output, bukan asumsi.

## Manual tanpa notebook

```bash
nvidia-smi   # catat seri driver, mis. 580.82.07 -> seri 580
sudo apt-get update
sudo apt-get install -y libvulkan1 vulkan-tools libglvnd0 libegl1 libglx0 libnvidia-gl-580
ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/   # harus ada ICD NVIDIA
export VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/*nvidia*.json /etc/vulkan/icd.d/*nvidia*.json 2>/dev/null | head -1)
vulkaninfo --summary   # harus menyebut Tesla T4
# Bila belum muncul (versi userspace apt tidak cocok kernel), ekstrak
# .run resmi versi persis driver tanpa memasang kernel module:
#   curl -fL -O https://download.nvidia.com/XFree86/Linux-x86_64/580.82.07/NVIDIA-Linux-x86_64-580.82.07.run
#   sh NVIDIA-Linux-x86_64-580.82.07.run --extract-only
#   salin lib*.so* hasil ekstrak ke /opt/nvidia-vulkan/lib, symlink
#   libEGL_nvidia.so.0, tulis nvidia_icd.json menunjuk library itu,
#   lalu export VK_ICD_FILENAMES=/opt/nvidia-vulkan/nvidia_icd.json
#   dan LD_LIBRARY_PATH=/opt/nvidia-vulkan/lib:$LD_LIBRARY_PATH
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
export PATH="$HOME/.cargo/bin:$PATH"
git clone https://github.com/kj564/vox-engine.git
cd vox-engine
cargo run --release --features gpu --example gpu_showcase
nvidia-smi dmon -s u -d 1 > /tmp/dmon.txt &
DMON=$!
cargo run --release --features gpu --example gpu_pipeline_bench
kill $DMON; cat /tmp/dmon.txt   # baca kolom sm + enc
```

Catatan: contoh `gpu_showcase` mandiri dari repo ter-push (tidak
butuh aset/contoh episode yang belum ter-commit).
