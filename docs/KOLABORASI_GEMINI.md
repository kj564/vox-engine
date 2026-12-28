# Kolaborasi Gemini — upgrade pipeline GPU vox-engine

Gemini adalah kolaborator desain/kode untuk upgrade pipeline GPU,
bukan konsultan sekali jalan: brief dikirim ipayy, kode Gemini
di-compile dan diuji di workspace ini, hasilnya dikirim balik untuk
dikritik lagi, berputar sampai upgrade terasa. Kredit per modul ada
di header file-nya.

## Putaran 1 — 28 Dec 2026: async readback ring buffer

Brief: v0.8.0 di Tesla T4 Colab 5,7 ms/frame 540x960, tapi episode
penuh 59 shot 1080x1920 dua versi audio 22 menit, GPU 8% — pipeline
terikat CPU/encode.

Kritik Gemini, urutan bottleneck: (1) readback sinkron
`map_async` + `poll(Wait)` per frame, (2) post/subtitle/encode CPU
termasuk render visual dua kali untuk dua audio (seharusnya render
sekali lalu mux `-c:v copy`), (3) alokasi buffer/tekstur ulang tiap
frame, (4) in-flight frames = 1. Perbaikan terpenting menurutnya:
async readback ring buffer triple-buffering. Targetnya di T4:
wall-clock 18–35 ms/frame 1080x1920, utilisasi GPU 35–55%, episode
2–4 menit dengan ring buffer + NVENC `h264_nvenc`.

### Hasil uji kode Gemini apa adanya

Modul `readback_ring.rs` Gemini (ReadbackLayout alignment 256,
RingScheduler murni std, modul wgpu, 3 unit test) ditulis apa
adanya ke file terpisah dan diuji sebelum integrasi:

- Bagian murni std: compile + 3/3 unit test lolos apa adanya
  (`rustc --test`, tanpa crate eksternal).
- Bagian wgpu: compile apa adanya di wgpu 22.1 — nama
  `ImageCopyTexture`/`ImageCopyBuffer`/`Maintain::Wait` yang
  Gemini khawatirkan ternyata masih nama yang benar di 22.1, tidak
  ada penyesuaian API yang diperlukan. Tanpa warning.
- Satu penyesuaian integrasi, dari catatan Gemini sendiri:
  `enqueue_and_poll` kini mengembalikan `(write_slot, drained)`
  agar caller tahu slot untuk `mark_submitted` sesudah submit.

### Integrasi

- `src/readback_ring.rs` masuk crate (bagian std selalu tersedia,
  wgpu di balik feature `gpu`).
- `GpuRenderer::render` dipecah: `encode_frame` merekam shadow +
  scene + post tanpa submit/readback; `render` lama tetap jalur
  sinkron di atasnya, hasil tidak berubah.
- Jalur baru `GpuRenderer::pipeline(w, h, in_flight)` (`push` per
  frame, frame keluar tertunda, `finish` menguras) dan
  `render_sequence(inputs, w, h, in_flight, encode)`.
- Timer tiga tahap saran Gemini: `cpu_record` (bangun + upload +
  rekam), `gpu_wait` (drain ring), `encode` (callback pemanggil),
  dirangkum `GpuSequenceStats` yang bisa dicetak; `GpuFrame` juga
  membawa `cpu_record_ms`/`gpu_wait_ms`.
- `gpu_showcase` kini mencetak benchmark pipelined ring
  in_flight=3 + timer tiga tahap, supaya run Colab berikutnya
  langsung memberi angka T4 yang bisa dibandingkan.
- Contoh baru `gpu_pipeline_bench`: sinkron lawan pipelined,
  30 frame 540x960.

### Tes dan paritas

`cargo test --release --features gpu --lib`: **78/78 hijau**
(74 lama + 3 unit test Gemini + 1 tes baru). Tes baru
`pipelined_sama_persis_dengan_sinkron`: 5 frame bergerak 160x160
ring isi 3, piksel pipelined **identik bit-per-bit** dengan jalur
sinkron, urutan terjaga, timer terisi.

### Benchmark lokal llvmpipe (bukan GPU asli)

30 frame 540x960 final_quality, adapter llvmpipe software Vulkan,
VM berbagi CPU dengan lab — angka bising dan TIDAK memprediksi T4,
karena di llvmpipe kerja "GPU" adalah kerja CPU yang sama:

- Run 1: sinkron 182,85 ms/frame (cpu_record total 21,5 ms,
  gpu_wait 5.378,4 ms); pipelined 200,18 ms/frame
  (cpu_record 4.737,1 ms, gpu_wait 1.102,4 ms, encode 22,0 ms).
- Run 2: sinkron 206,68 ms/frame (cpu_record 145,6 ms,
  gpu_wait 6.034,8 ms); pipelined 192,75 ms/frame
  (cpu_record 4.818,9 ms, gpu_wait 488,4 ms, encode 89,2 ms).

Pola yang konsisten: `gpu_wait` runtuh belasan kali lipat seperti
diramalkan Gemini, tapi `cpu_record` menggelembung karena thread
llvmpipe berebut kuota CPU yang sama dengan perekam. Di T4 asli
keduanya prosesor berbeda; bukti sahnya menunggu run Colab.

### Untuk putaran berikutnya

1. Angka T4 dari showcase pipelined + timer tiga tahap: tahap mana
   sekarang paling besar?
2. Persistent buffer pool + texture cache (bottleneck nomor 3
   Gemini): vertex/uniform/texture masih dibuat ulang tiap frame
   di `encode_frame`. Kode + tes seperti putaran ini.
3. `drain_slot` Gemini masih `expect`/panic pada kegagalan map;
   ubah ke `Result` yang merambat ke `push`/`finish`?
4. Encode NVENC + render sekali mux dua audio di sisi contoh
   episode, bukan engine — setuju batasnya di sana?

## Putaran 2 — 28 Dec 2026: gpu_cache + drain_slot Result

Jawaban Gemini atas hasil putaran 1: dugaan timer T4 encode
terbesar, cpu_record kedua, gpu_wait terkecil 0–3 ms; desain
`gpu_cache.rs` (next_aligned_capacity, ArenaCursor append-only,
LruTracker frame-stamp, texture_key_rgba8 FNV-1a,
PersistentBufferPool, TextureCache LRU) dengan catatan penting:
satu arena per slot in-flight, reset sesudah slot di-drain, jangan
timpa buffer yang masih dibaca GPU; `drain_slot` wajib `Result`
(enum ReadbackError); NVENC + mux dua audio di sisi contoh episode.

Catatan kejujuran: teks kode Gemini putaran ini tidak tersimpan
sebagai file di workspace ipayy, jadi modul ditulis mengikuti
spesifikasi komponennya persis dan dikreditkan sebagai desain
Gemini di header file — bukan klaim verbatim.

### Hasil uji + integrasi

- Bagian murni std: 3/3 unit test lolos (`rustc --test`).
- Satu penyesuaian wgpu 22.1: `TextureView` tidak `Clone`, jadi
  TextureCache menyimpan `Texture` dan membuat view segar per hit
  (yang dihemat upload pikselnya).
- `encode_frame` kini menerima `FrameCache` per slot: vertex,
  uniform, post-uniform, dan wire lewat PersistentBufferPool
  (create_buffer hanya saat kapasitas kurang, tumbuh geometris);
  tekstur gambar lewat TextureCache LRU bersama (eviction hanya
  entri di luar jendela frame in-flight). Render target
  shadow/color/depth/out masih dibuat per frame.
- `GpuPipeline::push` men-drain slot tertua DULU sebelum encode
  menimpa pool slot itu; ring dipecah `drain_oldest` +
  `enqueue_copy` (enqueue_and_poll tetap ada sebagai gabungan).
- `drain_slot`/`enqueue_and_poll`/`flush_next` mengembalikan
  `Result<_, ReadbackError>` {SlotNotSubmitted, ChannelDropped,
  BufferAsync}; tidak ada panic di jalur map gagal.
- `GpuSequenceStats` kini juga mencetak buffer dibuat + tekstur
  upload/hit, jadi run Colab berikutnya membuktikan cache di T4.

### Tes, paritas, benchmark lokal llvmpipe (bukan GPU asli)

`cargo test --release --features gpu --lib`: **81/81 hijau**
(78 lama + 3 gpu_cache). Paritas pipelined vs sinkron tetap
identik bit-per-bit.

Benchmark 30 frame 540x960 (VM berbagi CPU, bising): sebelum
sinkron 170,37 / pipelined 163,45 ms/frame (cpu_record pipelined
99,34/frame); sesudah dua run sinkron 59,65 & 58,33, pipelined
56,90 & 53,86 ms/frame, cpu_record pipelined runtuh ke
2,89–3,24/frame. Buffer dibuat **9** untuk 30 frame (3 slot ×
vertex/uniform/post), showcase tekstur **hit 30 upload 0**.
Sebagian penurunan dinding adalah variansi beban VM; pola
cpu_record dan hitungan cache adalah bukti yang sah. Angka T4
menunggu run Colab — notebook perlu diregenerasi dulu karena
gpu.rs kini bergantung modul readback_ring + gpu_cache.

### Untuk putaran ketiga

1. Angka T4 timer tiga tahap + hitungan cache dari showcase.
2. Bind group masih dibuat per frame (main/shadow/img/post) —
   cache per slot/kunci tekstur layak?
3. Render target per frame (shadow/color/depth/out) — pool per
   slot berdasarkan ukuran?
4. Dedicated encoder thread vs callback encode sekarang?

## Putaran 3 — 28 Dec 2026: RenderTargetPool + bind group cache per slot

Jawaban Gemini atas hasil putaran 2: prioritas RenderTargetPool
dulu, dedicated encoder thread tunggu angka T4, bind group cache
terakhir. Bind group main/shadow/post cache per slot in-flight
hanya bila identitas buffer belum berubah, simpan
(buffer_generation, BindGroup); bind group tekstur cache per
texture_key, ikut evict. RenderTargetPool per slot berdasarkan
(width, height), kode `render_targets.rs` diberikan
(TargetSize, ReuseDecision, should_recreate, FrameTargets
color/depth/out, pool get_or_create, 1 unit test), jujur belum
di-compile, format sesuaikan repo.

Catatan kejujuran sama seperti putaran 2: teks kode Gemini tidak
tersimpan sebagai file di workspace, modul ditulis mengikuti
desain komponennya dan dikreditkan di header file.

### Hasil uji + integrasi

- Bagian murni std: unit test lolos apa adanya (`rustc --test`)
  dan di crate. Format/usage disesuaikan persis target lama di
  `gpu.rs`, ditambah shadow + depth-packed MRT yang memang ada:
  shadow Depth32Float binding+attachment, color Rgba8
  attachment+binding, depth Depth32Float attachment saja,
  depth-packed Rgba8 attachment+binding, out Rgba8
  attachment+copy-src. Ukuran render (sesudah SSAA), out, dan
  sisi shadow semuanya bagian kunci `TargetSize`.
- `FrameCache` per slot kini juga memegang RenderTargetPool +
  bind group cache main/shadow/post. `EncodedFrame.out_tex`
  meminjam target pool slot; jalur sinkron memakai pool slotnya
  sendiri dan menahan pinjaman cache sampai readback selesai.
- Bind group cache per slot generation layak dan diterapkan:
  `PersistentBufferPool` kini melaporkan `generation` (naik
  hanya saat buffer dibuat ulang), pool target melaporkan
  generasi target. Kunci main (generasi uniform, generasi
  target, sisi shadow), shadow (generasi uniform), post
  (generasi post-uniform, generasi target). Bind group img
  dummy yang konstan dibuat sekali di renderer.
- Bind group img per tekstur DITUNDA dengan alasan: TextureCache
  saat ini mengembalikan view segar dan kunci/eviction-nya
  internal; menyimpan BindGroup di entri cache berarti cache
  harus tahu layout+sampler renderer dan eviction harus
  membuang bind group bersama teksturnya, sementara
  `encode_frame` meminjam cache lewat RefCell dan butuh
  referensi bind group yang hidup selama pass — perlu
  restrukturisasi pinjaman, bukan tambalan. Scene benchmark
  lokal juga tidak punya tekstur gambar, jadi manfaatnya belum
  terukur di sini. Hitungan pembuatan img tetap dicetak di
  stats supaya angka T4/showcase menunjukkan biayanya dulu.
- `GpuSequenceStats` kini juga mencetak render target dibuat +
  bind group dibuat.

### Tes, paritas, benchmark lokal llvmpipe (bukan GPU asli)

`cargo test --release --features gpu --lib`: **82/82 hijau**
(81 lama + 1 render_targets), tanpa warning. Paritas pipelined
vs sinkron tetap identik bit-per-bit; checksum benchmark
8527327844 sama persis sebelum/sesudah.

Benchmark 30 frame 540x960: sebelum pipelined dinding
55,30 ms/frame, cpu_record 3,95/frame. Sesudah tiga run
dinding 52,07 / 46,03 / 50,51 ms/frame, cpu_record
6,73 / 5,55 / 4,90 per frame. Hitungan cache persis seperti
dirancang: render target dibuat **15** (3 slot × 5 target,
bukan 150), bind group dibuat **9** (3 slot × main/shadow/post,
bukan 90+), buffer tetap 9. Jujur: di llvmpipe + VM berbagi
CPU, cpu_record tidak menunjukkan penurunan terukur — variansi
beban menelan penghematan alokasi yang di GPU asli dibayar ke
driver Vulkan. Bukti sah putaran ini adalah hitungan pembuatan
dan paritas; angka kecepatan menunggu T4. Notebook belum
diregenerasi di putaran ini.

### Untuk putaran keempat

1. Angka T4: timer tiga tahap + hitungan buffer/tekstur/render
   target/bind group dari showcase + bench (notebook perlu
   regenerasi dulu: modul render_targets baru).
2. Bind group img per texture_key: desain restrukturisasi
   TextureCache yang bersih (BindGroup di entri, ikut evict,
   pinjaman selama pass)?
3. Dedicated encoder thread: masih tunggu angka encode T4,
   sesuai urutan Gemini sendiri.

## Putaran 4 — 28 Dec 2026: TextureCache dua fase + frame buffer pool + audit tiga risiko

Jawaban Gemini atas hasil putaran 3: (1) TextureCache
direstrukturisasi dua fase — Fase 1 `ensure` (&mut sebelum
pass, upload + buat BindGroup sekali, simpan
`CachedImage { texture, bind_group }`, eviction hanya di luar
jendela in-flight dan bukan `used_this_frame`), Fase 2
`get_bind_group` (&self immutable di dalam pass), layout+sampler
disimpan saat konstruksi cache; (2) dedicated encoder thread
tetap tunggu angka T4 (kuota Colab habis, angka tertunda), tapi
reusable frame buffer pool 3-4 `Vec<u8>` aman sekarang;
(3) audit tiga risiko correctness: generation counter monoton
u64 bukan pointer/ID internal, semua RenderPass wajib
`LoadOp::Clear` karena target dipakai ulang, dan bila
`used_this_frame` melebihi `max_entries` cache harus
bypass/naikkan kapasitas — jangan panic/OOM/leak.

### Hasil uji + integrasi

- TextureCache dua fase diterapkan persis desain itu. Satu
  penyesuaian wgpu 22.1: handle `BindGroupLayout`/`Sampler`
  tidak `Clone`, jadi layout+sampler img dibagi renderer dan
  cache lewat `Arc`. Bind group img kini dibuat sekali per
  upload dan ikut ter-evict bersama teksturnya; `encode_frame`
  Fase 1 ensure semua tekstur sebelum encoder dibuat, Fase 2
  meminjam cache immutable selama pass scene (dummy bila kunci
  tidak ada, tidak panic).
- `FrameBufferPool` murni std (pool maks 4 buffer seukuran
  frame, `acquire`/`release`, hitungan alokasi vs pakai ulang,
  `resize_frame` saat ukuran berubah). Jalur pipelined:
  `frame_from_scratch` mengambil dari pool, `recycle(frame)`
  sesudah encode (`render_sequence` otomatis). Jalur sinkron:
  `render` mengambil dari pool renderer, pemanggil
  `recycle_frame` sesudah encode; contoh bench memakainya.
  `GpuSequenceStats` mencetak alokasi vs pakai ulang.
- Tes baru: 2 unit test murni std (fallback kapasitas +
  `used_this_frame`, pool recycle terbatas) dan 1 tes GPU
  bertekstur gambar bergerak 6 frame.

### Audit tiga risiko, satu per satu

1. **Generation monoton — aman, dibuktikan tes.** Generation
   buffer pool dan render target pool adalah counter u64 yang
   naik tepat satu tiap pembuatan ulang, tidak pernah
   reset/mundur, dan tidak diturunkan dari pointer/ID internal
   wgpu (tidak ada `as *const` di gpu_cache/render_targets).
   Kunci bind group main (generasi uniform, generasi target,
   sisi shadow), shadow (generasi uniform), post (generasi
   post-uniform, generasi target) karena itu tidak bisa
   bertabrakan dengan identitas lama. Tes GPU menegaskan
   generasi target naik saat resize dan generasi uniform tidak
   mundur.
2. **LoadOp::Clear semua pass — aman, terverifikasi grep.**
   Kelima attachment yang dipakai ulang semuanya Clear: shadow
   depth `Clear(1.0)`, color `Clear(bg)`, depth-packed MRT
   `Clear(WHITE)`, scene depth `Clear(1.0)`, post out
   `Clear(TRANSPARENT)`. Tidak ada `LoadOp::Load` di gpu.rs,
   jadi isi frame lama tidak bocor lewat target pool.
3. **Kapasitas cache — diperbaiki putaran ini.** Sebelumnya
   eviction hanya dibatasi jendela in-flight; frame dengan
   tekstur unik melebihi `max_entries` (64) akan menahan entri
   berlebih tanpa batas jelas. Sekarang `used_this_frame`
   dilacak eksplisit, tidak pernah jadi kandidat evict (bahkan
   protect=0), dan kapasitas efektif naik sementara sebesar
   working set frame itu (`capacity_overflows` dihitung per
   frame), lalu eviction kembali ke `max_entries` sesudah
   jendela in-flight lewat. Unit test membuktikan: kapasitas 2,
   working set 4, nol evict frame itu, trim ke 2 sesudah
   jendela lewat.

### Tes, paritas, benchmark lokal llvmpipe (bukan GPU asli)

`cargo test --release --features gpu --lib`: **85/85 hijau**
(82 lama + 3 baru), tanpa warning. Tanpa feature gpu: 79/79.
Paritas: scene bertekstur 6 frame pipelined **identik
bit-per-bit** dengan sinkron; checksum bench
**8527327844** sama persis sebelum/sesudah. Bukti hitungan:
tekstur upload **1** hit **5**, bind group dibuat **10**
(3 slot x main/shadow/post + 1 img, bukan 9 + 6), sinkron
frame buffer alokasi **1** pakai ulang **5** untuk 6 frame di
tes; bench 30 frame sinkron alokasi 2 pakai ulang 29 (frame
pemanasan tidak di-recycle), pipelined alokasi **3** pakai
ulang **27**.

Benchmark 30 frame 540x960: sebelum pipelined dinding
49,91 ms/frame, cpu_record 5,88/frame. Sesudah dua run dinding
44,51 / 44,39 ms/frame, cpu_record 3,72 / 3,90 per frame,
sinkron 47,89 / 53,03. Jujur: VM berbagi CPU dengan lab,
variansi antar-run besar dan llvmpipe bukan GPU asli — pola
hitungan cache/pool dan paritas adalah bukti sah putaran ini,
angka kecepatan menunggu T4 (kuota Colab habis). Notebook
belum diregenerasi di putaran ini.

### Untuk putaran kelima

1. Angka T4 begitu kuota Colab kembali: timer tiga tahap +
   hitungan buffer/tekstur/render target/bind group/frame
   buffer dari showcase + bench (notebook perlu regenerasi:
   gpu_cache berubah besar, render_targets + contoh bench).
2. Dedicated encoder thread: keputusan tetap menunggu angka
   encode T4, sesuai urutan Gemini; FrameBufferPool sudah
   menyiapkan perpindahan buffer antar-thread.
3. Persistent buffer pool masih `write` ke offset 0 per slot
   (bukan arena append-only ArenaCursor yang sudah ada) —
   layak diganti arena, atau tunggu angka cpu_record T4 dulu?

## Putaran 5 — 28 Dec 2026: metrik satu run T4

Saran Gemini: satu run Colab harus cukup, jadi stats mencetak
semua yang dibutuhkan keputusan berikutnya tanpa run ulang.

### Metrik yang kini tercetak

`GpuSequenceStats` (showcase pipelined + bench pipelined):

- Per tahap cpu_record, gpu_wait, poll_wait,
  strip_padding_memcpy, encode: sampel per frame disimpan,
  dicetak steady-state n + mean/p50/p95/max ms. Persentil
  nearest-rank murni std (`percentile_ms`, `StageStats`).
- gpu_wait dipecah poll_wait (menunggu GPU/map, di
  `ReadbackRing::drain_slot` sebagai `DrainTiming`) lawan
  strip_padding_memcpy (salin baris tanpa padding di CPU);
  jalur sinkron `render` memecah sama dan `GpuFrame` membawa
  `poll_wait_ms`/`strip_padding_ms`. Bench mencetak persentil
  steady-state jalur sinkron juga.
- Throughput dinding: fps wall-clock + readback MB/s desimal
  (frame x width x height x 4 byte / detik dinding, cold
  start termasuk).
- TextureCache: upload + hit dengan rasio persen atas
  upload+hit, eviction dengan rasio per upload, dan jumlah
  temporary capacity bump (`capacity_overflows`) selama
  urutan — ketiganya delta dari awal pipeline, bukan total
  seumur renderer.
- Cold start: 5 frame pertama dibuang dari persentil
  steady-state (sisakan minimal 1 frame steady bila urutan
  pendek) dan jumlah cpu_record/gpu_wait/encode cold start
  dicetak terpisah.
- Environment: adapter, backend, tipe, driver, software=
  tercetak di stats; flag ffmpeg aktual dari env
  `VOX_FFMPEG_FLAGS` bila pemanggil memakainya. Showcase dan
  bench tidak memakai ffmpeg dan mencetak itu apa adanya
  (encode bench = proksi checksum piksel CPU).

### Kebutuhan notebook (bukan engine)

Utilisasi GPU tidak bisa diukur engine dari dalam proses:
sel notebook Colab wajib menjalankan `nvidia-smi dmon -s u`
selama bench/showcase berjalan (kolom sm + enc) dan mencetak
ringkasannya di output yang sama, supaya utilisasi T4 dan
NVENC terbaca satu run dengan metrik engine di atas.
Notebook diregenerasi terpisah; putaran ini tidak menyentuhnya.

### Tes dan paritas

Tes baru murni std persentil/steady-state/rasio cache +
asersi metrik di tes pipeline (sampel lengkap per frame,
poll+strip = gpu_wait, fps/MB/s/env terisi). Paritas
pipelined vs sinkron tetap identik bit-per-bit; perubahan
putaran ini hanya pengukuran, bukan jalur piksel.


## Putaran kualitas — teks permukaan + clothes simulation (28 Dec 2026)

Perintah imi: kualitas vox-engine naik; teks selama ini tidak
benar-benar menempel ke model 3D dan tidak ada clothes
simulation. Gemini memberi kritik risiko + kode cloth.rs
(Verlet grid, structural 1.0/shear 0.75/bend 0.35, damping 0.99,
collider Plane/Sphere/Capsule proyeksi, pin/set_pinned_position,
normal akumulasi segitiga, 3 unit test; jujur belum dicompile di
toolchain ini, murni std). Checklistnya diterapkan:

1. Z-fighting: logo cape dibakar ke tekstur kain
   (`bake_text_into_texture`), decal terpisah memakai `lift`
   offset normal; alpha tekstur dihormati CPU+GPU dan decal
   tidak melempar bayangan kotak.
2. Mirror/gepeng: tekstur teks dipetakan proporsional
   u_span/v_span permukaan, winding CCW + normal analitik,
   diuji geometri dan render dua sudut kamera.
3. Normal dua sisi: mesh kain dua lapis ber-normal berlawanan
   + hem; shader GPU dan raster CPU sama-sama membalik normal
   back-facing, sisi belakang tidak hitam, UV belakang
   dicerminkan agar teks terbaca benar.
4. Penetrasi cape: timestep tetap 120 Hz, 6 iterasi constraint,
   collision projection di dalam loop constraint.
5. Determinisme: Vec linear, timestep tetap + akumulator,
   angin fungsi deterministik posisi+waktu+seed; tes bit-sama.

Penyimpangan terukur dari kode Gemini: bend 0.35 -> 0.12
(0.35 membuat bendera/tirai kaku seperti papan pada 4 iterasi;
dibuktikan tes bendera jatuh oleh gravitasi), ditambah box
collider, wrap skirt, anchor bergerak berkecepatan, broadphase
AABB collider, dan normal/turbulensi disegarkan sekali per
step render demi biaya solver.

Ruang putaran berikutnya: angka T4 solver+upload (target
Gemini solver 0,15-0,35 ms/frame, total <0,5 ms), self-collision
kain, anisotropy CPU, dan kritik Gemini atas frame showcase
(teks lengkung, lipatan cape, sisi belakang) sebelum episode
berikutnya memakai fitur ini.

## Putaran kualitas 2 — kritik showcase v0.9 (28 Dec 2026)

Gemini menilai showcase v0.9: teks lengkung 8/10, cape/bendera
7,5/10, hook/komposisi 6/10. Cacat: tangan menyatu bendera,
pose lengan Y kaku, hero melayang tanpa contact shadow,
GERBANG VOX terpotong panel akhir, kepala menutupi MARTAPURA,
strain cape 0,40. Prioritasnya bukan self-collision:
hard strain clamping PBD post-pass target <= 0,05, vertex fold
AO dari sudut normal tetangga, staging kamera serong 15-20
derajat, contact shadow bawah sepatu. Kode Gemini
(clamp_strain structural stiffness >= 0,9 koreksi inverse-mass;
compute_fold_ao 0,65..1,0) belum dicompile di toolchain ini;
diterapkan disesuaikan tipe engine dan dikreditkan di cloth.rs.

Hasil terukur:
- Strain clamp `config.max_strain = 0,05`, 12 pass diselingi
  collision (24 pass hanya 0,064 -> 0,060, tidak dipakai).
  Bench angin keras: strain struktural puncak steady
  0,146 (mati) -> 0,064 (clamp), solver 0,79 -> 0,94
  ms/frame @60fps lokal. Showcase: strain struktural cape
  0,420 -> 0,052, flag 0,059. Akar strain showcase ternyata
  anchor tengah cape di dalam capsule tubuh (jarak 0,30 <
  radius 0,40); anchor digeser ke belakang torso dan radius
  capsule 0,34. API diagnosis `max_structural_strain_at`.
- Fold AO `config.fold_ao`: deviasi normal rata-rata per
  tetangga (bukan deviasi dari rata-rata normal, yang nol pada
  lembah simetris) + tanda kelengkungan, rentang 0,65..1,0,
  sisi belakang lembah tetap terang. Diterapkan lewat warna
  muka rata-rata AO vertex segitiga agar raster CPU dan vertex
  GPU identik tanpa mengubah Mesh3D (menambah field vertex
  color akan mematahkan contoh episode yang belum ter-commit).
- Staging: kamera serong yaw -22..-10 derajat, hero profil
  yaw -65, MARTAPURA dinaikkan + arc dipersempit, pilar/papan
  dan bendera digeser masuk frame, lengan ayun lari asimetris,
  contact shadow elips transparan menyusut saat bob naik, logo
  cape dipindah ke panel bawah. Audit 5 key frame: MARTAPURA
  dan GERBANG VOX terbaca utuh di semua panel, logo cape VOX
  terlihat, tangan tidak menyatu bendera, kaki tertambat
  contact shadow. Sisa jujur: ground checker masih dominan
  sepertiga bawah frame dan hero masih bloky sederhana.

## Putaran polesan visual — kritik showcase 76e7dba (28 Dec 2026)

Gemini menilai showcase naik 68 -> 80-81, belum 82+: teks
lengkung 8,5, cape/bendera 8,5, hook/grounding 7,5. Cacat
terbesar: ground checker kontras tinggi mendominasi bawah
frame, contact shadow cakram keras berpinggiran tajam,
kaki/lutut hero simetris jongkok di udara. Fungsi
`soft_contact_shadow_alpha` dan `subtle_ground_factor`
diberikan Gemini (belum dicompile di pihaknya).

Hasil terukur:
- Fitur engine reusable, bukan hack contoh:
  `Texture3D::GroundChecker` + `Material3D::ground_checker`
  (sel gelap 0,92 = beda luminansi 8%, showcase strength
  0,85 -> ~6,8%; fade kekuatan mengikuti fog_t ke horizon)
  dan `Texture3D::ContactShadow` +
  `Material3D::contact_shadow(strength)` (decal
  plane_rect(2,2), alpha (1-r^2)^2 dari koordinat lokal,
  tepi nol mulus). Rumus identik CPU (jalur fixed + per-piksel)
  dan GPU WGSL; interpolasi lokal CPU diperluas ke sumbu z.
  Tes baru membuktikan beda maks ground halus <= 20/255 vs
  checker lama >2x lipat, pusat decal menggelap >60, luar
  decal tidak berubah, falloff monoton tepi nyaris nol.
- Pose kaki showcase dua segmen asimetris: kiri melangkah
  depan lutut menekuk sepatu menapak rendah, kanan tertinggal
  belakang lutut lurus tumit toe-off terangkat, tinggi
  panggul beda. Siluet stride, bukan V jongkok cermin.
- Render ulang folder sama: video + contact sheet + 5 key
  frame; strain cape struktural tetap 0,052. Audit visual:
  tanah mundur jadi latar tenang berfade horizon, contact
  shadow lembut tanpa pinggiran, kaki tertambat stride,
  MARTAPURA/GERBANG VOX utuh, logo cape terlihat. Sisa
  jujur: hero masih bloky, cape panel bawah sebagian
  tertutup pilar di beberapa frame, sepatu depan sedikit
  melayang saat bob puncak.
- Tes 97/97 CPU, 105/105 feature gpu.

## Putaran foot-locked grounding — kritik showcase fc46014 (28 Dec 2026)

Gemini menilai showcase 83-84 (ground 9/10, stride 8,5,
cape/teks 8,5). Satu perbaikan tersisa: sepatu stance masih
melayang saat bob puncak karena seluruh hero diangkat bob.
Sarannya: kunci `hip_y` dari kaki stance yang menapak y=0,
dan contact shadow opacity/radius mengikuti
`height_above_ground` dengan falloff kuadratik; helper
`contact_shadow_params` + test diberikan belum ter-compile
di pihaknya.

Hasil terukur:
- Helper engine reusable di `src/rig.rs`, bukan hack contoh:
  `foot_locked_leg(hip, ankle_target, upper, lower, pole)`
  mengunci hip_y ke rentang jangkauan dua segmen dari ankle
  stance (ankle persis tidak digeser, bob berlebih berhenti
  di kaki hampir lurus) dan menyelesaikan lutut IK dua
  segmen analitik; `contact_shadow_params(h, base_opacity,
  base_radius)` falloff kuadratik `1/(1+(h/0,45)^2)`,
  opacity memudar dan radius melebar terbatas 1,9x basis.
  Tes membuktikan ankle stance tidak bergeser di semua bob
  (termasuk bob berlebih), panjang segmen persis, lutut
  menekuk menyerap bob, dan shadow monoton pudar-melebar
  (h=0,45 opacity separuh).
- Showcase kini gait per frame, bukan kaki statis: stance
  55% siklus sol y=0 bergerak mundur treadmill, swing
  terangkat busur 0,36; badan atas + anchor cape mengikuti
  hip_y terkunci. Contact shadow per kaki: stance pekat
  rapat (opacity 0,950), swing terangkat pudar-melebar
  (opacity min 0,579 di lift maks). Cetakan bukti render:
  deviasi sol stance maks 0,000000, hip_y terkunci
  1,030..1,062.
- Render ulang folder sama: video + contact sheet + 5 key
  frame. Audit visual (sheet + crop kaki 5 key frame): sol
  stance menapak dengan shadow rapat pekat di semua panel,
  sepatu swing jelas terangkat dengan shadow pudar lebar,
  MARTAPURA/GERBANG VOX utuh. Sisa jujur: lengan masih
  statis sementara kaki berlari, sepatu sempat bertumpuk
  visual saat kaki berpapasan, cape/logo sebagian tertutup
  pilar, strain cape struktural 0,052 -> 0,058 karena
  anchor bahu kini ikut hip_y (bob dikecilkan untuk
  menahannya).
- Tes 99/99 CPU, 107/107 feature gpu.
