# vox-engine

**A lightweight Rust alternative to [Remotion](https://www.remotion.dev) —
declarative video compositions rendered natively, no headless browser.**

> Status: **alpha** (v0.9.0). The core that our own production needs is
> covered and proven in a real render; the rest is mapped honestly in the
> feature table below. APIs may change.


## v0.9.0 — teks menempel 3D + clothes simulation (2026-12-28)

Perintah imi: kualitas naik, teks selama ini tidak benar-benar
menempel ke model 3D dan tidak ada clothes simulation. Checklist
risiko + fondasi solver dari Gemini (kolaborator AI, putaran
kualitas lewat muse workspace) diterapkan dan dikreditkan di
`docs/KOLABORASI_GEMINI.md`.

**Teks permukaan** (`src/surface_text.rs`): teks dirender sekali ke
tekstur ber-mip (warna, outline, bold semu, alignment, padding,
latar transparan/solid), lalu ditempel ber-UV + normal analitik ke
bidang datar (`SurfaceText::flat`/`flat_sized`), patch silinder
(`cylinder_patch`, dinding lengkung/gelas/tiang), atau patch bola
(`sphere_patch`). Objek scene biasa: ikut perspektif, oklusi,
cahaya, shadow-map, fog di CPU dan GPU — bukan overlay layar.
`bake_text_into_texture` membakar teks ke tekstur UV mesh yang
sudah ada (anti z-fighting untuk baju/cape; decal terpisah memakai
`lift` offset normal). Renderer kini menghormati alpha tekstur
gambar di CPU+GPU (unpremultiply tepi glyph, urutan transparan,
decal tidak melempar bayangan kotak); sampler GPU anisotropy 8x,
CPU mip isotropik (batas jujur: sudut sangat miring melunak).

**Clothes simulation** (`src/cloth.rs`): kain Verlet grid
partikel, constraint struktural 1.0 + shear 0.75 + bend 0.12,
damping 0.99, gravitasi, angin + turbulensi deterministik
(posisi+waktu+seed), pin dan anchor bergerak mengikuti rig,
collision plane/sphere/capsule/box dengan proyeksi di dalam loop
constraint, hard strain clamping struktural post-pass
(`config.max_strain`, default 0,05; showcase strain struktural
cape 0,42 -> 0,052), fold AO per vertex (`config.fold_ao`,
lembah lipatan 0,65..1,0, sisi belakang tetap terang, lewat
warna muka agar CPU+GPU sama), timestep tetap 120 Hz + akumulator (stabil
24/30/60 fps, input sama = posisi bit-sama). Preset `cape`,
`flag`, `curtain`, `skirt` (wrap seam), `shirt_panel`. Mesh dua
sisi berketebalan + hem, normal halus berlawanan, UV belakang
dicerminkan agar logo terbaca dari kedua sisi; teks/logo di
tekstur kain ikut melengkung lipatan. Belum ada self-collision.

**Polesan visual (kritik Gemini atas showcase, 68 -> 80-81):**
material engine reusable CPU+GPU rumus identik —
`Texture3D::GroundChecker` / `Material3D::ground_checker`
(checker tanah kontras 8% luminansi, `subtle_ground_factor`,
memudar mengikuti fog ke horizon) dan
`Texture3D::ContactShadow` / `Material3D::contact_shadow`
(decal elips falloff kuadratik `soft_contact_shadow_alpha`,
tepi alpha nol mulus, bukan cakram berpinggiran tajam).
Showcase: kaki dua segmen asimetris (depan menekuk menapak,
belakang toe-off, panggul beda tinggi).

**Foot-locked grounding (kritik Gemini atas showcase
83-84):** helper reusable `rig::foot_locked_leg` mengunci
`hip_y` dari kaki stance yang menapak y=0 (IK dua segmen,
bob diserap tekukan lutut, ankle tidak pernah diseret dari
tanah) dan `rig::contact_shadow_params` memberi opacity/
radius contact shadow dari ketinggian kaki dengan falloff
kuadratik `1/(1+(h/0,45)^2)` (terangkat = pudar + melebar
terbatas 1,9x). Showcase memakai gait stance/swing per
frame dengan contact shadow per kaki; deviasi sol stance
terukur 0,000000.

Bukti: `cargo run --release --example cloth_text_showcase`
(hero bercape berlogo VOX, dinding lengkung MARTAPURA, papan
GERBANG, bendera kain VOX; frame kunci + contact sheet + video
vertikal) dan `cargo run --release --example cloth_bench`
(solver 24x18 ms/frame). Target Gemini: solver 0,15-0,35
ms/frame + upload <0,1 ms di T4; angka lokal VM dicatat di
laporan pengiriman dengan konteks beban mesin.

## v0.8.0 — backend GPU penuh (2026-12-27)

Feature opsional `gpu` (wgpu backend primer: Linux Vulkan, macOS Metal, Windows DX12/Vulkan; GLES/GL sengaja tidak dipakai), default mati
agar build CPU tetap ringan. Seluruh permukaan render v0.7 jalan di
GPU tanpa fallback CPU diam-diam di jalur ini; jalur CPU lama tetap
backend alternatif utuh.

| Fitur | GPU |
|---|---|
| Mesh segitiga + depth, cull backface | ya |
| Tekstur gambar + mip chain | ya |
| Tekstur prosedural Checker/Brick/Stripes/Noise/GroundChecker/ContactShadow | ya |
| Billboard SoftDisc / partikel VFX | ya |
| Material specular Blinn-Phong, smooth shading | ya (per-piksel) |
| PBR roughness/metalness GGX+Fresnel+hemisferik | ya |
| Rim light, point lights (maks 8), fog | ya |
| Shadow-map PCF 3x3 | ya |
| Outline siluet dari depth, FXAA-lite, SSAA | ya (pass post GPU) |
| Rig artikulasi, kamera sinematik | pose/matriks CPU, geometri GPU |
| Pass Final/Clay/Wire | ya |
| Bloom/grade/subtitle/teks 2D | lapisan contoh di atas Pixmap, bukan engine |

API: `vox_engine::gpu::GpuRenderer::new()` lalu
`render(&scene, &objects, &quality, w, h)` — API scene yang sama
(`Scene3D`/`StyledObject3D`/`Quality3D`), hasil `Pixmap`
premultiplied sama bentuknya dengan CPU. Shading GPU per-piksel,
CPU per-muka/per-vertex, jadi highlight dan point-light di bidang
besar lebih halus/kuat di GPU; rasterisasi GPU tidak bit-identik
antar vendor. Paritas diukur PSNR, bukan kesamaan bit.

Bukti VM (software Vulkan llvmpipe, BUKAN GPU asli): showcase action
540x960 final mean_abs_diff 13,16 PSNR 19,4 dB lawan CPU (selisih
terbesar point-light per-piksel di tanah), clay 10,91/22,5 dB, wire
12,32/20,6 dB; tes 70 -> 74 hijau dengan feature gpu. Bukti GPU
asli disiapkan untuk Colab Tesla T4: `docs/colab-gpu.ipynb`
(Run All) + `docs/COLAB_GPU.md`. Jalankan lokal:
`cargo run --release --features gpu --example gpu_showcase`.

Render berurutan (video) memakai jalur pipelined
`GpuRenderer::pipeline(w, h, in_flight)` / `render_sequence`:
readback ring buffer triple-buffering tulisan Gemini (kolaborator
AI, putaran pertama 28 Dec 2026, `src/readback_ring.rs`) menguras
frame tertua, bukan menunggu frame yang baru disubmit, dengan timer
tiga tahap `cpu_record`/`gpu_wait`/`encode`
(`GpuSequenceStats`). Piksel identik jalur sinkron `render`
(dibuktikan tes); benchmark
`cargo run --release --features gpu --example gpu_pipeline_bench`.
Catatan kolaborasi: `docs/KOLABORASI_GEMINI.md`.

## v0.7.0 — action update (2026-12-27)

Dibangun di atas porting REA astra-3d-studio (pass final/clay/wire,
`silhouette_pixmap`, `measure_pixmap`, `scene_qa`, rim fresnel) untuk
episode action kota kekuatan. Empat tuas baru, API lama kompatibel
(tanpa PBR piksel jalur lama tidak berubah; contoh lama tetap compile):

- **Rig artikulasi** (`src/rig.rs`): joint hierarkis humanoid 15 joint
  + monster gerbang 18 joint (tanduk/rahang), pose prosedural
  idle/run/fly/punch/shield_stance/cast_swap/monster_slam, blend pose,
  `append_rig` menempelkan part mesh ke joint. Pengganti skinning
  untuk karakter bloky; dekomposisi TRS Euler (batas: rotasi multi-sumbu
  majemuk aproksimasi, satu sumbu dominan per joint eksak visual).
- **VFX partikel deterministik** (`src/vfx.rs`): fire, explosion
  (1,6 dtk), shield (kubah+cincin berputar), swap_burst tukar tempat
  (1,2 dtk, dua kolom + jejak busur), debris gravitasi (1,8 dtk),
  sparks (0,9 dtk). Hash SplitMix64 per (seed, indeks): frame sama =
  partikel sama, aman render paralel. `append_particles` → billboard
  SoftDisc emissive.
- **Material PBR-ish** (`Pbr3D` + `StyledObject3D::with_pbr`):
  roughness/metalness, specular GGX + Fresnel Schlick + Smith-G,
  refleksi lingkungan hemisferik, diffuse logam ditekan dan warna
  dasar jadi F0. Preset rock/steel/gold/cloth. Tanpa PBR jalur
  Blinn-Phong lama persis.
- **Kamera sinematik** (`CameraMove3D`): dolly/pan smoothstep antar
  pose, punch FOV, shake deterministik ber-envelope (ujung bersih),
  dan `dolly_zoom` vertigo (FOV dikompensasi rasio jarak, subjek
  tetap seukuran).

Bukti: `cargo run --release --example big_update_v070` — adegan
action 1080×1920 (monster gerbang slam, pahlawan perisai+api terbang+
tukar tempat, portal, ledakan/debris, PBR emas/baja/batu) +
`out/v070-action-{final,clay,wire,siluet}.png`, measure luma dan
scene_qa tercetak. Tes 50 → 70. Benchmark kota 491 objek dalam-run
lawan worktree v0.6.0: 540×960 12,1 vs 12,2 ms/frame, 1080×1920
45,6 vs 44,8 (noise VM) — tanpa regresi jalur lama; showcase action
540×960 final_quality 36,8–44,8 ms/frame (705 objek, partikel
termasuk). Belum ada: skinning vertex sejati, PBR per-piksel (shading
PBR per-muka/per-vertex smooth), shadow point-light, early-z khusus
(sort opak depan-ke-belakang per objek sudah ada sejak v0.5).

## v0.6.0 — big update lanjutan (2026-12-23)

Iterasi terukur dari profil `final_quality` (`examples/profile_final.rs`,
scene kota demo 1080×1920, 503 objek, min dari 5 putaran; VM bersama
1,5 CPU sehingga angka absolut berisik — delta dalam-run yang dipakai):
baseline v0.5.1 styled+hemi+point 90,0 ms/frame, +FXAA +25,3,
+shadow-map +52,3 (tidak tergantung ukuran peta 256–1024: yang mahal
sampling PCF per piksel, bukan build), final threads1 176,7,
threads2 126,9, threads4 194,3 (oversubscribe di VM kecil).

- **Paralel deterministik semua tahap final**: shadow-build, raster
  (binning segitiga per band), outline, dan FXAA kini mengikuti
  `Quality3D.threads`; checksum piksel identik threads 1/2/4
  (dites, termasuk scene gabungan tekstur+smooth+shadow+FXAA).
- **Sampling shadow PCF integer**: jalur interior tanpa clamp per tap,
  faktor terang 0..256; jendela emissive tidak lagi menerima bayangan.
  Delta shadow +52,3 → ±+34 ms. **FXAA ring-buffer 3 baris**: tanpa
  salinan framebuffer 8 MB + plane luminansi 2 MB per frame;
  delta FXAA +25,3 → ±+14 ms. Pola tekstur prosedural fixed-point
  16.16 di jalur opak; increment atribut tak terpakai per piksel dibuang.
- **Scratch reuse per thread**: depth/shadow-depth/mask/segitiga/buffer
  prepare tidak dialokasi ulang per frame; info mesh (bounds+opak)
  cache Vec linear menggantikan HashMap + scan `face_colors` per objek.
  Hasil terukur jalur final threads1 ±177 → ±157 ms/frame dan
  threads2 ±127 → ±111 ms/frame pada run yang sama-sama terbebani.
- **Loader OBJ** (`Mesh3D::from_obj_str`/`from_obj_file`): `v`/`vt`/`vn`/`f`,
  indeks negatif, poligon fan, error ber-nomor baris;
  `compute_smooth_normals` untuk OBJ tanpa `vn`.
- **Tekstur gambar UV**: `Mesh3D.uvs` (primitif kini ber-UV),
  `StyledObject3D::with_texture_image(&Pixmap)` bilinear wrap-repeat,
  dan `TextureImage` ber-mip chain (`TextureImage::load` PNG/JPEG)
  anti-moire untuk jalan/dinding miring.
- **Smooth shading** (`Material3D::smooth()` + `Mesh3D.normals`):
  shade per sudut terinterpolasi; sphere/cylinder/cone ber-normal
  vertex. Biaya per piksel hanya objek smooth.
- Demo: `cargo run --release --example big_update_v060` — kota v0.5
  plus rumah OBJ bertekstur bata, gedung bata + aspal ber-mip, pohon
  smooth; video 6 dtk cache segmen (run kedua reuse 6/6, 0,8 dtk).
- Tes 45 → 48. API lama kompatibel; `Mesh3D` mendapat field
  `uvs`/`normals` (konstruksi struct-literal lama perlu dua field itu).

Sisa bottleneck jujur: raster tekstur prosedural + sampling shadow
masih mendominasi jalur final 1-thread; threads4 tidak membantu di
VM 1,5 CPU (threads2 titik manisnya, render video paralel per frame
sebaiknya tetap `threads: 1` per frame). Belum ada: skinning/animasi
tulang, PBR, shadow point-light, trilinear (mip bilinear saja).


## v0.5.0 — big update 3D (2026-12-23)

Renderer 3D ditulis ulang di jalur panasnya, API lama tetap kompatibel
(`Object3D`/`Scene3D`/`render_scene3d_pixmap` tidak berubah bentuk):

- **Span rasterizer**: piksel di luar segitiga tidak disentuh lagi
  (dulu seluruh bounding box dipindai — sumber mahalnya alpha/uap).
  Kota bench 491 objek 1080×1920 ssaa1: **73,6 → 15,8 ms/frame**;
  ssaa2 300,9 → 103,6; alpha steam ×240 219,9 → 52,8.
- **Frustum culling** bola pembatas per objek + statistik render
  (`render_scene3d_styled_stats`), segitiga subpiksel dibuang,
  clip tanpa alokasi, kunci sort dihitung sekali.
- **Material & tekstur prosedural** (`StyledObject3D`/`Material3D`):
  checker/brick/stripes/noise triplanar tanpa aset/UV, specular
  Blinn-Phong, ambient hemisferik.
- **Shadow-map directional PCF** (`Quality3D::final_quality`) —
  bayangan nyata menggantikan blob.
- **Billboard SoftDisc** untuk uap/asap/glow: alpha radial murah
  menggantikan ellipsoid alpha.
- **FXAA-lite** post-pass (+~8 ms) sebagai pengganti ssaa2 (+~88 ms),
  raster band multi-thread untuk still/preview.
- **Pipeline segmen** (metode cache segmen closed-GOP terinspirasi
  vibe-edit, MIT): `render_video_segments` — shot dirender sekali ke
  cache ber-hash, revisi satu shot hanya me-render segmen itu lalu
  join `-c:v copy`; `render_preview_range`, `render_contact_sheet`
  audit QA, `bench_frame_cost` sebelum render penuh.
- Demo: `cargo run --release --example big_update_3d`
  (still sebelum/sesudah, bench kualitas, bukti cache segmen).
- Tes 39 → 45. v0.5.1: primitif sphere/cone + point light per-muka.

Catatan REA: Tesseract (mirage-hq) lisensinya proprietari anti-kompetisi
dan anti-RE — tidak ada materi/tekniknya yang dipakai di update ini;
semua teknik grafika generik dari pengetahuan umum. vibe-edit MIT,
metode pipeline diadaptasi dengan atribusi di `src/lib.rs`.

## Why

Remotion renders React compositions in headless Chrome and screenshots every
frame one by one over CDP (`Page.captureScreenshot`), then encodes. That
browser + screenshot + base64 round-trip per frame is the bottleneck,
especially on small machines.

vox-engine keeps the declarative model — compositions, sequences,
`spring()`, `interpolate()`, easing — but rasterizes frames directly on the
CPU with [tiny-skia](https://github.com/linebender/tiny-skia), in parallel,
and pipes raw frames straight into ffmpeg. No browser, no DOM, no GC pauses.

Measured on a small VM (834 frames, 1920×1080, 30 fps demo):

| | Raster speed |
|---|---|
| vox-engine (Rust, 4 threads) | **104 fps** (8.0 s) |
| Python/PIL renderer we used before (1 thread) | 13.6 fps |

Full render + H.264 encode of that demo: **36 s**. An 88-scene,
26,218-frame video is estimated at ~4.2 min raster, ~19 min total,
dominated by x264 encoding.

## API mapping (Remotion → vox-engine)

| Remotion | vox-engine |
|---|---|
| `<Composition>` | `VideoConfig` + `fn(&FrameCtx, &Assets, &mut Canvas)` |
| `useCurrentFrame` / `useVideoConfig` | `ctx.frame`, `ctx.config`, `ctx.time()` |
| `<Sequence from durationInFrames>` | `Sequence::new(from, dur)` + `ctx.local(seq)` |
| `spring()` | `spring(frame, fps, SpringConfig)` — analytic damped oscillator |
| `interpolate()` + `Easing` | `interpolate(...)`, `easing` module |
| `<Img>` / `staticFile` | `Assets::load` + `canvas.image(...)` |
| `<Audio>` per Sequence | `RenderOpts.audio_files`, concatenated via ffmpeg |
| `renderMedia` | `render_video()` — parallel raster → ffmpeg |
| `renderStill` | `render_still()` / CLI `still <frame> <out.png>` |
| SVG / shapes / CSS transforms | `Path2D`, `polygon`, rotated `ellipse_fill`, `Fill` gradients, `StrokeStyle`, `clip_*`, `save/restore/translate/rotate_deg/scale/transform_pivot`, semantic `group(name, opacity, …)` |
| Curved text | `text_on_arc()` |

Animation principles (spring overshoot, anticipation, squash-and-stretch,
follow-through, stagger, idle breathing) are just code in your composition
function — see `src/main.rs` for a worked example.

## Feature coverage vs Remotion

✅ covered & proven in the demo · 🟡 partial / clear plan · ➖ not relevant
for our production (reason given). This table is deliberately honest: core
features are done, the rest is mapped, not claimed.

| Remotion feature | Status | Evidence / plan / reason |
|---|---|---|
| Composition (w/h/fps/duration) | ✅ | `VideoConfig`, demo 1920×1080 30 fps, 834 frames |
| Sequence (from/duration, local frame) | ✅ | 3 sequences, exact manifest timing |
| Series / Loop | ✅ | `Series::new(&[45, 255])`, `series.at(frame)`, `loop_frame()` — used in crab demo |
| useCurrentFrame / useVideoConfig | ✅ | `FrameCtx` |
| spring (damping/stiffness/mass) | ✅ | Analytic, bouncy/smooth/snappy presets |
| interpolate + extrapolate clamp | ✅ | `interpolate()` with clamped ends |
| Easing (cubic/back/elastic/bezier) | ✅ | `easing` module |
| interpolateColors | ✅ | `interpolate_colors()` multi-stop; sky shift in crab demo |
| AbsoluteFill / CSS layout | 🟡 | Explicit coordinates + transform stack (`translate/rotate/scale/skew/transform_pivot`, `save/restore`); no DOM |
| Img / staticFile / prefetch | ✅ | `Assets` preloads PNGs; transform/flip/opacity/squash |
| AnimatedImage (GIF/WebP) | 🟡 | Sequential PNG frames possible; no need yet |
| Video / OffthreadVideo | 🟡 | ffmpeg frame-pipe decode planned |
| Audio (volume, trim, loop) | ✅/🟡 | Per-Sequence concat proven; volume/trim via ffmpeg filters planned |
| useAudioData / audio visualization | ✅ | `audio_waveform()` peaks + `audio_spectrum()` Goertzel bins via ffmpeg decode; verified on 440 Hz tone |
| Transitions | ✅ | Built-in `render_transition`: hard cut, fade, slide L/R/up, diagonal wipe, zoom (v0.3) |
| Captions/subtitles | ✅ | Word-by-word karaoke caption with active-word chip + UI safe zone (v0.3); SRT import `parse_srt` + word-timing JSON `parse_word_timing_json` (ASR/TTS, no serde) + `caption_at` (v0.3.5) |
| Pattern/texture fill | ✅ | `Fill::pattern` tile repeat/mirror/pad, scale/offset/rotation; procedural checker/dots/stripes tiles (v0.3); tile from image file PNG/JPEG `load_pattern_tile` / `Assets::add_pattern` (v0.3.5) |
| Shadow & 2D lighting | ✅ | Colored drop shadow, inner glow, glossy highlight, radial light (Screen), vignette (v0.3); shadow/glow/blur offsets+radii in world units, follow camera zoom/rotation (v0.3.5) |
| Blur / glow | ✅ | `blur_pixmap`/`blur_layer`/`blur_region` (frosted), neon `glow` (v0.3); true-gaussian/Kovesi hybrid blur, +3.5…20 dB PSNR vs box3 at equal cost (`examples/bench_blur.rs`), `blur_region_world` (v0.3.5) |
| Mesh warp | ✅ | `MeshWarp` control grid (identity/wave/custom), per-triangle affine texture mapping (v0.3) |
| Particles | ✅ | Deterministic seeded emitters: confetti, sparkle, bubble — pure function of time (v0.3) |
| Camera zoom/pan | ✅ | `Camera` + `camera_move` with easing, log-zoom interpolation; text follows camera (v0.3) |
| Text outline & fonts | ✅ | `text_*_styled` stroke outline; named fonts `add_font`/`with_font` with explicit fallback, `load_font_file` errors instead of panicking (v0.3) |
| Audio-reactive | ✅ | `AudioReactive` level/spectrum → scale/opacity/bars; `audio_spectrum_series` decodes once (v0.3) |
| Export presets | ✅ | `ExportPreset::Shorts` 1080×1920, 16:9 1920×1080, 1:1 1080×1080, 720p; `safe_zone()` (v0.3) |
| Data-driven props / parametrize | ✅ | Composition is a Rust function; manifest JSON read as data |
| calculateMetadata | 🟡 | Duration from manifest; helper planned |
| delayRender/continueRender | ➖ | Assets preload synchronously; no async per-frame loading |
| random(seed) | ✅ | `random(seed)` splitmix64, deterministic |
| Still (renderStill) | ✅ | CLI `still` |
| GIF | ✅ | `render_gif()` one-pass palettegen; crab demo GIF |
| Codecs H264/H265/VP8/VP9/ProRes | ✅ | Anything ffmpeg encodes; demo is H264 crf 18 |
| Transparent video (alpha) | ✅ | `render_alpha_video()` VP9 yuva WebM / ProRes 4444 MOV; corner alpha 0 verified |
| 3D (@remotion/three) | 🟡 | `scene3d` software rasterizer (v0.4): perspective camera orbit/look-at, z-buffer 1/w, near/far clipping, flat Lambert + emissive, per-vertex fog, depth-silhouette outline, SSAA opt-in; cube/cuboid/plane/quad/cylinder meshes, composited into Canvas (transform/clip/alpha honored). v0.5–0.6: procedural + image textures/UV with mipmaps, shadow-map PCF, OBJ loader, smooth shading — see `examples/big_update_v060.rs` + `profile_final` |
| Lottie | ➖ | Our assets are layered SVG/PNG |
| Skia (@remotion/skia) | ✅ | tiny-skia is the same rasterizer family |
| Tailwind/CSS styling | ➖ | No DOM; styling lives in drawing code |
| Studio / Player preview | 🟡 | Stills + demo MP4 for review; GUI preview if needed |
| Lambda / render farm | ➖ | Local parallel render already hits 104 fps raster |
| Licensing | ✅ | Own engine, MIT — no Remotion license tiers |

## Build & run

Requires Rust and `ffmpeg` on PATH.

```sh
cargo build --release
./target/release/vox-engine bench    # measure raster speed
./target/release/vox-engine still 660 check.png
```

`src/main.rs` is a real demo composition (an educational explainer segment).
Its sprite/voiceover assets are not in this repo; point `VOX_DEMO_ASSETS`
at a directory containing them and `VOX_DEMO_OUT` at the output MP4:

```sh
VOX_DEMO_ASSETS=/path/to/assets ./target/release/vox-engine
```

To make your own video, write a composition function and call
`render_video()` from `src/lib.rs` — that's the whole engine.

New in v0.2.0 (canvas API v2, closing the gaps our own mascot production
hit: no polygon, no rotated ellipse, primitive-only style):

- Free paths: `Path2D` (move/line/quad/cubic/arc), `polygon`, `polyline`,
  `bezier`, `fill_path` / `stroke_path`
- `Fill` solid / linear / radial gradients, `StrokeStyle` (round cap/join,
  dash), rotated `ellipse_fill` / `ellipse_stroke`, `soft_shadow`
- General transforms with pivot + semantic layer groups:
  `save/restore`, `translate`, `rotate_deg`, `scale`, `skew_deg`,
  `transform_pivot`, `group("mata-kanan", opacity, |c| …)`, `clip_path` /
  `clip_rect` / `clip_rounded_rect` / `clip_circle`
- `text_on_arc()` curved text, `interpolate_colors()`, `Series`, `loop_frame()`,
  `random(seed)`, `audio_waveform()` / `audio_spectrum()`
- `render_gif()`, `render_alpha_video()` (WebM VP9 alpha / ProRes 4444),
  `tiny_skia` re-exported for low-level types

New in v0.3.0 (explainer/Shorts production gaps): pattern/texture fill,
colored drop shadow + inner glow/highlight/radial light/vignette,
gaussian-approx blur layer/region + neon glow, mesh warp over a control
grid, deterministic seeded particles (confetti/sparkle/bubble), camera
zoom/pan with easing (text now follows transforms), text outline +
named fonts with clear fallback, built-in word-by-word karaoke captions
with UI safe zone, built-in transitions (hard cut/fade/slide/diagonal
wipe/zoom) as a Sequence helper, audio-reactive scale/opacity/bars, and
export presets (Shorts 1080×1920, 16:9, 1:1, 720p). All additive: the
old primitives keep their fast paths (canvas micro-bench unchanged
within VM noise, same checksum). 18 unit tests cover old + new API.

New in v0.3.5 (fine-tuning after a self-rated 74/100 for v0.3.0):
shadow/glow/blur effects now work in **world space** — offsets and radii
follow camera zoom/rotation instead of staying screen-sized; blur is a
**true-gaussian / Kovesi 3-box hybrid** (exact gaussian for small crops,
O(1) Kovesi boxes with exact variance elsewhere): measured +3.5…20 dB
PSNR against a true-gaussian reference at the same cost as the old
box blur (`examples/bench_blur.rs`); captions import real timing via
**`parse_srt`** and **`parse_word_timing_json`** (ASR/TTS word timings,
seconds or milliseconds, no serde dependency) with `caption_at`;
pattern tiles load **from image files** (PNG/JPEG) via
`load_pattern_tile` / `Assets::add_pattern`; karaoke active-word layout
no longer overlaps neighbours; per-feature examples index with snippets
in `examples/README.md`; GitHub Actions CI workflow prepared at
`.github/workflows/ci.yml` (build + unit tests + bench smoke) — the
GitHub integration cannot write workflow files (403), so it still needs
one push through the web editor / a normal git push to go live. 22 unit tests. Proof: `examples/demo_v035.rs` — 14 s vertical
Shorts, camera-zoom world effects, frosted gaussian panel, SRT caption,
file pattern + JSON-timing caption.

Proof: `examples/demo_v030.rs` — one 21 s vertical Shorts composition
(1080×1920, 24 fps) showing every v0.3 feature scene by scene with
built-in transitions between scenes and synthesized audio driving the
audio-reactive scene. Earlier proof: `examples/demo_kepiting.rs` — a Duolingo-style crab mascot drawn
entirely with the v2 API (gradient body, bezier claws/eye-stalks, rotated
spots/blush, clipped sea, arc title), 300 frames 1280×720 rendered +
encoded in ~11.5 s (26 fps incl. x264) on the small VM, plus GIF and
alpha WebM from the same composition. Canvas micro-bench
(`examples/bench_canvas.rs`, 300 frames 1280×720 single-thread):
83.1 fps before → 82.2 fps after (within noise; old primitives unchanged).

## License

MIT — see [LICENSE](LICENSE).

---

## Bahasa Indonesia

**vox-engine** adalah alternatif [Remotion](https://www.remotion.dev) yang
lebih ringan, ditulis dalam Rust: komposisi video deklaratif per adegan,
`spring()`/`interpolate()`/easing, raster tiny-skia langsung paralel, pipe
ke ffmpeg. Tanpa browser headless, tanpa screenshot per frame — itulah
sumber lambatnya Remotion di mesin kecil (`@remotion/renderer` memanggil
`Page.captureScreenshot` CDP untuk tiap frame).

Terukur pada demo 834 frame 1920×1080: raster **104 fps** (8,0 detik) vs
renderer Python/PIL sebelumnya 13,6 fps; render+encode total 36 detik.
Statusnya **alpha**: fitur inti produksi kami tercover dan terbukti di demo,
sisanya terpetakan jujur di tabel cakupan fitur di atas — bukan diklaim
semua sudah jadi.

Jalankan: `cargo build --release`, lalu `./target/release/vox-engine bench`
untuk mengukur raster, atau `still <frame> <out.png>` untuk satu frame.
Demo di `src/main.rs` butuh aset sprite/voiceover eksternal lewat
`VOX_DEMO_ASSETS`. Lisensi MIT.
