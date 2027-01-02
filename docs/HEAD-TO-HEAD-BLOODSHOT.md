# vox-engine vs Bloodshot — audit & update v0.10 (2027-01-02)

Inspirasi: Bloodshot (anomalyco/bloodshot, MIT) — konsep dipelajari
dan diadaptasi, implementasi ditulis sendiri, tidak ada kode disalin.
Atribusi MIT dipertahankan di header tiap modul baru.
Riset primer: `kamja/remake-jakarta/bloodshot-audit/RISET-BLOODSHOT.md`.
Audit vox-engine: `.../AUDIT-VOX-ENGINE.md`.
Koreksi versi: pasangan "Bloodshot 0.1.0 / Blood 0.0.30" bukan rilis
yang pernah ada; 0.1.0–0.1.2 pin Blood 0.0.23, target 0.0.30 adalah
branch `dev` pasca-0.1.2. Keduanya pre-alpha tanpa kompatibilitas.

| Kategori | Bloodshot (terdokumentasi) | vox-engine sebelum | v0.10 sekarang |
|---|---|---|---|
| Modeling/aset | lathe/sweep/loft/spline/subdiv, SDF sculpt+boolean 1024³, bevel, decimation, SVG→mesh, glTF/GLB+OBJ, rig+viseme | primitif + OBJ saja | **lathe/sweep/loft/extrude/torus/bevel-box/subdiv/merge/displace/baked-AO** (`modeling.rs`); SDF/boolean/decimation belum |
| Material | OpenPBR penuh (clearcoat/SSS/sheen/thin-film), 20 resep, tekstur prosedural 16-bit, HDR env, physical sky | PBR-ish GGX, tekstur UV+mip, triplanar | sama + material PT (albedo/rough/metal/emissive); OpenPBR penuh belum |
| Lighting/PT | MetalRT/Vulkan ray-query/wgpu/CPU, many-light MIS, caustics, fog/medium, DOF+motion blur fisik, AgX/OCIO, AOV 19, OIDN macOS | raster CPU/GPU, 1 directional+PCF, point, rim, fog | **path tracer CPU BVH deterministik, GI multi-bounce, sun NEE** (`pathtrace.rs`); GPU RT/caustics/AOV belum |
| Simulasi | fluida/APIC, ocean FFT, plume, cloth XPBD, rigid/fracture, MPM, hair | cloth Verlet + partikel VFX | sama; solver lain belum |
| Compositing | layer/pre-comp, tracking, shader stamp, EXR linear, CinemaGrade | blur/glow/vignette di lapisan contoh | **bloom/halation/grain/vignette/grade + motion-blur accumulation + DOF di engine** (`comp.rs`) |
| Editing | timeline multi-track, speed ramp, caption word-timed, ekspor ProRes/EXR | Sequence/transisi/caption, cache segmen | sama; GUI timeline belum |
| Audio | sintesis foley/musik, MixGraph ducking, mastering BS.1770 | concat ffmpeg per Sequence | sama; mixing/mastering belum |
| Determinisme/QA | film fungsi murni t, verifier CPU, proof hash, measure SSIM/ΔE, golden | 107 tes, seed deterministik, scene_qa | **verify.rs: MAE/PSNR/SSIM/exact/near, proof hash, golden gate**; 110+ tes |
| Kecepatan iterasi | parameter typed tanpa recompile, stills/crop/pick, resume, cache | render penuh 7–20 mnt/siklus remake | PT still terukur (lihat proof); parameter live belum |

## Prioritas dari skor remake

Celah penentu 10 detik pertama (±74–78, belum 80 gerbang mata
16/20): disc aerial seperti mata, orbit disc datar, kabut lemah,
tangga menutup piramida, bantalan foreground satu tepi. Itu cacat
**aset/kamera**, bukan renderer — modeling baru (lathe bantalan/disc
berprofil, sweep tangga, bevel truk, displace pasir) adalah jalur
perbaikannya; PT memberi look GI/bayangan lembut untuk hero still;
verify memindahkan metrik pixel-per-pixel dari skrip eksternal ke
engine. Integrasi ke `kamja_piramida_jakarta.rs` adalah langkah
berikutnya (sengaja tidak disentuh saat siklus remake lain berjalan).

## Bukti

`examples/bloodshot_headtohead.rs`: scene piramida+bantalan+tangga+
truk dari modeling baru, raster vs PT, konvergensi spp lawan
referensi 256spp diukur `verify::diff_pixmaps`. Hasil di
`kamja/remake-jakarta/bloodshot-audit/proof/`.

Hasil terukur (270x480, 1.848 tris, VM tanpa GPU):
raster 14 ms; PT 4spp 1,92 dtk MAE 1,60 lawan referensi 128spp,
16spp 7,68 dtk MAE 0,79, 64spp 30,21 dtk MAE 0,30, 128spp 61,37 dtk.
Raster-vs-PT128 MAE 37,95 (beda look/exposure/langit, bukan skor
kualitas). PT deterministik bit-identik seed sama (tes), GI color
bleeding teruji. Kesimpulan jujur: PT CPU layak hero still, bukan
video penuh (61 dtk/frame kecil lawan raster 14 ms); head-to-head
kecepatan lawan MetalRT Bloodshot tidak tercapai di VM ini.

## Showcase v0.10 dan kritik Gemini

Showcase: `examples/showcase_v010.rs` dan perbaikan P0
`examples/showcase_v010_v2.rs` (hero Jakarta/Kamja neon, modeling
terpisah, konvergensi path tracing, compositing split wipe, verify
strip metrik persis). Gemini ("muse workspace") menilai showcase
v1 44/100 (framing terpotong, compositing tak terlihat, metrik
verify tak cocok); sesudah perbaikan P0, showcase v2 dinilai
Gemini **63/100** (2027-01-02). Skor diri kacuy v2 ±64/100.
Belum head-to-head penuh lawan Bloodshot; path tracer CPU layak
hero still, bukan video penuh.
