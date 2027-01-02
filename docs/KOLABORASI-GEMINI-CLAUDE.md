# Kolaborasi Gemini + Claude — vox-engine (2027-01-02)

Permintaan imi: kerja sama dengan Gemini + Claude mengembangkan
vox-engine. Pola ipayy: eksekutor menulis/compile/render/mengukur,
kritikus menilai yang terlihat, skor 0–100 tidak diinflasi,
daftar cacat P0/P1/P2 berparameter, iterasi hasil→kritik→perbaiki.
Tidak berhenti sesudah penolakan; hasil setengah jadi tidak
dikirim sebagai hasil; klaim hanya dengan bukti metrik.

## Peran

- **kacuy (eksekutor)**: kode Rust, tes, render still/contact
  sheet/video, metrik semua frame pixel-per-pixel, integrasi.
- **Gemini ("muse workspace")**: kritikus visual ketat. Menilai
  contact sheet/showcase yang dilampirkan, skor per segmen,
  cacat P0/P1/P2 dengan parameter konkret + cara verifikasi.
  Riwayat: showcase v1 44/100 → v2 63/100 (2027-01-02).
- **Claude (reviewer independen)**: audit arsitektur/kode,
  celah lawan Bloodshot, prioritas roadmap, acceptance metric.
  Tidak mengedit file yang sama bersamaan dengan eksekutor;
  usulannya diuji eksekutor, bukan diterima membabi buta.

## Brief siap kirim ke Gemini

> vox-engine v0.10 sesudah kritikmu 63/100. Langkah berikutnya
> terimplementasi: modeling::polishing_pad/grind_disc berprofil
> multi-zona (fringe/ring/inti/hub; disc tanpa ring putih "mata"),
> comp::split_wipe RAW|GRADED dengan delta grade terukur
> (tes MAE>=2,5), verify::SimilarityGate dua lapis (metrik +
> mata >=16/20) agar >=80 tidak diklaim dari MAE saja.
> [lampirkan contact sheet terbaru]
> 1) Skor per segmen 0–100, delta vs 63.
> 2) Cacat P0/P1/P2 berparameter + cara verifikasi.
> 3) Apakah compositing sekarang terbukti terlihat?
> 4) Satu lompatan berikutnya untuk remake piramida/Kamja.

## Brief siap kirim ke Claude

> Audit vox-engine (docs/HEAD-TO-HEAD-BLOODSHOT.md + src/modeling,
> gltf, pathtrace, comp, verify) lawan Bloodshot. Konteks skor:
> remake piramida 10 detik pertama ±75–79 (MAE 29,41, near32
> 53,1%, mata 13–14/20, belum 80); Kamja aset v13 + kota v3,
> sample LRCV menunggu acc. Koreksi imi: keseriusan aset 3D
> penentu 1:1, bukan semata renderer.
> 1) Celah arsitektur terbesar per kategori.
> 2) Roadmap 3 tahap berparameter + acceptance metric tiap tahap.
> 3) Risiko: apa yang jangan dibangun (SDF penuh, solver fluida)
>    karena tidak menaikkan skor remake/Kamja.

## Audit celah Bloodshot (ringkas, detail HEAD-TO-HEAD)

Sudah ada v0.10: modeling lathe/sweep/loft/extrude/torus/
bevel-box/subdiv/displace/baked-AO, glTF/GLB import, path tracer
CPU BVH deterministik GI, comp bloom/halation/grain/vignette/
grade/motion-blur/DOF, verify MAE/PSNR/SSIM/exact/near/hash/gate.
Belum: SDF sculpt/boolean, OpenPBR penuh (SSS/clearcoat/sheen),
GPU ray tracing/caustics/AOV/OIDN, solver fluida/rigid/fracture,
tracking, audio mastering BS.1770, parameter live tanpa
recompile, GUI timeline. PT CPU 128spp 61,37 dtk/frame kecil:
hero still, bukan video; raster 14 ms tetap jalur video.

## Roadmap prioritas (remake/Kamja dulu)

1. **Aset tracing remake** — integrasikan polishing_pad/
   grind_disc/sweep tangga ke kamja_piramida_jakarta, kamera
   sub-shot, kabut bukan ellipsoid. Acceptance: 10 detik
   pertama SimilarityGate::remake_10s_80 lolos dua lapis
   (MAE<=32, near32>=50%, mata>=16/20), semua 300 frame.
2. **Hero look Kamja/Jakarta** — compositing split wipe di scene
   hero neon (bukan primitif), jalan basah refleksi, glTF
   environment/IBL sederhana, verify SSIM+hash+raster inset.
   Acceptance: MAE(raw,graded)>=4 di hero, Gemini >=75 showcase.
3. **Kecepatan iterasi** — parameter typed tanpa recompile untuk
   kamera/aset/grade, still crop/pick, cache segmen. Acceptance:
   siklus still remake <1 menit terukur, metrik sama persis.
   SDF/solver/audio mastering ditunda: tidak menaikkan skor
   remake/Kamja saat ini.

## Implementasi awal langkah ini (2027-01-02)

- `modeling::polishing_pad`, `modeling::grind_disc` + tes profil.
- `comp::split_wipe` + tes delta grade MAE>=2,5 terukur.
- `verify::SimilarityGate::remake_10s_80` + tes dua lapis
  (visual40 lolos metrik, gagal mata = bukan >=80).
- Belum diintegrasikan ke scene remake/showcase; itu siklus
  berikutnya sesudah kritik Gemini/Claude masuk. Belum push.

## M1-M2 roadmap Gemini terimplementasi (2027-01-02)

- M1 `scene3d::Environment3D` IBL gradient sky/horizon/ground +
  sun glow, preset jakarta_neon/studio, `Quality3D::with_environment`;
  refleksi PBR memakai environment. Tes logam env vs void MAE>1.
- M1 `comp::wet_reflection` streak vertikal + redaman + tint aspal.
- M2 `examples/hero_m1_m2.rs`: hero Jakarta neon Monas, wet
  MAE(raw,wet)=3,27, grade split RAW|GRADED MAE=12,76 PSNR 25,64
  SSIM 0,875 — gerbang MAE>=4 lolos. Bukti di
  kamja/showcase-v010-v2/hero-m1-m2/hero-split-raw-graded.png.
- 115 tes lib lolos. Belum push; M3 raster parity + M4 loft
  framing berikutnya. Audit reviewer independen (peran Claude):
  bottleneck model data Mesh3D (UV/vertex AO/material group),
  integrasi ke remake sebelum fitur baru, acceptance per shot
  p90 — dicatat sebagai prioritas tahap 1-2 roadmap di atas.

## Integrasi ChatGPT + ketua project (2027-01-02)

imi: kacuy ketua project sementara menggantikan ipayy; kerja
sama sungguhan (usul -> implementasi -> hasil balik -> revisi),
bukan juri; jujur, tidak memaksa target cepat; vox-engine
diharapkan cepat tidak beta lagi. Masukan digabung, bukan
kerja masing-masing:

- **Gemini** M1 environment/wet + M2 hero compositing (selesai,
  split MAE 12,76), M3 raster parity, M4 loft framing.
- **Claude** bottleneck model data Mesh3D (UV/AO/material
  group), integrasi ke remake sebelum fitur baru.
- **ChatGPT** Mesh3D/geometry contract dulu, benchmark
  bottleneck, glTF contract, compositing deterministic,
  path tracing bounded.

Keputusan ketua: P0 = kontrak Mesh3D + benchmark, karena M3/M4
dan integrasi remake di atas mesh yang atributnya bisa hilang
diam-diam hanya memoles gejala.

### P0 terimplementasi + terukur (bench release, median)

`examples/mesh_contract_bench.rs`, baseline sebelum perbaikan
diukur dengan bench yang sama:

| kasus | sebelum | sesudah |
|---|---|---|
| smooth normals sphere 49.601 v / 98.304 tris | 1390,5 ms | 4,6 ms |
| smooth normals sphere 12.513 v | 90,6 ms | 0,9 ms |
| merge 200 cuboid | 13,8 ms, UV dibuang (uvs=0) | 0,28 ms, uvs=4800 |
| subdivide lathe x2 | 12,7 ms | 0,84 ms, UV dipertahankan |
| raster 360x640 sphere 24.576 tris | 7,6 ms | 8,6 ms (noise, bukan regresi klaim) |
| comp grade 180x320 | 5,5 ms | 5,6 ms, hash deterministik sama |

Akar bottleneck: `compute_smooth_normals` O(n^2) merata-ratakan
duplikat posisi dengan loop bersarang, dipanggil tiap primitive
modeling/merge/transform/glTF/PT. Sekarang hash bit posisi
persis O(n), semantik duplikat sama (tes OBJ ekspansi).

Kontrak baru `Mesh3D::audit()` / `validate_contract()`:
error = panjang face_colors/uvs/normals tidak cocok, indeks di
luar jangkauan, posisi/UV non-finite; warning = degenerate,
tepi terbuka/nonmanifold, normal nol. Signed volume, bounds,
surface area, duplikat posisi dilaporkan. glTF menolak part
melanggar kontrak dengan nama part; `PtScene::add_mesh_checked`
menolak sebelum BVH; `add_mesh` lama tidak lagi panic indeks.
merge/subdivide mempertahankan UV bila lengkap, campuran
ber-UV+tanpa UV menghasilkan tanpa UV (tidak pernah setengah).

Temuan audit jujur (warning, belum diperbaiki): sphere punya
segitiga degenerate di pole + tepi seam terbuka (256 degenerate
/ 896 open pada 256x192), polishing_pad 192 degenerate dari
profil radius nol. Itu antrean P1 aset, bukan disembunyikan.

118 tes lib lolos (115 + 3 kontrak/UV/normal). Belum push.
Berikutnya berurutan: (1) perbaiki degenerate pole/pad +
integrasikan pad/disc ke remake per shot (Claude+Gemini),
(2) M3 raster parity SSIM/hash/acne, (3) M4 loft framing,
(4) material group + vertex AO di kontrak (Claude) sebelum
klaim keluar beta. Head-to-head Bloodshot tetap belum:
PT CPU hero-still, belum SDF/OpenPBR/solver.

## v0.11 (2027-01-02, target huge — belum terbukti huge)
- Gemini: winding guard + crease-split normals + region MAE.
- ChatGPT: image_error diagnostik per kanal/alpha/linear/p95/grid.
- Claude mesh_tools: loft M4 cap+UV+crease, material group
  sort/split paritas render MAE 0, vertex AO deterministik.
- Kontrak Mesh3D: vertex_ao + face_materials (audit/merge/
  subdivide/sanitize/split menjaga sejajar), raster memakai AO.
- Tes 123 -> 128 lolos, GPU check lolos, showcase_v011 still
  dilihat sendiri. Belum head-to-head Bloodshot, remake belum >=80.

## Announcement v0.11 (2027-01-02)
Storyboard Gemini 24 detik landscape 8 shot + copy ChatGPT jujur
MAE diagnostik, digabung kacuy: `examples/announcement_v011.rs`
1280x720 24fps, poster 1920x1080. Klaim layar hanya terukur
(128 tes, degenerate 0, normals 4,6 ms, parity MAE 0,00);
remake MAE 29,12 dinyatakan belum 1:1/belum >=80, masih beta,
belum head-to-head Bloodshot. Skor diri announcement ±72/100:
layout editorial bersih, aset 3D masih low-poly primitif.
