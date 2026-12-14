# vox-engine

**A lightweight Rust alternative to [Remotion](https://www.remotion.dev) —
declarative video compositions rendered natively, no headless browser.**

> Status: **alpha** (v0.1.0). The core that our own production needs is
> covered and proven in a real render; the rest is mapped honestly in the
> feature table below. APIs may change.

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
| Series / Loop | 🟡 | Sequential Sequences work; Loop helper planned |
| useCurrentFrame / useVideoConfig | ✅ | `FrameCtx` |
| spring (damping/stiffness/mass) | ✅ | Analytic, bouncy/smooth/snappy presets |
| interpolate + extrapolate clamp | ✅ | `interpolate()` with clamped ends |
| Easing (cubic/back/elastic/bezier) | ✅ | `easing` module |
| interpolateColors | 🟡 | Colors computed manually per frame; lerp helper planned |
| AbsoluteFill / CSS layout | 🟡 | Explicit coordinates on Canvas; no DOM |
| Img / staticFile / prefetch | ✅ | `Assets` preloads PNGs; transform/flip/opacity/squash |
| AnimatedImage (GIF/WebP) | 🟡 | Sequential PNG frames possible; no need yet |
| Video / OffthreadVideo | 🟡 | ffmpeg frame-pipe decode planned |
| Audio (volume, trim, loop) | ✅/🟡 | Per-Sequence concat proven; volume/trim via ffmpeg filters planned |
| useAudioData / audio visualization | 🟡 | Offline waveform analysis planned |
| Transitions | ✅ | Fade/slide/spring written in the composition |
| Captions/subtitles | ✅ | Timed label chips/headlines; SRT burn-in planned |
| Data-driven props / parametrize | ✅ | Composition is a Rust function; manifest JSON read as data |
| calculateMetadata | 🟡 | Duration from manifest; helper planned |
| delayRender/continueRender | ➖ | Assets preload synchronously; no async per-frame loading |
| random(seed) | 🟡 | Seeded RNG planned |
| Still (renderStill) | ✅ | CLI `still` |
| GIF | 🟡 | ffmpeg palettegen; not wrapped in CLI yet |
| Codecs H264/H265/VP8/VP9/ProRes | ✅ | Anything ffmpeg encodes; demo is H264 crf 18 |
| Transparent video (alpha) | 🟡 | RGBA pixmap exists; ProRes 4444/WebM alpha planned |
| 3D (@remotion/three) | ➖ | Our style is flat-vector 2D |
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
