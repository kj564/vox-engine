# vox-engine examples

Runnable examples, one per feature area. Run with
`cargo run --release --example <name>`. Most write an MP4/PNG and print
where it landed. This index maps every feature to the example that
proves it and the smallest snippet that uses it.

| Example | Proves |
|---|---|
| `demo_v035` | v0.3.5: world-space shadow/glow/blur under camera zoom, gaussian/Kovesi blur + frosted panel, SRT caption import, pattern tile from file, word-timing JSON caption |
| `demo_v030` | v0.3.0: pattern fill, shadow/lighting, blur/glow, mesh warp, particles, camera, text outline/fonts, karaoke captions, transitions, audio-reactive, export presets |
| `demo_kepiting` | v0.2.0 canvas API: free paths, gradients, rotated ellipses, clip, semantic groups, arc text, Series/Loop, GIF + alpha video |
| `in_this_town` | v0.4 3D: blocky town story (procedural buildings/windows/lamps/cars, generic blocky character walking), cinematic push-in/tracking/orbit/pull-back, golden-hour fog + outline, word-by-word center captions, synthesized arpeggio; 1080×1920 ssaa2 |
| `big_update_v070` | v0.7 action: rig artikulasi humanoid/monster + pose prosedural, VFX partikel (api/perisai/tukar tempat/ledakan), PBR roughness/metalness, kamera sinematik dolly/shake; pass final/clay/wire/siluet + measure |
| `cloth_text_showcase` | v0.9 teks permukaan 3D + clothes simulation: cape kain berlogo VOX ter-anchor bahu + collision capsule, dinding silinder lengkung MARTAPURA, papan datar GERBANG, bendera kain VOX; kamera orbit, frame kunci + contact sheet + MP4 vertikal |
| `cloth_bench` | v0.9 solver kain 24x18: ms/frame pada 24/30/60 fps + write_mesh + strain |
| `gpu_showcase` | v0.8 backend GPU penuh (feature `gpu`): adegan action CPU vs GPU, PSNR paritas, pass clay/wire GPU, benchmark ms/frame; bukti Colab T4 di `docs/colab-gpu.ipynb` |
| `bench_3d` | 3D raster speed: town scene ~490 objects at 540×960 / 1080×1920, ssaa 1 vs 2 |
| `bench_canvas` | Raster speed of the primitive fast paths (300 frames 1280×720) |
| `bench_blur` | Blur quality (PSNR vs true gaussian) vs cost, v0.3.5 vs box3 v0.3.0 |
| `audio_check` | `audio_waveform` / `audio_spectrum` on a synthesized tone |

## Snippets per feature

Composition skeleton (everything else draws inside `comp`):

```rust
use vox_engine::*;
let cfg = ExportPreset::Shorts.config(30, 900); // 1080x1920, 30 fps, 900 frames
let comp = |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
    let t = ctx.time();
    let pop = spring(ctx.frame as f32, ctx.fps(), SpringConfig::bouncy());
    c.circle(540.0, 900.0, 200.0 * pop, rgb(255, 170, 40));
};
render_video(cfg, &assets, rgb(10, 12, 24), &comp, &opts);
```

Camera + world-space effects (shadow/glow/blur follow the zoom):

```rust
let cam = camera_move(Camera::identity(1080.0, 1920.0),
                      Camera::new(540.0, 1000.0, 1.9),
                      t, 0.2, 2.8, easing::ease_in_out_cubic);
c.with_camera(cam, |c| {
    c.glow(rgb(255, 170, 40), 46.0, 1.6, |c| c.circle(540.0, 880.0, 130.0, rgb(255, 214, 90)));
    c.drop_shadow_rounded_rect(240.0, 1110.0, 600.0, 300.0, 48.0,
        Fill::Solid(rgb(255, 255, 255)),
        ShadowStyle { dx: 26.0, dy: 34.0, blur: 22.0,
                      color: rgb(0, 0, 10), opacity: 0.65 });
});
```

Blur (gaussian/Kovesi hybrid; radius = sigma, world units in layers):

```rust
let blurred = blur_pixmap(&pixmap, 12.0);
c.blur_layer(10.0, |c| c.circle(540.0, 900.0, 200.0, rgb(255, 255, 255)));
c.blur_region_world(160.0, 800.0, 760.0, 430.0, 26.0, 56.0); // frosted panel
```

Captions from SRT or word-timing JSON (ASR/TTS output):

```rust
let cues = parse_srt(&std::fs::read_to_string("subs.srt")?)?;
c.caption_at(&cues, t, 540.0, 1400.0, &CaptionStyle::default());

let words = parse_word_timing_json(&json)?; // [{"text":"Halo","start":0.5,"end":0.9}]
let cues = caption_cues_from_words(&words, 0.6);
c.caption_at(&cues, t, 540.0, 1400.0, &CaptionStyle::default());
```

Pattern/texture fill, procedural or from an image file (PNG/JPEG):

```rust
c.rect_fill(0.0, 0.0, 1080.0, 1920.0,
    Fill::pattern(pattern_checker(rgb(235, 90, 60), rgb(30, 120, 200), 90), 1.0, (0.0, 0.0)));
let tile = load_pattern_tile(Path::new("batik.png"))?;
c.rounded_rect_fill(90.0, 420.0, 900.0, 760.0, 64.0,
    Fill::Pattern(PatternFill::new(tile, 1.6, (0.0, 0.0)).rotated(8.0)));
// or via Assets: assets.add_pattern("batik.png")?; assets.pattern("batik.png")
```

Paths, gradients, stroke, clip, semantic groups:

```rust
let mut p = Path2D::new();
p.move_to(100.0, 100.0).cubic_to(300.0, 0.0, 500.0, 400.0, 700.0, 200.0).close();
c.fill_path(&p.build().unwrap(),
    Fill::linear(0.0, 0.0, 800.0, 0.0, &[(0.0, rgb(255, 0, 0)), (1.0, rgb(0, 0, 255))]));
c.group("mata-kanan", 0.9, |c| { c.translate(600.0, 500.0); /* … */ });
```

Particles, mesh warp, transitions, audio-reactive:

```rust
ParticleEmitter::confetti((540.0, 300.0)).draw(c, t);
c.mesh_warp_image(&img, 90.0, 600.0, 900.0, 600.0, &MeshWarp::wave(8, 4, 0.08, t * 4.0), 1.0);
render_transition(c, p, Transition::Fade, |c| scene_a(c), |c| scene_b(c));
let react = AudioReactive::from_waveform(&waveform, t, duration);
c.circle(540.0, 900.0, react.scale(180.0, 0.35), rgb(255, 210, 60));
```

Text outline, named fonts, arc text:

```rust
c.text_center_styled(540.0, 500.0, "JUDUL", 120.0, rgb(255, 255, 255),
                     8.0, rgba(0, 0, 0, 190));
c.text_on_arc(540.0, 900.0, 420.0, -90.0, "vox-engine", 72.0, rgb(255, 210, 60));
```

Export presets, GIF, alpha video:

```rust
let cfg = ExportPreset::Shorts.config(30, 900);
render_gif(cfg, &assets, bg, &comp, Path::new("out.gif"));
render_alpha_video(cfg, &assets, rgba(0, 0, 0, 0), &comp, Path::new("out.webm"));
```

3D scene (`scene3d`, composited into the 2D Canvas):

```rust
use vox_engine::scene3d::*;
let cube = Mesh3D::cube_solid(1.6, rgb(235, 90, 60));
let comp = move |ctx: &FrameCtx, _a: &Assets, c: &mut Canvas| {
    let t = ctx.time();
    let mut scene = Scene3D::new(Camera3D::orbit(Vec3::ZERO, 6.0, t * 40.0, 18.0));
    scene.ssaa = 2; // opt-in supersampling
    c.draw_scene3d(&scene, (90.0, 460.0, 900.0, 900.0), &[
        Object3D::new(&cube, Transform3D::identity().rotated(0.0, t * 60.0, 0.0)),
    ]);
};
```
