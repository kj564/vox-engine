//! Cek audio visualization: cargo run --example audio_check -- file.wav
use std::path::PathBuf;
use vox_engine::*;
fn main() {
    let path = PathBuf::from(std::env::args().nth(1).expect("path audio"));
    let wave = audio_waveform(&path, 32);
    let spec = audio_spectrum(&path, 0.25, 24);
    println!("waveform peaks: {:?}", wave.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>());
    println!("spectrum bins : {:?}", spec.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>());
}
