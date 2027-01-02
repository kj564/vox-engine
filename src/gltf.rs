//! Import glTF 2.0 / GLB (v0.10) tanpa dependensi eksternal:
//! node transform, mesh POSITION/NORMAL/TEXCOORD_0/indices,
//! material pbrMetallicRoughness (baseColorFactor, metallic,
//! roughness, emissive). Parser JSON ditulis sendiri.
//!
//! Terinspirasi jalur import glTF Bloodshot (anomalyco/bloodshot,
//! MIT) — implementasi sendiri. Membuka aset dari DCC mana pun
//! (Blender dll.) masuk vox-engine/Kamja, bukan hanya OBJ.

use crate::pathtrace::PtMaterial;
use crate::scene3d::{Mat4, Mesh3D, Vec3};
use tiny_skia::Color;

#[derive(Clone, Debug)]
pub struct GltfPart {
    pub name: String,
    pub mesh: Mesh3D,
    pub material: PtMaterial,
    pub transform: Mat4,
}

// --- JSON minimal ---
#[derive(Clone, Debug)]
enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }
impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(m) = self { m.iter().find(|(k, _)| k == key).map(|(_, v)| v) } else { None }
    }
    fn as_arr(&self) -> &[Json] { if let Json::Arr(a) = self { a } else { &[] } }
    fn as_f64(&self) -> f64 { if let Json::Num(n) = self { *n } else { 0.0 } }
    fn as_str(&self) -> &str { if let Json::Str(s) = self { s } else { "" } }
}
struct Parser<'a> { b: &'a [u8], i: usize }
impl Parser<'_> {
    fn ws(&mut self) { while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() { self.i += 1; } }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match *self.b.get(self.i).ok_or("json: eof")? {
            b'{' => {
                self.i += 1;
                let mut obj = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') { self.i += 1; break; }
                    let key = match self.value()? { Json::Str(s) => s, _ => return Err("json: key".into()) };
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') { return Err("json: ':'".into()); }
                    self.i += 1;
                    let val = self.value()?;
                    obj.push((key, val));
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') { self.i += 1; }
                }
                Ok(Json::Obj(obj))
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                loop {
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') { self.i += 1; break; }
                    arr.push(self.value()?);
                    self.ws();
                    if self.b.get(self.i) == Some(&b',') { self.i += 1; }
                }
                Ok(Json::Arr(arr))
            }
            b'"' => {
                self.i += 1;
                let mut s = String::new();
                loop {
                    let c = *self.b.get(self.i).ok_or("json: string eof")?;
                    self.i += 1;
                    match c {
                        b'"' => break,
                        b'\\' => {
                            let e = *self.b.get(self.i).ok_or("json: escape")?;
                            self.i += 1;
                            s.push(match e { b'n' => '\n', b't' => '\t', b'r' => '\r', _ => e as char });
                        }
                        _ => {
                            // UTF-8: kumpulkan byte lanjutan.
                            let start = self.i - 1;
                            let mut end = self.i;
                            while end < self.b.len() && (self.b[end] & 0xc0) == 0x80 { end += 1; }
                            s.push_str(&String::from_utf8_lossy(&self.b[start..end]));
                            self.i = end;
                        }
                    }
                }
                Ok(Json::Str(s))
            }
            b't' => { self.i += 4; Ok(Json::Bool(true)) }
            b'f' => { self.i += 5; Ok(Json::Bool(false)) }
            b'n' => { self.i += 4; Ok(Json::Null) }
            _ => {
                let start = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                std::str::from_utf8(&self.b[start..self.i]).unwrap_or("0")
                    .parse::<f64>().map(Json::Num).map_err(|e| e.to_string())
            }
        }
    }
}

// --- glTF ---
fn accessor_f32(root: &Json, buffers: &[Vec<u8>], idx: usize) -> Result<Vec<f32>, String> {
    let acc = root.get("accessors").map(|a| a.as_arr()).unwrap_or(&[])
        .get(idx).ok_or("accessor hilang")?;
    let view_idx = acc.get("bufferView").map(|v| v.as_f64() as usize).ok_or("bufferView hilang")?;
    let view = root.get("bufferViews").map(|a| a.as_arr()).unwrap_or(&[])
        .get(view_idx).ok_or("bufferView idx")?;
    let buf = buffers.get(view.get("buffer").map(|v| v.as_f64() as usize).unwrap_or(0))
        .ok_or("buffer hilang")?;
    let count = acc.get("count").map(|v| v.as_f64() as usize).unwrap_or(0);
    let comps = match acc.get("type").map(|v| v.as_str()).unwrap_or("") {
        "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, _ => 1,
    };
    let comp_type = acc.get("componentType").map(|v| v.as_f64() as u32).unwrap_or(5126);
    let offset = view.get("byteOffset").map(|v| v.as_f64() as usize).unwrap_or(0)
        + acc.get("byteOffset").map(|v| v.as_f64() as usize).unwrap_or(0);
    let stride = view.get("byteStride").map(|v| v.as_f64() as usize);
    let elem = match comp_type { 5126 => 4, 5123 | 5122 => 2, 5125 => 4, 5121 | 5120 => 1, _ => 4 };
    let step = stride.unwrap_or(elem * comps);
    let mut out = Vec::with_capacity(count * comps);
    for i in 0..count {
        for c in 0..comps {
            let o = offset + i * step + c * elem;
            let v = match comp_type {
                5126 => f32::from_le_bytes(buf.get(o..o + 4).ok_or("buffer pendek")?.try_into().unwrap()),
                5123 => u16::from_le_bytes(buf.get(o..o + 2).ok_or("buffer pendek")?.try_into().unwrap()) as f32,
                5125 => u32::from_le_bytes(buf.get(o..o + 4).ok_or("buffer pendek")?.try_into().unwrap()) as f32,
                5121 => *buf.get(o).ok_or("buffer pendek")? as f32 / 255.0,
                _ => 0.0,
            };
            out.push(v);
        }
    }
    Ok(out)
}

fn node_transform(node: &Json) -> Mat4 {
    if let Some(m) = node.get("matrix") {
        let a: Vec<f32> = m.as_arr().iter().map(|v| v.as_f64() as f32).collect();
        if a.len() == 16 {
            // glTF column-major -> Mat4 kita row-major.
            let mut out = [0f32; 16];
            for r in 0..4 { for c in 0..4 { out[r * 4 + c] = a[c * 4 + r]; } }
            return Mat4(out);
        }
    }
    let t = node.get("translation").map(|v| v.as_arr()).unwrap_or(&[]);
    let r = node.get("rotation").map(|v| v.as_arr()).unwrap_or(&[]);
    let s = node.get("scale").map(|v| v.as_arr()).unwrap_or(&[]);
    let g = |a: &[Json], i: usize, d: f32| a.get(i).map(|v| v.as_f64() as f32).unwrap_or(d);
    let (x, y, z, w) = (g(r, 0, 0.0), g(r, 1, 0.0), g(r, 2, 0.0), g(r, 3, 1.0));
    let rot = Mat4([
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), 0.0,
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), 0.0,
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]);
    Mat4::translation(Vec3::new(g(t, 0, 0.0), g(t, 1, 0.0), g(t, 2, 0.0)))
        .mul(rot)
        .mul(Mat4::scale(Vec3::new(g(s, 0, 1.0), g(s, 1, 1.0), g(s, 2, 1.0))))
}

/// Muat GLB (biner) atau glTF JSON dengan buffer data-URI base64
/// tidak didukung — GLB adalah jalur utama; JSON murni butuh
/// buffer eksternal yang diserahkan pemanggil lewat `load_gltf_json`.
pub fn load_glb(bytes: &[u8]) -> Result<Vec<GltfPart>, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" { return Err("bukan GLB".into()); }
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json_bytes = bytes.get(20..20 + json_len).ok_or("GLB json pendek")?;
    let bin_start = 20 + json_len;
    let bin = if bytes.len() > bin_start + 8 {
        let bin_len = u32::from_le_bytes(bytes[bin_start..bin_start + 4].try_into().unwrap()) as usize;
        bytes.get(bin_start + 8..bin_start + 8 + bin_len).unwrap_or(&[]).to_vec()
    } else { Vec::new() };
    load_gltf_json(json_bytes, vec![bin])
}

pub fn load_gltf_json(json_bytes: &[u8], buffers: Vec<Vec<u8>>) -> Result<Vec<GltfPart>, String> {
    let root = Parser { b: json_bytes, i: 0 }.value()?;
    let materials: Vec<PtMaterial> = root.get("materials").map(|m| m.as_arr()).unwrap_or(&[])
        .iter().map(|m| {
            let pbr = m.get("pbrMetallicRoughness");
            let base = pbr.and_then(|p| p.get("baseColorFactor")).map(|v| v.as_arr()).unwrap_or(&[]);
            let g = |a: &[Json], i: usize, d: f32| a.get(i).map(|v| v.as_f64() as f32).unwrap_or(d);
            let em = m.get("emissiveFactor").map(|v| v.as_arr()).unwrap_or(&[]);
            PtMaterial {
                albedo: (g(base, 0, 1.0), g(base, 1, 1.0), g(base, 2, 1.0)),
                roughness: pbr.and_then(|p| p.get("roughnessFactor")).map(|v| v.as_f64() as f32).unwrap_or(1.0),
                metalness: pbr.and_then(|p| p.get("metallicFactor")).map(|v| v.as_f64() as f32).unwrap_or(1.0),
                emissive: (g(em, 0, 0.0), g(em, 1, 0.0), g(em, 2, 0.0)),
            }
        }).collect();
    let meshes = root.get("meshes").map(|m| m.as_arr()).unwrap_or(&[]);
    let nodes = root.get("nodes").map(|m| m.as_arr()).unwrap_or(&[]);
    let mut parts = Vec::new();
    // Telusuri node dari scene roots dengan transform terakumulasi.
    let scene_idx = root.get("scene").map(|v| v.as_f64() as usize).unwrap_or(0);
    let roots: Vec<usize> = root.get("scenes").map(|s| s.as_arr()).unwrap_or(&[])
        .get(scene_idx).and_then(|s| s.get("nodes")).map(|n| n.as_arr()).unwrap_or(&[])
        .iter().map(|v| v.as_f64() as usize).collect();
    let mut stack: Vec<(usize, Mat4)> = if roots.is_empty() {
        (0..nodes.len()).map(|i| (i, Mat4::identity())).collect()
    } else {
        roots.iter().map(|&i| (i, Mat4::identity())).collect()
    };
    while let Some((ni, parent)) = stack.pop() {
        let Some(node) = nodes.get(ni) else { continue };
        let world = parent.mul(node_transform(node));
        if let Some(children) = node.get("children") {
            for c in children.as_arr() { stack.push((c.as_f64() as usize, world)); }
        }
        let Some(mesh_idx) = node.get("mesh").map(|v| v.as_f64() as usize) else { continue };
        let Some(mesh) = meshes.get(mesh_idx) else { continue };
        for prim in mesh.get("primitives").map(|p| p.as_arr()).unwrap_or(&[]) {
            let attrs = prim.get("attributes").ok_or("attributes hilang")?;
            let pos_idx = attrs.get("POSITION").map(|v| v.as_f64() as usize).ok_or("POSITION hilang")?;
            let pos = accessor_f32(&root, &buffers, pos_idx)?;
            let positions: Vec<Vec3> = pos.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
            let indices: Vec<[u32; 3]> = if let Some(ii) = prim.get("indices").map(|v| v.as_f64() as usize) {
                accessor_f32(&root, &buffers, ii)?.chunks_exact(3)
                    .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect()
            } else {
                (0..positions.len() as u32).collect::<Vec<_>>().chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]]).collect()
            };
            let mat = prim.get("material").map(|v| v.as_f64() as usize)
                .and_then(|i| materials.get(i).copied())
                .unwrap_or_else(|| PtMaterial::diffuse(Color::WHITE));
            let face_color = Color::from_rgba(
                mat.albedo.0.clamp(0.0, 1.0), mat.albedo.1.clamp(0.0, 1.0),
                mat.albedo.2.clamp(0.0, 1.0), 1.0).unwrap_or(Color::WHITE);
            let mut mesh3d = Mesh3D::new(positions, indices.clone(), vec![face_color; indices.len()]);
            if let Some(ni2) = attrs.get("NORMAL").map(|v| v.as_f64() as usize) {
                let n = accessor_f32(&root, &buffers, ni2)?;
                mesh3d.normals = n.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
            } else {
                mesh3d.compute_smooth_normals();
            }
            if let Some(ti) = attrs.get("TEXCOORD_0").map(|v| v.as_f64() as usize) {
                let uv = accessor_f32(&root, &buffers, ti)?;
                mesh3d.uvs = uv.chunks_exact(2).map(|c| [c[0], 1.0 - c[1]]).collect();
            }
            // Kontrak glTF: part yang melanggar kontrak geometry
            // ditolak dengan nama part, bukan meledak di raster/PT.
            let name = node.get("name").map(|v| v.as_str().to_string()).unwrap_or_default();
            if let Err(audit) = mesh3d.validate_contract() {
                return Err(format!("glTF part '{name}': {}", audit.errors.join("; ")));
            }
            parts.push(GltfPart { name, mesh: mesh3d, material: mat, transform: world });
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn make_glb() -> Vec<u8> {
        // Satu segitiga, material merah metalik.
        let mut bin = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] { bin.extend(v.to_le_bytes()); }
        for v in [0u16, 1, 2] { bin.extend(v.to_le_bytes()); }
        while bin.len() % 4 != 0 { bin.push(0); }
        let json = format!(r#"{{"asset":{{"version":"2.0"}},"scene":0,
            "scenes":[{{"nodes":[0]}}],
            "nodes":[{{"name":"tri","mesh":0,"translation":[1,2,3]}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[1,0,0,1],"metallicFactor":0.9,"roughnessFactor":0.3}}}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
                         {{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},
                           {{"buffer":0,"byteOffset":36,"byteLength":6}}],
            "buffers":[{{"byteLength":{}}}]}}"#, bin.len());
        let mut jb = json.into_bytes();
        while jb.len() % 4 != 0 { jb.push(b' '); }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::new();
        out.extend(b"glTF");
        out.extend(2u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend((jb.len() as u32).to_le_bytes());
        out.extend(b"JSON");
        out.extend(&jb);
        out.extend((bin.len() as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(&bin);
        out
    }
    #[test]
    fn glb_roundtrip() {
        let parts = load_glb(&make_glb()).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].name, "tri");
        assert_eq!(parts[0].mesh.indices.len(), 1);
        assert!((parts[0].material.metalness - 0.9).abs() < 1e-6);
        let p = parts[0].transform.transform_point(Vec3::ZERO);
        assert!((p.x - 1.0).abs() < 1e-6 && (p.y - 2.0).abs() < 1e-6);
    }
}
