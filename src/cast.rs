//! Preset karakter bloky generik untuk scene3d (v0.4.1).
//!
//! Terinspirasi struktur pustaka karakter repo MIT
//! `yuzhang-zhong/roblox-style-video` (55 karakter + 41 wajah + topi/
//! aksesori punggung sebagai data palet), ditulis ulang clean-room di
//! Rust: proporsi bloky generik, wajah decal gambar sendiri, tanpa
//! nama/wajah/logo/karakter klasik Roblox. Satu badan, yang berbeda:
//! palet kulit/atasan/celana/sepatu, gaya rambut, topi, aksesori
//! punggung, fitur wajah, ekspresi bawaan, skala anak/dewasa.
//!
//! Pakai: `let m = CastMeshes::new(); let p = preset("farmer").unwrap();
//! push_character(&mut objs, &m, &p, pos, yaw, t, walk, phase, None);`
//! Variasi warna: `p.colourway(2)`. Warga acak deterministik: `auto(seed)`.

use crate::rgb;
use crate::scene3d::{Mat4, Mesh3D, Object3D, Transform3D, Vec3};
use crate::tiny_skia::Color;

pub type Rgb = (u8, u8, u8);
fn c(v: Rgb) -> Color {
    rgb(v.0, v.1, v.2)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Face {
    Smile, Grin, Smirk, Chill, Deadpan, Happy, Laugh, Wink, Cute, Cool,
    Nervous, Scared, Sus, Determined, Evil, Sleepy, Surprised,
    HeartEyes, StarEyes, Angry, Sad,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hair {
    Bald, Buzz, Short, Messy, Spiky, Curly, Long, Bob, Ponytail, Pigtails, Bun, SidePart,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hat {
    None, Cap, Beanie, Crown, HardHat, ChefHat, WizardHat, CowboyHat, PirateHat,
    StrawHat, FlatCap, GradCap, PartyHat, SantaHat, Headphones, Headband,
    CatEars, BunnyEars, BearEars, Halo, Horns, Antennae, Sprout, Tiara,
    NurseCap, FireHelmet, SpaceHelmet, Flower,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Back {
    None, Cape, Wings, BatWings, Backpack, DeliveryBox, OxygenTank, LaptopBag,
    GiftSack, Sword,
}

pub mod feat {
    pub const GLASSES: u8 = 1;
    pub const SUNGLASSES: u8 = 2;
    pub const BEARD: u8 = 4;
    pub const MUSTACHE: u8 = 8;
    pub const BLUSH: u8 = 16;
    pub const SKIRT: u8 = 32;
    pub const SHORTS: u8 = 64;
    pub const SLEEVELESS: u8 = 128;
}

#[derive(Clone, Copy, Debug)]
pub struct CharacterPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub group: &'static str,
    pub skin: Rgb,
    pub top: Rgb,
    pub trim: Rgb,
    pub accent: Rgb,
    pub pants: Rgb,
    pub shoes: Rgb,
    pub hair: Hair,
    pub hair_color: Rgb,
    pub hat: Hat,
    pub hat_color: Rgb,
    pub back: Back,
    pub back_color: Rgb,
    pub face: Face,
    pub features: u8,
    /// 1.0 dewasa, ~0.78 anak.
    pub scale: f32,
}

const fn p(
    id: &'static str, name: &'static str, group: &'static str,
    skin: Rgb, top: Rgb, trim: Rgb, accent: Rgb, pants: Rgb, shoes: Rgb,
    hair: Hair, hair_color: Rgb, hat: Hat, hat_color: Rgb,
    back: Back, back_color: Rgb, face: Face, features: u8, scale: f32,
) -> CharacterPreset {
    CharacterPreset { id, name, group, skin, top, trim, accent, pants, shoes,
        hair, hair_color, hat, hat_color, back, back_color, face, features, scale }
}

const LIGHT: Rgb = (246, 198, 152);
const MEDIUM: Rgb = (222, 160, 110);
const TAN: Rgb = (196, 128, 84);
const BROWN: Rgb = (140, 88, 58);
const DARK: Rgb = (96, 60, 40);
const WHITE: Rgb = (250, 250, 252);
const BLACK: Rgb = (28, 28, 34);
const GOLD: Rgb = (234, 180, 40);

/// 36 preset generik lintas kelompok (pekerjaan, sekolah, kota, fantasi,
/// pahlawan, lucu/musiman, warga harian). Arketipe generik, bukan tokoh
/// berhak cipta mana pun.
pub const PRESETS: &[CharacterPreset] = &[
    // Warga harian (hero demo + tetangga)
    p("hero_hoodie","Hoodie Hero","daily",LIGHT,(36,158,166),(26,122,130),(255,210,64),(68,82,134),(232,96,80),Hair::Short,(98,62,40),Hat::None,BLACK,Back::None,BLACK,Face::Smile,0,1.0),
    p("commuter","Commuter","daily",MEDIUM,(70,90,140),(48,64,104),(240,240,240),(52,56,68),(30,30,36),Hair::SidePart,(30,26,24),Hat::None,BLACK,Back::LaptopBag,(40,44,54),Face::Deadpan,feat::GLASSES,1.0),
    p("runner","Runner","daily",TAN,(240,110,60),(200,84,44),WHITE,(36,40,54),(250,250,250),Hair::Ponytail,(40,28,20),Hat::Headband,WHITE,Back::None,BLACK,Face::Determined,feat::SHORTS|feat::SLEEVELESS,1.0),
    p("grandma","Grandma","daily",LIGHT,(176,120,168),(130,84,124),(236,230,220),(90,80,100),(80,60,50),Hair::Bun,(214,214,222),Hat::None,BLACK,Back::None,BLACK,Face::Happy,feat::GLASSES|feat::BLUSH,0.96),
    p("grandpa","Grandpa","daily",LIGHT,(120,140,110),(84,100,76),(236,230,210),(110,96,80),(70,50,40),Hair::SidePart,(222,222,226),Hat::FlatCap,(110,96,80),Back::None,BLACK,Face::Chill,feat::GLASSES|feat::MUSTACHE,0.98),
    // Pekerjaan
    p("doctor","Doctor","jobs",LIGHT,WHITE,(210,218,228),(56,132,220),(52,70,102),(40,44,52),Hair::SidePart,(70,44,28),Hat::Headband,WHITE,Back::None,BLACK,Face::Smile,feat::GLASSES,1.0),
    p("nurse","Nurse","jobs",MEDIUM,(94,200,196),(62,160,158),WHITE,(94,200,196),(244,246,250),Hair::Bun,(40,26,18),Hat::NurseCap,WHITE,Back::None,BLACK,Face::Happy,0,1.0),
    p("firefighter","Firefighter","jobs",TAN,(196,150,64),(150,110,40),(250,230,80),(196,150,64),(30,32,36),Hair::Buzz,(40,30,24),Hat::FireHelmet,(214,40,40),Back::None,BLACK,Face::Determined,0,1.02),
    p("police","Police Officer","jobs",BROWN,(30,56,128),(18,32,78),(250,204,21),(24,34,68),(20,26,38),Hair::Buzz,(24,20,18),Hat::Cap,(24,40,96),Back::None,BLACK,Face::Deadpan,feat::SUNGLASSES,1.02),
    p("astronaut","Astronaut","jobs",LIGHT,(240,242,246),(180,188,200),(52,120,230),(240,242,246),(150,160,174),Hair::Short,(60,42,30),Hat::SpaceHelmet,WHITE,Back::OxygenTank,(200,206,216),Face::StarEyes,0,1.0),
    p("chef","Head Chef","jobs",LIGHT,(252,250,242),(30,32,40),(51,65,85),(30,32,40),(30,32,40),Hair::Short,(60,40,28),Hat::ChefHat,WHITE,Back::None,BLACK,Face::Grin,feat::MUSTACHE,1.0),
    p("delivery_rider","Delivery Rider","jobs",MEDIUM,(250,196,20),(40,44,52),(250,230,80),(40,44,52),WHITE,Hair::Short,(30,24,20),Hat::HardHat,(250,196,20),Back::DeliveryBox,(250,196,20),Face::Nervous,0,1.0),
    p("farmer","Farmer","jobs",TAN,(214,64,54),(150,40,34),(250,240,230),(58,96,164),(110,70,40),Hair::Short,(150,96,50),Hat::StrawHat,(232,204,140),Back::None,BLACK,Face::Happy,feat::BLUSH,1.0),
    p("office_worker","Office Worker","jobs",LIGHT,(56,64,82),(36,42,56),(64,120,214),(44,50,64),(26,28,32),Hair::SidePart,(30,24,20),Hat::None,BLACK,Back::LaptopBag,(40,44,54),Face::Deadpan,feat::GLASSES,1.0),
    p("scientist","Scientist","jobs",LIGHT,WHITE,(210,218,228),(120,200,60),(60,64,76),(40,44,52),Hair::Spiky,(236,236,240),Hat::None,BLACK,Back::None,BLACK,Face::Evil,feat::GLASSES,1.0),
    p("builder","Builder","jobs",MEDIUM,(249,115,22),(200,88,16),(250,220,90),(40,64,110),(90,60,40),Hair::Short,(70,46,30),Hat::HardHat,(250,200,30),Back::None,BLACK,Face::Grin,0,1.02),
    // Sekolah
    p("student","Student","school",LIGHT,(32,44,84),(20,28,56),(200,40,50),(44,52,70),(26,28,32),Hair::Short,(26,22,20),Hat::None,BLACK,Back::Backpack,(120,80,180),Face::Smile,0,0.88),
    p("student_girl","Student Girl","school",LIGHT,WHITE,(32,48,104),(214,40,60),(32,48,104),(26,28,32),Hair::Long,(30,24,22),Hat::Flower,(250,220,90),Back::Backpack,(240,140,180),Face::Cute,feat::SKIRT|feat::BLUSH,0.88),
    p("graduate","Graduate","school",MEDIUM,(28,30,38),(16,18,24),GOLD,(28,30,38),(26,28,32),Hair::Short,(30,24,20),Hat::GradCap,BLACK,Back::None,BLACK,Face::Laugh,0,1.0),
    p("nerd","Study Nerd","school",LIGHT,(230,214,170),(168,140,92),(120,56,40),(110,84,60),(80,56,40),Hair::SidePart,(60,40,26),Hat::None,BLACK,Back::Backpack,(90,140,90),Face::Sus,feat::GLASSES,0.94),
    // Kota
    p("skater","Skater","city",TAN,(24,26,32),(240,240,240),(255,90,40),(86,96,110),(244,244,240),Hair::Messy,(36,28,24),Hat::Beanie,(255,90,40),Back::None,BLACK,Face::Cool,0,0.95),
    p("gamer","Gamer","city",LIGHT,(76,52,160),(50,32,118),(56,220,200),(32,36,48),WHITE,Hair::Messy,(40,30,26),Hat::Headphones,(40,44,54),Back::None,BLACK,Face::Sus,0,0.97),
    p("puffer","Winter Puffer","city",LIGHT,(236,96,60),(190,70,40),(40,44,54),(40,44,54),(240,236,224),Hair::Short,(50,36,28),Hat::Beanie,(240,236,224),Back::None,BLACK,Face::Chill,feat::BLUSH,1.0),
    p("idol","Stage Idol","city",LIGHT,(236,72,153),(190,40,120),(255,230,120),(24,26,34),WHITE,Hair::Ponytail,(250,160,200),Hat::Headphones,(40,40,48),Back::None,BLACK,Face::Wink,feat::BLUSH,0.98),
    p("baller","Hooper","city",BROWN,(214,40,52),WHITE,WHITE,(214,40,52),WHITE,Hair::Buzz,(24,20,18),Hat::Headband,WHITE,Back::None,BLACK,Face::Determined,feat::SHORTS|feat::SLEEVELESS,1.03),
    // Fantasi
    p("ninja","Ninja","fantasy",LIGHT,(30,32,40),(18,20,26),(210,36,48),(30,32,40),(18,20,26),Hair::Short,(26,22,20),Hat::Headband,(210,36,48),Back::Sword,(170,178,190),Face::Determined,0,0.98),
    p("pirate","Pirate Captain","fantasy",TAN,(244,238,226),(60,40,30),(190,36,40),(46,40,36),(40,28,20),Hair::Long,(40,26,18),Hat::PirateHat,(30,28,34),Back::None,BLACK,Face::Evil,feat::BEARD,1.02),
    p("knight","Knight","fantasy",LIGHT,(190,198,212),(140,150,166),(36,84,190),(150,160,176),(110,118,132),Hair::Short,(70,48,32),Hat::HardHat,(190,198,212),Back::Cape,(36,84,190),Face::Determined,0,1.03),
    p("wizard","Wizard","fantasy",LIGHT,(76,56,170),(50,36,120),GOLD,(76,56,170),(40,30,80),Hair::Long,(230,230,236),Hat::WizardHat,(76,56,170),Back::None,BLACK,Face::Sus,feat::BEARD,1.0),
    p("witch","Witch","fantasy",(170,220,160),(34,30,44),(20,18,26),(150,70,200),(34,30,44),(20,18,26),Hair::Long,(120,60,170),Hat::WizardHat,(24,22,30),Back::None,BLACK,Face::Evil,0,0.97),
    p("robot","Robot","fantasy",(176,186,200),(150,162,180),(100,110,128),(56,220,255),(120,130,148),(80,88,104),Hair::Bald,BLACK,Hat::Antennae,(230,60,60),Back::None,BLACK,Face::Surprised,0,1.0),
    p("cowboy","Cowboy","fantasy",TAN,(180,60,44),(120,76,44),GOLD,(58,96,164),(110,66,36),Hair::Short,(110,70,40),Hat::CowboyHat,(140,96,56),Back::None,BLACK,Face::Smirk,feat::MUSTACHE,1.02),
    // Pahlawan & lucu
    p("superhero","Superhero","heroes",LIGHT,(36,84,214),(24,56,150),(250,204,21),(36,84,214),(214,36,48),Hair::Short,(26,22,20),Hat::None,BLACK,Back::Cape,(214,36,48),Face::Determined,0,1.04),
    p("princess","Princess","heroes",LIGHT,(248,150,196),(214,96,150),WHITE,(248,150,196),(250,220,120),Hair::Long,(250,214,110),Hat::Tiara,GOLD,Back::None,BLACK,Face::HeartEyes,feat::SKIRT|feat::BLUSH,0.95),
    p("angel","Angel","heroes",LIGHT,(252,252,250),(232,220,180),GOLD,(252,252,250),(250,220,120),Hair::Curly,(250,220,140),Hat::Halo,GOLD,Back::Wings,WHITE,Face::Happy,feat::BLUSH,0.95),
    p("cat_kid","Cat Hoodie Kid","cute",LIGHT,WHITE,(220,224,232),(250,160,190),(60,64,80),(250,160,190),Hair::Bob,(60,40,30),Hat::CatEars,WHITE,Back::None,BLACK,Face::Cute,feat::BLUSH,0.78),
    p("bunny_kid","Bunny Kid","cute",LIGHT,(250,214,226),(236,170,196),WHITE,(250,214,226),WHITE,Hair::Short,(120,80,60),Hat::BunnyEars,(250,214,226),Back::None,BLACK,Face::Happy,feat::BLUSH,0.78),
    p("dino_kid","Dino Kid","cute",LIGHT,(110,196,90),(70,150,60),(250,220,80),(60,64,80),(250,220,80),Hair::Short,(50,38,28),Hat::Sprout,(250,220,80),Back::None,BLACK,Face::Laugh,0,0.78),
    p("party_kid","Party Kid","cute",BROWN,(70,200,230),(40,150,190),(250,90,160),(40,44,60),WHITE,Hair::Curly,(30,24,20),Hat::PartyHat,(250,90,160),Back::None,BLACK,Face::StarEyes,0,0.8),
    p("santa","Santa","cute",LIGHT,(210,30,40),(250,250,248),GOLD,(210,30,40),(26,26,30),Hair::Short,WHITE,Hat::SantaHat,(210,30,40),Back::GiftSack,(150,100,60),Face::Laugh,feat::BEARD|feat::BLUSH,1.0),
];

pub fn preset(id: &str) -> Option<CharacterPreset> {
    PRESETS.iter().find(|x| x.id == id).copied()
}

fn hue_rotate(v: Rgb, deg: f32) -> Rgb {
    // Rotasi hue kasar via matriks YIQ (cukup untuk colourway kerumunan).
    let (r, g, b) = (v.0 as f32 / 255.0, v.1 as f32 / 255.0, v.2 as f32 / 255.0);
    let a = deg.to_radians();
    let (cos, sin) = (a.cos(), a.sin());
    let m = [
        [0.299 + 0.701 * cos + 0.168 * sin, 0.587 - 0.587 * cos + 0.330 * sin, 0.114 - 0.114 * cos - 0.5 * sin],
        [0.299 - 0.299 * cos - 0.328 * sin, 0.587 + 0.413 * cos + 0.035 * sin, 0.114 - 0.114 * cos + 0.292 * sin],
        [0.299 - 0.3 * cos + 1.25 * sin, 0.587 - 0.588 * cos - 1.05 * sin, 0.114 + 0.886 * cos - 0.203 * sin],
    ];
    let f = |row: [f32; 3]| ((row[0] * r + row[1] * g + row[2] * b).clamp(0.0, 1.0) * 255.0) as u8;
    (f(m[0]), f(m[1]), f(m[2]))
}

impl CharacterPreset {
    /// Colourway ~2, ~3, …: palet pakaian/rambut/topi diputar hue-nya,
    /// kulit dan identitas preset tetap (untuk kerumunan/kembaran).
    pub fn colourway(mut self, variant: u32) -> Self {
        if variant <= 1 {
            return self;
        }
        let deg = (variant - 1) as f32 * 67.0;
        self.top = hue_rotate(self.top, deg);
        self.trim = hue_rotate(self.trim, deg);
        self.pants = hue_rotate(self.pants, deg * 0.6);
        self.hat_color = hue_rotate(self.hat_color, deg);
        self.back_color = hue_rotate(self.back_color, deg);
        self
    }
}

fn hash(seed: u32) -> f32 {
    ((seed.wrapping_mul(2654435761) >> 8) as f32 / 16_777_216.0).fract()
}

/// Warga "auto" deterministik dari seed: kombinasi palet/rambut/topi/wajah
/// yang koheren, beda antar seed (kerumunan tanpa preset bernama).
pub fn auto(seed: u32) -> CharacterPreset {
    const SKINS: [Rgb; 5] = [LIGHT, MEDIUM, TAN, BROWN, DARK];
    const TOPS: [Rgb; 10] = [
        (214, 64, 54), (36, 158, 166), (250, 196, 20), (120, 90, 200),
        (240, 130, 170), (80, 170, 90), (70, 120, 220), (240, 240, 244),
        (60, 64, 80), (250, 140, 60),
    ];
    const PANTS: [Rgb; 6] = [
        (58, 96, 164), (44, 50, 64), (110, 84, 60), (36, 40, 54),
        (150, 150, 160), (90, 70, 110),
    ];
    const HAIRS: [Hair; 8] = [
        Hair::Short, Hair::Messy, Hair::Curly, Hair::Long,
        Hair::Bob, Hair::Ponytail, Hair::Buzz, Hair::SidePart,
    ];
    const HAIR_C: [Rgb; 6] = [
        (30, 24, 20), (70, 46, 30), (150, 96, 50),
        (230, 200, 140), (180, 70, 50), (90, 90, 100),
    ];
    const HATS: [Hat; 6] = [Hat::None, Hat::None, Hat::Cap, Hat::Beanie, Hat::StrawHat, Hat::Headband];
    const FACES: [Face; 8] = [
        Face::Smile, Face::Happy, Face::Chill, Face::Deadpan,
        Face::Grin, Face::Smirk, Face::Sleepy, Face::Cute,
    ];
    let pick = |n: usize, salt: u32| (hash(seed.wrapping_add(salt * 7919)) * n as f32) as usize % n;
    let top = TOPS[pick(TOPS.len(), 1)];
    CharacterPreset {
        id: "auto", name: "Townsperson", group: "auto",
        skin: SKINS[pick(SKINS.len(), 2)],
        top, trim: hue_rotate(top, 24.0), accent: WHITE,
        pants: PANTS[pick(PANTS.len(), 3)],
        shoes: if hash(seed + 5) > 0.5 { WHITE } else { BLACK },
        hair: HAIRS[pick(HAIRS.len(), 4)],
        hair_color: HAIR_C[pick(HAIR_C.len(), 5)],
        hat: HATS[pick(HATS.len(), 6)],
        hat_color: TOPS[pick(TOPS.len(), 7)],
        back: if hash(seed + 9) > 0.72 { Back::Backpack } else { Back::None },
        back_color: TOPS[pick(TOPS.len(), 8)],
        face: FACES[pick(FACES.len(), 9)],
        features: if hash(seed + 11) > 0.8 { feat::GLASSES } else { 0 },
        scale: 0.9 + hash(seed + 13) * 0.14,
    }
}

/// Mesh unit putih bersama; warna datang dari tint per objek.
pub struct CastMeshes {
    pub torso: Mesh3D,
    pub arm: Mesh3D,
    pub leg: Mesh3D,
    pub shoe: Mesh3D,
    pub head: Mesh3D,
    pub box1: Mesh3D,
    pub quad: Mesh3D,
    pub cyl: Mesh3D,
    pub skirt: Mesh3D,
}
impl CastMeshes {
    pub fn new() -> Self {
        let w = [WHITE; 6].map(c);
        Self {
            torso: Mesh3D::cuboid(1.16, 1.16, 0.6, w),
            arm: Mesh3D::cuboid(0.42, 1.12, 0.42, w),
            leg: Mesh3D::cuboid(0.44, 1.12, 0.46, w),
            shoe: Mesh3D::cuboid(0.46, 0.22, 0.68, w),
            head: Mesh3D::cube_solid(0.8, c(WHITE)),
            box1: Mesh3D::cuboid(1.0, 1.0, 1.0, w),
            quad: Mesh3D::quad(1.0, 1.0, c(WHITE)),
            cyl: Mesh3D::cylinder(0.5, 1.0, 14, c(WHITE)),
            skirt: Mesh3D::cuboid(1.24, 0.62, 0.78, w),
        }
    }
}
impl Default for CastMeshes {
    fn default() -> Self {
        Self::new()
    }
}

/// Gambar satu karakter preset di `pos` (tanah), menghadap `yaw` derajat
/// (0 = +Z ke kamera depan jalan), animasi jalan `walk` 0..1 pada waktu
/// `t` dengan offset fase antar warga. `face` menimpa ekspresi bawaan.
#[allow(clippy::too_many_arguments)]
pub fn push_character<'a>(
    objs: &mut Vec<Object3D<'a>>,
    m: &'a CastMeshes,
    preset: &CharacterPreset,
    pos: Vec3,
    yaw: f32,
    t: f32,
    walk: f32,
    phase_off: f32,
    face: Option<Face>,
) {
    let s = preset.scale;
    let phase = t * 7.4 + phase_off;
    let swing = phase.sin() * 27.0 * walk;
    let bob = (phase * 2.0).sin().abs() * 0.055 * walk
        + (t * 1.9 + phase_off).sin() * 0.012 * (1.0 - walk);
    let roll = phase.sin() * 2.4 * walk;
    let base = Vec3::new(pos.x, pos.y + bob * s, pos.z);
    let mut place = Placer { base, yaw, s };
    let one = Vec3::new(1.0, 1.0, 1.0);
    let f = preset.features;

    // Kaki: celana / celana pendek (kulit di bawah) / rok.
    for (dx, sw) in [(-0.29f32, swing), (0.29, -swing)] {
        let dir = Mat4::rotation_x(sw).transform_dir(Vec3::new(0.0, -0.56, 0.0));
        let leg_c = if f & feat::SHORTS != 0 { preset.skin } else { preset.pants };
        place.place(objs, &m.leg, Vec3::new(dx, 1.12, 0.0) + dir, Vec3::new(sw, 0.0, 0.0), one, leg_c, 0.0);
        if f & feat::SHORTS != 0 {
            let hip = Mat4::rotation_x(sw).transform_dir(Vec3::new(0.0, -0.18, 0.0));
            place.place(objs, &m.leg, Vec3::new(dx, 1.12, 0.0) + hip, Vec3::new(sw, 0.0, 0.0),
                  Vec3::new(1.06, 0.36, 1.06), preset.pants, 0.0);
        }
        let foot = Mat4::rotation_x(sw).transform_dir(Vec3::new(0.0, -1.04, 0.09));
        place.place(objs, &m.shoe, Vec3::new(dx, 1.12, 0.0) + foot, Vec3::new(sw, 0.0, 0.0), one, preset.shoes, 0.0);
    }
    if f & feat::SKIRT != 0 {
        place.place(objs, &m.skirt, Vec3::new(0.0, 1.18, 0.0), Vec3::new(0.0, 0.0, roll), one, preset.pants, 0.0);
    }
    // Torso + panel depan (trim) + aksen dada.
    place.place(objs, &m.torso, Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 0.0, roll), one, preset.top, 0.0);
    place.place(objs, &m.quad, Vec3::new(0.0, 1.86, 0.315), Vec3::new(0.0, 0.0, roll),
          Vec3::new(0.52, 0.62, 1.0), preset.trim, 0.18);
    place.place(objs, &m.quad, Vec3::new(0.0, 1.98, 0.325), Vec3::new(0.0, 0.0, 45.0 + roll),
          Vec3::new(0.2, 0.2, 1.0), preset.accent, 0.55);
    // Lengan: lengan baju warna top, tangan kulit (ujung bawah).
    let open = (1.0 - walk) * 11.0;
    for (dx, sw, side) in [(-0.8f32, -swing, -1.0f32), (0.8, swing, 1.0)] {
        let idle = (t * 1.9 + phase_off + side).sin() * 3.0 * (1.0 - walk);
        let dir = Mat4::rotation_x(sw + idle)
            .transform_dir(Vec3::new(side * open.to_radians().sin() * 0.56, -0.56, 0.0));
        let arm_c = if f & feat::SLEEVELESS != 0 { preset.skin } else { preset.top };
        place.place(objs, &m.arm, Vec3::new(dx, 2.2, 0.0) + dir,
              Vec3::new(sw + idle, 0.0, side * open), one, arm_c, 0.0);
        let hand = Mat4::rotation_x(sw + idle).transform_dir(Vec3::new(
            side * open.to_radians().sin() * 1.0, -1.0, 0.0));
        place.place(objs, &m.box1, Vec3::new(dx, 2.2, 0.0) + hand,
              Vec3::new(sw + idle, 0.0, side * open), Vec3::new(0.43, 0.24, 0.43), preset.skin, 0.0);
    }
    // Aksesori punggung.
    match preset.back {
        Back::None => {}
        Back::Cape => place.place(objs, &m.box1, Vec3::new(0.0, 1.62, -0.42),
            Vec3::new(6.0 + walk * 5.0, 0.0, roll), Vec3::new(1.05, 1.5, 0.09), preset.back_color, 0.0),
        Back::Wings | Back::BatWings => {
            for side in [-1.0f32, 1.0] {
                let flap = (t * 3.2 + phase_off).sin() * 7.0;
                place.place(objs, &m.box1, Vec3::new(side * 0.72, 1.98, -0.36),
                      Vec3::new(0.0, side * -24.0, side * (26.0 + flap)),
                      Vec3::new(0.95, 0.5, 0.07), preset.back_color, 0.12);
            }
        }
        Back::Backpack | Back::DeliveryBox | Back::GiftSack => {
            place.place(objs, &m.box1, Vec3::new(0.0, 1.74, -0.52), Vec3::new(0.0, 0.0, roll),
                  Vec3::new(0.78, 0.92, 0.42), preset.back_color, 0.0);
            place.place(objs, &m.quad, Vec3::new(0.0, 1.9, -0.74), Vec3::new(0.0, 180.0, 0.0),
                  Vec3::new(0.4, 0.3, 1.0), preset.accent, 0.4);
        }
        Back::OxygenTank => {
            for dx in [-0.24f32, 0.24] {
                place.place(objs, &m.cyl, Vec3::new(dx, 1.8, -0.5), Vec3::new(0.0, 0.0, 0.0),
                      Vec3::new(0.42, 0.95, 0.42), preset.back_color, 0.05);
            }
        }
        Back::LaptopBag => place.place(objs, &m.box1, Vec3::new(0.62, 1.28, -0.1),
            Vec3::new(0.0, 0.0, roll), Vec3::new(0.16, 0.62, 0.78), preset.back_color, 0.0),
        Back::Sword => place.place(objs, &m.box1, Vec3::new(0.3, 2.0, -0.42),
            Vec3::new(0.0, 0.0, 38.0), Vec3::new(0.11, 1.35, 0.05), preset.back_color, 0.35),
    }

    // Kepala + rambut + topi + wajah.
    let head_c = Vec3::new(0.0, 2.72, 0.0);
    let tilt = (phase * 2.0).sin() * 1.6 * walk;
    let hl = |o: Vec3| head_c + Mat4::rotation_x(tilt).transform_dir(o);
    place.place(objs, &m.head, head_c, Vec3::new(tilt, 0.0, roll * 0.5), one, preset.skin, 0.14);
    push_hair(&mut place, objs, m, preset, &hl, tilt);
    push_hat(&mut place, objs, m, preset, &hl, tilt, t, phase_off);
    push_face(&mut place, objs, m, preset, face.unwrap_or(preset.face), &hl, tilt, t, phase_off);
}

struct Placer { base: Vec3, yaw: f32, s: f32 }
impl Placer {
    fn place<'a>(&mut self, objs: &mut Vec<Object3D<'a>>, mesh: &'a Mesh3D, local: Vec3,
                 rot: Vec3, scale: Vec3, tint: Rgb, emissive: f32) {
        let world = self.base + Mat4::rotation_y(self.yaw).transform_dir(local * self.s);
        objs.push(
            Object3D::new(
                mesh,
                Transform3D::at(world.x, world.y, world.z)
                    .rotated(rot.x, self.yaw + rot.y, rot.z)
                    .scaled(scale.x * self.s, scale.y * self.s, scale.z * self.s),
            )
            .with_tint(c(tint))
            .with_emissive(emissive),
        );
    }
}

fn push_hair<'a>(place: &mut Placer, objs: &mut Vec<Object3D<'a>>, m: &'a CastMeshes,
             p: &CharacterPreset, hl: &dyn Fn(Vec3) -> Vec3, tilt: f32) {
    let hc = p.hair_color;
    let cap = |place: &mut Placer, objs: &mut Vec<Object3D<'a>>, o: Vec3, sc: Vec3, rz: f32| {
        place.place(objs, &m.box1, hl(o), Vec3::new(tilt, 0.0, rz), sc, hc, 0.0);
    };
    match p.hair {
        Hair::Bald => {}
        Hair::Buzz => cap(place, objs, Vec3::new(0.0, 0.4, -0.02), Vec3::new(0.84, 0.14, 0.84), 0.0),
        Hair::Short | Hair::SidePart => {
            cap(place, objs, Vec3::new(0.0, 0.36, -0.04), Vec3::new(0.88, 0.3, 0.88), 0.0);
            cap(place, objs, Vec3::new(0.0, 0.12, -0.38), Vec3::new(0.88, 0.52, 0.16), 0.0);
            if p.hair == Hair::SidePart {
                cap(place, objs, Vec3::new(-0.14, 0.3, 0.38), Vec3::new(0.56, 0.2, 0.14), -6.0);
            }
        }
        Hair::Messy | Hair::Spiky | Hair::Curly => {
            cap(place, objs, Vec3::new(0.0, 0.38, -0.03), Vec3::new(0.9, 0.3, 0.9), 0.0);
            let n = if p.hair == Hair::Curly { 5 } else { 4 };
            for i in 0..n {
                let x = -0.32 + i as f32 * (0.64 / (n - 1) as f32);
                let h = if p.hair == Hair::Spiky { 0.42 } else { 0.26 };
                cap(place, objs, Vec3::new(x, 0.58, -0.05 + (i % 2) as f32 * 0.14),
                    Vec3::new(0.24, h, 0.3), (i as f32 - 2.0) * 9.0);
            }
            cap(place, objs, Vec3::new(0.0, 0.1, -0.39), Vec3::new(0.88, 0.5, 0.15), 0.0);
        }
        Hair::Long | Hair::Bob => {
            cap(place, objs, Vec3::new(0.0, 0.37, -0.03), Vec3::new(0.9, 0.32, 0.9), 0.0);
            let len = if p.hair == Hair::Long { 1.25 } else { 0.72 };
            cap(place, objs, Vec3::new(0.0, 0.42 - len / 2.0, -0.42), Vec3::new(0.9, len, 0.18), 0.0);
            for side in [-1.0f32, 1.0] {
                cap(place, objs, Vec3::new(side * 0.44, 0.42 - len / 2.4, 0.05),
                    Vec3::new(0.16, len * 0.82, 0.6), 0.0);
            }
        }
        Hair::Ponytail => {
            cap(place, objs, Vec3::new(0.0, 0.37, -0.03), Vec3::new(0.88, 0.3, 0.88), 0.0);
            cap(place, objs, Vec3::new(0.0, -0.12, -0.52), Vec3::new(0.34, 1.05, 0.3), 0.0);
        }
        Hair::Pigtails => {
            cap(place, objs, Vec3::new(0.0, 0.37, -0.03), Vec3::new(0.88, 0.3, 0.88), 0.0);
            for side in [-1.0f32, 1.0] {
                cap(place, objs, Vec3::new(side * 0.56, -0.05, -0.05),
                    Vec3::new(0.3, 0.95, 0.34), side * 7.0);
            }
        }
        Hair::Bun => {
            cap(place, objs, Vec3::new(0.0, 0.38, -0.03), Vec3::new(0.86, 0.26, 0.86), 0.0);
            place.place(objs, &m.cyl, hl(Vec3::new(0.0, 0.62, -0.18)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.44, 0.36, 0.44), hc, 0.0);
        }
    }
}

fn push_hat<'a>(place: &mut Placer, objs: &mut Vec<Object3D<'a>>, m: &'a CastMeshes,
            p: &CharacterPreset, hl: &dyn Fn(Vec3) -> Vec3, tilt: f32, t: f32, phase_off: f32) {
    let hc = p.hat_color;
    let bx = |place: &mut Placer, objs: &mut Vec<Object3D<'a>>, o: Vec3, sc: Vec3, rot: Vec3, col: Rgb| {
        place.place(objs, &m.box1, hl(o), Vec3::new(tilt + rot.x, rot.y, rot.z), sc, col, 0.05);
    };
    match p.hat {
        Hat::None => {}
        Hat::Cap | Hat::FlatCap => {
            bx(place, objs, Vec3::new(0.0, 0.46, -0.03), Vec3::new(0.9, 0.26, 0.9), Vec3::new(0.0, 0.0, 0.0), hc);
            bx(place, objs, Vec3::new(0.0, 0.36, 0.58), Vec3::new(0.72, 0.09, 0.42), Vec3::new(0.0, 0.0, 0.0), hc);
        }
        Hat::Beanie => {
            bx(place, objs, Vec3::new(0.0, 0.44, -0.02), Vec3::new(0.92, 0.34, 0.92), Vec3::new(0.0, 0.0, 0.0), hc);
            place.place(objs, &m.cyl, hl(Vec3::new(0.0, 0.68, -0.02)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.3, 0.24, 0.3), WHITE, 0.1);
        }
        Hat::Crown | Hat::Tiara => {
            let (w, h) = if p.hat == Hat::Crown { (0.78, 0.34) } else { (0.6, 0.2) };
            bx(place, objs, Vec3::new(0.0, 0.52, 0.0), Vec3::new(w, h, w), Vec3::new(0.0, 0.0, 0.0), GOLD);
            for i in -1..=1 {
                bx(place, objs, Vec3::new(i as f32 * 0.28, 0.52 + h / 2.0 + 0.1, 0.3),
                   Vec3::new(0.16, 0.24, 0.16), Vec3::new(0.0, 0.0, 45.0), GOLD);
            }
        }
        Hat::HardHat | Hat::FireHelmet => {
            bx(place, objs, Vec3::new(0.0, 0.46, -0.02), Vec3::new(0.94, 0.3, 0.94), Vec3::new(0.0, 0.0, 0.0), hc);
            bx(place, objs, Vec3::new(0.0, 0.34, 0.0), Vec3::new(1.06, 0.1, 1.1), Vec3::new(0.0, 0.0, 0.0), hc);
            if p.hat == Hat::FireHelmet {
                bx(place, objs, Vec3::new(0.0, 0.26, -0.55), Vec3::new(0.94, 0.34, 0.3), Vec3::new(14.0, 0.0, 0.0), hc);
            }
        }
        Hat::ChefHat => {
            place.place(objs, &m.cyl, hl(Vec3::new(0.0, 0.72, -0.02)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.86, 0.66, 0.86), WHITE, 0.08);
            bx(place, objs, Vec3::new(0.0, 0.42, -0.02), Vec3::new(0.88, 0.18, 0.88), Vec3::new(0.0, 0.0, 0.0), WHITE);
        }
        Hat::WizardHat => {
            bx(place, objs, Vec3::new(0.0, 0.4, 0.0), Vec3::new(1.24, 0.1, 1.24), Vec3::new(0.0, 0.0, 0.0), hc);
            for i in 0..3 {
                let w = 0.82 - i as f32 * 0.24;
                bx(place, objs, Vec3::new(i as f32 * 0.07, 0.66 + i as f32 * 0.34, -0.02),
                   Vec3::new(w, 0.38, w), Vec3::new(0.0, 0.0, -7.0), hc);
            }
        }
        Hat::CowboyHat | Hat::StrawHat => {
            bx(place, objs, Vec3::new(0.0, 0.4, 0.0), Vec3::new(1.3, 0.09, 1.3), Vec3::new(0.0, 0.0, 0.0), hc);
            bx(place, objs, Vec3::new(0.0, 0.56, -0.02), Vec3::new(0.8, 0.3, 0.84), Vec3::new(0.0, 0.0, 0.0), hc);
            if p.hat == Hat::StrawHat {
                bx(place, objs, Vec3::new(0.0, 0.46, -0.02), Vec3::new(0.84, 0.12, 0.88),
                   Vec3::new(0.0, 0.0, 0.0), (214, 64, 54));
            }
        }
        Hat::PirateHat => {
            bx(place, objs, Vec3::new(0.0, 0.5, -0.02), Vec3::new(1.14, 0.34, 0.92), Vec3::new(0.0, 0.0, 0.0), hc);
            bx(place, objs, Vec3::new(0.0, 0.42, 0.42), Vec3::new(0.34, 0.2, 0.1),
               Vec3::new(0.0, 0.0, 45.0), WHITE);
        }
        Hat::GradCap => {
            bx(place, objs, Vec3::new(0.0, 0.52, 0.0), Vec3::new(1.14, 0.09, 1.14), Vec3::new(0.0, 0.0, 0.0), BLACK);
            bx(place, objs, Vec3::new(0.0, 0.42, 0.0), Vec3::new(0.8, 0.16, 0.8), Vec3::new(0.0, 0.0, 0.0), BLACK);
            bx(place, objs, Vec3::new(0.52, 0.3, 0.3), Vec3::new(0.09, 0.42, 0.09), Vec3::new(0.0, 0.0, 0.0), GOLD);
        }
        Hat::PartyHat | Hat::SantaHat => {
            for i in 0..3 {
                let w = 0.66 - i as f32 * 0.2;
                bx(place, objs, Vec3::new(i as f32 * 0.09, 0.6 + i as f32 * 0.27, -0.02),
                   Vec3::new(w, 0.3, w), Vec3::new(0.0, 0.0, -12.0), hc);
            }
            place.place(objs, &m.cyl, hl(Vec3::new(0.3, 1.28, -0.02)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.26, 0.22, 0.26), WHITE, 0.15);
            if p.hat == Hat::SantaHat {
                bx(place, objs, Vec3::new(0.0, 0.42, -0.02), Vec3::new(0.92, 0.18, 0.92),
                   Vec3::new(0.0, 0.0, 0.0), WHITE);
            }
        }
        Hat::Headphones => {
            bx(place, objs, Vec3::new(0.0, 0.48, -0.02), Vec3::new(0.94, 0.16, 0.5), Vec3::new(0.0, 0.0, 0.0), hc);
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.47, 0.02, 0.0), Vec3::new(0.18, 0.52, 0.52),
                   Vec3::new(0.0, 0.0, 0.0), hc);
            }
            bx(place, objs, Vec3::new(0.47, -0.34, 0.34), Vec3::new(0.09, 0.3, 0.09),
               Vec3::new(24.0, 0.0, 0.0), hc);
        }
        Hat::Headband => {
            bx(place, objs, Vec3::new(0.0, 0.3, 0.36), Vec3::new(0.86, 0.2, 0.14), Vec3::new(0.0, 0.0, 0.0), hc);
            bx(place, objs, Vec3::new(0.0, 0.3, -0.4), Vec3::new(0.86, 0.2, 0.14), Vec3::new(0.0, 0.0, 0.0), hc);
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.3, 0.08, -0.52), Vec3::new(0.13, 0.5, 0.06),
                   Vec3::new(10.0, 0.0, side * 12.0), hc);
            }
        }
        Hat::CatEars | Hat::BearEars => {
            for side in [-1.0f32, 1.0] {
                let (w, h, rz) = if p.hat == Hat::CatEars { (0.3, 0.42, side * -14.0) } else { (0.34, 0.3, 0.0) };
                bx(place, objs, Vec3::new(side * 0.3, 0.58, -0.02), Vec3::new(w, h, 0.18),
                   Vec3::new(0.0, 0.0, rz), hc);
                bx(place, objs, Vec3::new(side * 0.3, 0.56, 0.08), Vec3::new(w * 0.5, h * 0.55, 0.06),
                   Vec3::new(0.0, 0.0, rz), (250, 160, 190));
            }
        }
        Hat::BunnyEars => {
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.24, 0.92, -0.04), Vec3::new(0.26, 0.95, 0.14),
                   Vec3::new(0.0, 0.0, side * 8.0), hc);
                bx(place, objs, Vec3::new(side * 0.24, 0.9, 0.05), Vec3::new(0.13, 0.7, 0.05),
                   Vec3::new(0.0, 0.0, side * 8.0), (250, 160, 190));
            }
        }
        Hat::Halo => {
            place.place(objs, &m.cyl, hl(Vec3::new(0.0, 0.78 + (t * 2.4 + phase_off).sin() * 0.04, -0.02)),
                  Vec3::new(tilt, 0.0, 0.0), Vec3::new(0.72, 0.07, 0.72), GOLD, 0.85);
        }
        Hat::Horns => {
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.34, 0.56, -0.02), Vec3::new(0.2, 0.42, 0.2),
                   Vec3::new(0.0, 0.0, side * -22.0), (214, 40, 48));
            }
        }
        Hat::Antennae => {
            for side in [-1.0f32, 1.0] {
                let wob = (t * 4.0 + phase_off + side).sin() * 8.0;
                bx(place, objs, Vec3::new(side * 0.22, 0.66, -0.02), Vec3::new(0.07, 0.5, 0.07),
                   Vec3::new(0.0, 0.0, side * -16.0 + wob), (120, 128, 140));
                place.place(objs, &m.cyl, hl(Vec3::new(side * 0.36, 0.92, -0.02)),
                      Vec3::new(tilt, 0.0, 0.0), Vec3::new(0.22, 0.2, 0.22), hc, 0.7);
            }
        }
        Hat::Sprout => {
            bx(place, objs, Vec3::new(0.0, 0.56, -0.02), Vec3::new(0.08, 0.3, 0.08),
               Vec3::new(0.0, 0.0, 0.0), (70, 150, 60));
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.16, 0.74, -0.02), Vec3::new(0.3, 0.14, 0.06),
                   Vec3::new(0.0, 0.0, side * 32.0), hc);
            }
        }
        Hat::NurseCap => {
            bx(place, objs, Vec3::new(0.0, 0.54, 0.12), Vec3::new(0.56, 0.26, 0.4),
               Vec3::new(-12.0, 0.0, 0.0), WHITE);
            bx(place, objs, Vec3::new(0.0, 0.56, 0.34), Vec3::new(0.2, 0.07, 0.05),
               Vec3::new(-12.0, 0.0, 0.0), (214, 40, 60));
            bx(place, objs, Vec3::new(0.0, 0.56, 0.34), Vec3::new(0.07, 0.2, 0.05),
               Vec3::new(-12.0, 0.0, 0.0), (214, 40, 60));
        }
        Hat::SpaceHelmet => {
            // Cincin helm terbuka: atas + sisi, wajah tetap terlihat.
            bx(place, objs, Vec3::new(0.0, 0.56, -0.06), Vec3::new(1.0, 0.3, 1.0), Vec3::new(0.0, 0.0, 0.0), WHITE);
            for side in [-1.0f32, 1.0] {
                bx(place, objs, Vec3::new(side * 0.5, 0.0, -0.06), Vec3::new(0.16, 0.95, 0.95),
                   Vec3::new(0.0, 0.0, 0.0), WHITE);
            }
            bx(place, objs, Vec3::new(0.0, 0.02, -0.5), Vec3::new(1.0, 0.95, 0.14), Vec3::new(0.0, 0.0, 0.0), WHITE);
        }
        Hat::Flower => {
            for i in 0..5 {
                let a = i as f32 * 72.0f32.to_radians();
                bx(place, objs, Vec3::new(0.34 + a.cos() * 0.13, 0.42 + a.sin() * 0.13, 0.4),
                   Vec3::new(0.16, 0.16, 0.06), Vec3::new(0.0, 0.0, 45.0), (250, 150, 190));
            }
            bx(place, objs, Vec3::new(0.34, 0.42, 0.42), Vec3::new(0.14, 0.14, 0.06),
               Vec3::new(0.0, 0.0, 45.0), hc);
        }
    }
}

fn push_face<'a>(place: &mut Placer, objs: &mut Vec<Object3D<'a>>, m: &'a CastMeshes,
             p: &CharacterPreset, face: Face, hl: &dyn Fn(Vec3) -> Vec3,
             tilt: f32, t: f32, phase_off: f32) {
    let ink: Rgb = (34, 27, 30);
    let mouth_c: Rgb = (158, 84, 72);
    let blink = if ((t + phase_off) / 2.8).fract() > 0.955 { 0.12 } else { 1.0 };
    let eye = |place: &mut Placer, objs: &mut Vec<Object3D<'a>>, dx: f32, dy: f32,
                   w: f32, h: f32, rz: f32, col: Rgb| {
        place.place(objs, &m.quad, hl(Vec3::new(dx, dy, 0.415)), Vec3::new(tilt, 0.0, rz),
              Vec3::new(w, h, 1.0), col, 0.9);
    };
    let mouth = |place: &mut Placer, objs: &mut Vec<Object3D<'a>>, dy: f32,
                     w: f32, h: f32, rz: f32, col: Rgb| {
        place.place(objs, &m.quad, hl(Vec3::new(0.0, dy, 0.415)), Vec3::new(tilt, 0.0, rz),
              Vec3::new(w, h, 1.0), col, 0.85);
    };
    let eyes = |place: &mut Placer, objs: &mut Vec<Object3D<'a>>, w: f32, h: f32, rz: f32| {
        eye(place, objs, -0.18, 0.06, w, h * blink, rz, ink);
        eye(place, objs, 0.18, 0.06, w, h * blink, -rz, ink);
    };
    match face {
        Face::Smile | Face::Cute => { eyes(place, objs, 0.11, 0.2, 0.0); mouth(place, objs, -0.17, 0.26, 0.08, 0.0, mouth_c); }
        Face::Grin | Face::Laugh => {
            eyes(place, objs, 0.13, 0.16, 0.0);
            mouth(place, objs, -0.18, 0.36, 0.16, 0.0, WHITE);
            mouth(place, objs, -0.18, 0.38, 0.05, 0.0, ink);
        }
        Face::Smirk | Face::Evil => { eyes(place, objs, 0.11, 0.15, 14.0); mouth(place, objs, -0.18, 0.3, 0.07, -14.0, mouth_c); }
        Face::Chill | Face::Sleepy => { eyes(place, objs, 0.14, 0.07, 0.0); mouth(place, objs, -0.16, 0.24, 0.06, 0.0, mouth_c); }
        Face::Deadpan => { eyes(place, objs, 0.1, 0.2, 0.0); mouth(place, objs, -0.18, 0.3, 0.06, 0.0, ink); }
        Face::Happy => { eyes(place, objs, 0.16, 0.07, 18.0); mouth(place, objs, -0.17, 0.3, 0.1, 0.0, mouth_c); }
        Face::Wink => {
            eye(place, objs, -0.18, 0.06, 0.11, 0.2 * blink, 0.0, ink);
            eye(place, objs, 0.18, 0.06, 0.16, 0.06, 0.0, ink);
            mouth(place, objs, -0.17, 0.28, 0.08, -8.0, mouth_c);
        }
        Face::Cool => {
            for dx in [-0.18f32, 0.18] {
                eye(place, objs, dx, 0.08, 0.3, 0.18, 0.0, BLACK);
            }
            mouth(place, objs, -0.18, 0.24, 0.06, -8.0, mouth_c);
        }
        Face::Nervous | Face::Scared => {
            eyes(place, objs, 0.15, 0.24, 0.0);
            mouth(place, objs, -0.2, 0.16, 0.14, 0.0, ink);
            eye(place, objs, 0.36, 0.22, 0.09, 0.16, 0.0, (110, 190, 240));
        }
        Face::Sus => {
            eye(place, objs, -0.13, 0.06, 0.1, 0.16, 0.0, ink);
            eye(place, objs, 0.23, 0.06, 0.1, 0.16, 0.0, ink);
            mouth(place, objs, -0.18, 0.22, 0.06, 6.0, ink);
        }
        Face::Determined | Face::Angry => {
            eyes(place, objs, 0.11, 0.18, 20.0);
            mouth(place, objs, -0.19, 0.26, 0.07, 0.0, ink);
        }
        Face::Surprised => { eyes(place, objs, 0.13, 0.22, 0.0); mouth(place, objs, -0.2, 0.15, 0.18, 0.0, ink); }
        Face::HeartEyes => {
            for dx in [-0.18f32, 0.18] {
                eye(place, objs, dx, 0.07, 0.2, 0.2, 45.0, (240, 80, 120));
            }
            mouth(place, objs, -0.17, 0.28, 0.09, 0.0, mouth_c);
        }
        Face::StarEyes => {
            for dx in [-0.18f32, 0.18] {
                eye(place, objs, dx, 0.07, 0.2, 0.2, 45.0, GOLD);
                eye(place, objs, dx, 0.07, 0.2, 0.2, 0.0, GOLD);
            }
            mouth(place, objs, -0.17, 0.32, 0.12, 0.0, mouth_c);
        }
        Face::Sad => { eyes(place, objs, 0.11, 0.18, -16.0); mouth(place, objs, -0.2, 0.24, 0.06, 0.0, mouth_c); }
    }
    // Alis (kecuali mata tertutup/kacamata hitam).
    if !matches!(face, Face::Cool | Face::Chill | Face::Sleepy | Face::HeartEyes | Face::StarEyes) {
        let brow_rz = match face {
            Face::Determined | Face::Angry | Face::Evil => 22.0,
            Face::Sad | Face::Nervous | Face::Scared => -18.0,
            _ => 7.0,
        };
        for dx in [-0.18f32, 0.18] {
            place.place(objs, &m.quad, hl(Vec3::new(dx, 0.24, 0.418)), Vec3::new(tilt, 0.0, if dx < 0.0 { -brow_rz } else { brow_rz }),
                  Vec3::new(0.2, 0.05, 1.0), p.hair_color, 0.8);
        }
    }
    let f = p.features;
    if f & feat::GLASSES != 0 {
        for dx in [-0.18f32, 0.18] {
            place.place(objs, &m.quad, hl(Vec3::new(dx, 0.07, 0.43)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.3, 0.3, 1.0), (40, 40, 48), 0.55);
            place.place(objs, &m.quad, hl(Vec3::new(dx, 0.07, 0.435)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.22, 0.22, 1.0), p.skin, 0.35);
            place.place(objs, &m.quad, hl(Vec3::new(dx, 0.06, 0.445)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.1, 0.18 * blink, 1.0), ink, 0.9);
        }
        place.place(objs, &m.quad, hl(Vec3::new(0.0, 0.1, 0.43)), Vec3::new(tilt, 0.0, 0.0),
              Vec3::new(0.14, 0.05, 1.0), (40, 40, 48), 0.7);
    }
    if f & feat::SUNGLASSES != 0 {
        for dx in [-0.18f32, 0.18] {
            place.place(objs, &m.quad, hl(Vec3::new(dx, 0.08, 0.43)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.32, 0.2, 1.0), BLACK, 0.75);
        }
    }
    if f & feat::BEARD != 0 {
        place.place(objs, &m.box1, hl(Vec3::new(0.0, -0.34, 0.3)), Vec3::new(tilt, 0.0, 0.0),
              Vec3::new(0.72, 0.52, 0.22), p.hair_color, 0.0);
    }
    if f & feat::MUSTACHE != 0 {
        place.place(objs, &m.quad, hl(Vec3::new(0.0, -0.1, 0.425)), Vec3::new(tilt, 0.0, 0.0),
              Vec3::new(0.42, 0.1, 1.0), p.hair_color, 0.75);
    }
    if f & feat::BLUSH != 0 {
        for dx in [-0.3f32, 0.3] {
            place.place(objs, &m.quad, hl(Vec3::new(dx, -0.1, 0.418)), Vec3::new(tilt, 0.0, 0.0),
                  Vec3::new(0.16, 0.09, 1.0), (250, 150, 160), 0.65);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_unique_and_groups_covered() {
        let mut ids: Vec<&str> = PRESETS.iter().map(|x| x.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), PRESETS.len());
        assert!(PRESETS.len() >= 36);
        for g in ["daily", "jobs", "school", "city", "fantasy", "heroes", "cute"] {
            assert!(PRESETS.iter().any(|x| x.group == g), "grup {g}");
        }
    }

    #[test]
    fn colourway_changes_clothes_not_skin() {
        let a = preset("farmer").unwrap();
        let b = a.colourway(2);
        assert_eq!(a.skin, b.skin);
        assert_ne!(a.top, b.top);
        assert_eq!(a.colourway(1).top, a.top);
    }

    #[test]
    fn auto_deterministic_and_varied() {
        assert_eq!(auto(7).top, auto(7).top);
        let tops: std::collections::HashSet<Rgb> = (0..24).map(|i| auto(i).top).collect();
        assert!(tops.len() >= 6, "variasi auto kurang: {}", tops.len());
    }

    #[test]
    fn every_preset_builds_objects() {
        let m = CastMeshes::new();
        for p in PRESETS {
            let mut objs = Vec::new();
            push_character(&mut objs, &m, p, Vec3::new(0.0, 0.0, 0.0), 0.0, 0.5, 1.0, 0.0, None);
            assert!(objs.len() >= 12, "{} hanya {} objek", p.id, objs.len());
        }
        let mut objs = Vec::new();
        push_character(&mut objs, &m, &auto(3), Vec3::new(0.0, 0.0, 0.0), 90.0, 0.5, 0.0, 1.0, Some(Face::Laugh));
        assert!(objs.len() >= 12);
    }
}
