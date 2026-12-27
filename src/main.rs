#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{
    self, pos2, vec2, Color32, ColorImage, FontFamily, FontId, Pos2, Rect, RichText, Sense, Stroke,
    TextureHandle, TextureOptions,
};
use rustfft::{num_complex::Complex, FftPlanner};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const FFT_SIZE: usize = 2048;
const FFT_HOP: usize = 512;
const SPECTRUM_BANDS: usize = 32;

// тема
const BG0: Color32 = Color32::from_rgb(0x09, 0x08, 0x10);
const BG1: Color32 = Color32::from_rgb(0x10, 0x0E, 0x19);

const SURF: Color32 = Color32::from_rgb(0x18, 0x15, 0x24);
const SURF_H: Color32 = Color32::from_rgb(0x2A, 0x24, 0x38);

const LINE: Color32 = Color32::from_rgb(0x30, 0x29, 0x40);
const RAIL: Color32 = Color32::from_rgb(0x1C, 0x18, 0x2A);

const TEXT: Color32 = Color32::from_rgb(0xE8, 0xE4, 0xEF);
const MUTED: Color32 = Color32::from_rgb(0x96, 0x8E, 0xA8);

const VIOLET: Color32 = Color32::from_rgb(0xA7, 0x91, 0xE8);
const VIOLET_DEEP: Color32 = Color32::from_rgb(0x6E, 0x59, 0xA5);

const MAGENTA: Color32 = Color32::from_rgb(0xD9, 0x7B, 0xAD);
const MINT: Color32 = Color32::from_rgb(0x78, 0xC9, 0xB0);
const AMBER: Color32 = Color32::from_rgb(0xD9, 0xB0, 0x70);
const ROSE: Color32 = Color32::from_rgb(0xD9, 0x75, 0x7E);

// цвета для эквалайзера
const VIVID: [Color32; 8] = [
    Color32::from_rgb(0x8A, 0x5C, 0xFF),
    Color32::from_rgb(0xFF, 0x4F, 0xA0),
    Color32::from_rgb(0x23, 0xE6, 0xFF),
    Color32::from_rgb(0xB4, 0xFF, 0x39),
    Color32::from_rgb(0xFF, 0x3D, 0x2E),
    Color32::from_rgb(0xFF, 0xC2, 0x4B),
    Color32::from_rgb(0x7C, 0xFF, 0xD4),
    Color32::from_rgb(0x9F, 0xB8, 0xFF),
];

// структуры связанные с эквалайзером, ну и в принципе с обработкой частот
#[derive(Clone, Copy, Default)]
struct AudioLevels {
    level: f32,
    bass: f32,
    treble: f32,
    bands: [f32; SPECTRUM_BANDS],
    bass_hit: f32,
}

struct AudioCapture {
    levels: Arc<Mutex<AudioLevels>>,
    started: bool,
    running: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
}

impl Default for AudioCapture {
    fn default() -> Self {
        Self {
            levels: Arc::new(Mutex::new(AudioLevels::default())),
            started: false,
            running: Arc::new(AtomicBool::new(false)),
            error: Arc::new(Mutex::new(None)),
        }
    }
}

impl Drop for AudioCapture {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
    }
}

impl AudioCapture {
    fn start(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        let levels = Arc::clone(&self.levels);
        let running = Arc::clone(&self.running);
        let error = Arc::clone(&self.error);
        running.store(true, Ordering::Relaxed);

        #[cfg(target_os = "windows")]
        thread::spawn(move || {
            use wasapi::{DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat};

            let result = (|| -> Result<(), String> {
                let com_result = wasapi::initialize_mta();
                if com_result.is_err() {
                    return Err(format!("COM: {com_result}"));
                }
                let enumerator = DeviceEnumerator::new()
                    .map_err(|e| format!("Перечислитель аудиоустройств: {e}"))?;
                let device = enumerator
                    .get_default_device(&Direction::Render)
                    .map_err(|e| format!("Устройство вывода: {e}"))?;
                let mut client = device
                    .get_iaudioclient()
                    .map_err(|e| format!("AudioClient: {e}"))?;
                let format = WaveFormat::new(32, 32, &SampleType::Float, 48_000, 2, None);
                let mode = StreamMode::PollingShared {
                    autoconvert: true,
                    buffer_duration_hns: 300_000,
                };
                client
                    .initialize_client(&format, &Direction::Capture, &mode)
                    .map_err(|e| format!("Инициализация loopback: {e}"))?;
                let capture = client
                    .get_audiocaptureclient()
                    .map_err(|e| format!("AudioCaptureClient: {e}"))?;
                client
                    .start_stream()
                    .map_err(|e| format!("Запуск захвата: {e}"))?;

                let mut bytes = vec![0u8; 48_000 * 2 * 4];
                let mut samples = [0.0f32; FFT_SIZE];
                let mut write_pos = 0usize;
                let mut since_fft = 0usize;
                let mut planner = FftPlanner::<f32>::new();
                let fft = planner.plan_fft_forward(FFT_SIZE);
                let mut spectrum = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE];
                let mut smooth_bands = [0.0f32; SPECTRUM_BANDS];
                let mut smooth = AudioLevels::default();

                while running.load(Ordering::Relaxed) {
                    let frames = capture
                        .get_next_packet_size()
                        .map_err(|e| format!("Чтение пакета: {e}"))?
                        .unwrap_or(0) as usize;
                    if frames == 0 {
                        thread::sleep(Duration::from_millis(4));
                        continue;
                    }
                    let byte_count = frames.saturating_mul(8).min(bytes.len());
                    let (read_frames, _) = capture
                        .read_from_device(&mut bytes[..byte_count])
                        .map_err(|e| format!("Чтение аудио: {e}"))?;

                    for frame in bytes[..read_frames as usize * 8].chunks_exact(8) {
                        let left = f32::from_ne_bytes(frame[0..4].try_into().unwrap_or([0; 4]));
                        let right = f32::from_ne_bytes(frame[4..8].try_into().unwrap_or([0; 4]));
                        let mono = ((left + right) * 0.5).clamp(-1.0, 1.0);
                        samples[write_pos] = mono;
                        write_pos = (write_pos + 1) % FFT_SIZE;
                        since_fft += 1;

                        if since_fft >= FFT_HOP {
                            since_fft = 0;
                            for i in 0..FFT_SIZE {
                                let sample = samples[(write_pos + i) % FFT_SIZE];
                                let hann = 0.5
                                    - 0.5
                                        * (std::f32::consts::TAU * i as f32 / FFT_SIZE as f32)
                                            .cos();
                                spectrum[i] = Complex::new(sample * hann, 0.0);
                            }
                            fft.process(&mut spectrum);

                            let nyquist = 24_000.0f32;
                            let min_hz = 35.0f32;
                            let max_hz = 16_000.0f32;
                            for band in 0..SPECTRUM_BANDS {
                                let t0 = band as f32 / SPECTRUM_BANDS as f32;
                                let t1 = (band + 1) as f32 / SPECTRUM_BANDS as f32;
                                let hz0 = min_hz * (max_hz / min_hz).powf(t0);
                                let hz1 = min_hz * (max_hz / min_hz).powf(t1);
                                let first = ((hz0 / nyquist * (FFT_SIZE / 2) as f32).floor()
                                    as usize)
                                    .max(1);
                                let last = ((hz1 / nyquist * (FFT_SIZE / 2) as f32).ceil()
                                    as usize)
                                    .max(first + 1);
                                let mut peak = 0.0f32;
                                for bin in first..last.min(FFT_SIZE / 2) {
                                    let magnitude = spectrum[bin].norm() * (4.0 / FFT_SIZE as f32);
                                    peak = peak.max(magnitude);
                                }

                                let target = (peak / (peak + 0.045) * 0.52).clamp(0.0, 0.52);
                                let coefficient = if target > smooth_bands[band] {
                                    0.38
                                } else {
                                    0.12
                                };
                                smooth_bands[band] += (target - smooth_bands[band]) * coefficient;
                            }

                            let bass = smooth_bands[..8].iter().sum::<f32>() / 8.0;
                            let treble = smooth_bands[21..].iter().sum::<f32>() / 11.0;
                            let level = smooth_bands.iter().sum::<f32>() / SPECTRUM_BANDS as f32;

                            let bass_rise = (bass - smooth.bass).max(0.0);
                            let hit = ((bass_rise - 0.0015) * 110.0).clamp(0.0, 1.0);
                            smooth.bass_hit = (smooth.bass_hit * 0.86).max(hit);

                            smooth.level = level;
                            smooth.bass = bass;
                            smooth.treble = treble;
                            smooth.bands = smooth_bands;
                            if let Ok(mut shared) = levels.lock() {
                                *shared = smooth;
                            }
                        }
                    }
                }
                let _ = client.stop_stream();
                Ok(())
            })();
            if let Err(message) = result {
                if let Ok(mut slot) = error.lock() {
                    *slot = Some(message);
                }
                running.store(false, Ordering::Relaxed);
            }
        });
    }

    fn levels(&self) -> AudioLevels {
        self.levels.lock().map(|v| *v).unwrap_or_default()
    }

    fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|v| v.clone())
    }
}

// гсч
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / 16_777_216.0
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f32()
    }
}

// шум из которого выстраиваются узоры
struct Noise {
    p: [u8; 512],
}
impl Noise {
    fn new(rng: &mut Rng) -> Self {
        let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
        for i in (1..256).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut p = [0u8; 512];
        for i in 0..512 {
            p[i] = perm[i & 255];
        }
        Self { p }
    }
    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }
    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        a + t * (b - a)
    }
    fn grad(h: u8, x: f32, y: f32, z: f32) -> f32 {
        let h = h & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 {
            y
        } else if h == 12 || h == 14 {
            x
        } else {
            z
        };
        (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
    }
    fn at(&self, x: f32, y: f32, z: f32) -> f32 {
        let xf = x.floor();
        let yf = y.floor();
        let zf = z.floor();
        let xi = (xf as i32 & 255) as usize;
        let yi = (yf as i32 & 255) as usize;
        let zi = (zf as i32 & 255) as usize;
        let x = x - xf;
        let y = y - yf;
        let z = z - zf;
        let u = Self::fade(x);
        let v = Self::fade(y);
        let w = Self::fade(z);
        let p = &self.p;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;
        Self::lerp(
            Self::lerp(
                Self::lerp(
                    Self::grad(p[aa], x, y, z),
                    Self::grad(p[ba], x - 1.0, y, z),
                    u,
                ),
                Self::lerp(
                    Self::grad(p[ab], x, y - 1.0, z),
                    Self::grad(p[bb], x - 1.0, y - 1.0, z),
                    u,
                ),
                v,
            ),
            Self::lerp(
                Self::lerp(
                    Self::grad(p[aa + 1], x, y, z - 1.0),
                    Self::grad(p[ba + 1], x - 1.0, y, z - 1.0),
                    u,
                ),
                Self::lerp(
                    Self::grad(p[ab + 1], x, y - 1.0, z - 1.0),
                    Self::grad(p[bb + 1], x - 1.0, y - 1.0, z - 1.0),
                    u,
                ),
                v,
            ),
            w,
        )
    }
}

// темы для нитей
#[derive(Clone, Copy, PartialEq)]
enum Palette {
    Gothic,
    Neon,
    Ember,
    Moon,
    Custom,
}
impl Palette {
    fn name(self) -> &'static str {
        match self {
            Palette::Gothic => "Gothic",
            Palette::Neon => "Neon",
            Palette::Ember => "Ember",
            Palette::Moon => "Moon",
            Palette::Custom => "Своя",
        }
    }
    fn colors(self, ca: Color32, cb: Color32) -> (Color32, Color32) {
        match self {
            Palette::Gothic => (
                Color32::from_rgb(0x8A, 0x5C, 0xFF),
                Color32::from_rgb(0xFF, 0x4F, 0xA0),
            ),
            Palette::Neon => (
                Color32::from_rgb(0x23, 0xE6, 0xFF),
                Color32::from_rgb(0xB4, 0xFF, 0x39),
            ),
            Palette::Ember => (
                Color32::from_rgb(0xFF, 0x3D, 0x2E),
                Color32::from_rgb(0xFF, 0xC2, 0x4B),
            ),
            Palette::Moon => (
                Color32::from_rgb(0x9F, 0xB8, 0xFF),
                Color32::from_rgb(0xF2, 0xF6, 0xFF),
            ),
            Palette::Custom => (ca, cb),
        }
    }
}

// параметры нитей
#[derive(Clone)]
struct Params {
    count: usize,
    speed: f32,
    width: f32,
    glow: f32,
    memory: f32,
    curl: f32,
    drift: bool,
    sym: usize,
    palette: Palette,
    custom_a: Color32,
    custom_b: Color32,
    bg_tone: f32,
    audio_amount: f32,
    bass_amount: f32,
    bass_from_center: bool,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            count: 900,
            speed: 1.0,
            width: 1.4,
            glow: 0.55,
            memory: 0.965,
            curl: 2.4,
            drift: true,
            sym: 6,
            palette: Palette::Gothic,
            custom_a: Color32::from_rgb(0x7C, 0xFF, 0xD4),
            custom_b: Color32::from_rgb(0xFF, 0x7A, 0xD9),
            bg_tone: 0.35,
            audio_amount: 0.65,
            bass_amount: 3.0,
            bass_from_center: true,
        }
    }
}

fn bg_color(tone: f32) -> Color32 {
    let l = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * tone) as u8;
    Color32::from_rgb(l(6, 23), l(4, 16), l(9, 42))
}

#[derive(Clone, Copy)]
struct Thread {
    x: f32,
    y: f32,
    px: f32,
    py: f32,
    life: f32,
    tint: f32,
    boost: f32,
    jitter: f32,
    pulse_offset: f32,
}

fn spawn(rng: &mut Rng, w: f32, h: f32) -> Thread {
    let x = rng.range(0.0, w);
    let y = rng.range(0.0, h);
    Thread {
        x,
        y,
        px: x,
        py: y,
        life: rng.range(2.0, 7.0),
        tint: rng.f32(),
        boost: rng.range(0.75, 1.3),
        jitter: rng.range(0.7, 1.35),
        pulse_offset: 0.0,
    }
}

fn build_kernel(width: f32, glow: f32) -> Vec<(i32, i32, f32)> {
    let r = (width.ceil() as i32 + if glow > 0.05 { 2 } else { 0 }).min(4);
    let sigma = 0.55 + width * 0.33;
    let halo_sigma = r as f32 * 0.9 + 0.6;
    let mut k = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f32;
            let core = (-d2 / (2.0 * sigma * sigma)).exp();
            let halo = glow * 0.45 * (-d2 / (2.0 * halo_sigma * halo_sigma)).exp();
            let wt = core * 0.42 + halo;
            if wt > 0.012 {
                k.push((dx, dy, wt));
            }
        }
    }
    k
}

fn fold_table(sym: usize) -> Vec<(f32, f32)> {
    let n = sym.max(1);
    (0..n)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / n as f32;
            (a.cos(), a.sin())
        })
        .collect()
}

fn stamp(
    buf: &mut [Color32],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    col: (f32, f32, f32),
    kernel: &[(i32, i32, f32)],
) {
    let xi = x.round() as i32;
    let yi = y.round() as i32;
    let (wi, hi) = (w as i32, h as i32);
    for &(dx, dy, wt) in kernel {
        let px = xi + dx;
        let py = yi + dy;
        if px < 0 || py < 0 || px >= wi || py >= hi {
            continue;
        }
        let c = &mut buf[py as usize * w + px as usize];
        let r = (col.0 * wt).min(255.0) as u8;
        let g = (col.1 * wt).min(255.0) as u8;
        let b = (col.2 * wt).min(255.0) as u8;
        *c = Color32::from_rgb(
            c.r().saturating_add(r),
            c.g().saturating_add(g),
            c.b().saturating_add(b),
        );
    }
}

fn segment(
    buf: &mut [Color32],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    col: (f32, f32, f32),
    kernel: &[(i32, i32, f32)],
    folds: &[(f32, f32)],
    cx: f32,
    cy: f32,
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = ((dist / 1.4).ceil() as usize).max(1);
    for i in 0..=steps {
        let f = i as f32 / steps as f32;
        let x = x0 + dx * f;
        let y = y0 + dy * f;
        for &(cs, sn) in folds {
            let rx = cx + (x - cx) * cs - (y - cy) * sn;
            let ry = cy + (x - cx) * sn + (y - cy) * cs;
            stamp(buf, w, h, rx, ry, col, kernel);
        }
    }
}

fn fade(img: &mut ColorImage, k: u16, bg: Color32) {
    if k == 0 {
        for c in &mut img.pixels {
            *c = bg;
        }
        return;
    }
    if k >= 256 {
        return;
    }
    let (br, bgc, bb) = (bg.r(), bg.g(), bg.b());
    for c in &mut img.pixels {
        let r = br + (((c.r().saturating_sub(br)) as u16 * k) >> 8) as u8;
        let g = bgc + (((c.g().saturating_sub(bgc)) as u16 * k) >> 8) as u8;
        let b = bb + (((c.b().saturating_sub(bb)) as u16 * k) >> 8) as u8;
        *c = Color32::from_rgb(r, g, b);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_sim(
    dt: f32,
    p: &Params,
    noise: &Noise,
    time: f32,
    threads: &mut [Thread],
    img: &mut ColorImage,
    ptr: Option<Pos2>,
    kernel: &[(i32, i32, f32)],
    folds: &[(f32, f32)],
    col_a: Color32,
    col_b: Color32,
    rng: &mut Rng,
    audio: AudioLevels,
    intro_targets: Option<&[Pos2]>,
    intro_strength: f32,
) {
    let w = img.size[0];
    let h = img.size[1];
    let (wf, hf) = (w as f32, h as f32);
    let (cx, cy) = (wf * 0.5, hf * 0.5);
    let s = p.curl * 0.0016;
    let intro = intro_strength.clamp(0.0, 1.0);
    let audio_scale = 1.0 - intro * 0.82;

    let bass_energy = (audio.bass * 3.0).clamp(0.0, 1.0);
    let audio_drive = bass_energy * p.audio_amount * audio_scale;
    let bass_pulse =
        (audio.bass_hit.powf(0.70) * p.bass_amount * audio_scale * 18.0).clamp(0.0, 80.0);

    let audio_detail = audio.treble * p.audio_amount * audio_scale;
    let audio_mid = average(&audio.bands[8..21]) * p.audio_amount * audio_scale;
    let mid_motion = (audio_mid * 6.0).clamp(0.0, 1.0);
    let high_motion = (audio_detail * 8.0).clamp(0.0, 1.0);
    let motion_factor = (0.18 + mid_motion * 0.65 + high_motion * 0.40).clamp(0.18, 1.23);

    let base = 90.0 * p.speed;
    let buf = &mut img.pixels;
    let identity_fold = [(1.0f32, 0.0f32)];
    let active_folds = if intro > 0.05 {
        &identity_fold[..]
    } else {
        folds
    };

    for (index, t) in threads.iter_mut().enumerate() {
        let nx = t.x * s;
        let ny = t.y * s;
        let mut vx = noise.at(nx + 19.2, ny - 7.7, time + 13.0) + 0.22;
        let mut vy = noise.at(nx - 31.4, ny + 23.1, time + 29.0) + 0.12;
        let magnitude = (vx * vx + vy * vy).sqrt().max(1e-4);
        vx /= magnitude;
        vy /= magnitude;

        if let Some(q) = ptr {
            let dx = q.x - t.x;
            let dy = q.y - t.y;
            let d = (dx * dx + dy * dy).sqrt();
            if d > 2.0 && d < 170.0 {
                let f = (1.0 - d / 170.0) * 0.85 * (1.0 - intro * 0.75);
                vx = vx * (1.0 - f) + dx / d * f * 1.7;
                vy = vy * (1.0 - f) + dy / d * f * 1.7;
            }
        }

        let band_index = ((t.tint * SPECTRUM_BANDS as f32) as usize).min(SPECTRUM_BANDS - 1);
        let band = audio.bands[band_index] * p.audio_amount * audio_scale;
        let phase = time * (1.8 + band_index as f32 * 0.13) + t.tint * std::f32::consts::TAU;
        let dance = (band * 0.65).clamp(0.0, 0.22);
        let wave = phase.sin() * band * 0.85;
        let rotated_x = vx * phase.cos() - vy * phase.sin();
        let rotated_y = vx * phase.sin() + vy * phase.cos();
        vx = vx * (1.0 - dance * 0.28) + rotated_x * dance * 0.28;
        vy = vy * (1.0 - dance * 0.28) + rotated_y * dance * 0.28;

        let drift_scale = 1.0 - intro * 0.84;
        let sp = base * t.jitter * dt * drift_scale * motion_factor;
        let audio_bend = (band * 6.5 + audio_mid * 4.0).clamp(0.0, 24.0);
        t.px = t.x;
        t.py = t.y;

        let frame_scale = (dt * 60.0).clamp(0.1, 3.0);
        let vibration_phase = phase * 8.0 + t.tint * 20.0;
        let vibration_size = audio_detail * 2.2 * frame_scale;
        let vibration_x = vibration_phase.sin() * vibration_size;
        let vibration_y = (vibration_phase + std::f32::consts::FRAC_PI_2).sin() * vibration_size;

        let (pulse_dir_x, pulse_dir_y) = if p.bass_from_center {
            let dx = t.x - cx;
            let dy = t.y - cy;
            let radius = dx.hypot(dy).max(1.0);
            (dx / radius, dy / radius)
        } else {
            (-vy, vx)
        };

        let thread_gain = if p.bass_from_center {
            1.0
        } else {
            0.55 + t.tint * 0.90
        };
        let pulse_target = (bass_pulse * thread_gain).clamp(0.0, 96.0);
        let attack = 1.0 - (-30.0 * dt).exp();
        let release = 1.0 - (-9.0 * dt).exp();
        let follow = if pulse_target > t.pulse_offset {
            attack
        } else {
            release
        };
        let pulse_delta = ((pulse_target - t.pulse_offset) * follow).clamp(-22.0, 22.0);
        t.pulse_offset = (t.pulse_offset + pulse_delta).clamp(0.0, 96.0);

        let wave_offset = (wave * 4.0 + phase.sin() * audio_bend) * frame_scale;
        let mut next_x = t.x + vx * sp - vy * wave_offset + vibration_x + pulse_dir_x * pulse_delta;
        let mut next_y = t.y + vy * sp + vx * wave_offset + vibration_y + pulse_dir_y * pulse_delta;

        if let Some(targets) = intro_targets {
            if !targets.is_empty() && intro > 0.001 {
                let target = targets[index % targets.len()];
                let dx = target.x - next_x;
                let dy = target.y - next_y;
                let distance = (dx * dx + dy * dy).sqrt();
                let max_step = 1500.0 * dt * intro;
                let pull = (max_step / distance.max(1.0)).min(1.0);
                next_x += dx * pull;
                next_y += dy * pull;
            }
        }

        t.x = next_x;
        t.y = next_y;

        if intro > 0.08 {
            t.life = t.life.max(1.0);
        } else {
            t.life -= dt;
        }

        if t.life <= 0.0 || t.x < -8.0 || t.y < -8.0 || t.x > wf + 8.0 || t.y > hf + 8.0 {
            *t = spawn(rng, wf, hf);
            continue;
        }

        let cr = col_a.r() as f32 + (col_b.r() as f32 - col_a.r() as f32) * t.tint;
        let cg = col_a.g() as f32 + (col_b.g() as f32 - col_a.g() as f32) * t.tint;
        let cbv = col_a.b() as f32 + (col_b.b() as f32 - col_a.b() as f32) * t.tint;
        let glow =
            t.boost * (1.0 + band * 1.0 + audio_drive * 0.12 + audio_detail * 0.10 + intro * 0.22);
        let col = (cr * glow, cg * glow, cbv * glow);
        segment(
            buf,
            w,
            h,
            t.px,
            t.py,
            t.x,
            t.y,
            col,
            kernel,
            active_folds,
            cx,
            cy,
        );
    }
}

#[derive(Clone, Default)]
struct TrackInfo {
    title: String,
    artist: String,
    error: Option<String>,
}

struct MediaInfoCapture {
    info: Arc<Mutex<TrackInfo>>,
    started: bool,
}

impl Default for MediaInfoCapture {
    fn default() -> Self {
        Self {
            info: Arc::new(Mutex::new(TrackInfo::default())),
            started: false,
        }
    }
}

impl MediaInfoCapture {
    fn start(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        let shared = Arc::clone(&self.info);

        #[cfg(target_os = "windows")]
        thread::spawn(move || {
            use windows::Media::Control::GlobalSystemMediaTransportControlsSessionManager;

            let result = (|| -> Result<(), String> {
                let com_result = wasapi::initialize_mta();
                if com_result.is_err() {
                    return Err(format!("COM для метаданных: {com_result}"));
                }

                let manager = pollster::block_on(async {
                    GlobalSystemMediaTransportControlsSessionManager::RequestAsync()
                        .map_err(|e| e.to_string())?
                        .await
                        .map_err(|e| e.to_string())
                })?;

                loop {
                    let current = pollster::block_on(async {
                        let session = manager.GetCurrentSession().map_err(|e| e.to_string())?;
                        let properties = session
                            .TryGetMediaPropertiesAsync()
                            .map_err(|e| e.to_string())?
                            .await
                            .map_err(|e| e.to_string())?;
                        let title = properties.Title().map_err(|e| e.to_string())?.to_string();
                        let artist = properties.Artist().map_err(|e| e.to_string())?.to_string();
                        Ok::<(String, String), String>((title, artist))
                    });

                    if let Ok(mut info) = shared.lock() {
                        match current {
                            Ok((title, artist)) => {
                                info.title = title;
                                info.artist = artist;
                                info.error = None;
                            }
                            Err(_) => {
                                info.title.clear();
                                info.artist.clear();
                                info.error = None;
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(900));
                }
            })();

            if let Err(message) = result {
                if let Ok(mut info) = shared.lock() {
                    info.error = Some(message);
                }
            }
        });
    }

    fn info(&self) -> TrackInfo {
        self.info
            .lock()
            .map(|info| info.clone())
            .unwrap_or_default()
    }
}

const INTRO_GATHER: f32 = 0.90;
const INTRO_HOLD: f32 = 1.15;
const INTRO_RELEASE: f32 = 0.80;

struct TrackIntro {
    title: String,
    targets: Vec<Pos2>,
    elapsed: f32,
}

impl TrackIntro {
    fn strength(&self) -> f32 {
        let gather_end = INTRO_GATHER;
        let hold_end = INTRO_GATHER + INTRO_HOLD;
        let release_end = hold_end + INTRO_RELEASE;

        if self.elapsed < gather_end {
            let t = (self.elapsed / INTRO_GATHER).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else if self.elapsed < hold_end {
            1.0
        } else if self.elapsed < release_end {
            let t = ((self.elapsed - hold_end) / INTRO_RELEASE).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            1.0 - smooth
        } else {
            0.0
        }
    }

    fn finished(&self) -> bool {
        self.elapsed >= INTRO_GATHER + INTRO_HOLD + INTRO_RELEASE
    }
}

fn load_intro_font() -> Option<fontdue::Font> {
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    let paths = [
        format!("{windir}\\Fonts\\segoeui.ttf"),
        format!("{windir}\\Fonts\\arial.ttf"),
        format!("{windir}\\Fonts\\tahoma.ttf"),
        format!("{windir}\\Fonts\\calibri.ttf"),
    ];

    for path in paths {
        if let Ok(bytes) = std::fs::read(path) {
            if let Ok(font) = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default()) {
                return Some(font);
            }
        }
    }
    None
}

fn measure_text_line(font: &fontdue::Font, line: &str, size: f32) -> f32 {
    line.chars()
        .map(|ch| font.metrics(ch, size).advance_width)
        .sum()
}

fn wrap_track_title(font: &fontdue::Font, title: &str, size: f32, max_width: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();

    for ch in title.chars() {
        if ch == '\n' || ch == '\r' {
            if !line.trim().is_empty() {
                lines.push(line.trim().to_owned());
            }
            line.clear();
            continue;
        }
        if ch.is_whitespace() && line.is_empty() {
            continue;
        }

        let candidate_width =
            measure_text_line(font, &line, size) + font.metrics(ch, size).advance_width;
        if !line.is_empty() && candidate_width > max_width {
            lines.push(line.trim_end().to_owned());
            line.clear();
            if ch.is_whitespace() {
                continue;
            }
        }
        line.push(ch);
    }

    if !line.trim().is_empty() {
        lines.push(line.trim().to_owned());
    }
    lines
}

// построение названия трека у нитей
fn build_track_targets(
    font: &fontdue::Font,
    title: &str,
    width: usize,
    height: usize,
    count: usize,
) -> Vec<Pos2> {
    if title.trim().is_empty() || width < 32 || height < 32 || count == 0 {
        return Vec::new();
    }

    let max_width = width as f32 * 0.88;
    let max_height = height as f32 * 0.58;
    let mut layout: Option<(f32, f32, Vec<String>)> = None;
    for px in (28..=112).rev().step_by(4) {
        let size = px as f32;
        let lines = wrap_track_title(font, title, size, max_width);
        if lines.is_empty() || lines.len() > 3 {
            continue;
        }
        let line_height = size * 1.18;
        let text_height = line_height * lines.len() as f32;
        if text_height <= max_height {
            layout = Some((size, line_height, lines));
            break;
        }
    }

    let (font_size, line_height, lines) = match layout {
        Some(value) => value,
        None => {
            let size = 24.0;
            let lines = wrap_track_title(font, title, size, max_width);
            if lines.is_empty() || lines.len() > 4 {
                return Vec::new();
            }
            (size, size * 1.18, lines)
        }
    };

    let text_height = line_height * lines.len() as f32;
    let top = (height as f32 - text_height) * 0.5;
    let mut mask = vec![0u8; width * height];

    for (line_index, line) in lines.iter().enumerate() {
        let line_width = measure_text_line(font, line, font_size);
        let mut pen_x = (width as f32 - line_width) * 0.5;
        let baseline = top + line_index as f32 * line_height + font_size * 0.84;

        for ch in line.chars() {
            let (metrics, bitmap) = font.rasterize(ch, font_size);
            let glyph_x = (pen_x + metrics.xmin as f32).round() as i32;
            let glyph_y = (baseline - metrics.ymin as f32 - metrics.height as f32).round() as i32;

            for gy in 0..metrics.height {
                for gx in 0..metrics.width {
                    let x = glyph_x + gx as i32;
                    let y = glyph_y + gy as i32;
                    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
                        continue;
                    }
                    let alpha = bitmap[gy * metrics.width + gx];
                    let index = y as usize * width + x as usize;
                    mask[index] = mask[index].max(alpha);
                }
            }
            pen_x += metrics.advance_width;
        }
    }

    let mut candidates = Vec::new();
    if width > 2 && height > 2 {
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let index = y * width + x;
                if mask[index] < 90 {
                    continue;
                }
                let edge = mask[index - 1] < 90
                    || mask[index + 1] < 90
                    || mask[index - width] < 90
                    || mask[index + width] < 90;
                if edge {
                    candidates.push(pos2(x as f32, y as f32));
                }
            }
        }
    }

    if candidates.len() < count / 2 {
        for y in (1..height.saturating_sub(1)).step_by(3) {
            for x in (1..width.saturating_sub(1)).step_by(3) {
                if mask[y * width + x] >= 120 {
                    candidates.push(pos2(x as f32, y as f32));
                }
            }
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    if candidates.len() >= count {
        (0..count)
            .map(|i| {
                let index =
                    ((i as f64 + 0.5) * candidates.len() as f64 / count as f64).floor() as usize;
                candidates[index.min(candidates.len() - 1)]
            })
            .collect()
    } else {
        (0..count)
            .map(|i| candidates[i % candidates.len()])
            .collect()
    }
}

fn average(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f32>() / values.len() as f32
}

struct Toast {
    text: String,
    color: Color32,
    until: Instant,
}

struct PryadApp {
    params: Params,
    seed: u64,
    rng: Rng,
    noise: Noise,
    time: f32,
    threads: Vec<Thread>,
    burst_idx: usize,
    img: ColorImage,
    tex: Option<TextureHandle>,
    paused: bool,
    fps: f32,
    toast: Option<Toast>,
    audio: AudioCapture,
    audio_enabled: bool,
    media_info: MediaInfoCapture,
    intro_font: Option<fontdue::Font>,
    track_intro: Option<TrackIntro>,
    pending_track_title: Option<String>,
    active_track_key: Option<String>,
    candidate_track_key: Option<String>,
    candidate_track_since: Option<Instant>,
    show_panel: bool,
    icons: Icons,
    show_title: bool,
}

impl PryadApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_theme(&cc.egui_ctx);
        apply_fonts(&cc.egui_ctx);
        let icons = load_icons(&cc.egui_ctx);
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678);
        let params = Params::default();
        let img = ColorImage::new([8, 8], bg_color(params.bg_tone));
        Self {
            params,
            seed,
            rng: Rng::new(seed ^ 0xA076_1D64_78BD_642F),
            noise: Noise::new(&mut Rng::new(seed)),
            time: 0.0,
            threads: Vec::new(),
            burst_idx: 0,
            img,
            tex: None,
            paused: false,
            fps: 60.0,
            toast: None,
            audio: AudioCapture::default(),
            audio_enabled: false,
            media_info: MediaInfoCapture::default(),
            intro_font: load_intro_font(),
            track_intro: None,
            pending_track_title: None,
            active_track_key: None,
            candidate_track_key: None,
            candidate_track_since: None,
            show_panel: true,
            icons,
            show_title: true,
        }
    }

    fn detect_track_change(&mut self) {
        if !self.audio_enabled {
            return;
        }

        let track = self.media_info.info();
        let title = track.title.trim();
        if title.is_empty() {
            self.candidate_track_key = None;
            self.candidate_track_since = None;
            return;
        }

        let key = title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if self.active_track_key.as_deref() == Some(key.as_str()) {
            self.candidate_track_key = None;
            self.candidate_track_since = None;
            return;
        }

        if self.candidate_track_key.as_deref() != Some(key.as_str()) {
            self.candidate_track_key = Some(key.clone());
            self.candidate_track_since = Some(Instant::now());
            return;
        }

        let stable_for = self
            .candidate_track_since
            .map(|at| at.elapsed())
            .unwrap_or_default();
        if stable_for >= Duration::from_millis(350) {
            self.active_track_key = Some(key);
            self.pending_track_title = Some(title.to_owned());
            self.candidate_track_key = None;
            self.candidate_track_since = None;
        }
    }

    fn toast(&mut self, text: impl Into<String>, color: Color32) {
        self.toast = Some(Toast {
            text: text.into(),
            color,
            until: Instant::now() + Duration::from_secs(6),
        });
    }

    fn clear_canvas(&mut self) {
        let bg = bg_color(self.params.bg_tone);
        for c in &mut self.img.pixels {
            *c = bg;
        }
        self.toast("Холст очищен", MINT);
    }

    fn reset(&mut self) {
        self.params = Params::default();
        let bg = bg_color(self.params.bg_tone);
        for c in &mut self.img.pixels {
            *c = bg;
        }
        self.threads.clear();
        self.toast("Настройки сброшены", VIOLET);
    }

    fn randomize(&mut self) {
        self.seed = self.rng.next_u64();
        self.noise = Noise::new(&mut Rng::new(self.seed));
        self.time = 0.0;
        self.params.curl = self.rng.range(1.0, 5.5);
        self.params.speed = self.rng.range(0.6, 2.0);
        self.params.width = self.rng.range(0.9, 2.2);
        self.params.glow = self.rng.range(0.3, 0.85);
        self.params.memory = self.rng.range(0.93, 0.985);
        let syms = [1usize, 2, 3, 4, 6, 8];
        self.params.sym = syms[(self.rng.next_u64() % 6) as usize];
        let pals = [
            Palette::Gothic,
            Palette::Neon,
            Palette::Ember,
            Palette::Moon,
            Palette::Custom,
        ];
        self.params.palette = pals[(self.rng.next_u64() % 5) as usize];
        if self.params.palette == Palette::Custom {
            let i = (self.rng.next_u64() % 8) as usize;
            let j = (i + 3 + (self.rng.next_u64() % 3) as usize) % 8;
            self.params.custom_a = VIVID[i];
            self.params.custom_b = VIVID[j];
        }
        let bg = bg_color(self.params.bg_tone);
        for c in &mut self.img.pixels {
            *c = bg;
        }
        self.threads.clear();
        self.toast("Новый узор", VIOLET);
    }

    fn save_png(&mut self) {
        let w = self.img.size[0] as u32;
        let h = self.img.size[1] as u32;
        let mut bytes = Vec::with_capacity((w * h * 4) as usize);
        for c in &self.img.pixels {
            bytes.extend_from_slice(&[c.r(), c.g(), c.b(), 255]);
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let name = format!("niti-{:08x}-{ts}.png", (self.seed & 0xFFFF_FFFF) as u32);
        match image::save_buffer_with_format(
            &name,
            &bytes,
            w,
            h,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        ) {
            Ok(()) => {
                let full = std::env::current_dir()
                    .map(|d| d.join(&name).to_string_lossy().into_owned())
                    .unwrap_or(name);
                self.toast(format!("Сохранено: {full}"), MINT);
            }
            Err(e) => self.toast(format!("PNG не сохранён: {e}"), ROSE),
        }
    }

    fn ensure_buffer(&mut self, rect: Rect) {
        let rw = rect.width().max(16.0);
        let rh = rect.height().max(16.0);
        let scale = (1_600_000.0 / (rw * rh)).sqrt().min(1.0);
        let bw = ((rw * scale) as usize).max(8);
        let bh = ((rh * scale) as usize).max(8);
        if self.img.size != [bw, bh] {
            self.img = ColorImage::new([bw, bh], bg_color(self.params.bg_tone));
            self.threads.clear();
            self.track_intro = None;
        }
        let (w, h) = (bw as f32, bh as f32);
        while self.threads.len() < self.params.count {
            let t = spawn(&mut self.rng, w, h);
            self.threads.push(t);
        }
        self.threads.truncate(self.params.count);
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top")
            .frame(
                egui::Frame::new()
                    .fill(BG1)
                    .inner_margin(egui::Margin::symmetric(14, 9)),
            )
            .show(ctx, |ui| {
                let drag_response = ui.interact(
                    ui.max_rect(),
                    egui::Id::new("pryad_window_drag"),
                    Sense::click_and_drag(),
                );

                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Niti").size(24.0).color(MUTED).strong());
                    ui.add_space(10.0);

                    let pause_icon = if self.paused {
                        &self.icons.play
                    } else {
                        &self.icons.pause
                    };

                    if icon_button(
                        ui,
                        pause_icon,
                        if self.paused {
                            "Продолжить"
                        } else {
                            "Пауза"
                        },
                        self.paused,
                    ) {
                        self.paused = !self.paused;
                    }

                    if icon_button(ui, &self.icons.music, "Музыка", self.audio_enabled) {
                        self.audio_enabled = !self.audio_enabled;

                        if self.audio_enabled {
                            self.audio.start();
                            self.media_info.start();
                        }
                    }

                    if icon_button(ui, &self.icons.panel, "Панель", self.show_panel) {
                        self.show_panel = !self.show_panel;
                    }

                    let track = self.media_info.info();

                    if !track.title.is_empty() {
                        ui.separator();

                        let label = if track.artist.is_empty() {
                            track.title
                        } else {
                            format!("{} — {}", track.artist, track.title)
                        };

                        ui.label(RichText::new(format!("{label}")).size(11.5).color(MINT));
                    }

                    if icon_button(ui, &self.icons.clear, "Очистить", false) {
                        self.clear_canvas();
                    }

                    if icon_button(ui, &self.icons.random, "Случайно", false) {
                        self.randomize();
                    }

                    if icon_button(ui, &self.icons.save, "Сохранить PNG", true) {
                        self.save_png();
                    }

                    ui.separator();

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let button_size = vec2(42.0, 36.0);
                        let icon_size = vec2(20.0, 20.0);

                        let close = ui.allocate_response(button_size, Sense::click());

                        if close.hovered() {
                            ui.painter().rect_filled(close.rect, 6.0, ROSE);
                        }

                        ui.put(
                            Rect::from_center_size(close.rect.center(), icon_size),
                            egui::Image::new(&self.icons.close),
                        );

                        if close.clicked() {
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }

                        let maximized = ui.ctx().input(|i| i.viewport().maximized.unwrap_or(false));

                        let maximize = ui.allocate_response(button_size, Sense::click());

                        if maximize.hovered() {
                            ui.painter().rect_filled(maximize.rect, 6.0, SURF_H);
                        }

                        ui.put(
                            Rect::from_center_size(maximize.rect.center(), icon_size),
                            egui::Image::new(&self.icons.maximize),
                        );

                        if maximize.clicked() {
                            ui.ctx()
                                .send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                        }

                        let minimize = ui.allocate_response(button_size, Sense::click());

                        if minimize.hovered() {
                            ui.painter().rect_filled(minimize.rect, 6.0, SURF_H);
                        }

                        ui.put(
                            Rect::from_center_size(minimize.rect.center(), icon_size),
                            egui::Image::new(&self.icons.minimize),
                        );

                        if minimize.clicked() {
                            ui.ctx()
                                .send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }
                    });
                });

                if drag_response.drag_started_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }

                if drag_response.double_clicked() {
                    let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));

                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!maximized));
                }
            });
    }

    fn bottom_bar(&mut self, ctx: &egui::Context) {
        if self
            .toast
            .as_ref()
            .map_or(false, |t| Instant::now() >= t.until)
        {
            self.toast = None;
        }
        egui::TopBottomPanel::bottom("bottom")
            .frame(
                egui::Frame::new()
                    .fill(BG1)
                    .inner_margin(egui::Margin::symmetric(14, 7)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let mono = FontId::new(11.5, FontFamily::Monospace);
                    ui.label(
                        RichText::new(format!("seed {:08x}", (self.seed & 0xFFFF_FFFF) as u32))
                            .font(mono.clone())
                            .color(MUTED),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("{}×{}", self.img.size[0], self.img.size[1]))
                            .font(mono.clone())
                            .color(MUTED),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!("{:.0} fps", self.fps))
                            .font(mono)
                            .color(MUTED),
                    );
                    ui.separator();
                    if self.paused {
                        ui.label(RichText::new("пауза").size(11.5).color(AMBER).strong());
                        ui.separator();
                    }
                    if let Some(t) = &self.toast {
                        ui.add(
                            egui::Label::new(RichText::new(&t.text).size(11.5).color(t.color))
                                .wrap(),
                        );
                    }
                });
            });
    }

    fn side_panel(&mut self, ctx: &egui::Context) {
        if !self.show_panel {
            return;
        }

        egui::SidePanel::right("loom")
            .resizable(false)
            .default_width(276.0)
            .frame(
                egui::Frame::new()
                    .fill(BG1)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Поле").size(16.0).strong().color(TEXT));

                        group(ui, "Нить");
                        ui.add(egui::Slider::new(&mut self.params.count, 100..=3000).text("Нити"));
                        ui.add(
                            egui::Slider::new(&mut self.params.speed, 0.2..=3.0)
                                .text("Скорость")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.params.width, 0.8..=3.0)
                                .text("Толщина")
                                .max_decimals(1),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.params.glow, 0.0..=1.0)
                                .text("Свечение")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.params.memory, 0.0..=0.995)
                                .text("Память")
                                .max_decimals(3),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.params.audio_amount, 0.0..=2.5)
                                .text("Реакция на музыку")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.params.bass_amount, 0.0..=8.0)
                                .text("Бас")
                                .max_decimals(1),
                        );
                        ui.checkbox(&mut self.params.bass_from_center, "Бас от центра")
                            .on_hover_text(
                                "Включено: общее расширение от центра. Выключено: каждая нить пульсирует в своём направлении.",
                            );
                        if self.audio_enabled {
                            let a = self.audio.levels();
                            let (spectrum_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 160.0), Sense::hover());
                            let painter = ui.painter_at(spectrum_rect);
                            let gap = 2.0;
                            let bar_width = ((spectrum_rect.width() - gap * (SPECTRUM_BANDS - 1) as f32) / SPECTRUM_BANDS as f32).max(1.0);
                            for (i, value) in a.bands.iter().enumerate() {
                                let height = (value * (spectrum_rect.height() - 4.0) * 1.5)
                                    .min(spectrum_rect.height() - 4.0);
                                let x = spectrum_rect.left() + i as f32 * (bar_width + gap);
                                let bar = Rect::from_min_size(pos2(x, spectrum_rect.bottom() - height), vec2(bar_width, height));
                                let color = if i < 7 { MAGENTA } else if i < 21 { VIOLET } else { MINT };
                                painter.rect_filled(bar, 1.5, color);
                            }
                            if let Some(err) = self.audio.error() {
                                ui.label(RichText::new(err).size(10.5).color(ROSE));
                            }
                        }

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        group(ui, "Поле");
                        ui.add(
                            egui::Slider::new(&mut self.params.curl, 0.5..=8.0)
                                .text("Завиток")
                                .max_decimals(1),
                        );
                        ui.checkbox(&mut self.params.drift, "Дрейф поля");
                        ui.add_space(4.0);
                        ui.label(RichText::new("Симметрия").size(12.5).color(MUTED));
                        ui.horizontal(|ui| {
                            for k in [1usize, 2, 3, 4, 6, 8] {
                                if ui
                                    .selectable_label(self.params.sym == k, k.to_string())
                                    .clicked()
                                {
                                    self.params.sym = k;
                                }
                            }
                        });

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        group(ui, "Краска");
                        ui.label(RichText::new("Палитра").size(12.5).color(MUTED));
                        egui::ComboBox::from_id_salt("palette")
                            .width(180.0)
                            .selected_text(self.params.palette.name())
                            .show_ui(ui, |ui| {
                                for pal in [
                                    Palette::Gothic,
                                    Palette::Neon,
                                    Palette::Ember,
                                    Palette::Moon,
                                    Palette::Custom,
                                ] {
                                    ui.selectable_value(&mut self.params.palette, pal, pal.name());
                                }
                            });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Нить А").size(12.5).color(MUTED));
                            if egui::widgets::color_picker::color_edit_button_srgba(
                                ui,
                                &mut self.params.custom_a,
                                egui::widgets::color_picker::Alpha::Opaque,
                            )
                            .changed()
                            {
                                self.params.palette = Palette::Custom;
                            }
                            ui.add_space(8.0);
                            ui.label(RichText::new("Нить Б").size(12.5).color(MUTED));
                            if egui::widgets::color_picker::color_edit_button_srgba(
                                ui,
                                &mut self.params.custom_b,
                                egui::widgets::color_picker::Alpha::Opaque,
                            )
                            .changed()
                            {
                                self.params.palette = Palette::Custom;
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.params.bg_tone, 0.0..=1.0)
                                .text("Тон фона")
                                .max_decimals(2),
                        );

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(6.0);
                        if ui
                            .add_sized(
                                [ui.available_width(), 30.0],
                                egui::Button::new("Сбросить настройки"),
                            )
                            .clicked()
                        {
                            self.reset();
                        }
                        
                        ui.add_space(8.0);
                        ui.checkbox(&mut self.show_title, "Название песни")
                            .on_hover_text(
                            "Показывать ли название песни из нитей?",
                        );
                        
                    });
            });
    }
}

fn group(ui: &mut egui::Ui, name: &str) {
    ui.add_space(2.0);
    ui.label(RichText::new(name).size(11.0).color(MUTED).strong());
    ui.add_space(2.0);
}

impl eframe::App for PryadApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);
        self.fps = self.fps * 0.92 + (1.0 / dt) * 0.08;
        let audio_levels = if self.audio_enabled {
            self.audio.levels()
        } else {
            AudioLevels::default()
        };

        if !ctx.wants_keyboard_input() {
            let (space, r, c, s) = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::R),
                    i.key_pressed(egui::Key::C),
                    i.key_pressed(egui::Key::S),
                )
            });
            if space {
                self.paused = !self.paused;
            }
            if r {
                self.randomize();
            }
            if c {
                self.clear_canvas();
            }
            if s {
                self.save_png();
            }
        }

        self.top_bar(ctx);
        self.bottom_bar(ctx);
        self.side_panel(ctx);
        self.detect_track_change();

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG0)
                    .inner_margin(egui::Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let (rect, resp) = ui.allocate_exact_size(avail, Sense::drag());
                self.ensure_buffer(rect);
                if let Some(title) = self.pending_track_title.take() {
                    if self.show_title {
                        if let Some(font) = self.intro_font.as_ref() {
                            let targets = build_track_targets(
                                font,
                                &title,
                                self.img.size[0],
                                self.img.size[1],
                                self.threads.len(),
                            );
                            if !targets.is_empty() {
                                self.track_intro = Some(TrackIntro {
                                    title,
                                    targets,
                                    elapsed: 0.0,
                                });
                            } else {
                                self.toast("Не удалось построить надпись из названия трека", AMBER);
                            }
                        }
                    }
                }

                let pointer = if resp.is_pointer_button_down_on() {
                    ctx.input(|i| i.pointer.latest_pos())
                } else {
                    None
                };
                let ptr_buf = pointer.map(|p| {
                    pos2(
                        (p.x - rect.min.x) * self.img.size[0] as f32 / rect.width().max(1.0),
                        (p.y - rect.min.y) * self.img.size[1] as f32 / rect.height().max(1.0),
                    )
                });

                if !self.paused {
                    let k = (self.params.memory.powf(dt * 60.0) * 256.0)
                        .round()
                        .clamp(0.0, 255.0) as u16;
                    fade(&mut self.img, k, bg_color(self.params.bg_tone));
                    if self.params.drift || self.audio_enabled {
                        self.time += dt * 0.10;
                    }
                    if let Some(intro) = &mut self.track_intro {
                        intro.elapsed += dt;
                    }
                    let intro_strength = self
                        .track_intro
                        .as_ref()
                        .map(TrackIntro::strength)
                        .unwrap_or(0.0);
                    let intro_targets = self
                        .track_intro
                        .as_ref()
                        .map(|intro| intro.targets.as_slice());

                    if let Some(p) = ptr_buf.filter(|_| intro_strength < 0.15) {
                        if !self.threads.is_empty() {
                            for _ in 0..3 {
                                self.burst_idx = (self.burst_idx + 1) % self.threads.len();
                                let mut t = spawn(
                                    &mut self.rng,
                                    self.img.size[0] as f32,
                                    self.img.size[1] as f32,
                                );
                                t.x = p.x + self.rng.range(-6.0, 6.0);
                                t.y = p.y + self.rng.range(-6.0, 6.0);
                                t.px = t.x;
                                t.py = t.y;
                                t.life = 1.4;
                                t.boost = 2.2;
                                self.threads[self.burst_idx] = t;
                            }
                        }
                    }
                    let kernel = build_kernel(self.params.width, self.params.glow);
                    let folds = fold_table(self.params.sym);
                    let (ca, cb) = self
                        .params
                        .palette
                        .colors(self.params.custom_a, self.params.custom_b);
                    step_sim(
                        dt,
                        &self.params,
                        &self.noise,
                        self.time,
                        &mut self.threads,
                        &mut self.img,
                        ptr_buf.filter(|_| intro_strength < 0.15),
                        &kernel,
                        &folds,
                        ca,
                        cb,
                        &mut self.rng,
                        audio_levels,
                        intro_targets,
                        intro_strength,
                    );
                    if self
                        .track_intro
                        .as_ref()
                        .map_or(false, TrackIntro::finished)
                    {
                        self.track_intro = None;
                    }
                }

                match &mut self.tex {
                    Some(t) => t.set(self.img.clone(), TextureOptions::LINEAR),
                    None => {
                        self.tex = Some(ctx.load_texture(
                            "pryad-canvas",
                            self.img.clone(),
                            TextureOptions::LINEAR,
                        ))
                    }
                }
                let painter = ui.painter();
                painter.image(
                    self.tex.as_ref().unwrap().id(),
                    rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                if let Some(p) = pointer {
                    painter.circle_stroke(p, 22.0, Stroke::new(1.5_f32, VIOLET));
                    painter.circle_filled(p, 3.0, MAGENTA);
                }
                if resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
            });

        ctx.request_repaint();
    }
}

fn apply_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = vec2(8.0, 9.0);
    style.spacing.button_padding = vec2(11.0, 6.0);
    style.spacing.slider_width = 138.0;
    style.spacing.interact_size = vec2(40.0, 26.0);
    style.spacing.slider_rail_height = 5.0;
    let mut v = egui::Visuals::dark();
    v.window_fill = BG0;
    v.panel_fill = BG1;
    v.faint_bg_color = SURF;
    v.extreme_bg_color = RAIL;
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = VIOLET_DEEP;
    v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.hyperlink_color = MAGENTA;
    v.warn_fg_color = AMBER;
    v.error_fg_color = ROSE;
    v.window_corner_radius = egui::CornerRadius::same(10);
    v.menu_corner_radius = egui::CornerRadius::same(8);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = SURF;
    w.noninteractive.weak_bg_fill = SURF;
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, LINE);
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, MUTED);
    w.noninteractive.corner_radius = egui::CornerRadius::same(7);
    w.inactive.bg_fill = SURF;
    w.inactive.weak_bg_fill = SURF;
    w.inactive.bg_stroke = Stroke::new(1.0_f32, LINE);
    w.inactive.fg_stroke = Stroke::new(1.2_f32, TEXT);
    w.inactive.corner_radius = egui::CornerRadius::same(7);
    w.hovered.bg_fill = SURF_H;
    w.hovered.weak_bg_fill = SURF_H;
    w.hovered.bg_stroke = Stroke::new(1.2_f32, VIOLET);
    w.hovered.fg_stroke = Stroke::new(1.4_f32, Color32::WHITE);
    w.hovered.corner_radius = egui::CornerRadius::same(7);
    w.hovered.expansion = 1.0;
    w.active.bg_fill = VIOLET_DEEP;
    w.active.weak_bg_fill = VIOLET_DEEP;
    w.active.bg_stroke = Stroke::new(1.2_f32, VIOLET);
    w.active.fg_stroke = Stroke::new(1.4_f32, Color32::WHITE);
    w.active.corner_radius = egui::CornerRadius::same(7);
    w.open.bg_fill = SURF_H;
    w.open.weak_bg_fill = SURF_H;
    w.open.bg_stroke = Stroke::new(1.0_f32, LINE);
    w.open.fg_stroke = Stroke::new(1.2_f32, TEXT);
    w.open.corner_radius = egui::CornerRadius::same(7);
    style.visuals = v;
    ctx.set_style(style);
}

fn apply_fonts(ctx: &egui::Context) -> bool {
    let mut fonts = egui::FontDefinitions::default();

    fonts.font_data.insert(
        "geist".into(),
        Arc::new(egui::FontData::from_static(include_bytes!(
            "assets/fonts/Geist-Regular.ttf"
        ))),
    );

    fonts
        .families
        .insert(FontFamily::Proportional, vec!["geist".into()]);

    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());

    let display_paths = [
        format!("{windir}\\Fonts\\georgiai.ttf"),
        format!("{windir}\\Fonts\\georgia.ttf"),
    ];

    for p in &display_paths {
        if let Ok(bytes) = std::fs::read(p) {
            fonts.font_data.insert(
                "display".into(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            break;
        }
    }

    fonts.families.insert(
        FontFamily::Name("display".into()),
        vec!["display".into(), "geist".into()],
    );

    ctx.set_fonts(fonts);
    true
}

fn icon_button(ui: &mut egui::Ui, texture: &TextureHandle, tooltip: &str, active: bool) -> bool {
    let response = ui
        .allocate_response(vec2(38.0, 34.0), Sense::click())
        .on_hover_text(tooltip);

    if active || response.hovered() {
        ui.painter().rect_filled(
            response.rect,
            7.0,
            if active {
                Color32::from_rgba_unmultiplied(VIOLET.r(), VIOLET.g(), VIOLET.b(), 28)
            } else {
                SURF_H
            },
        );
    }

    let icon_rect = Rect::from_center_size(response.rect.center(), vec2(18.0, 18.0));

    ui.painter().image(
        texture.id(),
        icon_rect,
        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
        if active { VIOLET } else { MUTED },
    );

    response.clicked()
}

struct Icons {
    minimize: TextureHandle,
    maximize: TextureHandle,
    close: TextureHandle,
    music: TextureHandle,
    play: TextureHandle,
    pause: TextureHandle,
    panel: TextureHandle,
    settings: TextureHandle,
    clear: TextureHandle,
    random: TextureHandle,
    save: TextureHandle,
}

fn load_icon(ctx: &egui::Context, bytes: &[u8], name: &str) -> TextureHandle {
    let mut image = image::load_from_memory(bytes)
        .expect("Failed to load icon")
        .to_rgba8();

    for pixel in image.pixels_mut() {
        let alpha = pixel[3];
        *pixel = image::Rgba([161, 161, 170, alpha]);
    }

    let size = [image.width() as usize, image.height() as usize];

    let color_image = ColorImage::from_rgba_unmultiplied(size, image.as_raw());

    ctx.load_texture(name, color_image, TextureOptions::LINEAR)
}

fn load_icons(ctx: &egui::Context) -> Icons {
    Icons {
        minimize: load_icon(ctx, include_bytes!("assets/icons/minimize.png"), "minimize"),
        maximize: load_icon(ctx, include_bytes!("assets/icons/maximize.png"), "maximize"),
        close: load_icon(ctx, include_bytes!("assets/icons/close.png"), "close"),
        music: load_icon(ctx, include_bytes!("assets/icons/music.png"), "music"),
        play: load_icon(ctx, include_bytes!("assets/icons/play.png"), "play"),
        pause: load_icon(ctx, include_bytes!("assets/icons/pause.png"), "pause"),
        panel: load_icon(ctx, include_bytes!("assets/icons/panel.png"), "panel"),
        settings: load_icon(ctx, include_bytes!("assets/icons/settings.png"), "settings"),
        clear: load_icon(ctx, include_bytes!("assets/icons/clear.png"), "clear"),
        random: load_icon(ctx, include_bytes!("assets/icons/random.png"), "random"),
        save: load_icon(ctx, include_bytes!("assets/icons/save.png"), "save"),
    }
}

fn main() -> Result<(), eframe::Error> {
    let viewport = egui::ViewportBuilder::default()
        .with_inner_size([1240.0, 800.0])
        .with_min_inner_size([860.0, 560.0])
        .with_title("Niti")
        .with_decorations(false);

    let opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native("Niti", opts, Box::new(|cc| Ok(Box::new(PryadApp::new(cc)))))
}
