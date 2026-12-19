//! Local Silero VAD pre-gate filtering non-speech before live streams or Whisper STT.

use std::path::{Path, PathBuf};

use crate::error::{GlideError, GlideResult};

const VAD_FILE_CANDIDATES: [&str; 2] = ["silero_vad_16k.safetensors", "model.safetensors"];

/// Returns the default Silero VAD model directory:
/// `~/.local/share/gliderun/vad` on Unix, or `%LOCALAPPDATA%\gliderun\vad` on Windows.
pub fn default_vad_model_dir() -> GlideResult<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join("gliderun").join("vad"));
            }
        }
        if let Ok(user_profile) = std::env::var("USERPROFILE") {
            let trimmed = user_profile.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("gliderun")
                    .join("vad"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join(".local/share/gliderun/vad"));
            }
        }
    }
    Err(GlideError::InvalidInput(
        "could not determine default VAD model directory".into(),
    ))
}

fn find_vad_file_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in VAD_FILE_CANDIDATES {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Resolves the Silero VAD `.safetensors` model path if installed.
///
/// Checks `AXP_CU_VOICE_VAD_MODEL` (file or directory) first, then [`default_vad_model_dir`]
/// for `silero_vad_16k.safetensors` or `model.safetensors`.
pub fn default_vad_model_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("AXP_CU_VOICE_VAD_MODEL") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_file() {
                return Some(path);
            }
            if path.is_dir()
                && let Some(found) = find_vad_file_in_dir(&path)
            {
                return Some(found);
            }
        }
    }
    default_vad_model_dir()
        .ok()
        .and_then(|dir| find_vad_file_in_dir(&dir))
}

/// Returns `true` if a Silero VAD model file is available locally.
pub fn has_vad_model() -> bool {
    default_vad_model_path().is_some()
}

const VAD_MODEL_URL: &str =
    "https://github.com/ml-rust/gliderun/releases/download/models-v1/silero_vad_16k.safetensors";
const VAD_MODEL_FILENAME: &str = "silero_vad_16k.safetensors";
const VAD_MODEL_SHA256: &str = "ee977668cb432429d61f9a9ee35a80cceb0d7d9b61698edeb96cab4d6cd70cce";

/// Downloads `silero_vad_16k.safetensors` from `models-v1` into `target_dir` (or
/// [`default_vad_model_dir`] when `None`), verifies its SHA-256 checksum, and atomically
/// installs it. Returns the installed file path.
pub async fn install_vad_model(target_dir: Option<&Path>) -> GlideResult<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};

    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let vad_dir = match target_dir {
        Some(p) => p.to_path_buf(),
        None => default_vad_model_dir()?,
    };
    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_parent = vad_dir.parent().unwrap_or(&vad_dir);
    let staging = staging_parent.join(format!(".vad-staging-{}-{}", std::process::id(), seq));
    std::fs::create_dir_all(&staging).map_err(|err| {
        GlideError::Provider(format!(
            "failed to create VAD staging directory {}: {err}",
            staging.display()
        ))
    })?;

    let dest_path = vad_dir.join(VAD_MODEL_FILENAME);

    let result: GlideResult<()> = async {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .map_err(|err| GlideError::Provider(format!("failed to build HTTP client: {err}")))?;

        let resp = client.get(VAD_MODEL_URL).send().await.map_err(|err| {
            GlideError::Provider(format!("failed to download {VAD_MODEL_URL}: {err}"))
        })?;
        if !resp.status().is_success() {
            return Err(GlideError::Provider(format!(
                "download failed for {VAD_MODEL_URL}: HTTP {}",
                resp.status()
            )));
        }
        let bytes = resp.bytes().await.map_err(|err| {
            GlideError::Provider(format!(
                "failed to read response body from {VAD_MODEL_URL}: {err}"
            ))
        })?;
        if bytes.is_empty() {
            return Err(GlideError::Provider(format!(
                "downloaded empty response body from {VAD_MODEL_URL}"
            )));
        }

        let actual_sha256: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual_sha256 != VAD_MODEL_SHA256 {
            return Err(GlideError::Provider(format!(
                "SHA-256 checksum mismatch for {VAD_MODEL_FILENAME}: expected {VAD_MODEL_SHA256}, got {actual_sha256}"
            )));
        }

        let stg_path = staging.join(VAD_MODEL_FILENAME);
        std::fs::write(&stg_path, &bytes).map_err(|err| {
            GlideError::Provider(format!(
                "failed to write temporary file {}: {err}",
                stg_path.display()
            ))
        })?;

        std::fs::create_dir_all(&vad_dir).map_err(|err| {
            GlideError::Provider(format!(
                "failed to create VAD directory {}: {err}",
                vad_dir.display()
            ))
        })?;

        #[cfg(windows)]
        if dest_path.exists() {
            let _ = std::fs::remove_file(&dest_path);
        }
        std::fs::rename(&stg_path, &dest_path).map_err(|err| {
            GlideError::Provider(format!(
                "failed to move {} to {}: {err}",
                stg_path.display(),
                dest_path.display()
            ))
        })?;

        Ok(())
    }
    .await;

    let _ = std::fs::remove_dir_all(&staging);
    result?;
    Ok(dest_path)
}

/// Parses a standard 16 kHz, 16-bit, mono PCM WAV buffer and returns its raw PCM `data` payload.
///
/// Returns `None` if `wav_bytes` is not a valid 16 kHz mono PCM16 RIFF/WAVE buffer.
#[cfg(any(test, feature = "plugin-voice-vad", feature = "plugin-voice-whisper"))]
pub(crate) fn parse_wav_pcm16_16k_mono(wav_bytes: &[u8]) -> Option<&[u8]> {
    if wav_bytes.len() < 12 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut offset = 12usize;
    let mut fmt_ok = false;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= wav_bytes.len() {
        let chunk_id = &wav_bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[offset + 4],
            wav_bytes[offset + 5],
            wav_bytes[offset + 6],
            wav_bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start
            .saturating_add(chunk_size)
            .min(wav_bytes.len());
        let payload = &wav_bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return None;
            }
            let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            if audio_format != 1 || channels != 1 || sample_rate != 16_000 || bits_per_sample != 16
            {
                return None;
            }
            fmt_ok = true;
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        let padded = (chunk_size.saturating_add(1)) & !1;
        let next = payload_start.saturating_add(padded);
        if next <= offset {
            break;
        }
        offset = next;
    }

    if fmt_ok { data_slice } else { None }
}

#[cfg(feature = "plugin-voice-vad")]
fn encode_f32_to_pcm16_le(samples: &[f32], out: &mut Vec<u8>) {
    for &sample in samples {
        let scaled = (sample * 32768.0).clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
}

/// Result of live PCM16 VAD pre-gating with barge-in detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BargeInResult {
    /// Speech-filtered 16 kHz mono PCM16 LE bytes ready to stream upstream.
    pub filtered_pcm16: Vec<u8>,
    /// `true` when sustained user speech crossed the barge-in threshold.
    pub barge_in: bool,
}

fn pcm16_le_rms(pcm16_le: &[u8]) -> f32 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for pair in pcm16_le.as_chunks::<2>().0 {
        let s = f64::from(i16::from_le_bytes(*pair)) / 32768.0;
        sum_sq += s * s;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt() as f32
    }
}

/// Streaming Silero VAD pre-gate for live PCM16 audio and buffered WAV speech checks.
///
/// Acts as a transparent pass-through when `plugin-voice-vad` is disabled or no VAD model is present.
pub struct VoicePreGate {
    #[cfg(feature = "plugin-voice-vad")]
    gate: Option<axp_cu_plugin_voice::StreamingVadGate>,
    pending: Vec<f32>,
    noise_floor_rms: f32,
    barge_in_streak: u32,
    barge_in_fired: bool,
    last_tts_playing: bool,
}

impl VoicePreGate {
    /// Initializes a [`VoicePreGate`] from `model_path` (or [`default_vad_model_path`] if `None`).
    ///
    /// Falls back to an inactive pass-through if the feature is disabled or loading fails.
    pub fn try_new(model_path: Option<&Path>) -> Self {
        #[cfg(feature = "plugin-voice-vad")]
        {
            let resolved = model_path
                .map(Path::to_path_buf)
                .or_else(default_vad_model_path);
            let gate = resolved
                .and_then(|path| axp_cu_plugin_voice::StreamingVadGate::from_dir(&path).ok());
            Self {
                gate,
                pending: Vec::new(),
                noise_floor_rms: 0.005,
                barge_in_streak: 0,
                barge_in_fired: false,
                last_tts_playing: false,
            }
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            let _ = model_path;
            Self {
                pending: Vec::new(),
                noise_floor_rms: 0.005,
                barge_in_streak: 0,
                barge_in_fired: false,
                last_tts_playing: false,
            }
        }
    }

    /// Extracts speech segments from `wav_bytes` using Silero VAD, returning `None` if no
    /// speech segment completed (e.g. keyboard clicks / noise).
    ///
    /// When VAD is unavailable or the feature is disabled, returns `Some(wav_bytes.to_vec())`.
    pub fn extract_speech_wav(&mut self, wav_bytes: &[u8]) -> Option<Vec<u8>> {
        #[cfg(feature = "plugin-voice-vad")]
        {
            let Some(gate) = self.gate.as_mut() else {
                return Some(wav_bytes.to_vec());
            };
            let samples = Self::decode_wav_to_16k_mono_f32(wav_bytes)?;
            if samples.is_empty() {
                return None;
            }
            let chunk_samples = gate.chunk_samples().max(1);
            let _ = gate.reset();
            let mut collected: Vec<f32> = Vec::new();
            let mut pad_buf = vec![0.0f32; chunk_samples];
            for chunk in samples.chunks(chunk_samples) {
                let frame = if chunk.len() == chunk_samples {
                    chunk
                } else {
                    pad_buf[..chunk.len()].copy_from_slice(chunk);
                    pad_buf[chunk.len()..].fill(0.0);
                    &pad_buf[..]
                };
                if let Ok(axp_cu_plugin_voice::VadGateEvent::SpeechEnd { audio, .. }) =
                    gate.process_chunk(frame)
                {
                    collected.extend_from_slice(&audio);
                }
            }
            if let Some(axp_cu_plugin_voice::VadGateEvent::SpeechEnd { audio, .. }) = gate.flush() {
                collected.extend_from_slice(&audio);
            }
            let _ = gate.reset();
            if collected.is_empty() {
                return None;
            }
            Some(Self::encode_pcm16_mono_wav_16k(&collected))
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            Some(wav_bytes.to_vec())
        }
    }

    #[cfg_attr(not(feature = "plugin-voice-vad"), allow(dead_code))]
    fn decode_wav_to_16k_mono_f32(wav: &[u8]) -> Option<Vec<f32>> {
        if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
            return None;
        }
        let mut offset = 12usize;
        let mut channels: u16 = 0;
        let mut sample_rate: u32 = 0;
        let mut bits_per_sample: u16 = 0;
        let mut data: Option<&[u8]> = None;

        while offset + 8 <= wav.len() {
            let id = &wav[offset..offset + 4];
            let size = u32::from_le_bytes(wav[offset + 4..offset + 8].try_into().ok()?) as usize;
            let body_start = offset + 8;
            let body_end = body_start.checked_add(size)?.min(wav.len());
            if id == b"fmt " && body_end - body_start >= 16 {
                let fmt = &wav[body_start..body_end];
                let audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
                if audio_format != 1 {
                    return None;
                }
                channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
                bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
            } else if id == b"data" {
                data = Some(&wav[body_start..body_end]);
            }
            offset = body_start.saturating_add(size).saturating_add(size & 1);
        }

        let pcm = data?;
        if channels == 0 || sample_rate == 0 || bits_per_sample != 16 {
            return None;
        }
        let ch = channels as usize;
        let frame_bytes = ch * 2;
        let frame_count = pcm.len() / frame_bytes;
        let mut mono = Vec::with_capacity(frame_count);
        for frame in pcm.chunks_exact(frame_bytes) {
            let mut sum = 0.0f32;
            for c in 0..ch {
                let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                sum += f32::from(s) / 32768.0;
            }
            mono.push(sum / ch as f32);
        }

        if sample_rate == 16_000 || mono.is_empty() {
            return Some(mono);
        }

        let out_len = ((mono.len() as u64 * 16_000) / u64::from(sample_rate)).max(1) as usize;
        let mut resampled = Vec::with_capacity(out_len);
        let ratio = sample_rate as f64 / 16_000.0;
        for i in 0..out_len {
            let src_pos = i as f64 * ratio;
            let idx = src_pos.floor() as usize;
            let frac = (src_pos - idx as f64) as f32;
            let s0 = mono[idx.min(mono.len() - 1)];
            let s1 = mono[(idx + 1).min(mono.len() - 1)];
            resampled.push(s0 + (s1 - s0) * frac);
        }
        Some(resampled)
    }

    #[cfg_attr(not(feature = "plugin-voice-vad"), allow(dead_code))]
    fn encode_pcm16_mono_wav_16k(samples: &[f32]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let riff_len = 36u32.saturating_add(data_len);
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16_000u32.to_le_bytes());
        out.extend_from_slice(&32_000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &sample in samples {
            let clamped = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&clamped.to_le_bytes());
        }
        out
    }

    /// Returns `true` when Silero VAD filtering is active.
    pub fn is_active(&self) -> bool {
        #[cfg(feature = "plugin-voice-vad")]
        {
            self.gate.is_some()
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            false
        }
    }

    /// Clears buffered PCM remainder, barge-in streak, and resets the underlying VAD state.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.barge_in_streak = 0;
        self.barge_in_fired = false;
        self.last_tts_playing = false;
        #[cfg(feature = "plugin-voice-vad")]
        if let Some(gate) = self.gate.as_mut() {
            let _ = gate.reset();
        }
    }

    /// Filters a live 16 kHz mono PCM16 LE frame and detects sustained user barge-in.
    ///
    /// Applies elevated energy margins while `tts_playing` is `true` (`min_rms = 0.045`,
    /// `noise_mult = 4.0`) vs. silent (`min_rms = 0.015`, `noise_mult = 2.5`) and requires
    /// two consecutive speech frames before setting `barge_in = true` on the rising edge.
    pub fn filter_live_pcm16_with_barge_in(
        &mut self,
        pcm16_le: &[u8],
        tts_playing: bool,
    ) -> BargeInResult {
        if tts_playing && !self.last_tts_playing {
            self.barge_in_fired = false;
        }
        self.last_tts_playing = tts_playing;
        let rms = pcm16_le_rms(pcm16_le);
        let (min_rms, noise_mult) = if tts_playing {
            (0.045f32, 4.0f32)
        } else {
            (0.015f32, 2.5f32)
        };
        let threshold = min_rms.max(self.noise_floor_rms * noise_mult);
        let audio_speech = rms > 0.0 && rms >= threshold;
        if !tts_playing && !audio_speech && rms > 0.0 {
            self.noise_floor_rms = (self.noise_floor_rms * 0.9 + rms * 0.1).min(0.05);
        }

        let (filtered_pcm16, vad_speech) = {
            #[cfg(feature = "plugin-voice-vad")]
            {
                if let Some(gate) = self.gate.as_mut() {
                    let chunk_samples = gate.chunk_samples().max(1);
                    for pair in pcm16_le.as_chunks::<2>().0 {
                        let sample = i16::from_le_bytes(*pair);
                        self.pending.push(f32::from(sample) / 32768.0);
                    }
                    let full_chunks = self.pending.len() / chunk_samples;
                    if full_chunks == 0 {
                        (Vec::new(), false)
                    } else {
                        let processed = full_chunks * chunk_samples;
                        let mut out = Vec::with_capacity(processed * 2);
                        let mut saw_speech = false;
                        for chunk in self.pending[..processed].chunks_exact(chunk_samples) {
                            match gate.process_chunk(chunk) {
                                Ok(
                                    axp_cu_plugin_voice::VadGateEvent::Silence { .. }
                                    | axp_cu_plugin_voice::VadGateEvent::SpeechCancel { .. },
                                ) => {}
                                Ok(axp_cu_plugin_voice::VadGateEvent::SpeechStart {
                                    audio,
                                    ..
                                }) => {
                                    saw_speech = true;
                                    encode_f32_to_pcm16_le(&audio, &mut out);
                                }
                                Ok(
                                    axp_cu_plugin_voice::VadGateEvent::SpeechChunk { .. }
                                    | axp_cu_plugin_voice::VadGateEvent::SpeechEnd { .. },
                                ) => {
                                    saw_speech = true;
                                    encode_f32_to_pcm16_le(chunk, &mut out);
                                }
                                Err(_) => {
                                    encode_f32_to_pcm16_le(chunk, &mut out);
                                }
                            }
                        }
                        self.pending.drain(..processed);
                        (out, saw_speech)
                    }
                } else {
                    (pcm16_le.to_vec(), true)
                }
            }
            #[cfg(not(feature = "plugin-voice-vad"))]
            {
                (pcm16_le.to_vec(), true)
            }
        };

        let detected = audio_speech && vad_speech;
        let barge_in = if detected {
            self.barge_in_streak = self.barge_in_streak.saturating_add(1);
            if self.barge_in_streak >= 2 && !self.barge_in_fired {
                self.barge_in_fired = true;
                true
            } else {
                false
            }
        } else {
            self.barge_in_streak = 0;
            self.barge_in_fired = false;
            false
        };
        BargeInResult {
            filtered_pcm16,
            barge_in,
        }
    }

    /// Filters a live 16 kHz mono PCM16 LE frame, dropping non-speech chunks before streaming.
    ///
    /// Returns `pcm16_le.to_vec()` unchanged when inactive.
    pub fn filter_live_pcm16(&mut self, pcm16_le: &[u8]) -> Vec<u8> {
        self.filter_live_pcm16_with_barge_in(pcm16_le, false)
            .filtered_pcm16
    }

    /// Returns `true` if `wav_bytes` contains detected speech (or when inactive / non-16k-PCM16).
    pub fn wav_contains_speech(&mut self, wav_bytes: &[u8]) -> bool {
        #[cfg(feature = "plugin-voice-vad")]
        {
            if self.gate.is_none() {
                return true;
            }
            let Some(pcm_bytes) = parse_wav_pcm16_16k_mono(wav_bytes) else {
                return true;
            };
            self.reset();
            let Some(gate) = self.gate.as_mut() else {
                return true;
            };
            let chunk_samples = gate.chunk_samples().max(1);
            let mut samples = Vec::with_capacity(pcm_bytes.len() / 2);
            for pair in pcm_bytes.as_chunks::<2>().0 {
                let sample = i16::from_le_bytes(*pair);
                samples.push(f32::from(sample) / 32768.0);
            }

            let mut speech_detected = false;
            let mut chunk_buf = vec![0.0f32; chunk_samples];
            for chunk in samples.chunks(chunk_samples) {
                let slice = if chunk.len() == chunk_samples {
                    chunk
                } else {
                    chunk_buf.fill(0.0);
                    chunk_buf[..chunk.len()].copy_from_slice(chunk);
                    &chunk_buf[..]
                };

                if let Ok(
                    axp_cu_plugin_voice::VadGateEvent::SpeechStart { .. }
                    | axp_cu_plugin_voice::VadGateEvent::SpeechChunk { .. }
                    | axp_cu_plugin_voice::VadGateEvent::SpeechEnd { .. },
                ) = gate.process_chunk(slice)
                {
                    speech_detected = true;
                }
            }
            if let Some(
                axp_cu_plugin_voice::VadGateEvent::SpeechStart { .. }
                | axp_cu_plugin_voice::VadGateEvent::SpeechChunk { .. }
                | axp_cu_plugin_voice::VadGateEvent::SpeechEnd { .. },
            ) = gate.flush()
            {
                speech_detected = true;
            }
            speech_detected
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            let _ = wav_bytes;
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(sample_rate: u32, channels: u16, bits_per_sample: u16, pcm: &[u8]) -> Vec<u8> {
        let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
        let riff_len = 36u32.saturating_add(data_len);
        let byte_rate = sample_rate
            .saturating_mul(u32::from(channels))
            .saturating_mul(u32::from(bits_per_sample / 8));
        let block_align = channels.saturating_mul(bits_per_sample / 8);
        let mut out = Vec::with_capacity(44 + pcm.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_len.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits_per_sample.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(pcm);
        out
    }

    #[test]
    fn default_vad_model_dir_ends_with_vad() {
        let dir = default_vad_model_dir().expect("default_vad_model_dir should succeed");
        assert_eq!(dir.file_name().and_then(|n| n.to_str()), Some("vad"));
    }

    #[test]
    fn inactive_gate_passes_through_live_and_wav() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        assert!(!gate.is_active());

        let pcm = vec![1u8, 2, 3, 4, 5, 6];
        assert_eq!(gate.filter_live_pcm16(&pcm), pcm);

        let wav = make_wav(16_000, 1, 16, &pcm);
        assert!(gate.wav_contains_speech(&wav));
    }

    #[test]
    fn parse_wav_pcm16_16k_mono_validates_format() {
        let pcm = [0x12u8, 0x34, 0x56, 0x78];
        let valid = make_wav(16_000, 1, 16, &pcm);
        assert_eq!(parse_wav_pcm16_16k_mono(&valid), Some(&pcm[..]));

        let wrong_rate = make_wav(44_100, 1, 16, &pcm);
        assert_eq!(parse_wav_pcm16_16k_mono(&wrong_rate), None);

        let stereo = make_wav(16_000, 2, 16, &pcm);
        assert_eq!(parse_wav_pcm16_16k_mono(&stereo), None);

        assert_eq!(parse_wav_pcm16_16k_mono(b"not-a-wav"), None);
    }

    #[test]
    fn decode_wav_resamples_48k_and_handles_list_chunk() {
        // 48kHz mono PCM16, 480 samples (10ms) -> 160 samples at 16kHz
        let mut pcm = Vec::with_capacity(480 * 2);
        for i in 0..480 {
            let s = ((i as f32 / 480.0) * 10000.0) as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let list_payload = b"INFO";
        let data_len = pcm.len() as u32;
        let riff_len = 4 + 24 + (8 + list_payload.len() as u32) + (8 + data_len);
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_len.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&96_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"LIST");
        wav.extend_from_slice(&(list_payload.len() as u32).to_le_bytes());
        wav.extend_from_slice(list_payload);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.extend_from_slice(&pcm);

        let decoded = VoicePreGate::decode_wav_to_16k_mono_f32(&wav)
            .expect("should decode 48kHz WAV with LIST chunk");
        assert_eq!(decoded.len(), 160);

        let encoded = VoicePreGate::encode_pcm16_mono_wav_16k(&decoded);
        assert_eq!(&encoded[0..4], b"RIFF");
        assert_eq!(&encoded[36..40], b"data");
        assert_eq!(encoded.len(), 44 + 160 * 2);
    }

    #[test]
    fn decode_wav_rejects_zero_channels_and_zero_sample_rate() {
        let make_wav = |channels: u16, sample_rate: u32| {
            let mut wav = Vec::new();
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&40u32.to_le_bytes());
            wav.extend_from_slice(b"WAVE");
            wav.extend_from_slice(b"fmt ");
            wav.extend_from_slice(&16u32.to_le_bytes());
            wav.extend_from_slice(&1u16.to_le_bytes());
            wav.extend_from_slice(&channels.to_le_bytes());
            wav.extend_from_slice(&sample_rate.to_le_bytes());
            wav.extend_from_slice(&0u32.to_le_bytes());
            wav.extend_from_slice(&0u16.to_le_bytes());
            wav.extend_from_slice(&16u16.to_le_bytes());
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&4u32.to_le_bytes());
            wav.extend_from_slice(&[0u8; 4]);
            wav
        };

        assert!(VoicePreGate::decode_wav_to_16k_mono_f32(&make_wav(0, 16_000)).is_none());
        assert!(VoicePreGate::decode_wav_to_16k_mono_f32(&make_wav(1, 0)).is_none());
    }

    fn const_pcm16(amplitude: i16, samples: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples * 2);
        for _ in 0..samples {
            out.extend_from_slice(&amplitude.to_le_bytes());
        }
        out
    }

    #[test]
    fn barge_in_rejects_tts_leakage() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        // ~0.03 RMS: above silent threshold (0.015) but below TTS threshold (0.045).
        let leakage = const_pcm16(983, 160);
        for _ in 0..5 {
            assert!(
                !gate
                    .filter_live_pcm16_with_barge_in(&leakage, true)
                    .barge_in
            );
        }
    }

    #[test]
    fn barge_in_rejects_single_transient_spike() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        let spike = const_pcm16(8000, 160);
        let quiet = const_pcm16(50, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&spike, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&quiet, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&spike, true).barge_in);
    }

    #[test]
    fn barge_in_triggers_on_two_consecutive_loud_frames() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        // ~0.12 RMS: well above TTS threshold (0.045).
        let loud = const_pcm16(4000, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
    }

    #[test]
    fn barge_in_fires_only_on_rising_edge() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        let loud = const_pcm16(4000, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
    }

    #[test]
    fn barge_in_resets_after_silence() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        let loud = const_pcm16(4000, 160);
        let quiet = const_pcm16(50, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&quiet, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
    }

    #[test]
    fn barge_in_resets_on_tts_playing_transition() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        let loud = const_pcm16(4000, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, false).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, false).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, false).barge_in);
        // Transition false -> true clears barge_in_fired so the next loud frame can fire.
        assert!(gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
    }

    #[test]
    fn barge_in_uses_lower_threshold_when_silent() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        // ~0.025 RMS: triggers when silent (>= 0.015), ignored while TTS plays (< 0.045).
        let soft = const_pcm16(820, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&soft, false).barge_in);
        assert!(gate.filter_live_pcm16_with_barge_in(&soft, false).barge_in);
    }

    #[test]
    fn barge_in_reset_clears_streak() {
        let missing = PathBuf::from("/nonexistent/gliderun-vad-missing.safetensors");
        let mut gate = VoicePreGate::try_new(Some(&missing));
        let loud = const_pcm16(4000, 160);
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
        gate.reset();
        assert!(!gate.filter_live_pcm16_with_barge_in(&loud, true).barge_in);
    }
}
