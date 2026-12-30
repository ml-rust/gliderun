//! Pure-Rust voice capture, acoustic preprocessing, Smart Turn v3, and command-routing pipeline.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[cfg(feature = "plugin-voice")]
use gliderun_providers::axp_cu_plugin_voice;

use crate::smart_turn_install::{SharedSmartTurn, SmartTurnPrediction};
use crate::trace::{TraceBus, TraceEvent, now_timestamp_ms};

/// Expected audio sample rate across the entire voice pipeline (16 kHz mono).
pub const VOICE_SAMPLE_RATE: u32 = 16_000;

/// Trims leading and trailing silence from PCM audio using 20 ms RMS frames
/// (`rms >= 0.008`), keeping a 160 ms safety margin on both sides so plosives
/// and quiet endings are preserved. Returns `pcm` unchanged if shorter than
/// 400 ms or if no frame exceeds the threshold.
pub fn trim_utterance_silence(pcm: &[f32], sample_rate: u32) -> &[f32] {
    if sample_rate == 0 {
        return pcm;
    }
    let min_samples = ((sample_rate as u64).saturating_mul(400) / 1000) as usize;
    if pcm.len() < min_samples {
        return pcm;
    }
    let frame_len = ((sample_rate / 50) as usize).max(1); // 20 ms frames
    const ACTIVE_RMS_THRESHOLD: f32 = 0.008;

    let mut first_active: Option<usize> = None;
    let mut last_active: usize = 0;
    for (idx, frame) in pcm.chunks(frame_len).enumerate() {
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / frame.len() as f32).sqrt();
        if rms >= ACTIVE_RMS_THRESHOLD {
            if first_active.is_none() {
                first_active = Some(idx);
            }
            last_active = idx;
        }
    }

    let Some(first) = first_active else {
        return pcm;
    };
    let margin_samples = frame_len.saturating_mul(8); // 160 ms
    let start = first
        .saturating_mul(frame_len)
        .saturating_sub(margin_samples);
    let end = last_active
        .saturating_add(1)
        .saturating_mul(frame_len)
        .min(pcm.len())
        .saturating_add(margin_samples)
        .min(pcm.len());
    &pcm[start..end]
}

fn trim_utterance_for_asr(asr_pcm: Arc<[f32]>, sample_rate: u32) -> Arc<[f32]> {
    let trimmed = trim_utterance_silence(&asr_pcm, sample_rate);
    if trimmed.len() == asr_pcm.len() {
        asr_pcm
    } else {
        Arc::from(trimmed)
    }
}

/// Maximum untouched raw turn ring capacity (8.0 s @ 16 kHz = 128,000 samples).
pub const RAW_TURN_RING_MAX_SAMPLES: usize = (VOICE_SAMPLE_RATE as usize) * 8;

/// Maximum trailing audio sent for mid-run `StopCommandOnly` checks (2.0 s = 32,000 samples).
pub const STOP_COMMAND_MAX_SAMPLES: usize = (VOICE_SAMPLE_RATE as usize) * 2;

/// Post-TTS acoustic echo lock cooldown window in milliseconds.
pub const TTS_COOLDOWN_MS: u64 = 1_500;

/// Minimum interval between consecutive mid-run `StopCommandOnly` STT checks in milliseconds.
///
/// Lowered from `1_500ms` to `150ms` so spoken stop commands cancel promptly without waiting
/// for a 1.5s cooldown; duplicate audio windows are filtered by [`STOP_CHECK_DEDUP_WINDOW_MS`].
pub const STOP_CHECK_RATE_LIMIT_MS: u64 = 150;

/// Window during which identical trailing audio clips are suppressed in `StopCommandOnly` mode.
pub const STOP_CHECK_DEDUP_WINDOW_MS: u64 = 500;

/// Minimum buffered audio before an opt-in mid-utterance streaming stop check fires (250 ms).
pub const STOP_STREAMING_MIN_SAMPLES: usize = (VOICE_SAMPLE_RATE as usize) / 4;

/// Maximum wait in `WaitingMore` before forcing turn completion in milliseconds.
pub const SMART_TURN_MAX_WAIT_MS: u64 = 1_800;

const DEFAULT_VAD_CHUNK_SAMPLES: usize = 512;
const IDLE_PREROLL_MAX_SAMPLES: usize = (VOICE_SAMPLE_RATE as usize) / 4; // 250 ms
const WAITING_PREROLL_MAX_SAMPLES: usize = (VOICE_SAMPLE_RATE as usize) / 10; // 100 ms

/// TTS playback state tracked by [`VoiceCapturePipeline`] to prevent acoustic self-triggering.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum VoiceOutputState {
    #[default]
    Silent,
    Speaking,
    CooldownUntil(Instant),
}

/// Active voice listening policy governed by current Gliderun execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VoiceListenMode {
    /// Idle: transcribe full utterances and submit tasks.
    #[default]
    Full,
    /// Automation running: inspect trailing <= 2.0s speech via local STT for strict stop commands only.
    StopCommandOnly,
    /// Safety confirmation pending: transcribe spoken approval/denial reply.
    ConfirmOnly,
    /// Agent asked a clarifying question: transcribe spoken user reply.
    AskUserReply,
}

/// Internal capture state of [`VoiceCapturePipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCaptureState {
    Idle,
    Collecting,
    WaitingMore,
}

/// Turn action yielded by [`VoiceCapturePipeline`] for downstream STT and command dispatch.
#[derive(Debug, Clone, PartialEq)]
pub enum VoiceTurnAction {
    /// Full turn ready for STT and routing according to `mode`.
    Transcribe {
        pcm_16k: Arc<[f32]>,
        mode: VoiceListenMode,
    },
    /// Trailing <= 2.0s clip captured while a run is active; run local-only STT and check
    /// [`is_strict_stop_command`].
    CheckStopCommand { pcm_16k: Vec<f32> },
    /// Speech onset detected in `Full` listen mode outside TTS echo lock.
    SpeechOnset,
    /// Non-destructive mid-utterance audio snapshot for speculative partial STT.
    PartialAudio {
        pcm_16k: Arc<[f32]>,
        elapsed_ms: u64,
        seq: u64,
    },
}

/// VAD event consumed by [`VoiceCapturePipeline`].
#[derive(Debug, Clone, PartialEq)]
pub enum PipelineVadEvent {
    Silence {
        prob: f32,
    },
    SpeechStart {
        prob: f32,
        audio: Vec<f32>,
    },
    SpeechChunk {
        prob: f32,
    },
    SpeechEnd {
        audio: Vec<f32>,
        start_sample: usize,
        end_sample: usize,
    },
    SpeechCancel {
        duration_samples: usize,
    },
}

#[cfg(feature = "plugin-voice-vad")]
impl From<axp_cu_plugin_voice::VadGateEvent> for PipelineVadEvent {
    fn from(ev: axp_cu_plugin_voice::VadGateEvent) -> Self {
        match ev {
            axp_cu_plugin_voice::VadGateEvent::Silence { prob } => Self::Silence { prob },
            axp_cu_plugin_voice::VadGateEvent::SpeechStart { prob, audio } => {
                Self::SpeechStart { prob, audio }
            }
            axp_cu_plugin_voice::VadGateEvent::SpeechChunk { prob } => Self::SpeechChunk { prob },
            axp_cu_plugin_voice::VadGateEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            } => Self::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            },
            axp_cu_plugin_voice::VadGateEvent::SpeechCancel { duration_samples } => {
                Self::SpeechCancel { duration_samples }
            }
        }
    }
}

/// Abstraction for Smart Turn v3 turn-end prediction (implemented by [`SharedSmartTurn`] and test mocks).
pub trait TurnEndPredictor: Send + Sync {
    fn predict_turn_end(
        &self,
        pcm_16k_mono: &[f32],
    ) -> (Option<SmartTurnPrediction>, Option<String>);
}

impl TurnEndPredictor for SharedSmartTurn {
    fn predict_turn_end(
        &self,
        pcm_16k_mono: &[f32],
    ) -> (Option<SmartTurnPrediction>, Option<String>) {
        SharedSmartTurn::predict_turn_end(self, pcm_16k_mono)
    }
}

/// Bounded ring buffer holding untouched 16 kHz mono PCM for the active turn (max 8 s = 128,000 samples).
///
/// Supports freezing the write cursor during `WaitingMore` pauses without clearing accumulated audio.
#[derive(Debug, Clone)]
pub struct RawTurnRing {
    buf: VecDeque<f32>,
    max_samples: usize,
    frozen: bool,
}

impl Default for RawTurnRing {
    fn default() -> Self {
        Self::new(RAW_TURN_RING_MAX_SAMPLES)
    }
}

impl RawTurnRing {
    /// Creates an empty [`RawTurnRing`] capped at `max_samples`.
    pub fn new(max_samples: usize) -> Self {
        let cap = max_samples.max(1);
        Self {
            buf: VecDeque::with_capacity(cap.min(32_000)),
            max_samples: cap,
            frozen: false,
        }
    }

    /// Appends `samples` unless the ring cursor is currently frozen.
    pub fn push(&mut self, samples: &[f32]) {
        if self.frozen || samples.is_empty() {
            return;
        }
        if samples.len() >= self.max_samples {
            self.buf.clear();
            let tail = &samples[samples.len() - self.max_samples..];
            self.buf.extend(tail.iter().copied());
            return;
        }
        let overflow = (self.buf.len() + samples.len()).saturating_sub(self.max_samples);
        if overflow > 0 {
            self.buf.drain(..overflow);
        }
        self.buf.extend(samples.iter().copied());
    }

    /// Freezes the ring cursor so subsequent silence frames do not push out or overwrite speech.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Resumes writes onto the preserved buffer when speech continues.
    pub fn unfreeze(&mut self) {
        self.frozen = false;
    }

    /// Returns `true` if the ring cursor is frozen.
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Clears all buffered audio and unfreezes the ring.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.frozen = false;
    }

    /// Returns the number of buffered samples.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no samples are currently buffered.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Copies all buffered samples in chronological order.
    pub fn to_vec(&self) -> Vec<f32> {
        self.buf.iter().copied().collect()
    }

    /// Copies up to the trailing `max_samples` in chronological order.
    pub fn trailing(&self, max_samples: usize) -> Vec<f32> {
        let len = self.buf.len();
        let skip = len.saturating_sub(max_samples);
        self.buf.iter().skip(skip).copied().collect()
    }
}

fn push_bounded(deque: &mut VecDeque<f32>, samples: &[f32], max_len: usize) {
    if samples.is_empty() || max_len == 0 {
        return;
    }
    if samples.len() >= max_len {
        deque.clear();
        deque.extend(samples[samples.len() - max_len..].iter().copied());
        return;
    }
    let overflow = (deque.len() + samples.len()).saturating_sub(max_len);
    if overflow > 0 {
        deque.drain(..overflow);
    }
    deque.extend(samples.iter().copied());
}

fn normalize_phrase(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        let mapped = match ch {
            ',' | '.' | '!' | '?' | ';' | ':' => ' ',
            other => other,
        };
        if mapped.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in mapped.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Returns `true` only for exact strict mid-run stop phrases:
/// `stop`, `cancel`, `stop now`, `gliderun stop`, `hey gliderun stop`.
pub fn is_strict_stop_command(text: &str) -> bool {
    let normalized = normalize_phrase(text);
    matches!(
        normalized.as_str(),
        "stop" | "cancel" | "stop now" | "gliderun stop" | "hey gliderun stop"
    )
}

#[cfg(feature = "plugin-voice")]
fn preprocess_voxr_enhance(raw_turn: &[f32]) -> (Arc<[f32]>, Arc<[f32]>) {
    match axp_cu_plugin_voice::preprocess_turn_audio(
        raw_turn,
        VOICE_SAMPLE_RATE,
        axp_cu_plugin_voice::PreprocessMode::VoxrEnhance,
    ) {
        Ok(out) => (out.turn_pcm, out.asr_pcm),
        Err(_) => {
            let fallback: Arc<[f32]> = Arc::from(raw_turn);
            (Arc::clone(&fallback), fallback)
        }
    }
}

#[cfg(not(feature = "plugin-voice"))]
fn preprocess_voxr_enhance(raw_turn: &[f32]) -> (Arc<[f32]>, Arc<[f32]>) {
    let fallback: Arc<[f32]> = Arc::from(raw_turn);
    (Arc::clone(&fallback), fallback)
}

/// Lightweight RMS-energy fallback VAD used only when Silero VAD is not available.
#[derive(Default)]
struct EnergyVadFallback {
    in_speech: bool,
    speech_samples: usize,
    silence_samples: usize,
    active_audio: Vec<f32>,
}

impl EnergyVadFallback {
    const SPEECH_RMS_THRESHOLD: f32 = 0.015;
    const SILENCE_RMS_THRESHOLD: f32 = 0.008;
    const HANGOVER_SAMPLES: usize = 7_680; // 480 ms @ 16 kHz
    const MIN_SPEECH_SAMPLES: usize = 1_536; // 96 ms @ 16 kHz

    fn reset(&mut self) {
        self.in_speech = false;
        self.speech_samples = 0;
        self.silence_samples = 0;
        self.active_audio.clear();
    }

    fn process_chunk(&mut self, chunk: &[f32]) -> PipelineVadEvent {
        if chunk.is_empty() {
            return PipelineVadEvent::Silence { prob: 0.0 };
        }
        let mean_sq = chunk.iter().map(|&s| s * s).sum::<f32>() / chunk.len() as f32;
        let rms = mean_sq.sqrt();

        if !self.in_speech {
            if rms >= Self::SPEECH_RMS_THRESHOLD {
                self.in_speech = true;
                self.speech_samples = chunk.len();
                self.silence_samples = 0;
                self.active_audio.clear();
                self.active_audio.extend_from_slice(chunk);
                PipelineVadEvent::SpeechStart {
                    prob: rms.min(1.0),
                    audio: chunk.to_vec(),
                }
            } else {
                PipelineVadEvent::Silence { prob: 0.0 }
            }
        } else {
            self.active_audio.extend_from_slice(chunk);
            if rms < Self::SILENCE_RMS_THRESHOLD {
                self.silence_samples += chunk.len();
                if self.silence_samples >= Self::HANGOVER_SAMPLES {
                    let duration = self.speech_samples;
                    let audio = std::mem::take(&mut self.active_audio);
                    self.reset();
                    if duration < Self::MIN_SPEECH_SAMPLES {
                        PipelineVadEvent::SpeechCancel {
                            duration_samples: duration,
                        }
                    } else {
                        PipelineVadEvent::SpeechEnd {
                            audio,
                            start_sample: 0,
                            end_sample: duration,
                        }
                    }
                } else {
                    PipelineVadEvent::SpeechChunk { prob: rms.min(1.0) }
                }
            } else {
                self.silence_samples = 0;
                self.speech_samples += chunk.len();
                PipelineVadEvent::SpeechChunk { prob: rms.min(1.0) }
            }
        }
    }
}

/// Rust-owned voice capture pipeline combining causal live denoising, Silero VAD,
/// untouched 8s turn ring buffering, Smart Turn v3 turn-end prediction, TTS echo locking,
/// mid-run `StopCommandOnly` guarding, and `TraceEvent::VoiceEvent` observability.
pub struct VoiceCapturePipeline {
    #[cfg(feature = "plugin-voice")]
    denoiser: Option<axp_cu_plugin_voice::StreamingDenoiser>,
    #[cfg(feature = "plugin-voice-vad")]
    vad_gate: Option<axp_cu_plugin_voice::StreamingVadGate>,
    energy_fallback: EnergyVadFallback,
    vad_pending: VecDeque<f32>,
    raw_ring: RawTurnRing,
    idle_preroll: VecDeque<f32>,
    waiting_preroll: VecDeque<f32>,
    state: PipelineCaptureState,
    waiting_started_at: Option<Instant>,
    pending_asr_pcm: Option<Arc<[f32]>>,
    listen_mode: VoiceListenMode,
    output_state: VoiceOutputState,
    last_tts_text: Option<String>,
    last_stop_check_at: Option<Instant>,
    last_stop_audio_hash: Option<u64>,
    streaming_stop_check_enabled: bool,
    smart_turn_enabled: bool,
    predictor: Arc<dyn TurnEndPredictor>,
    trace_bus: Option<TraceBus>,
    peak_vad_prob: f32,
    voiced_samples: usize,
    last_st_prob: Option<f32>,
    had_speech_cancel: bool,
    used_energy_fallback: bool,
    speculation_onset_enabled: bool,
    speculation_partial_enabled: bool,
    partial_interval_ms: u64,
    last_onset_emitted_at: Option<Instant>,
    speech_started_at: Option<Instant>,
    last_partial_emitted_at: Option<Instant>,
    partial_seq: u64,
    partials_this_turn: u8,
}

impl VoiceCapturePipeline {
    /// Creates a new [`VoiceCapturePipeline`] backed by `SharedSmartTurn`.
    ///
    /// Pass `vad_model_path = None` to auto-resolve via [`crate::vad_gate::default_vad_model_path`].
    pub fn new(
        vad_model_path: Option<&Path>,
        smart_turn: SharedSmartTurn,
        trace_bus: Option<TraceBus>,
    ) -> Self {
        Self::with_predictor(vad_model_path, Arc::new(smart_turn), trace_bus)
    }

    /// Creates a new [`VoiceCapturePipeline`] with a custom [`TurnEndPredictor`] (e.g. for tests).
    pub fn with_predictor(
        vad_model_path: Option<&Path>,
        predictor: Arc<dyn TurnEndPredictor>,
        trace_bus: Option<TraceBus>,
    ) -> Self {
        #[cfg(feature = "plugin-voice")]
        let denoiser = axp_cu_plugin_voice::StreamingDenoiser::new(
            VOICE_SAMPLE_RATE,
            axp_cu_plugin_voice::StreamingDenoiserOptions::default(),
        )
        .ok();

        #[cfg(feature = "plugin-voice-vad")]
        let vad_gate = vad_model_path
            .map(Path::to_path_buf)
            .or_else(crate::vad_gate::default_vad_model_path)
            .and_then(|p| axp_cu_plugin_voice::StreamingVadGate::from_dir(&p).ok());

        #[cfg(not(feature = "plugin-voice-vad"))]
        let _ = vad_model_path;

        Self {
            #[cfg(feature = "plugin-voice")]
            denoiser,
            #[cfg(feature = "plugin-voice-vad")]
            vad_gate,
            energy_fallback: EnergyVadFallback::default(),
            vad_pending: VecDeque::with_capacity(2048),
            raw_ring: RawTurnRing::default(),
            idle_preroll: VecDeque::with_capacity(IDLE_PREROLL_MAX_SAMPLES),
            waiting_preroll: VecDeque::with_capacity(WAITING_PREROLL_MAX_SAMPLES),
            state: PipelineCaptureState::Idle,
            waiting_started_at: None,
            pending_asr_pcm: None,
            listen_mode: VoiceListenMode::Full,
            output_state: VoiceOutputState::Silent,
            last_tts_text: None,
            last_stop_check_at: None,
            last_stop_audio_hash: None,
            streaming_stop_check_enabled: false,
            smart_turn_enabled: true,
            predictor,
            trace_bus,
            peak_vad_prob: 0.0,
            voiced_samples: 0,
            last_st_prob: None,
            had_speech_cancel: false,
            used_energy_fallback: false,
            speculation_onset_enabled: false,
            speculation_partial_enabled: false,
            partial_interval_ms: 320,
            last_onset_emitted_at: None,
            speech_started_at: None,
            last_partial_emitted_at: None,
            partial_seq: 0,
            partials_this_turn: 0,
        }
    }

    /// Enables or disables `VoiceTurnAction::SpeechOnset` emission (default `false`).
    pub fn set_speculation_onset_enabled(&mut self, enabled: bool) {
        self.speculation_onset_enabled = enabled;
    }

    /// Enables or disables `VoiceTurnAction::PartialAudio` emission (default `false`).
    pub fn set_speculation_partial_enabled(&mut self, enabled: bool) {
        self.speculation_partial_enabled = enabled;
    }

    /// Enables or disables non-destructive mid-utterance `CheckStopCommand` emission on
    /// `SpeechChunk` events while in [`VoiceListenMode::StopCommandOnly`] (default `false`).
    pub fn set_streaming_stop_check_enabled(&mut self, enabled: bool) {
        self.streaming_stop_check_enabled = enabled;
    }

    /// Sets the minimum interval between consecutive `PartialAudio` snapshots in milliseconds.
    pub fn set_partial_interval_ms(&mut self, interval_ms: u64) {
        self.partial_interval_ms = interval_ms;
    }

    fn reset_turn_metrics(&mut self) {
        self.peak_vad_prob = 0.0;
        self.voiced_samples = 0;
        self.last_st_prob = None;
        self.had_speech_cancel = false;
        self.used_energy_fallback = false;
        self.speech_started_at = None;
        self.last_partial_emitted_at = None;
        self.partials_this_turn = 0;
    }

    fn voiced_ms(&self) -> u64 {
        (self.voiced_samples as u64).saturating_mul(1000) / u64::from(VOICE_SAMPLE_RATE)
    }

    fn should_drop_low_conf_timeout(&self) -> bool {
        !self.used_energy_fallback
            && self.listen_mode == VoiceListenMode::Full
            && (self.voiced_ms() < 1600 || self.had_speech_cancel)
            && ((self.peak_vad_prob < 0.78 && self.last_st_prob.unwrap_or(1.0) < 0.45)
                || (self.peak_vad_prob < 0.72 && self.last_st_prob.unwrap_or(1.0) < 0.10))
    }

    fn should_drop_short_burst(&self) -> bool {
        !self.used_energy_fallback
            && self.listen_mode == VoiceListenMode::Full
            && self.voiced_ms() < 900
            && self.peak_vad_prob < 0.72
    }

    fn drop_turn_to_idle(&mut self, stage: &str, event: &str, detail: Option<String>) {
        self.emit_voice_event(stage, event, detail, None);
        self.raw_ring.clear();
        self.waiting_preroll.clear();
        self.waiting_started_at = None;
        self.state = PipelineCaptureState::Idle;
        self.reset_turn_metrics();
    }

    /// Enables or disables SmartTurn end-of-turn prediction on `SpeechEnd`.
    /// When `false`, turns finalize immediately on VAD `SpeechEnd`.
    pub fn set_smart_turn_enabled(&mut self, enabled: bool) {
        self.smart_turn_enabled = enabled;
    }

    /// Returns whether SmartTurn end-of-turn prediction is enabled.
    pub fn smart_turn_enabled(&self) -> bool {
        self.smart_turn_enabled
    }

    /// Returns `true` when Silero `StreamingVadGate` is loaded and active.
    pub fn has_silero_vad(&self) -> bool {
        #[cfg(feature = "plugin-voice-vad")]
        {
            self.vad_gate.is_some()
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            false
        }
    }

    /// Returns the expected VAD chunk size in samples (`gate.chunk_samples().max(1)` when active).
    pub fn vad_chunk_samples(&self) -> usize {
        #[cfg(feature = "plugin-voice-vad")]
        {
            self.vad_gate
                .as_ref()
                .map(|g| g.chunk_samples().max(1))
                .unwrap_or(DEFAULT_VAD_CHUNK_SAMPLES)
        }
        #[cfg(not(feature = "plugin-voice-vad"))]
        {
            DEFAULT_VAD_CHUNK_SAMPLES
        }
    }

    /// Returns the current capture state (`Idle`, `Collecting`, or `WaitingMore`).
    pub fn capture_state(&self) -> PipelineCaptureState {
        self.state
    }

    /// Returns the current sample count in the raw turn ring buffer.
    pub fn raw_ring_len(&self) -> usize {
        self.raw_ring.len()
    }

    /// Returns a snapshot of the untouched raw turn ring buffer.
    pub fn raw_ring_samples(&self) -> Vec<f32> {
        self.raw_ring.to_vec()
    }

    /// Updates the active listening mode (`Full`, `StopCommandOnly`, `ConfirmOnly`, `AskUserReply`).
    pub fn set_listen_mode(&mut self, mode: VoiceListenMode) {
        if self.listen_mode == VoiceListenMode::StopCommandOnly
            && mode != VoiceListenMode::StopCommandOnly
        {
            self.last_stop_audio_hash = None;
        }
        self.listen_mode = mode;
        if mode == VoiceListenMode::StopCommandOnly
            && self.state == PipelineCaptureState::WaitingMore
        {
            self.raw_ring.clear();
            self.waiting_preroll.clear();
            self.waiting_started_at = None;
            self.pending_asr_pcm = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
        }
    }

    /// Immediately clears active TTS output locking on fast acoustic barge-in (`<100ms`),
    /// decoupling TTS mute from spoken task-stop detection.
    ///
    /// Returns `true` if TTS playback or cooldown lock was active and cleared.
    pub fn notify_acoustic_barge_in(&mut self, _now: Instant) -> bool {
        if matches!(self.output_state, VoiceOutputState::Silent) {
            return false;
        }
        self.output_state = VoiceOutputState::Silent;
        self.last_tts_text = None;
        self.emit_voice_event("voice_lock", "tts_muted_barge_in", None, None);
        true
    }

    /// Returns the active listening mode.
    pub fn listen_mode(&self) -> VoiceListenMode {
        self.listen_mode
    }

    /// Marks TTS playback as active and records the spoken text for acoustic echo filtering.
    pub fn set_output_speaking(&mut self, tts_text: Option<String>) {
        self.output_state = VoiceOutputState::Speaking;
        self.last_tts_text = tts_text
            .map(|t| normalize_phrase(&t))
            .filter(|t| !t.is_empty());
    }

    /// Marks TTS playback as finished and starts the `1500ms` post-TTS echo cooldown window.
    pub fn set_output_finished(&mut self) {
        self.set_output_finished_at(Instant::now());
    }

    /// Deterministic variant of [`Self::set_output_finished`].
    pub fn set_output_finished_at(&mut self, now: Instant) {
        self.output_state =
            VoiceOutputState::CooldownUntil(now + Duration::from_millis(TTS_COOLDOWN_MS));
    }

    /// Clears TTS output state back to [`VoiceOutputState::Silent`].
    pub fn set_output_silent(&mut self) {
        self.output_state = VoiceOutputState::Silent;
        self.last_tts_text = None;
    }

    /// Returns the current TTS output state.
    pub fn output_state(&self) -> &VoiceOutputState {
        &self.output_state
    }

    /// Returns the normalized text of the most recent TTS utterance, if any.
    pub fn last_tts_text(&self) -> Option<&str> {
        self.last_tts_text.as_deref()
    }

    /// Returns `true` if `now` falls inside active TTS playback or the `1500ms` post-TTS cooldown.
    pub fn is_tts_locked_at(&mut self, now: Instant) -> bool {
        match self.output_state {
            VoiceOutputState::Silent => false,
            VoiceOutputState::Speaking => true,
            VoiceOutputState::CooldownUntil(until) => {
                if now < until {
                    true
                } else {
                    self.output_state = VoiceOutputState::Silent;
                    false
                }
            }
        }
    }

    /// Checks whether a transcript matches the most recent TTS utterance (echo leakage check).
    pub fn is_tts_echo(&self, transcript: &str) -> bool {
        let Some(tts) = self.last_tts_text.as_deref() else {
            return false;
        };
        let norm = normalize_phrase(transcript);
        if norm.len() < 4 || tts.len() < 4 {
            return false;
        }
        tts == norm
            || (norm.len() >= 8 && tts.contains(&norm))
            || (tts.len() >= 8 && norm.contains(tts))
    }

    /// Checks [`Self::is_tts_echo`] and emits `TraceEvent::VoiceEvent` (`stage="voice_lock"`,
    /// `outcome="dropped_tts_echo"`) when matched.
    pub fn check_tts_echo(&self, transcript: &str) -> bool {
        if self.is_tts_echo(transcript) {
            self.emit_voice_event(
                "voice_lock",
                "dropped_tts_echo",
                Some(crate::safety::sanitize_untrusted_text(transcript, 120)),
                None,
            );
            true
        } else {
            false
        }
    }

    /// Emits a `TraceEvent::VoiceEvent` for the `"stt"` stage.
    pub fn record_stt_outcome(
        &self,
        outcome: &str,
        detail: Option<String>,
        latency_ms: Option<u64>,
    ) {
        self.emit_voice_event("stt", outcome, detail, latency_ms);
    }

    /// Emits a `TraceEvent::VoiceEvent` for the `"voice_command"` stage.
    pub fn record_voice_command(&self, outcome: &str, detail: Option<String>) {
        self.emit_voice_event("voice_command", outcome, detail, None);
    }

    /// Records the result of a mid-run `StopCommandOnly` STT check, emitting either
    /// `voice_command` / `stop_triggered` or `running_guard` / `dropped_non_stop`.
    pub fn record_stop_check_result(&self, transcript: &str, matched: bool) {
        let detail = Some(crate::safety::sanitize_untrusted_text(transcript, 120));
        if matched {
            self.emit_voice_event("voice_command", "stop_triggered", detail, None);
        } else {
            self.emit_voice_event("running_guard", "dropped_non_stop", detail, None);
        }
    }

    /// Resets capture buffers, VAD state, and `WaitingMore` timer while preserving
    /// listen mode and TTS output state.
    pub fn reset(&mut self) {
        self.vad_pending.clear();
        self.raw_ring.clear();
        self.idle_preroll.clear();
        self.waiting_preroll.clear();
        self.state = PipelineCaptureState::Idle;
        self.waiting_started_at = None;
        self.pending_asr_pcm = None;
        self.reset_turn_metrics();
        self.energy_fallback.reset();
        #[cfg(feature = "plugin-voice-vad")]
        if let Some(gate) = self.vad_gate.as_mut() {
            let _ = gate.reset();
        }
    }

    fn emit_voice_event(
        &self,
        stage: &str,
        outcome: &str,
        detail: Option<String>,
        latency_ms: Option<u64>,
    ) {
        if let Some(bus) = self.trace_bus.as_ref() {
            bus.emit(TraceEvent::VoiceEvent {
                stage: stage.to_string(),
                outcome: outcome.to_string(),
                detail,
                latency_ms,
                timestamp_ms: now_timestamp_ms(),
            });
        }
    }

    /// Feeds 16 kHz mono `f32` PCM samples into the live denoiser -> VAD -> Smart Turn pipeline.
    pub fn push_pcm_16k(&mut self, samples: &[f32]) -> Vec<VoiceTurnAction> {
        self.push_pcm_16k_at(samples, Instant::now())
    }

    /// Feeds 16 kHz mono little-endian `i16` PCM bytes into the pipeline.
    pub fn push_pcm_i16_le(&mut self, pcm16_le: &[u8]) -> Vec<VoiceTurnAction> {
        let mut samples = Vec::with_capacity(pcm16_le.len() / 2);
        for &[lo, hi] in pcm16_le.as_chunks::<2>().0 {
            let s = i16::from_le_bytes([lo, hi]);
            samples.push(f32::from(s) / 32768.0);
        }
        self.push_pcm_16k(&samples)
    }

    /// Deterministic variant of [`Self::push_pcm_16k`] accepting an explicit [`Instant`].
    pub fn push_pcm_16k_at(&mut self, samples: &[f32], now: Instant) -> Vec<VoiceTurnAction> {
        let mut actions = Vec::new();
        if let Some(action) = self.poll_timeout_at(now) {
            actions.push(action);
        }
        if samples.is_empty() {
            return actions;
        }

        match self.state {
            PipelineCaptureState::Collecting => self.raw_ring.push(samples),
            PipelineCaptureState::WaitingMore => {
                push_bounded(
                    &mut self.waiting_preroll,
                    samples,
                    WAITING_PREROLL_MAX_SAMPLES,
                );
            }
            PipelineCaptureState::Idle => {
                push_bounded(&mut self.idle_preroll, samples, IDLE_PREROLL_MAX_SAMPLES);
            }
        }

        #[cfg(feature = "plugin-voice")]
        let vad_input = if let Some(denoiser) = self.denoiser.as_mut() {
            let denoised = denoiser.process_chunk(samples);
            if denoised.iter().all(|s| s.is_finite()) {
                denoised
            } else {
                samples.to_vec()
            }
        } else {
            samples.to_vec()
        };
        #[cfg(not(feature = "plugin-voice"))]
        let vad_input = samples.to_vec();

        self.vad_pending.extend(vad_input);
        let chunk_samples = self.vad_chunk_samples();

        while self.vad_pending.len() >= chunk_samples {
            let frame: Vec<f32> = self.vad_pending.drain(..chunk_samples).collect();
            let event = self.step_vad_chunk(&frame);
            if let Some(action) = self.handle_vad_event_at(event, now) {
                actions.push(action);
            }
        }

        // Same-batch suppression: never emit PartialAudio alongside a terminal turn action.
        let has_terminal = actions.iter().any(|a| {
            matches!(
                a,
                VoiceTurnAction::Transcribe { .. } | VoiceTurnAction::CheckStopCommand { .. }
            )
        });
        if has_terminal {
            actions.retain(|a| !matches!(a, VoiceTurnAction::PartialAudio { .. }));
        }

        actions
    }

    fn step_vad_chunk(&mut self, frame: &[f32]) -> PipelineVadEvent {
        let ev = {
            #[cfg(feature = "plugin-voice-vad")]
            if let Some(gate) = self.vad_gate.as_mut() {
                self.used_energy_fallback = false;
                match gate.process_chunk(frame) {
                    Ok(ev) => PipelineVadEvent::from(ev),
                    Err(_) => PipelineVadEvent::Silence { prob: 0.0 },
                }
            } else {
                self.used_energy_fallback = true;
                self.energy_fallback.process_chunk(frame)
            }
            #[cfg(not(feature = "plugin-voice-vad"))]
            {
                self.used_energy_fallback = true;
                self.energy_fallback.process_chunk(frame)
            }
        };
        match &ev {
            PipelineVadEvent::SpeechStart { prob, .. } | PipelineVadEvent::SpeechChunk { prob }
                if *prob >= 0.35 =>
            {
                self.voiced_samples = self.voiced_samples.saturating_add(self.vad_chunk_samples());
            }
            _ => {}
        }
        ev
    }

    /// Processes a synthetic or external [`PipelineVadEvent`] alongside its raw 16 kHz PCM slice.
    ///
    /// Useful for deterministic unit tests and callers driving VAD externally.
    pub fn process_vad_event_with_raw_at(
        &mut self,
        event: PipelineVadEvent,
        raw_samples: &[f32],
        now: Instant,
    ) -> Option<VoiceTurnAction> {
        self.used_energy_fallback = false;
        if let Some(timeout_action) = self.poll_timeout_at(now) {
            return Some(timeout_action);
        }
        if matches!(event, PipelineVadEvent::SpeechStart { .. }) {
            let action = self.handle_vad_event_at(event, now);
            if !raw_samples.is_empty() && self.state == PipelineCaptureState::Collecting {
                self.raw_ring.push(raw_samples);
                self.voiced_samples = self.voiced_samples.saturating_add(raw_samples.len());
            }
            return action;
        }
        if !raw_samples.is_empty() {
            match self.state {
                PipelineCaptureState::Collecting => {
                    self.raw_ring.push(raw_samples);
                    self.voiced_samples = self.voiced_samples.saturating_add(raw_samples.len());
                }
                PipelineCaptureState::WaitingMore => {
                    push_bounded(
                        &mut self.waiting_preroll,
                        raw_samples,
                        WAITING_PREROLL_MAX_SAMPLES,
                    );
                }
                PipelineCaptureState::Idle => {
                    push_bounded(
                        &mut self.idle_preroll,
                        raw_samples,
                        IDLE_PREROLL_MAX_SAMPLES,
                    );
                }
            }
        }
        if let PipelineVadEvent::SpeechEnd {
            start_sample,
            end_sample,
            ..
        } = &event
            && self.voiced_samples == 0
        {
            self.voiced_samples = end_sample.saturating_sub(*start_sample);
        }
        self.handle_vad_event_at(event, now)
    }

    /// Checks whether a pending `WaitingMore` pause has elapsed `>= 1800ms` and finalizes the turn.
    pub fn poll_timeout_at(&mut self, now: Instant) -> Option<VoiceTurnAction> {
        if self.state != PipelineCaptureState::WaitingMore {
            return None;
        }
        if self.is_tts_locked_at(now) {
            self.raw_ring.clear();
            self.waiting_preroll.clear();
            self.waiting_started_at = None;
            self.pending_asr_pcm = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
            return None;
        }
        let started = self.waiting_started_at?;
        let waited_ms = now.saturating_duration_since(started).as_millis() as u64;
        if waited_ms < SMART_TURN_MAX_WAIT_MS {
            return None;
        }
        if self.listen_mode == VoiceListenMode::StopCommandOnly {
            return self.check_stop_command_from_ring(now);
        }
        if self.should_drop_low_conf_timeout() {
            self.drop_turn_to_idle(
                "smart_turn",
                "dropped_low_conf_timeout",
                Some(format!(
                    "waited_ms={waited_ms} peak_vad={:.3} st_prob={:.3} voiced_ms={}",
                    self.peak_vad_prob,
                    self.last_st_prob.unwrap_or(1.0),
                    self.voiced_ms()
                )),
            );
            return None;
        }
        self.emit_voice_event(
            "smart_turn",
            "timeout_complete",
            Some(format!("waited_ms={waited_ms}")),
            None,
        );
        self.finalize_transcribe_from_ring()
    }

    fn handle_vad_event_at(
        &mut self,
        event: PipelineVadEvent,
        now: Instant,
    ) -> Option<VoiceTurnAction> {
        match event {
            PipelineVadEvent::Silence { .. } => None,
            PipelineVadEvent::SpeechChunk { prob } => {
                self.peak_vad_prob = self.peak_vad_prob.max(prob);
                if self.streaming_stop_check_enabled
                    && self.listen_mode == VoiceListenMode::StopCommandOnly
                    && !self.is_tts_locked_at(now)
                    && self.raw_ring.len() >= STOP_STREAMING_MIN_SAMPLES
                {
                    return self.try_emit_stop_check(now, false);
                }
                if self.speculation_partial_enabled
                    && self.listen_mode == VoiceListenMode::Full
                    && !self.is_tts_locked_at(now)
                    && self.partials_this_turn < 4
                    && let Some(started_at) = self.speech_started_at
                {
                    let elapsed_ms = now.saturating_duration_since(started_at).as_millis() as u64;
                    let interval_ok = self.last_partial_emitted_at.is_none_or(|prev| {
                        now.saturating_duration_since(prev)
                            >= Duration::from_millis(self.partial_interval_ms)
                    });
                    if elapsed_ms >= 480 && interval_ok && !self.raw_ring.is_empty() {
                        self.last_partial_emitted_at = Some(now);
                        self.partials_this_turn = self.partials_this_turn.saturating_add(1);
                        self.partial_seq = self.partial_seq.saturating_add(1);
                        return Some(VoiceTurnAction::PartialAudio {
                            pcm_16k: Arc::from(self.raw_ring.to_vec()),
                            elapsed_ms,
                            seq: self.partial_seq,
                        });
                    }
                }
                None
            }
            PipelineVadEvent::SpeechStart { prob, .. } => {
                let resumed = self.state == PipelineCaptureState::WaitingMore;
                if resumed {
                    self.raw_ring.unfreeze();
                    self.pending_asr_pcm = None;
                    self.last_st_prob = None;
                    if !self.waiting_preroll.is_empty() {
                        let preroll: Vec<f32> = self.waiting_preroll.drain(..).collect();
                        self.raw_ring.push(&preroll);
                    }
                } else if self.state == PipelineCaptureState::Idle {
                    self.raw_ring.clear();
                    self.waiting_started_at = None;
                    self.peak_vad_prob = 0.0;
                    self.last_st_prob = None;
                    self.had_speech_cancel = false;
                    self.speech_started_at = Some(now);
                    self.last_partial_emitted_at = None;
                    self.partials_this_turn = 0;
                    if !self.idle_preroll.is_empty() {
                        let preroll: Vec<f32> = self.idle_preroll.drain(..).collect();
                        self.raw_ring.push(&preroll);
                    }
                }
                self.peak_vad_prob = self.peak_vad_prob.max(prob);
                self.state = PipelineCaptureState::Collecting;
                self.emit_voice_event(
                    "vad",
                    if resumed {
                        "speech_resumed"
                    } else {
                        "speech_start"
                    },
                    Some(format!("prob={prob:.3}")),
                    None,
                );
                if self.speculation_onset_enabled
                    && !resumed
                    && self.listen_mode == VoiceListenMode::Full
                    && !self.is_tts_locked_at(now)
                    && self.last_onset_emitted_at.is_none_or(|prev| {
                        now.saturating_duration_since(prev) >= Duration::from_millis(500)
                    })
                {
                    self.last_onset_emitted_at = Some(now);
                    return Some(VoiceTurnAction::SpeechOnset);
                }
                None
            }
            PipelineVadEvent::SpeechCancel { duration_samples } => {
                self.had_speech_cancel = true;
                self.emit_voice_event(
                    "vad",
                    "speech_cancel",
                    Some(format!("duration_samples={duration_samples}")),
                    None,
                );
                if self.waiting_started_at.is_some() {
                    self.raw_ring.freeze();
                    self.state = PipelineCaptureState::WaitingMore;
                } else {
                    self.raw_ring.clear();
                    self.state = PipelineCaptureState::Idle;
                    self.reset_turn_metrics();
                }
                None
            }
            PipelineVadEvent::SpeechEnd { audio, .. } => {
                if self.raw_ring.is_empty() && !audio.is_empty() {
                    self.raw_ring.push(&audio);
                }
                let raw_len = self.raw_ring.len();
                self.emit_voice_event(
                    "vad",
                    "speech_end",
                    Some(format!("samples={raw_len}")),
                    None,
                );
                self.handle_speech_end_at(now)
            }
        }
    }

    fn handle_speech_end_at(&mut self, now: Instant) -> Option<VoiceTurnAction> {
        if self.is_tts_locked_at(now) {
            let reason = match self.output_state {
                VoiceOutputState::Speaking => "tts_speaking".to_string(),
                VoiceOutputState::CooldownUntil(until) => {
                    let rem_ms = until.saturating_duration_since(now).as_millis();
                    format!("remaining_ms={rem_ms}")
                }
                VoiceOutputState::Silent => String::new(),
            };
            self.emit_voice_event("voice_lock", "dropped_tts_cooldown", Some(reason), None);
            self.raw_ring.clear();
            self.waiting_preroll.clear();
            self.waiting_started_at = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
            return None;
        }

        if self.listen_mode == VoiceListenMode::StopCommandOnly {
            return self.check_stop_command_from_ring(now);
        }

        let raw_turn = self.raw_ring.to_vec();
        if raw_turn.is_empty() {
            self.raw_ring.clear();
            self.waiting_started_at = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
            return None;
        }

        let (turn_pcm, asr_pcm) = preprocess_voxr_enhance(&raw_turn);
        if !self.smart_turn_enabled {
            if self.should_drop_short_burst() {
                self.drop_turn_to_idle(
                    "vad",
                    "dropped_low_conf_short",
                    Some(format!(
                        "voiced_ms={} peak_vad={:.3}",
                        self.voiced_ms(),
                        self.peak_vad_prob
                    )),
                );
                return None;
            }
            self.raw_ring.clear();
            self.waiting_preroll.clear();
            self.waiting_started_at = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
            return if asr_pcm.is_empty() {
                None
            } else {
                Some(VoiceTurnAction::Transcribe {
                    pcm_16k: trim_utterance_for_asr(asr_pcm, VOICE_SAMPLE_RATE),
                    mode: self.listen_mode,
                })
            };
        }
        let st_started = Instant::now();
        let (prediction, warning) = self.predictor.predict_turn_end(&turn_pcm);
        let st_latency_ms = st_started.elapsed().as_millis() as u64;

        if let Some(warn) = warning {
            self.emit_voice_event(
                "smart_turn",
                "fallback_error",
                Some(warn),
                Some(st_latency_ms),
            );
        }

        if let Some(pred) = prediction {
            self.last_st_prob = Some(pred.probability);
            let waited_ms = self
                .waiting_started_at
                .map_or(0, |s| now.saturating_duration_since(s).as_millis() as u64);
            if !pred.complete && waited_ms < SMART_TURN_MAX_WAIT_MS {
                if self.waiting_started_at.is_none() {
                    self.waiting_started_at = Some(now);
                }
                self.raw_ring.freeze();
                self.waiting_preroll.clear();
                self.pending_asr_pcm = Some(asr_pcm);
                self.state = PipelineCaptureState::WaitingMore;
                self.emit_voice_event(
                    "smart_turn",
                    "waiting_more",
                    Some(format!(
                        "prob={:.3} waited_ms={waited_ms}",
                        pred.probability
                    )),
                    Some(st_latency_ms),
                );
                return None;
            }

            if !pred.complete && self.should_drop_low_conf_timeout() {
                self.drop_turn_to_idle(
                    "smart_turn",
                    "dropped_low_conf_timeout",
                    Some(format!(
                        "waited_ms={waited_ms} peak_vad={:.3} st_prob={:.3} voiced_ms={}",
                        self.peak_vad_prob,
                        pred.probability,
                        self.voiced_ms()
                    )),
                );
                return None;
            }

            let outcome = if pred.complete {
                "complete"
            } else {
                "timeout_forced"
            };
            self.emit_voice_event(
                "smart_turn",
                outcome,
                Some(format!(
                    "prob={:.3} waited_ms={waited_ms}",
                    pred.probability
                )),
                Some(st_latency_ms),
            );
        } else {
            self.emit_voice_event("smart_turn", "bypassed_unavailable", None, None);
        }

        if self.should_drop_short_burst() {
            self.drop_turn_to_idle(
                "vad",
                "dropped_low_conf_short",
                Some(format!(
                    "voiced_ms={} peak_vad={:.3}",
                    self.voiced_ms(),
                    self.peak_vad_prob
                )),
            );
            return None;
        }

        self.raw_ring.clear();
        self.waiting_preroll.clear();
        self.waiting_started_at = None;
        self.state = PipelineCaptureState::Idle;
        self.reset_turn_metrics();
        Some(VoiceTurnAction::Transcribe {
            pcm_16k: trim_utterance_for_asr(asr_pcm, VOICE_SAMPLE_RATE),
            mode: self.listen_mode,
        })
    }

    fn check_stop_command_from_ring(&mut self, now: Instant) -> Option<VoiceTurnAction> {
        self.try_emit_stop_check(now, true)
    }

    fn try_emit_stop_check(&mut self, now: Instant, clear_ring: bool) -> Option<VoiceTurnAction> {
        let clip = self.raw_ring.trailing(STOP_COMMAND_MAX_SAMPLES);
        if clear_ring {
            self.raw_ring.clear();
            self.waiting_preroll.clear();
            self.waiting_started_at = None;
            self.pending_asr_pcm = None;
            self.state = PipelineCaptureState::Idle;
            self.reset_turn_metrics();
        }

        if clip.is_empty() {
            return None;
        }
        let elapsed = self
            .last_stop_check_at
            .map(|prev| now.saturating_duration_since(prev));
        if let Some(elapsed) = elapsed
            && elapsed < Duration::from_millis(STOP_CHECK_RATE_LIMIT_MS)
        {
            self.emit_voice_event(
                "running_guard",
                "rate_limited",
                Some(format!("elapsed_ms={}", elapsed.as_millis())),
                None,
            );
            return None;
        }
        let clip_hash = hash_stop_audio_window(&clip);
        if self.last_stop_audio_hash == Some(clip_hash)
            && elapsed.is_some_and(|e| e < Duration::from_millis(STOP_CHECK_DEDUP_WINDOW_MS))
        {
            self.emit_voice_event(
                "running_guard",
                "deduplicated",
                Some(format!("samples={}", clip.len())),
                None,
            );
            return None;
        }
        self.last_stop_check_at = Some(now);
        self.last_stop_audio_hash = Some(clip_hash);
        self.emit_voice_event(
            "running_guard",
            "stop_check_queued",
            Some(format!("samples={}", clip.len())),
            None,
        );
        Some(VoiceTurnAction::CheckStopCommand { pcm_16k: clip })
    }

    fn finalize_transcribe_from_ring(&mut self) -> Option<VoiceTurnAction> {
        if self.should_drop_short_burst() {
            self.pending_asr_pcm = None;
            self.drop_turn_to_idle(
                "vad",
                "dropped_low_conf_short",
                Some(format!(
                    "voiced_ms={} peak_vad={:.3}",
                    self.voiced_ms(),
                    self.peak_vad_prob
                )),
            );
            return None;
        }
        let cached_asr = self.pending_asr_pcm.take();
        let raw_turn = if cached_asr.is_none() {
            Some(self.raw_ring.to_vec())
        } else {
            None
        };
        self.raw_ring.clear();
        self.waiting_preroll.clear();
        self.waiting_started_at = None;
        self.state = PipelineCaptureState::Idle;
        self.reset_turn_metrics();
        let asr_pcm = if let Some(pcm) = cached_asr {
            pcm
        } else {
            let raw = raw_turn?;
            if raw.is_empty() {
                return None;
            }
            preprocess_voxr_enhance(&raw).1
        };
        if asr_pcm.is_empty() {
            return None;
        }
        Some(VoiceTurnAction::Transcribe {
            pcm_16k: trim_utterance_for_asr(asr_pcm, VOICE_SAMPLE_RATE),
            mode: self.listen_mode,
        })
    }
}

fn hash_stop_audio_window(pcm: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let step = (pcm.len() / 512).max(1);
    for &sample in pcm.iter().step_by(step) {
        let q = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        for b in q.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash ^= pcm.len() as u64;
    hash.wrapping_mul(0x0100_0000_01b3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct ScriptedPredictor {
        outcomes: Mutex<VecDeque<(Option<SmartTurnPrediction>, Option<String>)>>,
    }

    impl ScriptedPredictor {
        fn new(items: Vec<(Option<SmartTurnPrediction>, Option<String>)>) -> Self {
            Self {
                outcomes: Mutex::new(items.into()),
            }
        }
    }

    impl TurnEndPredictor for ScriptedPredictor {
        fn predict_turn_end(
            &self,
            _pcm_16k_mono: &[f32],
        ) -> (Option<SmartTurnPrediction>, Option<String>) {
            let mut guard = self
                .outcomes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.pop_front().unwrap_or((None, None))
        }
    }

    fn collect_events(rx: &mut tokio::sync::broadcast::Receiver<TraceEvent>) -> Vec<TraceEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    #[test]
    fn strict_stop_command_matches_only_approved_phrases() {
        assert!(is_strict_stop_command("stop"));
        assert!(is_strict_stop_command("Stop!"));
        assert!(is_strict_stop_command("  cancel  "));
        assert!(is_strict_stop_command("Stop now."));
        assert!(is_strict_stop_command("gliderun stop"));
        assert!(is_strict_stop_command("Hey, Gliderun, stop!"));

        assert!(!is_strict_stop_command("please stop"));
        assert!(!is_strict_stop_command("stop the video"));
        assert!(!is_strict_stop_command("don't stop now"));
        assert!(!is_strict_stop_command("cancel my subscription"));
        assert!(!is_strict_stop_command(""));
    }

    #[test]
    fn stop_command_only_caps_at_2s_and_enforces_rate_limit() {
        let bus = TraceBus::new(64);
        let mut rx = bus.subscribe();
        let predictor = Arc::new(ScriptedPredictor::new(vec![]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, Some(bus));
        pipe.set_listen_mode(VoiceListenMode::StopCommandOnly);

        let t0 = Instant::now();
        let five_secs: Vec<f32> = (0..80_000).map(|i| (i as f32) * 0.00001).collect();

        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechStart {
                    prob: 0.9,
                    audio: vec![]
                },
                &five_secs[..40_000],
                t0,
            )
            .is_none()
        );
        let action1 = pipe
            .process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: vec![],
                    start_sample: 0,
                    end_sample: 80_000,
                },
                &five_secs[40_000..],
                t0 + Duration::from_millis(500),
            )
            .expect("first stop check should queue");

        match action1 {
            VoiceTurnAction::CheckStopCommand { pcm_16k } => {
                assert_eq!(pcm_16k.len(), STOP_COMMAND_MAX_SAMPLES);
                assert_eq!(pcm_16k, five_secs[80_000 - STOP_COMMAND_MAX_SAMPLES..]);
            }
            other => panic!("expected CheckStopCommand, got {other:?}"),
        }

        // 80ms later (< 150ms rate limit) -> must be rate-limited.
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &[0.1f32; 16_000],
            t0 + Duration::from_millis(540),
        );
        let action2 = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: vec![],
                start_sample: 0,
                end_sample: 16_000,
            },
            &[],
            t0 + Duration::from_millis(580),
        );
        assert!(action2.is_none(), "expected rate limit drop within 150ms");

        // 200ms after first stop check with IDENTICAL trailing audio -> deduplicated.
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &five_secs[80_000 - STOP_COMMAND_MAX_SAMPLES..],
            t0 + Duration::from_millis(680),
        );
        let action_dup = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: vec![],
                start_sample: 0,
                end_sample: STOP_COMMAND_MAX_SAMPLES,
            },
            &[],
            t0 + Duration::from_millis(700),
        );
        assert!(
            action_dup.is_none(),
            "identical audio window inside dedup window must be suppressed"
        );

        // 250ms after first stop check with NEW audio -> allowed promptly (<< 1.5s).
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &[0.2f32; 8_000],
            t0 + Duration::from_millis(730),
        );
        let action3 = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: vec![],
                start_sample: 0,
                end_sample: 8_000,
            },
            &[],
            t0 + Duration::from_millis(750),
        );
        assert!(matches!(
            action3,
            Some(VoiceTurnAction::CheckStopCommand { .. })
        ));

        let events = collect_events(&mut rx);
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "running_guard" && outcome == "rate_limited"
        )));
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "running_guard" && outcome == "deduplicated"
        )));
    }

    #[test]
    fn acoustic_barge_in_mutes_tts_without_affecting_stop_command_mode() {
        let bus = TraceBus::new(16);
        let mut rx = bus.subscribe();
        let predictor = Arc::new(ScriptedPredictor::new(vec![]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, Some(bus));
        let t0 = Instant::now();

        assert!(!pipe.notify_acoustic_barge_in(t0));
        pipe.set_output_speaking(Some("Working on it now".to_string()));
        pipe.set_listen_mode(VoiceListenMode::StopCommandOnly);
        assert!(pipe.notify_acoustic_barge_in(t0 + Duration::from_millis(40)));
        assert_eq!(pipe.output_state(), &VoiceOutputState::Silent);
        assert!(pipe.last_tts_text().is_none());
        assert_eq!(pipe.listen_mode(), VoiceListenMode::StopCommandOnly);

        let events = collect_events(&mut rx);
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "voice_lock" && outcome == "tts_muted_barge_in"
        )));
    }

    #[test]
    fn streaming_stop_check_emits_mid_utterance_without_clearing_ring() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        pipe.set_listen_mode(VoiceListenMode::StopCommandOnly);
        pipe.set_streaming_stop_check_enabled(true);
        let t0 = Instant::now();
        let chunk = vec![0.15f32; STOP_STREAMING_MIN_SAMPLES];

        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechStart {
                    prob: 0.9,
                    audio: vec![],
                },
                &chunk,
                t0,
            )
            .is_none()
        );
        let mid = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechChunk { prob: 0.9 },
            &[],
            t0 + Duration::from_millis(260),
        );
        assert!(matches!(
            mid,
            Some(VoiceTurnAction::CheckStopCommand { .. })
        ));
        assert!(pipe.raw_ring_len() >= STOP_STREAMING_MIN_SAMPLES);

        // New audio after >= 150ms triggers another rolling stop check.
        let mid2 = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechChunk { prob: 0.9 },
            &[0.25f32; 3_200],
            t0 + Duration::from_millis(420),
        );
        assert!(matches!(
            mid2,
            Some(VoiceTurnAction::CheckStopCommand { .. })
        ));
    }

    fn sine_wave(len: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / VOICE_SAMPLE_RATE as f32;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
            })
            .collect()
    }

    #[test]
    fn waiting_more_freezes_ring_and_preserves_audio_across_resume() {
        let bus = TraceBus::new(64);
        let mut rx = bus.subscribe();
        let predictor = Arc::new(ScriptedPredictor::new(vec![
            (
                Some(SmartTurnPrediction {
                    probability: 0.25,
                    complete: false,
                }),
                None,
            ),
            (
                Some(SmartTurnPrediction {
                    probability: 0.88,
                    complete: true,
                }),
                None,
            ),
        ]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, Some(bus));

        let t0 = Instant::now();
        // Use AC sine waves so audio survives VoxrEnhance high-pass filtering when `plugin-voice` is unified.
        let part1 = sine_wave(16_000, 440.0, 0.25);
        let silence = vec![0.0f32; 8_000];
        let part2 = sine_wave(16_000, 520.0, 0.25);

        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &part1,
            t0,
        );
        let first_end = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: vec![],
                start_sample: 0,
                end_sample: 16_000,
            },
            &[],
            t0 + Duration::from_millis(500),
        );
        assert!(first_end.is_none());
        assert_eq!(pipe.capture_state(), PipelineCaptureState::WaitingMore);
        assert_eq!(pipe.raw_ring_len(), 16_000);

        // Silence while in WaitingMore must NOT overwrite or pad the frozen ring.
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::Silence { prob: 0.01 },
            &silence,
            t0 + Duration::from_millis(900),
        );
        assert_eq!(pipe.raw_ring_len(), 16_000);

        // Speech resumes: ring unfreezes and appends part2 after part1 (plus small waiting preroll).
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.95,
                audio: vec![],
            },
            &part2,
            t0 + Duration::from_millis(1_100),
        );
        assert_eq!(pipe.capture_state(), PipelineCaptureState::Collecting);
        assert!(pipe.raw_ring_len() >= 32_000);

        let completed = pipe
            .process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: vec![],
                    start_sample: 0,
                    end_sample: 32_000,
                },
                &[],
                t0 + Duration::from_millis(1_600),
            )
            .expect("second SpeechEnd should complete turn");

        match completed {
            VoiceTurnAction::Transcribe { pcm_16k, mode } => {
                assert_eq!(mode, VoiceListenMode::Full);
                assert!(pcm_16k.len() >= 32_000);
            }
            other => panic!("expected Transcribe, got {other:?}"),
        }
        assert_eq!(pipe.raw_ring_len(), 0);
        assert_eq!(pipe.capture_state(), PipelineCaptureState::Idle);

        let events = collect_events(&mut rx);
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "smart_turn" && outcome == "waiting_more"
        )));
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "smart_turn" && outcome == "complete"
        )));
    }

    #[test]
    fn waiting_more_timeout_at_1800ms_finalizes_preserved_audio() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                probability: 0.30,
                complete: false,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        let t0 = Instant::now();
        // Use an AC sine wave so audio survives VoxrEnhance high-pass filtering when `plugin-voice` is unified.
        let part1 = sine_wave(16_000, 440.0, 0.25);

        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &part1,
            t0,
        );
        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: vec![],
                    start_sample: 0,
                    end_sample: 16_000,
                },
                &[],
                t0 + Duration::from_millis(200),
            )
            .is_none()
        );
        assert_eq!(pipe.capture_state(), PipelineCaptureState::WaitingMore);

        // At 1700ms after WaitingMore start -> still waiting.
        assert!(
            pipe.poll_timeout_at(t0 + Duration::from_millis(1_900))
                .is_none()
        );
        // At 1800ms after WaitingMore start -> finalizes preserved turn audio.
        let finalized = pipe
            .poll_timeout_at(t0 + Duration::from_millis(2_000))
            .expect("1800ms timeout must finalize preserved ring");
        assert!(matches!(
            finalized,
            VoiceTurnAction::Transcribe { pcm_16k, .. } if pcm_16k.len() == 16_000
        ));
        assert_eq!(pipe.capture_state(), PipelineCaptureState::Idle);
    }

    #[test]
    fn voice_lock_drops_during_speaking_and_1500ms_cooldown() {
        let bus = TraceBus::new(64);
        let mut rx = bus.subscribe();
        let predictor = Arc::new(ScriptedPredictor::new(vec![]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, Some(bus));
        let t0 = Instant::now();

        pipe.set_output_speaking(Some("Opening your browser now.".to_string()));
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &[0.1f32; 8_000],
            t0,
        );
        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: vec![],
                    start_sample: 0,
                    end_sample: 8_000,
                },
                &[],
                t0 + Duration::from_millis(200),
            )
            .is_none()
        );

        // Finish TTS at t = 300ms -> cooldown until 1800ms.
        pipe.set_output_finished_at(t0 + Duration::from_millis(300));
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &[0.1f32; 8_000],
            t0 + Duration::from_millis(1_000),
        );
        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: vec![],
                    start_sample: 0,
                    end_sample: 8_000,
                },
                &[],
                t0 + Duration::from_millis(1_799),
            )
            .is_none()
        );

        // At t = 1800ms (1500ms post-TTS) -> allowed.
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.9,
                audio: vec![],
            },
            &[0.1f32; 8_000],
            t0 + Duration::from_millis(1_800),
        );
        let accepted = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: vec![],
                start_sample: 0,
                end_sample: 8_000,
            },
            &[],
            t0 + Duration::from_millis(1_850),
        );
        assert!(matches!(accepted, Some(VoiceTurnAction::Transcribe { .. })));

        // Echo matcher catches leaked TTS text.
        assert!(pipe.check_tts_echo("opening your browser now"));
        assert!(!pipe.check_tts_echo("open settings"));

        let events = collect_events(&mut rx);
        let cooldown_drops = events
            .iter()
            .filter(|ev| {
                matches!(
                    ev,
                    TraceEvent::VoiceEvent { stage, outcome, .. }
                    if stage == "voice_lock" && outcome == "dropped_tts_cooldown"
                )
            })
            .count();
        assert_eq!(cooldown_drops, 2);
        assert!(events.iter().any(|ev| matches!(
            ev,
            TraceEvent::VoiceEvent { stage, outcome, .. }
            if stage == "voice_lock" && outcome == "dropped_tts_echo"
        )));
    }

    #[test]
    fn push_pcm_16k_processes_synthetic_sine_and_silence_end_to_end() {
        let bus = TraceBus::new(64);
        let mut rx = bus.subscribe();
        let predictor = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                probability: 0.92,
                complete: true,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, Some(bus));
        let t0 = Instant::now();

        let speech: Vec<f32> = (0..6_400)
            .map(|i| {
                let t = i as f32 / VOICE_SAMPLE_RATE as f32;
                0.25 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect();
        let silence = vec![0.0f32; 9_600]; // 600ms > 480ms hangover

        let mut actions = pipe.push_pcm_16k_at(&speech, t0);
        assert!(actions.is_empty());
        actions.extend(pipe.push_pcm_16k_at(&silence, t0 + Duration::from_millis(500)));

        assert_eq!(actions.len(), 1);
        assert!(matches!(
            &actions[0],
            VoiceTurnAction::Transcribe { pcm_16k, mode: VoiceListenMode::Full } if !pcm_16k.is_empty()
        ));

        pipe.record_stt_outcome("transcribed", Some("open notes".into()), Some(42));
        pipe.record_voice_command("submitted", Some("open notes".into()));

        let events = collect_events(&mut rx);
        for stage in ["vad", "smart_turn", "stt", "voice_command"] {
            assert!(
                events.iter().any(|ev| matches!(
                    ev,
                    TraceEvent::VoiceEvent { stage: s, .. } if s == stage
                )),
                "missing VoiceEvent stage={stage}"
            );
        }
    }

    #[test]
    fn poll_timeout_at_respects_tts_cooldown_and_stop_command_only() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: false,
                probability: 0.2,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        let t0 = Instant::now();
        let seg = vec![0.1f32; 1600];
        pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: seg.clone(),
                prob: 0.9,
            },
            t0,
        );
        assert!(
            pipe.handle_vad_event_at(
                PipelineVadEvent::SpeechEnd {
                    audio: seg.clone(),
                    start_sample: 0,
                    end_sample: 1600,
                },
                t0 + Duration::from_millis(100),
            )
            .is_none()
        );

        // During TTS cooldown, poll_timeout_at clears waiting state and returns None.
        pipe.set_output_finished_at(t0 + Duration::from_millis(150));
        assert!(
            pipe.poll_timeout_at(t0 + Duration::from_millis(200))
                .is_none()
        );
        assert_eq!(pipe.state, PipelineCaptureState::Idle);

        // Now test StopCommandOnly mode on timeout.
        let predictor2 = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: false,
                probability: 0.2,
            }),
            None,
        )]));
        let mut pipe2 = VoiceCapturePipeline::with_predictor(None, predictor2, None);
        pipe2.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: seg.clone(),
                prob: 0.9,
            },
            t0,
        );
        pipe2.raw_ring.push(&seg);
        assert!(
            pipe2
                .handle_vad_event_at(
                    PipelineVadEvent::SpeechEnd {
                        audio: seg.clone(),
                        start_sample: 0,
                        end_sample: 1600,
                    },
                    t0 + Duration::from_millis(100),
                )
                .is_none()
        );
        pipe2.set_listen_mode(VoiceListenMode::StopCommandOnly);
        assert_eq!(pipe2.state, PipelineCaptureState::Idle);
        let action = pipe2.poll_timeout_at(t0 + Duration::from_millis(2_000));
        assert!(
            !matches!(
                action,
                Some(VoiceTurnAction::Transcribe {
                    mode: VoiceListenMode::StopCommandOnly,
                    ..
                })
            ),
            "StopCommandOnly timeout must never emit uncapped Transcribe"
        );
    }

    #[test]
    fn stop_command_only_resets_turn_metrics_before_short_low_prob_burst_in_full_mode() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: true,
                probability: 0.9,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        pipe.set_smart_turn_enabled(false);
        let t0 = Instant::now();

        // High-prob speech during StopCommandOnly must not leak peak_vad_prob into Full mode.
        pipe.set_listen_mode(VoiceListenMode::StopCommandOnly);
        let loud_seg = vec![0.1f32; 1600];
        pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: loud_seg.clone(),
                prob: 0.95,
            },
            t0,
        );
        pipe.raw_ring.push(&loud_seg);
        let stop_action = pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechEnd {
                audio: loud_seg,
                start_sample: 0,
                end_sample: 1600,
            },
            t0 + Duration::from_millis(100),
        );
        assert!(matches!(
            stop_action,
            Some(VoiceTurnAction::CheckStopCommand { .. })
        ));

        // Switch back to Full mode and feed a short (~760ms) low-prob (0.587) burst.
        pipe.set_listen_mode(VoiceListenMode::Full);
        let short_seg = vec![0.05f32; 12_160]; // 760ms @ 16kHz
        pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: short_seg.clone(),
                prob: 0.587,
            },
            t0 + Duration::from_millis(2_000),
        );
        pipe.raw_ring.push(&short_seg);
        let action = pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechEnd {
                audio: short_seg,
                start_sample: 0,
                end_sample: 12_160,
            },
            t0 + Duration::from_millis(2_760),
        );
        assert!(
            action.is_none(),
            "short low-prob burst in Full mode must be dropped by should_drop_short_burst()"
        );
    }

    #[test]
    fn set_smart_turn_enabled_false_skips_prediction_and_finalizes_immediately() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: false,
                probability: 0.1,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        assert!(pipe.smart_turn_enabled());
        pipe.set_smart_turn_enabled(false);
        assert!(!pipe.smart_turn_enabled());

        let t0 = Instant::now();
        let seg = vec![0.2f32; 1600];
        pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: seg.clone(),
                prob: 0.9,
            },
            t0,
        );
        pipe.raw_ring.push(&seg);
        let action = pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechEnd {
                audio: seg.clone(),
                start_sample: 0,
                end_sample: 1600,
            },
            t0 + Duration::from_millis(100),
        );
        assert!(matches!(
            action,
            Some(VoiceTurnAction::Transcribe {
                mode: VoiceListenMode::Full,
                ..
            })
        ));
    }

    #[test]
    fn smart_turn_disabled_preserves_confirm_only_listen_mode() {
        let predictor = Arc::new(ScriptedPredictor::new(vec![]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, predictor, None);
        pipe.set_smart_turn_enabled(false);
        pipe.set_listen_mode(VoiceListenMode::ConfirmOnly);

        let t0 = Instant::now();
        let seg = vec![0.2f32; 1600];
        pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechStart {
                audio: seg.clone(),
                prob: 0.9,
            },
            t0,
        );
        pipe.raw_ring.push(&seg);
        let action = pipe.handle_vad_event_at(
            PipelineVadEvent::SpeechEnd {
                audio: seg.clone(),
                start_sample: 0,
                end_sample: 1600,
            },
            t0 + Duration::from_millis(100),
        );
        assert!(matches!(
            action,
            Some(VoiceTurnAction::Transcribe {
                mode: VoiceListenMode::ConfirmOnly,
                ..
            })
        ));
    }

    #[test]
    fn energy_vad_fallback_handles_empty_chunk_without_nan() {
        let mut vad = EnergyVadFallback::default();
        assert!(matches!(
            vad.process_chunk(&[]),
            PipelineVadEvent::Silence { prob } if prob == 0.0
        ));
    }

    #[test]
    fn low_conf_timeout_guard_drops_low_prob_and_preserves_high_prob() {
        let seg = vec![0.1f32; 8_000]; // 500ms < 1600ms
        let t0 = Instant::now();

        // Low-conf: peak_vad=0.524, st_prob=0.400 -> dropped on timeout_complete
        let pred_low = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: false,
                probability: 0.400,
            }),
            None,
        )]));
        let mut pipe = VoiceCapturePipeline::with_predictor(None, pred_low, None);
        pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.524,
                audio: vec![],
            },
            &seg,
            t0,
        );
        assert!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: seg.clone(),
                    start_sample: 0,
                    end_sample: seg.len(),
                },
                &[],
                t0 + Duration::from_millis(100),
            )
            .is_none()
        );
        assert!(
            pipe.poll_timeout_at(t0 + Duration::from_millis(100 + SMART_TURN_MAX_WAIT_MS))
                .is_none()
        );

        // High-conf: peak_vad=0.95, st_prob=0.80 -> preserved
        let pred_high = Arc::new(ScriptedPredictor::new(vec![(
            Some(SmartTurnPrediction {
                complete: false,
                probability: 0.80,
            }),
            None,
        )]));
        let mut pipe_high = VoiceCapturePipeline::with_predictor(None, pred_high, None);
        pipe_high.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.95,
                audio: vec![],
            },
            &seg,
            t0,
        );
        assert!(
            pipe_high
                .process_vad_event_with_raw_at(
                    PipelineVadEvent::SpeechEnd {
                        audio: seg,
                        start_sample: 0,
                        end_sample: 8_000,
                    },
                    &[],
                    t0 + Duration::from_millis(100),
                )
                .is_none()
        );
        assert!(matches!(
            pipe_high.poll_timeout_at(t0 + Duration::from_millis(100 + SMART_TURN_MAX_WAIT_MS)),
            Some(VoiceTurnAction::Transcribe { .. })
        ));
    }

    #[test]
    fn short_burst_guard_drops_in_full_mode_and_preserves_in_ask_user_reply() {
        let seg = vec![0.1f32; 12_160]; // 0.76s < 900ms
        let t0 = Instant::now();

        let mut pipe_full = VoiceCapturePipeline::with_predictor(
            None,
            Arc::new(ScriptedPredictor::new(vec![])),
            None,
        );
        pipe_full.set_smart_turn_enabled(false);
        pipe_full.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.587,
                audio: vec![],
            },
            &seg,
            t0,
        );
        assert!(
            pipe_full
                .process_vad_event_with_raw_at(
                    PipelineVadEvent::SpeechEnd {
                        audio: seg.clone(),
                        start_sample: 0,
                        end_sample: seg.len(),
                    },
                    &[],
                    t0 + Duration::from_millis(50),
                )
                .is_none()
        );

        let mut pipe_reply = VoiceCapturePipeline::with_predictor(
            None,
            Arc::new(ScriptedPredictor::new(vec![])),
            None,
        );
        pipe_reply.set_smart_turn_enabled(false);
        pipe_reply.set_listen_mode(VoiceListenMode::AskUserReply);
        pipe_reply.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechStart {
                prob: 0.587,
                audio: vec![],
            },
            &seg,
            t0,
        );
        assert!(matches!(
            pipe_reply.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechEnd {
                    audio: seg,
                    start_sample: 0,
                    end_sample: 12_160,
                },
                &[],
                t0 + Duration::from_millis(50),
            ),
            Some(VoiceTurnAction::Transcribe {
                mode: VoiceListenMode::AskUserReply,
                ..
            })
        ));
    }

    #[test]
    fn speculation_onset_and_throttled_partial_audio_reset_on_utterance_end() {
        let mut pipe = VoiceCapturePipeline::with_predictor(
            None,
            Arc::new(ScriptedPredictor::new(vec![])),
            None,
        );
        pipe.set_speculation_onset_enabled(true);
        pipe.set_speculation_partial_enabled(true);
        pipe.set_partial_interval_ms(320);

        let t0 = Instant::now();
        let seg = vec![0.1_f32; 8000];

        // First SpeechStart emits SpeechOnset.
        assert_eq!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechStart {
                    prob: 0.9,
                    audio: vec![],
                },
                &seg,
                t0,
            ),
            Some(VoiceTurnAction::SpeechOnset)
        );

        // Before 480ms, no PartialAudio is emitted.
        assert_eq!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechChunk { prob: 0.9 },
                &seg,
                t0 + Duration::from_millis(300),
            ),
            None
        );

        // At 500ms, first PartialAudio is emitted.
        let p1 = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechChunk { prob: 0.9 },
            &seg,
            t0 + Duration::from_millis(500),
        );
        assert!(matches!(
            p1,
            Some(VoiceTurnAction::PartialAudio {
                elapsed_ms: 500,
                seq: 1,
                ..
            })
        ));

        // Throttled inside 320ms interval.
        assert_eq!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechChunk { prob: 0.9 },
                &seg,
                t0 + Duration::from_millis(700),
            ),
            None
        );

        // Emits second PartialAudio after interval passes.
        let p2 = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechChunk { prob: 0.9 },
            &seg,
            t0 + Duration::from_millis(850),
        );
        assert!(matches!(
            p2,
            Some(VoiceTurnAction::PartialAudio {
                elapsed_ms: 850,
                seq: 2,
                ..
            })
        ));

        // Utterance end emits Transcribe and resets per-turn partial state.
        let end = pipe.process_vad_event_with_raw_at(
            PipelineVadEvent::SpeechEnd {
                audio: seg.clone(),
                start_sample: 0,
                end_sample: 8000,
            },
            &[],
            t0 + Duration::from_millis(1200),
        );
        assert!(matches!(end, Some(VoiceTurnAction::Transcribe { .. })));

        // Non-Full listen mode suppresses SpeechOnset and PartialAudio.
        pipe.set_listen_mode(VoiceListenMode::StopCommandOnly);
        assert_eq!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechStart {
                    prob: 0.9,
                    audio: vec![],
                },
                &seg,
                t0 + Duration::from_millis(2000),
            ),
            None
        );
        assert_eq!(
            pipe.process_vad_event_with_raw_at(
                PipelineVadEvent::SpeechChunk { prob: 0.9 },
                &seg,
                t0 + Duration::from_millis(2600),
            ),
            None
        );
    }

    #[test]
    fn trim_utterance_silence_keeps_pure_silence_unchanged() {
        let silence = vec![0.0f32; VOICE_SAMPLE_RATE as usize * 3];
        let trimmed = trim_utterance_silence(&silence, VOICE_SAMPLE_RATE);
        assert_eq!(trimmed.len(), silence.len());
    }

    #[test]
    fn trim_utterance_silence_trims_leading_and_trailing_with_160ms_margin() {
        let sr = VOICE_SAMPLE_RATE as usize;
        let frame = sr / 50; // 320 samples (20 ms)
        let lead = 2 * sr; // 2 s
        let speech = sr / 2; // 0.5 s
        let trail = 2 * sr; // 2 s
        let mut pcm = vec![0.0f32; lead + speech + trail];
        for s in &mut pcm[lead..lead + speech] {
            *s = 0.05;
        }
        let trimmed = trim_utterance_silence(&pcm, VOICE_SAMPLE_RATE);
        let margin = frame * 8; // 160 ms
        let expected_len = speech + 2 * margin;
        assert_eq!(trimmed.len(), expected_len);
        assert!(trimmed[margin..margin + speech].iter().all(|&s| s == 0.05));
    }

    #[test]
    fn trim_utterance_silence_keeps_short_clip_unchanged() {
        let mut short = vec![0.0f32; (VOICE_SAMPLE_RATE as usize * 350) / 1000];
        short[100] = 0.2;
        let trimmed = trim_utterance_silence(&short, VOICE_SAMPLE_RATE);
        assert_eq!(trimmed.len(), short.len());
    }

    #[test]
    fn should_drop_low_conf_timeout_respects_listen_mode_and_clack_band() {
        let mut p = VoiceCapturePipeline::with_predictor(
            None,
            Arc::new(ScriptedPredictor::new(vec![])),
            None,
        );
        p.used_energy_fallback = false;
        p.listen_mode = VoiceListenMode::Full;
        // Quiet continuous 3-second speaker must NOT be dropped.
        p.peak_vad_prob = 0.68;
        p.last_st_prob = Some(0.08);
        p.voiced_samples = (VOICE_SAMPLE_RATE as usize) * 3;
        p.had_speech_cancel = false;
        assert!(!p.should_drop_low_conf_timeout());

        // Short/intermittent low-VAD keyboard clacks ARE dropped.
        p.peak_vad_prob = 0.65;
        p.last_st_prob = Some(0.02);
        p.voiced_samples = (VOICE_SAMPLE_RATE as usize) / 2;
        assert!(p.should_drop_low_conf_timeout());

        p.listen_mode = VoiceListenMode::AskUserReply;
        assert!(!p.should_drop_low_conf_timeout());
    }
}
