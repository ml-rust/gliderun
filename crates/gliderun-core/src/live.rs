//! Vendor-neutral bidirectional realtime session harness (`LiveSession`).
//!
//! Enables sub-second audio + vision streaming adapters (e.g. Gemini Live,
//! OpenAI Realtime, or local `voxr` + `blazr` WebSocket servers) without
//! coupling `gliderun-core` to any single provider protocol.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, mpsc};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

use crate::action::Action;
use crate::config::{resolve_secret, secret_present};
use crate::error::{GlideError, GlideResult};
use axp_cu::BoxFuture;

/// Configuration for opening a realtime [`LiveSession`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSessionConfig {
    /// Target model identifier (configured by user / `providers.toml`).
    pub model: String,
    /// Optional system instructions for the realtime session.
    pub system_prompt: Option<String>,
    /// Whether the session should also synthesize spoken replies (default `false`).
    pub speak_replies: bool,
    /// Input audio sample rate in Hz (default `16000`).
    pub sample_rate_hz: u32,
}

/// Events produced by a realtime [`LiveSession`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LiveEvent {
    /// Partial or final transcript of user speech.
    Transcript { text: String, is_final: bool },
    /// One or more desktop actions to execute immediately.
    Actions {
        actions: Vec<Action>,
        call_id: Option<String>,
    },
    /// Optional text reply for the pill chat strip.
    ReplyText { text: String },
    /// Optional PCM/WAV audio reply when `speak_replies` is enabled.
    ReplyAudio { mime_type: String, bytes: Vec<u8> },
    /// Session ended cleanly.
    Closed { reason: String },
}

/// Active bidirectional realtime audio+vision session.
pub trait LiveSession: Send + Sync {
    /// Streams a chunk of 16-bit PCM audio frames into the session.
    fn send_audio<'a>(&'a self, pcm16_le: &'a [u8]) -> BoxFuture<'a, GlideResult<()>>;

    /// Sends a downscaled JPEG/PNG desktop frame into the session.
    fn send_frame<'a>(
        &'a self,
        mime_type: &'a str,
        image_bytes: &'a [u8],
    ) -> BoxFuture<'a, GlideResult<()>>;

    /// Sends a text turn into the session.
    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, GlideResult<()>>;

    /// Sends a tool execution result back into the session.
    fn send_tool_result<'a>(
        &'a self,
        _call_id: &'a str,
        _name: &'a str,
        _result_json: &'a str,
    ) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Receives the next [`LiveEvent`] (`Ok(None)` once closed).
    fn next_event(&self) -> BoxFuture<'_, GlideResult<Option<LiveEvent>>>;

    /// Interrupts the model's current turn without closing the session.
    fn interrupt(&self) -> BoxFuture<'_, GlideResult<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Closes the realtime session cleanly.
    fn close(&self) -> BoxFuture<'_, GlideResult<()>>;
}

/// Factory for a named realtime provider (e.g. `"gemini-live"`, `"openai-realtime"`, `"blazr-live"`).
pub trait LiveProvider: Send + Sync {
    fn id(&self) -> &str;
    fn is_available(&self) -> bool;
    fn default_model(&self) -> &str {
        ""
    }
    fn connect<'a>(
        &'a self,
        config: &'a LiveSessionConfig,
    ) -> BoxFuture<'a, GlideResult<Box<dyn LiveSession>>>;
}

/// Runtime registry of pluggable realtime [`LiveProvider`]s.
#[derive(Default)]
pub struct LiveRegistry {
    providers: BTreeMap<String, Arc<dyn LiveProvider>>,
}

impl LiveRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(GeminiLiveProvider::default()));
        reg.register(Arc::new(OpenAiRealtimeProvider::default()));
        reg
    }

    pub fn register(&mut self, provider: Arc<dyn LiveProvider>) {
        self.providers
            .insert(provider.id().to_ascii_lowercase(), provider);
    }

    #[must_use]
    pub fn list(&self) -> Vec<(&str, bool)> {
        self.providers
            .values()
            .map(|p| (p.id(), p.is_available()))
            .collect()
    }
    #[must_use]
    pub fn statuses(&self) -> Vec<crate::provider::ProviderStatus> {
        self.providers
            .values()
            .map(|p| crate::provider::ProviderStatus {
                id: p.id().to_string(),
                aliases: Vec::new(),
                default_model: p.default_model().to_string(),
                available: p.is_available(),
                source: "builtin-live".to_string(),
                kind: "cloud".to_string(),
            })
            .collect()
    }

    pub fn resolve(&self, id: &str) -> GlideResult<Arc<dyn LiveProvider>> {
        self.providers
            .get(&id.trim().to_ascii_lowercase())
            .cloned()
            .ok_or_else(|| GlideError::InvalidInput(format!("unknown live provider `{id}`")))
    }
}

type WsReadHalf = futures_util::stream::SplitStream<WebSocketStream<MaybeTlsStream<TcpStream>>>;

fn spawn_ws_writer(
    mut write: futures_util::stream::SplitSink<WebSocketStream<MaybeTlsStream<TcpStream>>, Message>,
) -> mpsc::UnboundedSender<Message> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let is_close = matches!(msg, Message::Close(_));
            if write.send(msg).await.is_err() {
                break;
            }
            if is_close {
                break;
            }
        }
        let _ = write.close().await;
    });
    tx
}

fn send_json_msg(tx: &mpsc::UnboundedSender<Message>, payload: &Value) -> GlideResult<()> {
    let text = serde_json::to_string(payload)
        .map_err(|e| GlideError::Provider(format!("live serialize failed: {e}")))?;
    tx.send(Message::Text(text.into()))
        .map_err(|_| GlideError::Provider("live websocket writer closed".to_string()))
}

fn parse_action_value(val: &Value) -> Vec<Action> {
    if let Ok(action) = serde_json::from_value::<Action>(val.clone()) {
        return vec![action];
    }
    if let Some(inner) = val.get("action")
        && let Ok(action) = serde_json::from_value::<Action>(inner.clone())
    {
        return vec![action];
    }
    if let Some(arr) = val.get("actions").and_then(Value::as_array) {
        return arr
            .iter()
            .filter_map(|item| serde_json::from_value::<Action>(item.clone()).ok())
            .collect();
    }
    Vec::new()
}

/// Concrete [`LiveProvider`] for Gemini Live (`BidiGenerateContent` WebSocket).
#[derive(Debug, Clone, Default)]
pub struct GeminiLiveProvider {
    endpoint: Option<String>,
}

impl GeminiLiveProvider {
    #[must_use]
    pub fn with_endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    fn resolve_api_key(&self) -> Option<String> {
        resolve_secret("GEMINI_API_KEY").or_else(|| resolve_secret("GOOGLE_API_KEY"))
    }
}

impl LiveProvider for GeminiLiveProvider {
    fn id(&self) -> &str {
        "gemini-live"
    }

    fn default_model(&self) -> &str {
        "gemini-2.5-flash-native-audio-preview-12-2025"
    }

    fn is_available(&self) -> bool {
        self.endpoint.is_some()
            || secret_present("GEMINI_API_KEY")
            || secret_present("GOOGLE_API_KEY")
    }

    fn connect<'a>(
        &'a self,
        config: &'a LiveSessionConfig,
    ) -> BoxFuture<'a, GlideResult<Box<dyn LiveSession>>> {
        Box::pin(async move {
            let api_key = match self.resolve_api_key() {
                Some(k) => k,
                None if self.endpoint.is_some() => "test-key".to_string(),
                None => {
                    return Err(GlideError::Provider(
                        "GEMINI_API_KEY or GOOGLE_API_KEY is not set".to_string(),
                    ));
                }
            };
            let url = self.endpoint.clone().unwrap_or_else(|| {
                "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.BidiGenerateContent".to_string()
            });
            let mut request = url
                .into_client_request()
                .map_err(|e| GlideError::Provider(format!("gemini live invalid url: {e}")))?;
            if !api_key.trim().is_empty() {
                let header_val = HeaderValue::from_str(&api_key).map_err(|_| {
                    GlideError::Provider("gemini live invalid api key header".to_string())
                })?;
                request.headers_mut().insert("x-goog-api-key", header_val);
            }
            let (ws_stream, _) = connect_async(request)
                .await
                .map_err(|e| GlideError::Provider(format!("gemini live connect failed: {e}")))?;
            let (write, read) = ws_stream.split();
            let tx = spawn_ws_writer(write);

            send_json_msg(&tx, &gemini_setup_payload(config))?;

            let sample_rate_hz = if config.sample_rate_hz == 0 {
                16000
            } else {
                config.sample_rate_hz
            };
            Ok(Box::new(GeminiLiveSession {
                tx,
                read: Mutex::new(read),
                sample_rate_hz,
                pending_events: Mutex::new(VecDeque::new()),
            }) as Box<dyn LiveSession>)
        })
    }
}

fn gemini_setup_payload(config: &LiveSessionConfig) -> Value {
    let model = if config.model.trim().is_empty() {
        "models/gemini-2.5-flash-native-audio-preview-12-2025".to_string()
    } else if config.model.starts_with("models/") {
        config.model.clone()
    } else {
        format!("models/{}", config.model)
    };
    let modalities = if config.speak_replies {
        json!(["AUDIO", "TEXT"])
    } else {
        json!(["TEXT"])
    };
    let mut setup = json!({
        "model": model,
        "generationConfig": { "responseModalities": modalities },
        "inputAudioTranscription": {},
        "proactivity": { "proactiveAudio": true },
        "realtimeInputConfig": {
            "automaticActivityDetection": {
                "disabled": false,
                "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH",
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                "prefixPaddingMs": 300,
                "silenceDurationMs": 800
            }
        },
        "tools": [{
            "functionDeclarations": [{
                "name": "desktop_action",
                "description": "Execute a desktop GUI action (including non-destructive visual guide actions: annotate with shape/x/y/width/height/to_x/to_y/label/step_number/ttl_ms, and clear_annotations)",
                "parameters": {
                    "type": "object",
                    "properties": { "action": { "type": "object" } }
                }
            }]
        }]
    });
    if let Some(sys) = config.system_prompt.as_deref()
        && let Some(obj) = setup.as_object_mut()
    {
        obj.insert(
            "systemInstruction".to_string(),
            json!({ "parts": [{ "text": sys }] }),
        );
    }
    json!({ "setup": setup })
}

struct GeminiLiveSession {
    tx: mpsc::UnboundedSender<Message>,
    read: Mutex<WsReadHalf>,
    sample_rate_hz: u32,
    pending_events: Mutex<VecDeque<LiveEvent>>,
}

impl LiveSession for GeminiLiveSession {
    fn send_audio<'a>(&'a self, pcm16_le: &'a [u8]) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            let b64 = BASE64.encode(pcm16_le);
            send_json_msg(
                &self.tx,
                &json!({
                    "realtimeInput": {
                        "audio": {
                            "mimeType": format!("audio/pcm;rate={}", self.sample_rate_hz),
                            "data": b64
                        }
                    }
                }),
            )
        })
    }

    fn send_frame<'a>(
        &'a self,
        mime_type: &'a str,
        image_bytes: &'a [u8],
    ) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            let b64 = BASE64.encode(image_bytes);
            send_json_msg(
                &self.tx,
                &json!({
                    "realtimeInput": {
                        "video": {
                            "mimeType": mime_type,
                            "data": b64
                        }
                    }
                }),
            )
        })
    }

    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            send_json_msg(
                &self.tx,
                &json!({
                    "clientContent": {
                        "turns": [{ "role": "user", "parts": [{ "text": text }] }],
                        "turnComplete": true
                    }
                }),
            )
        })
    }

    fn send_tool_result<'a>(
        &'a self,
        call_id: &'a str,
        name: &'a str,
        result_json: &'a str,
    ) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            let response: Value = serde_json::from_str(result_json)
                .unwrap_or_else(|_| json!({ "output": result_json }));
            send_json_msg(
                &self.tx,
                &json!({
                    "toolResponse": {
                        "functionResponses": [{
                            "id": call_id,
                            "name": name,
                            "response": response,
                        }]
                    }
                }),
            )
        })
    }

    fn next_event(&self) -> BoxFuture<'_, GlideResult<Option<LiveEvent>>> {
        Box::pin(async move {
            {
                let mut pending = self.pending_events.lock().await;
                if let Some(ev) = pending.pop_front() {
                    return Ok(Some(ev));
                }
            }
            let mut read = self.read.lock().await;
            while let Some(msg) = read.next().await {
                let msg =
                    msg.map_err(|e| GlideError::Provider(format!("gemini live read error: {e}")))?;
                match msg {
                    Message::Text(txt) => {
                        let val: Value = serde_json::from_str(&txt).map_err(|e| {
                            GlideError::Provider(format!("gemini live invalid json: {e}"))
                        })?;
                        let mut events = parse_gemini_event(&val);
                        if !events.is_empty() {
                            let first = events.remove(0);
                            if !events.is_empty() {
                                self.pending_events.lock().await.extend(events);
                            }
                            return Ok(Some(first));
                        }
                    }
                    Message::Binary(bin) => {
                        let val: Value = serde_json::from_slice(&bin).map_err(|e| {
                            GlideError::Provider(format!("gemini live invalid json: {e}"))
                        })?;
                        let mut events = parse_gemini_event(&val);
                        if !events.is_empty() {
                            let first = events.remove(0);
                            if !events.is_empty() {
                                self.pending_events.lock().await.extend(events);
                            }
                            return Ok(Some(first));
                        }
                    }
                    Message::Close(frame) => {
                        let reason = frame
                            .map(|f| f.reason.to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "closed".to_string());
                        return Ok(Some(LiveEvent::Closed { reason }));
                    }
                    Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => {}
                }
            }
            Ok(None)
        })
    }

    fn interrupt(&self) -> BoxFuture<'_, GlideResult<()>> {
        // Gemini Live keeps automaticActivityDetection enabled; do not emit activityStart frames.
        Box::pin(async { Ok(()) })
    }

    fn close(&self) -> BoxFuture<'_, GlideResult<()>> {
        Box::pin(async move {
            let _ = self.tx.send(Message::Close(None));
            Ok(())
        })
    }
}

fn parse_gemini_event(val: &Value) -> Vec<LiveEvent> {
    let mut events = Vec::new();
    if let Some(sc) = val.get("serverContent") {
        if let Some(inp) = sc.get("inputTranscription")
            && let Some(text) = inp.get("text").and_then(Value::as_str)
        {
            let is_final = inp
                .get("finished")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            events.push(LiveEvent::Transcript {
                text: text.to_string(),
                is_final,
            });
        }
        if let Some(out) = sc.get("outputTranscription")
            && let Some(text) = out.get("text").and_then(Value::as_str)
        {
            events.push(LiveEvent::ReplyText {
                text: text.to_string(),
            });
        }
        if let Some(parts) = sc
            .get("modelTurn")
            .and_then(|m| m.get("parts"))
            .and_then(Value::as_array)
        {
            for part in parts {
                if let Some(inline) = part.get("inlineData")
                    && let (Some(mime), Some(data)) = (
                        inline.get("mimeType").and_then(Value::as_str),
                        inline.get("data").and_then(Value::as_str),
                    )
                    && mime.starts_with("audio/")
                    && let Ok(bytes) = BASE64.decode(data)
                {
                    events.push(LiveEvent::ReplyAudio {
                        mime_type: mime.to_string(),
                        bytes,
                    });
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    events.push(LiveEvent::ReplyText {
                        text: text.to_string(),
                    });
                }
            }
        }
    }
    if let Some(calls) = val
        .get("toolCall")
        .and_then(|t| t.get("functionCalls"))
        .and_then(Value::as_array)
    {
        let mut actions = Vec::new();
        let mut call_id = None;
        for call in calls {
            if call_id.is_none() {
                call_id = call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
            }
            if let Some(args) = call.get("args") {
                actions.extend(parse_action_value(args));
            }
        }
        if !actions.is_empty() {
            events.push(LiveEvent::Actions { actions, call_id });
        }
    }
    events
}

/// Concrete [`LiveProvider`] for OpenAI Realtime (`/v1/realtime` WebSocket).
#[derive(Debug, Clone, Default)]
pub struct OpenAiRealtimeProvider {
    endpoint: Option<String>,
}

impl OpenAiRealtimeProvider {
    #[must_use]
    pub fn with_endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    fn resolve_api_key(&self) -> Option<String> {
        resolve_secret("OPENAI_API_KEY")
    }
}

impl LiveProvider for OpenAiRealtimeProvider {
    fn id(&self) -> &str {
        "openai-realtime"
    }

    fn default_model(&self) -> &str {
        "gpt-4o-realtime-preview"
    }

    fn is_available(&self) -> bool {
        self.endpoint.is_some() || secret_present("OPENAI_API_KEY")
    }

    fn connect<'a>(
        &'a self,
        config: &'a LiveSessionConfig,
    ) -> BoxFuture<'a, GlideResult<Box<dyn LiveSession>>> {
        Box::pin(async move {
            let api_key = match self.resolve_api_key() {
                Some(k) => k,
                None if self.endpoint.is_some() => "test-key".to_string(),
                None => {
                    return Err(GlideError::Provider(
                        "OPENAI_API_KEY is not set".to_string(),
                    ));
                }
            };
            let model = if config.model.trim().is_empty() {
                "gpt-4o-realtime-preview"
            } else {
                config.model.as_str()
            };
            let url = self
                .endpoint
                .clone()
                .unwrap_or_else(|| format!("wss://api.openai.com/v1/realtime?model={model}"));

            let mut request = url
                .as_str()
                .into_client_request()
                .map_err(|e| GlideError::Provider(format!("openai realtime invalid url: {e}")))?;
            let auth_header = HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|e| {
                GlideError::Provider(format!("openai realtime invalid auth header: {e}"))
            })?;
            request.headers_mut().insert("Authorization", auth_header);
            if model.contains("preview") {
                request
                    .headers_mut()
                    .insert("OpenAI-Beta", HeaderValue::from_static("realtime=v1"));
            }

            let (ws_stream, _) = connect_async(request).await.map_err(|e| {
                GlideError::Provider(format!("openai realtime connect failed: {e}"))
            })?;
            let (write, read) = ws_stream.split();
            let tx = spawn_ws_writer(write);

            send_json_msg(&tx, &openai_session_update_payload(config))?;

            Ok(Box::new(OpenAiRealtimeSession {
                tx,
                read: Mutex::new(read),
                frame_seq: AtomicU64::new(0),
                sent_frame_ids: std::sync::Mutex::new(VecDeque::new()),
            }) as Box<dyn LiveSession>)
        })
    }
}

fn openai_session_update_payload(config: &LiveSessionConfig) -> Value {
    let modalities = if config.speak_replies {
        json!(["text", "audio"])
    } else {
        json!(["text"])
    };
    let mut session = json!({
        "modalities": modalities,
        "input_audio_format": "pcm16",
        "input_audio_transcription": { "model": "whisper-1" },
        "turn_detection": {
            "type": "semantic_vad",
            "eagerness": "auto",
            "create_response": true,
            "interrupt_response": true
        },
        "tools": [{
            "type": "function",
            "name": "desktop_action",
            "description": "Execute a desktop GUI action (including non-destructive visual guide actions: annotate with shape/x/y/width/height/to_x/to_y/label/step_number/ttl_ms, and clear_annotations)",
            "parameters": { "type": "object" }
        }]
    });
    if let Some(sys) = config.system_prompt.as_deref()
        && let Some(obj) = session.as_object_mut()
    {
        obj.insert("instructions".to_string(), json!(sys));
    }
    json!({ "type": "session.update", "session": session })
}

struct OpenAiRealtimeSession {
    tx: mpsc::UnboundedSender<Message>,
    read: Mutex<WsReadHalf>,
    frame_seq: AtomicU64,
    sent_frame_ids: std::sync::Mutex<VecDeque<String>>,
}

impl LiveSession for OpenAiRealtimeSession {
    fn send_audio<'a>(&'a self, pcm16_le: &'a [u8]) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            let b64 = BASE64.encode(pcm16_le);
            send_json_msg(
                &self.tx,
                &json!({
                    "type": "input_audio_buffer.append",
                    "audio": b64
                }),
            )
        })
    }

    fn send_frame<'a>(
        &'a self,
        mime_type: &'a str,
        image_bytes: &'a [u8],
    ) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let item_id = format!("frame-{seq}");
            let evicted = {
                let mut ids = self
                    .sent_frame_ids
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let old = if ids.len() >= 2 {
                    ids.pop_front()
                } else {
                    None
                };
                ids.push_back(item_id.clone());
                old
            };
            if let Some(old_id) = evicted {
                send_json_msg(
                    &self.tx,
                    &json!({
                        "type": "conversation.item.delete",
                        "item_id": old_id
                    }),
                )?;
            }
            let b64 = BASE64.encode(image_bytes);
            send_json_msg(
                &self.tx,
                &json!({
                    "type": "conversation.item.create",
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "role": "user",
                        "content": [{
                            "type": "input_image",
                            "image_url": format!("data:{mime_type};base64,{b64}")
                        }]
                    }
                }),
            )
        })
    }

    fn interrupt(&self) -> BoxFuture<'_, GlideResult<()>> {
        Box::pin(async move { send_json_msg(&self.tx, &json!({ "type": "response.cancel" })) })
    }

    fn send_text<'a>(&'a self, text: &'a str) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            send_json_msg(
                &self.tx,
                &json!({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{
                            "type": "input_text",
                            "text": text
                        }]
                    }
                }),
            )?;
            send_json_msg(&self.tx, &json!({ "type": "response.create" }))
        })
    }

    fn send_tool_result<'a>(
        &'a self,
        call_id: &'a str,
        _name: &'a str,
        result_json: &'a str,
    ) -> BoxFuture<'a, GlideResult<()>> {
        Box::pin(async move {
            send_json_msg(
                &self.tx,
                &json!({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": result_json,
                    }
                }),
            )?;
            send_json_msg(&self.tx, &json!({ "type": "response.create" }))
        })
    }

    fn next_event(&self) -> BoxFuture<'_, GlideResult<Option<LiveEvent>>> {
        Box::pin(async move {
            let mut read = self.read.lock().await;
            while let Some(msg) = read.next().await {
                let msg = msg.map_err(|e| {
                    GlideError::Provider(format!("openai realtime read error: {e}"))
                })?;
                match msg {
                    Message::Text(txt) => {
                        let val: Value = serde_json::from_str(&txt).map_err(|e| {
                            GlideError::Provider(format!("openai realtime invalid json: {e}"))
                        })?;
                        if let Some(ev) = parse_openai_event(&val) {
                            return Ok(Some(ev));
                        }
                    }
                    Message::Binary(bin) => {
                        let val: Value = serde_json::from_slice(&bin).map_err(|e| {
                            GlideError::Provider(format!("openai realtime invalid json: {e}"))
                        })?;
                        if let Some(ev) = parse_openai_event(&val) {
                            return Ok(Some(ev));
                        }
                    }
                    Message::Close(frame) => {
                        let reason = frame
                            .map(|f| f.reason.to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "closed".to_string());
                        return Ok(Some(LiveEvent::Closed { reason }));
                    }
                    Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => {}
                }
            }
            Ok(None)
        })
    }

    fn close(&self) -> BoxFuture<'_, GlideResult<()>> {
        Box::pin(async move {
            let _ = self.tx.send(Message::Close(None));
            Ok(())
        })
    }
}

fn parse_openai_event(val: &Value) -> Option<LiveEvent> {
    let kind = val.get("type").and_then(Value::as_str)?;
    match kind {
        "conversation.item.input_audio_transcription.delta" => {
            let text = val.get("delta").and_then(Value::as_str)?;
            Some(LiveEvent::Transcript {
                text: text.to_string(),
                is_final: false,
            })
        }
        "conversation.item.input_audio_transcription.completed" => {
            let text = val.get("transcript").and_then(Value::as_str)?;
            Some(LiveEvent::Transcript {
                text: text.to_string(),
                is_final: true,
            })
        }
        "response.output_text.delta"
        | "response.text.delta"
        | "response.output_audio_transcript.delta"
        | "response.audio_transcript.delta" => {
            let delta = val.get("delta").and_then(Value::as_str)?;
            Some(LiveEvent::ReplyText {
                text: delta.to_string(),
            })
        }
        "response.output_audio.delta" | "response.audio.delta" => {
            let delta = val.get("delta").and_then(Value::as_str)?;
            let bytes = BASE64.decode(delta).ok()?;
            Some(LiveEvent::ReplyAudio {
                mime_type: "audio/pcm".to_string(),
                bytes,
            })
        }
        "response.done" => {
            let output = val
                .get("response")
                .and_then(|r| r.get("output"))
                .and_then(Value::as_array)?;
            let mut actions = Vec::new();
            let mut call_id = val
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            for item in output {
                if item.get("type").and_then(Value::as_str) == Some("function_call")
                    && let Some(args_str) = item.get("arguments").and_then(Value::as_str)
                    && let Ok(args_val) = serde_json::from_str::<Value>(args_str)
                {
                    if call_id.is_none() {
                        call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned);
                    }
                    actions.extend(parse_action_value(&args_val));
                }
            }
            if actions.is_empty() {
                None
            } else {
                Some(LiveEvent::Actions { actions, call_id })
            }
        }
        _ => None,
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    struct DummyLiveProvider;

    impl LiveProvider for DummyLiveProvider {
        fn id(&self) -> &str {
            "dummy-live"
        }

        fn is_available(&self) -> bool {
            true
        }

        fn connect<'a>(
            &'a self,
            _config: &'a LiveSessionConfig,
        ) -> BoxFuture<'a, GlideResult<Box<dyn LiveSession>>> {
            Box::pin(async { Err(GlideError::Provider("dummy".into())) })
        }
    }

    #[test]
    fn live_registry_registers_and_resolves_custom_providers() {
        let mut reg = LiveRegistry::new();
        reg.register(Arc::new(DummyLiveProvider));
        assert_eq!(reg.list(), vec![("dummy-live", true)]);
        assert!(reg.resolve("dummy-live").is_ok());
        assert!(reg.resolve("missing").is_err());
    }

    #[test]
    fn live_registry_with_defaults_registers_both_providers() {
        let reg = LiveRegistry::with_defaults();
        assert!(reg.resolve("gemini-live").is_ok());
        assert!(reg.resolve("openai-realtime").is_ok());
    }

    #[test]
    fn gemini_setup_enables_proactive_audio_and_natural_vad() {
        let payload = gemini_setup_payload(&LiveSessionConfig {
            model: "gemini-2.5-flash-native-audio-preview-12-2025".to_string(),
            system_prompt: Some("Ignore chatter".to_string()),
            speak_replies: false,
            sample_rate_hz: 16000,
        });
        assert_eq!(payload["setup"]["proactivity"]["proactiveAudio"], true);
        let aad = &payload["setup"]["realtimeInputConfig"]["automaticActivityDetection"];
        assert_eq!(aad["disabled"], false);
        assert_eq!(aad["startOfSpeechSensitivity"], "START_SENSITIVITY_HIGH");
        assert_eq!(aad["endOfSpeechSensitivity"], "END_SENSITIVITY_LOW");
        assert_eq!(aad["prefixPaddingMs"], 300);
        assert_eq!(aad["silenceDurationMs"], 800);
    }

    #[test]
    fn openai_session_update_uses_semantic_vad() {
        let payload = openai_session_update_payload(&LiveSessionConfig {
            model: "gpt-4o-realtime-preview".to_string(),
            system_prompt: None,
            speak_replies: false,
            sample_rate_hz: 16000,
        });
        assert_eq!(payload["type"], "session.update");
        let vad = &payload["session"]["turn_detection"];
        assert_eq!(vad["type"], "semantic_vad");
        assert_eq!(vad["eagerness"], "auto");
        assert_eq!(vad["create_response"], true);
        assert_eq!(vad["interrupt_response"], true);
    }

    #[tokio::test]
    async fn gemini_live_loopback_ws_roundtrip() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("accept");
            let mut ws = tokio_tungstenite::accept_async(stream)
                .await
                .expect("ws accept");

            let setup_msg = ws.next().await.expect("setup").expect("msg");
            let setup_json: Value =
                serde_json::from_str(setup_msg.to_text().expect("text")).expect("json");
            assert!(setup_json.get("setup").is_some());
            assert_eq!(setup_json["setup"]["proactivity"]["proactiveAudio"], true);
            assert_eq!(
                setup_json["setup"]["realtimeInputConfig"]["automaticActivityDetection"]["endOfSpeechSensitivity"],
                "END_SENSITIVITY_LOW"
            );

            let frame_msg = ws.next().await.expect("frame").expect("msg");
            let frame_json: Value =
                serde_json::from_str(frame_msg.to_text().expect("text")).expect("json");
            assert!(frame_json["realtimeInput"]["video"]["data"].is_string());

            let audio_msg = ws.next().await.expect("audio").expect("msg");
            let audio_text = audio_msg.to_text().expect("text");
            assert!(
                !audio_text.contains("activityStart"),
                "interrupt() must not emit activityStart: {audio_text}"
            );
            let audio_json: Value = serde_json::from_str(audio_text).expect("json");
            assert!(audio_json["realtimeInput"]["audio"]["data"].is_string());

            ws.send(Message::Text(
                json!({
                    "serverContent": {
                        "inputTranscription": { "text": "open terminal", "finished": true }
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send transcript");

            ws.send(Message::Text(
                json!({
                    "toolCall": {
                        "functionCalls": [{
                            "name": "desktop_action",
                            "args": {
                                "action": {
                                    "kind": "capture"
                                }
                            }
                        }]
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send action");

            let _close = ws.next().await;
        });

        let provider = GeminiLiveProvider::default().with_endpoint(format!("ws://{addr}"));
        let session = provider
            .connect(&LiveSessionConfig {
                model: "gemini-2.5-flash-native-audio-preview-12-2025".to_string(),
                system_prompt: Some("Be helpful".to_string()),
                speak_replies: false,
                sample_rate_hz: 16000,
            })
            .await
            .expect("connect");

        session
            .send_frame("image/jpeg", b"fake-jpeg")
            .await
            .expect("send_frame");
        session.interrupt().await.expect("interrupt");
        session.send_audio(&[1, 2, 3, 4]).await.expect("send_audio");

        let ev1 = tokio::time::timeout(std::time::Duration::from_secs(5), session.next_event())
            .await
            .expect("ev1 timeout")
            .expect("ev1")
            .expect("some");
        assert_eq!(
            ev1,
            LiveEvent::Transcript {
                text: "open terminal".to_string(),
                is_final: true
            }
        );

        let ev2 = tokio::time::timeout(std::time::Duration::from_secs(5), session.next_event())
            .await
            .expect("ev2 timeout")
            .expect("ev2")
            .expect("some");
        match ev2 {
            LiveEvent::Actions { actions, .. } => assert_eq!(actions.len(), 1),
            other => panic!("expected Actions, got {other:?}"),
        }

        session.close().await.expect("close");
        tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .expect("server timeout")
            .expect("server");
    }

    #[tokio::test]
    async fn openai_realtime_loopback_ws_roundtrip() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("accept");
            let mut ws = tokio_tungstenite::accept_async(stream)
                .await
                .expect("ws accept");

            let update_msg = ws.next().await.expect("update").expect("msg");
            let update_json: Value =
                serde_json::from_str(update_msg.to_text().expect("text")).expect("json");
            assert_eq!(update_json["type"], "session.update");
            assert_eq!(
                update_json["session"]["turn_detection"]["type"],
                "semantic_vad"
            );
            assert_eq!(
                update_json["session"]["turn_detection"]["eagerness"],
                "auto"
            );

            let frame1_msg = ws.next().await.expect("frame1").expect("msg");
            let frame1_json: Value =
                serde_json::from_str(frame1_msg.to_text().expect("text")).expect("json");
            assert_eq!(frame1_json["type"], "conversation.item.create");
            assert_eq!(frame1_json["item"]["id"], "frame-1");

            let frame2_msg = ws.next().await.expect("frame2").expect("msg");
            let frame2_json: Value =
                serde_json::from_str(frame2_msg.to_text().expect("text")).expect("json");
            assert_eq!(frame2_json["type"], "conversation.item.create");
            assert_eq!(frame2_json["item"]["id"], "frame-2");

            let delete_msg = ws.next().await.expect("delete").expect("msg");
            let delete_json: Value =
                serde_json::from_str(delete_msg.to_text().expect("text")).expect("json");
            assert_eq!(delete_json["type"], "conversation.item.delete");
            assert_eq!(delete_json["item_id"], "frame-1");

            let frame3_msg = ws.next().await.expect("frame3").expect("msg");
            let frame3_json: Value =
                serde_json::from_str(frame3_msg.to_text().expect("text")).expect("json");
            assert_eq!(frame3_json["type"], "conversation.item.create");
            assert_eq!(frame3_json["item"]["id"], "frame-3");

            let cancel_msg = ws.next().await.expect("cancel").expect("msg");
            let cancel_json: Value =
                serde_json::from_str(cancel_msg.to_text().expect("text")).expect("json");
            assert_eq!(cancel_json["type"], "response.cancel");

            let audio_msg = ws.next().await.expect("audio").expect("msg");
            let audio_json: Value =
                serde_json::from_str(audio_msg.to_text().expect("text")).expect("json");
            assert_eq!(audio_json["type"], "input_audio_buffer.append");

            ws.send(Message::Text(
                json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "click submit"
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send transcript");

            ws.send(Message::Text(
                json!({
                    "type": "response.done",
                    "response": {
                        "output": [{
                            "type": "function_call",
                            "name": "desktop_action",
                            "arguments": "{\"action\":{\"kind\":\"capture\"}}"
                        }]
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send action");

            let _close = ws.next().await;
        });

        let provider = OpenAiRealtimeProvider::default().with_endpoint(format!("ws://{addr}"));
        let session = provider
            .connect(&LiveSessionConfig {
                model: "gpt-4o-realtime-preview".to_string(),
                system_prompt: None,
                speak_replies: false,
                sample_rate_hz: 16000,
            })
            .await
            .expect("connect");

        session
            .send_frame("image/jpeg", b"fake-jpeg-1")
            .await
            .expect("send_frame 1");
        session
            .send_frame("image/jpeg", b"fake-jpeg-2")
            .await
            .expect("send_frame 2");
        session
            .send_frame("image/jpeg", b"fake-jpeg-3")
            .await
            .expect("send_frame 3");
        session.interrupt().await.expect("interrupt");
        session.send_audio(&[5, 6, 7, 8]).await.expect("send_audio");

        let ev1 = tokio::time::timeout(std::time::Duration::from_secs(5), session.next_event())
            .await
            .expect("ev1 timeout")
            .expect("ev1")
            .expect("some");
        assert_eq!(
            ev1,
            LiveEvent::Transcript {
                text: "click submit".to_string(),
                is_final: true
            }
        );

        let ev2 = tokio::time::timeout(std::time::Duration::from_secs(5), session.next_event())
            .await
            .expect("ev2 timeout")
            .expect("ev2")
            .expect("some");
        match ev2 {
            LiveEvent::Actions { actions, .. } => assert_eq!(actions.len(), 1),
            other => panic!("expected Actions, got {other:?}"),
        }

        session.close().await.expect("close");
        tokio::time::timeout(std::time::Duration::from_secs(5), server)
            .await
            .expect("server timeout")
            .expect("server");
    }

    #[test]
    fn parse_gemini_event_extracts_all_multipart_events() {
        let audio_b64 = BASE64.encode(b"\x01\x02\x03\x04");
        let payload = json!({
            "serverContent": {
                "modelTurn": {
                    "parts": [
                        { "inlineData": { "mimeType": "audio/pcm", "data": audio_b64 } },
                        { "text": "hello world" }
                    ]
                }
            },
            "toolCall": {
                "functionCalls": [
                    {
                        "name": "desktop_action",
                        "args": { "action": { "kind": "click", "x": 10, "y": 20 } }
                    }
                ]
            }
        });
        let events = parse_gemini_event(&payload);
        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[0],
            LiveEvent::ReplyAudio { mime_type, bytes } if mime_type == "audio/pcm" && bytes == b"\x01\x02\x03\x04"
        ));
        assert!(matches!(
            &events[1],
            LiveEvent::ReplyText { text } if text == "hello world"
        ));
        assert!(matches!(&events[2], LiveEvent::Actions { actions, .. } if actions.len() == 1));
    }
}
