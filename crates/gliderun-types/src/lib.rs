//! Shared zero-IO domain, action, error, sanitization, and config types for Gliderun.
//!
//! This crate forms the acyclic root of the Gliderun workspace graph so policy,
//! providers, runtime, AXP server, CLI, and desktop crates share identical value
//! types with zero circular module dependencies.

pub mod action;
pub mod config;
pub mod domain;
pub mod error;
pub mod sanitize;

pub use action::{Action, ActionKind, AnnotationShape};
pub use config::{
    ActionSpeed, AllDisplaysMode, AxpEndpointConfig, CdpConfig, CustomProviderEntry,
    CustomVoiceConfig, DEFAULT_MAX_TURNS, ExecutionConfig, MAX_ALLOWED_TURNS,
    MAX_PREFERRED_LANGUAGES, PrivacyConfig, ProviderApi, ProviderSpec, ProvidersConfig,
    ResponseLanguagePolicy, RoutingProfile, RuntimeConfig, SpeculationConfig, System1Config,
    ThinkingLevel, VoiceConfig, format_llm_language_directive_for, language_display_name,
    normalize_language_code, validate_env_var_name,
};
pub use domain::{
    ALL_MONITORS_SENTINEL, ActionOutcome, ActionProposal, AxpCapabilityDescriptor, AxpInvokeResult,
    CompositeMonitorLayout, CompositeMonitorPlacement, ConversationTurn, EffectClass,
    ExecutionMechanism, ExecutionMode, ExecutionPhase, ExecutionScope, InputSource, Observation,
    ObservationFrame, ObservationIdentity, PinnedWindowTarget, Preconditions, ProposalOrigin,
    ProviderStatus, RecoveryLevel, ResourceRequirement, RiskLevel, RunPhase, SafetyBlockKind,
    SafetyDecision, SafetyPreset, SemanticJudgeVerdict, StepOutcomeKind, SubmissionPolicy,
    TargetInfo, TargetSource, TurnOutcome, select_best_mechanism,
};
pub use error::{GlideError, GlideResult};
pub use sanitize::{fence_untrusted_text, sanitize_untrusted_text};
