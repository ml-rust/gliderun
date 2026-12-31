//! Action safety gate, URL trust policy, and semantic safety judges for Gliderun.

pub mod safety;

pub use gliderun_types::{
    EffectClass, RiskLevel, SafetyBlockKind, SafetyDecision, SafetyPreset, SemanticJudgeVerdict,
    TargetInfo, TargetSource, fence_untrusted_text, sanitize_untrusted_text,
};
pub use safety::{
    HeuristicSemanticSafetyJudge, SafetyContext, SemanticSafetyJudge, TrustPolicy, WebUrlOrigin,
    default_safety_config_path, default_trusted_hosts, evaluate_action,
    evaluate_action_with_context, evaluate_web_url, evaluate_web_url_with_origin,
    host_matches_trusted, is_open_redirect_url, is_secure_role_or_name, is_terminal_name,
    is_terminal_window, load_trust_policy, needs_semantic_review, normalize_host,
    normalize_trusted_host, save_trust_policy,
};
