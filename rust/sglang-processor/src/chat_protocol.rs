//! Request protocol helpers shared across chat rendering and parsing.

#[cfg(feature = "render")]
use serde_json::Value;

/// Content part types that carry multimodal media.
#[cfg(feature = "render")]
pub(crate) const MEDIA_PART_TYPES: &[&str] = &[
    "image_url",
    "input_image",
    "video_url",
    "audio_url",
    "input_audio",
];

/// Whether a content part's `type` denotes multimodal media.
#[cfg(feature = "render")]
pub(crate) fn is_media_part_type(kind: &str) -> bool {
    MEDIA_PART_TYPES.contains(&kind)
}

/// pydantic's lax `bool`: booleans, 0 and 1, and the yes/no words in any case.
#[cfg(feature = "render")]
pub(crate) fn pydantic_bool(value: &Value) -> Result<bool, String> {
    let parsed = match value {
        Value::Bool(value) => Some(*value),
        Value::Number(number) => match number.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    };
    parsed.ok_or_else(|| format!("expected a boolean, got {value}"))
}
