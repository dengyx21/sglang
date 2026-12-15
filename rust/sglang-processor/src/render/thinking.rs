//! Thinking-mode defaults read from a Jinja chat template.

use std::collections::HashMap;

use serde_json::Value;

mod default_filters;
use self::default_filters::DefaultFilters;
pub(super) use self::default_filters::{PreprocessedJinja, preprocess_hf_jinja};
use super::models::ModelEffort;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ThinkingPolicy {
    #[default]
    Unknown,
    Always,
    TemplateToggle {
        key: &'static str,
        default_enabled: bool,
    },
    NativeToggle {
        default_enabled: bool,
        named_tool_disables: bool,
    },
    ReasoningEffort,
}

impl ThinkingPolicy {
    pub(super) fn apply(
        self,
        args: &mut Option<HashMap<String, Value>>,
        named_tool_choice: bool,
    ) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Always => Some(true),
            Self::TemplateToggle {
                key,
                default_enabled,
            } => {
                let enabled = args
                    .as_ref()
                    .and_then(|args| args.get(key))
                    .and_then(Value::as_bool)
                    .unwrap_or(default_enabled);
                args.get_or_insert_default()
                    .insert(key.to_owned(), Value::Bool(enabled));
                Some(enabled)
            }
            Self::NativeToggle {
                default_enabled,
                named_tool_disables,
            } => {
                let enabled = if named_tool_disables && named_tool_choice {
                    false
                } else {
                    dynamo_renderer::thinking_bool_from_args(args.as_ref())
                        .unwrap_or(default_enabled)
                };
                args.get_or_insert_default()
                    .insert("thinking".to_owned(), Value::Bool(enabled));
                Some(enabled)
            }
            Self::ReasoningEffort => Some(
                args.as_ref()
                    .and_then(|args| args.get("reasoning_effort"))
                    .is_some_and(|effort| effort.as_str() != Some("none")),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ThinkingTemplates {
    default: ThinkingPolicy,
    tool_use: Option<ThinkingPolicy>,
}

impl ThinkingTemplates {
    pub(crate) fn native(default_enabled: bool, named_tool_disables: bool) -> Self {
        let policy = ThinkingPolicy::NativeToggle {
            default_enabled,
            named_tool_disables,
        };
        Self {
            default: policy,
            tool_use: Some(policy),
        }
    }

    pub(crate) fn always() -> Self {
        Self {
            default: ThinkingPolicy::Always,
            tool_use: Some(ThinkingPolicy::Always),
        }
    }

    /// The policy a request without tools renders under.
    pub(super) fn default_policy(self) -> ThinkingPolicy {
        self.default
    }

    pub(super) fn for_request(self, tools_enabled: bool) -> ThinkingPolicy {
        if tools_enabled {
            self.tool_use.unwrap_or(self.default)
        } else {
            self.default
        }
    }

    pub(super) fn from_config(config: &Value) -> Self {
        let Some(template) = config.get("chat_template").and_then(Value::as_str) else {
            return Self::default();
        };
        let policy = detect_thinking_policy(template);
        Self {
            default: policy,
            tool_use: Some(policy),
        }
    }
}

/// Template rules checked before ordinary thinking toggles
/// (`template_detection.py::REASONING_MODE_RULES` items 1..=5).
pub(super) fn fixed_checkpoint_policy(source: &str) -> Option<ThinkingPolicy> {
    if always_thinks(source) || super::models::is_glm53(source) {
        Some(ThinkingPolicy::Always)
    } else if source.contains("reasoning_effort") && source.contains("[THINK]") {
        Some(ThinkingPolicy::ReasoningEffort)
    } else {
        None
    }
}

fn always_thinks(template: &str) -> bool {
    ["<ifm|think>", "<ifm|think_fast>", "reasoning_effort"]
        .iter()
        .all(|marker| template.contains(marker))
        || template.contains("<|channel|>")
        // `force_reasoning_pattern` matches the escaped `\n` a Jinja string
        // literal spells, not a newline in the template's own text.
        || (!template.contains("thinking")
            && template.contains(r"<|im_start|>assistant\n<think>\n"))
}

/// `template_detection.py::_is_qwen4`: Qwen4's tokenizer-compat Jinja template.
fn is_qwen4_template(template: &str) -> bool {
    template.contains("Reasoning effort is set to ")
        && template.contains("preserve_thinking")
        && template.contains("<function=")
        && template.contains("<parameter=")
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DetectedReasoningMode {
    pub(super) policy: ThinkingPolicy,
    pub(super) effort: ModelEffort,
}

/// Evaluate `parser/template_detection.py::REASONING_MODE_RULES`.
pub(super) fn detect_reasoning_mode(template: &str) -> DetectedReasoningMode {
    if let Some(policy) = fixed_checkpoint_policy(template) {
        return DetectedReasoningMode {
            policy,
            effort: ModelEffort::Default,
        };
    }
    if super::models::hunyuan::matches_template(template) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::Unknown,
            effort: ModelEffort::Hunyuan,
        };
    }
    let filters = DefaultFilters::parse(template);
    detect_toggle_policy(template, filters.as_ref()).unwrap_or_default()
}

fn detect_thinking_policy(template: &str) -> ThinkingPolicy {
    detect_reasoning_mode(template).policy
}

/// Shared HF (`detect_reasoning_mode`) and legacy (`legacy_template_toggle`)
/// toggle detection (`template_detection.py` rules 7..=12).
fn detect_toggle_policy(
    template: &str,
    filters: Option<&DefaultFilters>,
) -> Option<DetectedReasoningMode> {
    let toggle =
        |key: &'static str, default_enabled: bool, effort: ModelEffort| DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key,
                default_enabled,
            },
            effort,
        };
    if is_qwen4_template(template) {
        return Some(toggle("enable_thinking", true, ModelEffort::Default));
    }
    if filters.is_some_and(|f| f.has("enable_thinking", false)) {
        return Some(toggle("enable_thinking", false, ModelEffort::Default));
    }
    if super::models::nemotron::matches_template(template) {
        return Some(toggle("enable_thinking", true, ModelEffort::Nemotron));
    }
    for key in ["enable_thinking", "thinking"] {
        if filters.is_some_and(|f| f.has(key, false)) {
            return Some(toggle(key, false, ModelEffort::Default));
        }
        if has_raw_toggle_default_true(template, key) || filters.is_some_and(|f| f.has(key, true)) {
            return Some(toggle(key, true, ModelEffort::Default));
        }
    }
    None
}

/// `template_detection.py::REASONING_MODE_RULES` raw checkpoint toggle rules
/// used by the legacy conversation path when inspecting the checkpoint's Jinja
/// template, complementing `detect_reasoning_mode`.
pub(super) fn legacy_template_toggle(template: &str) -> ThinkingPolicy {
    let filters = DefaultFilters::parse(template);
    if let Some(detected) = detect_toggle_policy(template, filters.as_ref()) {
        return detected.policy;
    }
    // Preserve the fallback only for unsupported syntax where a request
    // variable may actually be the target of a default filter.
    if filters.is_none()
        && (contains_word(template, "enable_thinking") || contains_word(template, "thinking"))
    {
        return ThinkingPolicy::Always;
    }
    ThinkingPolicy::Unknown
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let is_word_char = |c: char| c.is_alphanumeric() || c == '_';
    haystack.match_indices(word).any(|(idx, _)| {
        let before_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        let after_ok = haystack[idx + word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        before_ok && after_ok
    })
}

fn skip_ws(s: &str) -> &str {
    s.trim_start_matches(char::is_whitespace)
}

fn strip_ws1(s: &str) -> Option<&str> {
    let rest = skip_ws(s);
    (rest.len() < s.len()).then_some(rest)
}

fn strip_word_ws1<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    strip_ws1(s.strip_prefix(word)?)
}

fn starts_with_quoted_hybrid(s: &str) -> bool {
    let bytes = s.as_bytes();
    matches!(bytes.first(), Some(b'\'' | b'"'))
        && s[1..].starts_with("hybrid")
        && matches!(bytes.get(1 + "hybrid".len()), Some(b'\'' | b'"'))
}

/// Case-sensitive raw-text regex rules matching
/// `python/sglang/srt/parser/template_detection.py:338-371`.
fn has_raw_toggle_default_true(template: &str, key: &str) -> bool {
    let allow_hybrid = key == "enable_thinking";

    // `set\s+{key}\s*=\s*{key}\s+if\s+{key}\s+is\s+defined\s+else\s+(?:true|True|['"]hybrid['"])`
    if template.match_indices("set").any(|(idx, _)| {
        let Some(s) = strip_word_ws1(&template[idx..], "set") else {
            return false;
        };
        let Some(s) = s.strip_prefix(key).map(skip_ws) else {
            return false;
        };
        let Some(s) = s.strip_prefix('=').map(skip_ws) else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, key) else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "if") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, key) else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "is") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "defined") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "else") else {
            return false;
        };
        s.starts_with("true")
            || s.starts_with("True")
            || (allow_hybrid && starts_with_quoted_hybrid(s))
    }) {
        return true;
    }

    // `{key}\s+is\s+defined\s+and\s+(?:{key}\s+is\s+false|not\s+{key})`
    if template.match_indices(key).any(|(idx, _)| {
        let Some(s) = strip_word_ws1(&template[idx..], key) else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "is") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "defined") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "and") else {
            return false;
        };
        let branch_a = strip_word_ws1(s, key)
            .and_then(|s| strip_word_ws1(s, "is"))
            .is_some_and(|s| s.starts_with("false"));
        let branch_b = strip_word_ws1(s, "not").is_some_and(|s| s.starts_with(key));
        branch_a || branch_b
    }) {
        return true;
    }

    // `{key}\s+is\s+not\s+defined\s+or\s+{key}`
    if template.match_indices(key).any(|(idx, _)| {
        let Some(s) = strip_word_ws1(&template[idx..], key) else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "is") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "not") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "defined") else {
            return false;
        };
        let Some(s) = strip_word_ws1(s, "or") else {
            return false;
        };
        s.starts_with(key)
    }) {
        return true;
    }

    // `namespace\([^)]*{key}\s*=\s*true`
    template.match_indices("namespace(").any(|(idx, _)| {
        let after = &template[idx + "namespace(".len()..];
        let inside = after.split(')').next().unwrap_or(after);
        inside.match_indices(key).any(|(k_idx, _)| {
            inside[k_idx + key.len()..]
                .trim_start_matches(char::is_whitespace)
                .strip_prefix('=')
                .map(skip_ws)
                .is_some_and(|s| s.starts_with("true"))
        })
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        ThinkingPolicy, ThinkingTemplates, detect_reasoning_mode, detect_thinking_policy,
        legacy_template_toggle,
    };

    #[test]
    fn thinking_toggle_detection_matches_template_defaults() {
        for (template, key, default_enabled) in [
            (
                "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}",
                "enable_thinking",
                false,
            ),
            (
                "{%- if enable_thinking is not defined -%}{%- set enable_thinking = true -%}{%- endif -%}",
                "enable_thinking",
                true,
            ),
            (
                "{%- if not enable_thinking is defined -%}{%- set enable_thinking = False -%}{%- endif -%}",
                "enable_thinking",
                false,
            ),
            (
                "{%- if enable_thinking is undefined -%}{%- set enable_thinking = True -%}{%- endif -%}",
                "enable_thinking",
                true,
            ),
            (
                "{%- if thinking is not defined -%}{%- set thinking = false -%}{%- endif -%}",
                "thinking",
                false,
            ),
            (
                "{%- if thinking is undefined -%}{%- set thinking = true -%}{%- endif -%}",
                "thinking",
                true,
            ),
        ] {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                },
                "{template}"
            );
        }
        // Competing writes, missing assignments, comments, raw blocks, and strings are rejected.
        let guarded = "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}";
        for template in [
            "{% if enable_thinking is not defined %}text{% endif %}".to_owned(),
            format!("{guarded}{{% set enable_thinking = true %}}"),
            format!("{{# {guarded} #}}"),
            format!("{{% raw %}}{guarded}{{% endraw %}}"),
            format!("{{{{ '{guarded}' }}}}"),
            "{{ messages }}".to_owned(),
        ] {
            assert_eq!(
                detect_thinking_policy(&template),
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }

    #[test]
    fn thinking_default_filters_match_python_semantics() {
        let cases = [
            ("{{ enable_thinking | d(true) }}", true),
            ("{{ enable_thinking|default(false) }}", false),
            ("{{ enable_thinking | default(true, false) }}", true),
            ("{{ enable_thinking | default(false, true) }}", false),
            (
                "{{ enable_thinking | default(false, boolean=true) }}",
                false,
            ),
            (
                "{% if enable_thinking | default(false) %}x{% endif %}",
                false,
            ),
        ];
        for (template, default_enabled) in cases {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled,
                },
                "{template}"
            );
        }
    }

    #[test]
    fn thinking_detection_ignores_non_executable_toggle_text() {
        for template in [
            "{# {{ enable_thinking | default(false) }} #}{{ enable_thinking | default(true) }}",
            "{% raw %}{{ enable_thinking | default(false) }}{% endraw %}{{ enable_thinking | default(true) }}",
            "{{ 'enable_thinking | default(false)' }}{{ enable_thinking | default(true) }}",
            "{{ [enable_thinking] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ flags[enable_thinking] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ flags[enable_thinking:] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default('false', false) }}{{ enable_thinking | default(true) }}",
        ] {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                "{template}"
            );
        }
        assert_eq!(
            detect_thinking_policy("{{ enable_thinking | default(true, true) }}"),
            ThinkingPolicy::Unknown
        );
        assert_eq!(
            detect_thinking_policy("{% if enable_thinking %}think{% endif %}"),
            ThinkingPolicy::Unknown
        );
    }

    /// Only the escaped `\n` of a Jinja string literal forces reasoning, as
    /// Python's `force_reasoning_pattern` regex has it.
    #[test]
    fn forced_think_matches_only_the_escaped_newline() {
        assert_eq!(
            detect_thinking_policy(r"{{ '<|im_start|>assistant\n<think>\n' }}"),
            ThinkingPolicy::Always
        );
        assert_eq!(
            detect_thinking_policy("<|im_start|>assistant\n<think>\n"),
            ThinkingPolicy::Unknown
        );
    }

    #[test]
    fn channel_templates_are_always_on() {
        assert_eq!(
            detect_thinking_policy("<|start|>assistant<|channel|>analysis<|message|>"),
            ThinkingPolicy::Always
        );
    }

    #[test]
    fn toggle_regex_is_case_sensitive_and_supports_hybrid() {
        for (template, key) in [
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}",
                "enable_thinking",
            ),
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else True %}",
                "enable_thinking",
            ),
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else 'hybrid' %}",
                "enable_thinking",
            ),
            (
                r#"{% set enable_thinking = enable_thinking if enable_thinking is defined else "hybrid" %}"#,
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is defined and enable_thinking is false %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is defined and not enable_thinking %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is not defined or enable_thinking %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% set ns = namespace(enable_thinking=true) %}",
                "enable_thinking",
            ),
            (
                "{% set thinking = thinking if thinking is defined else true %}",
                "thinking",
            ),
            (
                "{% set thinking = thinking if thinking is defined else True %}",
                "thinking",
            ),
            (
                "{% if thinking is defined and thinking is false %}{% endif %}",
                "thinking",
            ),
            (
                "{% if thinking is defined and not thinking %}{% endif %}",
                "thinking",
            ),
            (
                "{% if thinking is not defined or thinking %}{% endif %}",
                "thinking",
            ),
            ("{% set ns = namespace(thinking=true) %}", "thinking"),
        ] {
            let expected = ThinkingPolicy::TemplateToggle {
                key,
                default_enabled: true,
            };
            assert_eq!(
                detect_reasoning_mode(template).policy,
                expected,
                "hf: {template}"
            );
            assert_eq!(
                legacy_template_toggle(template),
                expected,
                "legacy: {template}"
            );
        }

        // Case-mismatched spellings, `thinking` with `'hybrid'`, and closed
        // `namespace(...)` boundaries must not match.
        for template in [
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else TRUE %}",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else tRuE %}",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else 'HYBRID' %}",
            "{% set thinking = thinking if thinking is defined else 'hybrid' %}",
            r#"{% set thinking = thinking if thinking is defined else "hybrid" %}"#,
            "{% if enable_thinking is defined and enable_thinking is False %}{% endif %}",
            "{% if enable_thinking is defined and enable_thinking is FALSE %}{% endif %}",
            "{% if enable_thinking is NOT defined or enable_thinking %}{% endif %}",
            "{% set ns = namespace(enable_thinking=TRUE) %}",
            "{% set ns = namespace(enable_thinking=True) %}",
            "{% set ns = namespace(x=1) %}{% set enable_thinking = true %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "hf rejected: {template}"
            );
            assert_eq!(
                legacy_template_toggle(template),
                ThinkingPolicy::Unknown,
                "legacy rejected: {template}"
            );
        }
    }

    #[test]
    fn hf_and_legacy_toggle_detection_stay_unified() {
        use super::{DetectedReasoningMode, ModelEffort};

        let toggle_false = ThinkingPolicy::TemplateToggle {
            key: "enable_thinking",
            default_enabled: false,
        };
        let qwen4 = "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>\
            {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}";
        assert_eq!(
            detect_reasoning_mode(qwen4),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Default,
            }
        );
        assert_eq!(
            legacy_template_toggle(qwen4),
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            }
        );

        for template in [
            "{{ enable_thinking | default(false) }}",
            "{% generation %}{{ enable_thinking | default(false) }}{% endgeneration %}",
            "{% for m in messages %}{% if m.role == 'x' %}{% break %}{% endif %}{% endfor %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                toggle_false,
                "{template}"
            );
            assert_eq!(legacy_template_toggle(template), toggle_false, "{template}");
        }

        // Unsupported `{% do ... %}` stops AST default-filter parsing cleanly in both paths.
        for template in [
            "{{ [enable_thinking] | default(false) }}",
            "{{ flags[enable_thinking] | default(false) }}",
            r#"{{ enable_thinking | default(true, "{% generation %}") }}"#,
            "{% do items.append('x') %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "hf: {template}"
            );
            assert_eq!(
                legacy_template_toggle(template),
                ThinkingPolicy::Unknown,
                "legacy: {template}"
            );
        }

        // Array chat_template configs are ignored (flattened upstream by template selection).
        let array_cfg = json!({
            "chat_template": [{"name": "default", "template": "{{ enable_thinking | default(true) }}"}]
        });
        assert_eq!(
            ThinkingTemplates::from_config(&array_cfg).default_policy(),
            ThinkingPolicy::Unknown
        );
    }

    #[test]
    fn hunyuan_and_nemotron_effort_rules_respect_rule_precedence() {
        use super::{DetectedReasoningMode, ModelEffort};

        // Rules 1..=5 win before Rule 6 (Hunyuan).
        assert_eq!(
            detect_reasoning_mode(
                "{# <|channel|> reasoning_effort reasoning_mode_token no_think #}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::Always,
                effort: ModelEffort::Default,
            }
        );

        // Rule 6 (Hunyuan) wins before generic enable_thinking toggle.
        assert_eq!(
            detect_reasoning_mode(
                "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}\
                 {{ enable_thinking | default(false) }}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::Unknown,
                effort: ModelEffort::Hunyuan,
            }
        );

        // Rule 7 (Qwen4) wins before explicit enable_thinking default false.
        assert_eq!(
            detect_reasoning_mode(
                "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>\
                 {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Default,
            }
        );

        // Rule 8 (explicit enable_thinking default false) wins before Rule 9 (Nemotron),
        // including `if enable_thinking is not defined` via AST guarded default detection.
        for guard in [
            "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is undefined %}{% set enable_thinking = False %}{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(&format!(
                    "{{% set truncate_history_thinking = true %}}{{{{ low_effort }}}}{guard}"
                )),
                DetectedReasoningMode {
                    policy: ThinkingPolicy::TemplateToggle {
                        key: "enable_thinking",
                        default_enabled: false,
                    },
                    effort: ModelEffort::Default,
                },
                "{guard}"
            );
        }

        // Competing writes disqualify Rule 8, so Rule 9 (Nemotron) applies.
        assert_eq!(
            detect_reasoning_mode(
                "{% set truncate_history_thinking = true %}{{ low_effort }}\
                 {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}\
                 {% set enable_thinking = true %}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Nemotron,
            }
        );

        // Rule 9 (Nemotron) sets enable_thinking default true + Nemotron effort.
        assert_eq!(
            detect_reasoning_mode("{% set truncate_history_thinking = true %}{{ low_effort }}"),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Nemotron,
            }
        );
    }
}
