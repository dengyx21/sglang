//! Hunyuan's effort normalization in `parser/hunyuan_reasoning.py`.

use std::collections::HashMap;

use serde_json::Value;

const DISABLE_EFFORT_VALUES: &[&str] = &["none", "no_think"];

pub(in crate::render) fn is_parser(parser: &str) -> bool {
    parser.eq_ignore_ascii_case("hunyuan")
}

pub(in crate::render) fn matches_template(source: &str) -> bool {
    ["reasoning_effort", "reasoning_mode_token", "no_think"]
        .iter()
        .all(|marker| source.contains(marker))
}

/// Legacy conversation prefix policy for `--reasoning-parser hunyuan`:
/// enabled by default only when the checkpoint template also matches Hunyuan.
pub(in crate::render) fn legacy_effort_toggle(
    parser: &str,
    checkpoint: Option<&str>,
) -> Option<(bool, &'static [&'static str])> {
    if !is_parser(parser) {
        return None;
    }
    let default_enabled = checkpoint
        .is_some_and(|source| super::ModelEffort::detect(source) == super::ModelEffort::Hunyuan);
    Some((default_enabled, DISABLE_EFFORT_VALUES))
}

pub(in crate::render) fn apply(
    effort: Option<&Value>,
    kwargs: &mut HashMap<String, Value>,
) -> Result<(), String> {
    let effort = effort.filter(|value| !value.is_null()).or_else(|| {
        kwargs
            .get("reasoning_effort")
            .filter(|value| !value.is_null())
    });
    let normalized = match (effort, effort.and_then(Value::as_str)) {
        (None, _) if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) => "no_think",
        (None, _) | (_, Some("medium" | "high" | "xhigh" | "max")) => "high",
        (_, Some("none" | "no_think")) => "no_think",
        (_, Some("minimal" | "low")) => "low",
        _ => {
            return Err(
                "Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max"
                    .into(),
            );
        }
    };
    kwargs.insert("reasoning_effort".into(), normalized.into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};

    use super::{apply, is_parser, legacy_effort_toggle, matches_template};
    use crate::render::{
        ChatFormatter, ChatFormatterOptions, ChatPrepareOptions, TemplateError,
        ValidatedTokenizeChat, select_chat_formatter,
    };

    struct TempCheckpoint(PathBuf);

    impl TempCheckpoint {
        fn new(chat_template: &str, legacy: bool) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("sglang-hunyuan-test-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let config = if legacy {
                json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
            } else {
                json!({})
            };
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            std::fs::write(
                dir.join("tokenizer_config.json"),
                json!({"chat_template": chat_template}).to_string(),
            )
            .unwrap();
            Self(dir)
        }

        fn formatter(&self, parser: Option<&str>, chat_template: Option<&str>) -> ChatFormatter {
            select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: self.0.to_string_lossy().into_owned(),
                chat_template: chat_template.map(str::to_owned),
                reasoning_parser: parser.map(str::to_owned),
                ..Default::default()
            })
            .0
            .unwrap()
        }
    }

    impl Drop for TempCheckpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parser_and_template_detection_match_python_rules() {
        assert!(is_parser("hunyuan"));
        assert!(is_parser("Hunyuan"));
        assert!(!is_parser("qwen3"));

        assert!(matches_template(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}"
        ));
        assert!(!matches_template("{{ reasoning_effort }}{{ no_think }}"));
        assert!(!matches_template(
            "{{ reasoning_mode_token }}{{ reasoning_effort }}"
        ));

        assert_eq!(legacy_effort_toggle("qwen3", None), None);
        assert_eq!(
            legacy_effort_toggle("HUNYUAN", None),
            Some((false, &["none", "no_think"][..]))
        );
        assert_eq!(
            legacy_effort_toggle(
                "hunyuan",
                Some("{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}")
            ),
            Some((true, &["none", "no_think"][..]))
        );
    }

    #[test]
    fn maps_all_supported_efforts_and_rejects_invalid_values() {
        for (input, expected) in [
            (None, "high"),
            (Some(json!(null)), "high"),
            (Some(json!("none")), "no_think"),
            (Some(json!("no_think")), "no_think"),
            (Some(json!("minimal")), "low"),
            (Some(json!("low")), "low"),
            (Some(json!("medium")), "high"),
            (Some(json!("high")), "high"),
            (Some(json!("xhigh")), "high"),
            (Some(json!("max")), "high"),
        ] {
            let mut kwargs = HashMap::new();
            apply(input.as_ref(), &mut kwargs).unwrap();
            assert_eq!(kwargs.get("reasoning_effort"), Some(&json!(expected)));
        }

        for invalid in [json!("ultra"), json!("off"), json!(0.5), json!(true)] {
            let mut kwargs = HashMap::new();
            assert!(apply(Some(&invalid), &mut kwargs).is_err(), "{invalid}");
        }
    }

    #[test]
    fn enable_thinking_false_without_effort_uses_no_think() {
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(None, &mut kwargs).unwrap();
        assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("no_think")));

        // An explicit effort still takes precedence over enable_thinking=false.
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(Some(&json!("low")), &mut kwargs).unwrap();
        assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("low")));

        // Request effort takes precedence over kwargs.reasoning_effort.
        let mut kwargs = HashMap::from([("reasoning_effort".to_owned(), json!("ultra"))]);
        apply(Some(&json!("minimal")), &mut kwargs).unwrap();
        assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("low")));
    }

    #[test]
    fn jinja_chat_tokenize_and_pretokenized_validation_honor_case_insensitive_parser() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
            false,
        );
        let fmt = dir.formatter(Some("HuNyUaN"), None);
        let defaults = HashMap::new();

        // Request effort wins over chat_template_kwargs.reasoning_effort on both chat and tokenize.
        let req = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "ultra"},
        });
        assert_eq!(
            fmt.prepare_chat(&req, &defaults).unwrap().into_text(),
            "low"
        );
        let tok_chat =
            ValidatedTokenizeChat::new(req.clone(), ChatPrepareOptions::default()).unwrap();
        assert_eq!(
            tok_chat
                .prepare(&fmt, &defaults, false)
                .unwrap()
                .into_text(),
            "low"
        );
        assert_eq!(
            fmt.prepare_chat_format(req, &defaults, true, false, ChatPrepareOptions::default())
                .unwrap()
                .into_text(),
            "low"
        );

        // `enable_thinking: false` maps to `"no_think"` when effort is unset.
        let disabled = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        assert_eq!(
            fmt.prepare_chat(&disabled, &defaults).unwrap().into_text(),
            "no_think"
        );

        // Invalid effort is rejected on chat, tokenize, and pretokenized input_ids.
        let invalid = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "ultra",
        });
        assert!(matches!(
            fmt.prepare_chat(&invalid, &defaults),
            Err(TemplateError::Renderer { .. })
        ));
        let tok_invalid =
            ValidatedTokenizeChat::new(invalid.clone(), ChatPrepareOptions::default()).unwrap();
        assert!(matches!(
            tok_invalid.prepare(&fmt, &defaults, false),
            Err(TemplateError::Renderer { .. })
        ));
        let mut pretokenized = invalid;
        pretokenized["input_ids"] = json!([1, 2]);
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(
                Some(&fmt),
                &pretokenized,
                None,
                &defaults,
                false,
            ),
            Err(TemplateError::Renderer { .. })
        ));
    }

    #[test]
    fn legacy_toggle_respects_hunyuan_checkpoint_and_suppression() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}\
             {{ enable_thinking | default(false) }}",
            true,
        );
        let defaults = HashMap::new();
        let req_default = json!({"messages": [{"role": "user", "content": "red"}]});
        let req_none = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "none",
        });
        let req_invalid = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "ultra",
        });

        // Hunyuan checkpoint + hunyuan parser: enabled by default, disabled on "none", rejects "ultra".
        let hunyuan_legacy = dir.formatter(Some("HUNYUAN"), Some("llama-2"));
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&req_default, &defaults),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));
        assert_eq!(
            hunyuan_legacy
                .prepare_chat(&req_none, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&req_invalid, &defaults),
            Err(TemplateError::Renderer { .. })
        ));

        // Hunyuan checkpoint + non-hunyuan parser suppresses the generic legacy toggle.
        let kimi_legacy = dir.formatter(Some("kimi_k2"), Some("llama-2"));
        let res = kimi_legacy
            .prepare_chat(&req_default, &defaults)
            .map(crate::render::PreparedChat::into_text);
        assert_eq!(res.ok().as_deref(), Some("[INST] red [/INST]"));

        // Non-Hunyuan checkpoint + hunyuan parser: off by default, accepts "none" without prefix.
        let plain_dir = TempCheckpoint::new("{{ messages[0].content }}", true);
        let plain_hunyuan = plain_dir.formatter(Some("hunyuan"), Some("llama-2"));
        assert_eq!(
            plain_hunyuan
                .prepare_chat(&req_default, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert_eq!(
            plain_hunyuan
                .prepare_chat(&req_none, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        let _: Value = req_invalid;
    }
}
