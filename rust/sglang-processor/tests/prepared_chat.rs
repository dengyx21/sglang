//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatPrepareOptions, PreparedChat, ProcessorError, TemplateError, TextTokenizer,
    ValidatedChat, ValidatedTokenizeChat,
};

#[derive(Default)]
struct CountingTokenizer(AtomicUsize);

impl TextTokenizer for CountingTokenizer {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<i32>, ProcessorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        assert!(special);
        assert_eq!(text, "suffix");
        Ok(vec![1, 42])
    }

    fn bos_token_id(&self) -> Option<i32> {
        Some(1)
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
        special: bool,
    ) -> Result<Vec<i32>, ProcessorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        assert!(!special);
        assert!(!segments.is_empty());
        Ok(vec![17])
    }
}

#[test]
fn encodes_each_prompt_once_and_reuses_recipe_ids() {
    let tokenizer = CountingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}]});
    assert_eq!(
        ChatFormatter::KimiK3
            .encode_chat_request(&req, &Default::default(), &tokenizer)
            .unwrap(),
        [17]
    );
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 1);
    let continued = PreparedChat::new(RenderedPrompt::text("prompt".into()), "suffix".into());
    assert_eq!(continued.encode(&tokenizer).unwrap(), [17, 42]);
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 3);

    let native = ChatFormatter::deepseek_v4(
        false,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let ids = native
        .encode_request(req.clone(), &Default::default())
        .unwrap()
        .unwrap();
    let prepared = native.prepare_chat(&req, &Default::default()).unwrap();
    assert!(!prepared.prompt.as_str().is_empty());
    assert_eq!(
        prepared.encode(&tokenizer).unwrap(),
        ids.into_iter().map(|id| id as i32).collect::<Vec<_>>()
    );
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 3);
}

#[test]
fn strict_kimi_decline_never_tokenizes_an_approximation() {
    let tokenizer = CountingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}],"chat_template_kwargs":{"padding":"max_length","max_length":8}});
    assert!(matches!(
        ChatFormatter::KimiK3.encode_chat_request(&req, &Default::default(), &tokenizer),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}

#[test]
fn template_load_errors_and_request_fallbacks_remain_distinct() {
    assert!(matches!(
        ChatFormatter::from_tokenizer_config(&json!({"chat_template":"{% if messages %}"})),
        Err(TemplateError::Renderer { .. })
    ));
    // Server default chat_template overrides and request fallbacks decline before
    // invoking the tokenizer.
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template":"{{ messages | length }}"
    }))
    .unwrap();
    let tokenizer = CountingTokenizer::default();
    let mut defaults = std::collections::HashMap::new();
    defaults.insert("chat_template".to_string(), json!("X"));
    let request = json!({"messages":[{"role":"user","content":[{"type":"text","text":"red"}]}]});
    assert!(matches!(
        formatter.encode_chat_request(&request, &defaults, &tokenizer),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}

#[test]
fn validated_chat_and_tokenize_chat_round_trip() {
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
    }))
    .unwrap();
    let invalid_user = json!({"messages":[{"role":"USER","content":"red"}]});
    assert!(ValidatedChat::new(invalid_user, ChatPrepareOptions::default()).is_err());

    let req =
        json!({"messages":[{"role":"SYSTEM","content":"red"},{"role":"user","content":"blue"}]});
    let validated = ValidatedChat::new(req.clone(), ChatPrepareOptions::default()).unwrap();
    assert_eq!(validated.body(), &req);
    let prepared = validated.prepare(&formatter, &Default::default()).unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");

    let tok_chat = ValidatedTokenizeChat::new(req, ChatPrepareOptions::default()).unwrap();
    let prepared = tok_chat
        .prepare(&formatter, &Default::default(), false)
        .unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");
}

#[test]
fn assistant_thinking_parts_fold_into_reasoning_content() {
    let string_fmt = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.reasoning_content | default('') }}:{{ m.content }}|{% endfor %}"
    }))
    .unwrap();
    let req = json!({"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"step1 "},
            {"type":"reasoning","text":"step2"},
            {"type":"text","text":"answer"}
        ]},
        {"role":"user","content":"next"}
    ]});
    let text = string_fmt
        .prepare_chat(&req, &Default::default())
        .unwrap()
        .into_text();
    assert_eq!(text, "user::hi|assistant:step1 step2:answer|user::next|");

    // Non-assistant thinking/reasoning parts are rejected with 400.
    let bad = json!({"messages":[{"role":"user","content":[{"type":"thinking","thinking":"x"}]}]});
    assert!(matches!(
        string_fmt.prepare_chat(&bad, &Default::default()),
        Err(TemplateError::Renderer { .. })
    ));
}
