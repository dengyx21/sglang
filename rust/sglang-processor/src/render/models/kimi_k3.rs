//! Kimi K3 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{engine_message, pydantic_bool, tool_arguments};
use super::template_context::prints_unlike_python;
use crate::py::py_truthy;
use crate::render::template::{ChatInput, template_reasoning_args};
use crate::render::{PreparedChat, RenderError};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];
const THINKING_EFFORTS_K31: [&str; 4] = ["low", "medium", "high", "max"];
const DUPLICATE_TEMPLATE_ARGS: [&str; 3] = ["conversation", "messages", "tools"];
const UNSUPPORTED_TOKENIZER_ARGS: [&str; 2] = ["padding", "return_tensors"];

/// Prepare a segmented K3 prompt and its separately encoded assistant prefix.
pub(crate) fn render(
    is_k31: bool,
    mut request: Value,
    defaults: &HashMap<String, Value>,
    input: ChatInput,
) -> Result<PreparedChat, RenderError> {
    validate_request(&request)?;
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let mut messages = messages
        .into_iter()
        .map(|message| prepare_message(engine_message(message), input))
        .collect::<Result<Vec<_>, _>>()?;
    let request = &request;
    // `_handle_last_assistant_message`, which K3 runs only to continue the turn.
    let mut prefix = String::new();
    if request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)?
        && let Some(last) = messages.last().filter(|m| m["role"] == "assistant")
        && let Some(content) = last["content"].as_str()
    {
        prefix = content.to_owned();
        messages.pop();
    }

    let (mut kwargs, effort) = template_reasoning_args(request, defaults, Default::default())?;
    let truncate_prompt_to = truncation(&kwargs)?;
    if let Some(arg) = DUPLICATE_TEMPLATE_ARGS
        .iter()
        .find(|arg| kwargs.contains_key(**arg))
    {
        return Err(RenderError::Failed(format!(
            "chat_template_kwargs duplicates Kimi K3 template argument {arg}"
        )));
    }
    if request["chat_template_kwargs"]
        .as_object()
        .is_some_and(|own| own.contains_key("chat_template"))
    {
        return Err(RenderError::Failed(
            "Request-supplied chat_template is not allowed.".into(),
        ));
    }
    if kwargs.contains_key("chat_template") {
        return Err(RenderError::Declined(
            "chat_template_kwargs.chat_template".into(),
        ));
    }
    // The remaining tokenizer options require Python's handling of padding or
    // output tensor types.
    if UNSUPPORTED_TOKENIZER_ARGS
        .iter()
        .any(|arg| kwargs.contains_key(*arg))
    {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs.get("thinking").is_none_or(py_truthy);
    let thinking_effort = resolve_effort(is_k31, &kwargs, effort.as_ref(), thinking)?;
    let tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => Some(
            tools
                .iter()
                .map(|tool| tool_dump(tool, input))
                .collect::<Result<Value, _>>()?,
        ),
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
    // `_validate_request` rejects a required choice without tools.
    if !has_tools
        && request["tool_choice"]
            .as_str()
            .is_some_and(|choice| choice.eq_ignore_ascii_case("required"))
    {
        return Err("tool_choice required needs tools".into());
    }
    // The encoder renders tool_choice="none" with or without tools, so a
    // client's explicit "none" reaches it either way. The "none" SGLang fills
    // in for a request without tools is never in the body, so it does not.
    let passes_tool_choice = match request["tool_choice"].as_str() {
        Some("required") => has_tools,
        Some("none") => true,
        _ => false,
    };
    if passes_tool_choice {
        kwargs
            .entry("tool_choice".into())
            .or_insert_with(|| request["tool_choice"].clone());
    }
    let request_format = response_format_dump(&request["response_format"]);
    // `_validate_request` rejects a `json_schema` format without a schema.
    if request_format
        .as_ref()
        .is_some_and(|f| f["type"] == "json_schema" && f["json_schema"]["schema"].is_null())
    {
        return Err("json_schema response format requires a schema".into());
    }
    // The encoder also takes a bare type name.
    let mut response_format = match kwargs.get("response_format") {
        Some(Value::String(kind)) => Some(json!({ "type": kind })),
        Some(format) => Some(format.clone()),
        None => request_format,
    };
    if let (Some(format), Some(schema)) = (
        response_format.as_mut().and_then(Value::as_object_mut),
        kwargs.get("response_schema"),
    ) {
        format.insert("json_schema".into(), json!({ "schema": schema }));
    }

    let encoder_input = KimiRequest {
        messages,
        tools,
        // The encoder renders only these choices; a named one stays a constraint.
        tool_choice: kwargs
            .get("tool_choice")
            .filter(|choice| matches!(choice.as_str(), Some("required" | "none")))
            .cloned(),
        response_format,
        args: HashMap::from([
            ("thinking".into(), thinking.into()),
            ("thinking_effort".into(), thinking_effort.into()),
        ]),
    };
    if (encoder_input.messages.iter())
        .chain(&encoder_input.tools)
        .chain(&encoder_input.response_format)
        .any(prints_unlike_python)
    {
        return Err(RenderError::Declined(
            "Kimi K3 numbers serde_json prints unlike Python".into(),
        ));
    }
    // SGLang renders every declared tool, whatever the tool_choice.
    let formatter = if is_k31 {
        KimiK3Formatter::new_k31(false)
    } else {
        KimiK3Formatter::new(false)
    };
    let prompt = formatter.render_prompt(&encoder_input).map_err(|error| {
        let msg = error.to_string();
        // Definite Python request validation errors fail with 400 rather
        // than declining to fallback.
        if msg.contains("does not support message role") || msg.contains("tool messages need") {
            RenderError::Failed(msg)
        } else {
            RenderError::Declined(format!("Kimi K3 formatter: {msg}"))
        }
    })?;
    let mut prepared = PreparedChat::new(prompt, prefix);
    prepared.chunking = crate::render::PromptChunking::KimiK3;
    prepared.truncate_prompt_to = truncate_prompt_to;
    Ok(prepared)
}

/// `tokenization_kimi.py` splits long text into 400k-char windows at 25k-char
/// runs. Only used internally by `crate::tokenizer`.
#[cfg(feature = "tokenizer")]
pub(crate) fn kimi_k3_chunks<'a>(
    segments: &[dynamo_tokenizers::EncodeSegment<'a>],
) -> Vec<dynamo_tokenizers::EncodeSegment<'a>> {
    use dynamo_tokenizers::EncodeSegment;
    let mut chunks = Vec::with_capacity(segments.len());
    for segment in segments {
        let mut start = 0;
        if segment.text.len() > 25_000 {
            let (mut run, mut was_space) = (0, false);
            for (index, (offset, ch)) in segment.text.char_indices().enumerate() {
                let space = ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch);
                run = if space == was_space { run + 1 } else { 1 };
                if (index > 0 && index % 400_000 == 0) || run > 25_000 {
                    chunks.push(EncodeSegment::new(
                        &segment.text[start..offset],
                        segment.allow_special,
                    ));
                    (start, run) = (offset, 1);
                }
                was_space = space;
            }
        }
        chunks.push(EncodeSegment::new(
            &segment.text[start..],
            segment.allow_special,
        ));
    }
    chunks
}

/// K3's `_truncate` slices IDs with `ids[:max_length]` when truncation is truthy.
fn truncation(kwargs: &HashMap<String, Value>) -> Result<Option<i64>, RenderError> {
    if !kwargs.get("truncation").is_some_and(py_truthy) {
        return Ok(None);
    }
    match kwargs.get("max_length") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(length)) => Ok(Some(i64::from(*length))),
        Some(Value::Number(length)) if length.is_i64() => Ok(length.as_i64()),
        // A positive integer larger than i64 cannot truncate an in-memory prompt.
        Some(Value::Number(length)) if length.is_u64() => Ok(Some(i64::MAX)),
        Some(_) => Err("Kimi K3 max_length must be an integer when truncation is enabled".into()),
    }
}

/// `KimiK3ChatEncodingAdapter.encode_messages`: explicit tokenizer levels
/// take precedence over OpenAI tiers mapped from the effective request effort.
fn resolve_effort(
    is_k31: bool,
    kwargs: &HashMap<String, Value>,
    effort: Option<&Value>,
    thinking: bool,
) -> Result<&'static str, RenderError> {
    let levels: &[&'static str] = if is_k31 {
        &THINKING_EFFORTS_K31
    } else {
        &THINKING_EFFORTS
    };
    if let Some(explicit) = kwargs.get("thinking_effort") {
        return match explicit {
            // Dynamo always renders an effort message when thinking is on.
            Value::Null if !thinking => Ok("max"),
            Value::Null => Err(RenderError::Declined("Kimi K3 null thinking_effort".into())),
            value => levels
                .iter()
                .copied()
                .find(|level| value == *level)
                .ok_or_else(|| {
                    format!("invalid chat_template_kwargs.thinking_effort {value}").into()
                }),
        };
    }
    if kwargs.get("thinking") == Some(&Value::Bool(false)) {
        return Ok("max");
    }
    match effort {
        None => Ok("max"),
        Some(value) => match value.as_str() {
            Some("minimal" | "low") => Ok("low"),
            Some("medium") if is_k31 => Ok("medium"),
            Some("medium" | "high") => Ok("high"),
            Some("none" | "xhigh" | "ultra" | "max") => Ok("max"),
            _ => Err(format!("unsupported Kimi K3 reasoning_effort {value}").into()),
        },
    }
}

/// `KimiK3ChatEncodingAdapter.validate_request` checks declarations before encoding.
pub(in crate::render) fn validate_request(request: &Value) -> Result<(), String> {
    for (index, message) in request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(tools) = message["tools"]
            .as_array()
            .filter(|tools| !tools.is_empty())
        else {
            continue;
        };
        let role = message["role"].as_str().unwrap_or_default();
        if !(role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")) {
            return Err(format!(
                "messages[{index}]: only a system or developer message can declare tools"
            ));
        }
        if py_truthy(&message["content"]) {
            return Err(format!(
                "messages[{index}]: a message that declares tools must have no content"
            ));
        }
        for tool in tools {
            let name = tool["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .as_bytes();
            if tool["type"] != "function"
                || name.is_empty()
                || name.len() > 256
                || !(name[0].is_ascii_alphabetic() || name[0] == b'_')
                || !name
                    .iter()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
            {
                return Err(format!(
                    "messages[{index}]: invalid function tool declaration"
                ));
            }
        }
    }
    let thinking = &request["thinking"];
    if !thinking.is_null()
        && !(thinking.is_object()
            && (thinking["type"].is_null()
                || matches!(
                    thinking["type"].as_str(),
                    Some("enabled" | "disabled" | "adaptive")
                )))
    {
        return Err("invalid thinking: expected an object whose type, if set, is enabled, disabled or adaptive".into());
    }
    Ok(())
}

/// `_prepare_kimi_k3_messages` on one dumped message, after
/// `normalize_assistant_tool_call_arguments(strict=False)`.
fn prepare_message(mut message: Value, input: ChatInput) -> Result<Value, RenderError> {
    if let Some(parts) = message["content"].as_array_mut() {
        // Media expands into image tokens only on the engine.
        if parts.iter().any(|part| {
            part["type"]
                .as_str()
                .is_some_and(crate::render::media::is_media_part_type)
        }) {
            return Err(RenderError::Declined("Kimi K3 media".into()));
        }
        if parts
            .iter()
            .any(|part| matches!(part["type"].as_str(), Some("thinking" | "reasoning")))
        {
            return Err(RenderError::Declined("thinking content parts".into()));
        }
        parts.retain(|part| part["type"] == "text");
    }
    neutralize(&mut message["content"]);
    if let Some(reasoning) = message.get_mut("reasoning_content") {
        neutralize(reasoning);
    }
    for arguments in tool_arguments(&mut message) {
        if let Some(text) = arguments.as_str().filter(|text| !text.is_empty()) {
            // Python uses `history_tool_call_arguments = "as_sent"` (`serving_kimi_k3.py`),
            // preserving raw JSON literal bytes for non-string values and keeping
            // duplicate keys in `_parse_arguments_object`. Only flatten unique-key
            // string-valued objects for Dynamo, preserving insertion order.
            *arguments = Value::Object(parse_string_arguments_object(text)?);
        }
        neutralize(arguments);
    }
    if message["role"] == "developer" {
        message["role"] = "system".into();
    }
    // A system turn with tools renders only its declaration; Dynamo rejects
    // tools on other turns, which SGLang ignores.
    let tools = message.as_object_mut().and_then(|m| m.remove("tools"));
    if let Some(Value::Array(tools)) = tools.filter(|_| message["role"] == "system")
        && !tools.is_empty()
    {
        message["tools"] = tools
            .iter()
            .map(|tool| tool_dump(tool, input))
            .collect::<Result<_, _>>()?;
        message["content"] = "".into();
    }
    Ok(message)
}

/// Parse a JSON object string whose keys are unique and whose values are all
/// strings, preserving insertion order. Duplicate keys, non-string values,
/// non-object JSON, or malformed JSON decline to Python's `as_sent` encoder.
fn parse_string_arguments_object(text: &str) -> Result<Map<String, Value>, RenderError> {
    use serde::Deserializer as _;

    enum DeclineReason {
        DuplicateKey,
        NonStringValue,
    }

    struct StringObjectVisitor<'a> {
        reason: &'a mut Option<DeclineReason>,
    }

    impl<'de> serde::de::Visitor<'de> for StringObjectVisitor<'_> {
        type Value = Map<String, Value>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object with string values and unique keys")
        }

        fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut map = Map::new();
            while let Some(key) = access.next_key::<String>()? {
                if map.contains_key(&key) {
                    *self.reason = Some(DeclineReason::DuplicateKey);
                    return Err(serde::de::Error::custom("duplicate key"));
                }
                let value = access.next_value::<Value>()?;
                if !value.is_string() {
                    *self.reason = Some(DeclineReason::NonStringValue);
                    return Err(serde::de::Error::custom("non-string value"));
                }
                map.insert(key, value);
            }
            Ok(map)
        }
    }

    let mut reason = None;
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let result = deserializer
        .deserialize_map(StringObjectVisitor {
            reason: &mut reason,
        })
        .and_then(|map| deserializer.end().map(|()| map));
    result.map_err(|_| match reason {
        Some(DeclineReason::DuplicateKey) => {
            RenderError::Declined("Kimi K3 duplicate tool argument keys".into())
        }
        Some(DeclineReason::NonStringValue) | None => {
            RenderError::Declined("Kimi K3 raw tool arguments".into())
        }
    })
}

/// `neutralize_kimi_k3_image_placeholder_value`: text cannot spell the image placeholder.
fn neutralize(value: &mut Value) {
    match value {
        Value::String(text) if text.contains(IMAGE_PLACEHOLDER) => {
            *text = text.replace(IMAGE_PLACEHOLDER, "<| kimi_image_placeholder |>");
        }
        Value::Array(items) => items.iter_mut().for_each(neutralize),
        Value::Object(fields) => fields.values_mut().for_each(neutralize),
        _ => {}
    }
}

/// `Tool.model_dump(exclude_unset=True)`: the fields the client set, coerced,
/// after `_validate_request` normalizes the schema types. The encoder sorts the keys.
fn tool_dump(tool: &Value, input: ChatInput) -> Result<Value, String> {
    let f = &tool["function"];
    f["name"].as_str().ok_or("tool function requires name")?;
    let mut function: Map<String, Value> = ["name", "description", "parameters"]
        .into_iter()
        .filter_map(|key| Some((key.into(), f.get(key)?.clone())))
        .collect();
    if let Some(parameters) = function.get_mut("parameters") {
        input.normalize_schema(parameters);
    }
    // `Function._serialize` drops an unset `strict`, null included.
    if let Some(strict) = f.get("strict").filter(|strict| !strict.is_null()) {
        function.insert("strict".into(), pydantic_bool(strict)?.into());
    }
    // `Tool._propagate_defer_loading`; `Function` drops an unset flag.
    if let Some(defer) = [f.get("defer_loading"), tool.get("defer_loading")]
        .into_iter()
        .flatten()
        .find(|v| !v.is_null())
    {
        function.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    let mut dump = Map::new();
    if let Some(kind) = tool.get("type") {
        dump.insert("type".into(), kind.clone());
    }
    dump.insert("function".into(), function.into());
    // `Tool._serialize` drops an unset `defer_loading`, null included.
    if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
        dump.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    Ok(dump.into())
}

/// `ResponseFormat.model_dump(exclude_unset=True)`, after `set_json_schema`
/// lifts a legacy top-level `schema` without its `strict` property.
fn response_format_dump(format: &Value) -> Option<Value> {
    let kind = format.get("type")?;
    let json_schema = match (format.get("json_schema"), format.get("schema")) {
        (Some(Value::Object(json_schema)), _) if !json_schema.is_empty() => Some(
            json_schema
                .iter()
                .filter(|(key, _)| {
                    ["name", "description", "schema", "strict"].contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>()
                .into(),
        ),
        (_, Some(Value::Object(schema))) if kind == "json_schema" && !schema.is_empty() => {
            let mut schema = schema.clone();
            if let Some(Value::Object(properties)) = schema.get_mut("properties") {
                properties.remove("strict");
            }
            Some(json!({ "schema": schema }))
        }
        _ => None,
    };
    let mut dump = json!({ "type": kind });
    if let Some(json_schema) = json_schema {
        dump["json_schema"] = json_schema;
    }
    Some(dump)
}

/// The request Dynamo's formatter sees, built the way SGLang calls its encoder.
struct KimiRequest {
    messages: Vec<Value>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    args: HashMap<String, Value>,
}

impl OAIChatLikeRequest for KimiRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<minijinja::Value> {
        self.tool_choice
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn response_format(&self) -> Option<minijinja::Value> {
        self.response_format
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        true
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_call_request(arguments: &str) -> Value {
        json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": arguments}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                {"role": "user", "content": "next"}
            ]
        })
    }

    #[test]
    fn tool_argument_visitor_accepts_colons_and_declines_non_strings_or_duplicates() {
        let accepted = [
            ("empty_object", "{}", vec![]),
            (
                "url_and_timestamp",
                r#"{"url":"https://a.b:8443/x?t=12:34:56","ts":"12:34:56"}"#,
                vec![("url", "https://a.b:8443/x?t=12:34:56"), ("ts", "12:34:56")],
            ),
            (
                "escaped_quotes_and_colons",
                r#"{"expr":"a\"b:c\\d:e","empty":""}"#,
                vec![("expr", r#"a"b:c\d:e"#), ("empty", "")],
            ),
            (
                "unicode_and_order_preserved",
                r#"{"z:clé":"αβγ:🚀","a:1":"é:2"}"#,
                vec![("z:clé", "αβγ:🚀"), ("a:1", "é:2")],
            ),
            ("empty_key", r#"{"":"v:1"}"#, vec![("", "v:1")]),
            ("trailing_ws", r#"{"a":"1:2"}   "#, vec![("a", "1:2")]),
        ];
        for (name, raw, expected_entries) in accepted {
            let map = parse_string_arguments_object(raw)
                .unwrap_or_else(|e| panic!("{name}: unexpected decline/error: {e:?}"));
            let actual: Vec<(&str, &str)> = map
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
                .collect();
            assert_eq!(actual, expected_entries, "{name}");

            let prepared = render(
                false,
                tool_call_request(raw),
                &HashMap::new(),
                ChatInput::Chat,
            )
            .unwrap_or_else(|e| panic!("{name}: render failed: {e:?}"));
            let prompt = prepared.prompt.as_str();
            for (k, v) in expected_entries {
                assert!(
                    prompt.contains(&format!(
                        "<|open|>argument key=\"{k}\" type=\"string\"<|sep|>{v}<|close|>argument<|sep|>"
                    )),
                    "{name}: missing rendered argument {k}={v} in {prompt}"
                );
            }
        }

        for (name, raw) in [
            ("duplicate_keys", r#"{"a":"1","a":"2"}"#),
            ("duplicate_colon_keys", r#"{"a:b":"1","a:b":"2"}"#),
            ("duplicate_escaped_keys", r#"{"a":"1","\u0061":"2"}"#),
        ] {
            assert!(
                matches!(
                    parse_string_arguments_object(raw),
                    Err(RenderError::Declined(ref msg)) if msg.contains("duplicate")
                ),
                "{name}"
            );
            assert!(
                matches!(
                    render(false, tool_call_request(raw), &HashMap::new(), ChatInput::Chat),
                    Err(RenderError::Declined(ref msg)) if msg.contains("duplicate")
                ),
                "{name} render"
            );
        }

        let declined = [
            ("nested_object", r#"{"a":{"b":"c"}}"#),
            ("array", r#"{"a":["1","2"]}"#),
            ("int", r#"{"a":42}"#),
            ("float", r#"{"a":1.5}"#),
            ("bool_true", r#"{"a":true}"#),
            ("bool_false", r#"{"a":false}"#),
            ("null_val", r#"{"a":null}"#),
            (
                "mixed_string_and_int",
                r#"{"url":"https://a.b:8443","n":1}"#,
            ),
            ("json_array_root", r#"["a","b"]"#),
            ("json_string_root", r#""hello""#),
            ("json_number_root", "123"),
            ("json_bool_root", "true"),
            ("json_null_root", "null"),
            ("malformed_not_json", "not json"),
            ("malformed_unclosed", r#"{"a":"1""#),
            ("malformed_trailing_comma", r#"{"a":"1",}"#),
            ("malformed_trailing_garbage", r#"{"a":"1"} extra"#),
            ("whitespace_only", "   \n\t "),
        ];
        for (name, raw) in declined {
            assert!(
                matches!(
                    parse_string_arguments_object(raw),
                    Err(RenderError::Declined(_))
                ),
                "{name}"
            );
            assert!(
                matches!(
                    render(
                        false,
                        tool_call_request(raw),
                        &HashMap::new(),
                        ChatInput::Chat
                    ),
                    Err(RenderError::Declined(_))
                ),
                "{name} render"
            );
        }
    }

    #[test]
    fn kimi_k31_supports_medium_effort() {
        assert_eq!(
            resolve_effort(false, &HashMap::new(), Some(&json!("medium")), true).unwrap(),
            "high"
        );
        assert_eq!(
            resolve_effort(true, &HashMap::new(), Some(&json!("medium")), true).unwrap(),
            "medium"
        );

        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        });
        let k3 = render(false, req.clone(), &HashMap::new(), ChatInput::Chat).unwrap();
        assert!(k3.prompt.as_str().contains("thinking_effort=high"));
        // K3.1 maps OpenAI "medium" to "medium" (declined cleanly until Dynamo supports it).
        assert!(matches!(
            render(true, req, &HashMap::new(), ChatInput::Chat),
            Err(RenderError::Declined(ref msg)) if msg.contains("medium")
        ));

        let explicit = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"thinking_effort": "medium"}
        });
        assert!(matches!(
            render(false, explicit.clone(), &HashMap::new(), ChatInput::Chat),
            Err(RenderError::Failed(_))
        ));
        assert!(matches!(
            render(true, explicit, &HashMap::new(), ChatInput::Chat),
            Err(RenderError::Declined(ref msg)) if msg.contains("medium")
        ));

        let k31_low = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low"
        });
        let prepared = render(true, k31_low, &HashMap::new(), ChatInput::Chat).unwrap();
        assert!(prepared.prompt.as_str().contains("thinking_effort=low"));
    }

    #[test]
    fn tool_argument_visitor_deterministic_property_matrix() {
        let corpus_values = [
            "https://a.b:8443/x?t=12:34:56",
            "12:34:56",
            "a\"b:c\\d:e",
            "αβγ:🚀:é",
            "",
            ":::",
        ];
        let corpus_keys = ["url", "ts:1", "clé:2", "q\"k", "plain"];
        let non_strings = [
            "1.5",
            "1e-6",
            "-0.0",
            "0",
            "true",
            "false",
            "null",
            "[1,2]",
            r#"{"nested":"v"}"#,
        ];

        // Deterministic PRNG over multi-key string objects, order preservation,
        // duplicate-key rejection, non-string rejection, and arbitrary truncations.
        let mut state: u64 = 0x5EED_6C00_4B33;
        let mut next_u64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };

        for case_idx in 0..48 {
            let count = (next_u64() as usize % corpus_keys.len()) + 1;
            let mut entries: Vec<(String, String)> = Vec::with_capacity(count);
            for i in 0..count {
                let k = format!(
                    "{}:{case_idx}:{i}",
                    corpus_keys[(next_u64() as usize) % corpus_keys.len()]
                );
                let v = corpus_values[(next_u64() as usize) % corpus_values.len()].to_owned();
                entries.push((k, v));
            }
            let json_fields: Vec<String> = entries
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap(),
                        serde_json::to_string(v).unwrap()
                    )
                })
                .collect();
            let valid_json = format!("{{{}}}", json_fields.join(","));

            let map = parse_string_arguments_object(&valid_json)
                .unwrap_or_else(|e| panic!("case {case_idx} failed on {valid_json}: {e:?}"));
            let actual: Vec<(String, String)> = map
                .into_iter()
                .map(|(k, v)| (k, v.as_str().unwrap().to_owned()))
                .collect();
            assert_eq!(actual, entries, "case {case_idx} order/value mismatch");

            // Injecting a duplicate key at any slot must decline as duplicate.
            let dup_idx = (next_u64() as usize) % entries.len();
            let dup_field = format!(
                "{}:{}",
                serde_json::to_string(&entries[dup_idx].0).unwrap(),
                serde_json::to_string("dup:value").unwrap()
            );
            let dup_json = format!("{{{},{dup_field}}}", json_fields.join(","));
            assert!(
                matches!(
                    parse_string_arguments_object(&dup_json),
                    Err(RenderError::Declined(ref msg)) if msg.contains("duplicate")
                ),
                "case {case_idx} dup_json={dup_json}"
            );

            // Injecting any non-string literal must decline without panicking.
            let non_str = non_strings[(next_u64() as usize) % non_strings.len()];
            let non_str_json = format!(
                "{{{},{}:{non_str}}}",
                json_fields.join(","),
                serde_json::to_string("extra").unwrap()
            );
            assert!(
                matches!(
                    parse_string_arguments_object(&non_str_json),
                    Err(RenderError::Declined(_))
                ),
                "case {case_idx} non_str_json={non_str_json}"
            );

            // Every proper prefix of a valid JSON object must decline cleanly, zero panics.
            for (byte_idx, _) in valid_json.char_indices().skip(1) {
                let prefix = &valid_json[..byte_idx];
                assert!(
                    matches!(
                        parse_string_arguments_object(prefix),
                        Err(RenderError::Declined(_))
                    ),
                    "prefix {prefix:?} must decline"
                );
            }
        }
    }
}
