//! Exact Deterministic JSON Schema Automaton & Fast-Forward Decoding Engine (`v0.5.19`).
//!
//! # Architecture
//! 1. **Zero-dependency incremental JSON Schema pushdown automaton (`JsonAutomaton`)**:
//!    - Supports `object` (`properties`, `required`, `additionalProperties: false | true | schema`),
//!      `string` (strict RFC 8259 escapes, exact RFC 3629 UTF-8 across byte-BPE boundaries,
//!      `minLength` / `maxLength`, `enum`, `const`), `integer`, `number` (strict finite RFC 8259
//!      numbers — rejects `NaN`, `Infinity`, `-Infinity`, leading zeros, trailing dots, overflow),
//!      `boolean`, `null`, `enum`, `const`, `array` (`items`, `minItems`, `maxItems`), `anyOf` /
//!      `oneOf` / nullable `type: ["T", "null"]`, and local `$defs` / `definitions` `$ref`s.
//!    - Enforces strict duplicate-key rejection on all objects (including escaped keys such as
//!      `"f\u006fo"` vs `"foo"`).
//! 2. **Tokenizer-aware two-tier `VocabIndex`** (cached per `Tokenizer::fingerprint`):
//!    - Precomputes a static bitset of pure valid UTF-8 JSON string-body tokens (~95% of vocab)
//!      plus a 256-bucket `by_first_byte` index so free-form logit masking runs in `< 0.2 ms`
//!      even on 152K-token vocabularies.
//! 3. **Exact Deterministic Fast-Forward**:
//!    - Whenever the schema grammar forces an unambiguous structural envelope or literal
//!      (e.g. `{"tool":"`, `","args":{"path":"`, `"}}`), `JsonConstrainedState` tokenizes the
//!      forced envelope canonically (verifying byte-for-byte piece concatenation) and queues
//!      the exact forced token run.
//!    - `generate.rs` batch-prefills `[last_free_tok, forced_0, ..., forced_{k-1}]` in ONE
//!      engine call without per-token `lm_head` projections, advancing causal KV state identically
//!      to step-by-step masked constrained decoding (`OXE_JSON_FF=0` disables batching for A/B).

use serde_json::Value as Json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use tokenizer::{attr, Token, Tokenizer};

/// Maximum `$ref` / schema nesting depth to guard against pathological nesting.
const MAX_REF_DEPTH: usize = 64;
/// Hard cap on total compiled schema nodes (prevents memory exhaustion from huge or expanded schemas).
const MAX_COMPILED_NODES: usize = 4096;
/// Hard cap on total schema compilation node visits (guards degenerate DAG/union fan-out).
const MAX_COMPILE_STEPS: usize = 16_384;
/// Hard cap on distinct candidates accepted inside a single `enum` (prevents compile/runtime DoS).
const MAX_ENUM_CANDIDATES: usize = 1024;
/// Hard cap on total serialized candidate bytes across a single `enum`.
const MAX_ENUM_BYTES: usize = 65_536;
/// Hard cap on entries inside an object's `required` array or `properties` map.
const MAX_OBJECT_KEYS: usize = 1024;
/// Hard cap on total UTF-8 key bytes across an object's `required` array.
const MAX_REQUIRED_KEY_BYTES: usize = 65_536;
/// Hard cap on total owned string/byte storage across an entire compiled schema IR.
const MAX_SCHEMA_OWNED_BYTES: usize = 256 * 1024;
/// Hard cap on aggregate branch-state byte steps spent validating enum candidates against sibling
/// schemas during HTTP compilation (prevents multi-branch `anyOf` × `enum` CPU DoS).
const MAX_SIBLING_VALIDATE_WORK: usize = 65_536;
/// Hard cap on total runtime automaton states / union branch instances expanded from a schema
/// (keeps per-token runtime union masking strictly O(vocab) with bounded worst-case work).
const MAX_RUNTIME_AUTOMATON_STATES: usize = 64;
/// Maximum JSON number total digits (prevents absurdly long numbers / non-finite f64 overflow).
const MAX_NUMBER_DIGITS: u16 = 30;
/// Maximum JSON number exponent magnitude (further bounded by exact IEEE-754 `f64::is_finite`
/// on the accumulated mantissa + exponent so e.g. `1000000000e300` is rejected!).
const MAX_NUMBER_EXP: u16 = 308;
/// Maximum forced lookahead bytes accumulated in a single structural jump.
const MAX_FORCED_BYTES: usize = 1024;

/// Parse `OXE_JSON_FF` (`0`/`off`/`false`/`no` disables fast-forward batching; unset/`1`/`on`/`true`
/// enables deterministic JSON Schema fast-forward).
pub fn parse_json_ff_env(val: Option<&str>) -> bool {
    match val {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Whether deterministic JSON Schema fast-forward batching is enabled (`OXE_JSON_FF`, default `true`).
pub fn fast_forward_enabled() -> bool {
    let val = std::env::var("OXE_JSON_FF").ok();
    parse_json_ff_env(val.as_deref())
}

// ============================================================================
// Compiled JSON Schema IR
// ============================================================================

/// Compiled JSON Schema ready for incremental constrained decoding & fast-forward.
#[derive(Clone, Debug)]
pub struct JsonSchema {
    nodes: Vec<SchemaNode>,
    root: usize,
}

/// Union matching semantics (`anyOf` accepts >= 1 matching branch; `oneOf` requires == 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnionKind {
    AnyOf,
    OneOf,
}

#[derive(Clone, Debug)]
enum SchemaNode {
    Object {
        /// Ordered `(raw_key_name, json_escaped_key_with_quotes_and_colon, value_schema_idx)`.
        props: Vec<PropSpec>,
        /// Required bitmask for `props[0..128]` plus indices for any required prop.
        required_indices: Vec<usize>,
        /// `None` => `additionalProperties: false`, `Some(None)` => any JSON value,
        /// `Some(Some(idx))` => schema `idx`.
        additional: Option<Option<usize>>,
        /// True when `additionalProperties == false` and EVERY property is required:
        /// canonical schema order makes all structural keys/delimiters 100% deterministic!
        ordered_strict: bool,
    },
    String {
        min_len: usize,
        max_len: Option<usize>,
    },
    Integer,
    Number,
    Boolean,
    Null,
    Enum {
        /// Canonical JSON-encoded byte sequences (non-empty, deduplicated).
        candidates: Vec<Vec<u8>>,
    },
    Array {
        item: usize,
        min_items: usize,
        max_items: Option<usize>,
    },
    Union {
        kind: UnionKind,
        branches: Vec<usize>,
    },
    AnyValue,
}

#[derive(Clone, Debug)]
struct PropSpec {
    name: String,
    /// JSON-encoded `"name":` bytes (including opening/closing quotes and `:`).
    key_colon_bytes: Vec<u8>,
    schema: usize,
    required: bool,
}

/// Encode a Rust `&str` as canonical RFC 8259 JSON string bytes (including surrounding `"`).
pub fn encode_json_string_bytes(s: &str) -> Vec<u8> {
    let mut out = String::with_capacity(s.len() + 2);
    crate::api::push_json_str(&mut out, s);
    out.into_bytes()
}

/// Unescape a raw JSON string body (the bytes strictly between the opening and closing `"`).
fn unescape_json_string_body(raw: &[u8]) -> Option<String> {
    let mut quoted = Vec::with_capacity(raw.len() + 2);
    quoted.push(b'"');
    quoted.extend_from_slice(raw);
    quoted.push(b'"');
    serde_json::from_slice::<String>(&quoted).ok()
}

/// Parse an OpenAI `response_format` JSON value.
/// Returns:
/// - `Ok(None)` for `{"type": "text"}`
/// - `Ok(Some(JsonSchema))` for `{"type": "json_schema", "json_schema": {"schema": ...}}`
/// - `Err(msg)` for unsupported or malformed `response_format`
pub fn parse_response_format(rf: &Json) -> Result<Option<JsonSchema>, String> {
    let obj = rf
        .as_object()
        .ok_or_else(|| "\"response_format\" must be an object".to_string())?;
    let ty = obj
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| "\"response_format.type\" must be a string".to_string())?;
    match ty {
        "text" => Ok(None),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(Json::as_object)
                .ok_or_else(|| {
                    "\"response_format.json_schema\" must be an object when type is \"json_schema\""
                        .to_string()
                })?;
            let schema_val = js
                .get("schema")
                .ok_or_else(|| "\"response_format.json_schema.schema\" is required".to_string())?;
            Ok(Some(JsonSchema::from_value(schema_val)?))
        }
        other => Err(format!(
            "\"response_format\" type \"{other}\" is not supported; use \"text\" or \"json_schema\""
        )),
    }
}

struct CompileCtx<'a> {
    root: &'a Json,
    nodes: Vec<SchemaNode>,
    /// Memoized local `$ref` targets (`ref_str -> compiled node index`) so acyclic `$ref` DAGs
    /// share compiled nodes in O(1) instead of expanding exponentially.
    ref_cache: HashMap<String, usize>,
    /// Active `$ref` stack to reject cyclic `$ref` chains cleanly.
    ref_in_progress: Vec<String>,
    /// Total compile_node visits (bounded by `MAX_COMPILE_STEPS`).
    steps: usize,
    /// Total owned string/byte storage accumulated in `nodes` (bounded by `MAX_SCHEMA_OWNED_BYTES`).
    owned_bytes: usize,
}

impl<'a> CompileCtx<'a> {
    fn new(root: &'a Json) -> Self {
        Self {
            root,
            nodes: Vec::new(),
            ref_cache: HashMap::new(),
            ref_in_progress: Vec::new(),
            steps: 0,
            owned_bytes: 0,
        }
    }

    fn push_node(&mut self, node: SchemaNode) -> Result<usize, String> {
        if self.nodes.len() >= MAX_COMPILED_NODES {
            return Err(format!(
                "JSON schema exceeds maximum compiled node budget ({MAX_COMPILED_NODES})"
            ));
        }
        let added_bytes = match &node {
            SchemaNode::Object { props, .. } => props
                .iter()
                .map(|p| p.name.len().saturating_add(p.key_colon_bytes.len()))
                .fold(0usize, usize::saturating_add),
            SchemaNode::Enum { candidates } => candidates
                .iter()
                .map(Vec::len)
                .fold(0usize, usize::saturating_add),
            _ => 0,
        };
        self.owned_bytes = self.owned_bytes.saturating_add(added_bytes);
        if self.owned_bytes > MAX_SCHEMA_OWNED_BYTES {
            return Err(format!(
                "JSON schema owned IR size budget exceeded ({MAX_SCHEMA_OWNED_BYTES} bytes)"
            ));
        }
        let idx = self.nodes.len();
        self.nodes.push(node);
        Ok(idx)
    }
}

impl JsonSchema {
    /// Compile a JSON Schema (`serde_json::Value`) into an indexed automaton schema, verifying
    /// both compiled node budgets and bounded runtime union expansion.
    pub fn from_value(root_val: &Json) -> Result<Self, String> {
        let mut ctx = CompileCtx::new(root_val);
        let root = compile_node(root_val, &mut ctx, 0)?;
        let schema = Self {
            nodes: ctx.nodes,
            root,
        };
        schema.check_runtime_union_budget()?;
        Ok(schema)
    }

    /// Static bottom-up check over the acyclic compiled IR DAG verifying that no reachable union
    /// node can expand into more than `MAX_RUNTIME_AUTOMATON_STATES` simultaneous runtime branches.
    fn check_runtime_union_budget(&self) -> Result<(), String> {
        let n = self.nodes.len();
        let mut fanout = vec![1usize; n];
        for (i, node) in self.nodes.iter().enumerate() {
            let cost = match node {
                SchemaNode::Union { branches, .. } => branches
                    .iter()
                    .fold(1usize, |acc, &b| acc.saturating_add(fanout[b])),
                SchemaNode::Object {
                    ordered_strict: true,
                    props,
                    ..
                } if !props.is_empty() => fanout[props[0].schema].saturating_add(1),
                SchemaNode::Boolean => 3,
                _ => 1,
            };
            if cost > MAX_RUNTIME_AUTOMATON_STATES {
                return Err(format!(
                    "JSON schema runtime union expansion exceeds budget ({MAX_RUNTIME_AUTOMATON_STATES} states)"
                ));
            }
            fanout[i] = cost;
        }
        // Also verify initial root automaton construction stays strictly within the runtime budget.
        let _ = self.try_start_automaton()?;
        Ok(())
    }

    /// Create a fresh byte-level automaton at the start of this schema, enforcing the hard
    /// `MAX_RUNTIME_AUTOMATON_STATES` runtime expansion budget.
    pub fn try_start_automaton(&self) -> Result<JsonAutomaton, String> {
        let mut budget = MAX_RUNTIME_AUTOMATON_STATES;
        let mut a = JsonAutomaton {
            schema: Arc::new(self.clone()),
            stack: Vec::with_capacity(16),
            complete: false,
            budget_exceeded: false,
        };
        a.push_schema_node_bounded(self.root, &mut budget)?;
        a.normalize_bounded(&mut budget)?;
        Ok(a)
    }

    /// Create a fresh byte-level automaton at the start of this schema.
    pub fn start_automaton(&self) -> JsonAutomaton {
        self.try_start_automaton()
            .unwrap_or_else(|_| JsonAutomaton {
                schema: Arc::new(self.clone()),
                stack: Vec::new(),
                complete: false,
                budget_exceeded: true,
            })
    }

    /// Validate `text` against this schema while charging every automaton byte step (weighted by
    /// active union branch count) against `work_budget`. Returns `Ok(true)` if valid, `Ok(false)`
    /// if rejected by the schema, or `Err(msg)` if `work_budget` is exhausted.
    fn validate_json_bounded(&self, text: &str, work_budget: &mut usize) -> Result<bool, String> {
        let mut auto = self.start_automaton();
        for &b in text.as_bytes() {
            let cost = auto.runtime_state_count().max(1);
            if cost > *work_budget {
                return Err(format!(
                    "JSON schema sibling validation work budget exceeded ({MAX_SIBLING_VALIDATE_WORK} branch-steps)"
                ));
            }
            *work_budget -= cost;
            if !auto.step_byte(b) {
                return Ok(false);
            }
        }
        Ok(auto.is_complete())
    }

    /// Validate that `text` is 100% valid JSON accepted by this schema (including no duplicate
    /// keys, finite numbers, strict escapes, and complete document termination).
    pub fn validate_json(&self, text: &str) -> Result<Json, String> {
        let mut auto = self.start_automaton();
        for (idx, &b) in text.as_bytes().iter().enumerate() {
            if !auto.step_byte(b) {
                let mut end = text.len().min(idx.saturating_add(16));
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                return Err(format!(
                    "JSON schema rejection at byte offset {idx} (0x{b:02x}) in {:?}",
                    &text[..end]
                ));
            }
        }
        if !auto.is_complete() {
            return Err("incomplete JSON document (schema expects more bytes)".into());
        }
        let parsed: Json =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON syntax: {e}"))?;
        Ok(parsed)
    }
}

fn resolve_ref<'a>(root: &'a Json, ref_str: &str) -> Result<&'a Json, String> {
    let pointer = ref_str
        .strip_prefix('#')
        .ok_or_else(|| format!("only local '#' $ref is supported, got \"{ref_str}\""))?;
    if pointer.is_empty() {
        return Ok(root);
    }
    root.pointer(pointer)
        .ok_or_else(|| format!("unresolved JSON schema $ref \"{ref_str}\""))
}

/// JSON Schema keywords that impose structural/value constraints (as opposed to annotation/metadata
/// keywords like `title`, `description`, `default`, `examples`, `$defs`, `definitions`, `$schema`).
const CONSTRAINT_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "anyOf",
    "oneOf",
    "$ref",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "pattern",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "not",
    "allOf",
    "if",
    "then",
    "else",
    "prefixItems",
    "contains",
];

/// Validate optional numeric bound sibling keywords (`minimum`, `maximum`, `exclusiveMinimum`,
/// `exclusiveMaximum`, `multipleOf`) against a JSON candidate value (used when filtering
/// `enum`/`const` candidates with sibling constraints).
fn check_numeric_siblings(val: &Json, obj: &serde_json::Map<String, Json>) -> Result<bool, String> {
    let Some(x) = val.as_f64() else {
        return Ok(true);
    };
    if let Some(m) = obj.get("minimum") {
        let mv = m
            .as_f64()
            .ok_or_else(|| "JSON schema \"minimum\" must be a number".to_string())?;
        if x < mv {
            return Ok(false);
        }
    }
    if let Some(m) = obj.get("maximum") {
        let mv = m
            .as_f64()
            .ok_or_else(|| "JSON schema \"maximum\" must be a number".to_string())?;
        if x > mv {
            return Ok(false);
        }
    }
    if let Some(m) = obj.get("exclusiveMinimum") {
        let mv = m
            .as_f64()
            .ok_or_else(|| "JSON schema \"exclusiveMinimum\" must be a number".to_string())?;
        if x <= mv {
            return Ok(false);
        }
    }
    if let Some(m) = obj.get("exclusiveMaximum") {
        let mv = m
            .as_f64()
            .ok_or_else(|| "JSON schema \"exclusiveMaximum\" must be a number".to_string())?;
        if x >= mv {
            return Ok(false);
        }
    }
    if let Some(m) = obj.get("multipleOf") {
        let mv = m
            .as_f64()
            .filter(|&v| v > 0.0 && v.is_finite())
            .ok_or_else(|| "JSON schema \"multipleOf\" must be a positive number".to_string())?;
        let rem = (x / mv - (x / mv).round()).abs();
        if rem > 1e-9 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// JSON Schema constraint keywords that are not enforced by this automaton and must fail closed.
const UNSUPPORTED_CONSTRAINT_KEYWORDS: &[&str] = &[
    "pattern",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "not",
    "allOf",
    "if",
    "then",
    "else",
    "prefixItems",
    "contains",
];

/// Filter `const`/`enum` candidate values against any sibling constraint keywords present on `obj`.
fn filter_enum_candidates_with_siblings(
    raw_items: &[&Json],
    obj: &serde_json::Map<String, Json>,
    ctx: &mut CompileCtx<'_>,
    depth: usize,
) -> Result<Vec<Vec<u8>>, String> {
    for &k in UNSUPPORTED_CONSTRAINT_KEYWORDS {
        if obj.contains_key(k) {
            return Err(format!(
                "JSON schema sibling constraint \"{k}\" alongside enum/const is not supported"
            ));
        }
    }

    // Build a sibling schema object with `enum`/`const` and numeric bounds stripped so structural
    // siblings (`type`, `minLength`, `maxLength`, `properties`, `items`, `anyOf`, `oneOf`, `$ref`)
    // are enforced directly via our exact automaton!
    let mut sibling_map = obj.clone();
    sibling_map.remove("const");
    sibling_map.remove("enum");
    for k in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ] {
        sibling_map.remove(k);
    }
    let has_structural_sibling = CONSTRAINT_KEYWORDS
        .iter()
        .any(|&k| sibling_map.contains_key(k));
    let sibling_schema = if has_structural_sibling {
        // Compile into an isolated context sharing budgets (never cloning `ctx.nodes`).
        let mut sib_ctx = CompileCtx {
            root: ctx.root,
            nodes: Vec::new(),
            ref_cache: HashMap::new(),
            ref_in_progress: ctx.ref_in_progress.clone(),
            steps: ctx.steps,
            owned_bytes: ctx.owned_bytes,
        };
        let sib_root = compile_node(&Json::Object(sibling_map), &mut sib_ctx, depth + 1)?;
        ctx.steps = sib_ctx.steps;
        ctx.owned_bytes = sib_ctx.owned_bytes;
        let s = JsonSchema {
            nodes: sib_ctx.nodes,
            root: sib_root,
        };
        s.check_runtime_union_budget()?;
        Some(s)
    } else {
        None
    };

    if raw_items.len() > MAX_ENUM_CANDIDATES {
        return Err(format!(
            "JSON schema \"enum\" has {} candidates, exceeding limit ({MAX_ENUM_CANDIDATES})",
            raw_items.len()
        ));
    }

    let mut candidates = Vec::with_capacity(raw_items.len());
    let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(raw_items.len());
    let mut total_bytes: usize = 0;
    let mut sib_work_budget = MAX_SIBLING_VALIDATE_WORK;
    for &item in raw_items {
        ctx.steps += 1;
        if ctx.steps > MAX_COMPILE_STEPS {
            return Err(format!(
                "JSON schema compilation work budget exceeded ({MAX_COMPILE_STEPS} steps)"
            ));
        }
        if !check_numeric_siblings(item, obj)? {
            continue;
        }
        let bytes =
            serde_json::to_vec(item).map_err(|e| format!("enum/const serialize error: {e}"))?;
        total_bytes = total_bytes.saturating_add(bytes.len());
        if total_bytes > MAX_ENUM_BYTES {
            return Err(format!(
                "JSON schema \"enum\" serialized size exceeded limit ({MAX_ENUM_BYTES} bytes)"
            ));
        }
        if let Some(ref sib) = sibling_schema {
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            if !sib.validate_json_bounded(text, &mut sib_work_budget)? {
                continue;
            }
        }
        if seen.insert(bytes.clone()) {
            candidates.push(bytes);
        }
    }
    if candidates.is_empty() {
        return Err(
            "JSON schema enum/const has no candidates satisfying sibling constraints".into(),
        );
    }
    Ok(candidates)
}

fn compile_node(val: &Json, ctx: &mut CompileCtx<'_>, depth: usize) -> Result<usize, String> {
    if depth > MAX_REF_DEPTH {
        return Err("JSON schema nesting/$ref depth exceeded limit".into());
    }
    ctx.steps += 1;
    if ctx.steps > MAX_COMPILE_STEPS {
        return Err(format!(
            "JSON schema compilation work budget exceeded ({MAX_COMPILE_STEPS} steps)"
        ));
    }
    if let Some(b) = val.as_bool() {
        if b {
            return ctx.push_node(SchemaNode::AnyValue);
        } else {
            return Err("boolean `false` schema cannot be satisfied".into());
        }
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "JSON schema must be an object or boolean".to_string())?;

    // Fail closed on any unsupported structural/value constraint keywords anywhere in the schema.
    for &k in UNSUPPORTED_CONSTRAINT_KEYWORDS {
        if obj.contains_key(k) {
            return Err(format!("JSON schema constraint \"{k}\" is not supported"));
        }
    }

    // `const` / `enum`: validate every candidate against any sibling constraints (including `type`,
    // `minLength`/`maxLength`, numeric bounds, `$ref`, unions, etc.)!
    if obj.contains_key("const") || obj.contains_key("enum") {
        let raw_items: Vec<&Json> = match (obj.get("const"), obj.get("enum")) {
            (Some(c), Some(Json::Array(arr))) => {
                if arr.is_empty() {
                    return Err("JSON schema \"enum\" must not be empty".into());
                }
                if arr.iter().any(|x| x == c) {
                    vec![c]
                } else {
                    return Err(
                        "JSON schema \"const\" value is not present in sibling \"enum\"".into(),
                    );
                }
            }
            (Some(_), Some(_)) => {
                return Err("JSON schema \"enum\" must be an array".into());
            }
            (Some(c), None) => vec![c],
            (None, Some(en)) => {
                let arr = en
                    .as_array()
                    .ok_or_else(|| "JSON schema \"enum\" must be an array".to_string())?;
                if arr.is_empty() {
                    return Err("JSON schema \"enum\" must not be empty".into());
                }
                arr.iter().collect()
            }
            (None, None) => unreachable!(),
        };
        let candidates = filter_enum_candidates_with_siblings(&raw_items, obj, ctx, depth)?;
        return ctx.push_node(SchemaNode::Enum { candidates });
    }

    if let Some(ref_str) = obj.get("$ref").and_then(Json::as_str) {
        if let Some(&sib) = CONSTRAINT_KEYWORDS
            .iter()
            .find(|&&k| k != "$ref" && obj.contains_key(k))
        {
            return Err(format!(
                "JSON schema sibling constraint \"{sib}\" alongside \"$ref\" is not supported"
            ));
        }
        if ctx.ref_in_progress.iter().any(|r| r == ref_str) {
            return Err(format!("cyclic JSON schema $ref \"{ref_str}\""));
        }
        if let Some(&cached) = ctx.ref_cache.get(ref_str) {
            return Ok(cached);
        }
        let target = resolve_ref(ctx.root, ref_str)?;
        ctx.ref_in_progress.push(ref_str.to_string());
        let res = compile_node(target, ctx, depth + 1);
        ctx.ref_in_progress.pop();
        let idx = res?;
        ctx.ref_cache.insert(ref_str.to_string(), idx);
        return Ok(idx);
    }

    // `anyOf` / `oneOf`.
    for (union_key, kind) in [("anyOf", UnionKind::AnyOf), ("oneOf", UnionKind::OneOf)] {
        if let Some(u) = obj.get(union_key) {
            if let Some(&sib) = CONSTRAINT_KEYWORDS
                .iter()
                .find(|&&k| k != union_key && obj.contains_key(k))
            {
                return Err(format!(
                    "JSON schema sibling constraint \"{sib}\" alongside \"{union_key}\" is not supported"
                ));
            }
            let arr = u
                .as_array()
                .ok_or_else(|| format!("JSON schema \"{union_key}\" must be an array"))?;
            if arr.is_empty() {
                return Err(format!("JSON schema \"{union_key}\" must not be empty"));
            }
            let mut branches = Vec::with_capacity(arr.len());
            for sub in arr {
                branches.push(compile_node(sub, ctx, depth + 1)?);
            }
            if branches.len() == 1 {
                return Ok(branches[0]);
            }
            return ctx.push_node(SchemaNode::Union { kind, branches });
        }
    }

    // `type` may be a string or an array of type strings (e.g. `["string", "null"]`).
    if let Some(Json::Array(types)) = obj.get("type") {
        if types.is_empty() {
            return Err("JSON schema \"type\" array must not be empty".into());
        }
        // Only 7 distinct JSON Schema primitive types exist; cap & deduplicate without cloning `obj`.
        if types.len() > 7 {
            return Err(format!(
                "JSON schema \"type\" array has {} entries, exceeding limit (7)",
                types.len()
            ));
        }
        let mut seen: Vec<&str> = Vec::with_capacity(types.len());
        let mut branches = Vec::with_capacity(types.len());
        for t in types {
            let ts = t
                .as_str()
                .ok_or_else(|| "JSON schema \"type\" array elements must be strings".to_string())?;
            if seen.contains(&ts) {
                continue;
            }
            seen.push(ts);
            branches.push(compile_typed_object(obj, Some(ts), ctx, depth + 1)?);
        }
        if branches.len() == 1 {
            return Ok(branches[0]);
        }
        return ctx.push_node(SchemaNode::Union {
            kind: UnionKind::AnyOf,
            branches,
        });
    }

    let ty = obj.get("type").and_then(Json::as_str).or_else(|| {
        if obj.contains_key("properties") {
            Some("object")
        } else if obj.contains_key("items") {
            Some("array")
        } else {
            None
        }
    });

    compile_typed_object(obj, ty, ctx, depth)
}

fn compile_typed_object(
    obj: &serde_json::Map<String, Json>,
    ty: Option<&str>,
    ctx: &mut CompileCtx<'_>,
    depth: usize,
) -> Result<usize, String> {
    if depth > MAX_REF_DEPTH {
        return Err("JSON schema nesting/$ref depth exceeded limit".into());
    }
    ctx.steps += 1;
    if ctx.steps > MAX_COMPILE_STEPS {
        return Err(format!(
            "JSON schema compilation work budget exceeded ({MAX_COMPILE_STEPS} steps)"
        ));
    }
    match ty {
        Some("object") => {
            let mut req_names: Vec<String> = Vec::new();
            if let Some(req) = obj.get("required") {
                let arr = req
                    .as_array()
                    .ok_or_else(|| "JSON schema \"required\" must be an array".to_string())?;
                if arr.len() > MAX_OBJECT_KEYS {
                    return Err(format!(
                        "JSON schema \"required\" budget exceeded ({} > {MAX_OBJECT_KEYS} entries)",
                        arr.len()
                    ));
                }
                let mut seen_req: HashSet<&str> = HashSet::with_capacity(arr.len());
                let mut req_bytes: usize = 0;
                for r in arr {
                    ctx.steps += 1;
                    if ctx.steps > MAX_COMPILE_STEPS {
                        return Err(format!(
                            "JSON schema compilation work budget exceeded ({MAX_COMPILE_STEPS} steps)"
                        ));
                    }
                    let s = r
                        .as_str()
                        .ok_or_else(|| "\"required\" entries must be strings".to_string())?;
                    req_bytes = req_bytes.saturating_add(s.len());
                    if req_bytes > MAX_REQUIRED_KEY_BYTES {
                        return Err(format!(
                            "JSON schema \"required\" key size exceeded limit ({MAX_REQUIRED_KEY_BYTES} bytes)"
                        ));
                    }
                    if seen_req.insert(s) {
                        req_names.push(s.to_string());
                    }
                }
            }
            let additional =
                match obj.get("additionalProperties") {
                    None | Some(Json::Bool(true)) => Some(None),
                    Some(Json::Bool(false)) => None,
                    Some(sub @ Json::Object(_)) => {
                        let sub_idx = compile_node(sub, ctx, depth + 1)?;
                        Some(Some(sub_idx))
                    }
                    Some(_) => return Err(
                        "JSON schema \"additionalProperties\" must be a boolean or schema object"
                            .into(),
                    ),
                };

            let req_set: HashSet<&str> = req_names.iter().map(String::as_str).collect();
            let mut props = Vec::new();
            let mut prop_names: HashSet<String> = HashSet::new();
            if let Some(pmap) = obj.get("properties") {
                let map = pmap
                    .as_object()
                    .ok_or_else(|| "JSON schema \"properties\" must be an object".to_string())?;
                if map.len() > MAX_OBJECT_KEYS {
                    return Err(format!(
                        "JSON schema \"properties\" budget exceeded ({} > {MAX_OBJECT_KEYS} entries)",
                        map.len()
                    ));
                }
                for (k, v) in map {
                    let schema = compile_node(v, ctx, depth + 1)?;
                    let mut key_colon_bytes = encode_json_string_bytes(k);
                    key_colon_bytes.push(b':');
                    let required = req_set.contains(k.as_str());
                    prop_names.insert(k.clone());
                    props.push(PropSpec {
                        name: k.clone(),
                        key_colon_bytes,
                        schema,
                        required,
                    });
                }
            }
            // Any required key not explicitly listed in `properties` is added if additionalProperties allows it.
            for r in &req_names {
                if !prop_names.contains(r.as_str()) {
                    let schema = match additional {
                        Some(Some(sub_idx)) => sub_idx,
                        Some(None) => ctx.push_node(SchemaNode::AnyValue)?,
                        None => {
                            return Err(format!(
                                "required property \"{r}\" not in \"properties\" with additionalProperties: false"
                            ));
                        }
                    };
                    let mut key_colon_bytes = encode_json_string_bytes(r);
                    key_colon_bytes.push(b':');
                    props.push(PropSpec {
                        name: r.clone(),
                        key_colon_bytes,
                        schema,
                        required: true,
                    });
                }
            }

            let required_indices: Vec<usize> = props
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.required.then_some(i))
                .collect();

            let ordered_strict = additional.is_none() && props.iter().all(|p| p.required);

            ctx.push_node(SchemaNode::Object {
                props,
                required_indices,
                additional,
                ordered_strict,
            })
        }
        Some("string") => {
            let min_len = obj
                .get("minLength")
                .and_then(Json::as_u64)
                .map(|n| n as usize)
                .unwrap_or(0);
            let max_len = obj
                .get("maxLength")
                .and_then(Json::as_u64)
                .map(|n| n as usize);
            if let Some(mx) = max_len {
                if mx < min_len {
                    return Err(format!(
                        "JSON schema string maxLength ({mx}) < minLength ({min_len})"
                    ));
                }
            }
            ctx.push_node(SchemaNode::String { min_len, max_len })
        }
        Some("integer") | Some("number") => {
            for kw in [
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ] {
                if obj.contains_key(kw) {
                    return Err(format!(
                        "JSON schema numeric constraint \"{kw}\" on \"{}\" is not supported (use \"enum\" or \"const\")",
                        ty.unwrap_or("number")
                    ));
                }
            }
            if ty == Some("integer") {
                ctx.push_node(SchemaNode::Integer)
            } else {
                ctx.push_node(SchemaNode::Number)
            }
        }
        Some("boolean") => ctx.push_node(SchemaNode::Boolean),
        Some("null") => ctx.push_node(SchemaNode::Null),
        Some("array") => {
            let item = match obj.get("items") {
                Some(sub) => compile_node(sub, ctx, depth + 1)?,
                None => ctx.push_node(SchemaNode::AnyValue)?,
            };
            let min_items = obj
                .get("minItems")
                .and_then(Json::as_u64)
                .map(|n| n as usize)
                .unwrap_or(0);
            let max_items = obj
                .get("maxItems")
                .and_then(Json::as_u64)
                .map(|n| n as usize);
            if let Some(mx) = max_items {
                if mx < min_items {
                    return Err(format!(
                        "JSON schema array maxItems ({mx}) < minItems ({min_items})"
                    ));
                }
            }
            ctx.push_node(SchemaNode::Array {
                item,
                min_items,
                max_items,
            })
        }
        None => {
            for kw in [
                "required",
                "additionalProperties",
                "minLength",
                "maxLength",
                "minItems",
                "maxItems",
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ] {
                if obj.contains_key(kw) {
                    return Err(format!(
                        "JSON schema constraint \"{kw}\" requires an explicit \"type\""
                    ));
                }
            }
            ctx.push_node(SchemaNode::AnyValue)
        }
        Some(other) => Err(format!("unsupported JSON schema type \"{other}\"")),
    }
}

// ============================================================================
// Incremental Byte-Level Pushdown Automaton
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrPhase {
    OpenQuote,
    Body,
    Escape,
    /// Parsing 4 hex digits of `\uXXXX` (`rem` in `1..=4`, `acc` accumulates parsed nibbles).
    UnicodeHex {
        rem: u8,
        acc: u16,
    },
    /// Immediately after a high surrogate `\uD800..=\uDBFF`: MUST see `\` next.
    SurrogateBackslash,
    /// Immediately after `\uD800..=\uDBFF\`: MUST see `u` next.
    SurrogateU,
    /// Parsing 4 hex digits of the low surrogate `\uDC00..=\uDFFF` (`rem` in `1..=4`).
    LowSurrogateHex {
        rem: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumPhase {
    Start,
    AfterMinus,
    Zero,
    IntDigits,
    FracStart,
    FracDigits,
    ExpStart,
    ExpSign,
    ExpDigits,
}

impl NumPhase {
    #[inline]
    fn can_finish(self) -> bool {
        matches!(
            self,
            NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrPhase {
    Open,
    FirstOrClose,
    AfterItem,
}

#[derive(Clone, Debug)]
enum ObjFlexPhase {
    Open,
    /// Expecting either a key `"` or `}` (if all required keys are already seen).
    FirstKeyOrClose,
    /// Expecting a key `"` (after `,` — cannot close with `}` here!).
    AfterComma,
    /// Matching one of the unseen schema property keys (when `additionalProperties == false`).
    MatchingKnownKey {
        pos: usize,
        /// Indices into `props` that match the bytes seen so far.
        candidates: Vec<usize>,
    },
    /// Reading a free-form key string (when `additionalProperties != false`).
    FreeKey {
        str_phase: StrPhase,
        utf8_rem: u8,
        utf8_min: u8,
        utf8_max: u8,
        raw_buf: Vec<u8>,
    },
    /// Expecting `:` after a free-form key closed with `"`.
    ExpectColon {
        val_schema: Option<usize>,
    },
    /// After a property value completed: expecting `,` or `}`.
    AfterValue,
}

#[derive(Clone, Debug)]
enum Frame {
    Literal {
        bytes: Vec<u8>,
        pos: usize,
    },
    ObjectOrdered {
        schema_idx: usize,
        next_field: usize,
    },
    ObjectFlex {
        schema_idx: usize,
        phase: ObjFlexPhase,
        seen_props: Vec<bool>,
        seen_names: Vec<String>,
    },
    String {
        phase: StrPhase,
        utf8_rem: u8,
        utf8_min: u8,
        utf8_max: u8,
        chars_written: usize,
        min_len: usize,
        max_len: Option<usize>,
    },
    Number {
        is_integer: bool,
        phase: NumPhase,
        digits: u16,
        exp_val: u16,
        buf: Vec<u8>,
    },
    Enum {
        schema_idx: usize,
        pos: usize,
        active: Vec<usize>,
    },
    Array {
        item_schema: usize,
        min_items: usize,
        max_items: Option<usize>,
        count: usize,
        phase: ArrPhase,
    },
    Union {
        kind: UnionKind,
        branches: Vec<JsonAutomaton>,
    },
    /// Generic JSON value (`additionalProperties: true` / untyped schema).
    AnyValueStart,
    AnyObject {
        phase: AnyObjPhase,
        seen_names: Vec<String>,
    },
}

#[derive(Clone, Debug)]
enum AnyObjPhase {
    FirstKeyOrClose,
    AfterComma,
    Key {
        str_phase: StrPhase,
        utf8_rem: u8,
        utf8_min: u8,
        utf8_max: u8,
        raw_buf: Vec<u8>,
    },
    ExpectColon,
    AfterValue,
}

/// Incremental byte-level JSON Schema pushdown automaton.
#[derive(Clone, Debug)]
pub struct JsonAutomaton {
    schema: Arc<JsonSchema>,
    stack: Vec<Frame>,
    complete: bool,
    budget_exceeded: bool,
}

/// Fast-path classification of the current automaton state for `< 0.2 ms` vocab masking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskFastPath {
    /// Inside a JSON string body (`utf8_rem == 0`): all `pure_str_body_mask` tokens whose char
    /// count fits within `max_rem` (all of them when `None` or `>= max_pure_str_chars`) are valid
    /// without stepping the automaton!
    StringBody { max_rem: Option<usize> },
    /// Document is 100% complete and accepts no more JSON bytes (only EOG tokens valid).
    CompleteOnlyEog,
    /// General state: filter candidates via 256-bit `allowed_first_bytes`.
    General,
}

impl JsonAutomaton {
    /// Whether the current prefix is a complete valid JSON document matching the schema.
    pub fn is_complete(&self) -> bool {
        if self.budget_exceeded {
            return false;
        }
        if self.complete {
            return true;
        }
        // A top-level Number or Enum that can finish with no remaining parent frames is complete!
        if self.stack.len() == 1 {
            match &self.stack[0] {
                Frame::Number { phase, .. } => return phase.can_finish(),
                Frame::Enum {
                    schema_idx,
                    pos,
                    active,
                } => {
                    if let SchemaNode::Enum { candidates } = &self.schema.nodes[*schema_idx] {
                        return active.iter().any(|&ci| candidates[ci].len() == *pos);
                    }
                }
                Frame::Union { kind, branches } => {
                    let complete_count = branches.iter().filter(|b| b.is_complete()).count();
                    return match kind {
                        UnionKind::AnyOf => complete_count >= 1,
                        UnionKind::OneOf => complete_count == 1,
                    };
                }
                _ => {}
            }
        }
        false
    }

    /// True if at least one further JSON byte can be accepted from this state.
    pub fn can_accept_any_byte(&self) -> bool {
        let mask = self.allowed_first_bytes();
        (mask[0] | mask[1] | mask[2] | mask[3]) != 0
    }

    /// Count total runtime frames + nested union branch states currently held by `self`.
    fn runtime_state_count(&self) -> usize {
        let mut total = self.stack.len().max(1);
        for frame in &self.stack {
            if let Frame::Union { branches, .. } = frame {
                for br in branches {
                    total = total.saturating_add(br.runtime_state_count());
                }
            }
        }
        total
    }

    /// Push a compiled schema node onto the stack while enforcing the hard runtime state budget.
    fn push_schema_node_bounded(
        &mut self,
        schema_idx: usize,
        budget: &mut usize,
    ) -> Result<(), String> {
        if *budget == 0 {
            self.budget_exceeded = true;
            return Err(format!(
                "JSON schema runtime automaton expansion exceeded budget ({MAX_RUNTIME_AUTOMATON_STATES})"
            ));
        }
        *budget -= 1;
        match &self.schema.nodes[schema_idx] {
            SchemaNode::Object {
                props,
                ordered_strict,
                ..
            } => {
                if *ordered_strict {
                    if props.is_empty() {
                        self.stack.push(Frame::Literal {
                            bytes: b"{}".to_vec(),
                            pos: 0,
                        });
                    } else {
                        let mut opener = Vec::with_capacity(1 + props[0].key_colon_bytes.len());
                        opener.push(b'{');
                        opener.extend_from_slice(&props[0].key_colon_bytes);
                        let first_val = props[0].schema;
                        self.stack.push(Frame::ObjectOrdered {
                            schema_idx,
                            next_field: 1,
                        });
                        self.push_schema_node_bounded(first_val, budget)?;
                        self.stack.push(Frame::Literal {
                            bytes: opener,
                            pos: 0,
                        });
                    }
                } else {
                    let n_props = props.len();
                    self.stack.push(Frame::ObjectFlex {
                        schema_idx,
                        phase: ObjFlexPhase::Open,
                        seen_props: vec![false; n_props],
                        seen_names: Vec::new(),
                    });
                }
            }
            SchemaNode::String { min_len, max_len } => {
                self.stack.push(Frame::String {
                    phase: StrPhase::OpenQuote,
                    utf8_rem: 0,
                    utf8_min: 0,
                    utf8_max: 0,
                    chars_written: 0,
                    min_len: *min_len,
                    max_len: *max_len,
                });
            }
            SchemaNode::Integer => {
                self.stack.push(Frame::Number {
                    is_integer: true,
                    phase: NumPhase::Start,
                    digits: 0,
                    exp_val: 0,
                    buf: Vec::with_capacity(16),
                });
            }
            SchemaNode::Number => {
                self.stack.push(Frame::Number {
                    is_integer: false,
                    phase: NumPhase::Start,
                    digits: 0,
                    exp_val: 0,
                    buf: Vec::with_capacity(16),
                });
            }
            SchemaNode::Boolean => {
                if *budget < 2 {
                    self.budget_exceeded = true;
                    return Err(format!(
                        "JSON schema runtime automaton expansion exceeded budget ({MAX_RUNTIME_AUTOMATON_STATES})"
                    ));
                }
                *budget -= 2;
                let mut b_true = JsonAutomaton {
                    schema: Arc::clone(&self.schema),
                    stack: vec![Frame::Literal {
                        bytes: b"true".to_vec(),
                        pos: 0,
                    }],
                    complete: false,
                    budget_exceeded: false,
                };
                let mut b_false = JsonAutomaton {
                    schema: Arc::clone(&self.schema),
                    stack: vec![Frame::Literal {
                        bytes: b"false".to_vec(),
                        pos: 0,
                    }],
                    complete: false,
                    budget_exceeded: false,
                };
                b_true.normalize_bounded(budget)?;
                b_false.normalize_bounded(budget)?;
                self.stack.push(Frame::Union {
                    kind: UnionKind::AnyOf,
                    branches: vec![b_true, b_false],
                });
            }
            SchemaNode::Null => {
                self.stack.push(Frame::Literal {
                    bytes: b"null".to_vec(),
                    pos: 0,
                });
            }
            SchemaNode::Enum { candidates } => {
                if candidates.len() == 1 {
                    self.stack.push(Frame::Literal {
                        bytes: candidates[0].clone(),
                        pos: 0,
                    });
                } else {
                    let active = (0..candidates.len()).collect();
                    self.stack.push(Frame::Enum {
                        schema_idx,
                        pos: 0,
                        active,
                    });
                }
            }
            SchemaNode::Array {
                item,
                min_items,
                max_items,
            } => {
                if *max_items == Some(0) {
                    self.stack.push(Frame::Literal {
                        bytes: b"[]".to_vec(),
                        pos: 0,
                    });
                } else {
                    self.stack.push(Frame::Array {
                        item_schema: *item,
                        min_items: *min_items,
                        max_items: *max_items,
                        count: 0,
                        phase: ArrPhase::Open,
                    });
                }
            }
            SchemaNode::Union { kind, branches } => {
                if branches.len() > *budget {
                    self.budget_exceeded = true;
                    return Err(format!(
                        "JSON schema runtime automaton expansion exceeded budget ({MAX_RUNTIME_AUTOMATON_STATES})"
                    ));
                }
                let mut sub = Vec::with_capacity(branches.len());
                for &b_idx in branches {
                    let mut a = JsonAutomaton {
                        schema: Arc::clone(&self.schema),
                        stack: Vec::with_capacity(8),
                        complete: false,
                        budget_exceeded: false,
                    };
                    a.push_schema_node_bounded(b_idx, budget)?;
                    a.normalize_bounded(budget)?;
                    sub.push(a);
                }
                self.stack.push(Frame::Union {
                    kind: *kind,
                    branches: sub,
                });
            }
            SchemaNode::AnyValue => {
                self.stack.push(Frame::AnyValueStart);
            }
        }
        Ok(())
    }

    fn push_schema_node(&mut self, schema_idx: usize) {
        let cur = self.runtime_state_count();
        let mut rem = MAX_RUNTIME_AUTOMATON_STATES.saturating_sub(cur);
        if self.push_schema_node_bounded(schema_idx, &mut rem).is_err() {
            self.budget_exceeded = true;
        }
    }

    fn normalize_bounded(&mut self, budget: &mut usize) -> Result<(), String> {
        loop {
            if self.budget_exceeded {
                return Err(format!(
                    "JSON schema runtime automaton expansion exceeded budget ({MAX_RUNTIME_AUTOMATON_STATES})"
                ));
            }
            let Some(top) = self.stack.last() else {
                self.complete = true;
                return Ok(());
            };
            match top {
                Frame::Literal { bytes, pos } if *pos >= bytes.len() => {
                    self.stack.pop();
                }
                Frame::ObjectOrdered {
                    schema_idx,
                    next_field,
                } => {
                    let schema_idx = *schema_idx;
                    let next_field = *next_field;
                    let SchemaNode::Object { props, .. } = &self.schema.nodes[schema_idx] else {
                        unreachable!()
                    };
                    if next_field < props.len() {
                        let mut sep =
                            Vec::with_capacity(1 + props[next_field].key_colon_bytes.len());
                        sep.push(b',');
                        sep.extend_from_slice(&props[next_field].key_colon_bytes);
                        let val_schema = props[next_field].schema;
                        if let Some(Frame::ObjectOrdered { next_field: nf, .. }) =
                            self.stack.last_mut()
                        {
                            *nf = next_field + 1;
                        }
                        self.push_schema_node_bounded(val_schema, budget)?;
                        self.stack.push(Frame::Literal { bytes: sep, pos: 0 });
                    } else {
                        self.stack.pop();
                        self.stack.push(Frame::Literal {
                            bytes: b"}".to_vec(),
                            pos: 0,
                        });
                    }
                }
                Frame::Union { branches, .. } if branches.len() == 1 => {
                    let Some(Frame::Union { mut branches, .. }) = self.stack.pop() else {
                        unreachable!()
                    };
                    let mut only = branches.pop().unwrap();
                    if only.budget_exceeded {
                        self.budget_exceeded = true;
                        return Err(format!(
                            "JSON schema runtime automaton expansion exceeded budget ({MAX_RUNTIME_AUTOMATON_STATES})"
                        ));
                    }
                    if !only.complete {
                        self.stack.append(&mut only.stack);
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    /// Normalize finished parent transitions (e.g. `ObjectOrdered` ready for next field or `}`)
    /// without consuming input bytes.
    fn normalize(&mut self) {
        let cur = self.runtime_state_count();
        let mut rem = MAX_RUNTIME_AUTOMATON_STATES.saturating_sub(cur);
        if self.normalize_bounded(&mut rem).is_err() {
            self.budget_exceeded = true;
        }
    }

    /// Advance the automaton by one byte `b`. Returns `true` if valid, `false` if rejected.
    /// On `false`, the automaton state is unspecified (callers should clone or use `can_accept_bytes`).
    pub fn step_byte(&mut self, b: u8) -> bool {
        self.normalize();
        if self.budget_exceeded || self.complete {
            return false;
        }
        loop {
            let Some(frame) = self.stack.last_mut() else {
                self.complete = true;
                return false;
            };
            match frame {
                Frame::Literal { bytes, pos } => {
                    if *pos < bytes.len() && bytes[*pos] == b {
                        *pos += 1;
                        if *pos == bytes.len() {
                            self.stack.pop();
                            self.normalize();
                        }
                        return true;
                    }
                    return false;
                }
                Frame::String {
                    phase,
                    utf8_rem,
                    utf8_min,
                    utf8_max,
                    chars_written,
                    min_len,
                    max_len,
                } => {
                    match step_json_string(
                        b,
                        phase,
                        utf8_rem,
                        utf8_min,
                        utf8_max,
                        chars_written,
                        *min_len,
                        *max_len,
                        None,
                    ) {
                        StrStep::Continue => return true,
                        StrStep::Closed => {
                            self.stack.pop();
                            self.normalize();
                            return true;
                        }
                        StrStep::Reject => return false,
                    }
                }
                Frame::Number {
                    is_integer,
                    phase,
                    digits,
                    exp_val,
                    buf,
                } => {
                    if step_json_number(b, *is_integer, phase, digits, exp_val, buf) {
                        return true;
                    }
                    if phase.can_finish() {
                        // Number ends before delimiter `b`; pop and let parent consume `b`!
                        self.stack.pop();
                        self.normalize();
                        if self.complete {
                            return false;
                        }
                        continue;
                    }
                    return false;
                }
                Frame::Enum {
                    schema_idx,
                    pos,
                    active,
                } => {
                    let sidx = *schema_idx;
                    let cur_pos = *pos;
                    let SchemaNode::Enum { candidates } = &self.schema.nodes[sidx] else {
                        unreachable!()
                    };
                    let mut next_active = Vec::new();
                    let mut any_complete = false;
                    for &ci in active.iter() {
                        let cand = &candidates[ci];
                        if cand.len() == cur_pos {
                            any_complete = true;
                        }
                        if cand.get(cur_pos) == Some(&b) {
                            next_active.push(ci);
                        }
                    }
                    if !next_active.is_empty() {
                        let new_pos = cur_pos + 1;
                        let finished_only =
                            next_active.len() == 1 && candidates[next_active[0]].len() == new_pos;
                        if finished_only {
                            self.stack.pop();
                            self.normalize();
                        } else {
                            *pos = new_pos;
                            *active = next_active;
                        }
                        return true;
                    }
                    if any_complete {
                        self.stack.pop();
                        self.normalize();
                        if self.complete {
                            return false;
                        }
                        continue;
                    }
                    return false;
                }
                Frame::Array {
                    item_schema,
                    min_items,
                    max_items,
                    count,
                    phase,
                } => {
                    let item = *item_schema;
                    let min_i = *min_items;
                    let max_i = *max_items;
                    match *phase {
                        ArrPhase::Open => {
                            if b != b'[' {
                                return false;
                            }
                            *phase = ArrPhase::FirstOrClose;
                            if min_i > 0 {
                                *count = 1;
                                *phase = ArrPhase::AfterItem;
                                self.push_array_item(item);
                                self.normalize();
                            }
                            return true;
                        }
                        ArrPhase::FirstOrClose => {
                            if b == b']' && min_i == 0 {
                                self.stack.pop();
                                self.normalize();
                                return true;
                            }
                            if !max_i.is_none_or(|mx| mx > 0) {
                                return false;
                            }
                            // Start item 0 and delegate `b` to it!
                            *count = 1;
                            *phase = ArrPhase::AfterItem;
                            self.push_array_item(item);
                            self.normalize();
                            continue;
                        }
                        ArrPhase::AfterItem => {
                            if b == b']' && *count >= min_i {
                                self.stack.pop();
                                self.normalize();
                                return true;
                            }
                            if b == b',' && max_i.is_none_or(|mx| *count < mx) {
                                *count += 1;
                                self.push_array_item(item);
                                self.normalize();
                                return true;
                            }
                            return false;
                        }
                    }
                }
                Frame::ObjectFlex {
                    schema_idx,
                    phase,
                    seen_props,
                    seen_names,
                } => {
                    let sidx = *schema_idx;
                    let SchemaNode::Object {
                        props,
                        required_indices,
                        additional,
                        ..
                    } = &self.schema.nodes[sidx]
                    else {
                        unreachable!()
                    };
                    let all_req_seen = required_indices.iter().all(|&ri| seen_props[ri]);
                    let any_prop_unseen = seen_props.iter().any(|&s| !s);
                    let can_add_more = additional.is_some() || any_prop_unseen;

                    match phase {
                        ObjFlexPhase::Open => {
                            if b != b'{' {
                                return false;
                            }
                            *phase = ObjFlexPhase::FirstKeyOrClose;
                            return true;
                        }
                        ObjFlexPhase::FirstKeyOrClose | ObjFlexPhase::AfterComma => {
                            let allow_close =
                                matches!(phase, ObjFlexPhase::FirstKeyOrClose) && all_req_seen;
                            if b == b'}' && allow_close {
                                self.stack.pop();
                                self.normalize();
                                return true;
                            }
                            if b == b'"' && can_add_more {
                                if additional.is_none() {
                                    let cands: Vec<usize> =
                                        (0..props.len()).filter(|&i| !seen_props[i]).collect();
                                    if cands.is_empty() {
                                        return false;
                                    }
                                    *phase = ObjFlexPhase::MatchingKnownKey {
                                        pos: 1, // already matched opening `"`
                                        candidates: cands,
                                    };
                                } else {
                                    *phase = ObjFlexPhase::FreeKey {
                                        str_phase: StrPhase::Body,
                                        utf8_rem: 0,
                                        utf8_min: 0,
                                        utf8_max: 0,
                                        raw_buf: Vec::new(),
                                    };
                                }
                                return true;
                            }
                            return false;
                        }
                        ObjFlexPhase::MatchingKnownKey { pos, candidates } => {
                            let cur_pos = *pos;
                            let mut next_cands = Vec::new();
                            let mut matched_done: Option<usize> = None;
                            for &pi in candidates.iter() {
                                let kb = &props[pi].key_colon_bytes;
                                if kb.get(cur_pos) == Some(&b) {
                                    if cur_pos + 1 == kb.len() {
                                        matched_done = Some(pi);
                                    } else {
                                        next_cands.push(pi);
                                    }
                                }
                            }
                            if let Some(pi) = matched_done {
                                seen_props[pi] = true;
                                seen_names.push(props[pi].name.clone());
                                let val_schema = props[pi].schema;
                                *phase = ObjFlexPhase::AfterValue;
                                self.push_schema_node(val_schema);
                                self.normalize();
                                return true;
                            }
                            if !next_cands.is_empty() {
                                *pos = cur_pos + 1;
                                *candidates = next_cands;
                                return true;
                            }
                            return false;
                        }
                        ObjFlexPhase::FreeKey {
                            str_phase,
                            utf8_rem,
                            utf8_min,
                            utf8_max,
                            raw_buf,
                        } => {
                            let mut dummy_chars = 0usize;
                            match step_json_string(
                                b,
                                str_phase,
                                utf8_rem,
                                utf8_min,
                                utf8_max,
                                &mut dummy_chars,
                                0,
                                None,
                                Some(raw_buf),
                            ) {
                                StrStep::Continue => return true,
                                StrStep::Closed => {
                                    let Some(key_str) = unescape_json_string_body(raw_buf) else {
                                        return false;
                                    };
                                    // STRICT duplicate-key rejection!
                                    if seen_names.iter().any(|k| k == &key_str) {
                                        return false;
                                    }
                                    seen_names.push(key_str.clone());
                                    let val_schema = if let Some(pi) =
                                        props.iter().position(|p| p.name == key_str)
                                    {
                                        seen_props[pi] = true;
                                        Some(props[pi].schema)
                                    } else {
                                        match additional {
                                            Some(Some(sub)) => Some(*sub),
                                            Some(None) => None,
                                            None => return false,
                                        }
                                    };
                                    *phase = ObjFlexPhase::ExpectColon { val_schema };
                                    return true;
                                }
                                StrStep::Reject => return false,
                            }
                        }
                        ObjFlexPhase::ExpectColon { val_schema } => {
                            if b != b':' {
                                return false;
                            }
                            let vs = *val_schema;
                            *phase = ObjFlexPhase::AfterValue;
                            match vs {
                                Some(idx) => self.push_schema_node(idx),
                                None => self.stack.push(Frame::AnyValueStart),
                            }
                            self.normalize();
                            return true;
                        }
                        ObjFlexPhase::AfterValue => {
                            if b == b'}' && all_req_seen {
                                self.stack.pop();
                                self.normalize();
                                return true;
                            }
                            if b == b',' && can_add_more {
                                *phase = ObjFlexPhase::AfterComma;
                                return true;
                            }
                            return false;
                        }
                    }
                }
                Frame::Union { kind, branches } => {
                    let kind = *kind;
                    let mut survivors = Vec::new();
                    let mut complete_count = 0usize;
                    let old_branches = std::mem::take(branches);
                    for br in old_branches {
                        if br.is_complete() {
                            complete_count += 1;
                        }
                        let mut try_br = br.clone();
                        if try_br.step_byte(b) {
                            survivors.push(try_br);
                        }
                    }
                    if !survivors.is_empty() {
                        *branches = survivors;
                        self.normalize();
                        return true;
                    }
                    let parent_ok = match kind {
                        UnionKind::AnyOf => complete_count >= 1,
                        UnionKind::OneOf => complete_count == 1,
                    };
                    if parent_ok {
                        self.stack.pop();
                        self.normalize();
                        if self.complete {
                            return false;
                        }
                        continue;
                    }
                    return false;
                }
                Frame::AnyValueStart => {
                    self.stack.pop();
                    match b {
                        b'"' => {
                            self.stack.push(Frame::String {
                                phase: StrPhase::Body,
                                utf8_rem: 0,
                                utf8_min: 0,
                                utf8_max: 0,
                                chars_written: 0,
                                min_len: 0,
                                max_len: None,
                            });
                            return true;
                        }
                        b'{' => {
                            self.stack.push(Frame::AnyObject {
                                phase: AnyObjPhase::FirstKeyOrClose,
                                seen_names: Vec::new(),
                            });
                            return true;
                        }
                        b'[' => {
                            let any_idx = self.schema.nodes.len(); // handled by sentinel
                            let _ = any_idx;
                            // Push an untyped array by storing `AnyValue` sentinel? Better:
                            // use `Frame::Array` with a helper or inline `AnyArray`.
                            // Wait: `item_schema` usize::MAX means `AnyValue`!
                            self.stack.push(Frame::Array {
                                item_schema: usize::MAX,
                                min_items: 0,
                                max_items: None,
                                count: 0,
                                phase: ArrPhase::FirstOrClose,
                            });
                            return true;
                        }
                        b't' => {
                            self.stack.push(Frame::Literal {
                                bytes: b"rue".to_vec(),
                                pos: 0,
                            });
                            return true;
                        }
                        b'f' => {
                            self.stack.push(Frame::Literal {
                                bytes: b"alse".to_vec(),
                                pos: 0,
                            });
                            return true;
                        }
                        b'n' => {
                            self.stack.push(Frame::Literal {
                                bytes: b"ull".to_vec(),
                                pos: 0,
                            });
                            return true;
                        }
                        b'-' => {
                            self.stack.push(Frame::Number {
                                is_integer: false,
                                phase: NumPhase::AfterMinus,
                                digits: 0,
                                exp_val: 0,
                                buf: vec![b'-'],
                            });
                            return true;
                        }
                        b'0' => {
                            self.stack.push(Frame::Number {
                                is_integer: false,
                                phase: NumPhase::Zero,
                                digits: 1,
                                exp_val: 0,
                                buf: vec![b'0'],
                            });
                            return true;
                        }
                        b'1'..=b'9' => {
                            self.stack.push(Frame::Number {
                                is_integer: false,
                                phase: NumPhase::IntDigits,
                                digits: 1,
                                exp_val: 0,
                                buf: vec![b],
                            });
                            return true;
                        }
                        _ => return false,
                    }
                }
                Frame::AnyObject { phase, seen_names } => match phase {
                    AnyObjPhase::FirstKeyOrClose => {
                        if b == b'}' {
                            self.stack.pop();
                            self.normalize();
                            return true;
                        }
                        if b == b'"' {
                            *phase = AnyObjPhase::Key {
                                str_phase: StrPhase::Body,
                                utf8_rem: 0,
                                utf8_min: 0,
                                utf8_max: 0,
                                raw_buf: Vec::new(),
                            };
                            return true;
                        }
                        return false;
                    }
                    AnyObjPhase::AfterComma => {
                        if b == b'"' {
                            *phase = AnyObjPhase::Key {
                                str_phase: StrPhase::Body,
                                utf8_rem: 0,
                                utf8_min: 0,
                                utf8_max: 0,
                                raw_buf: Vec::new(),
                            };
                            return true;
                        }
                        return false;
                    }
                    AnyObjPhase::Key {
                        str_phase,
                        utf8_rem,
                        utf8_min,
                        utf8_max,
                        raw_buf,
                    } => {
                        let mut dummy = 0usize;
                        match step_json_string(
                            b,
                            str_phase,
                            utf8_rem,
                            utf8_min,
                            utf8_max,
                            &mut dummy,
                            0,
                            None,
                            Some(raw_buf),
                        ) {
                            StrStep::Continue => return true,
                            StrStep::Closed => {
                                let Some(key_str) = unescape_json_string_body(raw_buf) else {
                                    return false;
                                };
                                if seen_names.iter().any(|k| k == &key_str) {
                                    return false;
                                }
                                seen_names.push(key_str);
                                *phase = AnyObjPhase::ExpectColon;
                                return true;
                            }
                            StrStep::Reject => return false,
                        }
                    }
                    AnyObjPhase::ExpectColon => {
                        if b != b':' {
                            return false;
                        }
                        *phase = AnyObjPhase::AfterValue;
                        self.stack.push(Frame::AnyValueStart);
                        return true;
                    }
                    AnyObjPhase::AfterValue => {
                        if b == b'}' {
                            self.stack.pop();
                            self.normalize();
                            return true;
                        }
                        if b == b',' {
                            *phase = AnyObjPhase::AfterComma;
                            return true;
                        }
                        return false;
                    }
                },
                Frame::ObjectOrdered { .. } => {
                    // `normalize()` always expands `ObjectOrdered` before reaching here.
                    self.normalize();
                    continue;
                }
            }
        }
    }

    /// Check whether `bytes` is a valid continuation from `self` leading to a live or complete
    /// state (avoiding dead ends such as overlapping `oneOf` terminations), reusing `scratch` to
    /// avoid per-token heap allocations during vocabulary masking.
    fn can_accept_bytes_with_scratch(&self, bytes: &[u8], scratch: &mut JsonAutomaton) -> bool {
        if bytes.is_empty() {
            return false;
        }
        scratch.clone_from(self);
        for &b in bytes {
            if !scratch.step_byte(b) {
                return false;
            }
        }
        scratch.is_complete() || scratch.can_accept_any_byte()
    }

    /// Check whether `bytes` is a valid continuation from the current state (without mutating `self`).
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut copy = self.clone();
        for &b in bytes {
            if !copy.step_byte(b) {
                return false;
            }
        }
        copy.is_complete() || copy.can_accept_any_byte()
    }

    /// Advance `self` by `bytes`. Returns `false` if any byte was rejected.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    /// Compute the exact 256-bit set of valid next single bytes at this state.
    pub fn allowed_first_bytes(&self) -> [u64; 4] {
        let mut norm = self.clone();
        norm.normalize();
        norm.allowed_first_bytes_normalized()
    }

    fn allowed_first_bytes_normalized(&self) -> [u64; 4] {
        let mut bits = [0u64; 4];
        if self.budget_exceeded || self.complete {
            return bits;
        }
        let Some(top) = self.stack.last() else {
            return bits;
        };
        let set = |bits: &mut [u64; 4], b: u8| {
            bits[(b >> 6) as usize] |= 1u64 << (b & 63);
        };
        match top {
            Frame::Literal { bytes, pos } => {
                if let Some(&b) = bytes.get(*pos) {
                    set(&mut bits, b);
                }
            }
            Frame::String {
                phase,
                utf8_rem,
                utf8_min,
                utf8_max,
                chars_written,
                min_len,
                max_len,
            } => {
                set_string_allowed_bytes(
                    &mut bits,
                    *phase,
                    *utf8_rem,
                    *utf8_min,
                    *utf8_max,
                    *chars_written,
                    *min_len,
                    *max_len,
                );
            }
            Frame::Number {
                is_integer,
                phase,
                digits,
                exp_val,
                buf,
            } => {
                match *phase {
                    NumPhase::Start => {
                        set(&mut bits, b'-');
                        for b in b'0'..=b'9' {
                            set(&mut bits, b);
                        }
                    }
                    NumPhase::AfterMinus => {
                        for b in b'0'..=b'9' {
                            set(&mut bits, b);
                        }
                    }
                    NumPhase::Zero => {
                        if !*is_integer {
                            set(&mut bits, b'.');
                            set(&mut bits, b'e');
                            set(&mut bits, b'E');
                        }
                    }
                    NumPhase::IntDigits => {
                        if *digits < MAX_NUMBER_DIGITS {
                            for b in b'0'..=b'9' {
                                set(&mut bits, b);
                            }
                        }
                        if !*is_integer {
                            set(&mut bits, b'.');
                            set(&mut bits, b'e');
                            set(&mut bits, b'E');
                        }
                    }
                    NumPhase::FracStart => {
                        if *digits < MAX_NUMBER_DIGITS {
                            for b in b'0'..=b'9' {
                                set(&mut bits, b);
                            }
                        }
                    }
                    NumPhase::FracDigits => {
                        if *digits < MAX_NUMBER_DIGITS {
                            for b in b'0'..=b'9' {
                                set(&mut bits, b);
                            }
                        }
                        set(&mut bits, b'e');
                        set(&mut bits, b'E');
                    }
                    NumPhase::ExpStart => {
                        set(&mut bits, b'+');
                        set(&mut bits, b'-');
                        for b in b'0'..=b'9' {
                            if number_with_byte_is_finite(buf, b) {
                                set(&mut bits, b);
                            }
                        }
                    }
                    NumPhase::ExpSign => {
                        for b in b'0'..=b'9' {
                            if number_with_byte_is_finite(buf, b) {
                                set(&mut bits, b);
                            }
                        }
                    }
                    NumPhase::ExpDigits => {
                        for b in b'0'..=b'9' {
                            let next_exp =
                                exp_val.saturating_mul(10).saturating_add((b - b'0') as u16);
                            if next_exp <= MAX_NUMBER_EXP && number_with_byte_is_finite(buf, b) {
                                set(&mut bits, b);
                            }
                        }
                    }
                }
                if phase.can_finish() && self.stack.len() > 1 {
                    let mut parent = self.clone();
                    parent.stack.pop();
                    parent.normalize();
                    let pb = parent.allowed_first_bytes_normalized();
                    for i in 0..4 {
                        bits[i] |= pb[i];
                    }
                }
            }
            Frame::Enum {
                schema_idx,
                pos,
                active,
            } => {
                let SchemaNode::Enum { candidates } = &self.schema.nodes[*schema_idx] else {
                    unreachable!()
                };
                let mut any_complete = false;
                for &ci in active {
                    let cand = &candidates[ci];
                    if cand.len() == *pos {
                        any_complete = true;
                    }
                    if let Some(&b) = cand.get(*pos) {
                        set(&mut bits, b);
                    }
                }
                if any_complete && self.stack.len() > 1 {
                    let mut parent = self.clone();
                    parent.stack.pop();
                    parent.normalize();
                    let pb = parent.allowed_first_bytes_normalized();
                    for i in 0..4 {
                        bits[i] |= pb[i];
                    }
                }
            }
            Frame::Array {
                item_schema,
                min_items,
                max_items,
                count,
                phase,
            } => match *phase {
                ArrPhase::Open => set(&mut bits, b'['),
                ArrPhase::FirstOrClose => {
                    if *min_items == 0 {
                        set(&mut bits, b']');
                    }
                    if max_items.is_none_or(|mx| mx > 0) {
                        let mut sub = JsonAutomaton {
                            schema: Arc::clone(&self.schema),
                            stack: Vec::with_capacity(4),
                            complete: false,
                            budget_exceeded: false,
                        };
                        if *item_schema == usize::MAX {
                            sub.stack.push(Frame::AnyValueStart);
                        } else {
                            sub.push_schema_node(*item_schema);
                        }
                        sub.normalize();
                        let sb = sub.allowed_first_bytes_normalized();
                        for i in 0..4 {
                            bits[i] |= sb[i];
                        }
                    }
                }
                ArrPhase::AfterItem => {
                    if *count >= *min_items {
                        set(&mut bits, b']');
                    }
                    if max_items.is_none_or(|mx| *count < mx) {
                        set(&mut bits, b',');
                    }
                }
            },
            Frame::ObjectFlex {
                schema_idx,
                phase,
                seen_props,
                ..
            } => {
                let SchemaNode::Object {
                    props,
                    required_indices,
                    additional,
                    ..
                } = &self.schema.nodes[*schema_idx]
                else {
                    unreachable!()
                };
                let all_req_seen = required_indices.iter().all(|&ri| seen_props[ri]);
                let can_add_more = additional.is_some() || seen_props.iter().any(|&s| !s);
                match phase {
                    ObjFlexPhase::Open => set(&mut bits, b'{'),
                    ObjFlexPhase::FirstKeyOrClose => {
                        if all_req_seen {
                            set(&mut bits, b'}');
                        }
                        if can_add_more {
                            set(&mut bits, b'"');
                        }
                    }
                    ObjFlexPhase::AfterComma => {
                        if can_add_more {
                            set(&mut bits, b'"');
                        }
                    }
                    ObjFlexPhase::MatchingKnownKey { pos, candidates } => {
                        for &pi in candidates {
                            if let Some(&b) = props[pi].key_colon_bytes.get(*pos) {
                                set(&mut bits, b);
                            }
                        }
                    }
                    ObjFlexPhase::FreeKey {
                        str_phase,
                        utf8_rem,
                        utf8_min,
                        utf8_max,
                        ..
                    } => {
                        set_string_allowed_bytes(
                            &mut bits, *str_phase, *utf8_rem, *utf8_min, *utf8_max, 0, 0, None,
                        );
                    }
                    ObjFlexPhase::ExpectColon { .. } => set(&mut bits, b':'),
                    ObjFlexPhase::AfterValue => {
                        if all_req_seen {
                            set(&mut bits, b'}');
                        }
                        if can_add_more {
                            set(&mut bits, b',');
                        }
                    }
                }
            }
            Frame::Union { kind, branches } => {
                let mut complete_count = 0usize;
                for br in branches {
                    if br.is_complete() {
                        complete_count += 1;
                    }
                    let bb = br.allowed_first_bytes();
                    for i in 0..4 {
                        bits[i] |= bb[i];
                    }
                }
                let parent_ok = match kind {
                    UnionKind::AnyOf => complete_count >= 1,
                    UnionKind::OneOf => complete_count == 1,
                };
                if parent_ok && self.stack.len() > 1 {
                    let mut parent = self.clone();
                    parent.stack.pop();
                    parent.normalize();
                    let pb = parent.allowed_first_bytes_normalized();
                    for i in 0..4 {
                        bits[i] |= pb[i];
                    }
                }
            }
            Frame::AnyValueStart => {
                for &b in b"\"{[tfn-0123456789" {
                    set(&mut bits, b);
                }
            }
            Frame::AnyObject { phase, .. } => match phase {
                AnyObjPhase::FirstKeyOrClose => {
                    set(&mut bits, b'}');
                    set(&mut bits, b'"');
                }
                AnyObjPhase::AfterComma => set(&mut bits, b'"'),
                AnyObjPhase::Key {
                    str_phase,
                    utf8_rem,
                    utf8_min,
                    utf8_max,
                    ..
                } => {
                    set_string_allowed_bytes(
                        &mut bits, *str_phase, *utf8_rem, *utf8_min, *utf8_max, 0, 0, None,
                    );
                }
                AnyObjPhase::ExpectColon => set(&mut bits, b':'),
                AnyObjPhase::AfterValue => {
                    set(&mut bits, b'}');
                    set(&mut bits, b',');
                }
            },
            Frame::ObjectOrdered { .. } => {}
        }
        bits
    }

    /// Classify the fast path for per-step vocab masking.
    fn mask_fast_path(&self) -> MaskFastPath {
        if self.complete {
            return MaskFastPath::CompleteOnlyEog;
        }
        match self.stack.last() {
            Some(Frame::String {
                phase: StrPhase::Body,
                utf8_rem: 0,
                chars_written,
                max_len,
                ..
            }) => MaskFastPath::StringBody {
                max_rem: max_len.map(|mx| mx.saturating_sub(*chars_written)),
            },
            Some(Frame::ObjectFlex {
                phase:
                    ObjFlexPhase::FreeKey {
                        str_phase: StrPhase::Body,
                        utf8_rem: 0,
                        ..
                    },
                ..
            })
            | Some(Frame::AnyObject {
                phase:
                    AnyObjPhase::Key {
                        str_phase: StrPhase::Body,
                        utf8_rem: 0,
                        ..
                    },
                ..
            }) => MaskFastPath::StringBody { max_rem: None },
            _ => MaskFastPath::General,
        }
    }

    /// Compute the longest unambiguous forced byte string starting from the current state.
    ///
    /// At each step, a byte `b` is forced iff:
    /// 1. The document is NOT yet complete (`!cur.is_complete()`), AND
    /// 2. `cur.allowed_first_bytes()` has **popcount == 1** (ONLY `b` is valid next!).
    ///
    /// This automatically concatenates consecutive forced segments across nested objects,
    /// `const` / 1-element `enum` fields, opening quotes `"`, `null`, `true`/`false` tails,
    /// mandatory array separators, and closing `}}` envelopes!
    pub fn forced_literal_bytes(&self) -> Vec<u8> {
        let mut cur = self.clone();
        cur.normalize();
        let mut out = Vec::new();
        while out.len() < MAX_FORCED_BYTES {
            if cur.is_complete() {
                break;
            }
            let mask = cur.allowed_first_bytes_normalized();
            let count = mask[0].count_ones()
                + mask[1].count_ones()
                + mask[2].count_ones()
                + mask[3].count_ones();
            if count != 1 {
                break;
            }
            let b = first_set_bit(&mask);
            if !cur.step_byte(b) {
                break;
            }
            out.push(b);
        }
        out
    }
}

#[inline]
fn first_set_bit(mask: &[u64; 4]) -> u8 {
    for (wi, &w) in mask.iter().enumerate() {
        if w != 0 {
            return (wi * 64 + w.trailing_zeros() as usize) as u8;
        }
    }
    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrStep {
    Continue,
    Closed,
    Reject,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_json_string(
    b: u8,
    phase: &mut StrPhase,
    utf8_rem: &mut u8,
    utf8_min: &mut u8,
    utf8_max: &mut u8,
    chars_written: &mut usize,
    min_len: usize,
    max_len: Option<usize>,
    mut record_raw: Option<&mut Vec<u8>>,
) -> StrStep {
    match *phase {
        StrPhase::OpenQuote => {
            if b == b'"' {
                *phase = StrPhase::Body;
                StrStep::Continue
            } else {
                StrStep::Reject
            }
        }
        StrPhase::Body => {
            if *utf8_rem > 0 {
                if b >= *utf8_min && b <= *utf8_max {
                    if let Some(buf) = record_raw.as_mut() {
                        buf.push(b);
                    }
                    *utf8_rem -= 1;
                    *utf8_min = 0x80;
                    *utf8_max = 0xBF;
                    if *utf8_rem == 0 {
                        *chars_written += 1;
                    }
                    return StrStep::Continue;
                }
                return StrStep::Reject;
            }
            if b == b'"' {
                if *chars_written >= min_len {
                    return StrStep::Closed;
                }
                return StrStep::Reject;
            }
            if max_len.is_some_and(|mx| *chars_written >= mx) {
                return StrStep::Reject;
            }
            if b == b'\\' {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *phase = StrPhase::Escape;
                return StrStep::Continue;
            }
            if b < 0x20 {
                // RFC 8259 forbids unescaped control characters 0x00..=0x1F.
                return StrStep::Reject;
            }
            if b <= 0x7F {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *chars_written += 1;
                return StrStep::Continue;
            }
            // RFC 3629 strict UTF-8 leading byte ranges.
            match b {
                0xC2..=0xDF => {
                    *utf8_rem = 1;
                    *utf8_min = 0x80;
                    *utf8_max = 0xBF;
                }
                0xE0 => {
                    *utf8_rem = 2;
                    *utf8_min = 0xA0;
                    *utf8_max = 0xBF;
                }
                0xE1..=0xEC | 0xEE..=0xEF => {
                    *utf8_rem = 2;
                    *utf8_min = 0x80;
                    *utf8_max = 0xBF;
                }
                0xED => {
                    *utf8_rem = 2;
                    *utf8_min = 0x80;
                    *utf8_max = 0x9F; // rejects UTF-16 surrogates U+D800..U+DFFF
                }
                0xF0 => {
                    *utf8_rem = 3;
                    *utf8_min = 0x90;
                    *utf8_max = 0xBF;
                }
                0xF1..=0xF3 => {
                    *utf8_rem = 3;
                    *utf8_min = 0x80;
                    *utf8_max = 0xBF;
                }
                0xF4 => {
                    *utf8_rem = 3;
                    *utf8_min = 0x80;
                    *utf8_max = 0x8F; // <= U+10FFFF
                }
                _ => return StrStep::Reject,
            }
            if let Some(buf) = record_raw.as_mut() {
                buf.push(b);
            }
            StrStep::Continue
        }
        StrPhase::Escape => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *phase = StrPhase::Body;
                *chars_written += 1;
                StrStep::Continue
            }
            b'u' => {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *phase = StrPhase::UnicodeHex { rem: 4, acc: 0 };
                StrStep::Continue
            }
            _ => StrStep::Reject,
        },
        StrPhase::UnicodeHex { rem, acc } => {
            let Some(nib) = hex_nibble(b) else {
                return StrStep::Reject;
            };
            // Reject lone low surrogates (`\uDC00..=\uDFFF`) immediately on the 2nd hex digit!
            if rem == 3 && acc == 0xD && nib >= 0xC {
                return StrStep::Reject;
            }
            if let Some(buf) = record_raw.as_mut() {
                buf.push(b);
            }
            let next_acc = (acc << 4) | (nib as u16);
            if rem <= 1 {
                if (0xD800..=0xDBFF).contains(&next_acc) {
                    // High surrogate: must be immediately followed by `\uDC00..=\uDFFF`;
                    // do NOT increment `chars_written` until the low surrogate completes!
                    *phase = StrPhase::SurrogateBackslash;
                } else if (0xDC00..=0xDFFF).contains(&next_acc) {
                    return StrStep::Reject;
                } else {
                    *phase = StrPhase::Body;
                    *chars_written += 1;
                }
            } else {
                *phase = StrPhase::UnicodeHex {
                    rem: rem - 1,
                    acc: next_acc,
                };
            }
            StrStep::Continue
        }
        StrPhase::SurrogateBackslash => {
            if b == b'\\' {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *phase = StrPhase::SurrogateU;
                StrStep::Continue
            } else {
                StrStep::Reject
            }
        }
        StrPhase::SurrogateU => {
            if b == b'u' {
                if let Some(buf) = record_raw.as_mut() {
                    buf.push(b);
                }
                *phase = StrPhase::LowSurrogateHex { rem: 4 };
                StrStep::Continue
            } else {
                StrStep::Reject
            }
        }
        StrPhase::LowSurrogateHex { rem } => {
            let valid = match rem {
                4 => matches!(b, b'd' | b'D'),
                3 => matches!(b, b'c'..=b'f' | b'C'..=b'F'),
                _ => b.is_ascii_hexdigit(),
            };
            if !valid {
                return StrStep::Reject;
            }
            if let Some(buf) = record_raw.as_mut() {
                buf.push(b);
            }
            if rem <= 1 {
                // Escaped surrogate pair `\uD800..\uDBFF\uDC00..\uDFFF` is ONE Unicode scalar value!
                *phase = StrPhase::Body;
                *chars_written += 1;
            } else {
                *phase = StrPhase::LowSurrogateHex { rem: rem - 1 };
            }
            StrStep::Continue
        }
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn set_string_allowed_bytes(
    bits: &mut [u64; 4],
    phase: StrPhase,
    utf8_rem: u8,
    utf8_min: u8,
    utf8_max: u8,
    chars_written: usize,
    min_len: usize,
    max_len: Option<usize>,
) {
    let set = |bits: &mut [u64; 4], b: u8| {
        bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    };
    match phase {
        StrPhase::OpenQuote => set(bits, b'"'),
        StrPhase::Body => {
            if utf8_rem > 0 {
                for b in utf8_min..=utf8_max {
                    set(bits, b);
                }
                return;
            }
            if chars_written >= min_len {
                set(bits, b'"');
            }
            if max_len.is_some_and(|mx| chars_written >= mx) {
                return;
            }
            for b in 0x20u8..=0x7F {
                if b != b'"' {
                    set(bits, b);
                }
            }
            for b in 0xC2u8..=0xF4 {
                set(bits, b);
            }
        }
        StrPhase::Escape => {
            for &b in b"\"\\/bfnrtu" {
                set(bits, b);
            }
        }
        StrPhase::UnicodeHex { rem, acc } => {
            for b in b'0'..=b'9' {
                set(bits, b);
            }
            if rem == 3 && acc == 0xD {
                // Only `0..=B` allowed after `\uD` (rejects lone low surrogates `\uDC00..=\uDFFF`).
                for b in *b"abAB" {
                    set(bits, b);
                }
            } else {
                for b in b'a'..=b'f' {
                    set(bits, b);
                }
                for b in b'A'..=b'F' {
                    set(bits, b);
                }
            }
        }
        StrPhase::SurrogateBackslash => set(bits, b'\\'),
        StrPhase::SurrogateU => set(bits, b'u'),
        StrPhase::LowSurrogateHex { rem } => match rem {
            4 => {
                set(bits, b'd');
                set(bits, b'D');
            }
            3 => {
                for b in b'c'..=b'f' {
                    set(bits, b);
                }
                for b in b'C'..=b'F' {
                    set(bits, b);
                }
            }
            _ => {
                for b in b'0'..=b'9' {
                    set(bits, b);
                }
                for b in b'a'..=b'f' {
                    set(bits, b);
                }
                for b in b'A'..=b'F' {
                    set(bits, b);
                }
            }
        },
    }
}

/// Return `true` iff `buf ++ [b]` parses as a strictly finite IEEE-754 `f64` (accounts for both
/// mantissa magnitude and exponent so e.g. `1000000000e300` -> `1e309` is rejected!).
#[inline]
fn number_with_byte_is_finite(buf: &[u8], b: u8) -> bool {
    let mut tmp = [0u8; 64];
    let n = buf.len();
    if n + 1 > tmp.len() {
        return false;
    }
    tmp[..n].copy_from_slice(buf);
    tmp[n] = b;
    std::str::from_utf8(&tmp[..=n])
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .is_some_and(f64::is_finite)
}

#[inline]
fn step_json_number(
    b: u8,
    is_integer: bool,
    phase: &mut NumPhase,
    digits: &mut u16,
    exp_val: &mut u16,
    buf: &mut Vec<u8>,
) -> bool {
    let ok = match *phase {
        NumPhase::Start => match b {
            b'-' => {
                *phase = NumPhase::AfterMinus;
                true
            }
            b'0' => {
                *phase = NumPhase::Zero;
                *digits += 1;
                true
            }
            b'1'..=b'9' => {
                *phase = NumPhase::IntDigits;
                *digits += 1;
                true
            }
            _ => false,
        },
        NumPhase::AfterMinus => match b {
            b'0' => {
                *phase = NumPhase::Zero;
                *digits += 1;
                true
            }
            b'1'..=b'9' => {
                *phase = NumPhase::IntDigits;
                *digits += 1;
                true
            }
            _ => false,
        },
        NumPhase::Zero => match b {
            b'.' if !is_integer => {
                *phase = NumPhase::FracStart;
                true
            }
            b'e' | b'E' if !is_integer => {
                *phase = NumPhase::ExpStart;
                *exp_val = 0;
                true
            }
            _ => false,
        },
        NumPhase::IntDigits => match b {
            b'0'..=b'9' if *digits < MAX_NUMBER_DIGITS => {
                *digits += 1;
                true
            }
            b'.' if !is_integer => {
                *phase = NumPhase::FracStart;
                true
            }
            b'e' | b'E' if !is_integer => {
                *phase = NumPhase::ExpStart;
                *exp_val = 0;
                true
            }
            _ => false,
        },
        NumPhase::FracStart => match b {
            b'0'..=b'9' if *digits < MAX_NUMBER_DIGITS => {
                *phase = NumPhase::FracDigits;
                *digits += 1;
                true
            }
            _ => false,
        },
        NumPhase::FracDigits => match b {
            b'0'..=b'9' if *digits < MAX_NUMBER_DIGITS => {
                *digits += 1;
                true
            }
            b'e' | b'E' => {
                *phase = NumPhase::ExpStart;
                *exp_val = 0;
                true
            }
            _ => false,
        },
        NumPhase::ExpStart => match b {
            b'+' | b'-' => {
                *phase = NumPhase::ExpSign;
                true
            }
            b'0'..=b'9' if number_with_byte_is_finite(buf, b) => {
                *phase = NumPhase::ExpDigits;
                *exp_val = (b - b'0') as u16;
                true
            }
            _ => false,
        },
        NumPhase::ExpSign => match b {
            b'0'..=b'9' if number_with_byte_is_finite(buf, b) => {
                *phase = NumPhase::ExpDigits;
                *exp_val = (b - b'0') as u16;
                true
            }
            _ => false,
        },
        NumPhase::ExpDigits => match b {
            b'0'..=b'9' => {
                let next = exp_val.saturating_mul(10).saturating_add((b - b'0') as u16);
                if next <= MAX_NUMBER_EXP && number_with_byte_is_finite(buf, b) {
                    *exp_val = next;
                    true
                } else {
                    false
                }
            }
            _ => false,
        },
    };
    if ok {
        buf.push(b);
    }
    ok
}

// Handle `Frame::Array` with `item_schema == usize::MAX` cleanly when normalizing/pushing.
impl JsonAutomaton {
    fn push_array_item(&mut self, item_schema: usize) {
        if item_schema == usize::MAX {
            self.stack.push(Frame::AnyValueStart);
        } else {
            self.push_schema_node(item_schema);
        }
    }
}

// ============================================================================
// Two-Tier Tokenizer Vocabulary Index (Cached per Tokenizer Fingerprint)
// ============================================================================

/// Precomputed byte-piece & fast-mask index for a `Tokenizer` (built once per model).
pub struct VocabIndex {
    n_vocab: usize,
    /// Flat concatenated byte pieces of all normal/byte tokens.
    piece_bytes: Vec<u8>,
    /// `(start, len)` into `piece_bytes` for each token ID (`len == 0` => disallowed/special).
    piece_spans: Vec<(u32, u16)>,
    /// Allowed non-EOG tokens bucketed by `piece[0]` (`0..=255`).
    by_first_byte: Box<[Vec<Token>; 256]>,
    /// Static bitset (`ceil(n_vocab / 64)` words): bit `id` is `1` iff `piece(id)` is non-empty,
    /// valid complete UTF-8, and contains NO `"`, NO `\`, and NO control byte `0x00..=0x1F`.
    pure_str_body_mask: Vec<u64>,
    /// UTF-8 Unicode scalar count of each token in `pure_str_body_mask` (`0` otherwise), enabling
    /// O(1)-compare `maxLength` filtering without cloning the automaton.
    pure_str_chars: Vec<u16>,
    /// Maximum UTF-8 char length among all tokens in `pure_str_body_mask`.
    max_pure_str_chars: usize,
    /// Non-EOG tokens NOT in `pure_str_body_mask` that contain no control bytes `< 0x20`
    /// (tokens containing `"`, `\`, or incomplete UTF-8 sequences — typically < 3% of vocab).
    str_special_tokens: Vec<Token>,
    /// Sorted EOG tokens recognized by the tokenizer.
    eog_tokens: Vec<Token>,
    /// Canonical completion EOG token (`eot` > `eos` > first EOG).
    preferred_eog: Option<Token>,
}

type VocabCacheMap = HashMap<(u64, usize), Arc<VocabIndex>>;
static VOCAB_CACHE: OnceLock<Mutex<VocabCacheMap>> = OnceLock::new();

impl VocabIndex {
    /// Get or build the cached [`VocabIndex`] for `tok`.
    pub fn for_tokenizer(tok: &Tokenizer) -> Arc<Self> {
        let key = (tok.fingerprint, tok.n_vocab());
        let cache = VOCAB_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(existing) = cache.lock().unwrap().get(&key) {
            return Arc::clone(existing);
        }
        let built = Arc::new(Self::build(tok));
        let mut g = cache.lock().unwrap();
        // Keep cache bounded (at most 8 loaded tokenizers in long-lived test processes).
        if g.len() >= 8 {
            g.clear();
        }
        g.insert(key, Arc::clone(&built));
        built
    }

    /// Build a fresh [`VocabIndex`] by scanning `0..tok.n_vocab()` once.
    pub fn build(tok: &Tokenizer) -> Self {
        let n_vocab = tok.n_vocab();
        let mut piece_bytes = Vec::with_capacity(n_vocab * 6);
        let mut piece_spans = vec![(0u32, 0u16); n_vocab];
        let mut by_first_byte: Box<[Vec<Token>; 256]> =
            vec![Vec::new(); 256].into_boxed_slice().try_into().unwrap();
        let n_words = n_vocab.div_ceil(64);
        let mut pure_str_body_mask = vec![0u64; n_words];
        let mut pure_str_chars = vec![0u16; n_vocab];
        let mut max_pure_str_chars = 0usize;
        let mut str_special_tokens = Vec::with_capacity(n_vocab / 16);

        let mut eog_tokens: Vec<Token> = tok.eog_tokens().to_vec();
        if let Some(e) = tok.eot {
            if !eog_tokens.contains(&e) {
                eog_tokens.push(e);
            }
        }
        if let Some(e) = tok.eos {
            if !eog_tokens.contains(&e) {
                eog_tokens.push(e);
            }
        }
        eog_tokens.sort_unstable();
        eog_tokens.dedup();
        let preferred_eog = tok.eot.or(tok.eos).or_else(|| eog_tokens.first().copied());

        for id in 0..n_vocab as Token {
            if tok.is_eog(id) || eog_tokens.binary_search(&id).is_ok() {
                continue;
            }
            let a = tok.token_attr(id);
            if (a & (attr::CONTROL | attr::UNKNOWN | attr::UNUSED | attr::USER_DEFINED)) != 0 {
                continue;
            }
            let piece = tok.piece(id, false);
            if piece.is_empty() || piece.len() > u16::MAX as usize {
                continue;
            }
            let start = piece_bytes.len() as u32;
            piece_bytes.extend_from_slice(&piece);
            piece_spans[id as usize] = (start, piece.len() as u16);
            by_first_byte[piece[0] as usize].push(id);

            let has_ctrl = piece.iter().any(|&b| b < 0x20);
            if !has_ctrl {
                let has_quote_or_bs = piece.iter().any(|&b| b == b'"' || b == b'\\');
                if !has_quote_or_bs {
                    if let Ok(s) = std::str::from_utf8(&piece) {
                        let nc = s.chars().count();
                        pure_str_body_mask[(id as usize) >> 6] |= 1u64 << ((id as usize) & 63);
                        pure_str_chars[id as usize] = nc.min(u16::MAX as usize) as u16;
                        if nc > max_pure_str_chars {
                            max_pure_str_chars = nc;
                        }
                    } else {
                        str_special_tokens.push(id);
                    }
                } else {
                    str_special_tokens.push(id);
                }
            }
        }

        Self {
            n_vocab,
            piece_bytes,
            piece_spans,
            by_first_byte,
            pure_str_body_mask,
            pure_str_chars,
            max_pure_str_chars,
            str_special_tokens,
            eog_tokens,
            preferred_eog,
        }
    }

    #[inline]
    pub fn piece(&self, id: Token) -> &[u8] {
        let Some(&(start, len)) = self.piece_spans.get(id as usize) else {
            return &[];
        };
        if len == 0 {
            return &[];
        }
        let s = start as usize;
        &self.piece_bytes[s..s + len as usize]
    }

    #[inline]
    pub fn is_eog(&self, id: Token) -> bool {
        self.eog_tokens.binary_search(&id).is_ok()
    }

    /// Canonically tokenize a forced literal byte string `literal`, verifying byte-for-byte that
    /// concatenating every returned token's decoded piece equals `literal` with zero special/EOG
    /// tokens. Prefers `tok.encode(literal, false, false)` (natural BPE segmentation) and falls
    /// back to greedy longest-prefix match over `VocabIndex` when needed (e.g. SPM space prefix).
    pub fn canonical_tokenize_literal(
        &self,
        tok: &Tokenizer,
        literal: &[u8],
    ) -> Option<Vec<Token>> {
        if literal.is_empty() {
            return Some(Vec::new());
        }
        if let Ok(s) = std::str::from_utf8(literal) {
            let cand = tok.encode(s, false, false);
            if !cand.is_empty() && self.tokens_match_bytes(&cand, literal) {
                return Some(cand);
            }
        }
        // Fallback: greedy longest-prefix match over allowed normal/byte pieces.
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < literal.len() {
            let rem = &literal[pos..];
            let mut best: Option<(Token, usize)> = None;
            for &id in &self.by_first_byte[rem[0] as usize] {
                let p = self.piece(id);
                if p.len() <= rem.len()
                    && rem.starts_with(p)
                    && best
                        .is_none_or(|(bid, blen)| p.len() > blen || (p.len() == blen && id < bid))
                {
                    best = Some((id, p.len()));
                }
            }
            let (id, len) = best?;
            out.push(id);
            pos += len;
        }
        if self.tokens_match_bytes(&out, literal) {
            Some(out)
        } else {
            None
        }
    }

    fn tokens_match_bytes(&self, toks: &[Token], expected: &[u8]) -> bool {
        let mut off = 0usize;
        for &id in toks {
            let p = self.piece(id);
            if p.is_empty() || off + p.len() > expected.len() || &expected[off..off + p.len()] != p
            {
                return false;
            }
            off += p.len();
        }
        off == expected.len()
    }
}

// ============================================================================
// Runtime Constrained State + Deterministic Fast-Forward Driver
// ============================================================================

/// One provisional verify. A lane consumes one token. Only decision
/// boundaries have a legal list and a compact output row.
#[derive(Default)]
pub struct DecisionTree {
    pub(crate) tokens: Vec<Token>,
    pub(crate) parents: Vec<i32>,
    pub(crate) legal: Vec<Vec<Token>>,
    pub(crate) scores: Vec<Vec<f32>>,
    pub(crate) path: Vec<usize>,
}

impl DecisionTree {
    fn append(&mut self, mut parent: i32, tokens: &[Token], ids: Vec<Token>) -> usize {
        for &t in tokens {
            self.tokens.push(t);
            self.parents.push(parent);
            self.legal.push(Vec::new());
            parent = (self.tokens.len() - 1) as i32;
        }
        self.legal[parent as usize] = ids;
        parent as usize
    }

    /// Follow only tokens actually emitted by the ordinary sampler/FF driver.
    pub(crate) fn follow(&mut self, tokens: &[Token], logits: &mut [f32]) -> bool {
        let before = self.path.len();
        for &t in tokens {
            let parent = self.path.last().map_or(-1, |&i| i as i32);
            let Some(i) =
                (0..self.tokens.len()).find(|&i| self.parents[i] == parent && self.tokens[i] == t)
            else {
                self.path.truncate(before);
                return false;
            };
            self.path.push(i);
        }
        let i = *self.path.last().unwrap();
        if self.legal[i].is_empty() {
            self.path.truncate(before);
            return false;
        }
        logits.fill(f32::NEG_INFINITY);
        for (&id, &v) in self.legal[i].iter().zip(&self.scores[i]) {
            logits[id as usize] = v;
        }
        true
    }
}

pub(crate) fn constrained_limit() -> usize {
    match std::env::var("OXE_CONSTRAINED_TREE").as_deref() {
        Ok("auto" | "on") | Err(_) => std::env::var("OXE_CONSTRAINED_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048)
            .min(2048),
        _ => 0,
    }
}

impl JsonConstrainedState {
    pub(crate) fn restricted_ids(&mut self, limit: usize) -> Option<Vec<Token>> {
        if limit == 0
            || self.peek_forced_token().is_some()
            || matches!(
                self.automaton.mask_fast_path(),
                MaskFastPath::StringBody { max_rem: None }
            )
        {
            return None;
        }
        let n = self.compute_valid_mask();
        (n > 0 && n <= limit).then(|| self.collect_ids(n))
    }

    pub(crate) fn compile_tree(
        &self,
        tok: &Tokenizer,
        root: &[Token],
        ids: &[Token],
        limit: usize,
        cap: usize,
    ) -> Option<DecisionTree> {
        let cap = cap.min(16);
        if root.is_empty() || root.len() >= cap || ids.len() > cap - root.len() {
            return None;
        }
        let mut tree = DecisionTree::default();
        let root_lane = tree.append(-1, root, ids.to_vec());
        let mut queue = VecDeque::from([(root_lane, self.clone())]);
        while let Some((parent, state)) = queue.pop_front() {
            if tree.legal[parent].len() > cap - tree.tokens.len() {
                continue;
            }
            for id in tree.legal[parent].clone() {
                if tree.tokens.len() == cap {
                    break;
                }
                if state.vocab.is_eog(id) {
                    continue;
                }
                let mut child = state.clone();
                if !child.accept_token(tok, id)
                    || child.pending_forced_len() >= cap - tree.tokens.len()
                {
                    continue;
                }
                let mut span = vec![id];
                span.extend(child.peek_forced_run());
                if !span[1..].iter().all(|&t| child.accept_token(tok, t)) {
                    continue;
                }
                let Some(next) = child.restricted_ids(limit) else {
                    continue;
                };
                let lane = tree.append(parent as i32, &span, next);
                queue.push_back((lane, child));
            }
        }
        (tree.tokens.len() > root.len()).then_some(tree)
    }
}

/// Live per-request constrained JSON Schema decoder with exact deterministic fast-forward.
#[derive(Clone)]
pub struct JsonConstrainedState {
    vocab: Arc<VocabIndex>,
    automaton: JsonAutomaton,
    /// Reusable scratch automaton for zero-allocation token probing in `compute_valid_mask`.
    scratch_auto: JsonAutomaton,
    /// Queued canonical forced tokens for the current unambiguous structural envelope.
    forced_queue: VecDeque<Token>,
    /// Reusable valid-token bitset (`ceil(n_vocab / 64)` words) to avoid per-step allocation.
    valid_mask: Vec<u64>,
    // Reuse the exact projection mask until the sampler advances the state.
    valid_count: Option<usize>,
    ignore_eos: bool,
    /// Telemetry: total forced tokens emitted via canonical structural fast-forward.
    pub forced_tokens_emitted: usize,
    /// Telemetry: total free-form tokens sampled via masked logits.
    pub free_tokens_sampled: usize,
}

impl JsonConstrainedState {
    /// Initialize constrained decoding state for `schema` and `tok`, enforcing the hard runtime
    /// automaton state budget (`MAX_RUNTIME_AUTOMATON_STATES`).
    pub fn new(schema: &JsonSchema, tok: &Tokenizer, ignore_eos: bool) -> Result<Self, String> {
        let vocab = VocabIndex::for_tokenizer(tok);
        let n_words = vocab.n_vocab.div_ceil(64);
        let automaton = schema.try_start_automaton()?;
        let scratch_auto = automaton.clone();
        let mut st = Self {
            vocab,
            automaton,
            scratch_auto,
            forced_queue: VecDeque::with_capacity(32),
            valid_mask: vec![0u64; n_words],
            valid_count: None,
            ignore_eos,
            forced_tokens_emitted: 0,
            free_tokens_sampled: 0,
        };
        st.refresh_forced(tok);
        Ok(st)
    }

    pub fn automaton(&self) -> &JsonAutomaton {
        &self.automaton
    }

    pub fn vocab(&self) -> &VocabIndex {
        &self.vocab
    }

    /// Recompute `forced_queue` whenever empty: if the automaton forces an unambiguous literal
    /// byte run (and optionally finishes directly into `preferred_eog`), canonically tokenize and
    /// queue it.
    fn refresh_forced(&mut self, tok: &Tokenizer) {
        if !self.forced_queue.is_empty() {
            return;
        }
        let forced_bytes = self.automaton.forced_literal_bytes();
        if !forced_bytes.is_empty() {
            let mut after = self.automaton.clone();
            let lands_live_or_complete = after.advance_bytes(&forced_bytes)
                && (after.is_complete() || after.can_accept_any_byte());
            if lands_live_or_complete {
                if let Some(toks) = self.vocab.canonical_tokenize_literal(tok, &forced_bytes) {
                    for t in toks {
                        self.forced_queue.push_back(t);
                    }
                    // Check whether the forced bytes finish the entire JSON document with no further
                    // bytes allowed — if so, append `preferred_eog` directly to the same forced run!
                    if !self.ignore_eos && after.is_complete() && !after.can_accept_any_byte() {
                        if let Some(eog) = self.vocab.preferred_eog {
                            self.forced_queue.push_back(eog);
                        }
                    }
                    return;
                }
            }
        }
        if !self.ignore_eos && self.automaton.is_complete() && !self.automaton.can_accept_any_byte()
        {
            if let Some(eog) = self.vocab.preferred_eog {
                self.forced_queue.push_back(eog);
            }
        }
    }

    /// Peek at the next uniquely forced token (if any) without mutating state.
    /// Both step-by-step masked decoding (`OXE_JSON_FF=0`) and batched fast-forward (`OXE_JSON_FF=1`)
    /// MUST pick this exact token, guaranteeing 100% equivalence!
    #[inline]
    pub fn peek_forced_token(&self) -> Option<Token> {
        self.forced_queue.front().copied()
    }

    /// Number of consecutive forced tokens currently queued for fast-forward batching.
    #[inline]
    pub fn pending_forced_len(&self) -> usize {
        self.forced_queue.len()
    }

    /// Inspect all currently queued forced tokens (in exact emission order).
    pub fn peek_forced_run(&self) -> Vec<Token> {
        self.forced_queue.iter().copied().collect()
    }

    /// Accept token `t` into the constrained state, advancing the automaton and refreshing any
    /// newly forced structural envelope.
    pub fn accept_token(&mut self, tok: &Tokenizer, t: Token) -> bool {
        self.valid_count = None;
        if let Some(&front) = self.forced_queue.front() {
            if front == t {
                self.forced_queue.pop_front();
                self.forced_tokens_emitted += 1;
                if !self.vocab.is_eog(t) {
                    let piece = self.vocab.piece(t);
                    if !self.automaton.advance_bytes(piece) {
                        return false;
                    }
                }
                if self.forced_queue.is_empty() {
                    self.refresh_forced(tok);
                }
                return true;
            }
        }
        self.forced_queue.clear();
        self.free_tokens_sampled += 1;
        if self.vocab.is_eog(t) {
            return self.automaton.is_complete();
        }
        let piece = self.vocab.piece(t);
        if !self.automaton.advance_bytes(piece) {
            return false;
        }
        self.refresh_forced(tok);
        true
    }

    /// Compute the exact valid-token bitset for the current state and return the count of valid
    /// tokens. Uses the two-tier `VocabIndex` fast path (`< 0.2 ms` on 152K vocab).
    pub fn compute_valid_mask(&mut self) -> usize {
        if let Some(count) = self.valid_count {
            return count;
        }
        let count = self.build_mask();
        self.valid_count = Some(count);
        count
    }

    fn build_mask(&mut self) -> usize {
        if let Some(forced_t) = self.peek_forced_token() {
            self.valid_mask.fill(0);
            let idx = forced_t as usize;
            if idx < self.vocab.n_vocab {
                self.valid_mask[idx >> 6] |= 1u64 << (idx & 63);
                return 1;
            }
            return 0;
        }

        let mut count = 0usize;
        match self.automaton.mask_fast_path() {
            MaskFastPath::CompleteOnlyEog => {
                self.valid_mask.fill(0);
                for &eog in &self.vocab.eog_tokens {
                    let idx = eog as usize;
                    if idx < self.vocab.n_vocab {
                        self.valid_mask[idx >> 6] |= 1u64 << (idx & 63);
                        count += 1;
                    }
                }
            }
            MaskFastPath::StringBody { max_rem } => {
                // Fast path: bulk-copy the precomputed ~95% pure string-body bitset!
                match max_rem {
                    Some(0) => {
                        self.valid_mask.fill(0);
                    }
                    Some(rem) if rem < self.vocab.max_pure_str_chars => {
                        let rem_u16 = rem.min(u16::MAX as usize) as u16;
                        for (wi, &src_w) in self.vocab.pure_str_body_mask.iter().enumerate() {
                            let mut w = src_w;
                            let mut kept = 0u64;
                            let base = wi * 64;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                if self.vocab.pure_str_chars[base + bit] <= rem_u16 {
                                    kept |= 1u64 << bit;
                                }
                            }
                            self.valid_mask[wi] = kept;
                            count += kept.count_ones() as usize;
                        }
                    }
                    _ => {
                        self.valid_mask
                            .copy_from_slice(&self.vocab.pure_str_body_mask);
                        for &w in &self.valid_mask {
                            count += w.count_ones() as usize;
                        }
                    }
                }
                // Check ONLY the ~2-5% special tokens (containing `"`, `\`, or incomplete UTF-8).
                let allowed = self.automaton.allowed_first_bytes();
                for &id in &self.vocab.str_special_tokens {
                    let piece = self.vocab.piece(id);
                    let b0 = piece[0];
                    if (allowed[(b0 >> 6) as usize] & (1u64 << (b0 & 63))) == 0 {
                        continue;
                    }
                    if self
                        .automaton
                        .can_accept_bytes_with_scratch(piece, &mut self.scratch_auto)
                    {
                        let idx = id as usize;
                        let bit = 1u64 << (idx & 63);
                        if (self.valid_mask[idx >> 6] & bit) == 0 {
                            self.valid_mask[idx >> 6] |= bit;
                            count += 1;
                        }
                    }
                }
            }
            MaskFastPath::General => {
                self.valid_mask.fill(0);
                let allowed = self.automaton.allowed_first_bytes();
                for (wi, &word) in allowed.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let b = wi * 64 + bit;
                        for &id in &self.vocab.by_first_byte[b] {
                            let piece = self.vocab.piece(id);
                            if self
                                .automaton
                                .can_accept_bytes_with_scratch(piece, &mut self.scratch_auto)
                            {
                                let idx = id as usize;
                                self.valid_mask[idx >> 6] |= 1u64 << (idx & 63);
                                count += 1;
                            }
                        }
                    }
                }
                if self.automaton.is_complete() {
                    for &eog in &self.vocab.eog_tokens {
                        let idx = eog as usize;
                        if idx < self.vocab.n_vocab {
                            let bit = 1u64 << (idx & 63);
                            if (self.valid_mask[idx >> 6] & bit) == 0 {
                                self.valid_mask[idx >> 6] |= bit;
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        count
    }

    /// Return all currently valid token IDs (useful for diagnostics and tests).
    pub fn valid_token_ids(&mut self) -> Vec<Token> {
        let count = self.compute_valid_mask();
        self.collect_ids(count)
    }

    fn collect_ids(&self, count: usize) -> Vec<Token> {
        let mut out = Vec::with_capacity(count);
        for (wi, &word) in self.valid_mask.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let id = (wi * 64 + bit) as Token;
                if (id as usize) < self.vocab.n_vocab {
                    out.push(id);
                }
            }
        }
        out
    }

    /// Mask `logits` in place: every disallowed token is set to `-inf`, and every valid token
    /// with a non-finite logit is clamped to `-1e30` so at least one finite valid token always
    /// survives greedy & `T > 0` sampling. Returns the number of valid tokens.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> usize {
        let count = self.compute_valid_mask();
        if count == 0 {
            // Fail closed: mask EVERY logit to `-inf` rather than leaving invalid logits unmasked.
            logits.fill(f32::NEG_INFINITY);
            return 0;
        }
        let n = logits.len();
        let full_words = n / 64;
        for wi in 0..full_words {
            let mask = self.valid_mask.get(wi).copied().unwrap_or(0);
            let base = wi * 64;
            if mask == 0 {
                logits[base..base + 64].fill(f32::NEG_INFINITY);
            } else if mask == u64::MAX {
                for v in &mut logits[base..base + 64] {
                    if !v.is_finite() {
                        *v = -1e30;
                    }
                }
            } else {
                for bit in 0..64 {
                    let v = &mut logits[base + bit];
                    if (mask & (1u64 << bit)) == 0 {
                        *v = f32::NEG_INFINITY;
                    } else if !v.is_finite() {
                        *v = -1e30;
                    }
                }
            }
        }
        let rem_base = full_words * 64;
        let rem_mask = self.valid_mask.get(full_words).copied().unwrap_or(0);
        for bit in 0..(n - rem_base) {
            let v = &mut logits[rem_base + bit];
            if (rem_mask & (1u64 << bit)) == 0 {
                *v = f32::NEG_INFINITY;
            } else if !v.is_finite() {
                *v = -1e30;
            }
        }
        count
    }
}

// ============================================================================
// Unit Tests & Equivalence Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, EngineError};
    use crate::generate::{GenParams, Worker};
    use crate::sampling::SamplingParams;
    use serde_json::json;

    /// Build a realistic synthetic GPT-2 byte-level BPE tokenizer containing:
    /// - all 256 single-byte tokens (for exact byte-level UTF-8 coverage),
    /// - realistic multi-byte BPE merges (`{"`, `":"`, `","`, `"}}`, `tool`, `args`, `path`,
    ///   `read_file`, `write_file`, `src/`, `main.rs`, `true`, `false`, `null`, etc.),
    /// - an EOT token `<|im_end|>`.
    fn make_test_tokenizer() -> Tokenizer {
        use tokenizer::gguf_meta::Meta;
        let mut tokens: Vec<String> = Vec::new();
        let mut types: Vec<i64> = Vec::new();

        // 0..256: every single byte encoded with GPT-2 byte_to_cpt_table
        let b2c = tokenizer::unicode::byte_to_cpt_table();
        for b in 0u8..=255 {
            tokens.push(b2c[b as usize].to_string());
            types.push(1); // NORMAL
        }

        let encode_bpe_str =
            |s: &str| -> String { s.as_bytes().iter().map(|&b| b2c[b as usize]).collect() };

        // Multi-byte BPE tokens simulating real Qwen/MiniCPM5 vocab merges!
        let extra = [
            "{\"",
            "\":\"",
            "\",\"",
            "\":",
            ",\"",
            "\"}}",
            "}}",
            "\"}",
            "tool",
            "args",
            "path",
            "line_start",
            "line_end",
            "content",
            "dry_run",
            "read_file",
            "write_file",
            "search",
            "src/",
            "main.rs",
            "hello",
            "world",
            "true",
            "false",
            "null",
            "42",
            "100",
            "00",
            "rs\",\"",
            "\\n",
            "\\u0041",
            "café",
            "🚀",
        ];
        let mut merges: Vec<String> = Vec::new();
        // Build simple valid pair merges for a subset so `tok.encode` exercises multi-token BPE!
        for &w in &extra {
            let enc = encode_bpe_str(w);
            if !tokens.contains(&enc) {
                tokens.push(enc);
                types.push(1);
            }
        }
        // Add explicit merges for common structural pairs
        for &(a, b) in &[
            ("{", "\""),
            ("\"", ":"),
            ("\":", "\""),
            ("\"", ","),
            ("\",", "\""),
            (",", "\""),
            ("\"", "}"),
            ("}", "}"),
            ("\"}", "}"),
        ] {
            merges.push(format!("{} {}", encode_bpe_str(a), encode_bpe_str(b)));
        }

        // Control / EOG token at the end
        let eot_id = tokens.len() as i64;
        tokens.push("<|im_end|>".to_string());
        types.push(3); // CONTROL

        let mut md: HashMap<String, Meta> = HashMap::new();
        md.insert("tokenizer.ggml.model".into(), Meta::Str("gpt2".into()));
        md.insert("tokenizer.ggml.pre".into(), Meta::Str("qwen2".into()));
        md.insert(
            "tokenizer.ggml.tokens".into(),
            Meta::Array(tokens.into_iter().map(Meta::Str).collect()),
        );
        md.insert(
            "tokenizer.ggml.token_type".into(),
            Meta::Array(types.into_iter().map(Meta::Int).collect()),
        );
        md.insert(
            "tokenizer.ggml.merges".into(),
            Meta::Array(merges.into_iter().map(Meta::Str).collect()),
        );
        md.insert("tokenizer.ggml.eot_token_id".into(), Meta::Int(eot_id));
        md.insert("tokenizer.ggml.eos_token_id".into(), Meta::Int(eot_id));
        md.insert(
            "tokenizer.chat_template".into(),
            Meta::Str("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}".into()),
        );
        Tokenizer::from_metadata(&md).expect("build synthetic tokenizer")
    }

    /// Deterministic stateful mock engine whose logits depend ONLY on the exact sequence of tokens
    /// fed so far (so `prefill([a, b, c])` produces bit-identical logits to `decode(a); decode(b);
    /// decode(c)`!), and counts how many `prefill`/`decode` calls and `lm_head` projections ran.
    struct CausalMockEngine {
        n_vocab: usize,
        n_ctx: usize,
        tokens: Vec<u32>,
        logits: Vec<f32>,
        lm_head_evals: usize,
        tree_hits: usize,
        provisional: usize,
        trees: usize,
        engine_calls: usize,
    }

    impl CausalMockEngine {
        fn new(n_vocab: usize, n_ctx: usize) -> Self {
            Self {
                n_vocab,
                n_ctx,
                tokens: Vec::new(),
                logits: vec![0.0; n_vocab],
                lm_head_evals: 0,
                tree_hits: 0,
                provisional: 0,
                trees: 0,
                engine_calls: 0,
            }
        }

        fn recompute_logits(&mut self) {
            // Deterministic hash of full causal token history -> exact causal equivalence between
            // batched prefill and step-by-step decode!
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &t in &self.tokens {
                h ^= t as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            for (i, slot) in self.logits.iter_mut().enumerate() {
                let mut x = h ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                x ^= x >> 30;
                x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                x ^= x >> 27;
                // Spread logits in [-4.0, +4.0] so sampling & greedy both exercise rich choices.
                *slot = ((x & 0xFFFF) as f32 / 8192.0) - 4.0;
            }
        }
    }

    impl Engine for CausalMockEngine {
        type Snapshot = Vec<u32>;
        fn n_ctx(&self) -> usize {
            self.n_ctx
        }
        fn n_vocab(&self) -> usize {
            self.n_vocab
        }
        fn n_past(&self) -> usize {
            self.tokens.len() + self.provisional
        }
        fn reset(&mut self) {
            self.tokens.clear();
            self.provisional = 0;
        }
        fn prefill(&mut self, tokens: &[u32]) -> crate::engine::Result<&[f32]> {
            if self.tokens.len() + tokens.len() > self.n_ctx {
                return Err(EngineError("exceeded n_ctx".into()));
            }
            self.tokens.extend_from_slice(tokens);
            self.engine_calls += 1;
            self.lm_head_evals += 1;
            self.recompute_logits();
            Ok(&self.logits)
        }
        fn constrained_lanes(&self) -> usize {
            16
        }
        fn verify_constrained(&mut self, tree: &mut DecisionTree) -> crate::engine::Result<()> {
            assert!(tree.tokens.len() <= 16 && self.n_past() + tree.tokens.len() <= self.n_ctx);
            self.engine_calls += 1;
            self.trees += 1;
            self.provisional = tree.tokens.len();
            let base = self.tokens.len();
            for (ln, ids) in tree.legal.iter().enumerate() {
                if ids.is_empty() {
                    tree.scores.push(Vec::new());
                    continue;
                }
                let mut path = vec![ln];
                while let Ok(parent) = usize::try_from(tree.parents[*path.last().unwrap()]) {
                    path.push(parent);
                }
                self.tokens
                    .extend(path.iter().rev().map(|&i| tree.tokens[i]));
                self.recompute_logits();
                tree.scores
                    .push(ids.iter().map(|&i| self.logits[i as usize]).collect());
                self.tokens.truncate(base);
            }
            Ok(())
        }
        fn commit_constrained(&mut self, tree: &DecisionTree) -> crate::engine::Result<()> {
            self.provisional = 0;
            self.tree_hits += tree
                .path
                .iter()
                .filter(|&&i| !tree.legal[i].is_empty())
                .count()
                - 1;
            self.tokens
                .extend(tree.path.iter().map(|&i| tree.tokens[i]));
            Ok(())
        }
        fn prefill_quiet(&mut self, tokens: &[u32]) -> crate::engine::Result<()> {
            if self.tokens.len() + tokens.len() > self.n_ctx {
                return Err(EngineError("exceeded n_ctx".into()));
            }
            self.tokens.extend_from_slice(tokens);
            self.engine_calls += 1;
            Ok(())
        }
        fn snapshot(&mut self) -> crate::engine::Result<Self::Snapshot> {
            Ok(self.tokens.clone())
        }
        fn restore(&mut self, snap: &Self::Snapshot) -> crate::engine::Result<()> {
            self.tokens = snap.clone();
            Ok(())
        }
    }

    fn nested_tool_call_schema() -> Json {
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["tool", "args", "meta"],
            "properties": {
                "tool": {
                    "type": "string",
                    "enum": ["read_file", "write_file", "search"]
                },
                "args": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["path", "line_start", "dry_run"],
                    "properties": {
                        "path": { "type": "string", "minLength": 1, "maxLength": 24 },
                        "line_start": { "type": "integer" },
                        "dry_run": { "type": "boolean" }
                    }
                },
                "meta": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["version", "tags", "note"],
                    "properties": {
                        "version": { "const": 2 },
                        "tags": {
                            "type": "array",
                            "items": { "type": "string", "maxLength": 8 },
                            "minItems": 1,
                            "maxItems": 2
                        },
                        "note": {
                            "anyOf": [
                                { "type": "string", "maxLength": 12 },
                                { "type": "null" }
                            ]
                        }
                    }
                }
            }
        })
    }

    #[test]
    fn json_ff_schema_validation_rejects_invalid_duplicate_keys_and_nonfinite() {
        // 1. Strict nested tool-call schema accepts valid JSON and rejects malformed / wrong types
        let schema = JsonSchema::from_value(&nested_tool_call_schema()).unwrap();
        let good = r#"{"tool":"read_file","args":{"path":"src/main.rs","line_start":42,"dry_run":false},"meta":{"version":2,"tags":["rust"],"note":null}}"#;
        assert!(schema.validate_json(good).is_ok());

        // Missing required key / wrong key / trailing garbage / non-finite numbers
        assert!(schema.validate_json(r#"{"tool":"unknown","args":{"path":"a","line_start":1,"dry_run":true},"meta":{"version":2,"tags":["x"],"note":null}}"#).is_err());
        assert!(schema.validate_json(r#"{"tool":"read_file","args":{"path":"a","line_start":NaN,"dry_run":true},"meta":{"version":2,"tags":["x"],"note":null}}"#).is_err());
        assert!(schema.validate_json(r#"{"tool":"read_file","args":{"path":"a","line_start":Infinity,"dry_run":true},"meta":{"version":2,"tags":["x"],"note":null}}"#).is_err());
        assert!(schema.validate_json(r#"{"tool":"read_file","args":{"path":"a","line_start":01,"dry_run":true},"meta":{"version":2,"tags":["x"],"note":null}}"#).is_err());
        assert!(schema.validate_json(r#"{"tool":"read_file","args":{"path":"a","line_start":1.5,"dry_run":true},"meta":{"version":2,"tags":["x"],"note":null}}"#).is_err());

        // 2. Duplicate-key rejection (including JSON unicode escape equivalence!)
        let flex_schema = JsonSchema::from_value(&json!({
            "type": "object",
            "additionalProperties": true,
            "required": ["foo"],
            "properties": {
                "foo": { "type": "number" }
            }
        }))
        .unwrap();
        assert!(flex_schema
            .validate_json(r#"{"foo":3.14,"bar":"ok"}"#)
            .is_ok());
        assert!(flex_schema.validate_json(r#"{"foo":1,"foo":2}"#).is_err());
        assert!(flex_schema
            .validate_json(r#"{"foo":1,"f\u006fo":2}"#)
            .is_err());
        assert!(flex_schema.validate_json(r#"{"foo":1e309}"#).is_err()); // non-finite f64 overflow
        assert!(flex_schema.validate_json(r#"{"foo":1e300}"#).is_ok()); // finite f64

        // 3. Strict JSON escapes & UTF-8 boundary checks
        let str_schema = JsonSchema::from_value(&json!({ "type": "string" })).unwrap();
        assert!(str_schema
            .validate_json(r#""hello\n\t\"\\\u0041 café 🚀""#)
            .is_ok());
        assert!(str_schema.validate_json("\"raw\nnewline\"").is_err()); // unescaped control char
        assert!(str_schema.validate_json(r#""\x41""#).is_err()); // invalid escape
        assert!(str_schema.validate_json(r#""\u123""#).is_err()); // short \uXXXX

        // Reject invalid UTF-8 bytes directly at byte level (overlong 0xC0 0xAF, surrogate 0xED 0xA0 0x80)
        let mut a1 = str_schema.start_automaton();
        assert!(a1.step_byte(b'"'));
        assert!(!a1.step_byte(0xC0));
        assert!(!a1.step_byte(0x80));
        let mut a2 = str_schema.start_automaton();
        assert!(a2.step_byte(b'"'));
        assert!(a2.step_byte(0xED));
        assert!(!a2.step_byte(0xA0)); // UTF-16 surrogate rejected!
        assert!(a2.step_byte(0x9F)); // valid 3-byte UTF-8 continuation accepted!
    }

    #[test]
    fn constrained_tree_equivalence_and_truncation() {
        let tok = make_test_tokenizer();
        let prompt = tok.encode("Call:", false, false);
        let schema = Arc::new(
            JsonSchema::from_value(&json!({
                "type":"object","additionalProperties":false,"required":["a","b"],
                "properties":{"a":{"type":"boolean"},"b":{"enum":["a\"b","hello world","no"]},
                "c":{"type":"array","minItems":1,"maxItems":2,"items":{"type":"boolean"}}}
            }))
            .unwrap(),
        );
        let mut trees = 0;
        let mut hits = 0;
        for temperature in [0., 0.85] {
            for (n_predict, ctx) in [(4, 256), (9, 256), (15, 256), (80, 256), (80, 20)] {
                let mut p = GenParams {
                    json_schema: Some(schema.clone()),
                    json_ff: false,
                    n_predict,
                    sampling: SamplingParams {
                        seed: 132,
                        temperature,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut full = Worker::new(CausalMockEngine::new(tok.n_vocab(), ctx), 64);
                let mut sparse = Worker::new(CausalMockEngine::new(tok.n_vocab(), ctx), 64);
                let a = full.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
                p.json_ff = true;
                let b = sparse.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
                assert_eq!((a.text, a.tokens, a.stop), (b.text, b.tokens, b.stop));
                assert_eq!(full.engine.tokens, sparse.engine.tokens);
                assert_eq!(sparse.cache.tokens, sparse.engine.tokens);
                assert_eq!(sparse.engine.provisional, 0);
                trees += sparse.engine.trees;
                hits += sparse.engine.tree_hits;
            }
        }
        if constrained_limit() >= 256 {
            assert!(trees > 0 && hits > 0);
        }
        let p = GenParams {
            json_schema: Some(schema),
            json_ff: true,
            n_predict: 80,
            ..Default::default()
        };
        for stop in 2..12 {
            let mut worker = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
            let result = worker.generate(&tok, &prompt, &p, &mut |row| row.n_decoded < stop);
            assert!(matches!(result, Err(crate::generate::GenError::Cancelled)));
            assert_eq!(worker.engine.provisional, 0);
            assert_eq!(worker.engine.tokens, worker.cache.tokens);
        }
    }

    #[test]
    fn restricted_mask_ties_eog_and_distribution() {
        use crate::sampling::{argmax, sample_distribution};
        let tok = make_test_tokenizer();
        let schema = JsonSchema::from_value(&json!({"type":"boolean"})).unwrap();
        let mut js = JsonConstrainedState::new(&schema, &tok, false).unwrap();
        let ids = js.restricted_ids(2048).unwrap();
        assert!(ids.len() > 1 && js.restricted_ids(ids.len() - 1).is_none());
        assert_eq!(ids, js.valid_token_ids());
        let mut full = vec![8.; tok.n_vocab()];
        let mut sparse = vec![f32::NEG_INFINITY; tok.n_vocab()];
        for &i in &ids {
            sparse[i as usize] = full[i as usize];
        }
        js.mask_logits(&mut full);
        js.mask_logits(&mut sparse);
        assert_eq!(argmax(&sparse), ids[0]);
        assert_eq!(argmax(&full), argmax(&sparse));
        let p = SamplingParams {
            temperature: 0.8,
            ..Default::default()
        };
        assert_eq!(
            sample_distribution(&full, &p),
            sample_distribution(&sparse, &p)
        );
        for t in tok.encode("true", false, false) {
            assert!(js.accept_token(&tok, t));
        }
        let end = js.valid_token_ids();
        assert!(!end.is_empty() && end.iter().all(|&t| tok.is_eog(t)));
    }

    #[test]
    fn json_ff_exact_equivalence_greedy_and_sampled_t_gt_0() {
        let tok = make_test_tokenizer();
        let schema = Arc::new(JsonSchema::from_value(&nested_tool_call_schema()).unwrap());
        let prompt = tok.encode("Call the read_file tool:", false, false);

        for &(temp, seed) in &[(0.0f32, 42u64), (0.8f32, 12345u64), (1.1f32, 99999u64)] {
            let mut gp_step = GenParams {
                n_predict: 160,
                sampling: SamplingParams {
                    temperature: temp,
                    top_k: 40,
                    top_p: 0.95,
                    min_p: 0.0,
                    seed,
                    ..Default::default()
                },
                json_schema: Some(Arc::clone(&schema)),
                json_ff: false,
                ..Default::default()
            };
            let mut gp_ff = gp_step.clone();
            gp_ff.json_ff = true;

            let mut w_step = Worker::new(CausalMockEngine::new(tok.n_vocab(), 512), 64);
            let mut w_ff = Worker::new(CausalMockEngine::new(tok.n_vocab(), 512), 64);

            let mut partials_step = String::new();
            let r_step = w_step
                .generate(&tok, &prompt, &gp_step, &mut |p| {
                    partials_step.push_str(&p.text);
                    true
                })
                .expect("step-by-step constrained generate");

            let mut partials_ff = String::new();
            let r_ff = w_ff
                .generate(&tok, &prompt, &gp_ff, &mut |p| {
                    partials_ff.push_str(&p.text);
                    true
                })
                .expect("fast-forward constrained generate");

            // 100% TOKEN-FOR-TOKEN & TEXT-FOR-TEXT EXACT EQUIVALENCE!
            assert_eq!(
                r_ff.tokens, r_step.tokens,
                "token mismatch at temp={temp}, seed={seed}: ff={:?} vs step={:?}",
                r_ff.text, r_step.text
            );
            assert_eq!(r_ff.text, r_step.text);
            assert_eq!(partials_ff, partials_step);
            assert_eq!(r_ff.stop, r_step.stop);
            assert_eq!(r_ff.n_decoded, r_step.n_decoded);
            assert_eq!(
                w_ff.engine.n_past(),
                w_step.engine.n_past(),
                "KV cache n_past mismatch!"
            );
            assert_eq!(
                w_ff.cache.tokens, w_step.cache.tokens,
                "KV cache token list mismatch!"
            );

            // Output MUST be 100% valid JSON matching the schema!
            schema.validate_json(&r_ff.text).unwrap_or_else(|e| {
                panic!("invalid JSON output (temp={temp}): {e}\n{}", r_ff.text)
            });

            // Fast-forward MUST skip lm_head evaluations compared to step-by-step!
            assert!(
                r_ff.timings.json_ff_tokens > 0 && r_ff.timings.json_ff_jumps > 0,
                "expected fast-forward tokens & jumps, got {:?}",
                r_ff.timings
            );
            assert!(
                w_ff.engine.lm_head_evals < w_step.engine.lm_head_evals,
                "fast-forward should run fewer lm_head evals: ff={} vs step={}",
                w_ff.engine.lm_head_evals,
                w_step.engine.lm_head_evals
            );
            eprintln!(
                "json_ff_equiv(temp={temp}): PASS EXACT | decoded={} ff_toks={} ({:.1}%) jumps={} | lm_head_evals: step={} -> ff={} | json={}",
                r_ff.n_decoded,
                r_ff.timings.json_ff_tokens,
                100.0 * r_ff.timings.json_ff_tokens as f64 / r_ff.n_decoded.max(1) as f64,
                r_ff.timings.json_ff_jumps,
                w_step.engine.lm_head_evals,
                w_ff.engine.lm_head_evals,
                r_ff.text,
            );
            gp_step.n_predict = 128; // keep compiler happy
        }
    }

    #[test]
    fn json_ff_respects_max_tokens_and_stop_sequences() {
        let tok = make_test_tokenizer();
        let schema = Arc::new(JsonSchema::from_value(&nested_tool_call_schema()).unwrap());
        let prompt = tok.encode("Test budget and stop:", false, false);

        // 1. Tight `max_tokens = 3` cuts right inside the initial forced envelope `{"tool":"`!
        let gp_lim_step = GenParams {
            n_predict: 3,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            json_schema: Some(Arc::clone(&schema)),
            json_ff: false,
            ..Default::default()
        };
        let gp_lim_ff = GenParams {
            json_ff: true,
            ..gp_lim_step.clone()
        };
        let mut ws = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let mut wf = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let rs = ws
            .generate(&tok, &prompt, &gp_lim_step, &mut |_| true)
            .unwrap();
        let rf = wf
            .generate(&tok, &prompt, &gp_lim_ff, &mut |_| true)
            .unwrap();
        assert_eq!(rf.n_decoded, 3);
        assert_eq!(rf.stop, crate::generate::StopType::Limit);
        assert_eq!(rf.tokens, rs.tokens);
        assert_eq!(rf.text, rs.text);
        assert_eq!(wf.engine.n_past(), ws.engine.n_past());

        // 2. Stop sequence inside a forced structural envelope (`"args"`) stops identically!
        let gp_stop_step = GenParams {
            n_predict: 64,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            stop: vec!["\"args\"".to_string()],
            json_schema: Some(Arc::clone(&schema)),
            json_ff: false,
            ..Default::default()
        };
        let gp_stop_ff = GenParams {
            json_ff: true,
            ..gp_stop_step.clone()
        };
        let mut ws2 = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let mut wf2 = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let rs2 = ws2
            .generate(&tok, &prompt, &gp_stop_step, &mut |_| true)
            .unwrap();
        let rf2 = wf2
            .generate(&tok, &prompt, &gp_stop_ff, &mut |_| true)
            .unwrap();
        assert_eq!(rf2.stop, crate::generate::StopType::Word);
        assert_eq!(rf2.stopping_word, "\"args\"");
        assert_eq!(rf2.tokens, rs2.tokens);
        assert_eq!(rf2.text, rs2.text);
        assert_eq!(wf2.engine.n_past(), ws2.engine.n_past());
    }

    #[test]
    fn json_ff_parse_response_format_and_env() {
        assert!(parse_json_ff_env(None));
        assert!(parse_json_ff_env(Some("1")));
        assert!(parse_json_ff_env(Some("on")));
        assert!(!parse_json_ff_env(Some("0")));
        assert!(!parse_json_ff_env(Some("off")));

        assert!(parse_response_format(&json!({"type": "text"}))
            .unwrap()
            .is_none());
        let parsed = parse_response_format(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "tool_call",
                "strict": true,
                "schema": nested_tool_call_schema()
            }
        }))
        .unwrap();
        assert!(parsed.is_some());
        assert!(parse_response_format(&json!({"type": "json_object"})).is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_ff_http_response_format_contract() {
        let tok = make_test_tokenizer();
        let n_vocab = tok.n_vocab();
        let worker = Worker::new(CausalMockEngine::new(n_vocab, 512), 64);
        let cfg = crate::service::Config {
            model_name: "test-model".into(),
            fast_alias: None,
            model_path: "test.gguf".into(),
            chat_opts: chat::ServerChatOptions::default(),
            fingerprint: "fp_test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(crate::service::State::new(cfg, tok, worker).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = st.clone();
        let srv = tokio::spawn(async move {
            let _ = crate::http::serve(st_srv, listener).await;
        });

        async fn post_json(addr: std::net::SocketAddr, path: &str, body: &Json) -> (u16, Json) {
            let path = path.to_string();
            let payload = serde_json::to_vec(body).unwrap();
            tokio::task::spawn_blocking(move || {
                use std::io::{Read, Write};
                let mut stream = std::net::TcpStream::connect(addr).unwrap();
                let req = format!(
                    "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    addr.port(),
                    payload.len()
                );
                stream.write_all(req.as_bytes()).unwrap();
                stream.write_all(&payload).unwrap();
                let mut raw = Vec::new();
                stream.read_to_end(&mut raw).unwrap();
                let text = String::from_utf8(raw).unwrap();
                let (head, body_str) = text.split_once("\r\n\r\n").unwrap();
                let status: u16 = head
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse()
                    .unwrap();
                let body_clean = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                    let mut out = String::new();
                    let mut rem = body_str;
                    while let Some((sz_hex, rest)) = rem.split_once("\r\n") {
                        let Ok(sz) = usize::from_str_radix(sz_hex.trim(), 16) else {
                            break;
                        };
                        if sz == 0 {
                            break;
                        }
                        out.push_str(&rest[..sz.min(rest.len())]);
                        rem = rest.get(sz + 2..).unwrap_or("");
                    }
                    out
                } else {
                    body_str.to_string()
                };
                (status, serde_json::from_str(&body_clean).unwrap())
            })
            .await
            .unwrap()
        }

        // 1) `response_format: { type: "json_schema" }` -> 200 OK, 100% valid schema JSON, ff > 0!
        let schema_val = nested_tool_call_schema();
        let schema = JsonSchema::from_value(&schema_val).unwrap();
        let (code, resp) = post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "Invoke tool"}],
                "temperature": 0.0,
                "max_tokens": 160,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "tool_call", "strict": true, "schema": schema_val }
                }
            }),
        )
        .await;
        assert_eq!(code, 200, "{resp}");
        let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
        schema
            .validate_json(content)
            .unwrap_or_else(|e| panic!("HTTP json_schema output invalid: {e}\n{content}"));
        assert!(
            resp["timings"]["json_ff_tokens"].as_u64().unwrap_or(0) > 0,
            "expected json_ff_tokens > 0 in timings: {resp}"
        );

        // 2) `response_format: { type: "json_object" }` STILL returns 400 (OpenAI contract preserved!)
        let (code_bad, resp_bad) = post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": { "type": "json_object" }
            }),
        )
        .await;
        assert_eq!(code_bad, 400, "{resp_bad}");
        assert!(resp_bad["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not supported"));

        // 3) `/completion` with token-ID array and mixed string/token-ID array + json_schema!
        let prompt_ids: Vec<u32> = st.tok.encode("Call tool:", true, true);
        let (code_arr, resp_arr) = post_json(
            addr,
            "/completion",
            &json!({
                "prompt": prompt_ids,
                "temperature": 0.0,
                "n_predict": 160,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "tool_call", "strict": true, "schema": schema_val }
                }
            }),
        )
        .await;
        assert_eq!(code_arr, 200, "{resp_arr}");
        let arr_content = resp_arr["content"].as_str().unwrap();
        schema
            .validate_json(arr_content)
            .unwrap_or_else(|e| panic!("token-array /completion invalid: {e}\n{arr_content}"));

        let mixed_prompt = json!(["Call tool", prompt_ids[0]]);
        let (code_mix, resp_mix) = post_json(
            addr,
            "/completion",
            &json!({
                "prompt": mixed_prompt,
                "temperature": 0.0,
                "n_predict": 160,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "tool_call", "strict": true, "schema": schema_val }
                }
            }),
        )
        .await;
        assert_eq!(code_mix, 200, "{resp_mix}");
        schema
            .validate_json(resp_mix["content"].as_str().unwrap())
            .expect("mixed-array /completion invalid");

        // Out-of-vocab token ID in `/completion` array -> 400!
        let (code_oov, resp_oov) = post_json(
            addr,
            "/completion",
            &json!({
                "prompt": [999_999],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "tool_call", "strict": true, "schema": schema_val }
                }
            }),
        )
        .await;
        assert_eq!(code_oov, 400, "{resp_oov}");

        srv.abort();
    }

    #[test]
    fn json_ff_ref_memoization_and_node_budget() {
        // 1) Acyclic 25-level binary-branching `$ref` DAG ("billion laughs": 2^25 = 33.5M paths):
        //    memoization compiles it cleanly into < 100 shared nodes instead of exhausting RAM!
        let mut defs = serde_json::Map::new();
        defs.insert("d0".into(), json!({ "type": "string", "maxLength": 4 }));
        for i in 1..=25 {
            let prev = format!("#/$defs/d{}", i - 1);
            defs.insert(
                format!("d{i}"),
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["a", "b"],
                    "properties": {
                        "a": { "$ref": prev },
                        "b": { "$ref": prev }
                    }
                }),
            );
        }
        let dag_schema = json!({
            "$defs": defs,
            "$ref": "#/$defs/d25"
        });
        let compiled = JsonSchema::from_value(&dag_schema)
            .expect("memoized acyclic $ref DAG must compile cleanly");
        assert!(
            compiled.nodes.len() < 64,
            "expected shared DAG nodes (< 64), got {}",
            compiled.nodes.len()
        );

        // 2) Cyclic `$ref` is rejected cleanly!
        let cyclic = json!({
            "$defs": {
                "a": { "$ref": "#/$defs/b" },
                "b": { "$ref": "#/$defs/a" }
            },
            "$ref": "#/$defs/a"
        });
        let err = JsonSchema::from_value(&cyclic).unwrap_err();
        assert!(err.contains("cyclic"), "unexpected cyclic error: {err}");

        // 3) Flat schema exceeding `MAX_COMPILED_NODES` (4096) is rejected cleanly (400 error)!
        let mut huge_props = serde_json::Map::new();
        for i in 0..(MAX_COMPILED_NODES + 64) {
            huge_props.insert(format!("k{i}"), json!({ "type": "integer" }));
        }
        let huge_schema = json!({
            "type": "object",
            "properties": huge_props
        });
        let err = JsonSchema::from_value(&huge_schema).unwrap_err();
        assert!(err.contains("budget"), "unexpected budget error: {err}");
    }

    #[test]
    fn json_ff_oneof_exclusive_matching() {
        // 1) Top-level `oneOf: [integer, number]`: integers match BOTH branches -> MUST reject!
        let one_of_num = JsonSchema::from_value(&json!({
            "oneOf": [{ "type": "integer" }, { "type": "number" }]
        }))
        .unwrap();
        assert!(one_of_num.validate_json("1").is_err());
        assert!(one_of_num.validate_json("42").is_err());
        assert!(one_of_num.validate_json("-0").is_err());
        assert!(one_of_num.validate_json("1.5").is_ok());
        assert!(one_of_num.validate_json("1e2").is_ok());

        // Contrast: `anyOf: [integer, number]` accepts BOTH integers and floats.
        let any_of_num = JsonSchema::from_value(&json!({
            "anyOf": [{ "type": "integer" }, { "type": "number" }]
        }))
        .unwrap();
        assert!(any_of_num.validate_json("1").is_ok());
        assert!(any_of_num.validate_json("1.5").is_ok());

        // 2) Nested `oneOf` inside an object rejects `{"x":1}` and accepts `{"x":1.5}`!
        let nested = Arc::new(
            JsonSchema::from_value(&json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["x"],
                "properties": {
                    "x": { "oneOf": [{ "type": "integer" }, { "type": "number" }] }
                }
            }))
            .unwrap(),
        );
        assert!(nested.validate_json(r#"{"x":1}"#).is_err());
        assert!(nested.validate_json(r#"{"x":1.5}"#).is_ok());

        // Constrained decoding on `nested` MUST produce a valid non-integer float!
        let tok = make_test_tokenizer();
        let prompt = tok.encode("Generate float x:", false, false);
        let gp = GenParams {
            n_predict: 64,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            json_schema: Some(Arc::clone(&nested)),
            json_ff: true,
            ..Default::default()
        };
        let mut w = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let r = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        nested
            .validate_json(&r.text)
            .unwrap_or_else(|e| panic!("oneOf constrained decode invalid: {e}\n{}", r.text));

        // 3) Overlapping string `oneOf: [{const: "a"}, {type: "string"}]` rejects `"a"`, accepts `"ab"`,
        //    and rejects closing `"` immediately after `"a` (dead-end prevention)!
        let one_of_str = JsonSchema::from_value(&json!({
            "oneOf": [{ "const": "a" }, { "type": "string" }]
        }))
        .unwrap();
        assert!(one_of_str.validate_json(r#""a""#).is_err());
        assert!(one_of_str.validate_json(r#""ab""#).is_ok());
        assert!(one_of_str.validate_json(r#""b""#).is_ok());
        let mut auto = one_of_str.start_automaton();
        assert!(auto.advance_bytes(b"\"a"));
        assert!(
            !auto.can_accept_bytes(b"\""),
            "closing quote after \"a must be rejected to prevent oneOf dead end"
        );
        assert!(auto.can_accept_bytes(b"b\""));
    }

    #[test]
    fn json_ff_surrogate_pair_unicode_scalar_counting() {
        let len1 = JsonSchema::from_value(&json!({
            "type": "string",
            "minLength": 1,
            "maxLength": 1
        }))
        .unwrap();
        // Valid escaped surrogate pair (`\uD83D\uDE80` = U+1F680 🚀) is 1 Unicode scalar value!
        assert!(len1.validate_json(r#""\uD83D\uDE80""#).is_ok());
        assert!(len1.validate_json(r#""\ud83d\ude80""#).is_ok());
        // Surrogate pair + ASCII char is 2 scalar values -> rejected by maxLength: 1!
        assert!(len1.validate_json(r#""\uD83D\uDE80a""#).is_err());
        // Lone high surrogate, lone low surrogate, and mismatched high+BMP MUST be rejected!
        assert!(len1.validate_json(r#""\uD83D""#).is_err());
        assert!(len1.validate_json(r#""\uDE80""#).is_err());
        assert!(len1.validate_json(r#""\uD83D\u0041""#).is_err());
        assert!(len1.validate_json(r#""\uD83Dx""#).is_err());

        let len2 = JsonSchema::from_value(&json!({
            "type": "string",
            "minLength": 2,
            "maxLength": 2
        }))
        .unwrap();
        // Single surrogate pair MUST fail minLength: 2 (it is 1 char, not 2)!
        assert!(len2.validate_json(r#""\uD83D\uDE80""#).is_err());
        assert!(len2.validate_json(r#""\uD83D\uDE80!""#).is_ok());
    }

    #[test]
    fn json_ff_constrained_logprobs_and_forced_singleton_probs() {
        let tok = make_test_tokenizer();
        let schema = Arc::new(
            JsonSchema::from_value(&json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["ok"],
                "properties": {
                    "ok": { "type": "boolean" }
                }
            }))
            .unwrap(),
        );
        let prompt = tok.encode("Return ok:", false, false);
        let gp_step = GenParams {
            n_predict: 32,
            n_probs: 5,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            json_schema: Some(Arc::clone(&schema)),
            json_ff: false,
            ..Default::default()
        };
        let gp_ff = GenParams {
            json_ff: true,
            ..gp_step.clone()
        };

        let mut ws = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let mut wf = Worker::new(CausalMockEngine::new(tok.n_vocab(), 256), 64);
        let rs = ws.generate(&tok, &prompt, &gp_step, &mut |_| true).unwrap();
        let rf = wf.generate(&tok, &prompt, &gp_ff, &mut |_| true).unwrap();

        assert_eq!(rf.tokens, rs.tokens);
        assert_eq!(rf.text, rs.text);
        assert_eq!(rf.probs.len(), rs.probs.len());
        assert_eq!(rf.probs.len(), rf.n_decoded);
        schema.validate_json(&rf.text).unwrap();

        // Re-walk the automaton alongside `rf.probs` to verify EVERY reported probability row
        // contains ONLY valid constrained tokens and exact singleton `p = 1.0` for forced tokens!
        let mut js = JsonConstrainedState::new(&schema, &tok, false).unwrap();
        for (i, (pf, ps)) in rf.probs.iter().zip(rs.probs.iter()).enumerate() {
            assert_eq!(pf.id, ps.id, "token id mismatch at prob row {i}");
            assert!(
                (pf.prob - ps.prob).abs() < 1e-6,
                "prob mismatch at row {i}: ff={} vs step={}",
                pf.prob,
                ps.prob
            );
            assert_eq!(pf.top.len(), ps.top.len(), "top len mismatch at row {i}");
            if let Some(ft) = js.peek_forced_token() {
                assert_eq!(pf.id, ft);
                assert_eq!(pf.prob, 1.0, "forced token must have prob=1.0");
                assert_eq!(pf.top.len(), 1);
                assert_eq!(pf.top[0].id, ft);
                assert_eq!(pf.top[0].prob, 1.0);
            } else {
                let valid = js.valid_token_ids();
                assert!(
                    !pf.top.is_empty(),
                    "free-form step {i} must report non-empty top probs"
                );
                for entry in &pf.top {
                    assert!(
                        valid.contains(&entry.id),
                        "invalid schema token {} ({:?}) leaked into top_probs at step {i}",
                        entry.id,
                        String::from_utf8_lossy(&entry.piece)
                    );
                }
                let top_sum: f32 = pf.top.iter().map(|e| e.prob).sum();
                assert!(
                    top_sum <= 1.001 && pf.prob > 0.0,
                    "unexpected constrained prob distribution at step {i}: prob={} sum={top_sum}",
                    pf.prob
                );
            }
            assert!(js.accept_token(&tok, pf.id));
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_ff_http_non_streaming_disconnect_cancels_worker() {
        use std::sync::atomic::{AtomicBool, Ordering};
        /// Mock engine that spins briefly during prefill until the server's cancel flag is raised.
        struct CancelCheckEngine {
            n_vocab: usize,
            cancel: Option<Arc<AtomicBool>>,
            saw_cancel: Arc<AtomicBool>,
            entered: Arc<AtomicBool>,
            logits: Vec<f32>,
            n_past: usize,
        }
        impl Engine for CancelCheckEngine {
            type Snapshot = usize;
            fn n_ctx(&self) -> usize {
                256
            }
            fn n_vocab(&self) -> usize {
                self.n_vocab
            }
            fn n_past(&self) -> usize {
                self.n_past
            }
            fn reset(&mut self) {
                self.n_past = 0;
            }
            fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
                self.cancel = flag;
            }
            fn prefill(&mut self, tokens: &[u32]) -> crate::engine::Result<&[f32]> {
                self.entered.store(true, Ordering::SeqCst);
                for _ in 0..400 {
                    if self
                        .cancel
                        .as_ref()
                        .is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        self.saw_cancel.store(true, Ordering::SeqCst);
                        return Err(EngineError(format!(
                            "{} disconnected",
                            crate::engine::CANCELLED_MARK
                        )));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                self.n_past += tokens.len();
                Ok(&self.logits)
            }
            fn snapshot(&mut self) -> crate::engine::Result<Self::Snapshot> {
                Ok(self.n_past)
            }
            fn restore(&mut self, snap: &Self::Snapshot) -> crate::engine::Result<()> {
                self.n_past = *snap;
                Ok(())
            }
        }

        let tok = make_test_tokenizer();
        let n_vocab = tok.n_vocab();
        let entered = Arc::new(AtomicBool::new(false));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let eng = CancelCheckEngine {
            n_vocab,
            cancel: None,
            saw_cancel: saw_cancel.clone(),
            entered: entered.clone(),
            logits: vec![0.0; n_vocab],
            n_past: 0,
        };
        let worker = Worker::new(eng, 64);
        let cfg = crate::service::Config {
            model_name: "cancel-test".into(),
            fast_alias: None,
            model_path: "cancel.gguf".into(),
            chat_opts: chat::ServerChatOptions::default(),
            fingerprint: "fp_cancel".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(crate::service::State::new(cfg, tok, worker).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = st.clone();
        let srv = tokio::spawn(async move {
            let _ = crate::http::serve(st_srv, listener).await;
        });

        let payload = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "disconnect me"}],
            "stream": false,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "s",
                    "schema": { "type": "object", "required": ["a"], "additionalProperties": false, "properties": { "a": { "type": "boolean" } } }
                }
            }
        }))
        .unwrap();

        let entered_bg = entered.clone();
        let client = tokio::task::spawn_blocking(move || {
            use std::io::Write;
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                addr.port(),
                payload.len()
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.write_all(&payload).unwrap();
            stream.flush().unwrap();
            // Wait until the worker actually enters prefill, then abruptly drop the socket!
            for _ in 0..200 {
                if entered_bg.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            drop(stream);
        });
        client.await.unwrap();

        // Poll up to 1.5s for hyper disconnect -> DropCancel -> worker cancellation!
        for _ in 0..150 {
            if saw_cancel.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            entered.load(Ordering::SeqCst),
            "worker never entered structured prefill"
        );
        assert!(
            saw_cancel.load(Ordering::SeqCst),
            "non-streaming client disconnect did not cancel structured-output worker!"
        );
        srv.abort();
    }

    #[test]
    fn json_ff_nested_union_ref_dag_runtime_budget() {
        let tok = make_test_tokenizer();

        // 1) Compact 16-level nested-union `$ref` DAG: only 17 IR nodes, but 2^16 = 65,536
        //    runtime union branches — MUST be rejected cleanly at schema compilation!
        let mut defs = serde_json::Map::new();
        defs.insert("u0".into(), json!({ "type": "string" }));
        for i in 1..=16 {
            let prev = format!("#/$defs/u{}", i - 1);
            defs.insert(
                format!("u{i}"),
                json!({ "anyOf": [{ "$ref": prev }, { "$ref": prev }] }),
            );
        }
        let bomb = json!({
            "$defs": defs,
            "$ref": "#/$defs/u16"
        });
        let err = JsonSchema::from_value(&bomb).unwrap_err();
        assert!(
            err.contains("budget"),
            "expected runtime union expansion budget error, got: {err}"
        );

        // 2) Even if a compact union IR bypassed static check, `JsonConstrainedState::new` itself
        //    MUST enforce `MAX_RUNTIME_AUTOMATON_STATES` cleanly without exhausting RAM!
        let mut nodes = vec![SchemaNode::String {
            min_len: 0,
            max_len: None,
        }];
        for i in 0..16 {
            nodes.push(SchemaNode::Union {
                kind: UnionKind::AnyOf,
                branches: vec![i, i],
            });
        }
        let raw_schema = JsonSchema {
            root: nodes.len() - 1,
            nodes,
        };
        let rt_err = match JsonConstrainedState::new(&raw_schema, &tok, false) {
            Ok(_) => panic!("expected runtime state budget rejection"),
            Err(e) => e,
        };
        assert!(
            rt_err.contains("budget"),
            "expected JsonConstrainedState::new budget error, got: {rt_err}"
        );
    }

    #[test]
    fn json_ff_fail_closed_zero_valid_tokens_duplicate_oneof() {
        let tok = make_test_tokenizer();
        let schema = Arc::new(
            JsonSchema::from_value(&json!({
                "oneOf": [
                    { "const": null },
                    { "const": null },
                    { "const": true }
                ]
            }))
            .unwrap(),
        );
        let n_id = tok.encode("n", false, false)[0];
        let true_id = tok.encode("true", false, false)[0];

        /// Mock engine that assigns a very high logit to a chosen preferred token ID.
        struct PreferTokenEngine {
            n_vocab: usize,
            prefer: u32,
            logits: Vec<f32>,
            n_past: usize,
        }
        impl PreferTokenEngine {
            fn new(n_vocab: usize, prefer: u32) -> Self {
                let mut logits = vec![0.0; n_vocab];
                logits[prefer as usize] = 100.0;
                Self {
                    n_vocab,
                    prefer,
                    logits,
                    n_past: 0,
                }
            }
        }
        impl Engine for PreferTokenEngine {
            type Snapshot = usize;
            fn n_ctx(&self) -> usize {
                256
            }
            fn n_vocab(&self) -> usize {
                self.n_vocab
            }
            fn n_past(&self) -> usize {
                self.n_past
            }
            fn reset(&mut self) {
                self.n_past = 0;
            }
            fn prefill(&mut self, tokens: &[u32]) -> crate::engine::Result<&[f32]> {
                self.n_past += tokens.len();
                let _ = self.prefer;
                Ok(&self.logits)
            }
            fn snapshot(&mut self) -> crate::engine::Result<Self::Snapshot> {
                Ok(self.n_past)
            }
            fn restore(&mut self, snap: &Self::Snapshot) -> crate::engine::Result<()> {
                self.n_past = *snap;
                Ok(())
            }
        }

        let prompt = tok.encode("Choose:", false, false);

        // 1) When the engine enters the duplicate-`null` shared prefix (`'n'`), zero valid
        //    completions remain -> MUST fail closed with an explicit error (NEVER emit invalid JSON)!
        for json_ff in [false, true] {
            let gp = GenParams {
                n_predict: 16,
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                json_schema: Some(Arc::clone(&schema)),
                json_ff,
                ..Default::default()
            };
            let mut w = Worker::new(PreferTokenEngine::new(tok.n_vocab(), n_id), 64);
            let res = w.generate(&tok, &prompt, &gp, &mut |_| true);
            match res {
                Err(crate::generate::GenError::Engine(e)) => {
                    assert!(
                        e.0.contains("no schema-valid continuation tokens remain"),
                        "unexpected fail-closed error (json_ff={json_ff}): {}",
                        e.0
                    );
                }
                other => panic!(
                    "expected fail-closed GenError on duplicate oneOf dead end (json_ff={json_ff}), got {other:?}"
                ),
            }
        }

        // Direct unit check on `mask_logits`: when 0 valid tokens exist, ALL logits become `-inf`!
        let mut js = JsonConstrainedState::new(&schema, &tok, false).unwrap();
        assert!(js.accept_token(&tok, n_id));
        let u_id = tok.encode("u", false, false)[0];
        let l_id = tok.encode("l", false, false)[0];
        assert!(js.accept_token(&tok, u_id));
        assert!(js.accept_token(&tok, l_id));
        let mut logits = vec![5.0f32; tok.n_vocab()];
        assert_eq!(js.mask_logits(&mut logits), 0);
        assert!(
            logits.iter().all(|&v| v == f32::NEG_INFINITY),
            "mask_logits must fill all logits with -inf when zero valid tokens remain"
        );

        // 2) When the engine prefers the unique valid branch (`true`), generation succeeds cleanly!
        let gp_ok = GenParams {
            n_predict: 16,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            json_schema: Some(Arc::clone(&schema)),
            json_ff: true,
            ..Default::default()
        };
        let mut w_ok = Worker::new(PreferTokenEngine::new(tok.n_vocab(), true_id), 64);
        let r_ok = w_ok.generate(&tok, &prompt, &gp_ok, &mut |_| true).unwrap();
        assert_eq!(r_ok.text, "true");
        schema.validate_json(&r_ok.text).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_ff_http_stream_stall_cancels_worker() {
        let tok = make_test_tokenizer();
        let n_vocab = tok.n_vocab();
        let worker = Worker::new(CausalMockEngine::new(n_vocab, 1024), 64);
        let cfg = crate::service::Config {
            model_name: "stall-test".into(),
            fast_alias: None,
            model_path: "stall.gguf".into(),
            chat_opts: chat::ServerChatOptions::default(),
            fingerprint: "fp_stall".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut st_raw = crate::service::State::new(cfg, tok, worker).unwrap();
        // Short stall timeout so the test completes quickly when the client stops reading!
        st_raw.stream_stall = std::time::Duration::from_millis(80);
        let st = Arc::new(st_raw);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = st.clone();
        let srv = tokio::spawn(async move {
            let _ = crate::http::serve(st_srv, listener).await;
        });

        // Request a long structured JSON stream (`minLength: 400`) and keep the TCP socket open
        // WITHOUT reading so the 256-slot SSE channel fills and hits `stream_stall`!
        let payload = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "stream long string"}],
            "stream": true,
            "temperature": 0.0,
            "max_tokens": 600,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "long_str",
                    "schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["text"],
                        "properties": {
                            "text": { "type": "string", "minLength": 450, "maxLength": 550 }
                        }
                    }
                }
            }
        }))
        .unwrap();

        // Keep `_held_stream` open without reading a single response byte!
        let _held_stream = tokio::task::spawn_blocking(move || {
            use std::io::Write;
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                addr.port(),
                payload.len()
            );
            stream.write_all(req.as_bytes()).unwrap();
            stream.write_all(&payload).unwrap();
            stream.flush().unwrap();
            stream
        })
        .await
        .unwrap();

        // Wait briefly for streaming to start and stall, then verify `st.lock_worker()` is NOT wedged!
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        let st_check = st.clone();
        let unlocked = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                let _guard = st_check.lock_worker();
            }),
        )
        .await;
        assert!(
            unlocked.is_ok(),
            "stalled structured-output streaming client wedged st.worker past stream_stall!"
        );
        drop(_held_stream);
        srv.abort();
    }

    #[test]
    fn json_ff_enum_const_and_ref_sibling_constraints() {
        // 1) `enum` with sibling `type`: invalid non-string candidate `7` MUST be filtered out!
        let s = JsonSchema::from_value(&json!({
            "type": "string",
            "enum": ["ok", 7]
        }))
        .unwrap();
        assert!(s.validate_json("\"ok\"").is_ok());
        assert!(
            s.validate_json("7").is_err(),
            "7 must be rejected when sibling type is string"
        );

        // 2) `enum` with sibling numeric bounds (`minimum`/`maximum`/`multipleOf`) + `type`:
        let s_num = JsonSchema::from_value(&json!({
            "type": "integer",
            "minimum": 10,
            "maximum": 20,
            "multipleOf": 5,
            "enum": [5, 10, 12, 15, 25, "15"]
        }))
        .unwrap();
        assert!(s_num.validate_json("10").is_ok());
        assert!(s_num.validate_json("15").is_ok());
        assert!(s_num.validate_json("5").is_err());
        assert!(s_num.validate_json("12").is_err());
        assert!(s_num.validate_json("25").is_err());
        assert!(s_num.validate_json("\"15\"").is_err());

        // 3) `enum` with sibling `minLength`/`maxLength`:
        let s_len = JsonSchema::from_value(&json!({
            "type": "string",
            "minLength": 3,
            "maxLength": 4,
            "enum": ["no", "yes", "okay", "toolong"]
        }))
        .unwrap();
        assert!(s_len.validate_json("\"yes\"").is_ok());
        assert!(s_len.validate_json("\"okay\"").is_ok());
        assert!(s_len.validate_json("\"no\"").is_err());
        assert!(s_len.validate_json("\"toolong\"").is_err());

        // 4) `const` violating sibling `type` or `enum` -> compile error (HTTP 400)!
        assert!(JsonSchema::from_value(&json!({
            "type": "string",
            "const": 7
        }))
        .is_err());
        assert!(JsonSchema::from_value(&json!({
            "const": "a",
            "enum": ["b", "c"]
        }))
        .is_err());

        // 5) `$ref` with metadata sibling succeeds, but `$ref` with constraint sibling rejects (HTTP 400)!
        let s_ref_ok = JsonSchema::from_value(&json!({
            "$defs": { "name": { "type": "string", "minLength": 1 } },
            "$ref": "#/$defs/name",
            "description": "documentation annotation is allowed"
        }))
        .unwrap();
        assert!(s_ref_ok.validate_json("\"alice\"").is_ok());
        assert!(JsonSchema::from_value(&json!({
            "$defs": { "name": { "type": "string" } },
            "$ref": "#/$defs/name",
            "maxLength": 3
        }))
        .is_err());

        // 6) `anyOf` / `oneOf` with constraint sibling rejects (HTTP 400), metadata sibling succeeds!
        assert!(JsonSchema::from_value(&json!({
            "anyOf": [{ "type": "string" }, { "type": "integer" }],
            "type": "string"
        }))
        .is_err());
        assert!(JsonSchema::from_value(&json!({
            "oneOf": [{ "type": "string" }, { "type": "boolean" }],
            "minLength": 2
        }))
        .is_err());
        let s_union_ok = JsonSchema::from_value(&json!({
            "anyOf": [{ "type": "string" }, { "type": "integer" }],
            "title": "metadata allowed"
        }))
        .unwrap();
        assert!(s_union_ok.validate_json("42").is_ok());
    }

    #[test]
    fn json_ff_number_mantissa_f64_overflow() {
        let s = JsonSchema::from_value(&json!({ "type": "number" })).unwrap();

        // Mantissa * 10^exp overflows f64 even though exp <= 300!
        assert!(
            s.validate_json("1000000000e300").is_err(),
            "1000000000e300 overflows f64 and must be rejected"
        );
        assert!(
            s.validate_json("-1000000000e300").is_err(),
            "-1000000000e300 overflows f64 and must be rejected"
        );
        assert!(
            s.validate_json("1.8e308").is_err(),
            "1.8e308 overflows f64 and must be rejected"
        );
        assert!(
            s.validate_json("-1.8e308").is_err(),
            "-1.8e308 overflows f64 and must be rejected"
        );

        // Strictly finite boundary values MUST still be accepted!
        assert!(s.validate_json("1.7976931348623157e308").is_ok());
        assert!(s.validate_json("-1.7976931348623157e308").is_ok());
        assert!(s.validate_json("1000000000e299").is_ok());
        assert!(s.validate_json("1e-308").is_ok());
        assert!(s.validate_json("0e308").is_ok());

        // Verify `allowed_first_bytes` actively masks `'0'` after `"1000000000e30"`:
        let mut auto = s.try_start_automaton().unwrap();
        for &b in b"1000000000e30" {
            assert!(auto.step_byte(b));
        }
        let bits = auto.allowed_first_bytes();
        let allow_zero = (bits[(b'0' as usize) / 64] >> ((b'0' as usize) % 64)) & 1 == 1;
        assert!(
            !allow_zero,
            "digit '0' after 1000000000e30 would form non-finite 1000000000e300 and must be masked!"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn json_ff_http_mode_stream_logprobs_and_sse_error() {
        /// Mock engine that records `set_fast_mode` calls and can optionally prefer a token ID
        /// (e.g. to force a duplicate-`oneOf` dead-end failure during streaming).
        struct ModeRecordingEngine {
            inner: CausalMockEngine,
            modes: Arc<std::sync::Mutex<Vec<&'static str>>>,
            force_prefer: Arc<std::sync::atomic::AtomicU32>,
            override_logits: Vec<f32>,
        }
        impl Engine for ModeRecordingEngine {
            type Snapshot = <CausalMockEngine as Engine>::Snapshot;
            fn n_ctx(&self) -> usize {
                self.inner.n_ctx()
            }
            fn n_vocab(&self) -> usize {
                self.inner.n_vocab()
            }
            fn n_past(&self) -> usize {
                self.inner.n_past()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn set_fast_mode(&mut self, mode: crate::engine::FastMode) {
                self.modes.lock().unwrap().push(mode.as_str());
            }
            fn prefill(&mut self, tokens: &[u32]) -> crate::engine::Result<&[f32]> {
                let pref = self.force_prefer.load(std::sync::atomic::Ordering::Relaxed);
                let _ = self.inner.prefill(tokens)?;
                if pref != u32::MAX {
                    self.override_logits.fill(0.0);
                    self.override_logits[pref as usize] = 100.0;
                    Ok(&self.override_logits)
                } else {
                    Ok(&self.inner.logits)
                }
            }
            fn snapshot(&mut self) -> crate::engine::Result<Self::Snapshot> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Self::Snapshot) -> crate::engine::Result<()> {
                self.inner.restore(snap)
            }
        }

        let tok = make_test_tokenizer();
        let n_vocab = tok.n_vocab();
        let n_id = tok.encode("n", false, false)[0];
        let modes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let force_prefer = Arc::new(std::sync::atomic::AtomicU32::new(u32::MAX));
        let eng = ModeRecordingEngine {
            inner: CausalMockEngine::new(n_vocab, 512),
            modes: modes.clone(),
            force_prefer: force_prefer.clone(),
            override_logits: vec![0.0; n_vocab],
        };
        let worker = Worker::new(eng, 64);
        let cfg = crate::service::Config {
            model_name: "demo".into(),
            fast_alias: Some("demo:fast".into()),
            model_path: "demo.gguf".into(),
            chat_opts: chat::ServerChatOptions::default(),
            fingerprint: "fp_p2".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(crate::service::State::new(cfg, tok, worker).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let st_srv = st.clone();
        let srv = tokio::spawn(async move {
            let _ = crate::http::serve(st_srv, listener).await;
        });

        let post_raw = move |path: &'static str, extra_hdr: &'static str, payload: Vec<u8>| async move {
            tokio::task::spawn_blocking(move || {
                use std::io::{Read, Write};
                let mut stream = std::net::TcpStream::connect(addr).unwrap();
                let req = format!(
                    "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    addr.port(),
                    payload.len()
                );
                stream.write_all(req.as_bytes()).unwrap();
                stream.write_all(&payload).unwrap();
                stream.flush().unwrap();
                let mut raw = Vec::new();
                stream.read_to_end(&mut raw).unwrap();
                let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                let head = String::from_utf8_lossy(&raw[..sep]).to_string();
                let code: u16 = head
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse()
                    .unwrap();
                let body_raw = &raw[sep + 4..];
                let decoded = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                    let mut out = Vec::new();
                    let mut i = 0;
                    while i < body_raw.len() {
                        let Some(eol) = body_raw[i..].windows(2).position(|w| w == b"\r\n") else {
                            break;
                        };
                        let sz = usize::from_str_radix(
                            std::str::from_utf8(&body_raw[i..i + eol]).unwrap().trim(),
                            16,
                        )
                        .unwrap();
                        i += eol + 2;
                        if sz == 0 {
                            break;
                        }
                        out.extend_from_slice(&body_raw[i..i + sz]);
                        i += sz + 2;
                    }
                    String::from_utf8_lossy(&out).to_string()
                } else {
                    String::from_utf8_lossy(body_raw).to_string()
                };
                (code, decoded)
            })
            .await
            .unwrap()
        };

        let simple_schema = json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["ok", "tag"],
            "properties": {
                "ok": { "const": true },
                "tag": { "type": "string", "minLength": 1, "maxLength": 4 }
            }
        });

        // 1) Precision mode resolution via `X-Oxe-Mode: turbo` and `:fast` model alias:
        modes.lock().unwrap().clear();
        let (code, body_turbo) = post_raw(
            "/v1/chat/completions",
            "X-Oxe-Mode: turbo\r\n",
            serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "max_tokens": 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "m", "schema": simple_schema }
                }
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(code, 200, "turbo body: {body_turbo}");
        assert!(
            modes.lock().unwrap().contains(&"turbo"),
            "X-Oxe-Mode: turbo must activate FastMode::Turbo, saw {:?}",
            *modes.lock().unwrap()
        );

        modes.lock().unwrap().clear();
        let (code, body_fast) = post_raw(
            "/v1/chat/completions",
            "",
            serde_json::to_vec(&json!({
                "model": "demo:fast",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "max_tokens": 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "m", "schema": simple_schema }
                }
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(code, 200, "fast body: {body_fast}");
        let fast_json: Json = serde_json::from_str(&body_fast).unwrap();
        assert_eq!(fast_json["model"], "demo:fast");
        assert!(
            modes.lock().unwrap().contains(&"fast"),
            "demo:fast alias must activate FastMode::NearLossless, saw {:?}",
            *modes.lock().unwrap()
        );

        // 2) Streaming `/v1/chat/completions` with `logprobs: true`:
        let (code, sse_logprobs) = post_raw(
            "/v1/chat/completions",
            "",
            serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "logprobs": true,
                "top_logprobs": 2,
                "temperature": 0.0,
                "max_tokens": 32,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "lp", "schema": simple_schema }
                }
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(code, 200, "stream logprobs body: {sse_logprobs}");
        let mut lp_rows = 0usize;
        for line in sse_logprobs.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let v: Json = serde_json::from_str(data).unwrap();
            if let Some(arr) = v
                .pointer("/choices/0/logprobs/content")
                .and_then(Json::as_array)
            {
                lp_rows += arr.len();
            }
        }
        assert!(
            lp_rows > 0,
            "structured chat stream with logprobs:true must emit choices[0].logprobs.content, got:\n{sse_logprobs}"
        );

        // 3) Streaming SSE error reporting on non-cancellation generation failure:
        force_prefer.store(n_id, std::sync::atomic::Ordering::Relaxed);
        let (code, sse_err) = post_raw(
            "/v1/chat/completions",
            "",
            serde_json::to_vec(&json!({
                "messages": [{"role": "user", "content": "fail"}],
                "stream": true,
                "temperature": 0.0,
                "max_tokens": 16,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "dup_oneof",
                        "schema": {
                            "oneOf": [
                                { "const": null },
                                { "const": null },
                                { "const": true }
                            ]
                        }
                    }
                }
            }))
            .unwrap(),
        )
        .await;
        assert_eq!(code, 200);
        let err_event = sse_err.lines().find_map(|line| {
            let data = line.strip_prefix("data: ")?;
            let v: Json = serde_json::from_str(data).ok()?;
            v.get("error").cloned()
        });
        assert!(
            err_event.is_some(),
            "structured stream failure must emit an SSE error event instead of closing silently, got:\n{sse_err}"
        );

        srv.abort();
    }

    #[test]
    #[ignore = "live MiniCPM5-15B-A2.5B benchmark on benchmark-host (run with MemorySwapMax=0)"]
    fn json_ff_live_minicpm5_bench() {
        let model_path = std::path::Path::new(
            "/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        );
        assert!(
            model_path.exists(),
            "model not found at {}",
            model_path.display()
        );
        let tok = Tokenizer::from_gguf(model_path).expect("load tokenizer");
        let _vocab = VocabIndex::for_tokenizer(&tok); // warm once before timing!
        let cpus: Vec<usize> = (0..8).collect();
        let eng = crate::oxe_engine::OxeEngine::open(model_path, &cpus, 4096)
            .expect("open MiniCPM5-15B-A2.5B");
        let mut worker = Worker::new(eng, 512);

        let cases: Vec<(&str, &str, Json)> = vec![
            (
                "read_file_tool_call",
                "<|im_start|>system\nYou are a coding assistant. Output ONLY valid JSON matching the schema.<|im_end|>\n<|im_start|>user\nRead lines 10 to 80 of crates/server/src/json_ff.rs in strict mode.<|im_end|>\n<|im_start|>assistant\n",
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["tool_name", "call_id", "arguments", "metadata"],
                    "properties": {
                        "tool_name": { "const": "read_file" },
                        "call_id": { "const": "call_read_001" },
                        "arguments": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["file_path", "start_line", "end_line", "include_line_numbers", "encoding"],
                            "properties": {
                                "file_path": { "type": "string", "maxLength": 32 },
                                "start_line": { "type": "integer" },
                                "end_line": { "type": "integer" },
                                "include_line_numbers": { "type": "boolean" },
                                "encoding": { "const": "utf-8" }
                            }
                        },
                        "metadata": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["schema_version", "priority", "dry_run", "audit_source"],
                            "properties": {
                                "schema_version": { "const": "2026-12-01" },
                                "priority": { "type": "string", "enum": ["low", "normal", "high"] },
                                "dry_run": { "type": "boolean" },
                                "audit_source": { "const": "codex-agent-runtime" }
                            }
                        }
                    }
                }),
            ),
            (
                "patch_file_tool_call",
                "<|im_start|>system\nYou are a coding assistant. Output ONLY valid JSON matching the schema.<|im_end|>\n<|im_start|>user\nPatch crates/qwen4exp/src/qsa_kv_pager.rs to set DEFAULT_TOKENS_PER_PAGE = 4 and enable coalescing.<|im_end|>\n<|im_start|>assistant\n",
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["tool_name", "workspace_root", "operation", "parameters", "verification"],
                    "properties": {
                        "tool_name": { "const": "edit_file" },
                        "workspace_root": { "const": "/workspace/oxe" },
                        "operation": { "type": "string", "enum": ["replace_block", "insert_after", "delete_range"] },
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["relative_path", "line_number", "summary", "preserve_formatting"],
                            "properties": {
                                "relative_path": { "type": "string", "maxLength": 40 },
                                "line_number": { "type": "integer" },
                                "summary": { "type": "string", "maxLength": 48 },
                                "preserve_formatting": { "type": "boolean" }
                            }
                        },
                        "verification": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["run_cargo_test", "target_crate", "require_zero_warnings"],
                            "properties": {
                                "run_cargo_test": { "type": "boolean" },
                                "target_crate": { "const": "qwen4exp" },
                                "require_zero_warnings": { "const": true }
                            }
                        }
                    }
                }),
            ),
            (
                "strict_status_report",
                "<|im_start|>system\nOutput ONLY valid JSON matching the schema.<|im_end|>\n<|im_start|>user\nReport benchmark status for qsa_kv_pager on benchmark-host with 4x traffic reduction.<|im_end|>\n<|im_start|>assistant\n",
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["report_type", "host_name", "subsystem", "metrics", "checks"],
                    "properties": {
                        "report_type": { "const": "wave2_verification_summary" },
                        "host_name": { "const": "benchmark-host" },
                        "subsystem": { "const": "qsa_kv_pager_4k_sectors" },
                        "metrics": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["sector_bytes", "reduction_factor", "bit_exact_memcmp_zero", "short_note"],
                            "properties": {
                                "sector_bytes": { "const": 4096 },
                                "reduction_factor": { "type": "number" },
                                "bit_exact_memcmp_zero": { "type": "boolean" },
                                "short_note": { "type": "string", "maxLength": 24 }
                            }
                        },
                        "checks": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["fmt_passed", "clippy_passed", "env_documented_passed"],
                            "properties": {
                                "fmt_passed": { "type": "boolean" },
                                "clippy_passed": { "type": "boolean" },
                                "env_documented_passed": { "type": "boolean" }
                            }
                        }
                    }
                }),
            ),
        ];

        eprintln!("\n=== LIVE MiniCPM5-15B-A2.5B JSON Schema Fast-Forward Benchmark ===");
        for (name, prompt_str, schema_val) in cases {
            let schema = Arc::new(JsonSchema::from_value(&schema_val).unwrap());
            let prompt = tok.encode(prompt_str, false, true);

            // Warmup once to warm caches/prompt prefix
            let gp_step = GenParams {
                n_predict: 160,
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..Default::default()
                },
                cache_prompt: true,
                json_schema: Some(Arc::clone(&schema)),
                json_ff: false,
                ..Default::default()
            };
            let gp_ff = GenParams {
                json_ff: true,
                ..gp_step.clone()
            };

            let _ = worker
                .generate(&tok, &prompt, &gp_ff, &mut |_| true)
                .unwrap();

            // Measure Normal Constrained JSON (step-by-step masked, json_ff = false)
            let r_step = worker
                .generate(&tok, &prompt, &gp_step, &mut |_| true)
                .unwrap();
            schema
                .validate_json(&r_step.text)
                .unwrap_or_else(|e| panic!("[{name}] step output invalid: {e}\n{}", r_step.text));

            // Measure Deterministic JSON Fast-Forward (json_ff = true)
            let r_ff = worker
                .generate(&tok, &prompt, &gp_ff, &mut |_| true)
                .unwrap();
            schema
                .validate_json(&r_ff.text)
                .unwrap_or_else(|e| panic!("[{name}] ff output invalid: {e}\n{}", r_ff.text));

            let step_tps = r_step.n_decoded as f64 / (r_step.timings.predicted_ms * 1e-3);
            let ff_tps = r_ff.n_decoded as f64 / (r_ff.timings.predicted_ms * 1e-3);
            let speedup = ff_tps / step_tps.max(1e-9);
            let f_frac = r_ff.timings.json_ff_tokens as f64 / r_ff.n_decoded.max(1) as f64;
            eprintln!(
                "SCHEMA={name:<22} | tokens={:<3} ff_tokens={:<3} (f={:.1}%, jumps={}) | \
                 normal={:.1} tok/s ({:.1} ms) -> ff={:.1} tok/s ({:.1} ms) | speedup={:.2}x | exact_text={} | json={}",
                r_ff.n_decoded,
                r_ff.timings.json_ff_tokens,
                f_frac * 100.0,
                r_ff.timings.json_ff_jumps,
                step_tps,
                r_step.timings.predicted_ms,
                ff_tps,
                r_ff.timings.predicted_ms,
                speedup,
                r_ff.text == r_step.text,
                r_ff.text,
            );
            assert!(
                speedup > 1.5,
                "expected clear speedup for {name}, got {speedup:.2}x"
            );
        }
    }

    #[test]
    fn enum_compilation_bounds_large_and_multibyte_and_numeric_keywords() {
        // P1 Security: huge enum must be rejected immediately without quadratic dedup.
        let huge: Vec<Json> = (0..5_000).map(Json::from).collect();
        let err = JsonSchema::from_value(&serde_json::json!({ "enum": huge })).unwrap_err();
        assert!(
            err.contains("exceeding limit"),
            "expected enum candidate limit error, got: {err}"
        );

        // P2: multibyte UTF-8 at byte offset + 16 in validate_json diagnostic must never panic.
        let int_schema = JsonSchema::from_value(&serde_json::json!({ "type": "integer" })).unwrap();
        let bad = "\"aaaaaaaaaaaaaaé\"";
        let err = int_schema.validate_json(bad).unwrap_err();
        assert!(err.contains("rejection"), "unexpected error: {err}");

        let enum_multibyte = JsonSchema::from_value(&serde_json::json!({
            "type": "integer",
            "enum": [bad, 42]
        }))
        .unwrap();
        assert!(enum_multibyte.validate_json("42").is_ok());

        // P2: unsupported numeric constraints on ordinary integer/number schemas fail closed.
        for kw in [
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "multipleOf",
        ] {
            let schema = serde_json::json!({ "type": "integer", kw: 2 });
            let err = JsonSchema::from_value(&schema).unwrap_err();
            assert!(
                err.contains(kw),
                "expected error mentioning {kw}, got: {err}"
            );
        }
        // P1 Security: huge required array must be rejected immediately without O(N^2) dedup.
        let huge_req: Vec<Json> = (0..5_000).map(|i| Json::from(format!("k{i}"))).collect();
        let err = JsonSchema::from_value(&serde_json::json!({
            "type": "object",
            "required": huge_req
        }))
        .unwrap_err();
        assert!(
            err.contains("budget"),
            "expected required budget error, got: {err}"
        );

        // P2: unsupported structural/string constraints fail closed on ordinary typed schemas.
        for (schema, kw) in [
            (
                serde_json::json!({ "type": "string", "pattern": "^ok$" }),
                "pattern",
            ),
            (
                serde_json::json!({ "type": "array", "uniqueItems": true }),
                "uniqueItems",
            ),
            (
                serde_json::json!({ "type": "object", "minProperties": 1 }),
                "minProperties",
            ),
            (serde_json::json!({ "not": { "type": "null" } }), "not"),
        ] {
            let err = JsonSchema::from_value(&schema).unwrap_err();
            assert!(
                err.contains(kw),
                "expected error mentioning {kw}, got: {err}"
            );
        }

        // P1 Security: huge type-array must be rejected immediately without cloning schema.
        let huge_types: Vec<Json> = (0..128).map(|_| Json::from("string")).collect();
        let err = JsonSchema::from_value(&serde_json::json!({
            "type": huge_types,
            "description": "payload"
        }))
        .unwrap_err();
        assert!(
            err.contains("exceeding limit"),
            "expected type-array limit error, got: {err}"
        );

        // P2: array with maxItems: 0 accepts only `[]` and rejects `[1]` (and masks non-`]` bytes).
        let empty_arr = JsonSchema::from_value(&serde_json::json!({
            "type": "array",
            "items": { "type": "integer" },
            "maxItems": 0
        }))
        .unwrap();
        assert!(empty_arr.validate_json("[]").is_ok());
        assert!(empty_arr.validate_json("[1]").is_err());
        let mut auto = empty_arr.start_automaton();
        assert!(auto.step_byte(b'['));
        let mask = auto.allowed_first_bytes_normalized();
        assert!((mask[(b']' >> 6) as usize] & (1u64 << (b']' & 63))) != 0);
        assert!((mask[(b'1' >> 6) as usize] & (1u64 << (b'1' & 63))) == 0);

        // P1 Security: huge property key across schema IR must hit owned-bytes budget cleanly.
        let giant_key = "x".repeat(300_000);
        let mut big_props = serde_json::Map::new();
        big_props.insert(giant_key, serde_json::json!({ "type": "integer" }));
        let err = JsonSchema::from_value(&serde_json::json!({
            "anyOf": [
                { "type": "object", "properties": big_props },
                { "type": "string", "enum": ["a"] }
            ]
        }))
        .unwrap_err();
        assert!(
            err.contains("budget"),
            "expected owned-bytes budget error: {err}"
        );

        // P2: untyped schemas with type-specific constraints must fail closed.
        for kw in ["minLength", "maxLength", "required", "minItems", "minimum"] {
            let val = if kw == "required" {
                serde_json::json!(["a"])
            } else {
                serde_json::json!(2)
            };
            let mut m = serde_json::Map::new();
            m.insert(kw.into(), val);
            let err = JsonSchema::from_value(&Json::Object(m)).unwrap_err();
            assert!(
                err.contains(kw),
                "expected untyped constraint error for {kw}, got: {err}"
            );
        }

        // Still allowed when combined with enum/const!
        let bounded_enum = JsonSchema::from_value(&serde_json::json!({
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "enum": [0, 2, 5, 99]
        }))
        .unwrap();
        assert!(bounded_enum.validate_json("2").is_ok());
        assert!(bounded_enum.validate_json("0").is_err());
        assert!(bounded_enum.validate_json("99").is_err());
    }
}
