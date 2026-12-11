//! The `decide` slot: fast decision models ("System One" classifiers) such as
//! TypeSafe's Jev (hosted) or Laya (open weights, self-hostable). They answer
//! typed questions about a state with calibrated probabilities, in tens to
//! hundreds of milliseconds, far cheaper than an LLM call. The harness uses them
//! to block risky actions (gate), flag prompt injection, and decide whether a
//! phone event deserves to wake the companion (triggers).
//!
//! Wire protocol: `POST {base}/v1/systemone` with
//! `{"model", "state", "questions": {name: {"type": "noul"|"choice"|"score", "instructions", "criteria"}}}`
//! → `{"model", "answers": {name: {...}}, "usage"}`. Jev and Laya's `laya-serve`
//! speak the same protocol, so one client covers both.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::plugin::{Plugin, SetupCx, slots};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NoulCriteria {
    #[serde(rename = "true")]
    pub yes: String,
    #[serde(rename = "false")]
    pub no: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    /// Yes/no statement; the answer is P(yes).
    Noul {
        instructions: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
    /// Pick one option (name → description), up to 255.
    Choice { instructions: String, criteria: BTreeMap<String, String> },
    /// Ordered levels, index 0 = lowest. The answer is the expected level.
    Score { instructions: String, criteria: Vec<String> },
}

impl Question {
    pub fn yes_no(instructions: impl Into<String>) -> Self {
        Question::Noul { instructions: instructions.into(), criteria: None }
    }
    pub fn choice<K: Into<String>, V: Into<String>>(instructions: impl Into<String>, options: impl IntoIterator<Item = (K, V)>) -> Self {
        Question::Choice {
            instructions: instructions.into(),
            criteria: options.into_iter().map(|(k, v)| (k.into(), v.into())).collect(),
        }
    }
    pub fn score(instructions: impl Into<String>, levels: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Question::Score { instructions: instructions.into(), criteria: levels.into_iter().map(Into::into).collect() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecisionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Text or JSON the questions are about.
    pub state: Value,
    pub questions: BTreeMap<String, Question>,
}

impl DecisionRequest {
    pub fn new(state: impl Into<Value>) -> Self {
        Self { model: None, state: state.into(), questions: BTreeMap::new() }
    }
    pub fn ask(mut self, name: impl Into<String>, q: Question) -> Self {
        self.questions.insert(name.into(), q);
        self
    }
}

/// One answer. Unknown extra fields (Laya's `routing`, `x_jev_confidence`...) are ignored.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    Box {
        #[serde(rename = "box")]
        bbox: Value,
        #[serde(default)]
        confidence: Option<f64>,
    },
}

impl Answer {
    /// P(yes) for a noul answer.
    pub fn yes(&self) -> Option<f64> {
        match self {
            Answer::Noul { noul } => Some(*noul),
            _ => None,
        }
    }
    pub fn choice(&self) -> Option<(&str, f64)> {
        match self {
            Answer::Choice { choice, probabilities, confidence } => {
                Some((choice.as_str(), probabilities.get(choice).copied().or(*confidence).unwrap_or(0.0)))
            }
            _ => None,
        }
    }
    pub fn score(&self) -> Option<f64> {
        match self {
            Answer::Score { score, .. } => Some(*score),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DecisionResponse {
    #[serde(default)]
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    #[serde(default)]
    pub usage: Option<Value>,
}

impl DecisionResponse {
    pub fn yes(&self, name: &str) -> Option<f64> {
        self.answers.get(name).and_then(Answer::yes)
    }
}

#[async_trait]
pub trait Decider: Send + Sync {
    fn name(&self) -> &str;
    async fn decide(&self, req: DecisionRequest) -> anyhow::Result<DecisionResponse>;
}

/// HTTP client for any System One endpoint (Jev, laya-serve, compatible servers).
#[derive(Debug, Clone)]
pub struct SystemOneClient {
    pub name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub timeout: Duration,
    client: reqwest::Client,
}

impl SystemOneClient {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: None,
            model: None,
            timeout: Duration::from_secs(5),
            client: reqwest::Client::new(),
        }
    }

    /// TypeSafe Jev (hosted, English-first).
    pub fn jev(api_key: impl Into<String>) -> Self {
        let mut c = Self::new("jev", "https://api.typesafe.ai");
        c.api_key = Some(api_key.into());
        c.model = Some("jev-latest".into());
        c
    }

    /// A `laya-serve` instance; `multilingual` handles French and 100+ languages.
    pub fn laya(base_url: impl Into<String>) -> Self {
        let mut c = Self::new("laya", base_url);
        c.model = Some("multilingual".into());
        c
    }

    pub fn with_api_key(mut self, k: impl Into<String>) -> Self {
        self.api_key = Some(k.into());
        self
    }
    pub fn with_model(mut self, m: impl Into<String>) -> Self {
        self.model = Some(m.into());
        self
    }
}

#[async_trait]
impl Decider for SystemOneClient {
    fn name(&self) -> &str {
        &self.name
    }

    async fn decide(&self, mut req: DecisionRequest) -> anyhow::Result<DecisionResponse> {
        if req.model.is_none() {
            req.model = self.model.clone();
        }
        let mut http = self.client.post(format!("{}/v1/systemone", self.base_url)).timeout(self.timeout).json(&req);
        if let Some(k) = &self.api_key {
            http = http.bearer_auth(k);
        }
        let resp = http.send().await.with_context(|| format!("calling decision model at {}", self.base_url))?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            bail!("decision model returned {status}: {}", body.chars().take(400).collect::<String>());
        }
        serde_json::from_str(&body).with_context(|| format!("unexpected decision response: {}", body.chars().take(400).collect::<String>()))
    }
}

type DecideFn = Box<dyn Fn(&DecisionRequest) -> DecisionResponse + Send + Sync>;

/// Deterministic decider for tests and offline development.
pub struct ScriptedDecider {
    f: DecideFn,
    pub requests: Mutex<Vec<DecisionRequest>>,
}

impl ScriptedDecider {
    pub fn new(f: impl Fn(&DecisionRequest) -> DecisionResponse + Send + Sync + 'static) -> Self {
        Self { f: Box::new(f), requests: Mutex::new(vec![]) }
    }

    /// Answer every noul question with `p(question_name, request)`.
    pub fn noul(p: impl Fn(&str, &DecisionRequest) -> f64 + Send + Sync + 'static) -> Self {
        Self::new(move |req| DecisionResponse {
            model: "scripted".into(),
            answers: req.questions.keys().map(|k| (k.clone(), Answer::Noul { noul: p(k, req) })).collect(),
            usage: None,
        })
    }
}

#[async_trait]
impl Decider for ScriptedDecider {
    fn name(&self) -> &str {
        "scripted"
    }
    async fn decide(&self, req: DecisionRequest) -> anyhow::Result<DecisionResponse> {
        let r = (self.f)(&req);
        self.requests.lock().unwrap().push(req);
        Ok(r)
    }
}

/// Fills the `decide` slot.
pub struct DecidePlugin {
    decider: Arc<dyn Decider>,
}

impl DecidePlugin {
    pub fn new(d: impl Decider + 'static) -> Self {
        Self { decider: Arc::new(d) }
    }
}

#[async_trait]
impl Plugin for DecidePlugin {
    fn name(&self) -> &'static str {
        "decide"
    }
    fn provides(&self) -> &[&'static str] {
        &[slots::DECIDE]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.services.provide::<Arc<dyn Decider>>(slots::DECIDE, self.decider.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_matches_the_system_one_wire_format() {
        let req = DecisionRequest::new("I was charged twice")
            .ask("queue", Question::choice("Which team?", [("billing", "billing and refunds"), ("tech", "app issues")]))
            .ask("urgency", Question::score("How urgent?", ["calm", "firm", "angry"]))
            .ask("refund", Question::yes_no("The user wants a refund"));
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(
            v,
            json!({
                "state": "I was charged twice",
                "questions": {
                    "queue": {"type": "choice", "instructions": "Which team?",
                              "criteria": {"billing": "billing and refunds", "tech": "app issues"}},
                    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["calm", "firm", "angry"]},
                    "refund": {"type": "noul", "instructions": "The user wants a refund"}
                }
            })
        );
    }

    #[test]
    fn parses_laya_responses_with_extra_fields() {
        let body = json!({
            "model": "laya-rl-agent",
            "answers": {
                "queue": {"type": "choice", "choice": "billing",
                          "probabilities": {"billing": 0.9519, "tech": 0.0327, "other": 0.0154},
                          "confidence": 0.797, "answer_confidence": 0.9519,
                          "action": {"act_probability": 1.0}, "x_jev_confidence": 0.9278},
                "urgency": {"type": "score", "score": 1.6994,
                            "legend": {"0": "calm", "1": "firm", "2": "angry", "3": "furious"},
                            "probabilities": {"0": 0.0249, "1": 0.4136, "2": 0.3985, "3": 0.1629},
                            "confidence": 0.1925},
                "refund": {"type": "noul", "noul": 0.88, "confidence": 0.7}
            },
            "usage": {"input_tokens": 83, "output_tokens": 0},
            "routing": {"model": "english"}
        });
        let r: DecisionResponse = serde_json::from_value(body).unwrap();
        assert_eq!(r.answers["queue"].choice(), Some(("billing", 0.9519)));
        assert!((r.answers["urgency"].score().unwrap() - 1.6994).abs() < 1e-9);
        assert_eq!(r.yes("refund"), Some(0.88));
    }
}
