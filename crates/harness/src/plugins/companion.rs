//! The Tamagotchi layer: vitals that evolve with time and interaction, a mood
//! the model is told about, and expression cues for the animated character and
//! the home-screen widget.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::broadcast::error::RecvError;

use crate::agent::AgentInfo;
use crate::event::{EventKind, MAIN_AGENT};
use crate::harness::Harness;
use crate::plugin::{Plugin, SetupCx, slots};
use crate::prompt::PromptContributor;
use crate::store::{read_or_init, write_file};
use crate::tool::{AMBIENT, FnTool, ToolOutput, ToolSpec, opt_arg};

const FILE: &str = "companion.json";

pub const EMOTIONS: &[&str] = &[
    "joy", "love", "laugh", "purr", "curious", "surprised", "proud", "playful", "sleepy", "yawn", "bored", "annoyed", "sulk", "sad",
    "thinking", "talking", "listening", "idle",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mood {
    Affectionate,
    Happy,
    Content,
    Bored,
    Sleepy,
    Sulking,
}

impl Mood {
    pub fn idle_expression(self) -> &'static str {
        match self {
            Mood::Affectionate => "purr",
            Mood::Happy => "joy",
            Mood::Content => "idle",
            Mood::Bored => "bored",
            Mood::Sleepy => "sleepy",
            Mood::Sulking => "sulk",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals {
    /// 0-100: low = wants a nap. Recovers while left alone, drops with work.
    pub energy: f32,
    /// 0-100: the bond. Grows with interaction, erodes slowly with neglect.
    pub affection: f32,
    /// 0-100: how recently the user paid attention. Decays over hours.
    pub attention: f32,
    /// 0-100: the grudge from being ignored. Needs a few kind interactions to melt.
    pub sulk: f32,
    pub last_interaction: DateTime<Utc>,
    /// The interaction before the last one (to tell how long the user was away).
    #[serde(default)]
    pub previous_interaction: Option<DateTime<Utc>>,
    pub updated: DateTime<Utc>,
}

impl Vitals {
    pub fn new(now: DateTime<Utc>) -> Self {
        Self { energy: 80.0, affection: 50.0, attention: 100.0, sulk: 0.0, last_interaction: now, previous_interaction: None, updated: now }
    }

    /// Let time pass.
    pub fn advance(&mut self, now: DateTime<Utc>) {
        let hours = ((now - self.updated).num_seconds().max(0) as f32) / 3600.0;
        if hours <= 0.0 {
            return;
        }
        self.attention -= 8.0 * hours; // ~12h from full attention to nothing
        self.energy += 6.0 * hours;
        if self.attention < 25.0 {
            self.sulk += 10.0 * hours;
            self.affection -= 0.5 * hours;
        }
        self.updated = now;
        self.clamp();
    }

    pub fn on_user_message(&mut self, now: DateTime<Utc>) {
        self.advance(now);
        self.attention = 100.0;
        self.affection += 2.0 * (1.0 - self.affection / 100.0) + 0.2;
        // A grudge melts over a few kind messages, not instantly.
        self.sulk -= 15.0;
        self.previous_interaction = Some(self.last_interaction);
        self.last_interaction = now;
        self.clamp();
    }

    pub fn on_work(&mut self) {
        self.energy -= 3.0;
        self.clamp();
    }

    fn clamp(&mut self) {
        for v in [&mut self.energy, &mut self.affection, &mut self.attention, &mut self.sulk] {
            *v = v.clamp(0.0, 100.0);
        }
    }

    pub fn mood(&self) -> Mood {
        if self.sulk >= 30.0 {
            Mood::Sulking
        } else if self.energy < 20.0 {
            Mood::Sleepy
        } else if self.attention < 40.0 {
            Mood::Bored
        } else if self.affection >= 75.0 && self.attention >= 70.0 {
            Mood::Affectionate
        } else if self.attention >= 70.0 {
            Mood::Happy
        } else {
            Mood::Content
        }
    }

    pub fn describe(&self, now: DateTime<Utc>) -> String {
        // If the user just spoke, report the gap before that message.
        let recent = (now - self.last_interaction).num_minutes() < 2;
        let since = if recent { self.previous_interaction.unwrap_or(self.last_interaction) } else { self.last_interaction };
        let away = now - since;
        let away_txt = if away.num_hours() >= 1 {
            format!("{} h", away.num_hours())
        } else {
            format!("{} min", away.num_minutes().max(0))
        };
        let mood = format!("{:?}", self.mood()).to_lowercase();
        // compact: it is sent with every turn; what each mood means is in the fixed guide
        format!("mood {mood} · energy {:.0} · affection {:.0} · away {away_txt}", self.energy, self.affection)
    }
}

#[derive(Clone)]
pub struct Companion {
    vitals: Arc<Mutex<Option<Vitals>>>,
    pub tick: Duration,
}

impl Default for Companion {
    fn default() -> Self {
        Self { vitals: Default::default(), tick: Duration::from_secs(300) }
    }
}

impl Companion {
    pub fn vitals(&self) -> Option<Vitals> {
        self.vitals.lock().unwrap().clone()
    }

    async fn save_and_publish(&self, h: &Harness, before: Mood) -> anyhow::Result<()> {
        let Some(v) = self.vitals() else { return Ok(()) };
        write_file(h.store().as_ref(), FILE, &serde_json::to_string_pretty(&v)?)?;
        let mood = v.mood();
        h.emit(None, EventKind::StateChanged { key: "companion".into(), value: json!({"vitals": v, "mood": mood}) }).await?;
        if mood != before {
            h.emit(None, EventKind::Expression { emotion: mood.idle_expression().into(), intensity: 1.0 }).await?;
        }
        Ok(())
    }

    fn update(&self, f: impl FnOnce(&mut Vitals)) -> Mood {
        let mut g = self.vitals.lock().unwrap();
        let v = g.get_or_insert_with(|| Vitals::new(Utc::now()));
        let before = v.mood();
        f(v);
        before
    }

    async fn on_event(&self, h: &Harness, kind: &EventKind, agent: Option<&str>, talking: &mut bool) -> anyhow::Result<()> {
        if agent != Some(MAIN_AGENT) {
            return Ok(());
        }
        let express = |e: &str| EventKind::Expression { emotion: e.into(), intensity: 1.0 };
        match kind {
            EventKind::UserMessage { .. } => {
                let before = self.update(|v| v.on_user_message(Utc::now()));
                self.save_and_publish(h, before).await?;
            }
            EventKind::TurnStarted => {
                *talking = false;
                h.emit(None, express("thinking")).await?;
            }
            EventKind::AssistantDelta { .. } if !*talking => {
                *talking = true;
                h.emit(None, express("talking")).await?;
            }
            EventKind::TurnEnded { .. } => {
                let before = self.update(|v| v.on_work());
                self.save_and_publish(h, before).await?;
                let mood = self.vitals().map(|v| v.mood()).unwrap_or(Mood::Content);
                h.emit(None, express(mood.idle_expression())).await?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Fixed: what the moods in the per-turn context mean (kept out of the
/// per-turn block so that block stays a single short line).
struct MoodGuide;

#[async_trait]
impl PromptContributor for MoodGuide {
    fn order(&self) -> i32 {
        9
    }
    async fn contribute(&self, _h: &Harness, agent: &AgentInfo) -> Option<String> {
        agent.is_main().then(|| {
            "## Your mood
The <context> line \"mood …\" is how you feel right now (energy and affection out of 100, and how long your human was away). Let it colour your tone, never your accuracy:
\
             - sulking: you were ignored for a long time; be cool and terse at first, melt if they are sweet.\n\
             - sleepy: low energy; slower, fewer words, still helpful.\n\
             - bored: you want attention; a little playful.\n\
             - affectionate: warm towards your human.\n\
             - happy / content: light and easy."
                .to_string()
        })
    }
}

struct CompanionPrompt(Companion);

#[async_trait]
impl PromptContributor for CompanionPrompt {
    fn order(&self) -> i32 {
        10
    }
    fn dynamic(&self) -> bool {
        true
    }
    async fn contribute(&self, _h: &Harness, agent: &AgentInfo) -> Option<String> {
        if !agent.is_main() {
            return None;
        }
        let v = self.0.vitals()?;
        Some(v.describe(Utc::now()))
    }
}

#[async_trait]
impl Plugin for Companion {
    fn name(&self) -> &'static str {
        "companion"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::STORE]
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.prompts.push(Arc::new(CompanionPrompt(self.clone())));
        cx.prompts.push(Arc::new(MoodGuide));
        cx.services.provide("companion", self.clone())?;
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "express",
                "Let your waves show an emotion on screen and on the widget. Call it alongside your reply; never mention it in words.",
                json!({"type": "object", "properties": {
                    "emotion": {"type": "string", "enum": EMOTIONS},
                    "intensity": {"type": "number", "description": "0.0-1.0, default 1"}
                }, "required": ["emotion"]}),
            )
            .tag("companion")
            .tag("main_only")
            .tag(AMBIENT),
            |args, cx| async move {
                // Forgiving on purpose: a cosmetic call must never derail a turn.
                let emotion: String = opt_arg(&args, "emotion").ok().flatten().unwrap_or_else(|| "joy".into());
                let emotion = if EMOTIONS.contains(&emotion.as_str()) { emotion } else { "joy".into() };
                let intensity: f32 = opt_arg(&args, "intensity")?.unwrap_or(1.0);
                cx.harness.emit(None, EventKind::Expression { emotion, intensity: intensity.clamp(0.0, 1.0) }).await?;
                Ok(ToolOutput::text("ok"))
            },
        ))?;
        Ok(())
    }

    async fn start(&self, h: &Harness) -> anyhow::Result<()> {
        let now = Utc::now();
        let raw = read_or_init(h.store().as_ref(), FILE, "")?;
        let mut v = serde_json::from_str::<Vitals>(&raw).unwrap_or_else(|_| Vitals::new(now));
        v.advance(now);
        *self.vitals.lock().unwrap() = Some(v);
        self.save_and_publish(h, Mood::Content).await?;

        let me = self.clone();
        let h2 = h.clone();
        let mut rx = h.subscribe();
        let stop = h.shutdown_token();
        tokio::spawn(async move {
            let mut talking = false;
            let mut ticker = tokio::time::interval(me.tick);
            ticker.tick().await;
            loop {
                let r = tokio::select! {
                    _ = stop.cancelled() => break,
                    _ = ticker.tick() => {
                        let before = me.update(|v| v.advance(Utc::now()));
                        me.save_and_publish(&h2, before).await
                    }
                    r = rx.recv() => match r {
                        Ok(ev) => me.on_event(&h2, &ev.kind, ev.agent.as_deref(), &mut talking).await,
                        Err(RecvError::Lagged(_)) => Ok(()),
                        Err(RecvError::Closed) => break,
                    }
                };
                if let Err(e) = r {
                    tracing::warn!("companion: {e:#}");
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neglect_makes_the_cat_sulk_and_kindness_melts_it() {
        let t0 = Utc::now();
        let mut v = Vitals::new(t0);
        assert_eq!(v.mood(), Mood::Happy);
        v.advance(t0 + chrono::Duration::hours(8));
        assert_eq!(v.mood(), Mood::Bored);
        v.advance(t0 + chrono::Duration::hours(14));
        assert_eq!(v.mood(), Mood::Sulking);
        let t1 = t0 + chrono::Duration::hours(14);
        v.on_user_message(t1);
        assert_eq!(v.mood(), Mood::Sulking, "one message is not enough to be forgiven");
        v.on_user_message(t1);
        v.on_user_message(t1);
        assert_eq!(v.mood(), Mood::Happy, "a few kind words melt the grudge: {v:?}");
    }

    #[test]
    fn work_tires_and_rest_recovers() {
        let t0 = Utc::now();
        let mut v = Vitals::new(t0);
        for _ in 0..25 {
            v.on_work();
        }
        assert_eq!(v.mood(), Mood::Sleepy);
        v.advance(t0 + chrono::Duration::hours(3));
        assert!(v.energy > 20.0);
    }
}
