# Catsy architecture

Catsy is an always-on AI that lives in the phone and can act on all of it, voice
first. It has one continuous session (no conversation list), persistent state, and
background agents.

```
┌──────────────────────── Android app (Kotlin) ────── ─────────────────────────┐
│  Character UI (animation, voice in/out, widget)    HostBridge impl          │
│  STT · TTS · wake word                              intents · notifications │
│                                                     accessibility · alarms  │
└───────────────▲──────────────────────────────────────────────▲──────────────┘
                │ events (subscribe) / send_user_message / interrupt / approve
┌───────────────┴──────────── catsy-harness (Rust lib) ────────┴──────────────┐
│ Kernel: event bus · agent loops · tool exec · hooks · approvals             │
│ Slots:  store (SQLite+files) · llm (router) · decide · projection · host    │
│ Plugins: persona · permissions · agent-tools · scheduler · memory ·          │
│          gate · triggers · companion (vitals/mood/expressions) · phone…     │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Principles
- **Everything is a plugin.** Plugins fill named *service slots* (`store`, `llm`,
  `projection`, `host`), declare what they `require`, and in `setup` register tools,
  hooks and prompt sections. Swapping persistence or the model provider means
  swapping a plugin.
- **The model call stays visible.** `llm.complete(request, deltas)` is a plain call
  in `agent.rs`, not buried under abstractions.
- **Event-sourced.** Every input, output, tool call and agent lifecycle change is an
  `Event`. Persistent events go to SQLite and are broadcast on the bus. The model's
  context is a *projection* of the log, so a crash or restart loses nothing.

## Kernel
| Piece | File | Role |
|---|---|---|
| Events | `event.rs` | The single vocabulary of the system (`EventKind`). |
| Harness | `harness.rs` | Builder, emit/subscribe, session API for the UI. |
| Agents | `agent.rs` | Main loop (lives forever) and background agents (spawn, steer, cancel, wait, interrupt). |
| Hooks | `hooks.rs` | `before_model`, `before_tool` (Allow / Deny / Ask), `after_tool`. |
| Approvals | `approval.rs` | Pauses a loop until the user answers. |
| Projection | `projection.rs` | Log → messages: windowing, tool-call repair, role merging, screenshot images. |
| Prompt | `prompt.rs` | System prompt assembled from contributed sections. |
| Tools | `tool.rs` | `Tool` trait, `ToolSpec` with `Risk`, `FnTool`, registry. |
| Host | `host.rs` | `HostBridge`: the seam to Android. |

### Agent loop
On wake, an agent projects its context. If there is unanswered input, it repeats
*model call → tools in parallel* until the model stops calling tools or the
step limit is reached. Input arriving mid-turn (user speech, a steer, a subagent
report) is in the log, so the next step sees it. `interrupt()` cancels the
current turn and keeps the partial reply. A background agent's report lands in
its parent's context and wakes the parent, unless a tool is waiting on it with
`agent_wait`.

### Safety layers
1. `Risk` on every tool. The default policy asks the user before any `Dangerous` tool.
2. Per-tool overrides in `permissions`. These are set from the UI only; the model cannot change them.
3. **Gate**: a decision model (Jev or Laya) checks each risky call against what
   the user actually said, and asks when it looks off-request or harmful. It also
   screens output from `untrusted`-tagged tools (notifications, screen, web, SMS)
   for prompt injection and flags it to the model. Hooks can only add `deny` or
   `ask`; they can never bypass permissions.

## Decision models (`decide` slot)
Jev (TypeSafe, hosted) and Laya (Convai, open weights, self-hostable, multilingual
322M) are "System One" classifiers. They answer typed questions (`noul` yes/no,
`choice`, `score`) about a state, with calibrated probabilities, in tens to
hundreds of milliseconds. Both speak `POST /v1/systemone`, so one client
(`SystemOneClient::jev` / `::laya`) covers both. Uses:
- **Gate**: blocking (above).
- **Triggers**: "wake me when..." rules. A phone event, a cheap exact-match
  filter, then one yes/no statement per rule, all asked in a single request.
  The companion creates triggers itself from plain language.
- Next: intent routing (local model vs online model vs background agent) and
  notification triage.

How scripting will work is still to be decided.

## State on disk (`data_dir`)
- `catsy.db`: `events` (the session log) and `kv` (timers, agents, permissions, triggers).
- `memory.db`: FTS5 recall memory.
- `files/persona.md`: the character. Editable.
- `files/memory/core.md`: core memory, always in the prompt. Catsy edits it itself.
- `files/companion.json`: vitals (energy, affection, attention, sulk).

## Crates
- `crates/harness` (`catsy-harness`): the kernel and the generic plugins. It also has
  `llm::text_tools`, which adds tool calling to raw text engines (Gemma chat template,
  `<tool_call>` parsing, and a stream filter so tool calls are never spoken aloud).
- `crates/phone` (`catsy-phone`): the phone tools. They are defined over the
  `HostBridge` capability contract (`caps.rs`).
  - Safety hook:
    - resolves contact names to numbers before the approval card is shown;
    - asks before tapping buttons such as send, pay or delete;
    - never types into password fields.
  - `phone_use`: a GUI sub-agent that gets only the screen tools.
  - `web_search` and `web_fetch`.
  - Three hosts: `AdbHost` (dev, a real phone over USB), `FakeHost` (tests) and the
    Android app.
- `crates/ffi` (`catsy-ffi`): UniFFI bindings. Kotlin implements three interfaces:
  - `PhoneHost` (capabilities);
  - `LocalModel` (raw generate with a cancellable `TokenSink`);
  - `EventSink` (every event as JSON).

  Callbacks are synchronous on the Kotlin side; Rust runs them on blocking threads.
- `crates/cli` (`catsy`): terminal companion. `catsy --adb` drives a USB phone.

## Android app (`android/`)
- `CatsyService`: foreground service that owns the core.
  - Pushes battery and screen events.
  - Runs the vitals loop: refreshes the widget, and sends a nudge notification
    when Catsy is bored or sulking (at most every 4 h, not at night).
- `host/AndroidHost`: every capability in `caps.rs`, implemented with intents,
  content providers and system services.
  - `host/A11y`: screen tree, tap, type, scroll, keys, screenshot, foreground app.
  - `host/NotifListener`: list, reply, dismiss, new-notification events, media sessions.
  - All capabilities are always advertised. A missing permission becomes an error
    Catsy can explain, so granting it later needs no restart.
- On-device model: `crates/infer`, called from `crates/ffi` (no Kotlin LLM code).
  - One long-lived session. The Gemma 4 prompt is rendered so each turn extends the
    previous one byte for byte (fixed system turn, per-turn context inside the newest
    user turn, the model's raw output kept for old turns), so only the new turn is
    prefilled. The KV cache is appended to disk after each turn and restored at start.
  - CPU only, on the performance cores: Q4_0/Q8_0 weights repacked for i8mm `smmla`,
    two-pass logits (Q4 draft over the vocabulary, exact rescoring of the top 64).
- `voice/Speaker`: sentence-streamed TTS.
  - Engine: sherpa-onnx with a Piper (French) or Kokoro voice pack, downloaded in
    settings; Android TTS otherwise.
  - Synthesis and playback overlap; the first clause is spoken as soon as it is ready.
  - Publishes an RMS `level` that drives the entity.
- `voice/Listener`: push-to-talk on the orb. Voice activity detection cuts the audio
  into segments that Whisper (sherpa-onnx) transcribes while you are still talking.
- `entity/`: the entity, a living field of light (AGSL shader of domain-warped waves).
  Each emotion is a set of physical parameters of the field, blended continuously.
- `ui/`: home (orb, live transcript), conversation history panel, settings.
- `widget/CatWidget`: home-screen entity. Each mood is rendered into a few frames of
  the wave field, cycled by a `ViewFlipper` (no per-frame code).

Build: `scripts/build-android.sh` (NDK cross-compile and Kotlin bindings), then
`cd android && ./gradlew assembleDebug`.

## Next
- Engine: keep the cached prefix stable when old history is trimmed; faster prefill.
- Wake word, and an overlay bubble for "Catsy, do it in this app".
- Scripting / automations: still to be decided.
