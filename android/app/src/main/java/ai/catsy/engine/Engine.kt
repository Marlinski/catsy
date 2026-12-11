package ai.catsy.engine

import ai.catsy.host.AndroidHost
import ai.catsy.voice.Speaker
import ai.catsy.widget.CatWidget
import android.content.Context
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONObject
import uniffi.catsy_ffi.Catsy
import uniffi.catsy_ffi.CatsyConfig
import uniffi.catsy_ffi.EventSink
import uniffi.catsy_ffi.Template
import java.io.File

data class Approval(val id: String, val title: String, val detail: String, val tool: String)
data class Helper(val id: String, val label: String, val status: String)
data class Line(val fromUser: Boolean, val text: String)

data class UiState(
    val status: String = "starting",          // starting | ready | error
    val error: String? = null,
    val emotion: String = "idle",
    val busy: Boolean = false,                 // main agent is in a turn
    val reply: String = "",                    // the bubble: current/last answer
    val activity: String? = null,              // "⚙ alarm_set"
    val approvals: List<Approval> = emptyList(),
    val helpers: List<Helper> = emptyList(),
    val transcript: List<Line> = emptyList(),
    val mood: String = "content",
    val vitals: JSONObject? = null,
    val listening: Boolean = false,
    val partial: String = "",                  // live speech recognition
    val model: String = "",
)

/**
 * Process-wide companion: owns the Rust core, the voice output, and the UI
 * state the screens and the widget observe. Started by [CatsyService].
 */
object Engine {
    private const val TAG = "Catsy"
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    @Volatile var core: Catsy? = null
        private set
    var speaker: Speaker? = null
        private set
    private lateinit var app: Context
    private var mood: String = "content"

    val started get() = core != null

    fun start(ctx: Context) {
        if (core != null || _state.value.status == "loading") return
        app = ctx.applicationContext
        _state.update { it.copy(status = "loading", error = null) }
        scope.launch {
            try {
                val s = Settings(app)
                speaker = Speaker(app).also { it.reload() }
                // on-device model: a GGUF file run by Catsy's own Rust engine
                val gguf = s.localModelPath?.takeIf { it.endsWith(".gguf") && File(it).exists() }
                val cfg = CatsyConfig(
                    dataDir = File(app.filesDir, "catsy").path,
                    localTemplate = Template.GEMMA4,
                    onlineUrl = s.onlineUrl,
                    onlineModel = s.onlineModel,
                    onlineApiKey = s.onlineApiKey,
                    prefer = s.prefer,
                    decideUrl = s.decideUrl,
                    typesafeApiKey = s.typesafeKey,
                    contextChars = if (s.prefer == "local") 14_000u else 48_000u,
                    localGguf = gguf,
                )
                val c = Catsy(cfg, AndroidHost(app), null, Sink)
                core = c
                restoreTranscript(c)
                refreshVitals()
                _state.update { it.copy(status = "ready", model = c.activeModel()) }
            } catch (e: Throwable) {
                Log.e(TAG, "start failed", e)
                _state.update { it.copy(status = "error", error = e.message ?: e.toString(), emotion = "sad") }
            }
        }
    }

    fun restart(ctx: Context) {
        stop()
        start(ctx)
    }

    fun stop() {
        val c = core ?: return
        core = null
        speaker?.stop()
        runCatching { c.shutdown(); c.close() }
        _state.update { UiState() }
    }

    // ---- user actions -------------------------------------------------------

    fun say(text: String) {
        val t = text.trim()
        if (t.isEmpty()) return
        speaker?.stop()
        _state.update { it.copy(reply = "", transcript = (it.transcript + Line(true, t)).takeLast(1000)) }
        scope.launch { runCatching { core?.sendMessage(t) }.onFailure { err(it) } }
    }

    fun interrupt() {
        speaker?.stop()
        scope.launch { core?.interrupt() }
    }

    fun answer(approval: Approval, yes: Boolean) {
        _state.update { s -> s.copy(approvals = s.approvals.filter { it.id != approval.id }) }
        scope.launch { runCatching { core?.resolveApproval(approval.id, yes) }.onFailure { err(it) } }
    }

    fun cancelHelper(id: String) = scope.launch { runCatching { core?.cancelAgent(id) } }

    fun petted() = scope.launch { runCatching { core?.externalEvent("petted", "{}", false) } }

    fun phoneEvent(name: String, data: JSONObject, deliver: Boolean = false) =
        scope.launch { runCatching { core?.externalEvent(name, data.toString(), deliver) } }

    fun setListening(on: Boolean, partial: String = "") = _state.update {
        it.copy(listening = on, partial = partial, emotion = if (on) "listening" else if (it.emotion == "listening") idleFor(mood) else it.emotion)
    }

    fun setModel(name: String) = scope.launch {
        runCatching { core?.setModel(name) }.onFailure { err(it) }
        _state.update { it.copy(model = core?.activeModel() ?: "") }
    }

    // ---- events from the core -------------------------------------------------

    private object Sink : EventSink {
        override fun onEvent(eventJson: String) {
            try {
                handle(JSONObject(eventJson))
            } catch (e: Exception) {
                Log.w(TAG, "bad event: $eventJson", e)
            }
        }
    }

    private fun handle(ev: JSONObject) {
        val kind = ev.optJSONObject("kind") ?: return
        val main = ev.optString("agent") == "main"
        when (kind.getString("type")) {
            "turn_started" -> if (main) _state.update { it.copy(busy = true, reply = "", emotion = "thinking") }
            "assistant_delta" -> if (main) {
                val d = kind.getString("text")
                speaker?.feed(d)
                _state.update { it.copy(reply = it.reply + d, emotion = if (it.emotion == "thinking") "talking" else it.emotion, activity = null) }
            }
            "assistant_message" -> if (main) {
                val text = kind.optString("text")
                val calls = kind.optJSONArray("tool_calls")
                if (calls == null || calls.length() == 0) {
                    speaker?.flush()
                    _state.update { it.copy(reply = text, transcript = (it.transcript + Line(false, text)).takeLast(1000)) }
                } else {
                    speaker?.flush()
                }
            }
            "tool_started" -> if (main) {
                val name = kind.getString("name")
                if (name != "express") _state.update { it.copy(activity = toolLabel(name), emotion = "thinking") }
            }
            "tool_finished" -> if (main) _state.update { it.copy(activity = null) }
            "turn_ended" -> if (main) _state.update {
                val reason = kind.opt("reason")
                val failed = reason is JSONObject && reason.has("error")
                val msg = if (failed) "Je n'ai pas réussi : " + (reason as JSONObject).optString("error").take(160) else null
                it.copy(
                    busy = false, activity = null,
                    reply = if (msg != null && it.reply.isBlank()) msg else it.reply,
                    emotion = if (failed) "sad" else if (it.emotion in setOf("thinking", "talking")) idleFor(mood) else it.emotion,
                )
            }
            "expression" -> {
                val e = kind.getString("emotion")
                // "talking"/"idle"/"thinking" from the core are hints; explicit emotions win for a while
                _state.update { it.copy(emotion = if (e == "idle") idleFor(mood) else e) }
            }
            "approval_requested" -> {
                val a = Approval(kind.getString("request_id"), kind.optString("title"), kind.optString("detail"), kind.optString("tool"))
                _state.update { it.copy(approvals = it.approvals + a, emotion = "curious") }
                speaker?.say(a.title)
            }
            "approval_resolved" -> {
                val id = kind.getString("request_id")
                _state.update { s -> s.copy(approvals = s.approvals.filter { it.id != id }) }
            }
            "agent_spawned" -> {
                val h = Helper(kind.getString("agent_id"), kind.optString("label"), "running")
                _state.update { it.copy(helpers = it.helpers + h) }
            }
            "agent_finished", "agent_failed", "agent_cancelled" -> {
                val id = kind.getString("agent_id")
                _state.update { s -> s.copy(helpers = s.helpers.filter { it.id != id }) }
            }
            "state_changed" -> if (kind.optString("key") == "companion") refreshVitals()
        }
    }

    private fun refreshVitals() {
        val c = core ?: return
        val v = runCatching { JSONObject(c.vitalsJson()) }.getOrNull() ?: return
        val newMood = v.optString("mood", "content")
        val changed = newMood != mood
        mood = newMood
        _state.update { it.copy(mood = newMood, vitals = v, emotion = if (!it.busy && changed) idleFor(newMood) else it.emotion) }
        Settings(app).saveVitals(v.toString())
        if (changed) CatWidget.refresh(app)
    }

    private fun restoreTranscript(c: Catsy) {
        val arr = runCatching { org.json.JSONArray(c.historyJson(2000u)) }.getOrNull() ?: return
        val lines = mutableListOf<Line>()
        for (i in 0 until arr.length()) {
            val ev = arr.getJSONObject(i)
            if (ev.optString("agent") != "main") continue
            val k = ev.getJSONObject("kind")
            when (k.getString("type")) {
                "user_message" -> lines += Line(true, k.getString("text"))
                "assistant_message" -> if ((k.optJSONArray("tool_calls")?.length() ?: 0) == 0 && k.optString("text").isNotBlank()) lines += Line(false, k.getString("text"))
            }
        }
        _state.update { it.copy(transcript = lines, reply = lines.lastOrNull { l -> !l.fromUser }?.text ?: "") }
    }

    fun idleFor(mood: String) = when (mood) {
        "affectionate" -> "purr"
        "happy" -> "joy"
        "bored" -> "bored"
        "sleepy" -> "sleepy"
        "sulking" -> "sulk"
        else -> "idle"
    }

    private fun toolLabel(name: String) = when {
        name.startsWith("screen_") || name == "phone_use" -> "📱 using the phone"
        name.startsWith("web_") -> "🌐 looking it up"
        name.startsWith("memory") || name == "core_memory_write" -> "🧠 remembering"
        name.startsWith("sms") || name.startsWith("message") || name.startsWith("notification") -> "💬 messages"
        name.startsWith("calendar") -> "📅 calendar"
        name.startsWith("timer") || name.startsWith("alarm") -> "⏰ $name"
        name.startsWith("agent") -> "🐾 helpers"
        else -> "⚙ $name"
    }

    private fun err(e: Throwable) {
        Log.w(TAG, "action failed", e)
        _state.update { it.copy(error = e.message) }
    }
}
