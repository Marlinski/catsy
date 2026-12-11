package ai.catsy.engine

import android.content.Context
import androidx.core.content.edit

/** App settings (model choice, keys, voice). Plain prefs for now. */
class Settings(ctx: Context) {
    private val p = ctx.getSharedPreferences("catsy", Context.MODE_PRIVATE)

    private fun str(k: String) = p.getString(k, null)?.takeIf { it.isNotBlank() }

    var localModelPath: String? get() = str("local_model"); set(v) = p.edit { putString("local_model", v) }
    var onlineUrl: String? get() = str("online_url"); set(v) = p.edit { putString("online_url", v) }
    var onlineModel: String? get() = str("online_model"); set(v) = p.edit { putString("online_model", v) }
    var onlineApiKey: String? get() = str("online_key"); set(v) = p.edit { putString("online_key", v) }
    /** "local" or "online" */
    var prefer: String get() = p.getString("prefer", "local")!!; set(v) = p.edit { putString("prefer", v) }
    var decideUrl: String? get() = str("decide_url"); set(v) = p.edit { putString("decide_url", v) }
    var typesafeKey: String? get() = str("typesafe_key"); set(v) = p.edit { putString("typesafe_key", v) }
    /** Installed voice pack directory name (see VoicePacks). */
    var voice: String? get() = str("voice"); set(v) = p.edit { putString("voice", v) }
    var voiceEnabled: Boolean get() = p.getBoolean("voice_on", true); set(v) = p.edit { putBoolean("voice_on", v) }
    var lastNudge: Long get() = p.getLong("last_nudge", 0); set(v) = p.edit { putLong("last_nudge", v) }

    /** Last vitals JSON, for the widget when the core isn't running. */
    fun saveVitals(json: String) = p.edit { putString("vitals", json); putLong("vitals_at", System.currentTimeMillis()) }
    fun vitals(): String? = str("vitals")
    fun vitalsAt(): Long = p.getLong("vitals_at", 0)
}
