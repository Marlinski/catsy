package ai.catsy

import ai.catsy.ui.CatsyTheme
import ai.catsy.ui.HomeScreen
import ai.catsy.ui.SettingsScreen
import ai.catsy.voice.Listener
import android.app.Application
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue

class CatsyApp : Application() {
    override fun onCreate() {
        super.onCreate()
        CatsyService.channels(this)
    }
}

class MainActivity : ComponentActivity() {
    private lateinit var listener: Listener

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        listener = Listener(this)
        CatsyService.start(this)
        handleDebugSay(intent)
        setContent {
            CatsyTheme {
                var settings by remember { mutableStateOf(false) }
                BackHandler(settings) { settings = false }
                if (settings) SettingsScreen(onBack = { settings = false })
                else HomeScreen(listener = listener, onSettings = { settings = true })
            }
        }
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        handleDebugSay(intent)
    }

    /** Dev only: `adb shell am start -n ai.catsy/.MainActivity --es say "…"`. Ignored in release builds so other apps can't inject commands. */
    private fun handleDebugSay(i: android.content.Intent?) {
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        i?.getStringExtra("bench")?.let { label ->
            i.removeExtra("bench")
            Thread { runCatching { ai.catsy.voice.VoiceBench.run(applicationContext, label) }.onFailure { android.util.Log.e("catsy-bench", "failed", it) } }.start()
            return
        }
        val text = i?.getStringExtra("say") ?: return
        i.removeExtra("say")
        Thread {
            repeat(60) { if (ai.catsy.engine.Engine.started) return@repeat; Thread.sleep(250) }
            ai.catsy.engine.Engine.say(text)
        }.start()
    }

    override fun onDestroy() {
        listener.release()
        super.onDestroy()
    }
}
