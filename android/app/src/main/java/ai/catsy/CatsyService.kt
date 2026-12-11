package ai.catsy

import ai.catsy.engine.Engine
import ai.catsy.engine.Settings
import ai.catsy.widget.CatWidget
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.os.BatteryManager
import android.os.IBinder
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.json.JSONObject

/**
 * Keeps Catsy alive: the Rust core (timers, triggers, background helpers),
 * phone events (battery, screen) and the tamagotchi loop that nudges the user
 * when the cat gets bored or starts sulking.
 */
class CatsyService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var lastBattery = -1

    private val phone = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            when (i.action) {
                Intent.ACTION_BATTERY_CHANGED -> {
                    val level = i.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) * 100 / i.getIntExtra(BatteryManager.EXTRA_SCALE, 100).coerceAtLeast(1)
                    val charging = i.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
                    if (lastBattery < 0 || kotlin.math.abs(level - lastBattery) >= 5 || (level <= 15 && level != lastBattery)) {
                        lastBattery = level
                        Engine.phoneEvent("battery", JSONObject().put("level", level).put("charging", charging))
                    }
                }
                Intent.ACTION_SCREEN_ON -> Engine.phoneEvent("screen", JSONObject().put("on", true))
                Intent.ACTION_SCREEN_OFF -> Engine.phoneEvent("screen", JSONObject().put("on", false))
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        channels(this)
        startForeground(1, ongoing(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        Engine.start(this)
        registerReceiver(phone, IntentFilter().apply {
            addAction(Intent.ACTION_BATTERY_CHANGED); addAction(Intent.ACTION_SCREEN_ON); addAction(Intent.ACTION_SCREEN_OFF)
        })
        scope.launch { tamagotchi() }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int) = START_STICKY

    override fun onDestroy() {
        unregisterReceiver(phone)
        scope.cancel()
        Engine.stop()
        super.onDestroy()
    }

    /** Every 15 min: refresh the widget; if the cat is bored/sulking, lure the user back (at most every 4 h, never at night). */
    private suspend fun tamagotchi() {
        val s = Settings(this)
        while (true) {
            delay(15 * 60_000L)
            CatWidget.refresh(this)
            val mood = Engine.state.value.mood
            val hour = java.time.LocalTime.now().hour
            val quiet = hour < 9 || hour >= 22
            if (mood in setOf("bored", "sulking") && !quiet && System.currentTimeMillis() - s.lastNudge > 4 * 3600_000L) {
                s.lastNudge = System.currentTimeMillis()
                nudge(mood)
            }
        }
    }

    private fun nudge(mood: String) {
        val lines = if (mood == "sulking") listOf("Hmph. Je boude. 😾", "Tu m'as oublié ou quoi ?", "…je ne te parle plus. (sauf si tu viens.)")
        else listOf("Je m'ennuie… viens jouer ? 🐾", "Psst. J'ai une idée géniale. Viens voir.", "Tu fais quoi ? Moi rien. Comme d'hab.")
        val n = Notification.Builder(this, "nudge")
            .setSmallIcon(R.drawable.ic_paw)
            .setContentTitle("Catsy")
            .setContentText(lines.random())
            .setAutoCancel(true)
            .setContentIntent(openApp(this))
            .build()
        getSystemService(NotificationManager::class.java).notify(2, n)
    }

    private fun ongoing(): Notification = Notification.Builder(this, "service")
        .setSmallIcon(R.drawable.ic_paw)
        .setContentTitle("Catsy est là")
        .setContentText("ronronne en arrière-plan")
        .setOngoing(true)
        .setContentIntent(openApp(this))
        .build()

    companion object {
        fun start(ctx: Context) = ctx.startForegroundService(Intent(ctx, CatsyService::class.java))

        fun openApp(ctx: Context): PendingIntent =
            PendingIntent.getActivity(ctx, 0, Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)

        fun channels(ctx: Context) {
            val nm = ctx.getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(NotificationChannel("service", "Catsy en arrière-plan", NotificationManager.IMPORTANCE_MIN))
            nm.createNotificationChannel(NotificationChannel("nudge", "Catsy veut te voir", NotificationManager.IMPORTANCE_DEFAULT))
        }
    }
}
