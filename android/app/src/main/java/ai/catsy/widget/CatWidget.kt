package ai.catsy.widget

import ai.catsy.CatsyService
import ai.catsy.R
import ai.catsy.entity.FieldPainter
import ai.catsy.entity.Fields
import ai.catsy.engine.Engine
import ai.catsy.engine.Settings
import android.appwidget.AppWidgetManager
import android.appwidget.AppWidgetProvider
import android.content.ComponentName
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.widget.RemoteViews
import org.json.JSONObject
import java.time.Duration
import java.time.Instant

/**
 * Home-screen entity. Widgets can't run code per frame, so each mood is
 * rendered into a few frames of its wave field, cycled by a ViewFlipper.
 */
class CatWidget : AppWidgetProvider() {

    override fun onUpdate(ctx: Context, mgr: AppWidgetManager, ids: IntArray) = refresh(ctx)

    companion object {
        private const val SIZE = 320

        private fun fieldFor(mood: String) = when (mood) {
            "sulking" -> "sulk"; "bored" -> "bored"; "sleepy" -> "sleepy"
            "affectionate" -> "love"; "happy" -> "joy"; else -> "idle"
        }

        private fun caption(mood: String) = when (mood) {
            "sulking" -> "…tu m'as oubliée."
            "bored" -> "viens me parler ?"
            "sleepy" -> "zzz…"
            "affectionate" -> "je pense à toi"
            "happy" -> "coucou ✦"
            else -> "Je suis là."
        }

        /** Mood from the live core, or estimated from the last saved vitals. */
        fun currentMood(ctx: Context): String {
            if (Engine.started) return Engine.state.value.mood
            val s = Settings(ctx)
            val v = s.vitals()?.let { runCatching { JSONObject(it) }.getOrNull() } ?: return "content"
            val last = runCatching { Instant.parse(v.getJSONObject("vitals").getString("last_interaction")) }.getOrNull() ?: return v.optString("mood", "content")
            val hours = Duration.between(last, Instant.now()).toHours()
            return when {
                hours >= 24 -> "sulking"
                hours >= 8 -> "bored"
                else -> v.optString("mood", "content")
            }
        }

        private fun render(mood: String, i: Int): Bitmap {
            val b = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
            val f = Fields[fieldFor(mood)]
            FieldPainter.draw(Canvas(b), SIZE.toFloat(), SIZE.toFloat(), f, FieldPainter.loopPhase(i, 4, f.speed), corner = SIZE * 0.12f)
            return b
        }

        fun refresh(ctx: Context) {
            val mgr = AppWidgetManager.getInstance(ctx)
            val ids = mgr.getAppWidgetIds(ComponentName(ctx, CatWidget::class.java))
            if (ids.isEmpty()) return
            val mood = currentMood(ctx)
            val v = RemoteViews(ctx.packageName, R.layout.widget_cat)
            val frameIds = listOf(R.id.f0, R.id.f1, R.id.f2, R.id.f3)
            frameIds.forEachIndexed { i, id -> v.setImageViewBitmap(id, render(mood, i)) }
            v.setTextViewText(R.id.caption, caption(mood))
            v.setOnClickPendingIntent(R.id.root, CatsyService.openApp(ctx))
            mgr.updateAppWidget(ids, v)
        }
    }
}
