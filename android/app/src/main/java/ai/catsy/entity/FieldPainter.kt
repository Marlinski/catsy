package ai.catsy.entity

import android.graphics.BlendMode
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.Shader
import kotlin.math.PI
import kotlin.math.sin

/**
 * CPU version of the field for places without a GPU shader (home-screen
 * widget frames, notification art): the same ribbons, additive glow and ions,
 * drawn with blurred strokes.
 */
object FieldPainter {
    private val haze = Paint(Paint.ANTI_ALIAS_FLAG)
    private val glow = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; blendMode = BlendMode.PLUS }
    private val core = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND; blendMode = BlendMode.PLUS }
    private val ion = Paint(Paint.ANTI_ALIAS_FLAG).apply { blendMode = BlendMode.PLUS }
    private val path = Path()

    private fun alpha(c: Int, a: Float) = (c and 0x00FFFFFF) or ((a.coerceIn(0f, 1f) * 255).toInt() shl 24)

    @Synchronized
    fun draw(c: Canvas, w: Float, h: Float, f: Field, phase: Float, corner: Float = 0f) {
        // night background
        haze.shader = LinearGradient(0f, 0f, 0f, h, 0xFF0A0820.toInt(), 0xFF03030A.toInt(), Shader.TileMode.CLAMP)
        c.drawRoundRect(0f, 0f, w, h, corner, corner, haze)
        val cy = f.y * h
        // plasma body
        haze.shader = RadialGradient(w / 2, cy, w * (0.45f + f.spread * 0.4f), intArrayOf(alpha(f.c1, 0.30f * f.glow), alpha(f.c2, 0.12f * f.glow), 0), null, Shader.TileMode.CLAMP)
        c.drawRect(0f, 0f, w, h, haze)

        val amp0 = h * f.spread * (0.55f + f.energy) * 0.5f
        for (i in 0 until 6) {
            val fi = i.toFloat()
            val amp = amp0 * (0.10f + 0.035f * fi)
            val k = f.freq * (0.75f + fi * 0.11f)
            path.reset()
            val steps = 64
            for (s in 0..steps) {
                val x = w * s / steps
                val qx = s.toFloat() / steps * 1.2f
                val y = cy + amp * sin(qx * k + phase * (1f + fi * 0.21f) + fi * 1.618f) +
                    amp * 0.45f * sin(qx * k * 2.31f - phase * 1.37f + fi * 3.2f)
                if (s == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            val col = lerpColor(f.c1, f.c2, fi / 5f)
            val a = (0.55f - fi * 0.06f) * f.glow
            glow.color = alpha(col, a * 0.55f)
            glow.strokeWidth = w * 0.035f * (1.6f - f.coherence)
            glow.maskFilter = BlurMaskFilter(w * 0.03f, BlurMaskFilter.Blur.NORMAL)
            c.drawPath(path, glow)
            core.color = alpha(lerpColor(col, f.c3, 0.35f), a)
            core.strokeWidth = w * 0.006f
            c.drawPath(path, core)
        }
        // ions
        val n = (f.sparks * 24).toInt()
        for (i in 0 until n) {
            val sx = ((sin(i * 12.9898f + phase * 0.7f) * 43758.547f) % 1f + 1f) % 1f
            val sy = cy + amp0 * 0.25f * sin(i * 3.1f + phase * 1.9f)
            val life = 0.5f + 0.5f * sin(phase * 3f + i * 2.4f)
            ion.color = alpha(f.c3, life * 0.9f)
            ion.maskFilter = BlurMaskFilter(w * 0.008f, BlurMaskFilter.Blur.NORMAL)
            c.drawCircle(sx * w, sy, w * 0.006f * (0.5f + life), ion)
        }
    }

    /** Phases for an N-frame loop. */
    fun loopPhase(i: Int, n: Int, speed: Float) = (i.toFloat() / n) * 2f * PI.toFloat() * (0.5f + speed)
}
