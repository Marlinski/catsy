package ai.catsy.entity

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.layout
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.input.pointer.pointerInput

/**
 * The entity, full screen. Emotion changes flow over ~0.9 s; voice level
 * ([talkLevel], read at draw time) swells the waves; touching the field
 * bends it toward the finger and calms it (the old "petting").
 */
@Composable
fun EntityView(
    emotion: String,
    talkLevel: () -> Float,
    modifier: Modifier = Modifier,
    onTap: () -> Unit = {},
    onTouch: () -> Unit = {},
) {
    val shader = remember { FieldShader.create() }
    val brush = remember { ShaderBrush(shader) }
    var from by remember { mutableStateOf(Fields[emotion]) }
    var to by remember { mutableStateOf(Fields[emotion]) }
    var mixT by remember { mutableFloatStateOf(1f) }
    var phase by remember { mutableFloatStateOf(0f) }
    var breath by remember { mutableFloatStateOf(0f) }
    var talk by remember { mutableFloatStateOf(0f) }
    var touch by remember { mutableFloatStateOf(0f) }
    var touching by remember { mutableStateOf(false) }
    var tx by remember { mutableFloatStateOf(0.5f) }
    var ty by remember { mutableFloatStateOf(0.5f) }

    LaunchedEffect(emotion) {
        from = from.mix(to, mixT)
        to = Fields[emotion]
        mixT = 0f
    }

    LaunchedEffect(Unit) {
        var last = 0L
        while (true) {
            withFrameNanos { now ->
                val dt = if (last == 0L) 0f else ((now - last) / 1e9f).coerceAtMost(0.05f)
                last = now
                if (mixT < 1f) mixT = (mixT + dt / 0.9f).coerceAtMost(1f)
                val e = mixT * mixT * (3f - 2f * mixT)
                val f = from.mix(to, e)
                // touch slows and softens the flow
                phase += dt * f.speed * (1f - touch * 0.6f)
                breath += dt * f.pulse
                // smooth the voice level so the field swells rather than flickers
                talk += (talkLevel() - talk) * (dt * 14f).coerceAtMost(1f)
                touch = if (touching) (touch + dt * 3f).coerceAtMost(1f) else (touch - dt * 1.5f).coerceAtLeast(0f)
            }
        }
    }

    Box(
        modifier.pointerInput(Unit) {
            awaitEachGesture {
                val down = awaitFirstDown()
                val start = System.currentTimeMillis()
                touching = true
                onTouch()
                tx = down.position.x / size.width; ty = down.position.y / size.height
                var moved = false
                while (true) {
                    val ev = awaitPointerEvent()
                    val c = ev.changes.firstOrNull() ?: break
                    if ((c.position - down.position).getDistance() > 24f) moved = true
                    tx = c.position.x / size.width; ty = c.position.y / size.height
                    if (!c.pressed) break
                }
                touching = false
                if (!moved && System.currentTimeMillis() - start < 300) onTap()
            }
        },
    ) {
    // The field is soft light, so it is rendered at 1/SCALE resolution into an
    // offscreen layer and scaled up: ~4x less GPU work for the same look.
    Canvas(
        Modifier.fillMaxSize()
            .layout { m, c ->
                val p = m.measure(androidx.compose.ui.unit.Constraints.fixed(c.maxWidth / SCALE, c.maxHeight / SCALE))
                layout(c.maxWidth, c.maxHeight) { p.place(0, 0) }
            }
            .graphicsLayer {
                scaleX = SCALE.toFloat(); scaleY = SCALE.toFloat()
                transformOrigin = TransformOrigin(0f, 0f)
                compositingStrategy = CompositingStrategy.Offscreen
            },
    ) {
        val e = mixT * mixT * (3f - 2f * mixT)
        // a touch draws the field toward calm, affectionate light
        val f0 = from.mix(to, e)
        val f = if (touch > 0f) f0.mix(Fields["purr"], touch * 0.5f) else f0
        FieldShader.apply(shader, size.width, size.height, f, phase, breath, talk, touch, tx, ty)
        drawRect(brush)
    }
    }
}

private const val SCALE = 2
