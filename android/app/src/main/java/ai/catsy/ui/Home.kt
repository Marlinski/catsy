package ai.catsy.ui

import ai.catsy.engine.Approval
import ai.catsy.engine.Engine
import ai.catsy.entity.EntityView
import ai.catsy.voice.Listener
import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Keyboard
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.outlined.Forum
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.flow.MutableStateFlow

internal val Ink = Color(0xFFE9F7FF)
internal val InkDim = Color(0x99C9DCF5)
internal val Ion = Color(0xFF2DF7FF)
internal val Violet = Color(0xFF8B5CFF)
internal val Glass = Color(0x1AFFFFFF)
internal val GlassEdge = Color(0x33BFE8FF)

@Composable
fun HomeScreen(listener: Listener, onSettings: () -> Unit) {
    val s by Engine.state.collectAsState()
    val ctx = LocalContext.current
    val talk by (Engine.speaker?.level ?: remember { MutableStateFlow(0f) }).collectAsState()
    val micLevel by listener.level.collectAsState()
    var holding by remember { mutableStateOf(false) }
    var showHistory by remember { mutableStateOf(false) }
    androidx.activity.compose.BackHandler(showHistory) { showHistory = false }
    var hint by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(hint) { if (hint != null) { kotlinx.coroutines.delay(1800); hint = null } }
    var typing by remember { mutableStateOf(false) }
    var draft by remember { mutableStateOf("") }
    val mic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) listener.start() }

    Box(Modifier.fillMaxSize().background(Color(0xFF03030A))) {
        // the entity is the whole screen
        EntityView(
            emotion = s.emotion,
            // the field swells with Catsy's voice, and with yours while you hold the orb
            talkLevel = { maxOf(talk, micLevel * 0.8f) },
            modifier = Modifier.fillMaxSize(),
            // touching the field never cancels anything; only the orb stops Catsy
            onTap = {},
            onTouch = { Engine.petted() },
        )

        Column(Modifier.fillMaxSize().safeDrawingPadding().imePadding()) {
            TopBar(onHistory = { showHistory = true }, onSettings = onSettings)

            // what it says, floating in the upper field
            Box(Modifier.fillMaxWidth().heightIn(min = 120.dp, max = 300.dp).padding(horizontal = 28.dp, vertical = 12.dp)) {
                val text = when {
                    s.listening -> s.partial
                    s.status == "loading" -> "…"
                    s.status == "error" -> s.error ?: ""
                    s.busy && s.reply.isEmpty() -> ""
                    else -> s.reply
                }
                androidx.compose.animation.AnimatedVisibility(text.isNotBlank(), enter = fadeIn(tween(500)), exit = fadeOut(tween(400))) {
                    Utterance(text, fromUser = s.listening)
                }
            }

            Spacer(Modifier.weight(1f))

            // what it is doing, in the field
            Box(Modifier.fillMaxWidth().padding(horizontal = 24.dp), contentAlignment = Alignment.Center) {
                val line = when {
                    holding -> "je t'écoute…"
                    hint != null -> hint
                    s.listening -> "je transcris…"
                    else -> s.activity ?: if (s.busy && s.reply.isEmpty()) "…" else null
                }
                androidx.compose.animation.AnimatedVisibility(line != null, enter = fadeIn(), exit = fadeOut()) {
                    Text(line ?: "", color = InkDim, fontSize = 13.sp, letterSpacing = 1.5.sp)
                }
            }
            if (s.helpers.isNotEmpty()) {
                Row(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 8.dp), horizontalArrangement = Arrangement.Center) {
                    s.helpers.take(3).forEach { h ->
                        Text(
                            "◌ ${h.label}  ✕",
                            Modifier.padding(4.dp).clip(CircleShape).background(Glass).border(BorderStroke(1.dp, GlassEdge), CircleShape)
                                .clickable { Engine.cancelHelper(h.id) }.padding(horizontal = 12.dp, vertical = 6.dp),
                            color = InkDim, fontSize = 12.sp, maxLines = 1,
                        )
                    }
                }
            }

            if (typing) {
                Row(
                    Modifier.fillMaxWidth().padding(16.dp).clip(RoundedCornerShape(28.dp)).background(Color(0x22FFFFFF))
                        .border(BorderStroke(1.dp, GlassEdge), RoundedCornerShape(28.dp)).padding(start = 20.dp, end = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    BasicTextField(
                        draft, { draft = it }, Modifier.weight(1f).padding(vertical = 16.dp),
                        textStyle = TextStyle(color = Ink, fontSize = 17.sp), cursorBrush = SolidColor(Ion), maxLines = 4,
                        decorationBox = { inner -> if (draft.isEmpty()) Text("Parle-moi…", color = InkDim, fontSize = 17.sp); inner() },
                    )
                    IconButton(onClick = { Engine.say(draft); draft = "" }, enabled = draft.isNotBlank()) {
                        Icon(Icons.AutoMirrored.Filled.Send, "Envoyer", tint = if (draft.isNotBlank()) Ion else InkDim)
                    }
                    IconButton(onClick = { typing = false }) { Icon(Icons.Filled.Mic, "Voix", tint = InkDim) }
                }
            } else {
                Row(Modifier.fillMaxWidth().padding(bottom = 28.dp, top = 8.dp), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onClick = { typing = true }) { Icon(Icons.Filled.Keyboard, "Clavier", tint = InkDim) }
                    Spacer(Modifier.width(28.dp))
                    Orb(
                        holding = holding, busy = s.busy && !s.listening, level = micLevel,
                        onPress = {
                            if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                                mic.launch(Manifest.permission.RECORD_AUDIO); false
                            } else { holding = true; listener.start(); true }
                        },
                        onRelease = { heldMs ->
                            holding = false
                            if (heldMs < 350) { listener.cancel(); hint = "maintiens pour parler" } else listener.stop()
                        },
                        onStop = { Engine.interrupt() },
                    )
                    Spacer(Modifier.width(76.dp))
                }
            }
        }

        androidx.compose.animation.AnimatedVisibility(
            showHistory,
            enter = androidx.compose.animation.slideInHorizontally { -it } + fadeIn(),
            exit = androidx.compose.animation.slideOutHorizontally { -it } + fadeOut(),
        ) { HistoryPanel(s.transcript, onClose = { showHistory = false }) }

        val pending = s.approvals.firstOrNull()
        AnimatedVisibility(pending != null, Modifier.align(Alignment.BottomCenter), enter = slideInVertically { it } + fadeIn(), exit = slideOutVertically { it } + fadeOut()) {
            pending?.let { ApprovalCard(it) }
        }
    }
}


/**
 * Push-to-talk orb: hold to speak, release to send. While held it swells and
 * glows with your voice; while Catsy thinks or talks a tap stops it.
 */
@Composable
private fun Orb(holding: Boolean, busy: Boolean, level: Float, onPress: () -> Boolean, onRelease: (Long) -> Unit, onStop: () -> Unit) {
    val inf = rememberInfiniteTransition(label = "orb")
    val breathe by inf.animateFloat(0.96f, 1.04f, infiniteRepeatable(tween(2200), RepeatMode.Reverse), label = "b")
    val grow by androidx.compose.animation.core.animateFloatAsState(if (holding) 1.28f + level * 0.35f else 1f, androidx.compose.animation.core.spring(dampingRatio = 0.55f, stiffness = 400f), label = "g")
    val glow by androidx.compose.animation.core.animateFloatAsState(if (holding) 0.55f + level * 0.45f else 0f, label = "glow")
    Box(Modifier.size(150.dp), contentAlignment = Alignment.Center) {
        // halo that pulses with the voice while recording
        Box(
            Modifier.size(150.dp).scale(0.6f + glow * 0.4f).alpha(glow).clip(CircleShape)
                .background(Brush.radialGradient(listOf(Color(0x882DF7FF), Color(0x448B5CFF), Color.Transparent))),
        )
        Box(
            Modifier.size(78.dp).scale(if (holding) grow else breathe).clip(CircleShape)
                .background(Brush.radialGradient(listOf(Color(if (holding) 0x882DF7FF else 0x22FFFFFF), Color(0x1003030A))))
                .border(BorderStroke(if (holding) 2.dp else 1.5.dp, Brush.sweepGradient(if (holding) listOf(Ion, Color.White, Violet, Ion) else listOf(Color(0x8851E0FF), Color(0x888B5CFF), Color(0x8851E0FF)))), CircleShape)
                .pointerInput(busy) {
                    awaitEachGesture {
                        awaitFirstDown()
                        if (busy) {
                            onStop()
                            waitForUpOrCancellation()
                            return@awaitEachGesture
                        }
                        val t0 = System.currentTimeMillis()
                        if (!onPress()) return@awaitEachGesture
                        waitForUpOrCancellation()
                        onRelease(System.currentTimeMillis() - t0)
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            Icon(if (busy) Icons.Filled.Stop else Icons.Filled.Mic, if (busy) "Arrêter" else "Parler", Modifier.size(30.dp), tint = if (holding) Color.White else Ink)
        }
    }
}

@Composable
private fun TopBar(onHistory: () -> Unit, onSettings: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onHistory) { Icon(Icons.Outlined.Forum, "Conversation", tint = InkDim) }
        Spacer(Modifier.weight(1f))
        IconButton(onClick = onSettings) { Icon(Icons.Outlined.Tune, "Réglages", tint = InkDim) }
    }
}

@Composable
private fun Utterance(text: String, fromUser: Boolean) {
    val scroll = rememberScrollState()
    LaunchedEffect(text) { scroll.animateScrollTo(scroll.maxValue) }
    Text(
        text,
        Modifier.fillMaxWidth().verticalScroll(scroll),
        color = if (fromUser) InkDim else Ink,
        fontSize = if (text.length < 80) 24.sp else 19.sp,
        lineHeight = if (text.length < 80) 32.sp else 27.sp,
        fontWeight = FontWeight.Light,
        textAlign = TextAlign.Center,
        style = TextStyle(shadow = androidx.compose.ui.graphics.Shadow(Color(0xAA2DF7FF), blurRadius = 18f)),
    )
}

@Composable
private fun ApprovalCard(a: Approval) {
    Column(
        Modifier.fillMaxWidth().padding(14.dp).clip(RoundedCornerShape(28.dp))
            .background(Brush.verticalGradient(listOf(Color(0xE6141230), Color(0xF00A0918))))
            .border(BorderStroke(1.dp, Brush.horizontalGradient(listOf(Ion, Violet))), RoundedCornerShape(28.dp))
            .padding(22.dp),
    ) {
        Text("PERMISSION", color = Ion, fontSize = 11.sp, letterSpacing = 3.sp)
        Spacer(Modifier.height(8.dp))
        Text(a.title, color = Ink, fontSize = 19.sp, fontWeight = FontWeight.Light)
        if (a.detail.isNotBlank()) {
            Spacer(Modifier.height(10.dp))
            Text(a.detail, color = InkDim, fontSize = 14.sp, maxLines = 10)
        }
        Spacer(Modifier.height(20.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(
                "Non", Modifier.weight(1f).clip(CircleShape).border(BorderStroke(1.dp, GlassEdge), CircleShape)
                    .clickable { Engine.answer(a, false) }.padding(vertical = 14.dp),
                color = InkDim, textAlign = TextAlign.Center,
            )
            Text(
                "Oui, vas-y", Modifier.weight(1f).clip(CircleShape).background(Brush.horizontalGradient(listOf(Color(0xFF1FB8D8), Color(0xFF6E4BFF))))
                    .clickable { Engine.answer(a, true) }.padding(vertical = 14.dp),
                color = Color.White, textAlign = TextAlign.Center, fontWeight = FontWeight.Medium,
            )
        }
    }
}

@Composable
fun CatsyTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = Ion, onPrimary = Color(0xFF03030A), secondary = Violet,
            background = Color(0xFF05050F), surface = Color(0xFF0B0A1A), onSurface = Ink, onBackground = Ink,
        ),
        content = content,
    )
}
