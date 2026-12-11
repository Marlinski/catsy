package ai.catsy.ui

import ai.catsy.engine.Engine
import ai.catsy.engine.Settings
import ai.catsy.entity.EntityView
import ai.catsy.host.A11y
import ai.catsy.voice.VoicePacks
import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.provider.Settings as AndroidSettings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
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
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Cloud
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.GraphicEq
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Shield
import androidx.compose.material.icons.outlined.TouchApp
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private val Magenta = Color(0xFFFF3DCB)
private val CardBg = Color(0x14FFFFFF)
private val FieldBg = Color(0x0FFFFFFF)
private val Accent = Brush.horizontalGradient(listOf(Color(0xFF1FB8D8), Color(0xFF6E4BFF), Color(0xFFC03DCB)))

private val PERMS = listOf(
    "Micro" to Manifest.permission.RECORD_AUDIO,
    "Notifications" to Manifest.permission.POST_NOTIFICATIONS,
    "Contacts" to Manifest.permission.READ_CONTACTS,
    "Lire SMS" to Manifest.permission.READ_SMS,
    "Envoyer SMS" to Manifest.permission.SEND_SMS,
    "Appels" to Manifest.permission.CALL_PHONE,
    "Journal d'appels" to Manifest.permission.READ_CALL_LOG,
    "Agenda" to Manifest.permission.READ_CALENDAR,
    "Écrire agenda" to Manifest.permission.WRITE_CALENDAR,
    "Position" to Manifest.permission.ACCESS_FINE_LOCATION,
    "Photos" to Manifest.permission.READ_MEDIA_IMAGES,
)

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val ctx = LocalContext.current
    val st = remember { Settings(ctx) }
    val scope = rememberCoroutineScope()
    var tick by remember { mutableIntStateOf(0) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { tick++ }

    var prefer by remember { mutableStateOf(st.prefer) }
    var localPath by remember { mutableStateOf(st.localModelPath ?: "") }
    var modelUrl by remember { mutableStateOf("") }
    var hfToken by remember { mutableStateOf("") }
    var url by remember { mutableStateOf(st.onlineUrl ?: "") }
    var model by remember { mutableStateOf(st.onlineModel ?: "") }
    var key by remember { mutableStateOf(st.onlineApiKey ?: "") }
    var decide by remember { mutableStateOf(st.decideUrl ?: "") }
    var tsKey by remember { mutableStateOf(st.typesafeKey ?: "") }
    var voice by remember { mutableStateOf(st.voice) }
    var voiceOn by remember { mutableStateOf(st.voiceEnabled) }
    var progress by remember { mutableStateOf<Pair<String, Float>?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var showDownload by remember { mutableStateOf(false) }
    var dirty by remember { mutableStateOf(false) }

    val pickModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) scope.launch {
            progress = "Import du modèle" to 0f
            val dest = File(ctx.filesDir, "models/model.gguf").also { it.parentFile?.mkdirs() }
            withContext(Dispatchers.IO) { ctx.contentResolver.openInputStream(uri)?.use { i -> dest.outputStream().use { i.copyTo(it, 1 shl 20) } } }
            localPath = dest.path; dirty = true
            progress = null
        }
    }

    Box(Modifier.fillMaxSize().background(Color(0xFF03030A))) {
        // the entity keeps breathing, dimmed, behind its own settings
        EntityView("sleepy", talkLevel = { 0f }, modifier = Modifier.fillMaxSize().alpha(0.55f))
        Box(Modifier.fillMaxSize().background(Brush.verticalGradient(listOf(Color(0xCC03030A), Color(0x8803030A), Color(0xCC03030A)))))

        Column(Modifier.fillMaxSize().safeDrawingPadding().imePadding()) {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 20.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Retour", tint = InkDim) }
                Text("Réglages", color = Ink, fontSize = 26.sp, fontWeight = FontWeight.Light, letterSpacing = 1.sp)
            }

            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp)) {
                progress?.let { (what, p) -> ProgressCard(what, p) }
                message?.let { Text(it, Modifier.padding(8.dp), color = Magenta, fontSize = 13.sp) }

                // ---- brain ------------------------------------------------------
                Card(Icons.Outlined.AutoAwesome, "Esprit", "Où Catsy pense.") {
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Choice(
                            Modifier.weight(1f), prefer == "local", Icons.Outlined.Memory, "Sur l'appareil",
                            if (localPath.isNotEmpty()) modelLabel(localPath) else "aucun modèle",
                        ) { prefer = "local"; dirty = true }
                        Choice(
                            Modifier.weight(1f), prefer == "online", Icons.Outlined.Cloud, "En ligne",
                            model.ifBlank { "non configuré" },
                        ) { prefer = "online"; dirty = true }
                    }
                    Spacer(Modifier.height(14.dp))
                    if (prefer == "local") {
                        Hint("Privé : rien ne quitte le téléphone. Gemma 4 E2B ou E4B au format GGUF (Q4_0 recommandé), exécuté par le moteur de Catsy.")
                        Row(Modifier.padding(top = 10.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Pill("Importer", Icons.Outlined.FolderOpen) { pickModel.launch(arrayOf("*/*")) }
                            Pill("Télécharger", Icons.Outlined.Download) { showDownload = !showDownload }
                        }
                        AnimatedVisibility(showDownload, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
                            Column(Modifier.padding(top = 10.dp)) {
                                Field("URL du modèle", modelUrl, { modelUrl = it }, "https://huggingface.co/…/resolve/main/….gguf")
                                Field("Jeton Hugging Face (si protégé)", hfToken, { hfToken = it }, secret = true)
                                PrimaryButton("Télécharger", enabled = modelUrl.startsWith("https://") && progress == null) {
                                    scope.launch {
                                        progress = "Téléchargement du modèle" to 0f
                                        val r = runCatching { withContext(Dispatchers.IO) { download(modelUrl, hfToken, File(ctx.filesDir, "models/model.gguf")) { p -> progress = "Téléchargement du modèle" to p } } }
                                        progress = null
                                        r.onSuccess { localPath = it.path; dirty = true; showDownload = false }.onFailure { message = "Échec : ${it.message}" }
                                    }
                                }
                            }
                        }
                    } else {
                        Hint("Toute API compatible OpenAI : DeepSeek, OpenAI, OpenRouter, un serveur maison…")
                        Spacer(Modifier.height(10.dp))
                        Field("Adresse de l'API", url, { url = it; dirty = true }, "https://api.deepseek.com/v1")
                        Field("Modèle", model, { model = it; dirty = true }, "deepseek-chat")
                        Field("Clé API", key, { key = it; dirty = true }, secret = true)
                    }
                }

                // ---- guards -----------------------------------------------------
                Card(Icons.Outlined.Shield, "Instinct", "Un second regard, rapide, sur ce que Catsy fait.") {
                    Hint("Vérifie que les actions sensibles correspondent à ta demande, repère les injections dans ce qu'il lit, déclenche les automatismes.")
                    Spacer(Modifier.height(10.dp))
                    Field("Laya — adresse du serveur", decide, { decide = it; dirty = true }, "http://…")
                    Field("ou clé TypeSafe (Jev)", tsKey, { tsKey = it; dirty = true }, secret = true)
                }

                // ---- voice ------------------------------------------------------
                Card(Icons.Outlined.GraphicEq, "Voix", null, trailing = { Toggle(voiceOn) { voiceOn = it; st.voiceEnabled = it } }) {
                    VoicePacks.all.forEach { p ->
                        val installed = remember(progress) { VoicePacks.installed(ctx, p) }
                        val active = installed && voice == p.id
                        Row(
                            Modifier.fillMaxWidth().padding(vertical = 4.dp).clip(RoundedCornerShape(16.dp))
                                .background(if (active) Color(0x1A2DF7FF) else Color.Transparent)
                                .border(BorderStroke(1.dp, if (active) Ion.copy(alpha = 0.5f) else Color(0x14FFFFFF)), RoundedCornerShape(16.dp))
                                .clickable(enabled = installed) { voice = p.id; st.voice = p.id; Engine.speaker?.reload() }
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Dot(active)
                            Spacer(Modifier.width(12.dp))
                            Column(Modifier.weight(1f)) {
                                Text(p.name, color = Ink, fontSize = 15.sp)
                                Text(if (installed) "installée" else "${p.sizeMb} Mo", color = InkDim, fontSize = 12.sp)
                            }
                            if (!installed) Pill("Installer", Icons.Outlined.Download, enabled = progress == null) {
                                scope.launch {
                                    progress = p.name to 0f
                                    val r = runCatching { withContext(Dispatchers.IO) { VoicePacks.install(ctx, p) { f -> progress = p.name to f } } }
                                    progress = null
                                    r.onSuccess { voice = p.id; st.voice = p.id; Engine.speaker?.reload() }.onFailure { message = "Voix : ${it.message}" }
                                }
                            }
                        }
                    }
                    Hint("Sans voix installée, Catsy utilise la synthèse du téléphone.")
                }

                // ---- access -----------------------------------------------------
                Card(Icons.Outlined.TouchApp, "Accès", "Ce que Catsy peut toucher.") {
                    val a11yOn = remember(tick) { A11y.instance != null }
                    val notifOn = remember(tick) { notifAccess(ctx) }
                    AccessRow("Contrôle de l'écran", "Utiliser les applis à ta place", a11yOn) {
                        ctx.startActivity(Intent(AndroidSettings.ACTION_ACCESSIBILITY_SETTINGS)); tick++
                    }
                    AccessRow("Notifications", "Lire, répondre, piloter la musique", notifOn) {
                        ctx.startActivity(Intent(AndroidSettings.ACTION_NOTIFICATION_LISTENER_SETTINGS)); tick++
                    }
                    Spacer(Modifier.height(12.dp))
                    val missing = remember(tick) { PERMS.filter { ContextCompat.checkSelfPermission(ctx, it.second) != PackageManager.PERMISSION_GRANTED } }
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        PERMS.forEach { (label, perm) ->
                            val granted = missing.none { it.second == perm }
                            Text(
                                label,
                                Modifier.clip(CircleShape)
                                    .background(if (granted) Color(0x1A2DF7FF) else Color.Transparent)
                                    .border(BorderStroke(1.dp, if (granted) Ion.copy(alpha = 0.45f) else Color(0x22FFFFFF)), CircleShape)
                                    .clickable(enabled = !granted) { ask.launch(arrayOf(perm)) }
                                    .padding(horizontal = 12.dp, vertical = 7.dp),
                                color = if (granted) Ink else InkDim, fontSize = 13.sp,
                            )
                        }
                    }
                    if (missing.isNotEmpty()) {
                        Spacer(Modifier.height(12.dp))
                        Pill("Tout autoriser", null) { ask.launch(missing.map { it.second }.toTypedArray()) }
                    }
                }
                Spacer(Modifier.height(24.dp))
            }

            AnimatedVisibility(dirty, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
                Box(Modifier.padding(16.dp)) {
                    PrimaryButton("Enregistrer et réveiller Catsy") {
                        st.prefer = prefer; st.localModelPath = localPath.ifEmpty { null }
                        st.onlineUrl = url; st.onlineModel = model; st.onlineApiKey = key
                        st.decideUrl = decide; st.typesafeKey = tsKey
                        Engine.restart(ctx)
                        onBack()
                    }
                }
            }
        }
    }
}

private fun modelLabel(path: String): String {
    val f = File(path)
    val gb = if (f.exists()) " · %.1f Go".format(f.length() / 1e9) else ""
    return f.nameWithoutExtension.removeSuffix("-it").replace('-', ' ') + gb
}

// ---- building blocks --------------------------------------------------------

@Composable
private fun Card(icon: ImageVector, title: String, subtitle: String?, trailing: (@Composable () -> Unit)? = null, content: @Composable ColumnScope.() -> Unit) {
    Column(
        Modifier.fillMaxWidth().padding(vertical = 8.dp).clip(RoundedCornerShape(26.dp))
            .background(CardBg)
            .border(BorderStroke(1.dp, Brush.verticalGradient(listOf(Color(0x40BFE8FF), Color(0x0ABFE8FF)))), RoundedCornerShape(26.dp))
            .padding(18.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(34.dp).clip(CircleShape).background(Brush.linearGradient(listOf(Color(0x332DF7FF), Color(0x338B5CFF)))), contentAlignment = Alignment.Center) {
                Icon(icon, null, Modifier.size(18.dp), tint = Ion)
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(title, color = Ink, fontSize = 18.sp, fontWeight = FontWeight.Normal)
                if (subtitle != null) Text(subtitle, color = InkDim, fontSize = 12.sp)
            }
            trailing?.invoke()
        }
        Spacer(Modifier.height(16.dp))
        content()
    }
}

@Composable
private fun Choice(modifier: Modifier, selected: Boolean, icon: ImageVector, title: String, detail: String, onClick: () -> Unit) {
    val edge by animateColorAsState(if (selected) Ion else Color(0x22FFFFFF), label = "edge")
    Column(
        modifier.clip(RoundedCornerShape(20.dp))
            .background(if (selected) Brush.linearGradient(listOf(Color(0x262DF7FF), Color(0x1A8B5CFF))) else SolidColor(Color(0x08FFFFFF)))
            .border(BorderStroke(if (selected) 1.5.dp else 1.dp, edge), RoundedCornerShape(20.dp))
            .clickable(onClick = onClick).padding(14.dp),
    ) {
        Icon(icon, null, tint = if (selected) Ion else InkDim)
        Spacer(Modifier.height(10.dp))
        Text(title, color = Ink, fontSize = 15.sp)
        Text(detail, color = InkDim, fontSize = 11.sp, maxLines = 2)
    }
}

@Composable
private fun Field(label: String, value: String, onChange: (String) -> Unit, placeholder: String = "", secret: Boolean = false) {
    var focused by remember { mutableStateOf(false) }
    val edge by animateColorAsState(if (focused) Ion.copy(alpha = 0.8f) else Color(0x22FFFFFF), label = "f")
    Column(Modifier.padding(vertical = 5.dp)) {
        Text(label, color = InkDim, fontSize = 12.sp, modifier = Modifier.padding(start = 4.dp, bottom = 5.dp))
        BasicTextField(
            value, onChange,
            Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(FieldBg)
                .border(BorderStroke(1.dp, edge), RoundedCornerShape(14.dp))
                .onFocusChanged { focused = it.isFocused }
                .padding(horizontal = 14.dp, vertical = 13.dp),
            textStyle = TextStyle(color = Ink, fontSize = 15.sp), cursorBrush = SolidColor(Ion), singleLine = true,
            visualTransformation = if (secret) PasswordVisualTransformation() else VisualTransformation.None,
            decorationBox = { inner -> if (value.isEmpty() && placeholder.isNotEmpty()) Text(placeholder, color = Color(0x55C9DCF5), fontSize = 15.sp, maxLines = 1); inner() },
        )
    }
}

@Composable
private fun Hint(text: String) = Text(text, color = InkDim, fontSize = 13.sp, lineHeight = 18.sp)

@Composable
private fun Pill(label: String, icon: ImageVector?, enabled: Boolean = true, onClick: () -> Unit) {
    Row(
        Modifier.clip(CircleShape).border(BorderStroke(1.dp, Brush.horizontalGradient(listOf(Ion.copy(alpha = 0.7f), Violet.copy(alpha = 0.7f)))), CircleShape)
            .clickable(enabled = enabled, onClick = onClick).padding(horizontal = 14.dp, vertical = 8.dp).alpha(if (enabled) 1f else 0.4f),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) { Icon(icon, null, Modifier.size(16.dp), tint = Ion); Spacer(Modifier.width(6.dp)) }
        Text(label, color = Ink, fontSize = 13.sp)
    }
}

@Composable
private fun PrimaryButton(label: String, enabled: Boolean = true, onClick: () -> Unit) {
    Text(
        label,
        Modifier.fillMaxWidth().padding(top = 6.dp).clip(CircleShape).background(Accent).alpha(if (enabled) 1f else 0.4f)
            .clickable(enabled = enabled, onClick = onClick).padding(vertical = 16.dp),
        color = Color.White, fontSize = 15.sp, fontWeight = FontWeight.Medium, textAlign = TextAlign.Center, letterSpacing = 0.5.sp,
    )
}

@Composable
private fun Toggle(on: Boolean, onChange: (Boolean) -> Unit) {
    val track by animateColorAsState(if (on) Color(0x552DF7FF) else Color(0x22FFFFFF), label = "t")
    Box(
        Modifier.size(width = 50.dp, height = 28.dp).clip(CircleShape).background(track)
            .border(BorderStroke(1.dp, if (on) Ion.copy(alpha = 0.6f) else Color(0x22FFFFFF)), CircleShape)
            .clickable { onChange(!on) }.padding(3.dp),
        contentAlignment = if (on) Alignment.CenterEnd else Alignment.CenterStart,
    ) {
        Box(Modifier.size(22.dp).clip(CircleShape).background(if (on) Ion else InkDim))
    }
}

@Composable
private fun Dot(on: Boolean) {
    Box(
        Modifier.size(10.dp).clip(CircleShape)
            .background(if (on) Brush.radialGradient(listOf(Color.White, Ion)) else SolidColor(Color(0x33FFFFFF))),
    )
}

@Composable
private fun AccessRow(title: String, why: String, on: Boolean, open: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 7.dp), verticalAlignment = Alignment.CenterVertically) {
        Dot(on)
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(title, color = Ink, fontSize = 15.sp)
            Text(why, color = InkDim, fontSize = 12.sp)
        }
        if (on) Text("actif", color = Ion, fontSize = 12.sp, letterSpacing = 1.sp)
        else Pill("Activer", null, onClick = open)
    }
}

@Composable
private fun ProgressCard(what: String, p: Float) {
    Column(Modifier.fillMaxWidth().padding(vertical = 8.dp).clip(RoundedCornerShape(20.dp)).background(CardBg).padding(16.dp)) {
        Row {
            Text(what, color = Ink, fontSize = 14.sp, modifier = Modifier.weight(1f))
            Text("${(p * 100).toInt()} %", color = Ion, fontSize = 14.sp)
        }
        Spacer(Modifier.height(10.dp))
        Box(Modifier.fillMaxWidth().height(3.dp).clip(CircleShape).background(Color(0x22FFFFFF))) {
            Box(Modifier.fillMaxWidth(p.coerceIn(0f, 1f)).height(3.dp).background(Accent))
        }
    }
}

private fun notifAccess(ctx: Context): Boolean {
    val flat = AndroidSettings.Secure.getString(ctx.contentResolver, "enabled_notification_listeners") ?: return false
    return flat.split(":").any { ComponentName.unflattenFromString(it)?.packageName == ctx.packageName }
}

private fun download(url: String, token: String, dest: File, progress: (Float) -> Unit): File {
    dest.parentFile?.mkdirs()
    val tmp = File(dest.path + ".part")
    val conn = java.net.URL(url).openConnection() as java.net.HttpURLConnection
    if (token.isNotBlank()) conn.setRequestProperty("Authorization", "Bearer $token")
    conn.instanceFollowRedirects = true
    if (conn.responseCode !in 200..299) error("HTTP ${conn.responseCode}")
    val total = conn.contentLengthLong.coerceAtLeast(1)
    var read = 0L
    conn.inputStream.use { i ->
        tmp.outputStream().use { o ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = i.read(buf); if (n < 0) break
                o.write(buf, 0, n); read += n
                progress(read.toFloat() / total)
            }
        }
    }
    tmp.renameTo(dest)
    return dest
}
