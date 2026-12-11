package ai.catsy.ui

import ai.catsy.engine.Line
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * The whole conversation, sliding in from the left over the field. Catsy's
 * lines are plain light text; the user's sit in faint glass bubbles.
 */
@Composable
fun HistoryPanel(lines: List<Line>, onClose: () -> Unit) {
    val list = rememberLazyListState()
    LaunchedEffect(lines.size) { if (lines.isNotEmpty()) list.scrollToItem(lines.size - 1) }
    Box(Modifier.fillMaxSize()) {
        // scrim: tapping outside closes
        Box(
            Modifier.fillMaxSize().background(Color(0x99020208))
                .clickable(remember { MutableInteractionSource() }, indication = null, onClick = onClose),
        )
        Column(
            Modifier.fillMaxHeight().fillMaxWidth(0.9f)
                .background(Brush.horizontalGradient(listOf(Color(0xF205050F), Color(0xE80A0A1C))))
                .border(BorderStroke(1.dp, Brush.verticalGradient(listOf(Color(0x332DF7FF), Color(0x118B5CFF)))), RoundedCornerShape(topEnd = 0.dp))
                .clickable(remember { MutableInteractionSource() }, indication = null) {}
                .safeDrawingPadding(),
        ) {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, top = 4.dp, end = 20.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onClose) { Icon(Icons.AutoMirrored.Filled.ArrowBack, "Fermer", tint = InkDim) }
                Text("Conversation", color = Ink, fontSize = 22.sp, fontWeight = FontWeight.Light)
            }
            if (lines.isEmpty()) {
                Text("Rien encore. Maintiens l'orbe pour parler.", Modifier.padding(24.dp), color = InkDim, fontSize = 14.sp)
            }
            LazyColumn(
                Modifier.fillMaxSize().padding(horizontal = 16.dp),
                state = list,
                verticalArrangement = Arrangement.spacedBy(10.dp),
                contentPadding = androidx.compose.foundation.layout.PaddingValues(vertical = 16.dp),
            ) {
                itemsIndexed(lines) { _, l ->
                    if (l.fromUser) {
                        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                            Text(
                                l.text,
                                Modifier.widthIn(max = 280.dp).background(Color(0x1AFFFFFF), RoundedCornerShape(18.dp, 18.dp, 4.dp, 18.dp))
                                    .border(BorderStroke(1.dp, Color(0x22BFE8FF)), RoundedCornerShape(18.dp, 18.dp, 4.dp, 18.dp))
                                    .padding(horizontal = 14.dp, vertical = 10.dp),
                                color = Ink, fontSize = 15.sp, lineHeight = 21.sp,
                            )
                        }
                    } else {
                        Row(verticalAlignment = Alignment.Top) {
                            Box(Modifier.padding(top = 7.dp).background(Brush.radialGradient(listOf(Color.White, Ion)), RoundedCornerShape(50)).padding(3.dp))
                            Spacer(Modifier.padding(start = 10.dp))
                            Text(l.text, color = Ink, fontSize = 15.sp, lineHeight = 22.sp, fontWeight = FontWeight.Light)
                        }
                    }
                }
            }
        }
    }
}
