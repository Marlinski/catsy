package ai.catsy.voice

import android.content.Context
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Downloadable on-device voices (sherpa-onnx builds of Kokoro / Piper).
 * Kokoro v1.0 is the quality pick: one 132 MB download gives both a natural
 * French voice (ff_siwis) and its best English voice (af_heart). Piper voices
 * are smaller and faster fallbacks.
 */
data class VoicePack(
    val id: String, val name: String, val lang: String, val dir: String, val sizeMb: Int,
    val kokoro: Boolean = false, val speaker: Int = 0, val speed: Float = 1.0f,
) {
    val url get() = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$dir.tar.bz2"
}

object VoicePacks {
    private const val KOKORO = "kokoro-int8-multi-lang-v1_0"
    val all = listOf(
        VoicePack("kokoro-fr", "Kokoro · français", "fr", KOKORO, 132, kokoro = true, speaker = 30),
        VoicePack("kokoro-en", "Kokoro · English", "en-us", KOKORO, 132, kokoro = true, speaker = 3),
        VoicePack("fr-siwis", "Piper Siwis · français, léger", "fr", "vits-piper-fr_FR-siwis-medium", 67, speed = 1.05f),
        VoicePack("fr-tom", "Piper Tom · français, voix grave", "fr", "vits-piper-fr_FR-tom-medium", 67, speed = 1.05f),
    )

    fun find(id: String) = all.firstOrNull { it.id == id }

    fun root(ctx: Context) = File(ctx.filesDir, "voices").also { it.mkdirs() }

    fun installed(ctx: Context, p: VoicePack) = File(root(ctx), p.dir).isDirectory

    /** Download + extract; [progress] gets 0..1. Blocking: call off the main thread. */
    fun install(ctx: Context, p: VoicePack, progress: (Float) -> Unit) {
        val root = root(ctx)
        val tmp = File(root, "${p.dir}.part")
        val conn = URL(p.url).openConnection() as HttpURLConnection
        conn.instanceFollowRedirects = true
        val total = conn.contentLengthLong.coerceAtLeast(1)
        var read = 0L
        conn.inputStream.use { input ->
            tmp.outputStream().use { out ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    out.write(buf, 0, n)
                    read += n
                    progress(0.9f * read / total)
                }
            }
        }
        val canonicalRoot = root.canonicalPath + File.separator
        TarArchiveInputStream(BZip2CompressorInputStream(BufferedInputStream(tmp.inputStream()))).use { tar ->
            while (true) {
                val e = tar.nextEntry ?: break
                val f = File(root, e.name)
                if (!f.canonicalPath.startsWith(canonicalRoot)) continue // no path traversal
                if (e.isDirectory) f.mkdirs() else {
                    f.parentFile?.mkdirs()
                    f.outputStream().use { tar.copyTo(it) }
                }
            }
        }
        tmp.delete()
        progress(1f)
    }
}
