package ai.catsy.voice

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Dev benchmark of the speech stack, on fixed French sentences (no mic, nothing
 * private): TTS time and real-time factor, then Whisper on that same audio
 * (resampled to 16 kHz), with word error rate against the known text.
 * Audio is kept in files/bench/ so other engines run on identical input.
 * `adb shell am start -n ai.catsy/.MainActivity --es bench sherpa`
 */
object VoiceBench {
    val SENTENCES = listOf(
        "Il est dix heures quatorze.",
        "La batterie est à quatre-vingt-dix-sept pour cent, en charge.",
        "J'ai mis un minuteur de cinq minutes, je te préviens quand il sonne.",
        "Tu as trois nouveaux messages, dont un de ta banque qui confirme le virement de ce matin.",
        "Demain il fera beau à Paris, avec un maximum de dix-huit degrés et un peu de vent l'après-midi.",
    )
    /** How Whisper writes them (digits, symbols): the reference for word errors. */
    val WRITTEN = listOf(
        "Il est 10h14.",
        "La batterie est à 97% en charge.",
        "J'ai mis un minuteur de 5 minutes, je te préviens quand il sonne.",
        "Tu as 3 nouveaux messages, dont un de ta banque qui confirme le virement de ce matin.",
        "Demain il fera beau à Paris, avec un maximum de 18 degrés et un peu de vent l'après-midi.",
    )
    private const val TAG = "catsy-bench"
    private const val RUNS = 3

    fun run(ctx: Context, label: String) {
        val dir = File(ctx.filesDir, "bench").also { it.mkdirs() }
        val out = JSONObject().put("engine", label)
        val voices = File(VoicePacks.root(ctx), "kokoro-int8-multi-lang-v1_0")
        // ---- TTS ----
        var t0 = System.nanoTime()
        val tts = OfflineTts(config = OfflineTtsConfig(model = OfflineTtsModelConfig(
            kokoro = OfflineTtsKokoroModelConfig(
                model = File(voices, "model.int8.onnx").path, voices = File(voices, "voices.bin").path,
                tokens = File(voices, "tokens.txt").path, dataDir = File(voices, "espeak-ng-data").path,
                lexicon = listOf("lexicon-us-en.txt", "lexicon-zh.txt").map { File(voices, it).path }.joinToString(","),
                dictDir = File(voices, "dict").path, lang = "fr",
            ),
            numThreads = 4,
        )))
        out.put("tts_load_ms", ms(t0))
        val ttsRows = JSONArray()
        val clips = mutableListOf<FloatArray>()
        tts.generate(SENTENCES[0], 30, 1.0f) // warm-up
        for ((i, s) in SENTENCES.withIndex()) {
            val times = mutableListOf<Double>()
            var audio: FloatArray? = null
            var rate = 24_000
            repeat(RUNS) {
                t0 = System.nanoTime()
                val g = tts.generate(s, 30, 1.0f)
                times += ms(t0)
                audio = g.samples; rate = g.sampleRate
            }
            val secs = audio!!.size / rate.toDouble()
            val med = times.sorted()[RUNS / 2]
            ttsRows.put(JSONObject().put("text", s).put("ms", med).put("audio_s", secs).put("rtf", med / 1000 / secs))
            Log.i(TAG, "tts[$i] %.0f ms for %.2f s of audio (RTF %.3f)".format(med, secs, med / 1000 / secs))
            val pcm16k = resample(audio!!, rate, 16_000)
            clips += pcm16k
            writeWav(File(dir, "s$i.wav"), pcm16k, 16_000)
        }
        tts.release()
        out.put("tts", ttsRows)
        // ---- STT ----
        t0 = System.nanoTime()
        val native = if (label == "native") Ears.native(ctx) ?: error("native whisper not installed") else null
        val asr = if (native == null) Ears.recognizer(ctx) else null
        out.put("stt_load_ms", ms(t0))
        fun transcribe(x: FloatArray): String {
            if (native != null) {
                val pcm = ByteBuffer.allocate(x.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                for (v in x) pcm.putShort((v.coerceIn(-1f, 1f) * 32767).toInt().toShort())
                return native.transcribe(pcm.array(), null)
            }
            val st = asr!!.createStream(); st.acceptWaveform(x, 16_000); asr.decode(st)
            val r = asr.getResult(st).text.trim(); st.release(); return r
        }
        transcribe(clips[0]) // warm-up
        val sttRows = JSONArray()
        var errs = 0; var words = 0
        for ((i, x) in clips.withIndex()) {
            val times = mutableListOf<Double>()
            var text = ""
            repeat(RUNS) { t0 = System.nanoTime(); text = transcribe(x); times += ms(t0) }
            val med = times.sorted()[RUNS / 2]
            val ref = norm(WRITTEN[i]); val hyp = norm(text)
            val e = editDistance(ref, hyp)
            errs += e; words += ref.size
            sttRows.put(JSONObject().put("ref", SENTENCES[i]).put("hyp", text).put("ms", med).put("audio_s", x.size / 16000.0).put("word_errors", e))
            Log.i(TAG, "stt[$i] %.0f ms for %.2f s: \"%s\" (%d errors)".format(med, x.size / 16000.0, text, e))
        }
        out.put("stt", sttRows).put("wer", errs.toDouble() / words)
        Log.i(TAG, "summary $label: ${out.toString().take(400)}")
        File(dir, "$label.json").writeText(out.toString(2))
        Log.i(TAG, "done $label: WER %.3f".format(errs.toDouble() / words))
    }

    private fun ms(t0: Long) = (System.nanoTime() - t0) / 1e6

    fun resample(x: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to) return x
        val n = (x.size.toLong() * to / from).toInt()
        return FloatArray(n) { i ->
            val p = i.toDouble() * from / to
            val a = p.toInt().coerceAtMost(x.size - 1); val b = (a + 1).coerceAtMost(x.size - 1)
            val f = (p - a).toFloat()
            x[a] * (1 - f) + x[b] * f
        }
    }

    fun norm(s: String) = s.lowercase().replace(Regex("[^\\p{L}\\p{N}' -]"), " ").replace("-", " ").split(Regex("\\s+")).filter { it.isNotBlank() }

    fun editDistance(a: List<String>, b: List<String>): Int {
        val d = Array(a.size + 1) { IntArray(b.size + 1) }
        for (i in 0..a.size) d[i][0] = i
        for (j in 0..b.size) d[0][j] = j
        for (i in 1..a.size) for (j in 1..b.size)
            d[i][j] = minOf(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
        return d[a.size][b.size]
    }

    fun writeWav(f: File, x: FloatArray, rate: Int) {
        val data = ByteBuffer.allocate(x.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (v in x) data.putShort((v.coerceIn(-1f, 1f) * 32767).toInt().toShort())
        val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        h.put("RIFF".toByteArray()).putInt(36 + x.size * 2).put("WAVE".toByteArray()).put("fmt ".toByteArray())
            .putInt(16).putShort(1).putShort(1).putInt(rate).putInt(rate * 2).putShort(2).putShort(16)
            .put("data".toByteArray()).putInt(x.size * 2)
        RandomAccessFile(f, "rw").use { it.setLength(0); it.write(h.array()); it.write(data.array()) }
    }
}
