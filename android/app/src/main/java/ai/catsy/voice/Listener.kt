package ai.catsy.voice

import ai.catsy.engine.Engine
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.util.Locale
import kotlin.concurrent.thread

/**
 * Speech in, fully on-device: the microphone feeds Silero VAD, which finds
 * where you start and stop talking; the utterance is transcribed by Whisper
 * (French and English, language detected). Starting to talk while Catsy
 * speaks cuts it off. Nothing leaves the phone.
 *
 * Without the speech models installed it falls back to Android's recognizer.
 */
class Listener(private val ctx: Context) {
    @Volatile private var active = false
    @Volatile private var discard = false
    private var worker: Thread? = null
    private var fallback: SpeechRecognizer? = null

    fun start() {
        Engine.speaker?.stop()
        if (!SpeechModels.installed(ctx)) return startFallback()
        if (active) return
        active = true
        discard = false
        Engine.setListening(true)
        // load Whisper while the user talks, not after
        thread(name = "catsy-ear-warmup", isDaemon = true) { runCatching { Ears.native(ctx) ?: Ears.recognizer(ctx) } }
        worker = thread(name = "catsy-ear", isDaemon = true) {
            try {
                listen()
            } catch (e: Throwable) {
                Log.e("Catsy", "listening failed", e)
            } finally {
                active = false
                Engine.setListening(false)
            }
        }
    }

    fun stop() {
        active = false
        fallback?.stopListening()
    }

    /** Finger lifted too soon: stop and throw the recording away. */
    fun cancel() {
        discard = true
        stop()
    }

    fun release() {
        stop()
        fallback?.destroy()
        fallback = null
    }

    /** Microphone loudness 0..1 while recording, for the UI. */
    val level = kotlinx.coroutines.flow.MutableStateFlow(0f)

    /**
     * Push-to-talk, transcribed while you talk: Silero VAD cuts the speech at
     * each short pause and every finished piece goes to Whisper right away on
     * its own thread, so the text builds up live. On release only the last
     * fragment is left to decode. A press without speech sends nothing.
     */
    @SuppressLint("MissingPermission") // checked by the caller before start()
    private fun listen() {
        val rate = 16_000
        val vad = Ears.vad(ctx)
        vad.reset()
        val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT, maxOf(minBuf, rate))
        val window = FloatArray(512)
        val decoder = java.util.concurrent.Executors.newSingleThreadExecutor { Thread(it, "catsy-ear-decode").apply { isDaemon = true } }
        val parts = java.util.Collections.synchronizedList(mutableListOf<java.util.concurrent.Future<String>>())
        var spoken = 0f
        fun drain() {
            while (!vad.empty()) {
                val seg = vad.front().samples
                vad.pop()
                spoken += seg.size / rate.toFloat()
                parts += decoder.submit<String> {
                    val t = transcribe(seg, rate)
                    if (active && !discard) Engine.setListening(true, partial(parts)) // live text while still holding
                    t
                }
            }
        }
        val started = System.currentTimeMillis()
        rec.startRecording()
        try {
            while (active && System.currentTimeMillis() - started < 60_000) {
                var n = 0
                while (n < window.size && active) n += rec.read(window, n, window.size - n, AudioRecord.READ_BLOCKING).coerceAtLeast(0)
                if (n < window.size) break
                var sum = 0f
                for (x in window) sum += x * x
                level.value = (kotlin.math.sqrt(sum / window.size) * 8f).coerceIn(0f, 1f)
                vad.acceptWaveform(window)
                drain()
            }
        } finally {
            rec.stop()
            rec.release()
            level.value = 0f
        }
        val released = System.currentTimeMillis()
        if (discard) return decoder.shutdownNow().let {}
        vad.flush()
        drain()
        decoder.shutdown()
        if (parts.isEmpty()) { Log.i("Catsy", "ears: no speech in ${(released - started) / 1000f} s"); return }
        Engine.setListening(true, partial(parts).ifEmpty { "…" })
        val text = parts.map { it.get() }.filter { it.isNotEmpty() }.joinToString(" ").trim()
        Log.i("Catsy", "ears: $spoken s of speech in ${parts.size} pieces, text ready ${System.currentTimeMillis() - released} ms after release: $text")
        if (text.isNotEmpty() && !Hallucination.matches(text)) Engine.say(text)
    }

    private fun partial(parts: List<java.util.concurrent.Future<String>>) =
        synchronized(parts) { parts.filter { it.isDone }.joinToString(" ") { runCatching { it.get() }.getOrDefault("") }.trim() }

    private fun transcribe(samples: FloatArray, rate: Int): String {
        Ears.native(ctx)?.let { stt ->
            val pcm = java.nio.ByteBuffer.allocate(samples.size * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            for (v in samples) pcm.putShort((v.coerceIn(-1f, 1f) * 32767).toInt().toShort())
            val t = runCatching { stt.transcribe(pcm.array(), null) }.getOrElse { Log.e("Catsy", "ears: native stt failed", it); "" }
            val clean = t.trim().trimStart('-', '–', ' ').trim()
            return if (Hallucination.matches(clean)) "" else clean
        }
        val asr = Ears.recognizer(ctx)
        val stream = asr.createStream()
        stream.acceptWaveform(samples, rate)
        asr.decode(stream)
        val r = asr.getResult(stream)
        stream.release()
        val t = r.text.trim().trimStart('-', '–', ' ').trim()
        return if (Hallucination.matches(t)) "" else t
    }

    // ---- fallback: the system recognizer ------------------------------------

    private fun startFallback() {
        val r = fallback ?: (
            if (SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)) SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx)
            else SpeechRecognizer.createSpeechRecognizer(ctx)
            ).also { r ->
            fallback = r
            r.setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(p: Bundle?) = Engine.setListening(true)
                override fun onBeginningOfSpeech() { Engine.speaker?.stop() }
                override fun onRmsChanged(rms: Float) {}
                override fun onBufferReceived(b: ByteArray?) {}
                override fun onEndOfSpeech() {}
                override fun onError(error: Int) = Engine.setListening(false)
                override fun onPartialResults(b: Bundle?) {
                    b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.let { Engine.setListening(true, it) }
                }
                override fun onResults(b: Bundle?) {
                    Engine.setListening(false)
                    b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.let { Engine.say(it) }
                }
                override fun onEvent(t: Int, b: Bundle?) {}
            })
        }
        r.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        })
    }
}

/** Whisper and VAD stay loaded once used: loading takes seconds, decoding doesn't. */
internal object Ears {
    private var vad: Vad? = null
    private var asr: OfflineRecognizer? = null

    @Synchronized
    fun vad(ctx: Context): Vad = vad ?: Vad(
        assetManager = null,
        config = VadModelConfig(
            sileroVadModelConfig = SileroVadModelConfig(
                model = SpeechModels.vad(ctx).path,
                threshold = 0.5f,
                minSilenceDuration = 0.35f, // a short pause closes a piece, which is transcribed right away
                minSpeechDuration = 0.25f,
                windowSize = 512,
                maxSpeechDuration = 30f,
            ),
            sampleRate = 16_000,
            numThreads = 1,
        ),
    ).also { vad = it }

    private var nativeStt: uniffi.catsy_ffi.SpeechToText? = null
    private var nativeTried = false

    /** Catsy's own Whisper, when its model is installed (preferred over sherpa's). */
    @Synchronized
    fun native(ctx: Context): uniffi.catsy_ffi.SpeechToText? {
        if (nativeTried) return nativeStt
        nativeTried = true
        val f = SpeechModels.nativeWhisper(ctx)
        if (!f.exists()) return null
        nativeStt = runCatching { uniffi.catsy_ffi.SpeechToText.open(f.path) }.onFailure { Log.e("Catsy", "ears: native whisper failed to load", it) }.getOrNull()
        return nativeStt
    }

    @Synchronized
    fun recognizer(ctx: Context): OfflineRecognizer = asr ?: run {
        val t0 = System.currentTimeMillis()
        val w = SpeechModels.whisper(ctx)
        OfflineRecognizer(
            assetManager = null,
            config = OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = 16_000, featureDim = 80),
                modelConfig = OfflineModelConfig(
                    whisper = OfflineWhisperModelConfig(encoder = w.encoder.path, decoder = w.decoder.path, language = "", task = "transcribe"),
                    tokens = w.tokens.path,
                    numThreads = 4,
                ),
            ),
        ).also { Log.i("Catsy", "ears: whisper loaded in ${System.currentTimeMillis() - t0} ms"); asr = it }
    }
}

/** Whisper's classic outputs on noise; never send those as messages. */
private object Hallucination {
    private val junk = setOf("sous-titres réalisés par la communauté d'amara.org", "merci d'avoir regardé", "thank you.", "thanks for watching!", "you")
    fun matches(t: String) = t.lowercase().trim().trimEnd('.', '!') in junk.map { it.trimEnd('.', '!') } || t.all { !it.isLetter() }
}

/** Where the on-device speech recognition models live. */
object SpeechModels {
    data class Whisper(val encoder: File, val decoder: File, val tokens: File)

    fun root(ctx: Context) = File(ctx.filesDir, "asr")
    fun vad(ctx: Context) = File(root(ctx), "silero_vad.onnx")
    fun nativeWhisper(ctx: Context) = File(root(ctx), "whisper-small-q8.gguf")

    fun whisper(ctx: Context): Whisper {
        val dir = root(ctx).listFiles()?.firstOrNull { it.isDirectory && it.name.contains("whisper") } ?: error("no whisper model")
        val files = dir.listFiles().orEmpty()
        fun pick(part: String) = files.filter { it.name.contains(part) }.let { c -> c.firstOrNull { it.name.contains("int8") } ?: c.first() }
        return Whisper(pick("encoder"), pick("decoder"), files.first { it.name.endsWith("tokens.txt") })
    }

    fun installed(ctx: Context) = vad(ctx).exists() && (nativeWhisper(ctx).exists() || runCatching { whisper(ctx) }.isSuccess)
}
