package ai.catsy.voice

import ai.catsy.engine.Settings
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.speech.tts.TextToSpeech
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.util.Locale
import java.util.concurrent.LinkedBlockingQueue
import kotlin.concurrent.thread
import kotlin.math.sqrt

/**
 * Catsy's voice. Streamed reply text is cut into sentences as it arrives, so
 * speech starts after the first sentence instead of the whole answer. Neural
 * on-device TTS (sherpa-onnx: Piper or Kokoro voice pack) when installed,
 * Android's system TTS otherwise. [level] (0..1) drives the cat's mouth.
 */
class Speaker(private val ctx: Context) {
    private val settings = Settings(ctx)
    private val queue = LinkedBlockingQueue<Pair<Int, String>>()
    /** Synthesized audio waiting to play: synthesis of the next chunk overlaps playback of this one. */
    private val audio = LinkedBlockingQueue<Triple<Int, FloatArray, Int>>()
    @Volatile private var replyStarted = false
    @Volatile private var generation = 0
    private val pending = StringBuilder()

    private val _level = MutableStateFlow(0f)
    val level: StateFlow<Float> = _level
    private val _speaking = MutableStateFlow(false)
    val speaking: StateFlow<Boolean> = _speaking

    private var neural: OfflineTts? = null
    private var speakerId = 0
    private var speed = 1.0f
    private var track: AudioTrack? = null
    private var system: TextToSpeech? = null

    init {
        thread(name = "catsy-voice", isDaemon = true) { loop() }
        thread(name = "catsy-voice-out", isDaemon = true) { playLoop() }
    }

    /** (Re)load the configured voice pack; falls back to system TTS. */
    @Synchronized
    fun reload() {
        neural?.release()
        neural = null
        val pack = settings.voice?.let { VoicePacks.find(it) } ?: return Unit.also { Log.i("Catsy", "voice: none selected (${settings.voice}), using system TTS") }
        val dir = File(VoicePacks.root(ctx), pack.dir)
        if (!dir.exists()) return Unit.also { Log.w("Catsy", "voice: ${pack.id} not installed at $dir") }
        val t0 = System.currentTimeMillis()
        try {
            val model = if (pack.kokoro) {
                OfflineTtsModelConfig(
                    kokoro = OfflineTtsKokoroModelConfig(
                        model = File(dir, "model.int8.onnx").takeIf { it.exists() }?.path ?: File(dir, "model.onnx").path,
                        voices = File(dir, "voices.bin").path,
                        tokens = File(dir, "tokens.txt").path,
                        dataDir = File(dir, "espeak-ng-data").path,
                        // sherpa needs the lexicons loaded; `lang` picks the espeak-ng
                        // voice for words outside them (French goes through espeak).
                        lexicon = listOf("lexicon-us-en.txt", "lexicon-zh.txt").map { File(dir, it) }.filter { it.exists() }.joinToString(",") { it.path },
                        dictDir = File(dir, "dict").path,
                        lang = pack.lang,
                    ),
                    numThreads = 4,
                )
            } else {
                val onnx = dir.listFiles()?.firstOrNull { it.name.endsWith(".onnx") } ?: return
                OfflineTtsModelConfig(
                    vits = OfflineTtsVitsModelConfig(model = onnx.path, tokens = File(dir, "tokens.txt").path, dataDir = File(dir, "espeak-ng-data").path),
                    numThreads = 2,
                )
            }
            neural = OfflineTts(config = OfflineTtsConfig(model = model))
            speakerId = pack.speaker
            speed = pack.speed
            Log.i("Catsy", "voice: ${pack.id} loaded in ${System.currentTimeMillis() - t0} ms")
        } catch (e: Throwable) {
            Log.e("Catsy", "voice pack failed to load", e)
        }
    }

    private fun systemTts(): TextToSpeech {
        system?.let { return it }
        return TextToSpeech(ctx) {}.also { it.language = Locale.getDefault(); it.setPitch(1.0f); system = it }
    }

    /** Feed streamed text; complete sentences are queued for speech. */
    fun feed(delta: String) {
        if (!settings.voiceEnabled) return
        synchronized(pending) {
            pending.append(delta)
            while (true) {
                // the first words of a reply go out at the first clause break, so the voice starts sooner
                val m = SENTENCE_END.find(pending)
                    ?: (if (!replyStarted) CLAUSE_END.findAll(pending).firstOrNull { it.range.first >= 12 } else null)
                    ?: break
                replyStarted = true
                val end = m.range.last + 1
                enqueue(pending.substring(0, end))
                pending.delete(0, end)
            }
        }
    }

    /** End of a message: speak what's left. */
    fun flush() = synchronized(pending) {
        if (pending.isNotBlank()) enqueue(pending.toString())
        pending.clear()
        replyStarted = false
    }

    fun say(text: String) {
        if (settings.voiceEnabled) enqueue(text)
    }

    /** Barge-in: stop talking now and drop everything queued. */
    fun stop() {
        generation++
        synchronized(pending) { pending.clear() }
        queue.clear()
        audio.clear()
        replyStarted = false
        runCatching { track?.pause(); track?.flush() }
        system?.stop()
        _level.value = 0f
        _speaking.value = false
    }

    private fun enqueue(text: String) {
        val clean = speakable(text)
        if (clean.isNotBlank()) queue.put(generation to clean)
    }

    /** Text → audio. Neural voices synthesize here and hand audio to [playLoop]. */
    private fun loop() {
        while (true) {
            val (gen, text) = queue.take()
            if (gen != generation) continue
            _speaking.value = true
            try {
                val tts = synchronized(this) { neural }
                if (tts != null) synthesize(tts, text, gen) else speakSystem(text)
            } catch (e: Throwable) {
                Log.w("Catsy", "tts failed", e)
            }
            if (tts() == null && queue.isEmpty()) idle()
        }
    }

    private fun tts() = synchronized(this) { neural }

    private fun idle() {
        _speaking.value = false
        _level.value = 0f
    }

    private fun synthesize(tts: OfflineTts, text: String, gen: Int) {
        val t0 = System.currentTimeMillis()
        val out = tts.generateWithCallback(text, speakerId, speed, TtsCallback { if (gen == generation) 1 else 0 })
        if (gen != generation) return
        Log.i("Catsy", "voice: ${text.length} chars synthesized in ${System.currentTimeMillis() - t0} ms (${out.samples.size * 1000 / out.sampleRate} ms of audio)")
        audio.put(Triple(gen, out.samples, out.sampleRate))
    }

    /** Audio → speaker, while the next chunk is being synthesized. */
    private fun playLoop() {
        while (true) {
            val (gen, samples, rate) = audio.take()
            if (gen != generation) { if (audio.isEmpty() && queue.isEmpty()) idle(); continue }
            _speaking.value = true
            try {
                play(samples, rate, gen)
            } catch (e: Throwable) {
                Log.w("Catsy", "playback failed", e)
            }
            if (audio.isEmpty() && queue.isEmpty()) idle()
        }
    }

    private fun play(samples: FloatArray, rate: Int, gen: Int) {
        val t = track?.takeIf { it.sampleRate == rate } ?: AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(rate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT) * 4)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build().also { track?.release(); track = it }
        t.play()
        // write in small chunks so the waves follow the voice
        var i = 0
        val chunk = rate / 30
        while (i < samples.size && gen == generation) {
            val n = minOf(chunk, samples.size - i)
            var sum = 0f
            for (k in i until i + n) sum += samples[k] * samples[k]
            _level.value = (sqrt(sum / n) * 5f).coerceIn(0f, 1f)
            t.write(samples, i, n, AudioTrack.WRITE_BLOCKING)
            i += n
        }
        _level.value = 0f
    }

    private fun speakSystem(text: String) {
        val tts = systemTts()
        val id = "u${System.nanoTime()}"
        tts.speak(text, TextToSpeech.QUEUE_ADD, null, id)
        // no audio level from system TTS: approximate a talking mouth
        val start = System.currentTimeMillis()
        val est = 400L + text.length * 60L
        while (System.currentTimeMillis() - start < est && tts.isSpeaking || System.currentTimeMillis() - start < 300) {
            _level.value = 0.5f + 0.4f * kotlin.math.sin(System.currentTimeMillis() / 70.0).toFloat()
            Thread.sleep(33)
            if (queue.isNotEmpty() && queue.peek()?.first != generation) break
        }
        _level.value = 0f
    }

    companion object {
        private val SENTENCE_END = Regex("""[.!?…。！？]+["»)]?\s|\n+""")
        private val CLAUSE_END = Regex("""[,;:—]\s""")
        private val EMOJI = Regex("""[\x{1F000}-\x{1FAFF}\x{2600}-\x{27BF}\x{FE0F}\x{200D}]""")

        /** What a voice should actually say: no emoji, markdown or URLs. */
        fun speakable(s: String) = s
            .replace(EMOJI, "")
            .replace(Regex("""https?://\S+"""), "")
            .replace(Regex("""[*_`#>\[\]]"""), "")
            .replace(Regex("""\s+"""), " ")
            .trim()
    }
}
