package ai.catsy.entity

/**
 * The entity is a living field of light: waves crossing the screen. Every
 * emotion is a set of physical parameters of that field, never a face.
 * Presets blend continuously, so feelings flow into each other.
 */
data class Field(
    val c1: Int,              // core colour of the waves
    val c2: Int,              // secondary colour (blends across ribbons)
    val c3: Int,              // ion colour: sparks, crests, highlights
    val energy: Float = 0.5f, // wave amplitude
    val speed: Float = 0.5f,  // flow speed
    val freq: Float = 3f,     // spatial frequency (calm = long waves)
    val chaos: Float = 0.3f,  // turbulence / domain warp
    val coherence: Float = 0.6f, // 1 = crisp aligned bands, 0 = diffuse
    val glow: Float = 1f,     // overall luminosity
    val y: Float = 0.55f,     // where the field lives (0 top .. 1 bottom)
    val spread: Float = 0.5f, // vertical extent
    val sparks: Float = 0.3f, // ion density
    val pulse: Float = 0.25f, // breathing rate (Hz)
)

private fun rgb(hex: Long) = (0xFF000000 or hex).toInt()

object Fields {
    private val CYAN = rgb(0x2DF7FF); private val VIOLET = rgb(0x8B5CFF); private val INDIGO = rgb(0x3A2BD9)
    private val MAGENTA = rgb(0xFF3DCB); private val ROSE = rgb(0xFF7AB6); private val GOLD = rgb(0xFFD36E)
    private val WHITE = rgb(0xE8FBFF); private val TEAL = rgb(0x19D3B5); private val PLASMA = rgb(0x6E8BFF)
    private val EMBER = rgb(0xFF5A3D); private val STEEL = rgb(0x5D6B8A); private val DEEP = rgb(0x2440A8)

    val idle = Field(CYAN, VIOLET, WHITE, energy = 0.45f, speed = 0.35f, freq = 2.6f, chaos = 0.35f, coherence = 0.6f, glow = 0.95f)

    val all: Map<String, Field> = mapOf(
        "idle" to idle,
        "listening" to Field(CYAN, PLASMA, WHITE, energy = 0.35f, speed = 0.25f, freq = 2.0f, chaos = 0.15f, coherence = 0.9f, glow = 1.15f, y = 0.78f, spread = 0.35f, sparks = 0.45f, pulse = 0.6f),
        "thinking" to Field(VIOLET, PLASMA, CYAN, energy = 0.55f, speed = 1.1f, freq = 6.5f, chaos = 0.75f, coherence = 0.35f, glow = 1.05f, y = 0.5f, spread = 0.6f, sparks = 0.9f, pulse = 1.2f),
        "talking" to Field(CYAN, VIOLET, WHITE, energy = 0.6f, speed = 0.6f, freq = 3.0f, chaos = 0.3f, coherence = 0.75f, glow = 1.2f, y = 0.52f, spread = 0.55f, sparks = 0.4f, pulse = 0.4f),
        "joy" to Field(CYAN, MAGENTA, GOLD, energy = 0.85f, speed = 0.9f, freq = 3.4f, chaos = 0.4f, coherence = 0.7f, glow = 1.35f, y = 0.48f, spread = 0.7f, sparks = 1f, pulse = 0.8f),
        "laugh" to Field(GOLD, MAGENTA, WHITE, energy = 1f, speed = 1.4f, freq = 4.2f, chaos = 0.55f, coherence = 0.55f, glow = 1.4f, y = 0.48f, spread = 0.75f, sparks = 1f, pulse = 2.2f),
        "love" to Field(MAGENTA, ROSE, GOLD, energy = 0.55f, speed = 0.3f, freq = 1.8f, chaos = 0.2f, coherence = 0.85f, glow = 1.25f, y = 0.55f, spread = 0.6f, sparks = 0.55f, pulse = 0.9f),
        "purr" to Field(ROSE, VIOLET, WHITE, energy = 0.35f, speed = 0.2f, freq = 1.6f, chaos = 0.15f, coherence = 0.9f, glow = 1.1f, y = 0.6f, spread = 0.5f, sparks = 0.3f, pulse = 1.6f),
        "curious" to Field(TEAL, CYAN, GOLD, energy = 0.6f, speed = 0.7f, freq = 4.5f, chaos = 0.45f, coherence = 0.65f, glow = 1.15f, y = 0.45f, spread = 0.5f, sparks = 0.7f, pulse = 0.7f),
        "surprised" to Field(CYAN, WHITE, MAGENTA, energy = 0.95f, speed = 0.4f, freq = 2.2f, chaos = 0.2f, coherence = 0.8f, glow = 1.6f, y = 0.42f, spread = 0.9f, sparks = 1f, pulse = 0.2f),
        "proud" to Field(VIOLET, GOLD, WHITE, energy = 0.7f, speed = 0.45f, freq = 2.4f, chaos = 0.25f, coherence = 0.85f, glow = 1.3f, y = 0.42f, spread = 0.8f, sparks = 0.8f, pulse = 0.35f),
        "playful" to Field(MAGENTA, CYAN, GOLD, energy = 0.8f, speed = 1.3f, freq = 5f, chaos = 0.6f, coherence = 0.5f, glow = 1.25f, y = 0.5f, spread = 0.7f, sparks = 0.9f, pulse = 1.4f),
        "sleepy" to Field(INDIGO, DEEP, VIOLET, energy = 0.2f, speed = 0.08f, freq = 1.4f, chaos = 0.1f, coherence = 0.8f, glow = 0.55f, y = 0.72f, spread = 0.3f, sparks = 0.08f, pulse = 0.12f),
        "yawn" to Field(INDIGO, VIOLET, PLASMA, energy = 0.6f, speed = 0.15f, freq = 1.2f, chaos = 0.1f, coherence = 0.8f, glow = 0.8f, y = 0.65f, spread = 0.7f, sparks = 0.1f, pulse = 0.15f),
        "bored" to Field(STEEL, TEAL, PLASMA, energy = 0.25f, speed = 0.15f, freq = 2f, chaos = 0.3f, coherence = 0.5f, glow = 0.6f, y = 0.7f, spread = 0.35f, sparks = 0.1f, pulse = 0.15f),
        "annoyed" to Field(EMBER, MAGENTA, GOLD, energy = 0.7f, speed = 1.2f, freq = 7f, chaos = 0.9f, coherence = 0.25f, glow = 1.05f, y = 0.55f, spread = 0.5f, sparks = 0.6f, pulse = 2f),
        "sulk" to Field(STEEL, DEEP, PLASMA, energy = 0.12f, speed = 0.06f, freq = 1.5f, chaos = 0.2f, coherence = 0.4f, glow = 0.42f, y = 0.9f, spread = 0.18f, sparks = 0.03f, pulse = 0.08f),
        "sad" to Field(DEEP, STEEL, CYAN, energy = 0.25f, speed = 0.12f, freq = 1.6f, chaos = 0.15f, coherence = 0.6f, glow = 0.6f, y = 0.75f, spread = 0.35f, sparks = 0.12f, pulse = 0.1f),
    )

    operator fun get(name: String): Field = all[name] ?: idle
}

fun lerp(a: Float, b: Float, t: Float) = a + (b - a) * t

fun lerpColor(a: Int, b: Int, t: Float): Int {
    fun ch(c: Int, s: Int) = (c shr s) and 0xFF
    fun mix(s: Int) = (ch(a, s) + (ch(b, s) - ch(a, s)) * t).toInt().coerceIn(0, 255)
    return (0xFF shl 24) or (mix(16) shl 16) or (mix(8) shl 8) or mix(0)
}

fun Field.mix(o: Field, t: Float) = Field(
    c1 = lerpColor(c1, o.c1, t), c2 = lerpColor(c2, o.c2, t), c3 = lerpColor(c3, o.c3, t),
    energy = lerp(energy, o.energy, t), speed = lerp(speed, o.speed, t), freq = lerp(freq, o.freq, t),
    chaos = lerp(chaos, o.chaos, t), coherence = lerp(coherence, o.coherence, t), glow = lerp(glow, o.glow, t),
    y = lerp(y, o.y, t), spread = lerp(spread, o.spread, t), sparks = lerp(sparks, o.sparks, t), pulse = lerp(pulse, o.pulse, t),
)
