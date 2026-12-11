package ai.catsy.entity

import android.graphics.RuntimeShader

/**
 * The entity, as an AGSL shader drawn over the whole screen: luminous ribbons
 * of a domain-warped wave field, a plasma haze around them, travelling ions,
 * and interference when it thinks. Phases are integrated on the CPU so that
 * changing speed never makes the waves jump.
 */
object FieldShader {
    const val SRC = """
uniform float2 res;
uniform float phase;
uniform float breath;
uniform float3 c1;
uniform float3 c2;
uniform float3 c3;
uniform float energy;
uniform float freq;
uniform float chaos;
uniform float coherence;
uniform float glow;
uniform float ycenter;
uniform float spread;
uniform float sparks;
uniform float talk;
uniform float touch;
uniform float2 touchPos;

float hash(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }

// smooth turbulence from nested sines: no lattice, so no blocks on any GPU
float warp(float2 p, float t) {
    float v = sin(p.x * 3.1 + t * 0.7 + 1.3 * sin(p.y * 2.3 - t * 0.4))
            + 0.5 * sin(p.y * 5.7 - t * 0.9 + sin(p.x * 4.1 + t * 0.5))
            + 0.25 * sin((p.x + p.y) * 9.3 + t * 1.3);
    return v / 1.75;
}

half4 main(float2 fc) {
    float2 uv = fc / res;
    float aspect = res.x / res.y;
    float2 p = float2(uv.x * aspect, uv.y);
    float t = phase;
    float b = 0.5 + 0.5 * sin(breath * 6.2831);

    // the medium bends; near the finger the waves are drawn in
    float2 q = p + chaos * 0.09 * float2(warp(p * 1.3, t), warp(p.yx * 1.7 + 3.0, t * 1.1));
    float2 tp = float2(touchPos.x * aspect, touchPos.y);
    float td = length(p - tp);
    q.y += (q.y - tp.y) * touch * 0.9 * exp(-td * 4.0);

    float amp0 = spread * (0.35 + energy * 0.65) * (1.0 + talk * 1.2) * (0.92 + 0.16 * b);
    float band = exp(-pow((q.y - ycenter) / (amp0 * 0.6 + 0.05), 2.0));
    float w = mix(0.009, 0.0018, coherence) * (1.0 + talk * 0.8);
    float3 acc = float3(0.0);

    // ribbons of light, each split slightly per colour channel: the ionised fringe
    for (int i = 0; i < 5; i++) {
        float fi = float(i);
        float ph = fi * 2.39996;
        float amp = amp0 * (0.18 + 0.075 * fi);
        float k = freq * (0.6 + fi * 0.17);
        float s = q.x * k + t * (0.8 + fi * 0.17) + ph;
        float y = ycenter + amp * (0.7 * sin(s) + 0.3 * sin(s * 2.13 - t * 1.3 + ph))
                + amp * talk * 0.35 * sin(q.x * k * 5.0 + t * 7.0 + ph);
        float d = q.y - y;
        float split = w * (1.5 + chaos * 2.5);
        float3 dd = abs(float3(d - split, d, d + split));
        float ad = abs(d);
        float core = w / (ad + w * 0.5);
        core = core * core;
        float3 halo = exp(-dd / (w * 8.0));
        float3 col = mod(fi, 3.0) < 0.5 ? c3 : (mod(fi, 3.0) < 1.5 ? c1 : c2);
        float3 hot = mix(col, float3(1.0), 0.55);
        float fade = 1.0 - fi * 0.1;
        acc += (hot * core * 0.05 * (0.5 + coherence) + col * halo * 0.17) * fade;
    }

    // interference when it thinks hard
    float busy = chaos * (1.0 - coherence);
    if (busy > 0.05 && band > 0.01) {
        float fr = sin(q.x * 40.0 + t * 5.0) * sin(q.y * 55.0 - t * 4.0);
        acc += c2 * max(fr, 0.0) * band * busy * 0.08;
    }

    // the faint plasma body
    float hz = exp(-pow((q.y - ycenter) / (amp0 * 0.9 + 0.08), 2.0));
    float m = 0.5 + 0.5 * warp(q * 2.0 + 3.1, t * 0.6);
    acc += mix(c1, c2, m) * hz * (0.035 + 0.025 * b) * (0.5 + energy);

    // ions drifting with the flow, twinkling
    if (band > 0.02) {
        float2 g = float2(fc.x / res.y * 60.0 - t * 2.0, fc.y / res.y * 60.0);
        float2 id = floor(g);
        float2 f = fract(g) - 0.5;
        float on = step(1.0 - sparks * 0.06, hash(id + 17.0));
        float2 off = (float2(hash(id + 3.1), hash(id + 5.7)) - 0.5) * 0.6;
        float life = sin(fract(t * 0.5 + hash(id) * 7.0) * 3.14159);
        float r2 = dot(f - off, f - off);
        acc += c3 * on * life * band * band * (exp(-r2 * 160.0) * 1.5 + exp(-r2 * 20.0) * 0.1);
    }

    acc += c3 * touch * 0.18 * exp(-td * 8.0);

    float3 col = 1.0 - exp(-acc * glow * 1.5);
    float3 bg = float3(0.006, 0.006, 0.018) + float3(0.016, 0.008, 0.04) * (1.0 - uv.y);
    float vig = smoothstep(1.2, 0.3, length(uv - 0.5) * 1.5);
    col = (bg + col) * mix(0.7, 1.0, vig);
    return half4(half3(col), 1.0);
}
"""

    fun create() = RuntimeShader(SRC)

    private fun rgb(c: Int) = floatArrayOf(((c shr 16) and 0xFF) / 255f, ((c shr 8) and 0xFF) / 255f, (c and 0xFF) / 255f)

    fun apply(s: RuntimeShader, w: Float, h: Float, f: Field, phase: Float, breath: Float, talk: Float, touch: Float, tx: Float, ty: Float) {
        s.setFloatUniform("res", w, h)
        s.setFloatUniform("phase", phase)
        s.setFloatUniform("breath", breath)
        s.setFloatUniform("c1", rgb(f.c1))
        s.setFloatUniform("c2", rgb(f.c2))
        s.setFloatUniform("c3", rgb(f.c3))
        s.setFloatUniform("energy", f.energy)
        s.setFloatUniform("freq", f.freq)
        s.setFloatUniform("chaos", f.chaos)
        s.setFloatUniform("coherence", f.coherence)
        s.setFloatUniform("glow", f.glow)
        s.setFloatUniform("ycenter", f.y)
        s.setFloatUniform("spread", f.spread)
        s.setFloatUniform("sparks", f.sparks)
        s.setFloatUniform("talk", talk)
        s.setFloatUniform("touch", touch)
        s.setFloatUniform("touchPos", tx, ty)
    }
}
