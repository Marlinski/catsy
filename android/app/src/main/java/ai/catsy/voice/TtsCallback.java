package ai.catsy.voice;

import kotlin.jvm.functions.Function1;

/**
 * sherpa-onnx's JNI looks up {@code invoke([F)Ljava/lang/Integer;} on the
 * callback object. Kotlin 2 compiles lambdas to invokedynamic classes that only
 * have the erased {@code invoke(Object)}, which aborts the process; a Java
 * class gets the exact signature (plus the bridge).
 */
public final class TtsCallback implements Function1<float[], Integer> {
    private final Function1<float[], Integer> f;

    public TtsCallback(Function1<float[], Integer> f) { this.f = f; }

    @Override
    public Integer invoke(float[] samples) { return f.invoke(samples); }
}
