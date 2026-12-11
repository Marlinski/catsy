package ai.catsy.host

import ai.catsy.engine.Engine
import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.Bundle
import android.util.Base64
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.max

/**
 * Screen understanding and control: reads the accessibility tree into numbered
 * nodes, taps/types/scrolls on them, takes screenshots, and reports which app
 * is in front. The safety rules (password fields, "send/pay" buttons) live in
 * the Rust phone hook; this class only executes.
 */
class A11y : AccessibilityService() {

    companion object {
        @Volatile var instance: A11y? = null
            private set

        fun require(): A11y = instance ?: fail("Catsy's accessibility service is off. Ask the user to enable it in Settings > Accessibility > Catsy.")
    }

    @Volatile var foregroundApp: String? = null
        private set
    @Volatile private var foregroundPkg: String? = null
    private val nodes = HashMap<Int, AccessibilityNodeInfo>()

    override fun onServiceConnected() {
        instance = this
    }

    override fun onDestroy() {
        instance = null
        super.onDestroy()
    }

    override fun onInterrupt() {}

    override fun onAccessibilityEvent(e: AccessibilityEvent) {
        if (e.eventType != AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) return
        val pkg = e.packageName?.toString() ?: return
        if (pkg == foregroundPkg || pkg == "com.android.systemui" || pkg == packageName || pkg.contains("inputmethod")) return
        foregroundPkg = pkg
        val label = runCatching { packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg, 0)).toString() }.getOrDefault(pkg)
        foregroundApp = label
        Engine.phoneEvent("app_opened", JSONObject().put("package", pkg).put("app", label))
    }

    // ---- read -------------------------------------------------------------------

    @Synchronized
    fun readScreen(): JSONObject {
        nodes.clear()
        val root = rootInActiveWindow ?: fail("no readable window on screen (lock screen or secure app)")
        val out = JSONArray()
        var next = 1
        val r = Rect()
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (depth > 40 || !n.isVisibleToUser) return
            n.getBoundsInScreen(r)
            val text = n.text?.toString().orEmpty()
            val desc = n.contentDescription?.toString().orEmpty()
            val useful = text.isNotBlank() || desc.isNotBlank() || n.isClickable || n.isEditable || n.isScrollable || n.isCheckable
            if (useful && r.width() > 0 && r.height() > 0) {
                val id = next++
                nodes[id] = n
                out.put(JSONObject().apply {
                    put("id", id)
                    put("text", if (n.isPassword) "" else text.take(300))
                    put("desc", desc.take(200))
                    put("res_id", n.viewIdResourceName ?: "")
                    put("class", n.className?.toString() ?: "")
                    put("bounds", JSONArray(listOf(r.left, r.top, r.right, r.bottom)))
                    put("clickable", n.isClickable || n.isLongClickable)
                    put("editable", n.isEditable)
                    put("scrollable", n.isScrollable)
                    if (n.isCheckable) put("checked", n.isChecked)
                    put("focused", n.isFocused)
                    put("password", n.isPassword)
                })
            }
            for (i in 0 until n.childCount) n.getChild(i)?.let { walk(it, depth + 1) }
        }
        walk(root, 0)
        return JSONObject().put("package", root.packageName?.toString() ?: "").put("nodes", out)
    }

    private fun node(a: JSONObject): AccessibilityNodeInfo? {
        if (!a.has("node_id")) return null
        val n = nodes[a.getInt("node_id")] ?: fail("no element [${a.getInt("node_id")}] on the last screen; read the screen again")
        n.refresh()
        return n
    }

    // ---- act ---------------------------------------------------------------------

    fun tap(a: JSONObject): JSONObject {
        val n = node(a)
        if (n != null) {
            var target: AccessibilityNodeInfo? = n
            while (target != null && !target.isClickable) target = target.parent
            if (target != null && target.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return JSONObject().put("ok", true)
            val r = Rect().also { n.getBoundsInScreen(it) }
            return gesture(r.exactCenterX(), r.exactCenterY())
        }
        return gesture(a.getDouble("x").toFloat(), a.getDouble("y").toFloat())
    }

    fun type(a: JSONObject): JSONObject {
        val n = node(a) ?: rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) ?: fail("no text field is focused; give node_id")
        if (n.isPassword) fail("Catsy never types passwords")
        n.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        val args = Bundle().apply { putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, a.getString("text")) }
        if (!n.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) fail("this field doesn't accept text")
        if (a.optBoolean("submit")) n.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        return JSONObject().put("ok", true)
    }

    fun scroll(a: JSONObject): JSONObject {
        val dir = a.getString("direction")
        var n = node(a)
        if (n == null) {
            // the biggest scrollable thing on screen
            n = nodes.values.filter { it.isScrollable }.maxByOrNull { Rect().also { r -> it.getBoundsInScreen(r) }.let { r -> r.width() * r.height() } }
        }
        if (n != null) {
            val act = when (dir) {
                "down" -> AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_DOWN
                "up" -> AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_UP
                "left" -> AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_LEFT
                else -> AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_RIGHT
            }
            if (n.performAction(act.id)) return JSONObject().put("ok", true)
            val fallback = if (dir == "down" || dir == "right") AccessibilityNodeInfo.ACTION_SCROLL_FORWARD else AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
            if (n.performAction(fallback)) return JSONObject().put("ok", true)
        }
        val dm = resources.displayMetrics
        val (w, h) = dm.widthPixels.toFloat() to dm.heightPixels.toFloat()
        return when (dir) {
            "down" -> swipe(w / 2, h * 0.7f, w / 2, h * 0.3f)
            "up" -> swipe(w / 2, h * 0.3f, w / 2, h * 0.7f)
            "right" -> swipe(w * 0.8f, h / 2, w * 0.2f, h / 2)
            else -> swipe(w * 0.2f, h / 2, w * 0.8f, h / 2)
        }
    }

    fun key(k: String): JSONObject {
        val ok = when (k) {
            "back" -> performGlobalAction(GLOBAL_ACTION_BACK)
            "home" -> performGlobalAction(GLOBAL_ACTION_HOME)
            "recents" -> performGlobalAction(GLOBAL_ACTION_RECENTS)
            "notifications" -> performGlobalAction(GLOBAL_ACTION_NOTIFICATIONS)
            "enter" -> rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)?.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id) ?: false
            else -> fail("unknown key $k")
        }
        return JSONObject().put("ok", ok)
    }

    private fun gesture(x: Float, y: Float) = swipe(x, y, x, y, 60)

    private fun swipe(x1: Float, y1: Float, x2: Float, y2: Float, ms: Long = 300): JSONObject {
        val p = Path().apply { moveTo(x1, y1); lineTo(x2, y2) }
        val g = GestureDescription.Builder().addStroke(GestureDescription.StrokeDescription(p, 0, ms)).build()
        val latch = CountDownLatch(1)
        var done = false
        dispatchGesture(g, object : GestureResultCallback() {
            override fun onCompleted(d: GestureDescription?) { done = true; latch.countDown() }
            override fun onCancelled(d: GestureDescription?) { latch.countDown() }
        }, null)
        latch.await(3, TimeUnit.SECONDS)
        return JSONObject().put("ok", done)
    }

    // ---- see ------------------------------------------------------------------------

    fun capture(maxSide: Int): JSONObject {
        val latch = CountDownLatch(1)
        var bmp: Bitmap? = null
        var error: String? = null
        takeScreenshot(Display.DEFAULT_DISPLAY, mainExecutor, object : TakeScreenshotCallback {
            override fun onSuccess(s: ScreenshotResult) {
                bmp = Bitmap.wrapHardwareBuffer(s.hardwareBuffer, s.colorSpace)?.copy(Bitmap.Config.ARGB_8888, false)
                s.hardwareBuffer.close()
                latch.countDown()
            }
            override fun onFailure(code: Int) { error = "screenshot failed ($code)"; latch.countDown() }
        })
        latch.await(5, TimeUnit.SECONDS)
        val b = bmp ?: fail(error ?: "screenshot timed out")
        val scale = maxSide.toFloat() / max(b.width, b.height)
        val out = if (scale < 1f) Bitmap.createScaledBitmap(b, (b.width * scale).toInt(), (b.height * scale).toInt(), true) else b
        val bytes = ByteArrayOutputStream().also { out.compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()
        return JSONObject().put("png_base64", Base64.encodeToString(bytes, Base64.NO_WRAP)).put("width", out.width).put("height", out.height)
    }
}
