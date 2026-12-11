package ai.catsy.host

import android.Manifest
import android.annotation.SuppressLint
import android.app.AlarmManager
import android.app.NotificationManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraManager
import android.location.Geocoder
import android.location.LocationManager
import android.media.AudioManager
import android.media.MediaMetadata
import android.media.session.MediaSessionManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.BatteryManager
import android.os.PowerManager
import android.provider.AlarmClock
import android.provider.CalendarContract
import android.provider.CallLog
import android.provider.ContactsContract
import android.provider.MediaStore
import android.provider.Settings
import android.provider.Telephony
import android.telephony.SmsManager
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import uniffi.catsy_ffi.CatsyException
import uniffi.catsy_ffi.PhoneHost
import java.net.URLEncoder
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * The phone, as the Rust core sees it. Every capability from
 * `crates/phone/src/caps.rs` is implemented here with intents, content
 * providers, system services, the notification listener and the
 * accessibility service. Calls run on a background thread (Rust side).
 *
 * All capabilities are always advertised; when a permission or service is
 * missing the call fails with a message the agent can relay ("ask the user to
 * enable …"), so granting it later works without a restart.
 */
class AndroidHost(private val ctx: Context) : PhoneHost {

    override fun capabilities(): List<String> = listOf(
        "intent.alarm.set", "intent.timer.set", "intent.view", "intent.navigate", "intent.share", "intent.compose",
        "calendar.list", "calendar.create", "contacts.search", "sms.list", "sms.send", "call.place", "calls.list",
        "notifications.list", "notifications.reply", "notifications.dismiss", "apps.list", "apps.launch",
        "device.status", "device.set", "media.control", "location.get", "clipboard", "media.photos",
        "screen.read", "screen.capture", "screen.tap", "screen.type", "screen.scroll", "screen.key",
    )

    override fun invoke(capability: String, argsJson: String): String {
        val a = if (argsJson.isBlank()) JSONObject() else JSONObject(argsJson)
        return try {
            dispatch(capability, a).toString()
        } catch (e: CatsyException) {
            throw e
        } catch (e: SecurityException) {
            fail("Android refused: ${e.message}. Ask the user to grant the permission in Catsy's settings.")
        } catch (e: Exception) {
            fail(e.message ?: e.javaClass.simpleName)
        }
    }

    private fun dispatch(cap: String, a: JSONObject): JSONObject = when (cap) {
        "intent.alarm.set" -> alarm(a)
        "intent.timer.set" -> start(Intent(AlarmClock.ACTION_SET_TIMER).apply {
            putExtra(AlarmClock.EXTRA_LENGTH, a.getInt("seconds"))
            putExtra(AlarmClock.EXTRA_MESSAGE, a.optString("label"))
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
        })
        "intent.view" -> start(Intent(Intent.ACTION_VIEW, Uri.parse(a.getString("url"))))
        "intent.navigate" -> navigate(a)
        "intent.share" -> start(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, a.getString("text"))
            a.optString("title").takeIf { it.isNotEmpty() }?.let { putExtra(Intent.EXTRA_SUBJECT, it) }
        }, null))
        "intent.compose" -> compose(a)
        "calendar.list" -> calendarList(a)
        "calendar.create" -> calendarCreate(a)
        "contacts.search" -> contacts(a)
        "sms.list" -> smsList(a)
        "sms.send" -> smsSend(a)
        "call.place" -> {
            need(Manifest.permission.CALL_PHONE)
            start(Intent(Intent.ACTION_CALL, Uri.parse("tel:" + Uri.encode(a.getString("to")))))
        }
        "calls.list" -> calls(a)
        "notifications.list" -> NotifListener.list(a.optString("app").ifEmpty { null }, a.optInt("limit", 15))
        "notifications.reply" -> NotifListener.reply(ctx, a.getString("key"), a.getString("text"))
        "notifications.dismiss" -> NotifListener.dismiss(a.getString("key"))
        "apps.list" -> apps(a.optString("query").lowercase())
        "apps.launch" -> {
            val i = ctx.packageManager.getLaunchIntentForPackage(a.getString("package")) ?: fail("this app has no launcher screen")
            start(i)
        }
        "device.status" -> status()
        "device.set" -> deviceSet(a)
        "media.control" -> media(a.getString("action"))
        "location.get" -> location()
        "clipboard" -> clipboard(a)
        "media.photos" -> photos(a.optInt("limit", 10))
        "screen.read" -> A11y.require().readScreen()
        "screen.capture" -> A11y.require().capture(a.optInt("max_side", 1024))
        "screen.tap" -> A11y.require().tap(a)
        "screen.type" -> A11y.require().type(a)
        "screen.scroll" -> A11y.require().scroll(a)
        "screen.key" -> A11y.require().key(a.getString("key"))
        else -> fail("capability $cap not implemented")
    }

    // ---- helpers ------------------------------------------------------------

    private fun ok() = JSONObject().put("ok", true)

    private fun need(vararg perms: String) {
        val missing = perms.filter { ContextCompat.checkSelfPermission(ctx, it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isNotEmpty()) fail("permission not granted: ${missing.joinToString { it.substringAfterLast('.') }}. Ask the user to allow it in Catsy's settings.")
    }

    /** Start an activity from the service (allowed while our accessibility service is bound). */
    private fun start(i: Intent): JSONObject {
        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        if (i.resolveActivity(ctx.packageManager) == null && i.action != Intent.ACTION_CHOOSER) fail("no app on this phone can handle that")
        ctx.startActivity(i)
        return ok()
    }

    private fun parseTime(s: String): Long = runCatching { OffsetDateTime.parse(s).toInstant().toEpochMilli() }
        .recoverCatching { LocalDateTime.parse(s).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli() }
        .recoverCatching { LocalDate.parse(s).atStartOfDay(ZoneId.systemDefault()).toInstant().toEpochMilli() }
        .getOrElse { fail("bad time '$s' (use RFC3339, e.g. 2026-12-10T18:00:00+01:00)") }

    private fun iso(ms: Long) = OffsetDateTime.ofInstant(Instant.ofEpochMilli(ms), ZoneId.systemDefault()).toString()

    // ---- intents --------------------------------------------------------------

    private fun alarm(a: JSONObject): JSONObject {
        val i = Intent(AlarmClock.ACTION_SET_ALARM).apply {
            putExtra(AlarmClock.EXTRA_HOUR, a.getInt("hour"))
            putExtra(AlarmClock.EXTRA_MINUTES, a.getInt("minute"))
            a.optString("label").takeIf { it.isNotEmpty() }?.let { putExtra(AlarmClock.EXTRA_MESSAGE, it) }
            putExtra(AlarmClock.EXTRA_SKIP_UI, true)
            a.optJSONArray("days")?.let { d ->
                // ours: 1=Monday..7=Sunday → java.util.Calendar: 1=Sunday..7=Saturday
                putExtra(AlarmClock.EXTRA_DAYS, ArrayList((0 until d.length()).map { (d.getInt(it) % 7) + 1 }))
            }
        }
        return start(i)
    }

    private fun navigate(a: JSONObject): JSONObject {
        val dest = Uri.encode(a.getString("destination"))
        val mode = when (a.optString("mode")) { "walking" -> "w"; "bicycling" -> "b"; "transit" -> "r"; else -> "d" }
        val nav = Intent(Intent.ACTION_VIEW, Uri.parse("google.navigation:q=$dest&mode=$mode"))
        return if (nav.resolveActivity(ctx.packageManager) != null) start(nav) else start(Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=$dest")))
    }

    private fun compose(a: JSONObject): JSONObject {
        val text = a.getString("text")
        val to = a.optString("to")
        val enc = { s: String -> URLEncoder.encode(s, "UTF-8").replace("+", "%20") }
        return when (val ch = a.getString("channel")) {
            "sms" -> start(Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:" + Uri.encode(to))).putExtra("sms_body", text))
            "whatsapp" -> start(Intent(Intent.ACTION_VIEW, Uri.parse("https://wa.me/${to.filter { it.isDigit() }}?text=${enc(text)}")))
            "telegram" -> start(Intent(Intent.ACTION_VIEW, Uri.parse("tg://msg?text=${enc(text)}")))
            "email" -> start(Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:")).apply {
                if (to.isNotEmpty()) putExtra(Intent.EXTRA_EMAIL, arrayOf(to))
                putExtra(Intent.EXTRA_SUBJECT, a.optString("subject"))
                putExtra(Intent.EXTRA_TEXT, text)
            })
            else -> fail("unknown channel $ch")
        }
    }

    // ---- data ---------------------------------------------------------------------

    private fun calendarList(a: JSONObject): JSONObject {
        need(Manifest.permission.READ_CALENDAR)
        val from = a.optString("from").ifEmpty { null }?.let(::parseTime) ?: System.currentTimeMillis()
        val to = a.optString("to").ifEmpty { null }?.let(::parseTime) ?: (from + 7 * 86_400_000L)
        val q = a.optString("query").lowercase()
        val limit = a.optInt("limit", 20)
        val uri = CalendarContract.Instances.CONTENT_URI.buildUpon().also { ContentUris.appendId(it, from); ContentUris.appendId(it, to) }.build()
        val cols = arrayOf(CalendarContract.Instances.EVENT_ID, CalendarContract.Instances.TITLE, CalendarContract.Instances.BEGIN,
            CalendarContract.Instances.END, CalendarContract.Instances.EVENT_LOCATION, CalendarContract.Instances.ALL_DAY,
            CalendarContract.Instances.CALENDAR_DISPLAY_NAME)
        val out = JSONArray()
        ctx.contentResolver.query(uri, cols, null, null, CalendarContract.Instances.BEGIN + " ASC")?.use { c ->
            while (c.moveToNext() && out.length() < limit) {
                val title = c.getString(1) ?: ""
                if (q.isNotEmpty() && !title.lowercase().contains(q)) continue
                out.put(JSONObject().put("id", c.getLong(0).toString()).put("title", title).put("start", iso(c.getLong(2)))
                    .put("end", iso(c.getLong(3))).put("location", c.getString(4)).put("all_day", c.getInt(5) == 1).put("calendar", c.getString(6)))
            }
        }
        return JSONObject().put("events", out)
    }

    private fun calendarCreate(a: JSONObject): JSONObject {
        need(Manifest.permission.READ_CALENDAR, Manifest.permission.WRITE_CALENDAR)
        val calId = ctx.contentResolver.query(CalendarContract.Calendars.CONTENT_URI,
            arrayOf(CalendarContract.Calendars._ID, CalendarContract.Calendars.IS_PRIMARY),
            "${CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL} >= ${CalendarContract.Calendars.CAL_ACCESS_CONTRIBUTOR} AND ${CalendarContract.Calendars.VISIBLE} = 1",
            null, "${CalendarContract.Calendars.IS_PRIMARY} DESC")?.use { c -> if (c.moveToFirst()) c.getLong(0) else null }
            ?: fail("no writable calendar on this phone")
        val start = parseTime(a.getString("start"))
        val end = a.optString("end").ifEmpty { null }?.let(::parseTime) ?: (start + 3_600_000L)
        val allDay = a.optBoolean("all_day", false)
        val v = ContentValues().apply {
            put(CalendarContract.Events.CALENDAR_ID, calId)
            put(CalendarContract.Events.TITLE, a.getString("title"))
            put(CalendarContract.Events.DTSTART, start)
            put(CalendarContract.Events.DTEND, end)
            put(CalendarContract.Events.ALL_DAY, if (allDay) 1 else 0)
            put(CalendarContract.Events.EVENT_TIMEZONE, if (allDay) "UTC" else TimeZone.getDefault().id)
            a.optString("location").takeIf { it.isNotEmpty() }?.let { put(CalendarContract.Events.EVENT_LOCATION, it) }
            a.optString("notes").takeIf { it.isNotEmpty() }?.let { put(CalendarContract.Events.DESCRIPTION, it) }
        }
        val uri = ctx.contentResolver.insert(CalendarContract.Events.CONTENT_URI, v) ?: fail("the calendar refused the event")
        return JSONObject().put("id", uri.lastPathSegment)
    }

    private fun contacts(a: JSONObject): JSONObject {
        need(Manifest.permission.READ_CONTACTS)
        val q = a.getString("query")
        val limit = a.optInt("limit", 10)
        val byName = LinkedHashMap<String, Pair<MutableList<String>, MutableList<String>>>()
        val phoneUri = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Phone.CONTENT_FILTER_URI, Uri.encode(q))
        ctx.contentResolver.query(phoneUri, arrayOf(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME, ContactsContract.CommonDataKinds.Phone.NUMBER), null, null, null)?.use { c ->
            while (c.moveToNext()) {
                val e = byName.getOrPut(c.getString(0) ?: "?") { mutableListOf<String>() to mutableListOf() }
                val n = c.getString(1)?.replace(" ", "") ?: continue
                if (n !in e.first) e.first += n
            }
        }
        val mailUri = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Email.CONTENT_FILTER_URI, Uri.encode(q))
        ctx.contentResolver.query(mailUri, arrayOf(ContactsContract.CommonDataKinds.Email.DISPLAY_NAME, ContactsContract.CommonDataKinds.Email.ADDRESS), null, null, null)?.use { c ->
            while (c.moveToNext()) {
                val e = byName.getOrPut(c.getString(0) ?: "?") { mutableListOf<String>() to mutableListOf() }
                val m = c.getString(1) ?: continue
                if (m !in e.second) e.second += m
            }
        }
        val out = JSONArray()
        byName.entries.take(limit).forEach { (n, pe) -> out.put(JSONObject().put("name", n).put("phones", JSONArray(pe.first)).put("emails", JSONArray(pe.second))) }
        return JSONObject().put("contacts", out)
    }

    private fun contactName(number: String): String? = runCatching {
        val uri = Uri.withAppendedPath(ContactsContract.PhoneLookup.CONTENT_FILTER_URI, Uri.encode(number))
        ctx.contentResolver.query(uri, arrayOf(ContactsContract.PhoneLookup.DISPLAY_NAME), null, null, null)?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
    }.getOrNull()

    private fun smsList(a: JSONObject): JSONObject {
        need(Manifest.permission.READ_SMS)
        val limit = a.optInt("limit", 10).coerceAtMost(50)
        val sel = mutableListOf<String>()
        val args = mutableListOf<String>()
        a.optString("from").takeIf { it.isNotEmpty() }?.let { sel += "${Telephony.Sms.ADDRESS} LIKE ?"; args += "%$it%" }
        if (a.optBoolean("unread_only")) sel += "${Telephony.Sms.READ} = 0"
        val out = JSONArray()
        ctx.contentResolver.query(Telephony.Sms.Inbox.CONTENT_URI,
            arrayOf(Telephony.Sms.ADDRESS, Telephony.Sms.BODY, Telephony.Sms.DATE, Telephony.Sms.READ, Telephony.Sms.THREAD_ID),
            sel.joinToString(" AND ").ifEmpty { null }, args.toTypedArray().ifEmpty { null }, Telephony.Sms.DATE + " DESC")?.use { c ->
            while (c.moveToNext() && out.length() < limit) {
                val from = c.getString(0) ?: ""
                out.put(JSONObject().put("from", from).put("name", contactName(from)).put("text", c.getString(1))
                    .put("time", iso(c.getLong(2))).put("read", c.getInt(3) == 1).put("thread", c.getLong(4).toString()))
            }
        }
        return JSONObject().put("messages", out)
    }

    private fun smsSend(a: JSONObject): JSONObject {
        need(Manifest.permission.SEND_SMS)
        val sms = ctx.getSystemService(SmsManager::class.java)
        val parts = sms.divideMessage(a.getString("text"))
        sms.sendMultipartTextMessage(a.getString("to"), null, parts, null, null)
        return ok()
    }

    private fun calls(a: JSONObject): JSONObject {
        need(Manifest.permission.READ_CALL_LOG)
        val limit = a.optInt("limit", 10).coerceAtMost(50)
        val out = JSONArray()
        ctx.contentResolver.query(CallLog.Calls.CONTENT_URI,
            arrayOf(CallLog.Calls.NUMBER, CallLog.Calls.CACHED_NAME, CallLog.Calls.TYPE, CallLog.Calls.DATE, CallLog.Calls.DURATION),
            null, null, CallLog.Calls.DATE + " DESC")?.use { c ->
            while (c.moveToNext() && out.length() < limit) {
                val type = when (c.getInt(2)) {
                    CallLog.Calls.INCOMING_TYPE -> "incoming"; CallLog.Calls.OUTGOING_TYPE -> "outgoing"
                    CallLog.Calls.MISSED_TYPE -> "missed"; CallLog.Calls.REJECTED_TYPE -> "rejected"; else -> "other"
                }
                out.put(JSONObject().put("number", c.getString(0)).put("name", c.getString(1)).put("type", type)
                    .put("time", iso(c.getLong(3))).put("duration", c.getLong(4)))
            }
        }
        return JSONObject().put("calls", out)
    }

    private fun apps(q: String): JSONObject {
        val pm = ctx.packageManager
        val launchable = pm.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0)
        val out = JSONArray()
        launchable.map { it.loadLabel(pm).toString() to it.activityInfo.packageName }.distinctBy { it.second }.sortedBy { it.first.lowercase() }
            .filter { q.isEmpty() || it.first.lowercase().contains(q) || it.second.contains(q) }
            .forEach { out.put(JSONObject().put("name", it.first).put("package", it.second)) }
        return JSONObject().put("apps", out)
    }

    // ---- device ---------------------------------------------------------------------

    /** Device snapshot. Each field is best-effort: one refused system call never sinks the rest. */
    fun status(): JSONObject {
        val out = JSONObject()
        fun field(name: String, f: () -> Any?) = runCatching { out.put(name, f() ?: JSONObject.NULL) }
        field("battery") { ctx.getSystemService(BatteryManager::class.java).getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY) }
        field("charging") { ctx.getSystemService(BatteryManager::class.java).isCharging }
        field("network") {
            val cm = ctx.getSystemService(ConnectivityManager::class.java)
            val caps = cm.getNetworkCapabilities(cm.activeNetwork)
            when {
                caps == null -> "offline"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
                caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "mobile"
                else -> "other"
            }
        }
        field("volume") {
            val am = ctx.getSystemService(AudioManager::class.java)
            am.getStreamVolume(AudioManager.STREAM_MUSIC) * 100 / am.getStreamMaxVolume(AudioManager.STREAM_MUSIC).coerceAtLeast(1)
        }
        field("dnd") { ctx.getSystemService(NotificationManager::class.java).currentInterruptionFilter > NotificationManager.INTERRUPTION_FILTER_ALL }
        field("screen_on") { ctx.getSystemService(PowerManager::class.java).isInteractive }
        field("foreground_app") { A11y.instance?.foregroundApp }
        field("language") { java.util.Locale.getDefault().toLanguageTag() }
        field("next_alarm") { ctx.getSystemService(AlarmManager::class.java).nextAlarmClock?.let { iso(it.triggerTime) } }
        return out
    }

    private fun on(v: Any?) = when (v) {
        is Boolean -> v
        is Number -> v.toInt() != 0
        is String -> v.lowercase() in setOf("on", "true", "1", "enable", "yes")
        else -> false
    }

    private fun pct(v: Any?) = when (v) {
        is Number -> v.toFloat()
        is String -> v.trimEnd('%').toFloatOrNull() ?: 50f
        else -> 50f
    }.coerceIn(0f, 100f)

    private fun deviceSet(a: JSONObject): JSONObject {
        val v = a.opt("value")
        when (val s = a.getString("setting")) {
            "flashlight" -> {
                val cam = ctx.getSystemService(CameraManager::class.java)
                val id = cam.cameraIdList.firstOrNull() ?: fail("no camera flash")
                cam.setTorchMode(id, on(v))
            }
            "volume" -> {
                val am = ctx.getSystemService(AudioManager::class.java)
                val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
                am.setStreamVolume(AudioManager.STREAM_MUSIC, (pct(v) / 100f * max).toInt(), AudioManager.FLAG_SHOW_UI)
            }
            "ringer" -> {
                val am = ctx.getSystemService(AudioManager::class.java)
                am.ringerMode = when (v.toString()) { "silent" -> AudioManager.RINGER_MODE_SILENT; "vibrate" -> AudioManager.RINGER_MODE_VIBRATE; else -> AudioManager.RINGER_MODE_NORMAL }
            }
            "dnd" -> {
                val nm = ctx.getSystemService(NotificationManager::class.java)
                if (!nm.isNotificationPolicyAccessGranted) {
                    start(Intent(Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS))
                    return JSONObject().put("ok", false).put("note", "the user must allow Catsy to change Do Not Disturb (settings screen opened)")
                }
                nm.setInterruptionFilter(if (on(v)) NotificationManager.INTERRUPTION_FILTER_PRIORITY else NotificationManager.INTERRUPTION_FILTER_ALL)
            }
            "brightness" -> {
                if (!Settings.System.canWrite(ctx)) {
                    start(Intent(Settings.ACTION_MANAGE_WRITE_SETTINGS, Uri.parse("package:${ctx.packageName}")))
                    return JSONObject().put("ok", false).put("note", "the user must allow Catsy to modify system settings (screen opened)")
                }
                Settings.System.putInt(ctx.contentResolver, Settings.System.SCREEN_BRIGHTNESS_MODE, Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL)
                Settings.System.putInt(ctx.contentResolver, Settings.System.SCREEN_BRIGHTNESS, (pct(v) * 2.55f).toInt())
            }
            "wifi" -> {
                start(Intent(Settings.Panel.ACTION_WIFI))
                return JSONObject().put("ok", true).put("note", "apps can't toggle Wi-Fi on recent Android: the Wi-Fi panel is open for the user")
            }
            "bluetooth" -> {
                start(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                return JSONObject().put("ok", true).put("note", "Bluetooth settings opened for the user")
            }
            else -> fail("unknown setting $s")
        }
        return ok()
    }

    private fun media(action: String): JSONObject {
        val msm = ctx.getSystemService(MediaSessionManager::class.java)
        val sessions = try {
            msm.getActiveSessions(ComponentName(ctx, NotifListener::class.java))
        } catch (e: SecurityException) {
            fail("enable Catsy's notification access to control media")
        }
        val ctrl = sessions.firstOrNull()
        if (action == "now_playing") {
            val md = ctrl?.metadata
            val np = md?.let { "${it.getString(MediaMetadata.METADATA_KEY_TITLE)} — ${it.getString(MediaMetadata.METADATA_KEY_ARTIST)}" }
            return JSONObject().put("ok", true).put("now_playing", np).put("app", ctrl?.packageName)
        }
        if (ctrl == null) {
            // nothing playing: a media key still wakes the last player
            val am = ctx.getSystemService(AudioManager::class.java)
            val code = when (action) { "play", "toggle" -> android.view.KeyEvent.KEYCODE_MEDIA_PLAY; "pause" -> android.view.KeyEvent.KEYCODE_MEDIA_PAUSE
                "next" -> android.view.KeyEvent.KEYCODE_MEDIA_NEXT; "previous" -> android.view.KeyEvent.KEYCODE_MEDIA_PREVIOUS; else -> fail("unknown media action $action") }
            am.dispatchMediaKeyEvent(android.view.KeyEvent(android.view.KeyEvent.ACTION_DOWN, code))
            am.dispatchMediaKeyEvent(android.view.KeyEvent(android.view.KeyEvent.ACTION_UP, code))
            return ok()
        }
        val tc = ctrl.transportControls
        when (action) {
            "play" -> tc.play(); "pause" -> tc.pause(); "next" -> tc.skipToNext(); "previous" -> tc.skipToPrevious()
            "toggle" -> if (ctrl.playbackState?.state == android.media.session.PlaybackState.STATE_PLAYING) tc.pause() else tc.play()
            else -> fail("unknown media action $action")
        }
        return ok()
    }

    @SuppressLint("MissingPermission")
    private fun location(): JSONObject {
        need(Manifest.permission.ACCESS_FINE_LOCATION)
        val lm = ctx.getSystemService(LocationManager::class.java)
        val provider = listOf(LocationManager.FUSED_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.GPS_PROVIDER).firstOrNull { lm.isProviderEnabled(it) }
            ?: fail("location is turned off on the phone")
        var loc: android.location.Location? = null
        val latch = CountDownLatch(1)
        lm.getCurrentLocation(provider, null, ctx.mainExecutor) { loc = it; latch.countDown() }
        latch.await(15, TimeUnit.SECONDS)
        val l = loc ?: lm.getLastKnownLocation(provider) ?: fail("could not get a location fix")
        val out = JSONObject().put("lat", l.latitude).put("lon", l.longitude).put("accuracy_m", l.accuracy.toInt())
        runCatching {
            @Suppress("DEPRECATION")
            Geocoder(ctx, Locale.getDefault()).getFromLocation(l.latitude, l.longitude, 1)?.firstOrNull()?.getAddressLine(0)
        }.getOrNull()?.let { out.put("address", it) }
        return out
    }

    private fun clipboard(a: JSONObject): JSONObject {
        val cm = ctx.getSystemService(ClipboardManager::class.java)
        return if (a.optString("action") == "set") {
            val latch = CountDownLatch(1)
            ctx.mainExecutor.execute { cm.setPrimaryClip(ClipData.newPlainText("Catsy", a.getString("text"))); latch.countDown() }
            latch.await(2, TimeUnit.SECONDS)
            ok()
        } else {
            val t = cm.primaryClip?.getItemAt(0)?.coerceToText(ctx)?.toString()
                ?: fail("Android only lets the app on screen read the clipboard; open Catsy and ask again")
            JSONObject().put("text", t)
        }
    }

    private fun photos(limit: Int): JSONObject {
        need(Manifest.permission.READ_MEDIA_IMAGES)
        val out = JSONArray()
        ctx.contentResolver.query(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            arrayOf(MediaStore.Images.Media._ID, MediaStore.Images.Media.DATE_TAKEN, MediaStore.Images.Media.WIDTH, MediaStore.Images.Media.HEIGHT),
            null, null, MediaStore.Images.Media.DATE_ADDED + " DESC")?.use { c ->
            while (c.moveToNext() && out.length() < limit) {
                val uri = ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, c.getLong(0))
                out.put(JSONObject().put("uri", uri.toString()).put("time", iso(c.getLong(1))).put("width", c.getInt(2)).put("height", c.getInt(3)))
            }
        }
        return JSONObject().put("photos", out)
    }
}

fun fail(msg: String): Nothing = throw CatsyException.Failed(msg)
