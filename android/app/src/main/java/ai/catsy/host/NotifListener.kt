package ai.catsy.host

import ai.catsy.engine.Engine
import android.app.Notification
import android.app.RemoteInput
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import org.json.JSONArray
import org.json.JSONObject
import java.time.Instant
import java.time.OffsetDateTime
import java.time.ZoneId

/** Reads, replies to and dismisses notifications; pushes new ones to the core. */
class NotifListener : NotificationListenerService() {

    companion object {
        @Volatile private var instance: NotifListener? = null

        private fun require() = instance ?: fail("Catsy can't see notifications yet. Ask the user to allow notification access for Catsy.")

        fun list(app: String?, limit: Int): JSONObject {
            val l = require()
            val out = JSONArray()
            l.activeNotifications.orEmpty()
                .filter { useful(it, l.packageName) }
                .sortedByDescending { it.postTime }
                .map { l.toJson(it) }
                .filter { app == null || it.optString("app").contains(app, true) || it.optString("package").contains(app, true) }
                .take(limit).forEach { out.put(it) }
            return JSONObject().put("notifications", out)
        }

        fun reply(ctx: Context, key: String, text: String): JSONObject {
            val l = require()
            val sbn = l.activeNotifications.orEmpty().firstOrNull { it.key == key } ?: fail("that notification is gone")
            val action = sbn.notification.actions.orEmpty().firstOrNull { it.remoteInputs?.isNotEmpty() == true }
                ?: fail("this notification has no reply button; open the app instead")
            val intent = Intent()
            val results = Bundle()
            action.remoteInputs.forEach { results.putCharSequence(it.resultKey, text) }
            RemoteInput.addResultsToIntent(action.remoteInputs, intent, results)
            action.actionIntent.send(ctx, 0, intent)
            return JSONObject().put("ok", true)
        }

        fun dismiss(key: String): JSONObject {
            require().cancelNotification(key)
            return JSONObject().put("ok", true)
        }

        private fun useful(s: StatusBarNotification, own: String): Boolean {
            val n = s.notification
            return s.packageName != own && !s.isOngoing && (n.flags and Notification.FLAG_GROUP_SUMMARY) == 0 &&
                (n.extras.getCharSequence(Notification.EXTRA_TITLE) != null || n.extras.getCharSequence(Notification.EXTRA_TEXT) != null)
        }
    }

    override fun onListenerConnected() { instance = this }
    override fun onListenerDisconnected() { instance = null }

    override fun onNotificationPosted(sbn: StatusBarNotification) {
        if (!useful(sbn, packageName)) return
        Engine.phoneEvent("notification", toJson(sbn))
    }

    override fun onNotificationRemoved(sbn: StatusBarNotification) {
        if (sbn.packageName == packageName) return
        Engine.phoneEvent("notification_removed", JSONObject().put("key", sbn.key).put("package", sbn.packageName))
    }

    private fun toJson(s: StatusBarNotification): JSONObject {
        val e = s.notification.extras
        val text = e.getCharSequence(Notification.EXTRA_BIG_TEXT) ?: e.getCharSequence(Notification.EXTRA_TEXT)
        val label = runCatching { packageManager.getApplicationLabel(packageManager.getApplicationInfo(s.packageName, 0)).toString() }.getOrDefault(s.packageName)
        return JSONObject()
            .put("key", s.key)
            .put("app", label)
            .put("package", s.packageName)
            .put("title", e.getCharSequence(Notification.EXTRA_TITLE)?.toString() ?: "")
            .put("text", text?.toString()?.take(1000) ?: "")
            .put("time", OffsetDateTime.ofInstant(Instant.ofEpochMilli(s.postTime), ZoneId.systemDefault()).toString())
            .put("can_reply", s.notification.actions.orEmpty().any { it.remoteInputs?.isNotEmpty() == true })
    }
}
