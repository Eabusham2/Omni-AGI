package ai.omniagi.companion

import java.io.ByteArrayOutputStream
import java.io.IOException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class OmniGatewayClientTest {
    @get:Rule
    val backupCache = TemporaryFolder()

    @Test
    fun onlyFullBackupsAcceptLegacyHostsWithoutHistoryConfirmation() {
        val full = MobileBackupSelection(MobileBackupMode.CURRENT, includeRawHistory = true)
        assertEquals(mapOf("mode" to "current", "confirmed" to true), full.requestFields())
        assertTrue(full.acceptsHistoryHeader(null))
        assertTrue(full.acceptsHistoryHeader("true"))
        assertFalse(full.acceptsHistoryHeader("false"))
        val filtered = MobileBackupSelection(MobileBackupMode.PRIVATE_ARCHIVE, includeRawHistory = false)
        assertEquals(mapOf("mode" to "private-archive", "confirmed" to true, "includeRawHistory" to false), filtered.requestFields())
        assertTrue(filtered.acceptsHistoryHeader("false"))
        assertFalse(filtered.acceptsHistoryHeader(null))
        assertFalse(filtered.acceptsHistoryHeader("true"))
        assertFalse(filtered.acceptsHistoryHeader("0"))
    }

    @Test
    fun incompleteBackupDoesNotWriteToTheUserDocument() {
        var documentOpened = false
        assertThrows(IOException::class.java) {
            saveVerifiedMobileBackup(backupCache.root, { staging ->
                staging.write(byteArrayOf(1, 2, 3))
                throw IOException("Interrupted download")
            }, {
                documentOpened = true
                ByteArrayOutputStream()
            })
        }
        assertFalse(documentOpened)
        assertTrue(backupCache.root.listFiles()!!.isEmpty())
    }

    @Test
    fun verifiedBackupCopiesExactBytesAndRetiresPrivateStaging() {
        val bytes = byteArrayOf(0, 1, -1, 4)
        val document = ByteArrayOutputStream()
        saveVerifiedMobileBackup(backupCache.root, { staging -> staging.write(bytes) }, { document })
        assertArrayEquals(bytes, document.toByteArray())
        assertTrue(backupCache.root.listFiles()!!.isEmpty())
    }

    @Test
    fun allowsHttpOnlyForLoopbackOrEmulatorAndRequiresHttpsPin() {
        val pin = "AB".repeat(32)
        assertEquals(
            "http://10.0.2.2:43123",
            OmniGatewayClient.normalizeEndpoint("  http://10.0.2.2:43123/  "),
        )
        assertEquals(
            "https://192.168.1.20:41837/#sha256=${pin.lowercase()}",
            OmniGatewayClient.normalizeEndpoint("https://192.168.1.20:41837/#sha256=$pin"),
        )
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("file:///tmp/brain")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://user:secret@10.0.2.2:43123")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://10.0.2.2:43123/v1/brains")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://example.com:41837")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://192.168.1.20:41837")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("https://192.168.1.20:41837")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://10.0.2.2:43123?token=wrong-place")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OmniGatewayClient.normalizeEndpoint("http://10.0.2.2:43123#fragment")
        }
    }
}
