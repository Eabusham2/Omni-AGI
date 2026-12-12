// Run on macOS without building the app:
// awk '1' mobile/ios/OmniCompanion/Models.swift tests/mobile/ios/contracts/CompanionBackupChecks.swift | swift -
import Foundation

let backupFixture = FileManager.default.temporaryDirectory.appendingPathComponent("omni-backup-fixture-\(UUID().uuidString)")
try FileManager.default.createDirectory(at: backupFixture, withIntermediateDirectories: false)
defer { try? FileManager.default.removeItem(at: backupFixture) }
let incomingBackup = backupFixture.appendingPathComponent("download")
let untouchedFile = backupFixture.appendingPathComponent("original")
let exactBytes = Data([0, 1, 255, 4])
try exactBytes.write(to: incomingBackup)
try Data([7]).write(to: untouchedFile)

precondition(MobileBackupMode(rawValue: "referenced") == nil)
let full = MobileBackupSelection(mode: .current, includeRawHistory: true)
precondition(full.payload as NSDictionary == ["mode": "current", "confirmed": true] as NSDictionary)
precondition(full.acceptsHistoryHeader(nil) && full.acceptsHistoryHeader("true") && !full.acceptsHistoryHeader("false"))
let filtered = MobileBackupSelection(mode: .privateArchive, includeRawHistory: false)
precondition(filtered.payload as NSDictionary == ["mode": "private-archive", "confirmed": true, "includeRawHistory": false] as NSDictionary)
precondition(filtered.acceptsHistoryHeader("false") && !filtered.acceptsHistoryHeader(nil) &&
             !filtered.acceptsHistoryHeader("true") && !filtered.acceptsHistoryHeader("0"))
var backup: MobileBackupArtifact? = try MobileBackupArtifact(download: incomingBackup, suggestedFilename: "host.omni",
    brainID: "original-brain", selection: filtered)
let backupURL = backup!.fileURL
precondition(backup?.brainID == "original-brain" && backup?.selection == filtered)
precondition(backupURL.lastPathComponent == "host.omni")
let copied = try Data(contentsOf: backupURL)
precondition(copied == exactBytes && !FileManager.default.fileExists(atPath: incomingBackup.path))
backup = nil
precondition(!FileManager.default.fileExists(atPath: backupURL.deletingLastPathComponent().path))
precondition(FileManager.default.fileExists(atPath: untouchedFile.path))
print("PASS portable-only backup modes and original-brain temporary file ownership")
