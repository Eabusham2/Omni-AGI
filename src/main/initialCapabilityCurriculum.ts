/** The actual supplementary packs taught before first chat, in commit order.
 * Keep one roster for Build and initial-material sizing; these are declared
 * lessons, not successful-tool receipts or pre-trained weights.
 */
import { declaredLearningCapabilityPack, type DeclaredCapabilityPack } from "./learningCapabilityPack";
import { declaredClockCapabilityPack } from "./clockCapabilityPack";
import { declaredWorkspaceControlCapabilityPack } from "./workspaceControlCapabilityPack";
import { declaredUserProfileCapabilityPack } from "./userProfileCapabilityPack";
import { declaredLocationCapabilityPack } from "./locationCapabilityPack";
import { declaredCalendarCapabilityPack } from "./calendarCapabilityPack";
import { declaredUtilityCapabilityPack } from "./utilityCapabilityPack";
import { declaredAutomationCapabilityPack } from "./automationCapabilityPack";
import { declaredMapCapabilityPack } from "./mapCapabilityPack";
import { declaredMapBasemapCapabilityPack } from "./mapBasemapCapabilityPack";
import { declaredAssemblyCapabilityPack } from "./assemblyCapabilityPack";
import { declaredEnvironmentCapabilityPack } from "./environmentCapabilityPack";
import { declaredClipboardCapabilityPack } from "./clipboardCapabilityPack";
import { declaredWebImageCapabilityPack } from "./webImageCapabilityPack";
import { declaredRagCapabilityPack } from "./ragCapabilityPack";
import { declaredFileCapabilityPack } from "./fileCapabilityPack";
import { declaredTeacherStatsCapabilityPack } from "./teacherStatsCapabilityPack";
import { declaredLocalTeacherCapabilityPack } from "./localTeacherCapabilityPack";
import { declaredProcessMemoryCapabilityPack } from "./processMemoryCapabilityPack";
import { declaredHtmlArtifactCapabilityPack } from "./htmlArtifactCapabilityPack";
import { declaredAdobeCapabilityPack } from "./adobeCapabilityPack";
import { declaredLinkedVaultCapabilityPack } from "./linkedVaultCapabilityPack";
import { declaredStudioSettingsCapabilityPack } from "./studioSettingsCapabilityPack";
import { declaredBestWorkCapabilityPack } from "./bestWorkCapabilityPack";
import { declaredVoiceTranscriptCapabilityPack } from "./voiceTranscriptCapabilityPack";
import { declaredModelToolCapabilityPack } from "./modelToolCapabilityPack";
import { declaredWeightSpaceCapabilityPack, type WeightLessonFormat } from "./weightSpaceCapabilityPack";
import { declaredContinuedWorkCapabilityPack } from "./continuedWorkCapabilityPack";
import { declaredAgentLifecycleCapabilityPack } from "./agentLifecycleCapabilityPack";
import { declaredSubstrateInspectionCapabilityPack } from "./substrateInspectionCapabilityPack";

const factories: readonly (() => DeclaredCapabilityPack)[] = Object.freeze([
  declaredLearningCapabilityPack, declaredClockCapabilityPack, declaredWorkspaceControlCapabilityPack,
  declaredUserProfileCapabilityPack, declaredLocationCapabilityPack, declaredCalendarCapabilityPack,
  declaredUtilityCapabilityPack, declaredAutomationCapabilityPack, declaredMapCapabilityPack,
  declaredMapBasemapCapabilityPack, declaredAssemblyCapabilityPack, declaredEnvironmentCapabilityPack,
  declaredClipboardCapabilityPack, declaredWebImageCapabilityPack, declaredRagCapabilityPack, declaredFileCapabilityPack,
  declaredTeacherStatsCapabilityPack, declaredLocalTeacherCapabilityPack, declaredProcessMemoryCapabilityPack,
  declaredHtmlArtifactCapabilityPack, declaredAdobeCapabilityPack, declaredLinkedVaultCapabilityPack, declaredStudioSettingsCapabilityPack,
  declaredBestWorkCapabilityPack, declaredVoiceTranscriptCapabilityPack,
  declaredModelToolCapabilityPack
]);

export function initialCapabilityCurriculumPacks(format: WeightLessonFormat = "ternary"): readonly DeclaredCapabilityPack[] {
  return [...factories.map(factory => factory()), declaredWeightSpaceCapabilityPack(format),
    declaredAgentLifecycleCapabilityPack(), declaredSubstrateInspectionCapabilityPack(), declaredContinuedWorkCapabilityPack()];
}
