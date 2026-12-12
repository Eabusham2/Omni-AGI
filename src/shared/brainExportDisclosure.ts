export const BRAIN_EXPORT_HISTORY_LABEL = "Include raw chat history, action arguments and outputs";
const OMITTED_CONTENT =
  "the journal, temporary chat and replay data, working memory pages, recovery points and recovery copies, workspace files, generated artifacts and tool data";
const LEARNED_MEMORY_NOTICE =
  "The export keeps learned memory and is not anonymous. The original stays unchanged.";
export const BRAIN_EXPORT_DISCLOSURE = `Unchecking also omits ${OMITTED_CONTENT}. ${LEARNED_MEMORY_NOTICE}`;

export function checkedIncludeRawHistory(value: unknown = true): boolean {
  if (typeof value !== "boolean") throw new Error("Invalid raw history option. Choose true or false.");
  return value;
}

/** The confirmation and the archive must use the same validated choice. */
export function brainExportConfirmation(requestedRawHistory?: unknown) {
  const includeRawHistory = checkedIncludeRawHistory(requestedRawHistory);
  const message = includeRawHistory
    ? "This backup includes raw chat history, action arguments and outputs."
    : "This backup excludes raw chat history, action arguments and outputs.";
  const history = includeRawHistory
    ? "Saved chat, action logs, temporary attention, pending learning and recovery points are not redacted."
    : `This also excludes ${OMITTED_CONTENT}. ${LEARNED_MEMORY_NOTICE}`;
  const detail = history + " Source paths, retained data and tool settings may contain private information or secrets." +
    " Share only with trusted recipients. The separate OS credential vault is excluded. Imports start dormant;" +
    " unfinished dataset jobs still need their original sources and are not automatically resumed." +
    " This is a saved-state backup, not a running-process clone.";
  return { includeRawHistory, message, detail };
}
