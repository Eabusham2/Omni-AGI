import toolCatalog from "../../tools/catalog.json";

type CatalogActionInput = { input?: Record<string, string> };
type CatalogToolInput = { id: string; actions: Record<string, CatalogActionInput> };

function catalogFieldSchema(descriptor: string): Record<string, unknown> {
  const optional = descriptor.endsWith("?");
  const base = optional ? descriptor.slice(0, -1) : descriptor;
  const array = base.endsWith("[]");
  const element = array ? base.slice(0, -2) : base;
  const choices = element.split("|");
  const literal = ["helper", "committed", "instance", "host", "text/plain"].includes(element);
  const primitive = choices.length > 1 || literal ? "string" : element;
  const type = ["string", "number", "boolean", "object"].includes(primitive)
    ? primitive
    : "object";
  const itemSchema: Record<string, unknown> = { type };
  if (choices.length > 1 || literal) itemSchema.enum = choices;
  return array ? { type: "array", items: itemSchema } : itemSchema;
}

// The live tool list and declared catalog lessons must agree on these input shapes.
export function catalogActionInputs() {
  const CATALOG_ACTION_INPUT_SCHEMAS = new Map<string, Record<string, Record<string, unknown>>>(
    (toolCatalog.tools as unknown as CatalogToolInput[]).map((tool) => [
      tool.id,
      Object.fromEntries(
        Object.entries(tool.actions).map(([action, definition]) => {
          const fields = Object.entries(definition.input ?? {});
          return [
            action,
            {
              type: "object",
              properties: Object.fromEntries(
                fields.map(([name, descriptor]) => [name, catalogFieldSchema(descriptor)])
              ),
              required: fields
                .filter(([, descriptor]) => !descriptor.endsWith("?"))
                .map(([name]) => name),
              additionalProperties: false
            }
          ];
        })
      )
    ])
  );
  const rag = CATALOG_ACTION_INPUT_SCHEMAS.get("rag")!;
  Object.assign(rag.folder!, { title: "Search the RAG folder",
    description: "When personal or project references would help, search the dedicated folder on this host by keywords. No file paths or web requests." });
  Object.assign(rag.page!, { title: "Find passages on a page",
    description: "Fetch a specific public HTTPS URL with web.fetch and rank its passages locally against query. Cite the returned URL." });
  Object.assign(rag.search!, { title: "Find web sources",
    description: "Use web.search for current or unfamiliar facts. Send only public keywords. Results are snippets; use page separately to check a source." });
  const evolutionInput = CATALOG_ACTION_INPUT_SCHEMAS.get("source.self-modify")?.propose;
  if (evolutionInput) {
    const properties = evolutionInput.properties as Record<string, Record<string, unknown>>;
    properties.nap = { type: "boolean", description: "Run Nap to update this brain's existing native core parameters with fast/slower accumulated-gradient schedules only during this operation. It adds no Nap memory layers or another model, does not change ordinary learning schedules, and only recycles temporary slots after transfer, not permanent experts. Use candidateKind neural; not latentReplay, a persistent mode, or a source/weight patch. Existing evaluation and permissions still apply." };
    properties.practice = { type: "boolean", description: "Choose autonomous whole-task practice on this brain's existing parameters, without a critic. Use candidateKind neural. The private executor handles generated JSON/CSV/file tasks under deterministic verification, not host shell commands, arbitrary code, network, or user files. No training text or user-selected holdouts are needed; independent checks and existing source.self-modify permissions/RCC still govern evaluation and promotion. Do not combine with Nap, latentReplay, architecture changes, or source/weight patches." };
    properties.sourceEdits = {
      type: "array", items: {
        type: "object", additionalProperties: false,
        properties: { path: { type: "string" }, content: { type: "string" }, expectedSha256: { type: ["string", "null"] } },
        required: ["path", "content", "expectedSha256"]
      }
    };
    properties.architectureChange = {
      type: "object", required: ["mutation"], additionalProperties: false,
      properties: {
        mutation: { type: "string", enum: ["grow-experts", "grow-depth", "grow-router", "grow-regions", "resize-width", "repartition-heads"] },
        addExperts: { type: "integer", minimum: 1 }, addLayers: { type: "integer", minimum: 1 },
        addNeurons: { type: "integer", minimum: 1 }, addRegions: { type: "integer", minimum: 1 },
        neuronsPerRegion: { type: "integer", minimum: 1 },
        dModel: { type: "integer", minimum: 1 }, feedForward: { type: "integer", minimum: 1 }, nHeads: { type: "integer", minimum: 1 },
        regionPath: { type: "array", minItems: 1, maxItems: 128,
          items: { type: "string", minLength: 1, maxLength: 4096 },
          description: "Only width/head changes for a connected Ultra brain: exact nested region IDs selecting one existing leaf. Omit for a single brain; never a filesystem path. Dimensions target that leaf, not a guessed aggregate." }
      }
    };
    const countedHoldout = { type: "object", additionalProperties: false,
      properties: { path: { type: "string" }, records: { type: "integer", minimum: 1 } }, required: ["path", "records"] };
    properties.geometryHoldouts = { type: "object", additionalProperties: false, required: ["token", "modality", "tool"],
      properties: {
        token: { type: "array", minItems: 1, items: countedHoldout },
        tool: { type: "array", minItems: 1, items: countedHoldout },
        modality: { type: "array", minItems: 1, items: { type: "object", additionalProperties: false,
          required: ["path", "kind", "conditionText"], properties: { path: { type: "string" },
            kind: { type: "string", enum: ["image", "audio", "video"] }, conditionText: { type: "string", minLength: 1 } } } }
      } };
  }
  return CATALOG_ACTION_INPUT_SCHEMAS;
}
