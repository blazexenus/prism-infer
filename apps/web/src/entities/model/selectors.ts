import type {
  ModelListItem,
  ModelSpec,
  ModelTaskKind,
  ReconcileModelState,
} from "@prism-infer/sdk";

export const CHAT_TASK_KINDS: readonly ModelTaskKind[] = ["chat", "chat_multimodal"];

/** Filter runtime pool models to ready/sleeping entries matching allowed task kinds. */
export function filterSelectableModels(
  models: readonly ReconcileModelState[],
  loadedSpecs: readonly ModelSpec[],
  allowedTasks: readonly ModelTaskKind[],
): ReconcileModelState[] {
  const specMap = new Map<string, ModelSpec>();
  for (const spec of loadedSpecs) {
    specMap.set(spec.id, spec);
  }
  const allowed = new Set<ModelTaskKind>(allowedTasks);

  return models.filter((model) => {
    if (model.runtime_status !== "ready" && model.runtime_status !== "sleeping") {
      return false;
    }
    const spec = specMap.get(model.model_id);
    if (!spec?.task) {
      return true;
    }
    return allowed.has(spec.task);
  });
}

/**
 * Filter `/v1/models` items to selectable (`ready` or `sleeping`) models matching `allowedTasks`.
 *
 * When a legacy server omits `task` (or returns `null`), the model is retained gracefully so
 * inference remains usable in degraded compatibility mode.
 */
export function filterModelListItems(
  items: readonly ModelListItem[],
  allowedTasks: readonly ModelTaskKind[],
): ModelListItem[] {
  const allowed = new Set<ModelTaskKind>(allowedTasks);

  return items.filter((item) => {
    if (
      item.runtime_status !== undefined &&
      item.runtime_status !== "ready" &&
      item.runtime_status !== "sleeping"
    ) {
      return false;
    }
    if (!item.task) {
      return true;
    }
    return allowed.has(item.task);
  });
}

/** Returns true when at least one `/v1/models` item lacks `task` metadata (legacy server). */
export function hasLegacyUntypedModels(items: readonly ModelListItem[]): boolean {
  return items.some((item) => item.task === undefined || item.task === null);
}

/** Format `<option>` label for a selectable runtime model or `ModelListItem`. */
export function formatSelectableModelLabel(
  model:
    | Pick<ReconcileModelState, "model_id" | "runtime_status">
    | Pick<ModelListItem, "id" | "runtime_status" | "task">,
): string {
  const modelId = "id" in model ? model.id : model.model_id;
  const qualifiers: string[] = [];
  if (model.runtime_status === "sleeping") {
    qualifiers.push("on-demand");
  }
  if ("id" in model && (model.task === undefined || model.task === null)) {
    qualifiers.push("task unspecified");
  }
  return qualifiers.length > 0 ? `${modelId} (${qualifiers.join(", ")})` : modelId;
}
