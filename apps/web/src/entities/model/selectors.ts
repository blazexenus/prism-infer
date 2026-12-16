import type { ModelSpec, ModelTaskKind, ReconcileModelState } from "@prism-infer/sdk";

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

/** Format `<option>` label for a selectable runtime model, marking sleeping models as on-demand. */
export function formatSelectableModelLabel(
  model: Pick<ReconcileModelState, "model_id" | "runtime_status">,
): string {
  return model.runtime_status === "sleeping" ? `${model.model_id} (on-demand)` : model.model_id;
}
