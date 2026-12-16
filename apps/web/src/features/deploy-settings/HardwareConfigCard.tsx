import { Check, Cpu, FolderOpen, Save } from "lucide-react";
import { useEffect, useId, useState } from "react";
import {
  type DesktopHardwarePreferences,
  type HardwareAccelBackend,
  pickDirectory,
  useStudio,
} from "@/shared/platform";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  ErrorRetryBanner,
  Input,
  Label,
  Select,
} from "@/shared/ui";

const ACCEL_BACKEND_OPTIONS: readonly { value: HardwareAccelBackend; label: string }[] = [
  { value: "auto", label: "Auto (Best Available)" },
  { value: "metal", label: "Metal (Apple Silicon)" },
  { value: "cuda", label: "CUDA (NVIDIA)" },
  { value: "rocm", label: "ROCm (AMD)" },
  { value: "cann", label: "CANN (Ascend NPU)" },
  { value: "vulkan", label: "Vulkan" },
  { value: "cpu", label: "CPU Only" },
];

const DEFAULT_HARDWARE_PREFS: DesktopHardwarePreferences = {
  accel_backend: "auto",
  vram_utilization_cap: 0.92,
  radix_l2_pinned_gb: 8,
  prism_cache_dir: "",
  hal_plugin_dir: "",
};

/** Desktop-only local engine hardware, VRAM budget, Radix L2 pin, and HAL plugin path config. */
export function HardwareConfigCard() {
  const { isDesktop, capabilities, desktopState, setHardwareConfig } = useStudio();
  const baseId = useId();

  const persisted = desktopState?.preferences.hardware ?? DEFAULT_HARDWARE_PREFS;
  const [accelBackend, setAccelBackend] = useState<HardwareAccelBackend>(persisted.accel_backend);
  const [vramCap, setVramCap] = useState<string>(String(persisted.vram_utilization_cap));
  const [radixL2Gb, setRadixL2Gb] = useState<string>(String(persisted.radix_l2_pinned_gb));
  const [cacheDir, setCacheDir] = useState<string>(persisted.prism_cache_dir);
  const [halPluginDir, setHalPluginDir] = useState<string>(persisted.hal_plugin_dir);

  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [savedFlag, setSavedFlag] = useState(false);

  useEffect(() => {
    const hw = desktopState?.preferences.hardware;
    if (!hw) {
      return;
    }
    setAccelBackend(hw.accel_backend);
    setVramCap(String(hw.vram_utilization_cap));
    setRadixL2Gb(String(hw.radix_l2_pinned_gb));
    setCacheDir(hw.prism_cache_dir);
    setHalPluginDir(hw.hal_plugin_dir);
  }, [desktopState?.preferences.hardware]);

  if (!isDesktop) {
    return null;
  }

  const handleBrowse = async (target: "cache" | "hal") => {
    try {
      const dir = await pickDirectory(
        target === "cache" ? "Select Prism Cache Directory" : "Select HAL Plugin Directory",
      );
      if (!dir) {
        return;
      }
      if (target === "cache") {
        setCacheDir(dir);
      } else {
        setHalPluginDir(dir);
      }
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSave = async () => {
    setSaveError(null);
    setSavedFlag(false);

    const trimmedVram = vramCap.trim();
    const parsedVram = Number(trimmedVram);
    if (!trimmedVram || !Number.isFinite(parsedVram) || parsedVram < 0.2 || parsedVram > 0.98) {
      setSaveError("VRAM utilization cap must be between 0.20 and 0.98.");
      return;
    }
    const trimmedRadix = radixL2Gb.trim();
    const parsedRadixGb = Number(trimmedRadix);
    if (!trimmedRadix || !Number.isInteger(parsedRadixGb) || parsedRadixGb < 0) {
      setSaveError("Radix L2 pinned memory (GB) must be a non-negative integer.");
      return;
    }

    setSaving(true);
    try {
      await setHardwareConfig({
        accel_backend: accelBackend,
        vram_utilization_cap: parsedVram,
        radix_l2_pinned_gb: parsedRadixGb,
        prism_cache_dir: cacheDir.trim(),
        hal_plugin_dir: halPluginDir.trim(),
      });
      setSavedFlag(true);
      window.setTimeout(() => setSavedFlag(false), 2_000);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Local Engine Hardware Config</CardTitle>
          <CardDescription>
            Configure accelerator backend, VRAM utilization cap, L2 Radix pinned pool, and local
            cache paths for the in-process desktop engine.
          </CardDescription>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="outline">
            <Cpu className="h-3 w-3" aria-hidden="true" />
            <span>{accelBackend}</span>
          </Badge>
          {desktopState?.hardware_restart_required ? (
            <Badge variant="double">Restart Required</Badge>
          ) : null}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {saveError ? <ErrorRetryBanner title="Hardware Config Error" message={saveError} /> : null}

        {desktopState?.hardware_restart_required ? (
          <div
            role="status"
            className="rounded-[var(--radius-sm)] border border-dashed border-[var(--border-strong)] bg-[var(--surface-subtle)] px-3 py-2 text-xs text-[var(--fg-primary)]"
          >
            Hardware configuration saved. Restart the desktop engine to apply backend, VRAM cap, or
            plugin directory changes.
          </div>
        ) : null}

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-accel-backend`}>Accelerator Backend</Label>
            <Select
              id={`${baseId}-accel-backend`}
              value={accelBackend}
              onChange={(e) => setAccelBackend(e.target.value as HardwareAccelBackend)}
              className="font-mono text-xs"
            >
              {ACCEL_BACKEND_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </Select>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-vram-cap`}>VRAM Utilization Cap (0.20–0.98)</Label>
            <Input
              id={`${baseId}-vram-cap`}
              type="number"
              min="0.20"
              max="0.98"
              step="0.01"
              value={vramCap}
              onChange={(e) => setVramCap(e.target.value)}
              className="font-mono text-xs tabular-nums"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor={`${baseId}-radix-l2`}>Radix L2 Pinned RAM (GB)</Label>
            <Input
              id={`${baseId}-radix-l2`}
              type="number"
              min="0"
              step="1"
              value={radixL2Gb}
              onChange={(e) => setRadixL2Gb(e.target.value)}
              className="font-mono text-xs tabular-nums"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="flex items-end gap-2">
            <div className="flex-1 space-y-1.5">
              <Label htmlFor={`${baseId}-cache-dir`}>Prism Cache Directory</Label>
              <Input
                id={`${baseId}-cache-dir`}
                value={cacheDir}
                onChange={(e) => setCacheDir(e.target.value)}
                placeholder="Default OS cache directory"
                className="font-mono text-xs"
              />
            </div>
            {capabilities.supportsFilePicker ? (
              <Button
                variant="secondary"
                size="md"
                onClick={() => void handleBrowse("cache")}
                aria-label="Browse Prism cache directory"
                leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Dir
              </Button>
            ) : null}
          </div>

          <div className="flex items-end gap-2">
            <div className="flex-1 space-y-1.5">
              <Label htmlFor={`${baseId}-hal-dir`}>HAL Plugin Directory</Label>
              <Input
                id={`${baseId}-hal-dir`}
                value={halPluginDir}
                onChange={(e) => setHalPluginDir(e.target.value)}
                placeholder="Default bundled HAL plugin path"
                className="font-mono text-xs"
              />
            </div>
            {capabilities.supportsFilePicker ? (
              <Button
                variant="secondary"
                size="md"
                onClick={() => void handleBrowse("hal")}
                aria-label="Browse HAL plugin directory"
                leftIcon={<FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Dir
              </Button>
            ) : null}
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 pt-1">
          {savedFlag ? <Badge variant="solid">Saved</Badge> : null}
          <Button
            variant="primary"
            size="sm"
            loading={saving}
            onClick={() => void handleSave()}
            leftIcon={
              savedFlag ? (
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Save className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
          >
            Save Hardware Config
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
