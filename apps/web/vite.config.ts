import fs from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

const DEFAULT_DEV_HOST = "127.0.0.1";
const DEFAULT_DEV_API_PORT = 18100;
const prismVersion = fs
  .readFileSync(path.resolve(import.meta.dirname, "../../VERSION"), "utf8")
  .trim();

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiHost = env.PRISM_DEV_API_HOST || DEFAULT_DEV_HOST;
  const apiPort = env.PRISM_DEV_API_PORT || String(DEFAULT_DEV_API_PORT);
  const engineTarget = env.PRISM_DEV_API_ORIGIN || `http://${apiHost}:${apiPort}`;

  return {
    base: "./",
    define: {
      __PRISM_VERSION__: JSON.stringify(prismVersion),
    },
    plugins: [tailwindcss(), react()],
    resolve: {
      alias: {
        "@": path.resolve(import.meta.dirname, "src"),
      },
    },
    server: {
      host: DEFAULT_DEV_HOST,
      port: 5174,
      strictPort: true,
      proxy: {
        "/v1": engineTarget,
        "/admin": engineTarget,
        "/healthz": engineTarget,
        "/dashboard/api": engineTarget,
        "/metrics": engineTarget,
      },
    },
  };
});
