import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In development Vite serves the UI and proxies /api to FastAPI (default :8000; set
// SAHAYATRI_API to use another port). In production FastAPI serves dist/ itself.
const apiTarget = process.env.SAHAYATRI_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target: apiTarget }, "/health": { target: apiTarget } },
  },
  build: {
    outDir: "dist",
    // mermaid is loaded with import() only when "Under the hood" opens; its chunks are big.
    chunkSizeWarningLimit: 1600, // the largest (elk layout) is only fetched if a diagram needs it
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    css: { modules: { classNameStrategy: "non-scoped" } },
  },
});
