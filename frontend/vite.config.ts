import { cpSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { extname, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const WASM_SRC_DIR = resolve(__dirname, "node_modules/@mediapipe/tasks-vision/wasm");

function mediapipeWasmPlugin(): Plugin {
  const mimeTypes: Record<string, string> = {
    ".wasm": "application/wasm",
    ".js": "application/javascript; charset=utf-8",
  };

  return {
    name: "mediapipe-local-wasm",
    configureServer(server) {
      server.middlewares.use("/mediapipe-wasm", (req, res, next) => {
        const cleanName = (req.url || "").split("?")[0].replace(/^\/+/, "");
        if (!cleanName || cleanName.includes("..") || cleanName.includes("/")) {
          next();
          return;
        }
        const filePath = resolve(WASM_SRC_DIR, cleanName);
        if (!existsSync(filePath)) {
          next();
          return;
        }
        res.setHeader("Content-Type", mimeTypes[extname(filePath)] || "application/octet-stream");
        res.end(readFileSync(filePath));
      });
    },
    writeBundle(options) {
      if (!existsSync(WASM_SRC_DIR)) return;
      const outDir = options.dir || resolve(__dirname, "dist");
      const destDir = resolve(outDir, "mediapipe-wasm");
      mkdirSync(destDir, { recursive: true });
      cpSync(WASM_SRC_DIR, destDir, { recursive: true });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), mediapipeWasmPlugin()],
  build: {
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("realDemoScenarios.json")) return "demo-scenarios";
          if (id.includes("node_modules/@google/genai")) return "vendor-genai";
          if (id.includes("node_modules/@mediapipe/tasks-vision")) return "vendor-mediapipe";
          if (id.includes("node_modules/react")) return "vendor-react";
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
