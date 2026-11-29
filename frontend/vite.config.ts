import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The compiled app is served by FastAPI under /static, so no Node server is needed in production.
export default defineConfig({
  plugins: [react()],
  base: "/static/",
  build: { outDir: "../app/static", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  server: { proxy: { "/api": "http://127.0.0.1:8080", "/health": "http://127.0.0.1:8080" } },
});
