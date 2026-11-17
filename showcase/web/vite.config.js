import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        rod: resolve(import.meta.dirname, "rod.html"),
      },
    },
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:7860",
      "/media": "http://127.0.0.1:7860",
    },
  },
});
