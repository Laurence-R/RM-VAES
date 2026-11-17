import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the API to the LOD server (7860) by default.
// For the ROD page: `API_PORT=7861 npm run dev`, then open /rod.html.
const api = `http://127.0.0.1:${process.env.API_PORT ?? "7860"}`;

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
      "/api": api,
      "/media": api,
    },
  },
});
