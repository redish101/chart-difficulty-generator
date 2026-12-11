import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The Python server (server/app.py) serves web/dist and the API on one origin,
// so relative asset paths keep the build portable.
export default defineConfig({
  plugins: [react()],
  base: "./",
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
