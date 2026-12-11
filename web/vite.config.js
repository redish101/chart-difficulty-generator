import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Fully static build: model files live in public/model and are fetched relative to
// the page, so the same dist works under a GitHub Pages project path.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    target: "es2022",
  },
});
