import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server: /api is forwarded to the backend on port 8000
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180,
    strictPort: true,
    proxy: {
      "/api": { target: "http://localhost:8000", changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
});
