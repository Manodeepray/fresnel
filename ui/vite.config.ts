import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  // Ship source maps so a production error trace names real files and lines
  // (a minified "W is not a function" is otherwise undebuggable remotely).
  build: { sourcemap: true },
  resolve: {
    alias: { '@': path.resolve(__dirname, 'src') },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        ws: true, // the run stream (/api/ws/runs/{id}) is a WebSocket
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
})
