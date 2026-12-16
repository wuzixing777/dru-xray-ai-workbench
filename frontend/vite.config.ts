import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const apiTarget = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000'

export default defineConfig({
  base: './',
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/health': apiTarget,
      '/tasks': apiTarget,
      '/reviews': apiTarget,
      '/media': apiTarget,
      '/predict': apiTarget,
    },
  },
})
