import react from '@vitejs/plugin-react'
import process from 'node:process'

if (process.env.VERCEL === '1') {
  const api = process.env.VITE_API_URL ?? ''
  if (!/^https:\/\/[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$/.test(api) || process.env.VITE_DEMO_MODE === 'true') {
    throw new Error('Vercel needs VITE_API_URL set to the HTTPS API origin without a trailing slash and fixture mode disabled.')
  }
}
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
})
