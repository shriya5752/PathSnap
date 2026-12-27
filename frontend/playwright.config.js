import { defineConfig, devices } from '@playwright/test'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))
const apiPort = Number(process.env.PATHSNAP_TEST_API_PORT || 8767)
const uiPort = Number(process.env.PATHSNAP_TEST_UI_PORT || 5178)
const api = `http://127.0.0.1:${apiPort}`
const frontend = `http://127.0.0.1:${uiPort}`

export default defineConfig({
  testDir: './e2e',
  timeout: 45000,
  workers: 1,
  use: { baseURL: frontend, channel: process.env.PATHSNAP_BROWSER_CHANNEL || undefined },
  webServer: [
    {
      command: `python -m uvicorn backend.main:app --host 127.0.0.1 --port ${apiPort}`,
      cwd: root,
      url: `${api}/ready`,
      timeout: 60000,
      env: {
        PATHSNAP_MODE: 'trained',
        PATHSNAP_TRIP_ROOT: fileURLToPath(new URL('../sample_data', import.meta.url)),
        PATHSNAP_MODEL: fileURLToPath(new URL('../artifacts/person2/hgb_full_train.joblib', import.meta.url)),
        PATHSNAP_EVALUATE_REFERENCE: '1',
        PATHSNAP_EXTRA_ORIGINS: frontend,
      },
    },
    {
      command: `node node_modules/vite/bin/vite.js --host 127.0.0.1 --port ${uiPort} --strictPort`,
      url: frontend,
      timeout: 60000,
      env: { VITE_API_URL: api, VITE_DEMO_MODE: 'false' },
    },
  ],
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 1100 } } },
    { name: 'tablet', use: { viewport: { width: 800, height: 1100 } } },
    { name: 'mobile', use: { ...devices['iPhone 13'], defaultBrowserType: 'chromium', reducedMotion: 'reduce' } },
  ],
})
