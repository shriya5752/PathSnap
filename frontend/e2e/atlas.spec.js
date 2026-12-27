import { expect, test } from '@playwright/test'
import process from 'node:process'
import { resolve } from 'node:path'

async function reconstruct(page, button = 'Reconstruct route') {
  const response = page.waitForResponse(item => item.url().endsWith('/predict') && item.request().method() === 'POST')
  await page.getByRole('button', { name: button }).click()
  const prediction = await response
  expect(prediction.ok()).toBe(true)
  const payload = await prediction.json()
  expect(payload.inference_mode).toBe('trained')
  expect(payload.inference_ms).toBeGreaterThanOrEqual(0)
  return payload
}

test('selects real journeys and renders both Signal Gap blocks independently', async ({ page }, testInfo) => {
  await page.goto('/')
  await expect(page.getByText('Trained model ready', { exact: true })).toBeVisible()
  const urban = page.getByRole('radio', { name: /Urban Turns/ })
  await expect(urban).toBeChecked()
  await urban.focus()
  await urban.press('ArrowDown')
  await expect(page.getByRole('radio', { name: /Parallel Roads/ })).toBeChecked()

  const parallel = await reconstruct(page)
  expect(parallel.trip_id).toBe('00001002')
  expect(parallel.metrics.accuracy).toBeNull()
  await expect(page.getByText('This journey has no reference route.', { exact: false })).toBeVisible()
  const map = page.getByRole('region', { name: 'Interactive journey map' })
  const renderedRoutes = map.locator('.atlas-route-block')
  await expect(renderedRoutes).toHaveCount(1)

  await page.getByRole('radio', { name: /Signal Gap/ }).check()
  const signalGap = await reconstruct(page)
  expect(signalGap.trip_id).toBe('00001003')
  expect(signalGap.predicted_route_blocks).toHaveLength(2)
  await expect(renderedRoutes).toHaveCount(2)
  await expect(map.locator('.atlas-block-break')).toBeVisible()
  for (const path of await renderedRoutes.all()) {
    await expect(path).toHaveAttribute('d', /^M[^M]+$/)
    await expect(path).toHaveAttribute('stroke-width', '5')
    expect(await path.evaluate(element => element.getTotalLength())).toBeGreaterThan(0)
  }
  await expect(page.getByText('2 decoded blocks. The map leaves breaks unconnected.')).toBeVisible()
  await expect(map.getByTitle('Route start')).toBeVisible()
  await expect(map.getByTitle('Route end')).toBeVisible()

  const layers = page.getByRole('group', { name: 'Map layers' })
  await layers.getByRole('button', { name: 'GPS', exact: true }).click()
  await expect(renderedRoutes).toHaveCount(0)
  await expect(map.getByTitle('GPS start')).toBeVisible()
  await layers.getByRole('button', { name: 'Route', exact: true }).click()
  await expect(renderedRoutes).toHaveCount(2)
  await layers.getByRole('button', { name: 'Overlay' }).click()
  await expect(renderedRoutes).toHaveCount(2)
  const network = page.getByRole('checkbox', { name: 'Generated road network' })
  await network.uncheck()
  await expect(renderedRoutes).toHaveCount(2)
  await network.check()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    (await page.viewportSize()).width,
  )

  if (process.env.PATHSNAP_SCREENSHOTS && testInfo.project.name !== 'tablet') {
    await page.evaluate(async () => { await document.fonts.ready })
    await page.screenshot({
      path: resolve(process.env.PATHSNAP_SCREENSHOTS, `signal-gap-${testInfo.project.name}.png`),
      fullPage: true,
    })
  }
})

test('explains a slow start and waits for trained readiness before requesting trips', async ({ page }) => {
  let requestedTrips = false
  page.on('request', request => {
    if (request.url().endsWith('/trips')) requestedTrips = true
  })
  let release
  const gate = new Promise(resolve => { release = resolve })
  await page.route('**/ready', async route => {
    await gate
    await route.continue()
  })
  await page.goto('/')
  try {
    await expect(page.getByText(/Waiting for the inference server/)).toBeVisible()
    expect(requestedTrips).toBe(false)
  } finally {
    release()
  }
  await expect(page.getByText('Trained model ready', { exact: true })).toBeVisible()
  expect(requestedTrips).toBe(true)
})

test('reports catalog and prediction failures and retries using the trained API', async ({ page }) => {
  await page.route('**/trips', route => route.abort())
  await page.goto('/')
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByText('API unavailable', { exact: true })).toBeVisible()
  await page.unroute('**/trips')
  await page.getByRole('button', { name: 'Retry connection' }).click()
  await expect(page.getByText('Trained model ready', { exact: true })).toBeVisible()

  await page.route('**/predict', route => route.abort())
  await page.getByRole('button', { name: 'Reconstruct route' }).click()
  await expect(page.getByRole('alert')).toContainText('Could not reach the API')
  await page.unroute('**/predict')
  const recovered = await reconstruct(page, 'Retry reconstruction')
  expect(recovered.trip_id).toBe('00001001')
  await expect(page.getByText('Reconstruction complete', { exact: true })).toBeVisible()
  await expect(page.getByRole('alert')).toHaveCount(0)
})
