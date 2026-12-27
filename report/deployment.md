# Route Atlas deployment guide

This is a personal portfolio demo. Use one [Render Free web service](https://render.com/docs/free) and one [Vercel Hobby project](https://vercel.com/docs/plans/hobby) within their usage limits. Confirm the displayed plan before creating either. No database, disk, GPU, paid domain or private GPS inputs are required.

## Local preflight

From the repository root with Docker running, use two PowerShell windows. The example origin is only for testing CORS. The container listens on loopback on the host.

```powershell
docker build -t pathsnap:local .
docker run --rm --memory=512m --memory-swap=512m --cpus=0.1 -p 127.0.0.1:18073:10000 -e PATHSNAP_EXTRA_ORIGINS=https://pathsnap.example.org pathsnap:local
```

In the second window, verify the API. Use the same checks later with the actual Render URL.

```powershell
$api = 'http://127.0.0.1:18073'
Invoke-RestMethod "$api/ready"
Invoke-RestMethod "$api/trips"
foreach ($id in '00001001','00001002','00001003') {
  $body = @{trip_id=$id} | ConvertTo-Json
  $r = Invoke-RestMethod "$api/predict" -Method Post -ContentType application/json -Body $body
  if ($r.inference_mode -ne 'trained' -or $r.trip_id -ne $id) { throw "Unexpected prediction for $id" }
  if ($id -eq '00001002' -and $null -ne $r.metrics.accuracy) { throw 'Unexpected reference accuracy' }
  if ($id -eq '00001003' -and $r.predicted_route_blocks.Count -ne 2) { throw 'Expected two blocks' }
  $r | Select-Object trip_id,model_name,inference_mode,inference_ms
}
```

Stop the container with Ctrl+C. For local browser tests, follow the [README](../README.md#tests-and-configuration). If the default ports are busy, set `$env:PATHSNAP_TEST_API_PORT='8967'` and `$env:PATHSNAP_TEST_UI_PORT='5378'` before running Playwright.

## First cloud launch

Start only after the deployment files have reached the intended production branch and you are ready to publish. Creating either project starts a deployment.

1. **Render** — Create a Blueprint from this repository's `main` branch using [render.yaml](../render.yaml). Confirm one free Docker web service with the repository root as build context and `/ready` as health check. Set `PATHSNAP_EXTRA_ORIGINS` to the exact production frontend origin if known. Otherwise use `https://pending.invalid` temporarily to avoid granting cross-origin access to an unclaimed hostname. Record the assigned HTTPS API origin. Run the checks above against it.
2. **Vercel** — Import the same repository with production branch `main`, root directory `frontend`, framework Vite and Node.js 22.x. [vercel.json](../frontend/vercel.json) sets install, build and output. Set `VITE_API_URL` to the assigned Render HTTPS origin and `VITE_DEMO_MODE=false` before building. Use no path or trailing slash. Vite embeds these values in the public bundle. Never put credentials in them. Record the stable production domain.
3. **Render** — Replace the temporary origin with the exact Vercel HTTPS origin, without a trailing slash. Save and redeploy. For multiple trusted domains, use a comma-separated list. Preview domains are intentionally excluded unless explicitly added. CORS limits browser access only. Anyone can call the public API directly.
4. **Browser verification** — Open the production site in a signed-out window. Confirm trained readiness, reconstruct each journey and check the request host in Network. Check Urban Turns reference metrics, Parallel Roads N/A and the open break between the two Signal Gap blocks. Repeat after more than 15 idle minutes to check a real cold start.

## Runtime safeguards and troubleshooting

- The [Dockerfile](../Dockerfile) sets public trained mode, the bundled model and sample paths, reference evaluation, one worker and single-thread numerical libraries. Keep these defaults. The [build allowlist](../.dockerignore) excludes unrelated data, local credentials, academic reports and import tools. Changing the sample catalog requires reviewing the allowlist and public trip check together.
- Free instances sleep after inactivity. The client waits for readiness before fetching trips. It allows three readiness requests of up to 60 seconds each, with 3- and 6-second pauses after transient failures. Predictions have a 45-second timeout and require manual retry. A tab left open during inactivity may need a retry after the server wakes.
- If readiness fails, inspect Render startup logs and the assigned port. If direct requests work but the browser fails, compare the browser origin with the Render variable and rebuild Vercel after any API URL change. Never enable fixtures to mask a failure.
- [Render auto-deploys](https://render.com/docs/blueprint-spec) are disabled for application commits. Review Blueprint sync settings separately. Vercel Git integration can create preview and production deployments on pushes after linking. Review these settings before connecting the project. Keep both services on compatible revisions when rolling back.
