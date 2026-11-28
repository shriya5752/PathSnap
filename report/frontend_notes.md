# PathSnap frontend — technical report notes

1. **Architecture.** A single React page keeps trip selection, request status, results and map mode in hooks. A separate API adapter validates boundary data; the map component consumes coordinates, not backend or fixture details.
2. **Design rationale.** The Route Atlas uses editorial typography, warm ivory and thin rules to emphasize the relationship between noisy GPS observations and reconstructed road geometry. Terracotta observations and deep teal geometry make the two layers easy for evaluators to compare.
3. **React and Vite.** Functional components produce the view; Vite supplies the dev server, optimized build and environment-based configuration. CSS handles desktop and narrow-screen layouts.
4. **Leaflet visualization.** React Leaflet renders observations as circles and route pieces as polylines over attributed OpenStreetMap tiles. The viewport fits visible layers, and point popups disclose index and position.
5. **API communication.** The browser reads health and trip-list endpoints and submits only a trip ID for prediction. The adapter accepts the checked-in bare trip list and the provisional envelope; it validates coordinates and preserves arc ID types.
6. **Trip selection.** Choosing another trip cancels the browser request, clears prior prediction state and resets the map. The server may still finish cancelled work; late results are not shown.
7. **Reconstruction display.** Raw GPS, reconstructed, and overlay modes compare the returned layers. Route pieces are not joined. Accuracy and continuity are displayed only when supplied; synthetic fixtures carry no evaluation metrics.
8. **Error handling.** Loading disables duplicate submission. Network, timeout, invalid payload and HTTP errors are surfaced without mock fallback. Empty geometry disables its layer controls.
9. **Deployment.** Laptop 1 serves FastAPI on a trusted LAN; Laptop 2 runs Vite on loopback with a LAN API URL and an exact allowed CORS origin.
10. **Testing.** Use the production build, ESLint, Node adapter checks, and browser workflow in `frontend/README.md`. Record actual test outcomes and the model/data version in the review evidence.
11. **Limitations.** Live observations arrive with the prediction. Basemap tiles require internet. Geometry is limited to the precision and topology supplied by the API. The checked-in Review 1 backend is synthetic and does not establish real-trip accuracy.

## Evidence to add after verification

- [ ] Frontend screenshot, identifying demo or live mode.
- [ ] Actual API response screenshot for a permitted trip, redacted where needed.
- [ ] Real route visualization with backend model and geometry provenance.
- [ ] Two-laptop deployment evidence showing LAN connectivity and browser reconstruction.

Request from Persons 1 and 2: permitted data and trip provenance, coordinate conventions, preprocessing and feature methods, split/evaluation protocol, model version and classifier results backed by actual outputs. Obtain the exact continuity and accuracy definitions, units and evaluation sample size from the responsible owners before quoting values.
