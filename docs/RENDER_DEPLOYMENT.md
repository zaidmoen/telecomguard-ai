# Deploy TelecomGuard AI on Render

This Blueprint creates two services: a free Python web service and a React static site.
No separate database is required for this demo. SQLite is ephemeral and the predefined
dataset registry is recreated on startup; do not use this setup for persistent user data.

1. Open https://dashboard.render.com/ and select **New > Blueprint**.
2. Connect the GitHub repository `zaidmoen/telecomguard-ai`. Select the branch containing
   `render.yaml` (`feat/render-deployment`, or `main` after merging).
3. When prompted, set:
   - `DJANGO_CORS_ALLOWED_ORIGINS=https://telecomguard-ai-web.onrender.com`
   - `VITE_API_BASE_URL=https://telecomguard-ai-api.onrender.com/api/v1`
   These are intended names, not guaranteed assigned URLs. If Render adds suffixes
   or names differ, replace the environment values with the actual service URLs.
   Do not add a trailing slash to the CORS origin. Rebuild the static site after updating its API URL.
4. Apply the Blueprint and wait for both deployments. The backend build refits the
   five selected pipelines on the original training split using the committed CV-selected
   hyperparameters and thresholds, then serializes and reload-checks each artifact.
   It does not repeat the expensive search. Missing model artifacts cause an error
   rather than silently training in a public request.
5. Open the backend URL plus `/api/v1/health/`, then
   `/api/v1/predictions/metrics/?algorithm=xgboost`. Open the frontend and try the
   Model Comparison and Prediction Lab (including all five algorithms).
6. Submit the actual frontend URL on Moodle alongside the requested repository, report
   and video, after checking it from an incognito window.

The build uses the recorded ML dependency versions and computes test results from
the deployed fitted pipelines; numerical differences across platforms are possible.
The free backend can sleep after inactivity and may take a minute to wake up.
If the build or runtime runs out of memory, inspect the logs before selecting a paid
plan; do not assume the free instance is sufficient until verified.
