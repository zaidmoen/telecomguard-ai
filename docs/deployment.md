# Deployment checklist

The application has a Django web process, a separate single ML worker, a React static frontend, and persistent storage for SQLite plus trusted Joblib artifacts.

For a classroom demo, use one persistent Linux host/container with a shared backend directory for web and worker. Run migrations and seed_datasets before startup. Set DJANGO_SETTINGS_MODULE=config.settings.production, DJANGO_SECRET_KEY, DJANGO_ALLOWED_HOSTS, DJANGO_CORS_ALLOWED_ORIGINS and configure TLS at the reverse proxy. Use Gunicorn for Django, and python manage.py train_worker for the worker. Set VITE_API_BASE_URL to the API base URL or reverse proxy /api to Django.

Both backend processes must see the same database and artifacts directory. Do not deploy them to unrelated ephemeral filesystems. Run a single worker, supervise it, and investigate interrupted running jobs before resetting them. For a public long-running service, add authentication, durable job recovery, rate limits and migrate SQLite to PostgreSQL.

Verification: load the public catalog, explore data, train all five, compare measured results, restart services and predict using a saved model. No public deployment URL has been verified.
