# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report them privately
through GitHub's **"Report a vulnerability"** button on this repository's
Security tab (private vulnerability reporting).

Include steps to reproduce, the affected version and the impact you expect.
We aim to acknowledge reports within 5 working days.

## Supported versions

Only the latest minor release receives security fixes while Veyra is pre-1.0.

## Deployment notes

By default the serving API has **no authentication**, which suits local development only.
Before exposing it:

- Set `VEYRA_API_KEY` (Helm: `apiKey.existingSecret`). `/recommend`, `/feedback`, `/datasets`
  and `/metrics` then require it in the `X-API-Key` header. Probes and `/metrics/prometheus`
  stay open, so keep the Service internal and let your gateway or mesh handle TLS.
- Set `VEYRA_FEEDBACK_RATE_LIMIT_PER_MINUTE` (Helm default: 120) to cap feedback events per
  user. The count is kept in Redis, so it holds across replicas.
- `POST /datasets/switch` is disabled unless `VEYRA_ADMIN_TOKEN` is set. Keep it disabled with
  several replicas.
- Do not expose Redis (6379) or Qdrant (6333/6334). The bundled `docker-compose.yml` is a
  development stack: it publishes every port on `127.0.0.1` only and has no Redis password.
