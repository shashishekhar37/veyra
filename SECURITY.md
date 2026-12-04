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

The serving API ships **without authentication** on `/recommend` and `/feedback`.
Run it behind your own gateway or service mesh. In particular:

- Set `VEYRA_ADMIN_TOKEN` to enable `POST /datasets/switch`; it is disabled otherwise.
- `/feedback` accepts writes from any caller that can reach it; rate-limit it upstream.
- Do not expose Redis (6379) or Qdrant (6333/6334) ports publicly; the bundled
  `docker-compose.yml` publishes them for local development only.
