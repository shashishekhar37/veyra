# Deploying Veyra on Kubernetes (single cluster)

This guide runs the Veyra API as a horizontally scaled Deployment with the Helm chart in
[`deploy/helm/veyra`](../../deploy/helm/veyra). Running across several clusters is covered in
[multi-cluster.md](multi-cluster.md).

> **Status.** The chart is validated in CI (`helm lint`, rendering, Kubernetes schema checks)
> and the multi-replica behaviour is covered by tests, but it has not yet been run against a
> production cluster. Please report what you find.

## What runs where

| Component | Kind | Notes |
| :--- | :--- | :--- |
| API (`GET /recommend`, `POST /feedback`) | Deployment + HorizontalPodAutoscaler | Stateless; each pod also runs a stream worker |
| Seed | Job (Helm hook on install, upgrade, rollback) | Loads one model version into Qdrant and empty Redis |
| Redis 7 | **You provide it** | Sessions, recently seen items, trending scores, event stream |
| Qdrant | **You provide it** | One collection per model version |
| Model artifacts | Image, volume or object storage | Output of `veyra-train` |

## 1. Redis and Qdrant

Use managed services or in-cluster installs. For Qdrant, the official chart works:

```bash
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm install veyra-qdrant qdrant/qdrant --namespace veyra --create-namespace
```

For Redis, use a managed Redis 7 or the chart/operator your platform team supports. Configure it
for this workload:

- **Do not use an evicting `maxmemory-policy`** such as `allkeys-lru`: it can silently drop the
  event stream and user sessions. Use `noeviction` (as `docker-compose.yml` does) and size
  memory instead.
- **Enable persistence** (AOF) if losing live sessions and trending scores on a restart matters.
- Put the URL, with password, in a Secret: `kubectl create secret generic veyra-redis
  --from-literal=redis-url='redis://:PASSWORD@redis-master:6379/0'`.

## 2. Build the image

```bash
docker build -t <registry>/veyra:0.1.0 .
docker push <registry>/veyra:0.1.0
```

The image contains only `veyra-recsys[serve]` (no PyTorch or LightGBM) and runs as user 10001.

## 3. Choose where the model artifacts come from

Every API pod and the seed Job must read the same artifacts directory (`veyra-train` output).

| `artifacts.source` | How | Good for |
| :--- | :--- | :--- |
| `initContainer` (default) | An init container downloads a pinned version into an `emptyDir` | Object storage (S3, GCS, Azure Blob) |
| `image` | Build `FROM <registry>/veyra:0.1.0` and `COPY artifacts/ /app/artifacts/` | Simple, immutable releases |
| `volume` | Mount an existing PersistentVolumeClaim read-only | ReadOnlyMany storage you already have |

Example for S3 (credentials via IRSA, Workload Identity or `extraEnv`):

```yaml
artifacts:
  source: initContainer
  initContainer:
    image: amazon/aws-cli:2.22.0
    command: ["sh", "-c", "aws s3 sync s3://my-bucket/veyra/models/2026-12-03 \"$ARTIFACTS_DIR\""]
```

Always point at an immutable, versioned location: two pods must never see different files
under the same release.

## 4. Install

Create an API key first; callers then send it in the `X-API-Key` header:

```bash
kubectl -n veyra create secret generic veyra-api-key \
  --from-literal=api-key="$(openssl rand -hex 32)"

helm install veyra deploy/helm/veyra --namespace veyra \
  --set image.repository=<registry>/veyra --set image.tag=0.1.0 \
  --set redis.existingSecret=veyra-redis \
  --set qdrant.url=http://veyra-qdrant:6333 \
  --set apiKey.existingSecret=veyra-api-key \
  -f my-artifacts-values.yaml
```

The chart also limits feedback to 120 events per user per minute across all pods
(`config.VEYRA_FEEDBACK_RATE_LIMIT_PER_MINUTE`; `"0"` turns it off).

What happens:

1. The **seed Job** loads the artifacts and writes a new Qdrant collection named after the model
   version (`veyra_items-<fingerprint>`), plus items, sessions and trending scores into Redis if
   it is empty. A Redis lock makes concurrent seeders safe.
2. **API pods** start, load the ONNX models and report Ready on `GET /readyz` only when Redis
   answers and their version's collection is fully seeded.
3. The **HorizontalPodAutoscaler** scales between 2 and 10 replicas on CPU (target 70%).

## 5. Upgrading the model

Train, upload the new artifacts to a new location, then `helm upgrade` with the new path:

1. The pre-upgrade seed Job creates the new version's collection next to the old one.
2. The Deployment rolls with `maxUnavailable: 0`: old pods keep querying the old collection,
   new pods query the new one. No request ever mixes one version's user encoder with another
   version's item vectors.
3. The Job keeps the two newest collections (`seed.pruneKeep`), so `helm rollback` to the
   previous version works immediately.

**Redis state is shared across versions.** Live sessions, recently seen items and trending
scores carry over, which is what you want for compatible models. If a new model changes the
VAE latent size, or you want sessions rebuilt from the new training data, run the seed with
`--force` (it drops live sessions and trending scores):

```bash
kubectl -n veyra run veyra-reseed --rm -it --restart=Never --image=<registry>/veyra:0.1.0 \
  --env=VEYRA_QDRANT_URL=... --env=VEYRA_REDIS_URL=... -- python -m services.api.seed --force
```

## Operations

| Endpoint | Use |
| :--- | :--- |
| `GET /livez` | Liveness probe. Never checks Redis or Qdrant, so a store outage doesn't restart every pod |
| `GET /readyz` | Readiness probe. 503 until models are loaded, Redis answers and the collection is complete |
| `GET /metrics/prometheus` | Prometheus metrics; pods carry `prometheus.io/*` annotations |

Feedback processing across replicas:

- Every pod runs a stream worker with its own consumer name (`<pod name>-<pid>`), so Redis
  spreads events across pods and tracks each pod's unacknowledged events separately.
- If a pod dies while handling events, another pod claims them after
  `VEYRA_WORKER_CLAIM_IDLE_MS` (default 60 s). Processing is at-least-once.
- An event that fails to process goes to the `veyra:events:dead` stream instead of being
  retried forever; watch `veyra_worker_events_failed_total`.
- Consumers of pods that are gone are removed from the consumer group automatically.

Keep `POST /datasets/switch` disabled (no `adminToken`): with several replicas it would change
only the pod that received the request. Roll out new models with `helm upgrade` instead.

## Sizing

Measured on a laptop CPU with in-process stores, so treat these as a starting point:

| Catalog | Engine P99 latency | Notes |
| :--- | ---: | :--- |
| MovieLens 1M (3.9k items) | ~8 ms | |
| MovieLens 25M (62k items) | ~17 ms | In-memory Qdrant without HNSW; a Qdrant server should be faster |

Defaults request 0.5 CPU and 768 MiB per pod with a 1.5 GiB limit. Memory grows with catalog
size (the item tables are held in memory); check `kubectl top pods` after loading your catalog
and adjust `resources`.
