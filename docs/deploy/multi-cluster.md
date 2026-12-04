# Running Veyra across several Kubernetes clusters

Start with [kubernetes.md](kubernetes.md): each cluster runs the same chart. What changes across
clusters is where state lives. Veyra has three kinds of state, and they need different answers:

| State | Where | Changes | Across clusters |
| :--- | :--- | :--- | :--- |
| Models (ONNX, item vectors) | Artifacts in object storage | Per training run | **Easy:** every cluster pulls the same pinned version |
| Item vectors for search | Qdrant | Per model version | **Easy:** seed each cluster's Qdrant from the same artifacts |
| Live state (sessions, recently seen, trending, events) | Redis | Every request and click | **The hard part** |

## Recommended: one home cluster per user

Run a full, independent Veyra stack in each cluster (API, Redis, Qdrant) and send each user to
the same cluster every time.

```text
                     global load balancer / DNS
            (routes by user: hash(entity_id) or user's region)
                 ┌───────────────┴───────────────┐
          cluster A (eu)                   cluster B (us)
   API pods ─ Redis A ─ Qdrant A     API pods ─ Redis B ─ Qdrant B
                 └──────── same model version ───────┘
                 (artifacts pulled from one bucket, seeded per cluster)
```

1. **Routing.** Pin each user to a home cluster: by region (geo DNS, user's home region), or by
   a consistent hash of the user ID at your edge/gateway. Every `/recommend` and `/feedback`
   for that user goes there, so their session lives in one Redis.
2. **Models.** Train once, publish versioned artifacts to one bucket, and roll the same version
   out to every cluster (same Helm values, different store URLs). Roll out cluster by cluster
   so a bad model affects one region first.
3. **Qdrant.** Each cluster seeds its own Qdrant from the shared artifacts via the seed Job.
   Item vectors are read-only between releases, so there is nothing to replicate.
4. **Redis.** One Redis per cluster, never shared across clusters. Trending scores become
   per-cluster, which usually suits regional audiences.
5. **Failover.** If a cluster fails, route its users to another one. They still get
   recommendations: users without a session in the new cluster are scored as new users and
   warm up again from live feedback (minutes, not hours). Seed every cluster's Redis with the
   same training-time sessions so returning users start from their offline profile everywhere.
6. **Training data.** Ship each cluster's feedback events to central storage (for example a
   small consumer that copies `veyra:events` to Kafka or object storage) so the next training
   run sees everyone's behaviour.

Why this is the default: every request stays inside one cluster, so latency stays at the
single-cluster numbers, and clusters fail independently.

## Alternatives and their costs

| Option | When it fits | Cost |
| :--- | :--- | :--- |
| **One shared Redis + Qdrant** for all clusters | Clusters in one region, or a small deployment | Cross-cluster round-trips on every request (at least two Redis round-trips each), and one failure domain |
| **Multi-writer Redis** (for example Redis Enterprise Active-Active / CRDT) | Users move between regions mid-session and must keep it | Commercial product; Redis streams need care with active-active, so keep the event stream per cluster |
| **Per-cluster Redis without user pinning** | Never | A user bouncing between clusters gets inconsistent sessions and repeated recommendations |

## Checklist

- [ ] Same model version (artifact fingerprint) in every cluster; check `veyra_model_info` in
      Prometheus
- [ ] User-to-cluster routing that is stable for the length of a session
- [ ] Per-cluster Redis with `noeviction` and persistence; per-cluster Qdrant
- [ ] Feedback events exported to central storage for retraining
- [ ] Failover runbook: which cluster takes over, and the expected warm-up for moved users
