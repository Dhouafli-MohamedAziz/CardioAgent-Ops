# Kubernetes and LangSmith Deployment

## Kubernetes strategy

The initial deployment targets a single-node Docker Desktop Kubernetes cluster. It keeps all six application services internal (`ClusterIP`), exposes the gateway locally with `kubectl port-forward`, and keeps MLflow/Qdrant state on persistent volume claims. It is intentionally a small, reviewable baseline rather than a production chart.

The baseline uses one replica per service. The gateway's rate limiter is process-local, MLflow uses SQLite, and local Qdrant uses a single-writer embedded store; increasing replicas without changing those dependencies can break correctness. `vector-db` uses FastEmbed and downloads its model files on first startup; the embedding cache is persisted. Built-in guideline seeds are loaded by the service; optional PDF corpora are not mounted into this deployment.

The gateway and orchestrator use a shared, finite 60-second `REQUEST_TIMEOUT_S` in Kubernetes and Docker Compose so slower local LLM inference has headroom beyond the observed ~28-second request. This is a latency allowance, not a performance fix; investigate inference resource constraints if requests approach the limit.

### Deploy on Docker Desktop

1. Enable Kubernetes in Docker Desktop and make sure the active context is `docker-desktop`.
2. From the repository root, build and apply the six deployments:

   ```powershell
   .\scripts\k8s\deploy.ps1
   ```

   The script checks the context before building, tags local images as `cardioagent-*:dev`, applies [cardioagent.yaml](../deploy/k8s/cardioagent.yaml), then waits for each deployment to become ready. Kubernetes must be able to schedule the resource requests in the manifest. The vector service may take several minutes on first boot while it downloads and loads its embedding and reranking models.
3. Forward the gateway to the local machine:

   ```powershell
   kubectl -n cardioagent port-forward svc/api-gateway 8000:8000
   ```

4. In another terminal, confirm the gateway and service health:

   ```powershell
   Invoke-RestMethod http://localhost:8000/health
   kubectl -n cardioagent get pods,services,pvc
   ```

The manifest does not create an Ingress, `LoadBalancer`, or externally reachable service. Do not expose this clinical workload to a public network without authentication, TLS, a reviewed ingress policy, and a privacy/security review.

### Operational boundaries

- The gateway is the only client-facing endpoint; internal services, MLflow, and Qdrant remain cluster-internal.
- The default image references are local development tags with `imagePullPolicy: IfNotPresent`. For a shared or production cluster, publish immutable image tags/digests to a private registry and update the manifests. Do not reuse `:dev` as a production release.
- Persistent data for MLflow, Qdrant, and embedding caches is held in PVCs. Back up these claims and test restore procedures before relying on them.
- `vector-db` needs outbound access to download embedding/reranking model files on its first start. If outbound downloads are prohibited, pre-populate its model cache or use the project's offline hash backend and disable reranking.
- This single-node baseline is not a high-availability or regulated production deployment. Before scaling, replace SQLite with a production MLflow backend, use a supported distributed/persistent Qdrant deployment, move rate limiting to shared storage, add registry-based releases, backups, TLS/ingress, network policies, monitoring, and managed secret storage.
- The default Kubernetes `LANGSMITH_ENABLED` is false and all service URLs remain internal. Optional telemetry must be explicitly enabled as described below.

## LangSmith strategy

LangSmith is optional operational telemetry, not a tracing sink for clinical content. Automatic LangChain/LangGraph callback tracing is deliberately not enabled because it can capture uploaded audio bytes, clinical prompts, retrieved guideline excerpts, and generated assessments.

When enabled, the orchestrator explicitly creates one summary run per completed or failed workflow. The only run input is the static workflow name; the output contains status and elapsed milliseconds. Metadata is limited to service name, deployment environment, and service version. No request/session identifiers, patient hashes, labels, prompts, evidence, file names, audio, or model output are sent. LangSmith failures are logged by error type and do not fail the clinical request.

### Enable for a non-production environment

Set the API key as an environment variable in PowerShell, then create/update the Kubernetes secret without writing its value into the repository:

```powershell
$env:LANGSMITH_API_KEY = Read-Host "LangSmith API key"
kubectl -n cardioagent create secret generic cardioagent-secrets `
  --from-literal=LANGSMITH_API_KEY="$env:LANGSMITH_API_KEY" `
  --dry-run=client -o yaml | kubectl apply -f -
```

Enable the setting and restart only the orchestrator:

```powershell
kubectl -n cardioagent patch configmap cardioagent-config --type merge `
  -p '{"data":{"LANGSMITH_ENABLED":"true"}}'
kubectl -n cardioagent rollout restart deployment/agent-orchestrator
kubectl -n cardioagent rollout status deployment/agent-orchestrator
```

The project is sent to `cardioagent-ops` by default. Change `LANGSMITH_PROJECT` or `LANGSMITH_ENDPOINT` in the ConfigMap for a different project/region, then restart the orchestrator. To disable tracing, set `LANGSMITH_ENABLED` to `"false"` and restart it. Never set `LANGSMITH_TRACING`, `LANGCHAIN_TRACING`, or `LANGCHAIN_TRACING_V2` to enable this integration; those automatic modes are outside the privacy-limited implementation.

You may also configure the same opt-in for Docker Compose using `.env` (`LANGSMITH_ENABLED=true`, `LANGSMITH_API_KEY=...`). Keep the API key out of source control and use a non-production project until the organization's data handling and retention requirements have been approved.
