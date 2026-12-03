$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$context = (& kubectl config current-context 2>&1).ToString().Trim()
if ($LASTEXITCODE -ne 0) {
    throw "Unable to read the current kubectl context."
}
if ($context -ne "docker-desktop") {
    throw "This local-image deployment script requires the docker-desktop context; current context is '$context'."
}

$images = @(
    @{ Name = "api-gateway"; Folder = "api-gateway" },
    @{ Name = "agent-orchestrator"; Folder = "agent-orchestrator" },
    @{ Name = "audio-engine"; Folder = "audio_engine" },
    @{ Name = "llm-server"; Folder = "llm-server" },
    @{ Name = "vector-db"; Folder = "vector-db" },
    @{ Name = "mlflow-server"; Folder = "mlflow-server" }
)

foreach ($image in $images) {
    $tag = "cardioagent-$($image.Name):dev"
    $contextPath = Join-Path $repoRoot $image.Folder
    & docker build -t $tag $contextPath
    if ($LASTEXITCODE -ne 0) {
        throw "Docker image build failed for $tag."
    }
}

$manifest = Join-Path $repoRoot "deploy\k8s\cardioagent.yaml"
& kubectl apply -f $manifest
if ($LASTEXITCODE -ne 0) {
    throw "Kubernetes manifest apply failed."
}

foreach ($name in @(
    "mlflow-server",
    "vector-db",
    "audio-engine",
    "llm-server",
    "agent-orchestrator",
    "api-gateway"
)) {
    & kubectl -n cardioagent rollout status "deployment/$name" --timeout=10m
    if ($LASTEXITCODE -ne 0) {
        throw "Deployment rollout failed for $name."
    }
}

Write-Output "CardioAgent-Ops is deployed. Forward the gateway with: kubectl -n cardioagent port-forward svc/api-gateway 8000:8000"
