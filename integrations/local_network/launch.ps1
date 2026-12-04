param(
    [switch]$VerifyOnly,
    [switch]$NoEmbeddingModel
)

$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\r3ze\Documents\ChatGPT\Нейрон'
$integration = Join-Path $repo 'integrations\local_network'
$state = Join-Path $env:LOCALAPPDATA 'NexusNetwork'
$logs = Join-Path $state 'logs'
$python = 'C:\Users\r3ze\.venvs\svyaz_cuda\Scripts\python.exe'
$lms = 'C:\Users\r3ze\.lmstudio\bin\lms.exe'
$bonsaiDir = 'C:\Users\r3ze\.lmstudio\models\OS-Software\Ternary-Bonsai-2-27B-Uncensored-Heretic-GGUF'
$bonsaiServer = Join-Path $bonsaiDir 'llama\llama-server.exe'
$bonsaiModel = Join-Path $bonsaiDir 'Ternary-Bonsai-2-27B-Uncensored-Heretic-PQ2_0.gguf'
$env:NEXUS_DATA_DIR = $state
$env:NEXUS_EMBED_URL = 'http://127.0.0.1:1234/v1/embeddings'
$env:NEXUS_EMBED_MODEL = 'text-embedding-nomic-embed-text-v1.5'
$env:BONSAI_BACKEND = 'http://127.0.0.1:8091'
$env:BONSAI_MODEL_ID = 'bonsai-27b'
$env:NEXUS_GATEWAY_PORT = '8092'

New-Item -ItemType Directory -Force -Path $state, $logs | Out-Null
foreach ($required in @($python, $lms, $bonsaiServer, $bonsaiModel)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Required local component not found: $required" }
}

function Test-Endpoint([string]$Uri) {
    try { return (Invoke-WebRequest -Uri $Uri -TimeoutSec 3 -SkipHttpErrorCheck).StatusCode -eq 200 }
    catch { return $false }
}

if (-not $VerifyOnly) {
    if (-not (Test-Endpoint 'http://127.0.0.1:1234/v1/models')) {
        Start-Process -FilePath $lms -ArgumentList @('server', 'start', '--port', '1234', '--bind', '127.0.0.1') -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'lmstudio.out.log') -RedirectStandardError (Join-Path $logs 'lmstudio.err.log') | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 45; $i++) {
            Start-Sleep -Seconds 2
            if (Test-Endpoint 'http://127.0.0.1:1234/v1/models') { $ready = $true; break }
        }
        if (-not $ready) { throw 'LM Studio embeddings API did not start on 127.0.0.1:1234.' }
    }
    if (-not $NoEmbeddingModel) {
        $loaded = (& $lms ps 2>&1 | Out-String)
        if ($loaded -notmatch [regex]::Escape($env:NEXUS_EMBED_MODEL)) {
            & $lms load $env:NEXUS_EMBED_MODEL --gpu max -y
            if ($LASTEXITCODE -ne 0) { throw 'Could not load the Nomic embedding model in LM Studio.' }
        }
    }

    if (-not (Test-Endpoint 'http://127.0.0.1:8091/health')) {
        $torchLib = 'C:\Users\r3ze\.venvs\svyaz_cuda\Lib\site-packages\torch\lib'
        if (Test-Path -LiteralPath $torchLib) { $env:PATH = "$torchLib;$($bonsaiServer | Split-Path);$env:PATH" }
        Start-Process -FilePath $bonsaiServer -WorkingDirectory (Split-Path $bonsaiServer) -ArgumentList @('-m', $bonsaiModel, '--host', '127.0.0.1', '--port', '8091', '-ngl', '99', '-c', '65536') -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'bonsai.out.log') -RedirectStandardError (Join-Path $logs 'bonsai.err.log') | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 120; $i++) {
            Start-Sleep -Seconds 2
            if (Test-Endpoint 'http://127.0.0.1:8091/health') { $ready = $true; break }
        }
        if (-not $ready) { throw 'Bonsai llama-server did not become healthy on 127.0.0.1:8091. Check bonsai.err.log.' }
    }

    if (-not (Test-Endpoint 'http://127.0.0.1:8092/health')) {
        Start-Process -FilePath $python -WorkingDirectory $integration -ArgumentList @((Join-Path $integration 'gateway.py')) -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs 'nexus-gateway.out.log') -RedirectStandardError (Join-Path $logs 'nexus-gateway.err.log') | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Seconds 2
            if (Test-Endpoint 'http://127.0.0.1:8092/health') { $ready = $true; break }
        }
        if (-not $ready) { throw 'Nexus gateway did not become healthy on 127.0.0.1:8092. Check nexus-gateway.err.log.' }
    }
}

$health = Invoke-RestMethod -Uri 'http://127.0.0.1:8092/health' -TimeoutSec 10
if ($health.status -ne 'ok') { throw "Network health check failed: $($health | ConvertTo-Json -Compress)" }
[pscustomobject]@{
    Status = $health.status
    Provider = 'local_bonsai'
    Model = $health.model
    BonsaiBackend = $health.backend
    HermesGateway = 'http://127.0.0.1:8092/v1'
    Embeddings = 'http://127.0.0.1:1234/v1/embeddings'
    SharedMemory = $env:NEXUS_DATA_DIR
} | Format-List
