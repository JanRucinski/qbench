# Full reproduction: environment setup + all experiments + analysis.
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 [-Config configs\experiment.yaml] [-SkipInstall]
param(
    [string]$Config = "configs\experiment.yaml",
    [switch]$SkipInstall
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not $SkipInstall) {
    if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
    & .venv\Scripts\python -m pip install --upgrade pip
    & .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    & .venv\Scripts\python -m pip install -e ".[hf,dev]"
    & .venv\Scripts\python -m pip install llama-cpp-python --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
}

# Official llama.cpp release used in the thesis (llama-server, llama-quantize, llama-imatrix), CUDA 12.4 build
$LlamaTag = "b13171"
if (-not (Test-Path tools\llama.cpp\llama-server.exe)) {
    New-Item -ItemType Directory -Force tools\downloads, tools\llama.cpp | Out-Null
    $base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
    foreach ($zip in "llama-$LlamaTag-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip") {
        Invoke-WebRequest "$base/$zip" -OutFile "tools\downloads\$zip"
        Expand-Archive "tools\downloads\$zip" -DestinationPath tools\llama.cpp -Force
    }
}

& .venv\Scripts\python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
& .venv\Scripts\qbench env
# imatrix calibration text (deterministic: pinned Wikipedia revision, fixed seed)
if (-not (Test-Path data\calibration_pl_wiki.txt)) { & .venv\Scripts\python scripts\make_calibration.py }
& .venv\Scripts\qbench run $Config
