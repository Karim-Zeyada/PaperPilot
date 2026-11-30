param(
    [Parameter(Mandatory = $true)]
    [string]$VenvPath,

    [string]$KernelName = "paperpilot-nlp",
    [string]$DisplayName = "PaperPilot (NLP)",
    [switch]$InstallMissing
)

$ErrorActionPreference = "Stop"

$ResolvedVenv = Resolve-Path -Path $VenvPath -ErrorAction Stop
$PythonExe = Join-Path $ResolvedVenv "Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Could not find Python executable at '$PythonExe'. Verify -VenvPath points to an existing Windows venv root."
    exit 1
}

Write-Host "Using existing Python interpreter: $PythonExe" -ForegroundColor Cyan
& $PythonExe --version

$CoreModules = @(
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "fitz",
    "chromadb",
    "sentence_transformers",
    "rank_bm25",
    "seqeval",
    "sklearn",
    "matplotlib",
    "seaborn",
    "ipykernel",
    "google.genai",
    "httpx",
    "dotenv",
    "fastapi"
)

Write-Host "`nChecking installed packages in existing venv..." -ForegroundColor Cyan
$MissingModules = @()
foreach ($Mod in $CoreModules) {
    & $PythonExe -c "import $Mod" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [OK]      $Mod" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $Mod" -ForegroundColor Yellow
        $MissingModules += $Mod
    }
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
Write-Host "`nInstalling paperpilot package in editable mode (--no-deps)..." -ForegroundColor Cyan
& $PythonExe -m pip install --no-deps -e $RepoRoot

if ($InstallMissing) {
    $ExtraReq = Join-Path $RepoRoot "requirements-extra.txt"
    Write-Host "`nInstalling extra dependencies from $ExtraReq..." -ForegroundColor Cyan
    & $PythonExe -m pip install -r $ExtraReq
} elseif ($MissingModules.Count -gt 0) {
    Write-Host "`nSome optional packages are missing. Run again with -InstallMissing to install requirements-extra.txt without reinstalling PyTorch." -ForegroundColor Yellow
}

Write-Host "`nRegistering Jupyter kernel '$KernelName' ($DisplayName)..." -ForegroundColor Cyan
& $PythonExe -m ipykernel install --user --name $KernelName --display-name $DisplayName

Write-Host "`nSetup complete! Select kernel '$DisplayName' in Jupyter / VS Code." -ForegroundColor Green
