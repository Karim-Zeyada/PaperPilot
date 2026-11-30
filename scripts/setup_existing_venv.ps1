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

$ErrorActionPreference = "Continue"
& $PythonExe -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}'); print('GPU:', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None" 2>$null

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
$ProbeScript = @'
import importlib.util, json, sys
res = {}
for m in sys.argv[1:]:
    try:
        res[m] = importlib.util.find_spec(m) is not None
    except Exception:
        res[m] = False
print(json.dumps(res))
'@
$ProbeJson = & $PythonExe -c $ProbeScript @CoreModules
$ProbeMap = $ProbeJson | ConvertFrom-Json

foreach ($Mod in $CoreModules) {
    if ($ProbeMap.$Mod) {
        Write-Host "  [OK]      $Mod" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $Mod" -ForegroundColor Yellow
        $MissingModules += $Mod
    }
}

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SrcDir = Join-Path $RepoRoot "src"

$ErrorActionPreference = "Continue"
& $PythonExe -c "import pip, setuptools" 2>$null
$HasPipAndSetuptools = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"

if ($HasPipAndSetuptools) {
    Write-Host "`nInstalling paperpilot package in editable mode (--no-deps --no-build-isolation)..." -ForegroundColor Cyan
    & $PythonExe -m pip install --no-deps --no-build-isolation -e $RepoRoot
} else {
    $SitePackages = & $PythonExe -c "import site; print(next((p for p in site.getsitepackages() if p.endswith('site-packages')), site.getsitepackages()[0]))"
    $PthFile = Join-Path $SitePackages "paperpilot.pth"
    Write-Host "`nBinding paperpilot via .pth bridge ($PthFile)..." -ForegroundColor Cyan
    [System.IO.File]::WriteAllText($PthFile, "$SrcDir`n", (New-Object System.Text.UTF8Encoding $false))
}

if ($InstallMissing) {
    $ExtraReq = Join-Path $RepoRoot "requirements-extra.txt"
    Write-Host "`nInstalling extra dependencies from $ExtraReq..." -ForegroundColor Cyan
    $ErrorActionPreference = "Continue"
    & $PythonExe -m pip --version 2>$null
    $HasPip = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = "Stop"
    if ($HasPip) {
        & $PythonExe -m pip install -r $ExtraReq
    } else {
        uv pip install --python $PythonExe -r $ExtraReq
    }
} elseif ($MissingModules.Count -gt 0) {
    Write-Host "`nSome optional packages are missing. Run again with -InstallMissing to install requirements-extra.txt without reinstalling PyTorch." -ForegroundColor Yellow
}

$ErrorActionPreference = "Continue"
& $PythonExe -c "import ipykernel" 2>$null
$HasIpykernel = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"

if ($HasIpykernel) {
    Write-Host "`nRegistering Jupyter kernel '$KernelName' ($DisplayName)..." -ForegroundColor Cyan
    & $PythonExe -m ipykernel install --user --name $KernelName --display-name $DisplayName
    Write-Host "`nSetup complete! Select kernel '$DisplayName' in Jupyter / VS Code." -ForegroundColor Green
} else {
    Write-Host "`nSkipping Jupyter kernel registration because 'ipykernel' is not installed yet. Re-run with -InstallMissing to install it and register '$DisplayName'." -ForegroundColor Yellow
}
