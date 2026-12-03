<#
.SYNOPSIS
    Run the ATC transcription benchmark on Windows.

.DESCRIPTION
    Three stages, each skippable:
      1. stand-in       scoring checked against planted errors, no network needed
      2. corpus         download ATCOSIM / ATCO2 from the model hub
      3. asr            Whisper baseline, prompted arm, and the noise stress grid

    Stage 1 runs anywhere. Stages 2 and 3 need huggingface.co and, for anything
    larger than whisper-tiny, a GPU.

.EXAMPLE
    .\run_all.ps1 -QuickOnly
    .\run_all.ps1 -Dataset atcosim -Model openai/whisper-small.en -Limit 300
#>

[CmdletBinding()]
param(
    [switch]$QuickOnly,
    [switch]$SkipStandin,
    [switch]$SkipCorpus,
    [switch]$SkipAsr,
    [string]$Dataset = "atcosim",
    [string]$Model = "openai/whisper-small.en",
    [int]$Limit = 0,
    [int]$N = 400,
    [string]$DataDir = "data",
    [string]$OutDir = "results"
)

# Python writes progress to stderr. With Stop, PowerShell turns that into a
# NativeCommandError and kills the run on output that is not an error at all.
$ErrorActionPreference = "Continue"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Write-Stage([string]$Text) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host $Text -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}

function Get-Python {
    foreach ($candidate in @("python", "python3", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            & $candidate -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        }
    }
    return $null
}

function Invoke-Py {
    <#
      Runs Python and returns ONLY its exit code.

      The command's own output goes to the host with Out-Host rather than down
      the pipeline. Without that, every line Python printed becomes part of this
      function's return value, the caller gets an array instead of an integer,
      and `if ($rc -ne 0)` is true no matter how the command actually ended.
    #>
    param([string[]]$Arguments, [string]$Label)
    Write-Host "> $script:Py $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $script:Py @Arguments 2>&1 | Out-Host
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "$Label failed with exit code $code" -ForegroundColor Yellow
    }
    return $code
}

function Test-PyModule([string]$Name) {
    & $script:Py -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$Name') else 1)" 2>$null
    return ($LASTEXITCODE -eq 0)
}

$script:Py = Get-Python
if (-not $script:Py) {
    Write-Host "No Python 3.10 or newer found on PATH." -ForegroundColor Red
    exit 1
}
Write-Host "Python: $script:Py" -ForegroundColor Green
& $script:Py --version

# ---------------------------------------------------------------------------
Write-Stage "Dependencies"
# ---------------------------------------------------------------------------
$core = @("jiwer", "numpy", "scipy", "pytest")
$asrDeps = @("torch", "transformers", "datasets", "soundfile", "librosa")

$missingCore = @($core | Where-Object { -not (Test-PyModule $_) })
if ($missingCore.Count -gt 0) {
    Write-Host "Installing: $($missingCore -join ', ')" -ForegroundColor Yellow
    $pipArgs = @("-m", "pip", "install", "--quiet") + $missingCore
    Invoke-Py $pipArgs "pip install" | Out-Null
}
foreach ($m in $core) {
    $state = if (Test-PyModule $m) { "ok" } else { "MISSING" }
    Write-Host ("  {0,-14} {1}" -f $m, $state)
}

$asrReady = $true
foreach ($m in $asrDeps) {
    $present = Test-PyModule $m
    if (-not $present) { $asrReady = $false }
    Write-Host ("  {0,-14} {1}" -f $m, $(if ($present) { "ok" } else { "missing" }))
}
if (-not $asrReady) {
    Write-Host ""
    Write-Host "The ASR stages need torch, transformers, datasets, soundfile and librosa." -ForegroundColor Yellow
    Write-Host "Install them with a CUDA build of torch if you have a GPU:" -ForegroundColor Yellow
    Write-Host "  pip install torch --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Yellow
    Write-Host "  pip install transformers datasets soundfile librosa" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
Write-Stage "Tests"
# ---------------------------------------------------------------------------
$testRc = Invoke-Py @("-m", "pytest", "tests/", "-q") "pytest"
if ($testRc -ne 0) {
    Write-Host "Tests failed. Stopping, because the scoring is the deliverable." -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
if (-not $SkipStandin) {
    Write-Stage "Stage 1  Stand-in corpus (scoring checked against planted errors)"
    $args1 = @("-m", "atcbench.cli")
    if ($QuickOnly) { $args1 += "--quick" }
    $args1 += @("standin", "--out", "$OutDir/standin")
    if (-not $QuickOnly) { $args1 += @("--n", "$N") }
    Invoke-Py $args1 "stand-in" | Out-Null
}

if ($QuickOnly) {
    Write-Stage "QuickOnly: stopping before the corpus download"
    Write-Host "Results in $OutDir/standin" -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------------------
if (-not $SkipCorpus) {
    Write-Stage "Stage 2  Corpus ($Dataset)"
    if (-not $asrReady) {
        Write-Host "Skipping: the hub client is not installed." -ForegroundColor Yellow
    } else {
        $args2 = @("scripts/prepare_corpus.py", "--dataset", $Dataset,
                   "--out", "$DataDir/$Dataset")
        if ($Limit -gt 0) { $args2 += @("--limit", "$Limit") }
        Invoke-Py $args2 "corpus download" | Out-Null
    }
}

$corpus = Join-Path $DataDir "$Dataset/references.jsonl"
if (-not (Test-Path $corpus)) {
    Write-Host ""
    Write-Host "No corpus at $corpus, so the ASR stage has nothing to run on." -ForegroundColor Yellow
    Write-Host "Stage 1 results are still in $OutDir/standin." -ForegroundColor Green
    exit 0
}

Write-Stage "Split inspection"
Invoke-Py @("-m", "atcbench.cli", "split", "--corpus", $corpus,
            "--out", "$OutDir/$Dataset") "split" | Out-Null

# ---------------------------------------------------------------------------
if (-not $SkipAsr) {
    Write-Stage "Stage 3  Whisper arms"
    if (-not $asrReady) {
        Write-Host "Skipping: torch or transformers is not installed." -ForegroundColor Yellow
        exit 0
    }

    $hyp = "$OutDir/$Dataset/hyp"
    $common = @("-m", "atcbench.cli", "transcribe", "--corpus", $corpus,
                "--model", $Model, "--out", $hyp)
    if ($Limit -gt 0) { $common += @("--limit", "$Limit") }

    Write-Host "`n--- baseline, clean audio ---" -ForegroundColor White
    Invoke-Py $common "baseline" | Out-Null

    Write-Host "`n--- prompted with ATC vocabulary ---" -ForegroundColor White
    Invoke-Py ($common + @("--prompt")) "prompted" | Out-Null

    Write-Host "`n--- noise stress grid ---" -ForegroundColor White
    $stress = @("-m", "atcbench.cli", "stress", "--corpus", $corpus,
                "--model", $Model, "--out", $hyp)
    if ($Limit -gt 0) { $stress += @("--limit", "$Limit") }
    Invoke-Py $stress "stress grid" | Out-Null

    Write-Stage "Scoring"
    $files = @(Get-ChildItem -Path $hyp -Filter "hyp_*.json" -ErrorAction SilentlyContinue)
    if ($files.Count -eq 0) {
        Write-Host "No hypothesis files were produced." -ForegroundColor Yellow
        exit 1
    }
    $specs = $files | ForEach-Object {
        $name = $_.BaseName -replace '^hyp_', ''
        "$name=$($_.FullName)"
    }
    Invoke-Py (@("-m", "atcbench.cli", "score", "--corpus", $corpus,
                 "--out", "$OutDir/$Dataset", "--hypotheses") + $specs) "scoring" | Out-Null
}

Write-Stage "Done"
Write-Host "Reports:" -ForegroundColor Green
Get-ChildItem -Path $OutDir -Filter "*.md" -Recurse -ErrorAction SilentlyContinue |
    ForEach-Object { Write-Host "  $($_.FullName)" }
