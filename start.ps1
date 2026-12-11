param(
    [switch]$Dev,
    [switch]$Rebuild,
    [switch]$Bundle,
    [switch]$NoLaunch,
    [switch]$SkipBinaryDownload
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$GuiDir = Join-Path $RepoRoot "gui"
$BinDir = Join-Path $RepoRoot "bin"
$SpeechExe = Join-Path $BinDir "speech.exe"
$BridgeExe = Join-Path $BinDir "drama3-train-bridge.exe"
$BinGuiExe = Join-Path $BinDir "drama3-lora-studio.exe"
$TargetGuiExe = Join-Path $GuiDir "src-tauri\target\release\drama3-lora-studio.exe"

$SpeechReleaseZipUrl = "https://github.com/forestsource/speech.cpp-for-dram3-trainner/releases/latest/download/speech-cpp-drama3-win-x64-vulkan.zip"
$GuiReleaseZipUrl = "https://github.com/forestsource/Drama3-gguf-trainer/releases/latest/download/drama3-lora-studio-win-x64.zip"

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  Drama-3 LoRA Studio Launcher" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# 1. Auto-download speech.exe / speech.dll / drama3-train-bridge.exe from GitHub Releases on first run
if (-not $SkipBinaryDownload -and (-not (Test-Path $SpeechExe) -or -not (Test-Path $BridgeExe))) {
    Write-Host "[setup] Runtime binaries not found in .\bin\. Downloading latest GitHub Release..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    $tmpZip = Join-Path ([System.IO.Path]::GetTempPath()) "speech-cpp-drama3-win-x64-vulkan.zip"
    try {
        Invoke-WebRequest -Uri $SpeechReleaseZipUrl -OutFile $tmpZip -UseBasicParsing
        Expand-Archive -Path $tmpZip -DestinationPath $BinDir -Force
        Write-Host "[setup] Extracted speech.exe, speech.dll, and drama3-train-bridge.exe to .\bin\" -ForegroundColor Green
    } catch {
        Write-Warning "Failed to download speech.cpp binaries from GitHub Release ($SpeechReleaseZipUrl): $_"
        Write-Warning "Download manually from https://github.com/forestsource/speech.cpp-for-dram3-trainner/releases and place them in .\bin\"
    } finally {
        if (Test-Path $tmpZip) { Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue }
    }
}

# 2. Ensure Python environment is synced if uv is available
if (Get-Command uv -ErrorAction SilentlyContinue) {
    if (-not (Test-Path (Join-Path $RepoRoot ".venv"))) {
        Write-Host "[setup] .venv not found. Running 'uv sync'..." -ForegroundColor Yellow
        Push-Location $RepoRoot
        try {
            uv sync
        } finally {
            Pop-Location
        }
    }
} else {
    Write-Host "[warn] 'uv' not found on PATH. You can still configure a custom python.exe in Setup." -ForegroundColor Yellow
}

# 3. Optional developer hot-reload mode (-Dev)
if ($Dev) {
    foreach ($tool in @("node", "npm", "cargo")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            Write-Error "Required tool '$tool' was not found on PATH. Install Node.js 20+ and Rust (MSVC toolchain)."
            exit 1
        }
    }
    Push-Location $GuiDir
    try {
        if (-not (Test-Path (Join-Path $GuiDir "node_modules"))) {
            Write-Host "[setup] Installing GUI npm dependencies..." -ForegroundColor Yellow
            npm install
        }
        Get-Process drama3-lora-studio -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Get-NetTCPConnection -LocalPort 1420 -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
            Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
        }
        Write-Host "[dev] Starting Drama-3 LoRA Studio (Tauri v2 dev mode)..." -ForegroundColor Green
        npm run tauri dev
    } finally {
        Pop-Location
    }
    exit 0
}

# 4. Locate or fetch/build Release GUI executable
$LaunchExe = $null
if (-not $Rebuild -and -not $Bundle) {
    if (Test-Path $TargetGuiExe) {
        $LaunchExe = $TargetGuiExe
    } elseif (Test-Path $BinGuiExe) {
        $LaunchExe = $BinGuiExe
    } elseif (-not $SkipBinaryDownload) {
        Write-Host "[setup] GUI executable not found. Downloading latest GitHub Release..." -ForegroundColor Yellow
        New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
        $tmpGuiZip = Join-Path ([System.IO.Path]::GetTempPath()) "drama3-lora-studio-win-x64.zip"
        try {
            Invoke-WebRequest -Uri $GuiReleaseZipUrl -OutFile $tmpGuiZip -UseBasicParsing
            Expand-Archive -Path $tmpGuiZip -DestinationPath $BinDir -Force
            if (Test-Path $BinGuiExe) {
                Write-Host "[setup] Downloaded drama3-lora-studio.exe to .\bin\" -ForegroundColor Green
                $LaunchExe = $BinGuiExe
            }
        } catch {
            Write-Warning "Could not download GUI release ($GuiReleaseZipUrl). Falling back to local build..."
        } finally {
            if (Test-Path $tmpGuiZip) { Remove-Item $tmpGuiZip -Force -ErrorAction SilentlyContinue }
        }
    }
}

# 5. Build locally if -Rebuild/-Bundle was requested or no prebuilt binary was found/downloaded
if ($Rebuild -or $Bundle -or -not $LaunchExe) {
    foreach ($tool in @("node", "npm", "cargo")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            Write-Error "Required tool '$tool' was not found on PATH. Install Node.js 20+ and Rust (MSVC toolchain) to build locally, or download the Release binary."
            exit 1
        }
    }
    Push-Location $GuiDir
    try {
        if (-not (Test-Path (Join-Path $GuiDir "node_modules"))) {
            Write-Host "[setup] Installing GUI npm dependencies..." -ForegroundColor Yellow
            npm install
        }
        if ($Bundle) {
            Write-Host "[build] Building Drama-3 LoRA Studio release installer..." -ForegroundColor Green
            npm run tauri build
        } else {
            Write-Host "[build] Building Drama-3 LoRA Studio release binary..." -ForegroundColor Green
            npm run tauri build -- --no-bundle
        }
        if (Test-Path $TargetGuiExe) {
            New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
            Copy-Item -Path $TargetGuiExe -Destination $BinGuiExe -Force
            $LaunchExe = $TargetGuiExe
        }
    } finally {
        Pop-Location
    }
}

if (-not $LaunchExe -or -not (Test-Path $LaunchExe)) {
    Write-Error "Release binary was not found."
    exit 1
}

if ($NoLaunch) {
    Write-Host "[done] Release binary ready at: $LaunchExe" -ForegroundColor Green
    exit 0
}

Write-Host "[launch] Starting Drama-3 LoRA Studio (Release)..." -ForegroundColor Green
Start-Process -FilePath $LaunchExe -WorkingDirectory $RepoRoot
