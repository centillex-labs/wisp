# Wisp CLI installer for Windows (x86_64)
#
# Usage:
#   irm https://raw.githubusercontent.com/centillex-labs/wisp/main/install.ps1 | iex
#
# Environment variables:
#   WISP_VERSION      Pin a specific release tag (default: latest)
#   WISP_INSTALL_DIR  Override install directory (default: $env:LOCALAPPDATA\Programs\wisp\bin)

$ErrorActionPreference = "Stop"

$Repo = "centillex-labs/wisp"
$Target = "x86_64-pc-windows-msvc"
$Version = $env:WISP_VERSION
$InstallDir = if ($env:WISP_INSTALL_DIR) {
    $env:WISP_INSTALL_DIR
} else {
    Join-Path $env:LOCALAPPDATA "Programs\wisp\bin"
}

if (-not $Version) {
    $resp = Invoke-WebRequest -Uri "https://github.com/$Repo/releases/latest" -MaximumRedirection 0 -ErrorAction SilentlyContinue
    if ($resp.Headers.Location) {
        $Version = ($resp.Headers.Location -split "/")[-1]
    } else {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest"
        $Version = $rel.tag_name
    }
}

if (-not $Version) {
    throw "Failed to resolve latest Wisp release tag."
}

$Archive = "wisp-$Version-$Target.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("wisp-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    Write-Host "Installing Wisp $Version ($Target) -> $InstallDir"
    $ArchivePath = Join-Path $TmpDir $Archive
    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

    Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath
    Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath

    $Expected = (Get-Content $SumsPath | Where-Object { $_ -match [regex]::Escape($Archive) } | ForEach-Object { ($_ -split '\s+')[0] } | Select-Object -First 1)
    if (-not $Expected) {
        throw "Checksum for $Archive not found in SHA256SUMS.txt"
    }
    $Actual = (Get-FileHash -Algorithm SHA256 -Path $ArchivePath).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected.ToLowerInvariant()) {
        throw "SHA-256 mismatch! expected=$Expected actual=$Actual"
    }
    Write-Host "Checksum verified (SHA-256: $Actual)"

    Expand-Archive -Path $ArchivePath -DestinationPath $TmpDir -Force
    $PkgDir = Join-Path $TmpDir "wisp-$Version-$Target"

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item (Join-Path $PkgDir "wisp.exe") (Join-Path $InstallDir "wisp.exe") -Force
    Copy-Item (Join-Path $PkgDir "wispc.exe") (Join-Path $InstallDir "wispc.exe") -Force

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = if ($UserPath) { $UserPath -split ";" } else { @() }
    if ($Entries -notcontains $InstallDir) {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "Added $InstallDir to your User PATH (restart your terminal to use 'wisp')."
    }

    Write-Host "Installed:"
    Write-Host "  $(Join-Path $InstallDir 'wisp.exe')"
    Write-Host "  $(Join-Path $InstallDir 'wispc.exe')"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
