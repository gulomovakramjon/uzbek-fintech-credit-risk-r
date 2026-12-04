<#
.SYNOPSIS
  Zero-admin Windows user-space toolchain installer for PS2 Credit Risk Uzbekistan (R).
  Installs CRAN R 4.x, Pandoc, MinGit, GitHub CLI (gh), and precompiled CRAN binary packages
  under $env:LOCALAPPDATA\Programs and $env:LOCALAPPDATA\R\win-library with zero UAC elevation.
#>

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ProgramsRoot = Join-Path $env:LOCALAPPDATA "Programs"
$RDir         = Join-Path $ProgramsRoot "R\R-current"
$PandocDir    = Join-Path $ProgramsRoot "Pandoc"
$MinGitDir    = Join-Path $ProgramsRoot "MinGit"
$GhDir        = Join-Path $ProgramsRoot "gh"
$RLibDir      = Join-Path $env:LOCALAPPDATA "R\win-library"
$TempDir      = Join-Path $env:TEMP "uz_credit_toolchain_dl"

New-Item -ItemType Directory -Force -Path $ProgramsRoot, $RLibDir, $TempDir | Out-Null

$GhHeaders = @{ "User-Agent" = "uzbek-fintech-credit-risk-r-installer" }

function Write-Section($msg) {
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host $msg -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
}

# ------------------------------------------------------------------------------
# 1. Install CRAN R 4.x (Zero-Admin /CURRENTUSER Inno Setup)
# ------------------------------------------------------------------------------
Write-Section "1. Checking / Installing CRAN R 4.x (User-Space)"
$RscriptExe = Join-Path $RDir "bin\Rscript.exe"
if (-not (Test-Path $RscriptExe)) {
    $baseUrl = "https://cloud.r-project.org/bin/windows/base/"
    $rExeName = $null
    foreach ($page in @("release.html", "")) {
        try {
            $resp = Invoke-WebRequest -Uri ($baseUrl + $page) -UseBasicParsing -TimeoutSec 30
            if ($resp.Content -match '(R-4\.[0-9]+\.[0-9]+-win\.exe)') {
                $rExeName = $Matches[1]
                break
            }
        } catch {
            Write-Host "Warning: failed fetching $($baseUrl + $page): $_" -ForegroundColor Yellow
        }
    }
    if (-not $rExeName) {
        throw "Could not resolve latest CRAN R-4.x.y-win.exe installer URL."
    }
    $rDownloadUrl = $baseUrl + $rExeName
    $rInstaller   = Join-Path $TempDir $rExeName
    Write-Host "Downloading $rDownloadUrl -> $rInstaller"
    Invoke-WebRequest -Uri $rDownloadUrl -OutFile $rInstaller -UseBasicParsing

    Write-Host "Installing R silently into $RDir ..."
    $rArgs = @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        "/DIR=`"$RDir`""
    )
    $proc = Start-Process -FilePath $rInstaller -ArgumentList $rArgs -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "R installer exited with code $($proc.ExitCode)"
    }
    if (-not (Test-Path $RscriptExe)) {
        throw "Rscript.exe not found at expected path: $RscriptExe"
    }
    Write-Host "Installed R successfully: $RscriptExe" -ForegroundColor Green
} else {
    Write-Host "R already installed at $RscriptExe" -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 2. Install Standalone Pandoc (.zip)
# ------------------------------------------------------------------------------
Write-Section "2. Checking / Installing Standalone Pandoc"
$PandocExe = Join-Path $PandocDir "pandoc.exe"
if (-not (Test-Path $PandocExe)) {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/jgm/pandoc/releases/latest" -Headers $GhHeaders
    $asset = $release.assets | Where-Object { $_.name -match '^pandoc-.*-windows-x86_64\.zip$' } | Select-Object -First 1
    if (-not $asset) {
        throw "Could not locate windows-x86_64.zip asset in jgm/pandoc latest release."
    }
    $zipPath = Join-Path $TempDir $asset.name
    $extractTmp = Join-Path $TempDir "pandoc_extract"
    if (Test-Path $extractTmp) { Remove-Item -Recurse -Force $extractTmp }
    Write-Host "Downloading $($asset.browser_download_url) ..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force

    New-Item -ItemType Directory -Force -Path $PandocDir | Out-Null
    $foundPandoc = Get-ChildItem -Path $extractTmp -Filter "pandoc.exe" -Recurse | Select-Object -First 1
    if (-not $foundPandoc) { throw "pandoc.exe not found after extracting $($asset.name)" }
    Copy-Item -Path (Join-Path $foundPandoc.DirectoryName "*") -Destination $PandocDir -Recurse -Force
    Write-Host "Installed Pandoc successfully: $PandocExe" -ForegroundColor Green
} else {
    Write-Host "Pandoc already installed at $PandocExe" -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 3. Install MinGit (64-bit .zip)
# ------------------------------------------------------------------------------
Write-Section "3. Checking / Installing MinGit (64-bit)"
$GitExe = Join-Path $MinGitDir "cmd\git.exe"
if (-not (Test-Path $GitExe)) {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/git-for-windows/git/releases/latest" -Headers $GhHeaders
    $asset = $release.assets | Where-Object { $_.name -match '^MinGit-[0-9.]+-64-bit\.zip$' } | Select-Object -First 1
    if (-not $asset) {
        $asset = $release.assets | Where-Object { $_.name -match '^MinGit-.*64-bit\.zip$' -and $_.name -notmatch 'busybox' } | Select-Object -First 1
    }
    if (-not $asset) {
        throw "Could not locate MinGit 64-bit zip asset in git-for-windows/git latest release."
    }
    $zipPath = Join-Path $TempDir $asset.name
    Write-Host "Downloading $($asset.browser_download_url) ..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing
    New-Item -ItemType Directory -Force -Path $MinGitDir | Out-Null
    Expand-Archive -Path $zipPath -DestinationPath $MinGitDir -Force
    if (-not (Test-Path $GitExe)) { throw "git.exe not found at $GitExe" }
    Write-Host "Installed MinGit successfully: $GitExe" -ForegroundColor Green
} else {
    Write-Host "MinGit already installed at $GitExe" -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 4. Install GitHub CLI (gh) Windows amd64 (.zip)
# ------------------------------------------------------------------------------
Write-Section "4. Checking / Installing GitHub CLI (gh)"
$GhExe = Join-Path $GhDir "bin\gh.exe"
if (-not (Test-Path $GhExe)) {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/cli/cli/releases/latest" -Headers $GhHeaders
    $asset = $release.assets | Where-Object { $_.name -match '^gh_.*_windows_amd64\.zip$' } | Select-Object -First 1
    if (-not $asset) {
        throw "Could not locate gh windows_amd64.zip asset in cli/cli latest release."
    }
    $zipPath = Join-Path $TempDir $asset.name
    Write-Host "Downloading $($asset.browser_download_url) ..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing
    New-Item -ItemType Directory -Force -Path $GhDir | Out-Null
    Expand-Archive -Path $zipPath -DestinationPath $GhDir -Force
    if (-not (Test-Path $GhExe)) {
        $foundGh = Get-ChildItem -Path $GhDir -Filter "gh.exe" -Recurse | Select-Object -First 1
        if ($foundGh) { $GhExe = $foundGh.FullName }
    }
    if (-not (Test-Path $GhExe)) { throw "gh.exe not found under $GhDir" }
    Write-Host "Installed gh successfully: $GhExe" -ForegroundColor Green
} else {
    Write-Host "gh already installed at $GhExe" -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 5. Update User Environment Variables (PATH, R_LIBS_USER, RSTUDIO_PANDOC)
# ------------------------------------------------------------------------------
Write-Section "5. Configuring User Environment Variables"
$pathsToAdd = @(
    (Join-Path $RDir "bin"),
    $PandocDir,
    (Join-Path $MinGitDir "cmd"),
    (Join-Path $GhDir "bin")
)
$currentUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = @()
if ($currentUserPath) { $pathEntries = $currentUserPath -split ';' | Where-Object { $_ -ne '' } }
$updated = $false
foreach ($p in $pathsToAdd) {
    if ($pathEntries -notcontains $p) {
        $pathEntries += $p
        $updated = $true
    }
}
if ($updated) {
    [Environment]::SetEnvironmentVariable("Path", ($pathEntries -join ';'), "User")
}
[Environment]::SetEnvironmentVariable("R_LIBS_USER", $RLibDir, "User")
[Environment]::SetEnvironmentVariable("RSTUDIO_PANDOC", $PandocDir, "User")

# Apply to current session as well
$env:PATH = (($pathsToAdd -join ';') + ';' + $env:PATH)
$env:R_LIBS_USER = $RLibDir
$env:RSTUDIO_PANDOC = $PandocDir

# ------------------------------------------------------------------------------
# 6. Install CRAN Precompiled Windows Binary Packages
# ------------------------------------------------------------------------------
Write-Section "6. Installing CRAN Precompiled Binary Packages into $RLibDir"
$rInstallScript = Join-Path $TempDir "install_pkgs.R"
$rCode = @'
lib_dir <- Sys.getenv("R_LIBS_USER")
if (!dir.exists(lib_dir)) dir.create(lib_dir, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib_dir, .libPaths()))

required_pkgs <- c(
  "tidyverse", "tidymodels", "caret", "glmnet",
  "rpart", "rpart.plot", "ranger", "xgboost",
  "pROC", "marginaleffects", "vip", "pdp", "shapviz",
  "car", "rmarkdown", "knitr", "kableExtra",
  "scales", "patchwork", "jsonlite", "PRROC"
)

installed <- rownames(installed.packages(lib.loc = lib_dir))
to_install <- setdiff(required_pkgs, installed)

cat("R_LIBS_USER:", lib_dir, "\n")
cat("Packages to install (", length(to_install), "): ", paste(to_install, collapse = ", "), "\n", sep = "")

if (length(to_install) > 0) {
  options(timeout = max(600, getOption("timeout")))
  install.packages(
    to_install,
    lib = lib_dir,
    repos = "https://cloud.r-project.org",
    type = "binary",
    dependencies = c("Depends", "Imports", "LinkingTo"),
    Ncpus = max(1L, parallel::detectCores())
  )
  # Fallback for pure-R packages without a prebuilt binary or archived on CRAN
  still_missing <- setdiff(required_pkgs, rownames(installed.packages(lib.loc = lib_dir)))
  if (length(still_missing) > 0) {
    cat("Attempting source/r-universe install for: ", paste(still_missing, collapse = ", "), "\n", sep = "")
    tryCatch({
      install.packages(
        still_missing,
        lib = lib_dir,
        repos = c("https://cran.r-universe.dev", "https://cloud.r-project.org"),
        dependencies = c("Depends", "Imports", "LinkingTo")
      )
    }, error = function(e) message("r-universe fallback warning: ", conditionMessage(e)))
  }
  still_missing <- setdiff(required_pkgs, rownames(installed.packages(lib.loc = lib_dir)))
  if ("vip" %in% still_missing) {
    cat("Installing pure-R vip 0.4.1 from CRAN Archive...\n")
    install.packages(
      "https://cran.r-project.org/src/contrib/Archive/vip/vip_0.4.1.tar.gz",
      lib = lib_dir,
      repos = NULL,
      type = "source"
    )
  }
}

cat("\n--- Verifying Package Loading (requireNamespace) ---\n")
results <- vapply(required_pkgs, function(pkg) {
  ok <- requireNamespace(pkg, quietly = TRUE)
  ver <- if (ok) as.character(utils::packageVersion(pkg)) else "MISSING"
  cat(sprintf("  %-18s : %s (%s)\n", pkg, ifelse(ok, "OK", "FAIL"), ver))
  ok
}, logical(1))

if (!all(results)) {
  missing_pkgs <- names(results)[!results]
  stop("Failed to load packages: ", paste(missing_pkgs, collapse = ", "))
}
cat("\nALL ", length(required_pkgs), " REQUIRED PACKAGES VERIFIED SUCCESSFULLY.\n", sep = "")
'@
[System.IO.File]::WriteAllText($rInstallScript, $rCode, (New-Object System.Text.UTF8Encoding($false)))

& $RscriptExe --vanilla $rInstallScript
if ($LASTEXITCODE -ne 0) {
    throw "R package installation/verification failed with exit code $LASTEXITCODE"
}

# ------------------------------------------------------------------------------
# 7. Binary Version Verification Summary
# ------------------------------------------------------------------------------
Write-Section "7. Toolchain Version Verification"
Write-Host "Rscript.exe : $RscriptExe"
& $RscriptExe --version
Write-Host "pandoc.exe  : $PandocExe"
(& $PandocExe --version | Select-Object -First 2) -join " | " | Write-Host
Write-Host "git.exe     : $GitExe"
& $GitExe --version
Write-Host "gh.exe      : $GhExe"
(& $GhExe --version | Select-Object -First 1) | Write-Host

Write-Host "`nToolchain installation and verification complete!" -ForegroundColor Green
