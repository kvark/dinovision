param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [string]$Model,
    [string]$Decoder
)

$ErrorActionPreference = 'Stop'
$gitCandidates = @()
$gitCommand = Get-Command git -ErrorAction SilentlyContinue
if ($gitCommand) { $gitCandidates += $gitCommand.Source }
$gitCandidates += 'C:\Portables\cmder\vendor\git-for-windows\cmd\git.exe'
$gitCandidates = @($gitCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique)
if ($gitCandidates.Count -eq 0) { throw 'git was not found on PATH or in the Cmder portable location' }
$git = $gitCandidates[0]
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$meganeura = (Resolve-Path (Join-Path $root '..\meganeura')).Path
$blade = (Resolve-Path (Join-Path $root '..\blade')).Path
$adbCandidates = @()
if ($env:LOCALAPPDATA) {
    $adbCandidates += Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
}
if ($env:ANDROID_HOME) {
    $adbCandidates += Join-Path $env:ANDROID_HOME 'platform-tools\adb.exe'
}
$adbCandidates = @($adbCandidates | Where-Object { Test-Path -LiteralPath $_ })
$adb = if ($adbCandidates.Count -gt 0) { $adbCandidates[0] } else { $null }
$out = [System.IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $out) {
    if (@(Get-ChildItem -LiteralPath $out -Force).Count -ne 0) {
        throw "Refusing to merge environment metadata into non-empty directory: $out"
    }
} else {
    New-Item -ItemType Directory -Path $out | Out-Null
}

function Git-State([string]$repo) {
    $revision = (& $git -C $repo rev-parse HEAD).Trim()
    # `branch --show-current` intentionally writes nothing for a detached
    # checkout. Collect its output as an array so an immutable revision is
    # represented by an empty string instead of calling `Trim()` on `$null`.
    $branch = (@(& $git -C $repo branch --show-current) -join "`n").Trim()
    $status = @(& $git -C $repo status --porcelain=v1)
    [ordered]@{
        path = $repo
        revision = $revision
        branch = $branch
        clean = $status.Count -eq 0
        status = $status
    }
}

$cargoMetadata = (& cargo metadata --format-version 1 --locked | ConvertFrom-Json)
$resolvedPackages = [ordered]@{}
foreach ($name in @('meganeura', 'blade-graphics')) {
    $package = @($cargoMetadata.packages | Where-Object { $_.name -eq $name })
    $resolvedPackages[$name] = @(
        $package | ForEach-Object {
            [ordered]@{
                version = $_.version
                source = $_.source
                manifest_path = $_.manifest_path
            }
        }
    )
}

$metadata = [ordered]@{
    schema_version = 1
    collected_utc = [DateTime]::UtcNow.ToString('o')
    dinovision = Git-State $root
    meganeura = Git-State $meganeura
    blade_checkout = Git-State $blade
    resolved_packages = $resolvedPackages
    rustc = (& rustc --version --verbose) -join "`n"
    cargo = (& cargo --version --verbose) -join "`n"
    os = [System.Environment]::OSVersion.VersionString
    android_ndk_root = $env:ANDROID_NDK_ROOT
    android_ndks = if ($env:ANDROID_HOME) {
        @(
            Get-ChildItem -LiteralPath (Join-Path $env:ANDROID_HOME 'ndk') -Directory -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty Name
        )
    } else { @() }
    nvidia_smi = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) -join "`n"
    } else { $null }
    adb = if ($adb) { (& $adb version) -join "`n" } else { $null }
    model = $null
    decoder = $null
    quest_connected = $false
}

# A Git revision alone is not sufficient while the experiment is being
# developed in a dirty tree. Preserve the exact tracked patch and hash every
# tracked or untracked, non-ignored source file. The paper freeze should be a
# clean commit; this fallback makes development runs auditable instead of
# silently attributing them to HEAD.
$workingPatch = Join-Path $out 'dinovision-working-tree.patch'
& $git -C $root diff --binary --no-ext-diff --output=$workingPatch HEAD
if ($LASTEXITCODE -ne 0) { throw 'could not preserve the DinoVision working-tree patch' }
$sourceFiles = @(
    & $git -C $root ls-files --cached --others --exclude-standard |
        Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $root $_)) }
)
$metadata.dinovision['working_patch_sha256'] = (
    Get-FileHash -LiteralPath $workingPatch -Algorithm SHA256
).Hash.ToLowerInvariant()
$metadata.dinovision['source_files'] = @(
    $sourceFiles | ForEach-Object {
        $path = Join-Path $root $_
        [ordered]@{
            path = $_.Replace('\', '/')
            bytes = (Get-Item -LiteralPath $path).Length
            sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
)
$sourceSnapshot = Join-Path $out 'dinovision-source-snapshot'
foreach ($relative in $sourceFiles) {
    $source = Join-Path $root $relative
    $target = Join-Path $sourceSnapshot $relative
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -LiteralPath $source -Destination $target
}

foreach ($asset in @(@('model', $Model), @('decoder', $Decoder))) {
    if ($asset[1] -and (Test-Path -LiteralPath $asset[1])) {
        $file = Get-Item -LiteralPath $asset[1]
        $metadata[$asset[0]] = [ordered]@{
            path = $file.FullName
            bytes = $file.Length
            sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash.ToLowerInvariant()
        }
    }
}

& cargo tree --locked | Set-Content -Encoding utf8 (Join-Path $out 'cargo-tree.txt')
Copy-Item -LiteralPath (Join-Path $root 'Cargo.lock') -Destination (Join-Path $out 'Cargo.lock')

$deviceLines = if ($adb) { @(& $adb devices) } else { @() }
$connected = @($deviceLines | Select-Object -Skip 1 | Where-Object { $_ -match "`tdevice$" })
if ($connected.Count -gt 0) {
    $metadata.quest_connected = $true
    & $adb shell getprop | Set-Content -Encoding utf8 (Join-Path $out 'quest-getprop.txt')
    & $adb shell dumpsys thermalservice | Set-Content -Encoding utf8 (Join-Path $out 'quest-thermal.txt')
    & $adb shell dumpsys battery | Set-Content -Encoding utf8 (Join-Path $out 'quest-battery.txt')
    & $adb shell dumpsys power | Set-Content -Encoding utf8 (Join-Path $out 'quest-power.txt')
    & $adb shell dumpsys SurfaceFlinger | Select-String -Pattern 'refresh|fps|Display' |
        Set-Content -Encoding utf8 (Join-Path $out 'quest-display.txt')
    $toggles = @(
        'raw_camera', 'mono', 'camera_half_fov_deg',
        'inference_interval_ms', 'submission_chunks', 'capture'
    )
    $toggleState = [ordered]@{}
    foreach ($toggle in $toggles) {
        $path = "/data/local/tmp/dinovision/$toggle"
        $value = (& $adb shell "if [ -e '$path' ]; then cat '$path' 2>/dev/null || echo '<present>'; else echo '<absent>'; fi").Trim()
        $toggleState[$toggle] = $value
    }
    $toggleState | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path $out 'quest-runtime-toggles.json')
}

$metadata | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 (Join-Path $out 'metadata.json')
Write-Output "wrote metadata to $out"
