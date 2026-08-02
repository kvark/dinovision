param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [string]$RunsRoot,
    [Parameter(Mandatory = $true)]
    [string]$DatasetManifest,
    [Parameter(Mandatory = $true)]
    [string]$CorrectnessRoot,
    [string]$HostCorrectnessDir,
    [Parameter(Mandatory = $true)]
    [string[]]$ReferenceRoots,
    [Parameter(Mandatory = $true)]
    [string]$EnvironmentDir,
    [string]$PublicationEnvironmentDir,
    [string]$AndroidBuildDir,
    [string]$DeterminismRecord,
    [string[]]$DeterminismRunDirs,
    [string]$CrossDeviceDir,
    [string]$BenchmarkDir,
    [string]$XrDir,
    [int[]]$Seeds = @(0, 1, 2),
    [int]$SelectedSeed = 0,
    [int]$Layers = 3,
    [int]$Size = 224,
    [string]$ExpectedDatasetManifestSha256 = '2071f89b2a7b077d7729641fc858e1225d057d11a797d16198c0d195d989bb89',
    [string]$ExpectedCorrectnessManifestSha256 = '94b10d1640c3e09b3eecec8abea64ec0cdd128032ad60a0e31d246ac932b178f',
    [string]$ExpectedCorrectnessFrameSha256 = 'b89c2000b8877bce4649610e490579eef1ada5b29867f7a773d88450549ad1a8'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$runs = (Resolve-Path $RunsRoot).Path
$manifest = (Resolve-Path $DatasetManifest).Path
$correctness = (Resolve-Path $CorrectnessRoot).Path
$environment = (Resolve-Path $EnvironmentDir).Path
$publicationEnvironment = if ($PublicationEnvironmentDir) {
    (Resolve-Path $PublicationEnvironmentDir).Path
} else { $null }
$references = @($ReferenceRoots | ForEach-Object { (Resolve-Path $_).Path })
$privateValues = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)

function File-Hash([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Relative-Path([string]$Base, [string]$Path) {
    $basePath = [System.IO.Path]::GetFullPath($Base).TrimEnd([char[]]@('\', '/'))
    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $prefix = $basePath + [System.IO.Path]::DirectorySeparatorChar
    if (-not $fullPath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$fullPath is not inside $basePath"
    }
    $fullPath.Substring($prefix.Length)
}

if ((File-Hash $manifest) -ne $ExpectedDatasetManifestSha256) {
    throw 'dataset manifest is not the frozen Imagenette manifest'
}
$correctnessManifest = Join-Path $correctness 'manifests\correctness-224.json'
$correctnessFrame = Join-Path $correctness 'input\frame.rgb'
if ((File-Hash $correctnessManifest) -ne $ExpectedCorrectnessManifestSha256) {
    throw 'correctness manifest is not the frozen public manifest'
}
if ((File-Hash $correctnessFrame) -ne $ExpectedCorrectnessFrameSha256) {
    throw 'correctness frame is not the frozen synthetic public frame'
}

if ($Seeds.Count -lt 3 -or $Seeds -notcontains $SelectedSeed) {
    throw 'publish at least three seeds and include the preselected seed'
}
$destination = [System.IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $destination) {
    if (@(Get-ChildItem -LiteralPath $destination -Force).Count -ne 0) {
        throw "Refusing to merge a publication into non-empty directory: $destination"
    }
} else {
    New-Item -ItemType Directory -Path $destination | Out-Null
}

function Copy-PublicFile([string]$Source, [string]$RelativeDestination) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
        throw "required publication input is missing: $Source"
    }
    $target = Join-Path $destination $RelativeDestination
    $parent = Split-Path -Parent $target
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    Copy-Item -LiteralPath $Source -Destination $target
}

function Copy-PublicUtf8Log([string]$Source, [string]$RelativeDestination) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
        throw "required publication log is missing: $Source"
    }
    $bytes = [System.IO.File]::ReadAllBytes($Source)
    if ($bytes.Length -lt 2 -or $bytes[0] -ne 0xff -or $bytes[1] -ne 0xfe) {
        throw "expected a UTF-16LE BOM in captured Windows log: $Source"
    }
    $text = [System.Text.Encoding]::Unicode.GetString($bytes, 2, $bytes.Length - 2)
    if ($text.Contains([char]0)) {
        throw "captured log contains an embedded NUL after decoding: $Source"
    }
    $target = Join-Path $destination $RelativeDestination
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    [System.IO.File]::WriteAllText(
        $target,
        $text,
        [System.Text.UTF8Encoding]::new($false)
    )
}

function Copy-DirectoryFiles(
    [string]$Source,
    [string]$RelativeDestination,
    [string[]]$Patterns
) {
    foreach ($pattern in $Patterns) {
        Get-ChildItem -LiteralPath $Source -File -Filter $pattern | ForEach-Object {
            Copy-PublicFile $_.FullName (Join-Path $RelativeDestination $_.Name)
        }
    }
}

function Copy-PublicTree([string]$Source, [string]$RelativeDestination) {
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "required publication directory is missing: $Source"
    }
    Get-ChildItem -LiteralPath $Source -Recurse -File | ForEach-Object {
        $relative = Relative-Path $Source $_.FullName
        Copy-PublicFile $_.FullName (Join-Path $RelativeDestination $relative)
    }
}

function Write-SanitizedJson(
    [string]$Source,
    [string]$RelativeDestination,
    [string[]]$RemoveProperties
) {
    if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
        throw "required publication input is missing: $Source"
    }
    $record = Get-Content -Raw -LiteralPath $Source | ConvertFrom-Json
    foreach ($property in $RemoveProperties) {
        $record.PSObject.Properties.Remove($property)
    }
    $target = Join-Path $destination $RelativeDestination
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    $json = $record | ConvertTo-Json -Depth 20
    if ($env:USERPROFILE) {
        $json = $json.Replace($env:USERPROFILE, '<USERPROFILE>')
        $json = $json.Replace($env:USERPROFILE.Replace('\', '/'), '<USERPROFILE>')
    }
    # Parse the transformed text before publication so path redaction cannot
    # accidentally corrupt JSON escaping.
    $json | ConvertFrom-Json | Out-Null
    $json | Set-Content -LiteralPath $target -Encoding utf8
}

# Repository documentation and explicit source snapshots are the only trees
# copied recursively. Every experimental result is selected by exact filename
# or suffix; dataset photos and private headset capture trees are unreachable.
Get-ChildItem -LiteralPath (Join-Path $repo 'huggingface') -File -Force | ForEach-Object {
    Copy-PublicFile $_.FullName $_.Name
}

$selectedDir = Join-Path $runs ("${Layers}l${Size}-seed${SelectedSeed}")
foreach ($name in @('decoder.bin', 'decoder.safetensors', 'training.json')) {
    Copy-PublicFile (Join-Path $selectedDir $name) $name
}

$logNormalizations = @()
foreach ($seed in $Seeds) {
    $runName = "${Layers}l${Size}-seed${seed}"
    $runDir = Join-Path $runs $runName
    foreach ($name in @(
        'decoder.bin', 'decoder.safetensors', 'training.json',
        'run-notes.json'
    )) {
        Copy-PublicFile (Join-Path $runDir $name) (Join-Path "replicates\$runName" $name)
    }
    foreach ($name in @(
        'training.stdout.log', 'training.stderr.log',
        'evaluation.stdout.log', 'evaluation.stderr.log'
    )) {
        $sourceLog = Join-Path $runDir $name
        $relativeLog = Join-Path "replicates\$runName" $name
        Copy-PublicUtf8Log $sourceLog $relativeLog
        $stagedLog = Join-Path $destination $relativeLog
        $logNormalizations += [ordered]@{
            path = $relativeLog.Replace('\', '/')
            source_encoding = 'utf-16le-bom'
            source_bytes = (Get-Item -LiteralPath $sourceLog).Length
            source_sha256 = File-Hash $sourceLog
            staged_encoding = 'utf-8'
            staged_bytes = (Get-Item -LiteralPath $stagedLog).Length
            staged_sha256 = File-Hash $stagedLog
        }
    }
    Copy-PublicFile `
        (Join-Path $runDir 'quality-imagenette-validation.json') `
        (Join-Path 'quality' "$runName.json")
}
$logNormalizationRecord = [ordered]@{
    schema_version = 1
    transform = 'decode UTF-16LE BOM and encode identical Unicode text as UTF-8 without BOM'
    logs = $logNormalizations
}
$logNormalizationPath = Join-Path $destination 'replicates\log-normalization.json'
$logNormalizationRecord | ConvertTo-Json -Depth 5 |
    Set-Content -LiteralPath $logNormalizationPath -Encoding utf8
Copy-PublicFile (Join-Path $runs 'quality-summary.json') 'quality\summary.json'
Copy-PublicFile (Join-Path $runs 'quality-summary.md') 'quality\summary.md'
Copy-PublicFile (Join-Path $runs 'dataset-summary.json') 'manifests\dataset-summary.json'
Copy-PublicFile (Join-Path $runs 'dataset-summary.md') 'manifests\dataset-summary.md'

Copy-PublicFile $manifest 'manifests\imagenette2-320.json'
Copy-PublicFile `
    $correctnessManifest `
    'manifests\correctness-224.json'
Copy-PublicFile $correctnessFrame 'correctness\frame.rgb'
$hostCorrectness = if ($HostCorrectnessDir) {
    (Resolve-Path $HostCorrectnessDir).Path
} else {
    Join-Path $correctness 'host-seed0'
}
Copy-PublicFile (Join-Path $hostCorrectness 'quality.json') 'correctness\host\quality.json'
Copy-DirectoryFiles `
    (Join-Path $hostCorrectness 'quality_samples') `
    'correctness\host\quality_samples' `
    @('*.f32')

foreach ($reference in $references) {
    $name = Split-Path -Leaf $reference
    # Reference tensors use .bin; the gated exported model has a distinct
    # .safetensors suffix and is deliberately not selected.
    Copy-DirectoryFiles $reference (Join-Path 'correctness\reference' $name) @('*.json', '*.bin')
}

function Copy-EnvironmentSnapshot(
    [string]$Source,
    [string]$RelativeDestination,
    [bool]$IncludeSourceSnapshot
) {
    Write-SanitizedJson `
        (Join-Path $Source 'metadata.json') `
        (Join-Path $RelativeDestination 'metadata.json') `
        @('android_ndk_root')
    $publicMetadataPath = Join-Path $destination (Join-Path $RelativeDestination 'metadata.json')
    $publicMetadata = Get-Content -Raw -LiteralPath $publicMetadataPath | ConvertFrom-Json
    # The full source snapshot supersedes the local binary patch. The latter
    # can retain deleted, machine-specific paths even after current files are
    # portable, so do not publish it or a dangling hash for it.
    $publicMetadata.dinovision.PSObject.Properties.Remove('working_patch_sha256')
    $publicMetadata.dinovision.path = '<DINOVISION_ROOT>'
    $publicMetadata.meganeura.path = '<MEGANEURA_ROOT>'
    $publicMetadata.blade_checkout.path = '<BLADE_ROOT>'
    foreach ($packageName in @('meganeura', 'blade-graphics')) {
        foreach ($package in $publicMetadata.resolved_packages.$packageName) {
            $package.PSObject.Properties.Remove('manifest_path')
        }
    }
    foreach ($assetName in @('model', 'decoder')) {
        $asset = $publicMetadata.$assetName
        if ($asset -and $asset.path) {
            $asset.path = Split-Path -Leaf $asset.path
        }
    }
    if (-not $IncludeSourceSnapshot) {
        # A clean immutable Git revision is the publication source. Keep its
        # toolchain/dependency metadata here, and let GitHub distribute the
        # source instead of duplicating a second full tree on the Hub.
        $publicMetadata.dinovision.PSObject.Properties.Remove('source_files')
    }
    $publicMetadata | ConvertTo-Json -Depth 20 |
        Set-Content -LiteralPath $publicMetadataPath -Encoding utf8
    Copy-DirectoryFiles `
        $Source `
        $RelativeDestination `
        @('Cargo.lock', 'cargo-tree.txt')
    if ($IncludeSourceSnapshot) {
        Copy-PublicTree `
            (Join-Path $Source 'dinovision-source-snapshot') `
            (Join-Path $RelativeDestination 'source-snapshot')
    }
}

Copy-EnvironmentSnapshot $environment 'environment\training-source' $true
if ($publicationEnvironment) {
    Copy-EnvironmentSnapshot $publicationEnvironment 'environment\publication-source' $false
}

if ($AndroidBuildDir) {
    $androidBuild = (Resolve-Path $AndroidBuildDir).Path
    Write-SanitizedJson `
        (Join-Path $androidBuild 'android-build.json') `
        'environment\android-build\android-build.json' `
        @()
    foreach ($name in @('apk-badging.txt')) {
        Copy-PublicFile `
            (Join-Path $androidBuild $name) `
            (Join-Path 'environment\android-build' $name)
    }
}

if ($DeterminismRecord) {
    Copy-PublicFile `
        (Resolve-Path $DeterminismRecord).Path `
        'reproducibility\determinism.json'
    if (-not $DeterminismRunDirs -or $DeterminismRunDirs.Count -lt 2) {
        throw 'a determinism record requires at least two source run records'
    }
    foreach ($runDir in $DeterminismRunDirs) {
        $resolvedRun = (Resolve-Path $runDir).Path
        $runName = Split-Path -Leaf $resolvedRun
        Copy-PublicFile `
            (Join-Path $resolvedRun 'training.json') `
            (Join-Path "reproducibility\runs\$runName" 'training.json')
    }
}

if ($CrossDeviceDir) {
    $cross = (Resolve-Path $CrossDeviceDir).Path
    $crossPrivate = Get-Content -Raw -LiteralPath (Join-Path $cross 'correctness-metadata.json') | ConvertFrom-Json
    if ($crossPrivate.device_serial) { [void]$privateValues.Add([string]$crossPrivate.device_serial) }
    Write-SanitizedJson `
        (Join-Path $cross 'correctness-metadata.json') `
        'correctness\host-quest\metadata.json' `
        @('device_serial', 'remote_root', 'recovery_manifest_sha256')
    Get-ChildItem -LiteralPath (Join-Path $cross 'comparisons') -File -Filter '*.json' |
        ForEach-Object {
            Write-SanitizedJson `
                $_.FullName `
                (Join-Path 'correctness\host-quest\comparisons' $_.Name) `
                @('reference', 'candidate')
        }
    Copy-DirectoryFiles (Join-Path $cross 'device-output') 'correctness\host-quest\device-output' @('*.json')
    Copy-DirectoryFiles `
        (Join-Path $cross 'device-output\quality_samples') `
        'correctness\host-quest\device-output\quality_samples' `
        @('*.f32')
}

if ($BenchmarkDir) {
    $bench = (Resolve-Path $BenchmarkDir).Path
    $benchmarkPrivate = Get-Content -Raw -LiteralPath (Join-Path $bench 'benchmark-metadata.json') | ConvertFrom-Json
    if ($benchmarkPrivate.device_serial) { [void]$privateValues.Add([string]$benchmarkPrivate.device_serial) }
    Write-SanitizedJson `
        (Join-Path $bench 'benchmark-metadata.json') `
        'benchmarks\isolated\metadata.json' `
        @('device_serial', 'binary', 'recovery_manifest', 'recovery_manifest_sha256')
    foreach ($name in @('benchmark-records.json', 'benchmark-summary.json', 'benchmark-summary.md')) {
        Copy-PublicFile (Join-Path $bench $name) (Join-Path 'benchmarks\isolated' $name)
    }
}

if ($XrDir) {
    $xr = (Resolve-Path $XrDir).Path
    $xrPrivate = Get-Content -Raw -LiteralPath (Join-Path $xr 'sweep-metadata.json') | ConvertFrom-Json
    if ($xrPrivate.device_serial) { [void]$privateValues.Add([string]$xrPrivate.device_serial) }
    Write-SanitizedJson `
        (Join-Path $xr 'sweep-metadata.json') `
        'benchmarks\live-xr\metadata.json' `
        @('device_serial', 'recovery_manifest', 'recovery_manifest_sha256')
    Copy-DirectoryFiles $xr 'benchmarks\live-xr\records' @('chunks-*-records.json')
    foreach ($name in @('xr-summary.json', 'xr-summary.md')) {
        Copy-PublicFile (Join-Path $xr $name) (Join-Path 'benchmarks\live-xr' $name)
    }
}

$files = @(
    Get-ChildItem -LiteralPath $destination -Recurse -File |
        Sort-Object FullName |
        ForEach-Object {
            [ordered]@{
                path = (Relative-Path $destination $_.FullName).Replace('\', '/')
                bytes = $_.Length
                sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        }
)
$encoderCheckpointSha256 = '4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d'
if (@($files | Where-Object { $_.sha256 -eq $encoderCheckpointSha256 }).Count -ne 0) {
    throw 'the gated DINOv3 checkpoint must not be staged'
}
$imagePayloads = @($files | Where-Object { $_.path -match '\.(jpe?g|png)$' })
if ($imagePayloads.Count -ne 0) {
    throw "dataset or reconstruction images must not be staged: $($imagePayloads.path -join ', ')"
}
$textExtensions = @('.json', '.md', '.txt', '.log', '.toml', '.rs', '.py', '.ps1', '.tex', '.bib')
if ($privateValues.Count -gt 0) {
    Get-ChildItem -LiteralPath $destination -Recurse -File |
        Where-Object { $textExtensions -contains $_.Extension.ToLowerInvariant() } |
        ForEach-Object {
            $text = [System.IO.File]::ReadAllText($_.FullName)
            foreach ($privateValue in $privateValues) {
                if ($text.Contains($privateValue)) {
                    throw "private device identifier remains in staged file: $($_.FullName)"
                }
            }
        }
}
$manifestRecord = [ordered]@{
    schema_version = 1
    created_utc = [DateTime]::UtcNow.ToString('o')
    selected_seed = $SelectedSeed
    encoder_layers = $Layers
    image_size = $Size
    files = $files
}
$manifestRecord | ConvertTo-Json -Depth 6 |
    Set-Content -LiteralPath (Join-Path $destination 'ARTIFACT_MANIFEST.json') -Encoding utf8
Write-Output "staged $($files.Count) explicitly selected files in $destination"
