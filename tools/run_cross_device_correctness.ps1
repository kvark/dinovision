param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [string]$RecoveryManifest,
    [Parameter(Mandatory = $true)]
    [string]$Binary,
    [Parameter(Mandatory = $true)]
    [string]$CorrectnessRoot,
    [Parameter(Mandatory = $true)]
    [string]$HostSampleDir,
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [Parameter(Mandatory = $true)]
    [string]$Decoder,
    [int]$Layers = 3,
    [int]$Size = 224
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$binaryPath = (Resolve-Path $Binary).Path
$rootPath = (Resolve-Path $CorrectnessRoot).Path
$hostSamples = (Resolve-Path $HostSampleDir).Path
$modelPath = (Resolve-Path $Model).Path
$decoderPath = (Resolve-Path $Decoder).Path
$recoveryPath = (Resolve-Path $RecoveryManifest).Path
$manifestPath = (Resolve-Path (Join-Path $rootPath 'manifests\correctness-224.json')).Path
$framePath = (Resolve-Path (Join-Path $rootPath 'input\frame.rgb')).Path
$destination = [System.IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $destination) {
    if (@(Get-ChildItem -LiteralPath $destination -Force).Count -ne 0) {
        throw "Refusing to merge correctness output into non-empty directory: $destination"
    }
} else {
    New-Item -ItemType Directory -Path $destination | Out-Null
}

$adbCandidates = @()
if ($env:LOCALAPPDATA) {
    $adbCandidates += Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe'
}
if ($env:ANDROID_HOME) {
    $adbCandidates += Join-Path $env:ANDROID_HOME 'platform-tools\adb.exe'
}
$adbCandidates = @($adbCandidates | Where-Object { Test-Path -LiteralPath $_ })
if ($adbCandidates.Count -eq 0) { throw 'adb.exe was not found' }
$adb = $adbCandidates[0]
$devices = @(& $adb devices | Select-Object -Skip 1 | Where-Object { $_ -match "`tdevice$" })
if ($devices.Count -ne 1) { throw "Expected one authorized device; found $($devices.Count)" }
$serial = (& $adb get-serialno).Trim()
$recovery = Get-Content -Raw -LiteralPath $recoveryPath | ConvertFrom-Json
if ($recovery.device -ne $serial) {
    throw "Recovery manifest is for $($recovery.device), connected device is $serial"
}

function Hash([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

$binaryHash = Hash $binaryPath
$modelHash = Hash $modelPath
$decoderHash = Hash $decoderPath
$hostQualityPath = Join-Path (Split-Path -Parent $hostSamples) 'quality.json'
if (-not (Test-Path -LiteralPath $hostQualityPath -PathType Leaf)) {
    throw "host correctness record is missing: $hostQualityPath"
}
$hostQuality = Get-Content -Raw -LiteralPath $hostQualityPath | ConvertFrom-Json
if ($hostQuality.summary.count -ne 1 -or
    $hostQuality.encoder_layers -ne $Layers -or
    $hostQuality.image_size -ne $Size -or
    $hostQuality.model_sha256 -ne $modelHash -or
    $hostQuality.decoder_sha256 -ne $decoderHash -or
    $hostQuality.manifest_sha256 -ne (Hash $manifestPath)) {
    throw 'host correctness record does not match the requested fixed cell'
}
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$remoteRoot = "/data/local/tmp/dinovision-correctness/$stamp-$($decoderHash.Substring(0, 12))"
foreach ($subdirectory in @('', '/manifests', '/input', '/output')) {
    & $adb shell "mkdir -p '$remoteRoot$subdirectory'"
    if ($LASTEXITCODE -ne 0) { throw "could not create $remoteRoot$subdirectory" }
}

$remoteFiles = [ordered]@{
    "$remoteRoot/evaluate_decoder" = $binaryPath
    "$remoteRoot/model.safetensors" = $modelPath
    "$remoteRoot/decoder.bin" = $decoderPath
    "$remoteRoot/manifests/correctness-224.json" = $manifestPath
    "$remoteRoot/input/frame.rgb" = $framePath
}
foreach ($entry in $remoteFiles.GetEnumerator()) {
    & $adb push $entry.Value $entry.Key | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "could not push $($entry.Value)" }
    $remoteHash = ((& $adb shell "sha256sum '$($entry.Key)'").Trim().Split(' ')[0])
    if ((Hash $entry.Value) -ne $remoteHash) { throw "hash mismatch for $($entry.Key)" }
}
& $adb shell "chmod 755 '$remoteRoot/evaluate_decoder'"
if ($LASTEXITCODE -ne 0) { throw 'could not mark evaluator executable' }

& $adb shell dumpsys thermalservice | Set-Content -Encoding utf8 (Join-Path $destination 'before-thermal.txt')
& $adb shell dumpsys battery | Set-Content -Encoding utf8 (Join-Path $destination 'before-battery.txt')
& $adb shell dumpsys power | Set-Content -Encoding utf8 (Join-Path $destination 'before-power.txt')
$command = "cd '$remoteRoot' && RUST_LOG=warn ./evaluate_decoder " +
    "--manifest manifests/correctness-224.json --model model.safetensors " +
    "--decoder decoder.bin --split test --layers $Layers --size $Size " +
    "--output output/quality.json --samples 1"
$oldErrorPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = 'Continue'
    & $adb shell $command `
        1> (Join-Path $destination 'device.stdout.log') `
        2> (Join-Path $destination 'device.stderr.log')
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $oldErrorPreference
}
if ($exitCode -ne 0) { throw "device evaluator exited with code $exitCode" }

$deviceOutput = Join-Path $destination 'device-output'
New-Item -ItemType Directory -Path $deviceOutput | Out-Null
& $adb pull "$remoteRoot/output/." $deviceOutput | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'could not pull device correctness output' }
$deviceQualityPath = Join-Path $deviceOutput 'quality.json'
$deviceQuality = Get-Content -Raw -LiteralPath $deviceQualityPath | ConvertFrom-Json
if ($deviceQuality.summary.count -ne 1 -or
    $deviceQuality.encoder_layers -ne $Layers -or
    $deviceQuality.image_size -ne $Size -or
    $deviceQuality.model_sha256 -ne $modelHash -or
    $deviceQuality.decoder_sha256 -ne $decoderHash -or
    $deviceQuality.manifest_sha256 -ne (Hash $manifestPath)) {
    throw 'device correctness record does not match the pushed fixed cell'
}
& $adb shell dumpsys thermalservice | Set-Content -Encoding utf8 (Join-Path $destination 'after-thermal.txt')
& $adb shell dumpsys battery | Set-Content -Encoding utf8 (Join-Path $destination 'after-battery.txt')
& $adb shell dumpsys power | Set-Content -Encoding utf8 (Join-Path $destination 'after-power.txt')

$deviceSamples = Join-Path $deviceOutput 'quality_samples'
$comparisons = Join-Path $destination 'comparisons'
New-Item -ItemType Directory -Path $comparisons | Out-Null
function Compare-Tensor(
    [string]$Name,
    [double]$MaxRelativeL2,
    [double]$MinCosine,
    [int]$RowSize = 0,
    [double]$MinRowCosine = 0.0
) {
    $arguments = @(
        (Join-Path $hostSamples "0000-$Name.f32"),
        (Join-Path $deviceSamples "0000-$Name.f32"),
        '--output', (Join-Path $comparisons "$Name.json"),
        '--max-relative-l2', "$MaxRelativeL2",
        '--min-cosine', "$MinCosine"
    )
    if ($RowSize -gt 0) {
        $arguments += @('--row-size', "$RowSize", '--min-row-cosine', "$MinRowCosine")
    }
    & python (Join-Path $repo 'tools\compare_f32.py') @arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name comparison failed" }
}

Compare-Tensor 'patches' 0.0 0.999999999
Compare-Tensor 'encoder' 0.01 0.999 384 0.999
Compare-Tensor 'features' 0.01 0.999
Compare-Tensor 'reconstruction' 0.02 0.999

$metadata = [ordered]@{
    schema_version = 1
    completed_utc = [DateTime]::UtcNow.ToString('o')
    device_serial = $serial
    device_model = (& $adb shell getprop ro.product.model).Trim()
    build_fingerprint = (& $adb shell getprop ro.build.fingerprint).Trim()
    remote_root = $remoteRoot
    encoder_layers = $Layers
    image_size = $Size
    binary_sha256 = $binaryHash
    model_sha256 = $modelHash
    decoder_sha256 = $decoderHash
    manifest_sha256 = Hash $manifestPath
    frame_sha256 = Hash $framePath
    recovery_manifest_sha256 = Hash $recoveryPath
}
$metadata | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $destination 'correctness-metadata.json')
Write-Output "cross-device correctness passed; device files remain at $remoteRoot"
