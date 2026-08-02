param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [string]$RecoveryManifest,
    [string]$Binary = "target\aarch64-linux-android\release\examples\bench",
    [ValidateSet("live-worn", "awake-unworn")]
    [string]$Condition = "live-worn",
    [int]$Processes = 3,
    [int]$Iterations = 20,
    [ValidateSet("roundtrip", "full", "shapes")]
    [string]$Suite = "roundtrip"
)

$ErrorActionPreference = "Stop"
if ($Processes -lt 3) { throw "paper protocol requires at least three processes" }
if ($Iterations -lt 20) { throw "paper protocol requires at least 20 retained samples" }
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$binaryInput = if ([System.IO.Path]::IsPathRooted($Binary)) {
    $Binary
} else {
    Join-Path $repo $Binary
}
$binaryPath = (Resolve-Path $binaryInput).Path
$recoveryPath = (Resolve-Path $RecoveryManifest).Path
$destination = [System.IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $destination) {
    if (@(Get-ChildItem -LiteralPath $destination -Force).Count -ne 0) {
        throw "Refusing to merge benchmark output into non-empty directory: $destination"
    }
} else {
    New-Item -ItemType Directory -Path $destination | Out-Null
}

$adbCandidates = @()
if ($env:LOCALAPPDATA) {
    $adbCandidates += Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
}
if ($env:ANDROID_HOME) {
    $adbCandidates += Join-Path $env:ANDROID_HOME "platform-tools\adb.exe"
}
$adbCandidates = @($adbCandidates | Where-Object { Test-Path -LiteralPath $_ })
if ($adbCandidates.Count -eq 0) {
    throw "adb.exe was not found"
}
$adb = $adbCandidates[0]
$devices = @(& $adb devices | Select-Object -Skip 1 | Where-Object { $_ -match "\tdevice$" })
if ($devices.Count -ne 1) {
    throw "Expected exactly one authorized device; found $($devices.Count)"
}
$serial = (& $adb get-serialno).Trim()
$recovery = Get-Content -Raw -LiteralPath $recoveryPath | ConvertFrom-Json
if ($recovery.device -ne $serial) {
    throw "Recovery manifest is for $($recovery.device), connected device is $serial"
}

$binaryHash = (Get-FileHash -LiteralPath $binaryPath -Algorithm SHA256).Hash.ToLowerInvariant()
$remoteDir = "/data/local/tmp/dinovision"
$remoteBinary = "$remoteDir/bench-paper-$($binaryHash.Substring(0, 12))"
& $adb shell "mkdir -p $remoteDir"
if ($LASTEXITCODE -ne 0) { throw "could not create $remoteDir" }
& $adb push $binaryPath $remoteBinary
if ($LASTEXITCODE -ne 0) { throw "could not push benchmark binary" }
& $adb shell "chmod 755 $remoteBinary"
if ($LASTEXITCODE -ne 0) { throw "could not mark benchmark executable" }

$remoteHash = (& $adb shell "sha256sum $remoteBinary").Trim().Split(" ")[0]
if ($binaryHash -ne $remoteHash) {
    throw "pushed binary hash mismatch: host $binaryHash, device $remoteHash"
}

$suiteEnvironment = if ($Suite -eq "full") { "" } else { "DINOVISION_BENCH=$Suite " }
$remoteName = [System.IO.Path]::GetFileName($remoteBinary)
$command = "cd $remoteDir && RUST_LOG=info DINOVISION_WARMUPS=5 ${suiteEnvironment}./$remoteName $Iterations"
$stateSnapshots = [System.Collections.Generic.List[object]]::new()

function Scalar-Match([string]$Text, [string]$Pattern) {
    $match = [regex]::Match($Text, $Pattern, [System.Text.RegularExpressions.RegexOptions]::Multiline)
    if ($match.Success) { return $match.Groups[1].Value }
    return $null
}

function Capture-State([string]$Prefix) {
    $thermal = (& $adb shell dumpsys thermalservice) -join "`n"
    $battery = (& $adb shell dumpsys battery) -join "`n"
    $power = (& $adb shell dumpsys power) -join "`n"
    $activity = (& $adb shell dumpsys activity activities) -join "`n"
    $surface = (& $adb shell dumpsys SurfaceFlinger) -join "`n"
    $thermal | Set-Content -Encoding utf8 (Join-Path $destination "$Prefix-thermal.txt")
    $battery | Set-Content -Encoding utf8 (Join-Path $destination "$Prefix-battery.txt")
    $power | Set-Content -Encoding utf8 (Join-Path $destination "$Prefix-power.txt")
    $activity | Set-Content -Encoding utf8 (Join-Path $destination "$Prefix-activity.txt")
    $surface | Set-Content -Encoding utf8 (Join-Path $destination "$Prefix-surfaceflinger.txt")

    $gpuTemperatures = @(
        [regex]::Matches($thermal, 'Temperature\{mValue=(-?[0-9.]+), mType=1,') |
            ForEach-Object { [double]$_.Groups[1].Value }
    )
    $wakefulness = Scalar-Match $power '^\s*mWakefulness=([^\s]+)'
    $batteryLevel = Scalar-Match $battery '^\s*level:\s*(\d+)\s*$'
    $batteryTemperature = Scalar-Match $battery '^\s*temperature:\s*([0-9.-]+)\s*$'
    $thermalStatus = Scalar-Match $thermal '^Thermal Status:\s*(\d+)\s*$'
    $displayRefresh = Scalar-Match $surface '^\s*Refresh rate:\s*([0-9.]+)\s*Hz'
    if (@($wakefulness, $batteryLevel, $batteryTemperature, $thermalStatus, $displayRefresh) -contains $null -or
        $gpuTemperatures.Count -eq 0) {
        throw "could not extract the complete device-state summary for $Prefix"
    }
    $stateSnapshots.Add([ordered]@{
        name = $Prefix
        captured_utc = [DateTime]::UtcNow.ToString('o')
        wakefulness = $wakefulness
        sensor_lock_active = $activity -match 'SensorLockActivity'
        battery_level_percent = [int]$batteryLevel
        battery_temperature_c = [double]$batteryTemperature / 10.0
        thermal_status = [int]$thermalStatus
        gpu_temperature_c_max = ($gpuTemperatures | Measure-Object -Maximum).Maximum
        display_refresh_hz = [double]$displayRefresh
    })
}

function Assert-Condition([string]$When) {
    $power = (& $adb shell dumpsys power) -join "`n"
    if ($power -notmatch 'mWakefulness=Awake') {
        throw "Headset is not awake $When; requested condition is $Condition"
    }
    if ($Condition -eq 'live-worn') {
        $activity = (& $adb shell dumpsys activity activities) -join "`n"
        if ($activity -match 'SensorLockActivity') {
            throw "Headset is not being worn $When (SensorLockActivity is resumed)"
        }
    }
}

function Run-Process([string]$Name, [string]$RunCommand) {
    Capture-State "$Name-before"
    $process = Start-Process `
        -FilePath $adb `
        -ArgumentList @("shell", $RunCommand) `
        -NoNewWindow `
        -Wait `
        -PassThru `
        -RedirectStandardOutput (Join-Path $destination "$Name.stdout.log") `
        -RedirectStandardError (Join-Path $destination "$Name.stderr.log")
    Capture-State "$Name-after"
    if ($process.ExitCode -ne 0) {
        throw "device benchmark $Name exited with code $($process.ExitCode)"
    }
    Assert-Condition "after $Name"
}

# This process is retained as a stabilization diagnostic but excluded from
# aggregate results. It prevents the first retained process from receiving
# the entire device clock-ramp penalty.
Assert-Condition "before stabilization"
$warmupCommand = "cd $remoteDir && RUST_LOG=info DINOVISION_WARMUPS=5 ${suiteEnvironment}./$remoteName 5"
Run-Process "stabilization" $warmupCommand
for ($index = 0; $index -lt $Processes; $index++) {
    Assert-Condition "before process $index"
    Run-Process ("process-{0:d2}" -f $index) $command
}
Assert-Condition "after retained processes"

$recordArguments = @(
    (Join-Path $repo 'tools\extract_json_records.py'),
    '--marker', 'DINOVISION_BENCH_JSON',
    '--output', (Join-Path $destination 'benchmark-records.json')
)
for ($index = 0; $index -lt $Processes; $index++) {
    $recordArguments += @('--input', (Join-Path $destination ("process-{0:d2}.stdout.log" -f $index)))
}
& python @recordArguments
if ($LASTEXITCODE -ne 0) { throw 'could not extract benchmark JSON records' }

$metadata = [ordered]@{
    schema_version = 1
    completed_utc = [DateTime]::UtcNow.ToString("o")
    condition = $Condition
    suite = $Suite
    processes = $Processes
    warmups_per_process = 5
    retained_samples_per_workload = $Iterations
    command = $command
    binary = $binaryPath
    binary_sha256 = $binaryHash
    device_serial = $serial
    device_model = (& $adb shell getprop ro.product.model).Trim()
    build_fingerprint = (& $adb shell getprop ro.build.fingerprint).Trim()
    recovery_manifest = $recoveryPath
    recovery_manifest_sha256 = (Get-FileHash -LiteralPath $recoveryPath -Algorithm SHA256).Hash.ToLowerInvariant()
    state_snapshots = $stateSnapshots
}
$metadata | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path $destination "benchmark-metadata.json")
Write-Output "wrote Quest benchmark artifacts to $destination"
