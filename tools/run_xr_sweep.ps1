param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [string]$RecoveryManifest,
    [Parameter(Mandatory = $true)]
    [string]$Apk,
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [Parameter(Mandatory = $true)]
    [string]$Decoder,
    # Fixed before device data: a deterministic permutation avoids making
    # chunk count monotonic with startup/thermal drift. Summaries sort cells.
    [int[]]$Chunks = @(4, 16, 1, 12, 2, 8),
    [int]$InferenceIntervalMs = 0,
    [int]$DurationSeconds = 90,
    [string]$Package = 'rust.dinovision_xr',
    [string]$Activity = 'android.app.NativeActivity'
)

$ErrorActionPreference = 'Stop'
if ($DurationSeconds -lt 60) {
    throw 'paper protocol requires at least 60 seconds per chunk setting'
}
if ($Chunks.Count -lt 2 -or @($Chunks | Where-Object { $_ -lt 1 }).Count -gt 0) {
    throw 'provide at least two positive chunk settings'
}
if (@($Chunks | Select-Object -Unique).Count -ne $Chunks.Count) {
    throw 'chunk settings must be unique because each setting owns one output cell'
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$apkPath = (Resolve-Path $Apk).Path
$modelPath = (Resolve-Path $Model).Path
$decoderPath = (Resolve-Path $Decoder).Path
$recoveryPath = (Resolve-Path $RecoveryManifest).Path
$destination = [System.IO.Path]::GetFullPath($OutputDir)
if (Test-Path -LiteralPath $destination) {
    if (@(Get-ChildItem -LiteralPath $destination -Force).Count -ne 0) {
        throw "Refusing to merge XR output into non-empty directory: $destination"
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

function Wait-For-Reconnect([string]$When, [int]$TimeoutSeconds = 120) {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        $authorized = @(
            & $adb devices |
                Select-Object -Skip 1 |
                Where-Object { $_ -match "`tdevice$" }
        )
        if ($authorized.Count -eq 1) {
            $connectedSerial = (& $adb get-serialno).Trim()
            if ($connectedSerial -eq $serial) { return }
            throw "A different device appeared $When"
        }
        Start-Sleep -Seconds 2
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "The authorized Quest did not reconnect within $TimeoutSeconds seconds $When"
}

$remoteDir = '/data/local/tmp/dinovision'
$modelRemote = "$remoteDir/model.safetensors"
$decoderRemote = "$remoteDir/decoder.bin"
$toggleNames = @(
    'raw_camera', 'mono', 'camera_half_fov_deg',
    'inference_interval_ms', 'submission_chunks', 'capture'
)
$stateSnapshots = [System.Collections.Generic.List[object]]::new()

function Scalar-Match([string]$Text, [string]$Pattern) {
    $match = [regex]::Match($Text, $Pattern, [System.Text.RegularExpressions.RegexOptions]::Multiline)
    if ($match.Success) { return $match.Groups[1].Value }
    return $null
}

function Shell-Quote([string]$Value) {
    if ($Value.Contains("'")) { throw 'toggle values may not contain a single quote' }
    return "'$Value'"
}

function Assert-LiveWorn([string]$When) {
    $power = (& $adb shell dumpsys power) -join "`n"
    if ($power -notmatch 'mWakefulness=Awake') {
        throw "Headset is not awake $When"
    }
    $activityState = (& $adb shell dumpsys activity activities) -join "`n"
    if ($activityState -match 'SensorLockActivity') {
        throw "Headset is not being worn $When (SensorLockActivity is resumed)"
    }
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

function Read-Toggle([string]$Name) {
    $path = "$remoteDir/$Name"
    $present = ((& $adb shell "if [ -e '$path' ]; then echo yes; else echo no; fi").Trim() -eq 'yes')
    [ordered]@{
        present = $present
        value = if ($present) { ((& $adb shell "cat '$path' 2>/dev/null") -join "`n").TrimEnd() } else { $null }
    }
}

function Write-Toggle([string]$Name, [string]$Value) {
    $path = "$remoteDir/$Name"
    $quoted = Shell-Quote $Value
    & $adb shell "printf '%s' $quoted > '$path'"
    if ($LASTEXITCODE -ne 0) { throw "could not write toggle $Name" }
}

function Remove-Toggle([string]$Name) {
    & $adb shell "rm -f -- '$remoteDir/$Name'"
    if ($LASTEXITCODE -ne 0) { throw "could not remove toggle $Name" }
}

function Remote-File-Present([string]$Path) {
    return ((& $adb shell "if [ -f '$Path' ]; then echo yes; else echo no; fi").Trim() -eq 'yes')
}

& $adb shell "mkdir -p '$remoteDir'"
if ($LASTEXITCODE -ne 0) { throw "could not create $remoteDir" }
$originalToggles = [ordered]@{}
foreach ($name in $toggleNames) { $originalToggles[$name] = Read-Toggle $name }
$originalToggles | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $destination 'preexisting-toggles.json')

$backupDir = Join-Path $destination 'preexisting-runtime'
New-Item -ItemType Directory -Path $backupDir | Out-Null
$hadModel = Remote-File-Present $modelRemote
$hadDecoder = Remote-File-Present $decoderRemote
$oldModelHash = if ($hadModel) { ((& $adb shell "sha256sum '$modelRemote'").Trim().Split(' ')[0]) } else { $null }
$oldDecoderHash = if ($hadDecoder) { ((& $adb shell "sha256sum '$decoderRemote'").Trim().Split(' ')[0]) } else { $null }
if ($hadModel) {
    & $adb pull $modelRemote (Join-Path $backupDir 'model.safetensors') | Out-Null
    if ($LASTEXITCODE -ne 0 -or
        (Get-FileHash -LiteralPath (Join-Path $backupDir 'model.safetensors') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $oldModelHash) {
        throw 'could not preserve the preexisting encoder exactly'
    }
}
if ($hadDecoder) {
    & $adb pull $decoderRemote (Join-Path $backupDir 'decoder.bin') | Out-Null
    if ($LASTEXITCODE -ne 0 -or
        (Get-FileHash -LiteralPath (Join-Path $backupDir 'decoder.bin') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $oldDecoderHash) {
        throw 'could not preserve the preexisting decoder exactly'
    }
}

$completed = $false
try {
    Assert-LiveWorn 'before installation'
    & $adb install -r $apkPath | Set-Content -Encoding utf8 (Join-Path $destination 'install.log')
    if ($LASTEXITCODE -ne 0) { throw 'APK installation failed' }
    & $adb shell pm grant $Package horizonos.permission.HEADSET_CAMERA
    if ($LASTEXITCODE -ne 0) { throw 'HEADSET_CAMERA permission grant failed' }

    & $adb push $modelPath $modelRemote | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'encoder push failed' }
    & $adb push $decoderPath $decoderRemote | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'decoder push failed' }
    $modelHash = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $decoderHash = (Get-FileHash -LiteralPath $decoderPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $remoteModelHash = ((& $adb shell "sha256sum '$modelRemote'").Trim().Split(' ')[0])
    $remoteDecoderHash = ((& $adb shell "sha256sum '$decoderRemote'").Trim().Split(' ')[0])
    if ($modelHash -ne $remoteModelHash -or $decoderHash -ne $remoteDecoderHash) {
        throw 'pushed weight hash mismatch'
    }

    # Stereo corrected-model runs only. Capture is disabled so this protocol
    # never writes private camera frames.
    foreach ($name in @('raw_camera', 'mono', 'capture')) { Remove-Toggle $name }
    Write-Toggle 'inference_interval_ms' "$InferenceIntervalMs"

    foreach ($chunk in $Chunks) {
        $name = "chunks-{0:d2}" -f $chunk
        Write-Toggle 'submission_chunks' "$chunk"
        Assert-LiveWorn "before $name"
        Capture-State "$name-before"
        & $adb shell am force-stop $Package
        # `am start -W` can wait indefinitely behind Horizon's proximity
        # gate. Start asynchronously, then require both a live process and no
        # SensorLockActivity so an unworn run fails immediately.
        & $adb shell am start -a android.intent.action.MAIN -c com.oculus.intent.category.VR -n "$Package/$Activity" |
            Set-Content -Encoding utf8 (Join-Path $destination "$name-launch.log")
        if ($LASTEXITCODE -ne 0) { throw "could not launch $name" }
        $appPid = $null
        $launchDeadline = [DateTime]::UtcNow.AddSeconds(20)
        do {
            Start-Sleep -Seconds 1
            $activityState = (& $adb shell dumpsys activity activities) -join "`n"
            if ($activityState -match 'SensorLockActivity') {
                throw "Headset is not being worn after launching $name (SensorLockActivity is resumed)"
            }
            $candidatePid = ((& $adb shell "pidof '$Package'") -join ' ').Trim().Split(' ')[0]
            if ($candidatePid -match '^\d+$') { $appPid = $candidatePid }
        } while (-not $appPid -and [DateTime]::UtcNow -lt $launchDeadline)
        if ($appPid -notmatch '^\d+$') { throw "could not resolve app PID for $name" }
        Assert-LiveWorn "after launching $name"

        # Capture only the newly launched process. Run logcat on the device so
        # a transient USB transport drop cannot silently truncate a cell, and
        # avoid destructively clearing the device-wide logcat ring.
        $stdout = Join-Path $destination "$name.logcat.log"
        $stderr = Join-Path $destination "$name.logcat.stderr.log"
        $remoteStdout = "$remoteDir/$name-$appPid.logcat.log"
        $remoteStderr = "$remoteDir/$name-$appPid.logcat.stderr.log"
        & $adb shell "rm -f -- '$remoteStdout' '$remoteStderr'"
        if ($LASTEXITCODE -ne 0) { throw "could not prepare device-side logging for $name" }
        $logcatCommand =
            "nohup logcat --pid=$appPid -v epoch dinovision:I RustStdoutStderr:I '*:S' " +
            "> '$remoteStdout' 2> '$remoteStderr' < /dev/null & echo `$!"
        $logcatPid = ((& $adb shell $logcatCommand) -join "`n").Trim()
        if ($logcatPid -notmatch '^\d+$') { throw "could not start device-side logging for $name" }
        Start-Sleep -Seconds 1
        & $adb shell "kill -0 '$logcatPid' 2>/dev/null"
        if ($LASTEXITCODE -ne 0) { throw "device-side logging exited before $name began" }
        try {
            Start-Sleep -Seconds $DurationSeconds
            & $adb shell am force-stop $Package
            if ($LASTEXITCODE -ne 0) { throw "could not stop $name after its measurement window" }
            Start-Sleep -Seconds 2
        } finally {
            Wait-For-Reconnect "while finalizing $name"
            & $adb shell "kill '$logcatPid' 2>/dev/null || true"
            Start-Sleep -Seconds 1
            & $adb pull $remoteStdout $stdout | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "could not retrieve device-side log output for $name" }
            & $adb pull $remoteStderr $stderr | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "could not retrieve device-side log errors for $name" }
            & $adb shell "rm -f -- '$remoteStdout' '$remoteStderr'"
            if ($LASTEXITCODE -ne 0) { throw "could not remove device-side logs for $name" }
        }
        Capture-State "$name-after"
        Assert-LiveWorn "after $name"
        & python (Join-Path $repo 'tools\extract_json_records.py') `
            --input $stdout `
            --marker DINOVISION_APP_JSON `
            --output (Join-Path $destination "$name-records.json")
        if ($LASTEXITCODE -ne 0) { throw "no valid application records for $name" }
    }

    $metadata = [ordered]@{
        schema_version = 1
        completed_utc = [DateTime]::UtcNow.ToString('o')
        condition = 'live-worn'
        device_serial = $serial
        device_model = (& $adb shell getprop ro.product.model).Trim()
        build_fingerprint = (& $adb shell getprop ro.build.fingerprint).Trim()
        package = $Package
        activity = $Activity
        chunks = $Chunks
        order_policy = 'predeclared deterministic permutation before corrected device data'
        inference_interval_ms = $InferenceIntervalMs
        duration_seconds_per_setting = $DurationSeconds
        apk_sha256 = (Get-FileHash -LiteralPath $apkPath -Algorithm SHA256).Hash.ToLowerInvariant()
        model_sha256 = $modelHash
        decoder_sha256 = $decoderHash
        recovery_manifest = $recoveryPath
        recovery_manifest_sha256 = (Get-FileHash -LiteralPath $recoveryPath -Algorithm SHA256).Hash.ToLowerInvariant()
        state_snapshots = $stateSnapshots
    }
    $metadata | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 (Join-Path $destination 'sweep-metadata.json')
    $completed = $true
} finally {
    Wait-For-Reconnect 'before restoring the live-XR pre-run state'
    & $adb shell am force-stop $Package 2>$null
    foreach ($name in $toggleNames) {
        $state = $originalToggles[$name]
        if ($state.present) { Write-Toggle $name ([string]$state.value) } else { Remove-Toggle $name }
    }
    if ($hadModel) {
        & $adb push (Join-Path $backupDir 'model.safetensors') $modelRemote | Out-Null
        if ($LASTEXITCODE -ne 0 -or
            ((& $adb shell "sha256sum '$modelRemote'").Trim().Split(' ')[0]) -ne $oldModelHash) {
            throw 'failed to restore the preexisting encoder exactly'
        }
    } else {
        & $adb shell "rm -f -- '$modelRemote'"
    }
    if ($hadDecoder) {
        & $adb push (Join-Path $backupDir 'decoder.bin') $decoderRemote | Out-Null
        if ($LASTEXITCODE -ne 0 -or
            ((& $adb shell "sha256sum '$decoderRemote'").Trim().Split(' ')[0]) -ne $oldDecoderHash) {
            throw 'failed to restore the preexisting decoder exactly'
        }
    } else {
        & $adb shell "rm -f -- '$decoderRemote'"
    }
    foreach ($name in $toggleNames) {
        $restored = Read-Toggle $name
        $original = $originalToggles[$name]
        if ($restored.present -ne $original.present -or
            ($restored.present -and [string]$restored.value -ne [string]$original.value)) {
            throw "failed to restore toggle $name exactly"
        }
    }
}

if ($completed) { Write-Output "wrote live XR sweep to $destination" }
