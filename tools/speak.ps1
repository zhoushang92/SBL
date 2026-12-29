# Windows PowerShell 5.1. Offline synthesis only, no playback or microphone.
param([string]$Destination = 'data/mandarin/utterances')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1'
} | Select-Object -First 1
if ($null -eq $asTask) { throw 'WinRT AsTask is not available.' }
$asyncReader = $asTask.MakeGenericMethod($streamType)
$source = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'dialogues.json') -Encoding UTF8 -Raw | ConvertFrom-Json
$voices = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices
$tts = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::new()
try {
    $folder = [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination))
    foreach ($scene in $source.scenes) {
        $i = 0
        foreach ($phase in $scene.phases) {
            foreach ($turn in $phase.turns) {
                foreach ($j in 1..($turn.Count - 1)) {
                    $who = if ($j -eq 1) { $turn[0] } elseif ($phase.partner -eq 'A') { 'B' } else { 'A' }
                    $name = $source.voices.$who
                    $voice = $voices | Where-Object { $_.DisplayName -eq $name } | Select-Object -First 1
                    if (-not $voice) { throw ('Missing voice ' + $name) }
                    $file = Join-Path $folder.FullName ('{0}_{1:D2}_{2}.wav' -f $scene.name, $i, $who)
                    if (Test-Path -LiteralPath $file) { throw ('Existing file: ' + $file) }
                    $tts.Voice = $voice
                    $task = $asyncReader.Invoke($null, @($tts.SynthesizeTextToStreamAsync($turn[$j])))
                    $speech = $task.GetAwaiter().GetResult()
                    try {
                        $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($speech)
                        $writer = [IO.File]::Open($file, [IO.FileMode]::CreateNew)
                        try { $reader.CopyTo($writer) } finally { $writer.Dispose(); $reader.Dispose() }
                    } finally { $speech.Dispose() }
                    $i++
                }
            }
        }
        Write-Output ('{0}: {1} utterances' -f $scene.name, $i)
    }
} finally { $tts.Dispose() }
