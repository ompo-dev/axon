param(
    [string]$Binary = (Join-Path $PSScriptRoot '..\target\release\axon-studio.exe'),
    [string]$Memory = (Join-Path $PSScriptRoot '..\.axon-memory'),
    [string]$Destination = (Join-Path $env:USERPROFILE 'Downloads\AXON Studio'),
    [switch]$SkipShortcut
)

$ErrorActionPreference = 'Stop'

$nativeSources = [ordered]@{
    'tissue.axti' = 'm1-relational-tissue-20261214\tissue.axti'
    'grammar.json' = 'm1-babi-state-20261214\grammar.json'
    'relations.json' = 'm1-babi-state-20261214\relations-v2\program.json'
    'projection.json' = 'm1-babi-state-20261214\projections\program.json'
}
$configuration = [ordered]@{
    native = 'native'
    server = (Resolve-Path -LiteralPath (Join-Path $Memory 'm1-qwen-current-tools\llama-b13335\llama-server.exe')).Path
    qwen3 = (Resolve-Path -LiteralPath (Join-Path $Memory 'm1-llm-control-20261214\Qwen3-0.6B-Q8_0.gguf')).Path
    qwen35 = (Resolve-Path -LiteralPath (Join-Path $Memory 'm1-qwen-current-tools\Qwen3.5-0.8B-Q8_0.gguf')).Path
    threads = 2
}
$Binary = (Resolve-Path -LiteralPath $Binary).Path
foreach ($relative in $nativeSources.Values) {
    if (!(Test-Path -LiteralPath (Join-Path $Memory $relative) -PathType Leaf)) {
        throw "Arquivo nativo ausente: $relative"
    }
}

$Destination = [System.IO.Path]::GetFullPath($Destination)
$nativeDir = Join-Path $Destination 'native'
New-Item -ItemType Directory -Path $nativeDir -Force | Out-Null
foreach ($name in $nativeSources.Keys) {
    Copy-Item -LiteralPath (Join-Path $Memory $nativeSources[$name]) -Destination (Join-Path $nativeDir $name) -Force
}
$configFile = Join-Path $Destination 'axon-studio.json'
if (!(Test-Path -LiteralPath $configFile)) {
    $json = $configuration | ConvertTo-Json
    [System.IO.File]::WriteAllText($configFile, $json, [System.Text.UTF8Encoding]::new($false))
}
$exe = Join-Path $Destination 'AxonStudio.exe'
Copy-Item -LiteralPath $Binary -Destination $exe -Force

$shortcutPath = $null
if (!$SkipShortcut) {
    $desktop = [Environment]::GetFolderPath('DesktopDirectory')
    if (![string]::IsNullOrWhiteSpace($desktop) -and (Test-Path -LiteralPath $desktop)) {
        $shortcutPath = Join-Path $desktop 'AXON Studio.lnk'
        $shell = New-Object -ComObject WScript.Shell
        $shortcut = $shell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = $exe
        $shortcut.WorkingDirectory = $Destination
        $shortcut.Description = 'Chat triplo e laboratório AXON'
        $shortcut.Save()
    }
}

[pscustomobject]@{
    Executable = $exe
    Configuration = $configFile
    Shortcut = $shortcutPath
    SHA256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
} | ConvertTo-Json
