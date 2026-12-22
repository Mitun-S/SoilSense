# Adds a SoilSense shortcut that opens the app in its own window. Remove it by deleting the two shortcuts.
param([string]$Url = "https://soilsense-odisha.streamlit.app", [switch]$TestOnly)
$ErrorActionPreference = "Stop"
$home_ = Join-Path $env:USERPROFILE "SoilSense"
$icon = Join-Path $PSScriptRoot "..\ps5_soilsense\app\static\soilsense.ico"
$browser = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
             "$env:ProgramFiles\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $browser) { throw "Microsoft Edge or Google Chrome is needed" }
$places = @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))
if ($TestOnly) { $places = @($env:TEMP) }
New-Item -ItemType Directory -Force $home_ | Out-Null
Copy-Item $icon (Join-Path $home_ "soilsense.ico") -Force
$shell = New-Object -ComObject WScript.Shell
foreach ($p in $places) {
    $s = $shell.CreateShortcut((Join-Path $p "SoilSense.lnk"))
    $s.TargetPath, $s.Arguments, $s.IconLocation = $browser, "--app=$Url", (Join-Path $home_ "soilsense.ico")
    $s.Description = "What will solar really do on my roof?"
    $s.Save()
}
if (-not $TestOnly) { Start-Process $browser "--app=$Url" }
Write-Output "ok"
