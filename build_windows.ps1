param([switch]$NoFfmpeg, [switch]$SkipInstall, [string]$Dist = "dist")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

if (-not $SkipInstall) {
    python -m pip install -r requirements.txt pyinstaller pillow
    if ($LASTEXITCODE) { throw "pip install failed" }
}
New-Item -ItemType Directory -Force build | Out-Null
python -c "from PySide6.QtWidgets import QApplication; a = QApplication([]); import gui; gui.save_ico('build/app.ico')"
if ($LASTEXITCODE) { throw "icon failed" }

python -m PyInstaller --noconfirm --clean --distpath $Dist --workpath (Join-Path $Dist "_work") autoeditor.spec
if ($LASTEXITCODE) { throw "pyinstaller failed" }

$out = Join-Path $Dist "AutoEditor"
if (-not $NoFfmpeg) {
    $ff = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
    $fp = (Get-Command ffprobe -ErrorAction SilentlyContinue).Source
    if ($ff -and $fp) {
        $root = Split-Path (Split-Path $ff)
        $lic = Join-Path $root "LICENSE"; $rd = Join-Path $root "README.txt"
        if (-not (Test-Path $lic)) { throw "no LICENSE next to $ff, can't bundle ffmpeg without it. Use the full ffmpeg zip or -NoFfmpeg" }
        $ver = (& $ff -hide_banner -version | Select-Object -First 1) -replace '^ffmpeg version (\S+).*', '$1'
        $src = if (Test-Path $rd) { (Select-String -Path $rd -Pattern '^Source Code:\s*(\S+)' | Select-Object -First 1).Matches.Groups[1].Value }
        if (-not $src) { $src = "https://ffmpeg.org/download.html" }
        $gpl = if ((& $ff -hide_banner -version) -match '--enable-version3') { "GPL version 3" } else { "GPL version 2 or later" }
        New-Item -ItemType Directory -Force "$out\ffmpeg" | Out-Null
        Copy-Item $ff, $fp, $lic "$out\ffmpeg\"
        if (Test-Path $rd) { Copy-Item $rd "$out\ffmpeg\" }
        Get-ChildItem "$out\ffmpeg" -Force | % { $_.Attributes = "Archive" }
        @"
ffmpeg.exe and ffprobe.exe in this folder are FFmpeg $ver (https://ffmpeg.org),
unmodified. They're licensed under the $gpl, the full text is in LICENSE.
README.txt lists how they were built and the libraries inside them.

Source code: $src

Auto Editor runs them as separate programs. The GPL covers them, not Auto Editor.
"@ | Set-Content "$out\ffmpeg\NOTICE.txt" -Encoding utf8
        Write-Host "bundled ffmpeg $ver from $(Split-Path $ff), with its licence"
    } else {
        Write-Warning "no ffmpeg on PATH, the build will need one installed"
    }
}

$zip = Join-Path $Dist "AutoEditor-windows.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $out -DestinationPath $zip -CompressionLevel Optimal
Write-Host "done: $out  ($zip)"
