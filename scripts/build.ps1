param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $RepoRoot

if (-not $Python) {
    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPy) {
        $Python = $venvPy
    } else {
        $Python = "python"
    }
}

$WorkDir = Join-Path $RepoRoot "work"
New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null

$env:PYTHONUTF8 = "1"
$env:PYINSTALLER_CONFIG_DIR = Join-Path $WorkDir "pyi"

$csc = Join-Path $env:SystemRoot "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path -LiteralPath $csc)) {
    throw "未找到 .NET Framework 4 编译器: $csc"
}

& $csc /nologo /codepage:65001 /optimize+ /target:winexe /platform:x64 `
    /win32icon:src\YiMu.ico /out:work\launch.exe `
    /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll `
    launcher\Launch.cs
if ($LASTEXITCODE) { throw "启动器编译失败" }

& $Python -m PyInstaller --noconfirm --distpath work\release --workpath work\build scripts\YiMuAI.spec
if ($LASTEXITCODE) { throw "PyInstaller 打包失败" }

& $Python scripts\pack.py
if ($LASTEXITCODE) { throw "单文件封装失败" }

Get-FileHash "work\译幕AI.exe" -Algorithm SHA256
