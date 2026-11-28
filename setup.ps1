$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$setupDir = Join-Path $PSScriptRoot '.setup'
$uv = Join-Path $setupDir 'uv.exe'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $setupDir 'python'
$env:UV_CACHE_DIR = Join-Path $setupDir 'cache'

Push-Location -LiteralPath $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path $setupDir | Out-Null
    if (-not (Test-Path -LiteralPath $uv)) {
        Write-Host 'Downloading the Python setup tool...'
        $url = 'https://github.com/astral-sh/uv/releases/download/0.13.10/uv-x86_64-pc-windows-msvc.zip'
        $archive = Join-Path $setupDir 'uv.zip'
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive -TimeoutSec 60
        } catch {
            $node = Get-Command node.exe -ErrorAction SilentlyContinue
            if (-not $node) { throw }
            $download = 'const [url, path] = process.argv.slice(1); fetch(url).then(async r => { if (!r.ok) throw Error(r.status); require(''node:fs'').writeFileSync(path, Buffer.from(await r.arrayBuffer())); }).catch(e => { console.error(e); process.exitCode = 1; });'
            & $node.Source -e $download $url $archive
            if ($LASTEXITCODE -ne 0) { throw 'Could not download uv.' }
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $setupDir -Force
        Remove-Item -LiteralPath $archive
    }

    Write-Host 'Preparing Python 3.12 and the local app dependencies...'
    & $uv python install 3.12 --no-bin --no-registry
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare Python 3.12.' }
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        & $uv venv --python 3.12 --managed-python
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the local Python environment.' }
    }
    & $uv pip install --python '.venv\Scripts\python.exe' -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the app dependencies.' }
    New-Item -ItemType File -Force -Path '.venv\socket-tracker-ready' | Out-Null
} finally {
    Pop-Location
}
