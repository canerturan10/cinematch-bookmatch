<#
.SYNOPSIS
  CineMatch & BookMatch görev çalıştırıcısı (Makefile'ın Windows karşılığı, CLAUDE.md §4).

.EXAMPLE
  .\tasks.ps1 setup
  .\tasks.ps1 test
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("help", "setup", "inspect", "preprocess", "enrich", "train", "covers", "evaluate", "api", "web", "demo", "rehearse", "test", "lint")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
# conda -p ortamında python.exe kökte, venv'de Scripts\ altındadır.
$Py = @((Join-Path $Venv "python.exe"), (Join-Path $Venv "Scripts\python.exe")) |
    Where-Object { Test-Path $_ } | Select-Object -First 1

function Invoke-Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    if (-not $Py) { throw ".venv bulunamadı. Önce: .\tasks.ps1 setup" }
    # PowerShell 5.1'de native stderr çıktısı (ör. pip uyarıları) "Stop" altında hata sayılır;
    # başarıyı yalnızca çıkış koduna göre değerlendiriyoruz.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Py @PyArgs } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "Komut başarısız (çıkış kodu $LASTEXITCODE): python $PyArgs" }
}

Push-Location $Root
try {
    switch ($Task) {
        "help" {
            Write-Output "Görevler: setup, inspect, preprocess, enrich, train, covers, evaluate, api, web, demo, rehearse, test, lint"
        }
        "setup" {
            if (-not $Py) {
                $conda = Get-Command conda -ErrorAction SilentlyContinue
                $py311 = $null
                try { $py311 = (& py -3.11 -c "import sys; print(sys.executable)") 2>$null } catch {}
                if ($py311) {
                    & py -3.11 -m venv $Venv
                } elseif ($conda) {
                    & conda create -y -q -p $Venv python=3.11
                } else {
                    throw "Python 3.11 bulunamadı. Python 3.11 veya Miniconda kurun."
                }
                $Py = @((Join-Path $Venv "python.exe"), (Join-Path $Venv "Scripts\python.exe")) |
                    Where-Object { Test-Path $_ } | Select-Object -First 1
            }
            Invoke-Py -m pip install --upgrade pip
            Invoke-Py -m pip install -r requirements.txt
        }
        "inspect"    { Invoke-Py -m ml.inspect_raw }
        "preprocess" { Invoke-Py -m ml.preprocess_movies; if (Test-Path "ml\preprocess_books.py") { Invoke-Py -m ml.preprocess_books } }
        "enrich"     { Invoke-Py -m ml.enrich }
        "train"      { Invoke-Py -m ml.train_movies; if (Test-Path "ml\train_books.py") { Invoke-Py -m ml.train_books } }
        "covers"     { Invoke-Py -m ml.enrich covers }
        "evaluate"   { Invoke-Py -m ml.evaluate }
        "api"        { Invoke-Py -m uvicorn backend.main:app --reload --port 8000 }
        "web"        { Push-Location (Join-Path $Root "frontend"); try { npm run dev } finally { Pop-Location } }
        "demo"       {
            # Sunum: derlenmiş arayüz + --reload'suz backend; internet gerekmez. Ctrl+C ikisini de kapatır.
            if (-not $Py) { throw ".venv bulunamadı. Önce: .\tasks.ps1 setup" }
            $api = Start-Process $Py "-m uvicorn backend.main:app --port 8000" -WorkingDirectory $Root -NoNewWindow -PassThru
            Push-Location (Join-Path $Root "frontend")
            try {
                npm run build
                if ($LASTEXITCODE -ne 0) { throw "Arayüz derlenemedi" }
                Write-Output "Hazır olunca: http://localhost:5173 (model yüklemesi birkaç saniye sürer)"
                npm run preview
            } finally {
                Pop-Location
                if (-not $api.HasExited) { Stop-Process -Id $api.Id -Force }
            }
        }
        "rehearse"   {
            Push-Location (Join-Path $Root "frontend")
            try {
                npm run build
                if ($LASTEXITCODE -ne 0) { throw "Arayüz derlenemedi" }
                npm run rehearse
                if ($LASTEXITCODE -ne 0) { throw "Offline demo provası başarısız" }
            } finally { Pop-Location }
        }
        "test"       {
            Invoke-Py -m pytest -q
            if (Test-Path (Join-Path $Root "frontend\node_modules")) {
                Push-Location (Join-Path $Root "frontend"); try { npm test } finally { Pop-Location }
            }
        }
        "lint"       { Invoke-Py -m ruff check .; Invoke-Py -m ruff format --check . }
    }
} finally {
    Pop-Location
}
