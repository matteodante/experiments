$ErrorActionPreference = "Stop"

function Find-Clang {
    $cmd = Get-Command clang -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin\clang.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin\clang.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Tools\Llvm\x64\bin\clang.exe",
        "C:\Program Files\LLVM\bin\clang.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    throw "clang.exe not found. Install LLVM or Visual Studio C++ Clang tools and add clang to PATH."
}

$cc = Find-Clang
Write-Host "[build] Using $cc"

New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "build") | Out-Null

$flags = @(
    "-D_CRT_SECURE_NO_WARNINGS",
    "-O3",
    "-march=native",
    "-mavx512f",
    "-mavx512bw",
    "-mavx512vbmi",
    "-mgfni",
    "-mavx512vpopcntdq"
)

$targets = @(
    @{ Src = "src\bench_isa.c";     Out = "build\bench_isa.exe" },
    @{ Src = "src\zen5_showdown.c"; Out = "build\zen5_showdown.exe" },
    @{ Src = "src\difflogic_ca.c";  Out = "build\difflogic_ca.exe" }
)

foreach ($t in $targets) {
    $srcPath = Join-Path $PSScriptRoot $t.Src
    $outPath = Join-Path $PSScriptRoot $t.Out
    Write-Host "[build] $($t.Src) -> $($t.Out)"
    & $cc @flags $srcPath -o $outPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[build] Done."
