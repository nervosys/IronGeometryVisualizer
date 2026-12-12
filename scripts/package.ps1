<#
.SYNOPSIS
  Build a release of the igv binary and package it as dist/igv-<version>-<target>[-lean].zip.

.DESCRIPTION
  The archive holds igv(.exe), README.md, CHANGELOG.md, LICENSE-MIT, LICENSE-APACHE, NOTICE and
  THIRD-PARTY-LICENSES.md, a list of every crate linked into the binary with its licence and source, generated from
  `cargo metadata` for exactly the features built. A SHA-256 checksum file is written next to the archive.

  IronGeometryConverter must be checked out at ../IronGeometryConverter (a path dependency). Build from committed
  sources on both sides so the release is reproducible; the script refuses to run on a dirty tree unless -AllowDirty.

.PARAMETER Lean
  Build without native CAD (`--no-default-features --features window,rtx`): about 26 MB instead of about 140 MB, and
  far quicker and lighter to compile.

.PARAMETER TargetDir
  Cargo target directory (defaults to the one in .cargo/config.toml).

.EXAMPLE
  ./scripts/package.ps1 -Lean
#>
param(
    [switch]$Lean,
    [switch]$AllowDirty,
    [string]$TargetDir = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-Clean([string]$dir) {
    $status = git -C $dir status --porcelain --untracked-files=no
    return [string]::IsNullOrWhiteSpace(($status | Out-String))
}
$converter = Join-Path (Split-Path -Parent $root) "IronGeometryConverter"
if (-not $AllowDirty) {
    if (-not (Test-Clean $root)) { throw "igv has uncommitted changes (use -AllowDirty for a test package)" }
    if (-not (Test-Clean $converter)) { throw "IronGeometryConverter has uncommitted changes (use -AllowDirty for a test package)" }
}

$meta = cargo metadata --format-version 1 --locked | ConvertFrom-Json
$cli = $meta.packages | Where-Object { $_.name -eq "igv-cli" }
$version = $cli.version
$hostLine = (rustc -vV | Select-String "^host:").ToString()
$target = $hostLine.Split(":")[1].Trim()
if ($TargetDir -eq "") { $TargetDir = $meta.target_directory }

$featureArgs = @()
$features = "default"
if ($Lean) {
    $featureArgs = @("--no-default-features", "--features", "window,rtx")
    $features = "window,rtx"
}
Write-Host "Building igv $version for $target ($features) into $TargetDir"
cargo build --release --locked -p igv-cli --target-dir $TargetDir @featureArgs
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

$exe = if ($IsWindows -or $env:OS -eq "Windows_NT") { "igv.exe" } else { "igv" }
$bin = Join-Path $TargetDir "release/$exe"

# Third-party licences: walk the resolve graph from igv-cli for the features actually built (normal dependencies only).
$filterArgs = @("--format-version", "1", "--locked", "--filter-platform", $target) + $featureArgs
$resolved = cargo metadata @filterArgs | ConvertFrom-Json
$byId = @{}
foreach ($p in $resolved.packages) { $byId[$p.id] = $p }
$nodes = @{}
foreach ($n in $resolved.resolve.nodes) { $nodes[$n.id] = $n }
$start = ($resolved.packages | Where-Object { $_.name -eq "igv-cli" }).id
$seen = @{}
$stack = [System.Collections.Generic.Stack[string]]::new()
$stack.Push($start)
while ($stack.Count -gt 0) {
    $id = $stack.Pop()
    if ($seen.ContainsKey($id)) { continue }
    $seen[$id] = $true
    foreach ($d in $nodes[$id].deps) {
        $normal = $d.dep_kinds | Where-Object { $null -eq $_.kind }
        if ($normal) { $stack.Push($d.pkg) }
    }
}
$rows = foreach ($id in $seen.Keys) {
    $p = $byId[$id]
    $src = if ($p.repository) { $p.repository } elseif ($p.source) { $p.source } else { "workspace / path dependency" }
    [pscustomobject]@{ Name = $p.name; Version = $p.version; License = $p.license; Source = $src }
}
$rows = $rows | Sort-Object Name, Version
$noLicence = @($rows | Where-Object { [string]::IsNullOrWhiteSpace($_.License) })

$stage = Join-Path $root "dist/igv-$version-$target$(if ($Lean) { '-lean' })"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item $bin $stage
foreach ($f in "README.md", "CHANGELOG.md", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE") { Copy-Item $f $stage }

$md = @("# Third-party licences", "",
    "igv $version ($target, features: $features) links the crates below. igv itself is MIT OR Apache-2.0; NOTICE lists",
    "the third-party assets embedded in the binary. Each crate's full licence text is in its source distribution.", "",
    "| Crate | Version | Licence | Source |", "|---|---|---|---|")
foreach ($r in $rows) { $md += "| $($r.Name) | $($r.Version) | $($r.License) | $($r.Source) |" }
$md | Set-Content -Encoding utf8 (Join-Path $stage "THIRD-PARTY-LICENSES.md")

$zip = "$stage.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
"$hash  $(Split-Path -Leaf $zip)" | Set-Content -Encoding ascii "$zip.sha256"

$size = [math]::Round((Get-Item $bin).Length / 1MB, 1)
Write-Host "Packaged $zip ($size MB binary, $($rows.Count) crates)"
if ($noLicence.Count -gt 0) {
    Write-Warning "crates without a licence field (check by hand): $(($noLicence | ForEach-Object { $_.Name }) -join ', ')"
}
