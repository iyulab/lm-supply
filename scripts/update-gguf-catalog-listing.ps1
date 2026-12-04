#!/usr/bin/env pwsh
<#
.SYNOPSIS
  Records the weight files of every GGUF catalog repository, with their lengths, in GgufCatalogListing.cs.

.DESCRIPTION
  Reads the RepoId of every entry of GgufModelRegistry.cs, lists each repository on Hugging Face and rewrites the table in
  src/LMSupply.Generator/Gguf/GgufCatalogListing.cs. Run it when an entry is added or repointed, or when the LocalOnly test
  GgufCatalogListingTests.TheRecordedListing_IsWhatTheRepositoriesHold reports a difference. EstimatedSizeBytes in the
  registry is written by hand: GgufCatalogListingTests.EveryEstimate_IsTheLengthOfTheDefaultFile names the value it must be.

  The companion-file rule below mirrors GgufModelDownloader.IsCompanionFile; a test holds the recorded files to that method.

.PARAMETER Check
  Write nothing; exit 1 when the file would change.
#>
param([switch]$Check)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$registry = Join-Path $root 'src/LMSupply.Generator/Gguf/GgufModelRegistry.cs'
$target = Join-Path $root 'src/LMSupply.Generator/Gguf/GgufCatalogListing.cs'

function Test-Companion([string]$name) {
    $name -match '^(mmproj|mtp|dflash|imatrix)' -or [IO.Path]::GetFileNameWithoutExtension($name) -match 'imatrix$'
}

$repos = [regex]::Matches([IO.File]::ReadAllText($registry), '(?m)^\s*RepoId = "([^"]+)"') |
    ForEach-Object { $_.Groups[1].Value } | Select-Object -Unique
if (-not $repos) { throw "No RepoId found in $registry" }

$rows = [Text.StringBuilder]::new()
$count = 0
foreach ($repo in $repos) {
    $tree = Invoke-RestMethod "https://huggingface.co/api/models/$repo/tree/main?recursive=1"
    $files = @($tree | Where-Object { $_.path -match '\.gguf$' } |
        ForEach-Object { [pscustomobject]@{ Name = ($_.path -split '/')[-1]; Size = [long]$_.size } } |
        Where-Object { -not (Test-Companion $_.Name) })
    if ($files.Count -eq 0) { throw "$repo lists no GGUF model file" }
    [Array]::Sort($files, [Comparison[object]] {
        param($a, $b) if ($a.Size -ne $b.Size) { $a.Size.CompareTo($b.Size) } else { [string]::CompareOrdinal($a.Name, $b.Name) } })
    [void]$rows.Append("            [`"$repo`"] =`n            [`n")
    foreach ($f in $files) {
        $size = $f.Size.ToString('N0', [cultureinfo]::InvariantCulture).Replace(',', '_')
        [void]$rows.Append("                new(`"$($f.Name)`", $size),`n")
        $count++
    }
    [void]$rows.Append("            ],`n")
}

$current = [IO.File]::ReadAllText($target).Replace("`r`n", "`n")
$open = "        {`n"
$start = $current.LastIndexOf($open) + $open.Length
$end = $current.LastIndexOf("        };`n")
$updated = $current.Substring(0, $start) + $rows + $current.Substring($end)
if ($updated -ceq $current) { Write-Host "unchanged: $count files in $($repos.Count) repositories"; exit 0 }
if ($Check) { Write-Host "GgufCatalogListing.cs differs from the live repositories; run without -Check"; exit 1 }
[IO.File]::WriteAllText($target, $updated)
Write-Host "updated: $count files in $($repos.Count) repositories"
exit 0
