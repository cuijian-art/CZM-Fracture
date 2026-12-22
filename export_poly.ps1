param([switch]$Snapshot, [string[]]$CaseName=@('tet','tet10','hex'))
$ErrorActionPreference='Stop'
foreach ($case in $CaseName) {
 $folder=Join-Path $PSScriptRoot $case
 $job="poly30_$case"
 $scratch=Join-Path $env:TEMP "czm30_run_$case"
 $source=Join-Path $folder "$job.odb"
 if ($Snapshot) {$source=Join-Path $scratch "$job.odb"}
 if (!(Test-Path $source)) {continue}
 Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'export_odb.py') -Destination $scratch -Force
 if (!$Snapshot) {Copy-Item -LiteralPath $source -Destination $scratch -Force}
 Push-Location $scratch
 try {
  & abaqus python 'export_odb.py' "$job.odb" "$job.json" "$job.inp"
  if ((Test-Path "$job.json") -and ($LASTEXITCODE -eq 0)) {Copy-Item -LiteralPath "$job.json" -Destination $folder -Force}
 } finally {Pop-Location}
}


