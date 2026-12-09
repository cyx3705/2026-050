[CmdletBinding()]
param([string]$Python='python')
$ErrorActionPreference='Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python (Join-Path $PSScriptRoot 'Prepare-BoundaryExperiment.py')
    if($LASTEXITCODE -ne 0){throw 'Boundary evidence preparation failed'}
    $nomosEngine = if ($env:NOMOS_ENGINE_DIR) { $env:NOMOS_ENGINE_DIR } else { Join-Path (Split-Path (Split-Path $PSScriptRoot)) '2026-047-Nomos' }
    $nomosSolver=Join-Path $nomosEngine 'b-code-cpp内核/build/BoundaryExperiment.exe'
    if(-not(Test-Path -LiteralPath $nomosSolver)){throw 'Build the C++ tools first with Build.ps1'}
    & $nomosSolver 'b-Data/BoundaryExperiment' 'b-Data/BoundaryExperiment/route.json'
    if($LASTEXITCODE -ne 0){throw 'Boundary route proposal failed'}
    & $Python (Join-Path $PSScriptRoot 'Finalize-BoundaryExperiment.py')
    if($LASTEXITCODE -ne 0){throw 'Boundary transaction validation/integration failed'}
} finally { Pop-Location }
