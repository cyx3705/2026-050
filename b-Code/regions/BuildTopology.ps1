[CmdletBinding()]
param([ValidateSet('cities','units','links','water')][string]$Part='units',[switch]$Isolated)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path $PSScriptRoot)
$kernel=Join-Path (Split-Path $project) '2026-052-NomosCore/b-code-内核'
$include=Join-Path $kernel 'include'
$out=Join-Path $kernel 'build'
if($Isolated){$out=Join-Path $out 'isolated'}
$library=Join-Path $out 'NomosCore.lib'
if (!(Test-Path -LiteralPath $library)) { throw 'Build the NomosCore native library first' }
$vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$installation=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars=Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
if (!(Test-Path -LiteralPath (Join-Path $out 'libzstd.dll'))) { throw 'Build the NomosCore native reader first' }
$operators=Join-Path (Split-Path $kernel) 'b-算子库/include'
$units=if($Part -eq 'water'){
    Join-Path (Split-Path $PSScriptRoot) 'water/water_ranks.cpp'
}else{
    Join-Path $PSScriptRoot "static_$Part.cpp"
}
$units=($units|ForEach-Object { '"'+$_+'"' }) -join ' '
$binary=if($Part -eq 'water'){
    Join-Path $out 'NomosWaterRanks.exe'
}else{
    Join-Path $out "NomosTopology-$Part.exe"
}
$objects=Join-Path $out "compiler-$Part"
New-Item -ItemType Directory -Force -Path $objects | Out-Null
Push-Location $objects
try {
    $cmd='call "{0}" >nul && cl /nologo /std:c++17 /O2 /fp:precise /EHsc /utf-8 /MT /W4 /MP /I"{1}" /I"{5}" "{2}" {3} /Fe:"{4}" /link /LTCG' -f $vcvars,$include,$library,$units,$binary,$operators
    $OutputEncoding = [Text.UTF8Encoding]::new($false)
    $cmd | & node (Join-Path $PSScriptRoot '../../../2026-052-NomosCore/b-缓存库/run-compiler.mjs')
    if($LASTEXITCODE){throw 'Topology compiler build failed'}
} finally { Pop-Location }
