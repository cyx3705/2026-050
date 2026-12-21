[CmdletBinding()]
param([ValidateSet('lines','faces','coast','index','cities','units')][string]$Part='lines')
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path $PSScriptRoot)
$kernel=Join-Path (Split-Path $project) '2026-052-NomosCore/b-code-内核'
$include=Join-Path $kernel 'include'
$src=Join-Path $kernel 'src'
$out=Join-Path $kernel 'build'
$vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$installation=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars=Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
if (!(Test-Path -LiteralPath (Join-Path $out 'libzstd.dll'))) { throw 'Build the NomosCore native reader first' }
$units=@("$PSScriptRoot\static_$Part.cpp")
$units=($units|ForEach-Object { '"'+$_+'"' }) -join ' '
$binary=Join-Path $out "NomosTopology-$Part.exe"
$objects=Join-Path $out "compiler-$Part"
New-Item -ItemType Directory -Force -Path $objects | Out-Null
Push-Location $objects
try {
    $cmd='call "{0}" >nul && cl /nologo /std:c++17 /O2 /fp:precise /EHsc /utf-8 /MT /W4 /MP /I"{1}" /I"{2}" {3} /Fe:"{4}"' -f $vcvars,$include,$src,$units,$binary
    $OutputEncoding = [Text.UTF8Encoding]::new($false)
    $cmd | & node (Join-Path $PSScriptRoot '../../../2026-052-NomosCore/b-缓存库/run-compiler.mjs')
    if($LASTEXITCODE){throw 'Topology compiler build failed'}
} finally { Pop-Location }
