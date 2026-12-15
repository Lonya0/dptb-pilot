param(
  [string]$PythonPath, [string]$Workspace, [string]$DshPath,
  [string]$NodePath, [string]$NpmPath, [string]$Profile,
  [switch]$CheckOnly, [switch]$NonInteractive,
  [switch]$InstallDependencies, [switch]$PrepareRag
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
. (Join-Path $repo 'full_codex_plugin\dptb-pilot-full\scripts\environment.ps1')
try {
  $Workspace = Select-DptbWorkspace -Value $Workspace -CurrentDirectory (Get-Location).Path -NonInteractive:$NonInteractive
  if (-not $PythonPath) {
    $PythonPath = Join-Path $repo '.venv'
    if (-not $NonInteractive) {
      $chosen = Read-Host "Existing Python 3.11+ environment [$PythonPath]"
      if ($chosen) { $PythonPath = $chosen }
    }
  }
  $python = Resolve-DptbPython $PythonPath $repo
  if (-not $python) { throw 'Supply an existing Python environment with -PythonPath.' }
  Set-DptbPythonPath $python
  if ($NodePath) { $env:PATH = (Split-Path -Parent $NodePath) + [IO.Path]::PathSeparator + $env:PATH }
  $env:PYTHONUTF8 = '1'
  $env:PYTHONIOENCODING = 'utf-8'
  $arguments = @((Join-Path $PSScriptRoot 'setup.py'), '--workspace', $Workspace)
  if ($DshPath) { $arguments += @('--dsh-path', $DshPath) }
  if ($NodePath) { $arguments += @('--node-path', $NodePath) }
  if ($NpmPath) { $arguments += @('--npm-path', $NpmPath) }
  if ($Profile) { $arguments += @('--profile', $Profile) }
  if ($CheckOnly) { $arguments += '--check-only' }
  if ($NonInteractive) { $arguments += '--non-interactive' }
  if ($InstallDependencies) { $arguments += '--install-dependencies' }
  if ($PrepareRag) { $arguments += '--prepare-rag' }
  & $python @arguments
  exit $LASTEXITCODE
} catch { Write-Error $_.Exception.Message; exit 1 }
