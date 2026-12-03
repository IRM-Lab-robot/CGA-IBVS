$ErrorActionPreference = 'Stop'
$runArguments = @($args)
$distribution = $env:CGA_WSL_DISTRO
if ([string]::IsNullOrWhiteSpace($distribution)) {
    $distribution = 'Ubuntu-22.04'
}
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw '请安装 WSL 和 Ubuntu 22.04，或在 Ubuntu 终端运行 run.py。'
}
$windowsRoot = $PSScriptRoot.Replace('\', '/')
$linuxRoot = & wsl.exe --distribution $distribution --exec wslpath -a -u $windowsRoot
if ($LASTEXITCODE -ne 0) {
    throw '无法将工程路径转换为 WSL 路径。'
}
$linuxRoot = ($linuxRoot | Select-Object -Last 1).Trim()
if ([string]::IsNullOrWhiteSpace($linuxRoot) -or -not $linuxRoot.StartsWith('/')) {
    throw 'WSL 返回的工程路径无效。'
}
& wsl.exe --distribution $distribution --cd $linuxRoot --exec .venv-sim/bin/python -B run.py @runArguments
exit $LASTEXITCODE
