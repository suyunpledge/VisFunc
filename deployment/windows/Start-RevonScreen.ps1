param([Parameter(Mandatory)][string]$PythonExe, [Parameter(Mandatory)][string]$TokenFile)
$ErrorActionPreference = 'Stop'
$taskName = 'VisFunc Revon screen MCP'
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$pythonPath = (Resolve-Path -LiteralPath $PythonExe).Path
$windowless = Join-Path (Split-Path -Parent $pythonPath) 'pythonw.exe'
if (Test-Path -LiteralPath $windowless -PathType Leaf) { $pythonPath = $windowless }
$credentialPath = (Resolve-Path -LiteralPath $TokenFile).Path
$arguments = '-I -m motionspec agent-mcp --no-images --http 127.0.0.1:18765 --token-file "' + $credentialPath + '"'
$task = Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
if ($task) {
    $taskUser = $task.Principal.UserId
    $sid = if ($taskUser -match '^S-1-') { $taskUser } else {
        ([Security.Principal.NTAccount]::new($taskUser)).Translate([Security.Principal.SecurityIdentifier]).Value
    }
    if ($task.Actions.Count -ne 1 -or $task.Actions[0].Execute -ne $pythonPath -or
        $task.Actions[0].Arguments -ne $arguments -or
        $sid -ne [Security.Principal.WindowsIdentity]::GetCurrent().User.Value) {
        throw "An existing task with this name has a different command or user."
    }
} else {
    $action = New-ScheduledTaskAction -Execute $pythonPath -Argument $arguments
    $principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings | Out-Null
}
Start-ScheduledTask -TaskName $taskName
