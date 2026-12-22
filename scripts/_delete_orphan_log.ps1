$ErrorActionPreference = 'Continue'
$t = 'C:\D-pan\Dpanqianyi\数据分析清单\reports\_batch.log'
Write-Host '==================================================' -ForegroundColor Cyan
Write-Host ' 处理被安全软件锁死的 reports\_batch.log' -ForegroundColor Cyan
Write-Host '==================================================' -ForegroundColor Cyan

$pr = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $pr.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  Write-Host '[!] 当前不是管理员。请右键 _delete_orphan_log.cmd -> 以管理员身份运行。' -ForegroundColor Red
  Read-Host '按回车退出'; exit 1
}
Write-Host '[1] 权限: 管理员 OK' -ForegroundColor Green
if (-not (Test-Path -LiteralPath $t)) { Write-Host '[i] 文件已不存在。' -ForegroundColor Green; Read-Host '按回车退出'; exit 0 }

Write-Host '[2] ACL:' -NoNewline
if (Test-Path -LiteralPath $t) { Write-Host '' ; (& icacls $t) 2>&1 | ForEach-Object { Write-Host ('    ' + $_) } }
try { $ga = Get-Acl -LiteralPath $t -ErrorAction Stop; Write-Host ('    OWNER = ' + $ga.Owner) }
catch { Write-Host ('    OWNER 读不到: ' + $_.Exception.Message) -ForegroundColor Yellow }

Write-Host '[3] 直接删除 ...' -NoNewline
try { Remove-Item -LiteralPath $t -Force -ErrorAction Stop; Write-Host ' OK' -ForegroundColor Green }
catch { Write-Host (' 失败 -> ' + $_.Exception.Message) -ForegroundColor Yellow }
if (-not (Test-Path -LiteralPath $t)) { Write-Host '[完成] 已删除（只是权限/ACL 问题，无需重启）' -ForegroundColor Green; Read-Host '按回车退出'; exit 0 }

Write-Host '[4] takeown + icacls /reset 后重试 ...'
(& takeown /f $t /a) 2>&1 | ForEach-Object { Write-Host ('    ' + $_) }
(& icacls $t /reset) 2>&1 | ForEach-Object { Write-Host ('    ' + $_) }
try { Remove-Item -LiteralPath $t -Force -ErrorAction Stop; Write-Host '    OK' -ForegroundColor Green } catch { Write-Host ('    仍失败 -> ' + $_.Exception.Message) -ForegroundColor Yellow }
if (-not (Test-Path -LiteralPath $t)) { Write-Host '[完成] 已删除（ACL 被改坏，已修复并删除）' -ForegroundColor Green; Read-Host '按回车退出'; exit 0 }

Write-Host '[5] 管理员仍 Access denied -> 驱动层拦截，登记“重启后删除”' -ForegroundColor Yellow
$sm = 'SYSTEM\CurrentControlSet\Control\Session Manager'
try {
  $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($sm, $true)
  $vals = [string[]]$key.GetValue('PendingFileRenameOperations', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
  if (-not $vals) { $vals = [string[]]@() }
  $bkDir = 'C:\D-pan\Dpanqianyi\数据分析清单\reports\_backup_20261221'
  New-Item -ItemType Directory -Path $bkDir -Force | Out-Null
  $bk = Join-Path $bkDir ('PendingFileRenameOperations_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.txt')
  Set-Content -LiteralPath $bk -Value $vals -Encoding UTF8
  Write-Host ('    已备份原队列 (' + $vals.Count + ' 条) -> ' + $bk)
  $src = '\??\' + $t
  if ($vals -contains $src) { Write-Host '    队列中已有该条目，跳过。' }
  else {
    $key.SetValue('PendingFileRenameOperations', [string[]]($vals + @($src, '')), [Microsoft.Win32.RegistryValueKind]::MultiString)
    $key.Flush()
    Write-Host ('    已登记: ' + $src + '  ->  (空=删除)') -ForegroundColor Green
  }
  $key.Close()
  Write-Host '[下一步] 重启电脑即可，无需进安全模式。' -ForegroundColor Cyan
} catch { Write-Host ('    登记失败: ' + $_.Exception.Message) -ForegroundColor Red }

Write-Host ('[6] 当前仍存在 = ' + (Test-Path -LiteralPath $t))
Read-Host '按回车退出'
