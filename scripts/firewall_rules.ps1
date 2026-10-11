#Requires -RunAsAdministrator
# E5.2 firewall_rules.ps1 —— MockIntv 入站规则四条（幂等：先删旧再建）
# 锁定端口案：8000 控制台+healthz / 9000 数据面（唯一限速对象）/ 9300 控制 / 9301 遥测
# （arch-drafts 历史版本的 8100/8200/8300 一律废弃；client 机 8800 仅回环访问，无需入站规则）
# 建议：双机直连网络若落"未识别网络(公用)"，先 Set-NetConnectionProfile -InterfaceAlias <网卡> -NetworkCategory Private

$Ports = @(8000, 9000, 9300, 9301)

foreach ($p in $Ports) {
  netsh advfirewall firewall delete rule name="MockIntv TCP $p" | Out-Null
  netsh advfirewall firewall add rule name="MockIntv TCP $p" dir=in action=allow `
    protocol=TCP localport=$p profile=any | Out-Null
  if ($LASTEXITCODE -ne 0) {
    Write-Error "netsh add rule failed for port $p (exit $LASTEXITCODE)"
    exit $LASTEXITCODE
  }
  Write-Host "rule added: MockIntv TCP $p"
}

# 自验证段
netsh advfirewall firewall show rule name="MockIntv TCP 9000"

Write-Host "firewall_rules: 4/4 rules installed (8000/9000/9300/9301, profile=any)"
