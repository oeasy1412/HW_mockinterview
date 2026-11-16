#Requires -RunAsAdministrator
# firewall_rules.ps1 —— MockIntv 入站规则四条（幂等：先删旧再建）
# 10300 控制台 / 9000 数据面（唯一限速对象）/ 9300 控制 / 9301 遥测；8800 仅回环无需入站
# 踩坑：直连网络落"未识别网络(公用)"时先 Set-NetConnectionProfile ... -NetworkCategory Private

$Ports = @(10300, 9000, 9300, 9301)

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

Write-Host "firewall_rules: 4/4 rules installed (10300/9000/9300/9301, profile=any)"
