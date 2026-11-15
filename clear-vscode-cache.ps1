# VS Code Clean Startup Script
# Run this script to clear VS Code cache and prevent old files from being restored

Write-Host "🧹 Cleaning VS Code cache and workspace data..." -ForegroundColor Cyan

# Clear VS Code user data cache (adjust path if VS Code is installed differently)
$vscodeUserData = "$env:APPDATA\Code\User"
$vscodeWorkspaceStorage = "$vscodeUserData\workspaceStorage"
$vscodeCachedExtensions = "$vscodeUserData\CachedExtensions"

# Clear workspace storage
if (Test-Path $vscodeWorkspaceStorage) {
    Write-Host "🗂️ Clearing workspace storage..." -ForegroundColor Yellow
    Remove-Item -Path "$vscodeWorkspaceStorage\*" -Recurse -Force -ErrorAction SilentlyContinue
}

# Clear cached extensions data
if (Test-Path $vscodeCachedExtensions) {
    Write-Host "🔌 Clearing cached extensions..." -ForegroundColor Yellow
    Remove-Item -Path $vscodeCachedExtensions -Force -ErrorAction SilentlyContinue
}

# Clear recent files list
$recentlyOpened = "$vscodeUserData\globalStorage\state.vscdb"
if (Test-Path $recentlyOpened) {
    Write-Host "📁 Clearing recently opened files..." -ForegroundColor Yellow
    Remove-Item -Path $recentlyOpened -Force -ErrorAction SilentlyContinue
}

# Clear workspace state in current project
$currentWorkspace = Get-Location
$vscodeFolder = Join-Path $currentWorkspace ".vscode"
if (Test-Path $vscodeFolder) {
    Write-Host "💼 Clearing current workspace state..." -ForegroundColor Yellow
    Remove-Item -Path "$vscodeFolder\*.code-workspace" -Force -ErrorAction SilentlyContinue
}

Write-Host "✅ VS Code cache cleared! Next time you open VS Code, it will start fresh." -ForegroundColor Green
Write-Host "💡 Your settings in .vscode/settings.json are configured to prevent file restoration." -ForegroundColor Cyan

# Optional: Restart VS Code if it's running
$vscodeProcess = Get-Process "Code" -ErrorAction SilentlyContinue
if ($vscodeProcess) {
    Write-Host "🔄 VS Code is currently running. You may want to restart it to apply changes." -ForegroundColor Yellow
    $response = Read-Host "Would you like to restart VS Code now? (y/n)"
    if ($response -eq 'y' -or $response -eq 'Y') {
        Stop-Process -Name "Code" -Force
        Start-Sleep -Seconds 2
        Start-Process "code" -ArgumentList $currentWorkspace
        Write-Host "🚀 VS Code restarted!" -ForegroundColor Green
    }
}
