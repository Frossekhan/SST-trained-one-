# Disk Cleanup Script for Whisper Speech-to-Text
# Run this in PowerShell as Administrator

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Disk Cleanup for Whisper App" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check current disk space
$drive = Get-PSDrive C
$freeGB = [math]::Round($drive.Free / 1GB, 2)
Write-Host "Current free space: $freeGB GB" -ForegroundColor Yellow
Write-Host ""

if ($freeGB -lt 1) {
    Write-Host "Disk is full! Starting cleanup..." -ForegroundColor Red
    Write-Host ""
    
    # 1. Clean temp files
    Write-Host "[1/5] Cleaning temporary files..." -ForegroundColor Green
    $tempPath = $env:TEMP
    if (Test-Path $tempPath) {
        Remove-Item "$tempPath\*" -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "  Done" -ForegroundColor Green
    }
    Write-Host ""
    
    # 2. Clean Windows temp
    Write-Host "[2/5] Cleaning Windows temp files..." -ForegroundColor Green
    $winTemp = "C:\Windows\Temp"
    if (Test-Path $winTemp) {
        Remove-Item "$winTemp\*" -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "  Done" -ForegroundColor Green
    }
    Write-Host ""
    
    # 3. Empty Recycle Bin
    Write-Host "[3/5] Emptying Recycle Bin..." -ForegroundColor Green
    Clear-RecycleBin -Force -ErrorAction SilentlyContinue
    Write-Host "  Done" -ForegroundColor Green
    Write-Host ""
    
    # 4. Clean browser cache
    Write-Host "[4/5] Cleaning browser cache..." -ForegroundColor Green
    $paths = @(
        "$env:LOCALAPPDATA\Google\Chrome\User Data\Default\Cache",
        "$env:LOCALAPPDATA\Google\Chrome\User Data\Default\Code Cache",
        "$env:LOCALAPPDATA\Microsoft\Edge\User Data\Default\Cache"
    )
    foreach ($path in $paths) {
        if (Test-Path $path) {
            Remove-Item "$path\*" -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "  Done" -ForegroundColor Green
    Write-Host ""
    
    # 5. Clean Hugging Face cache
    Write-Host "[5/5] Cleaning Hugging Face cache..." -ForegroundColor Green
    $hfCache = "$env:USERPROFILE\.cache\huggingface"
    if (Test-Path $hfCache) {
        Get-ChildItem $hfCache -Recurse -Filter "*.incomplete" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        Write-Host "  Done" -ForegroundColor Green
    }
    Write-Host ""
    
    # Check final disk space
    $drive = Get-PSDrive C
    $freeGB = [math]::Round($drive.Free / 1GB, 2)
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  Cleanup Complete!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "Free space now: $freeGB GB" -ForegroundColor Green
    
    if ($freeGB -ge 1) {
        Write-Host ""
        Write-Host "SUCCESS! You can now run: python app_enhanced.py" -ForegroundColor Green
    } else {
        Write-Host ""
        Write-Host "Still need more space. Try:" -ForegroundColor Yellow
        Write-Host "  - Move large files to external drive" -ForegroundColor White
        Write-Host "  - Uninstall unused programs" -ForegroundColor White
    }
} else {
    Write-Host "You have enough free space ($freeGB GB)" -ForegroundColor Green
    Write-Host "You can run: python app_enhanced.py" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")