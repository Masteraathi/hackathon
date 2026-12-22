@echo off
setlocal enabledelayedexpansion

:: ==========================================
:: CONFIGURATION
:: ==========================================
set "BRANCH=main"
set "MAX_SIZE_BYTES=99614720"
:: 99614720 bytes = 95 MB

echo [1/7] Checking Git and Git LFS...
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Git is not installed! Download from: https://git-scm.com
    pause
    exit /b 1
)

git lfs version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Git LFS is not installed! Download from: https://git-lfs.com
    pause
    exit /b 1
)

echo [2/7] Initializing Git repository...
if not exist ".git" (
    git init
    git branch -M %BRANCH%
) else (
    echo Git is already initialized in this folder.
)

git lfs install
git config http.postBuffer 524288000
git config http.maxRequestBuffer 100M
git config core.compression 0

echo [3/7] Creating .gitignore for heavy build/dependency folders...
if not exist ".gitignore" (
    (
        echo node_modules/
        echo .next/
        echo dist/
        echo build/
        echo __pycache__/
        echo .env
        echo .DS_Store
    ) > .gitignore
)

echo [5/7] Staging all files...
git add .

echo [6/7] Committing files...
set /p COMMIT_MSG="Enter commit message (or press Enter for 'Initial commit'): "
if "%COMMIT_MSG%"=="" set "COMMIT_MSG=Initial commit"
git commit -m "%COMMIT_MSG%"

echo [7/7] Connecting to GitHub and pushing...
git remote get-url origin >nul 2>&1
if %errorlevel% neq 0 (
    set /p REPO_URL="Paste your GitHub Repository URL (e.g., https://github.com): "
    git remote add origin "!REPO_URL!"
)

git push -u origin %BRANCH%

echo.
if %errorlevel% neq 0 (
    echo ========================================================
    echo PUSH FAILED! Common reasons:
    echo 1. Your GitHub repo is not empty ^(has a README/License^).
    echo    Run: git pull origin %BRANCH% --allow-unrelated-histories
    echo 2. You exceeded GitHub's 1 GB free Git LFS storage limit.
    echo ========================================================
) else (
    echo ========================================================
    echo SUCCESS! Project initialized and pushed to GitHub.
    echo ========================================================
)
pause
