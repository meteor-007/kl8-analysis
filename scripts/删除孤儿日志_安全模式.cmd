@echo off
setlocal
chcp 936 >nul
rem ---------------------------------------------------------------
rem  Delete the orphan log AND its dead folder, both locked by
rem  QI-ANXIN Tianqing (driver QMGHCore / ghcore64.sys).
rem  Run this only in Safe Mode (in normal mode every call is
rem  denied by the filter driver, even for administrators).
rem  Paths are derived from this script's own folder, so the file
rem  needs no Chinese characters in it (encoding-safe).
rem ---------------------------------------------------------------
for %%i in ("%~dp0..\reports\_batch.log") do set "P=%%~fi"
for %%i in ("%~dp0..\reports") do set "D=%%~fi"
echo ==========================================
echo   Delete orphan log + dead folder
echo   File  : %P%
echo   Folder: %D%
echo ==========================================
echo.
if not exist "%D%" (
  echo [DONE] Folder already gone - nothing to do.
  goto done
)
if not exist "%P%" (
  echo [1/3] File already gone, only the folder is left.
  goto rmdir
)
echo [1/3] Deleting file...
del /f /a "%P%" 2>nul
if exist "%P%" (
  echo       retry with takeown / icacls...
  takeown /f "%P%" >nul 2>&1
  icacls "%P%" /reset >nul 2>&1
  del /f /a "%P%" >nul 2>&1
)
if exist "%P%" (
  echo [FAIL] File still exists - QMGHCore is probably still loaded.
  echo        Are you really in Safe Mode?
  goto done
)
echo [2/3] File deleted.

:rmdir
echo [3/3] Removing folder...
rd /s /q "%D%" 2>nul
if exist "%D%" (
  echo [WARN] Folder still exists: %D%
  echo        It is empty now - it can be removed later in normal mode.
) else (
  echo [OK] File AND folder deleted. Reboot to normal mode now.
  echo      Remember: Win+R - msconfig - Boot - untick "Safe boot".
)

:done
echo.
pause
