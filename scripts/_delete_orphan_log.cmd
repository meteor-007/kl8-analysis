@echo off
chcp 936 >nul
echo Requesting administrator privileges... click YES on the UAC dialog.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-File','%~dp0_delete_orphan_log.ps1'"
