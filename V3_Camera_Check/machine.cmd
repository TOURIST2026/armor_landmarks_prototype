@echo off
powershell.exe -NoProfile -Command "Get-CimInstance Win32_OperatingSystem | Select-Object Caption,OSArchitecture; Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors"
where cmake
echo OpenVINO_DIR=%OpenVINO_DIR%
pause
