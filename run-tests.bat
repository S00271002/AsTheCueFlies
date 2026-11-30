@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "TEST_PYTHON=%~1"
if not defined TEST_PYTHON if defined VIRTUAL_ENV set "TEST_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
if not defined TEST_PYTHON if exist ".venv\Scripts\python.exe" set "TEST_PYTHON=.venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist "AsTheCueFliesSimple\.venv\Scripts\python.exe" set "TEST_PYTHON=AsTheCueFliesSimple\.venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist "FlyVsFlyPool\.venv\Scripts\python.exe" set "TEST_PYTHON=FlyVsFlyPool\.venv\Scripts\python.exe"
if not defined TEST_PYTHON if exist "..\..\ChatGPT\The Fly\.fly-experiment-env\Scripts\python.exe" set "TEST_PYTHON=..\..\ChatGPT\The Fly\.fly-experiment-env\Scripts\python.exe"
if not defined TEST_PYTHON set "TEST_PYTHON=python"

set "RESULT=0"
echo Running training tests...
"%TEST_PYTHON%" -B -m unittest discover -s AsTheCueFliesSimple -v
if errorlevel 1 set "RESULT=1"

echo.
echo Running 8-ball game tests...
"%TEST_PYTHON%" -B -m unittest discover -s FlyVsFlyPool -v
if errorlevel 1 set "RESULT=1"

echo.
if "%RESULT%"=="0" (echo All tests passed.) else (echo Tests failed. See the output above.)
popd
rem Explorer starts a batch file with cmd /c. Keep that window open for the result.
if "%~1"=="" echo(%CMDCMDLINE%| findstr /i /c:" /c " >nul && pause
exit /b %RESULT%
