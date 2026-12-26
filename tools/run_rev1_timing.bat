@echo off
rem Revision 1, timing on an idle PC: the sustained loop (tools\stream_bench.py) and the isolated times of its stages
rem (tools\time_methods.py) in one session, with the state of the GPU written down before and after each part.
rem Run it only when tools\run_rev1.bat has finished. Close other programs, keep the screen on and unlocked, and do
rem not use the PC for the 25 minutes it takes: any other load on the CPU or the GPU ends up in the times.
rem An optional word after the name is added to the names of the outputs, so that a second run under another setting
rem of the PC does not overwrite the first:    tools\run_rev1_timing.bat normal     tools\run_rev1_timing.bat maxperf
rem Every output is a new file in experiments\results\rev1; nothing of the earlier steps is changed.
rem Run from the beltfold folder in rtdetr-seg. Console output also in experiments\results\run_rev1_timing.log.

setlocal
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set TAG=%1
if "%TAG%"=="" set TAG=normal
set LOG=experiments\results\run_rev1_timing.log
set R1=experiments\results\rev1
if not exist %R1% mkdir %R1%
echo. >> %LOG%
echo run_rev1_timing %TAG% started %date% %time% >> %LOG%
echo ==== python processes at the start >> %LOG%
tasklist /fi "imagename eq python.exe" >> %LOG% 2>&1
echo ==== power plan >> %LOG%
powercfg /getactivescheme >> %LOG% 2>&1
echo ==== nvidia-smi >> %LOG%
nvidia-smi >> %LOG% 2>&1
call :state start

rem ---- 1: the sustained loop first, on the cool machine
call :stream %TAG%_a
call :state after_first_loop

rem ---- 2: the isolated times of the stages in the same session
call :run python tools\time_methods.py --belt-axis y --sharp-dir tools\data\cv_v2\fold4\test --blur 9.5 4.4 6 --ckpt runs\cv2_beltfold_4\ckpt.pt --restorer tools\restorers\nafnet.py tools\restorers\deblurganv2.py --segmenter tools\my_segmenter.py --out %R1%\time_v2_main_%TAG%.json
call :run python tools\time_methods.py --belt-axis y --sharp-dir tools\data\cv_v3\fold1\test --blur 4.4 2.5 6 --ckpt runs\cv3_beltfold_1\ckpt.pt --restorer tools\restorers\nafnet.py tools\restorers\deblurganv2.py --segmenter tools\my_segmenter.py --out %R1%\time_v3_main_%TAG%.json
call :state after_isolated_times

rem ---- 3: the sustained loop again, now after ten minutes of load
call :stream %TAG%_b
call :state end
echo run_rev1_timing %TAG% finished %date% %time% >> %LOG%
echo.
echo Finished. Results in %R1% (stream_v2_%TAG%_a.json and the like), log in %LOG%.
endlocal
goto :eof

:stream
call :run python tools\stream_bench.py --video tools\video_grade_cima_20min.mp4 --roi 0 0 1640 1080 --belt-axis y --start 33500 --frames 240 --duty 0.48 --ckpt runs\cv2_beltfold_4\ckpt.pt --segmenter tools\my_segmenter.py --seconds 20 --out %R1%\stream_v2_%1.json
call :run python tools\stream_bench.py --video tools\20260822_080132.mp4 --roi 330 0 980 720 --belt-axis y --start 24300 --frames 240 --duty 0.47 --ckpt runs\cv3_beltfold_3\ckpt.pt --segmenter tools\my_segmenter.py --seconds 20 --out %R1%\stream_v3_%1.json
goto :eof

:state
echo. >> %LOG%
echo ==== GPU state %1 %date% %time% >> %LOG%
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,power.draw,memory.used --format=csv >> %LOG% 2>&1
nvidia-smi --query-gpu=clocks.current.graphics,clocks.current.memory --format=csv >> %LOG% 2>&1
goto :eof

:run
echo.
echo ==== %*
echo. >> %LOG%
echo ==== %* >> %LOG%
%* 2>&1 | python tools\_tee.py %LOG%
goto :eof
