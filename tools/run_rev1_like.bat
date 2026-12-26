@echo off
rem Revision 1, like-for-like times (tools\time_like.py): every method in one process, with the cuDNN autotuner on for
rem all of them, each network in the memory layout of its own code and in channels-last. The earlier timing had the
rem autotuner on for BeltFold and for the methods timed in its process, and off for the networks timed on their own.
rem Run it on the idle PC, after everything else has finished: close other programs, keep the screen on and unlocked,
rem and do not use the PC for the 10 minutes it takes.
rem Every output is a new file in experiments\results\rev1; nothing of the earlier steps is changed.
rem Run from the beltfold folder in rtdetr-seg. Console output also in experiments\results\run_rev1_like.log.

setlocal
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set LOG=experiments\results\run_rev1_like.log
set R1=experiments\results\rev1
if not exist %R1% mkdir %R1%
for %%f in (tools\time_like.py tools\time_methods.py tools\_tee.py tools\my_segmenter.py runs\cv2_beltfold_4\ckpt.pt runs\cv2_told_4\ckpt.pt runs\cv2_blind_4\ckpt.pt runs\cv2_native_4\ckpt.pt runs\cv3_beltfold_1\ckpt.pt runs\cv3_told_1\ckpt.pt runs\cv3_blind_1\ckpt.pt runs\cv3_native_1\ckpt.pt tools\data\cv_v2\fold4\classical.json tools\data\cv_v3\fold1\classical.json) do (if not exist %%f (echo %%f is missing: nothing was run & exit /b 1))
echo. >> %LOG%
echo run_rev1_like started %date% %time% >> %LOG%
echo ==== python processes at the start >> %LOG%
tasklist /fi "imagename eq python.exe" >> %LOG% 2>&1
echo ==== power plan >> %LOG%
powercfg /getactivescheme >> %LOG% 2>&1
echo ==== nvidia-smi >> %LOG%
nvidia-smi >> %LOG% 2>&1
call :state start

rem ---- video 2: the 1640 x 1080 px region, the frame and the networks of fold 4
call :run python tools\time_like.py --belt-axis y --sharp-dir tools\data\cv_v2\fold4\test --blur 9.5 4.4 6 --ckpt runs\cv2_beltfold_4\ckpt.pt --method "told=tools\restorers\blind_net.py,WEIGHTS=runs\cv2_told_4\ckpt.pt" "blind=tools\restorers\blind_net.py,WEIGHTS=runs\cv2_blind_4\ckpt.pt" "ablation=tools\restorers\fold_native.py,WEIGHTS=runs\cv2_native_4\ckpt.pt" "nafnet32=tools\restorers\nafnet.py" "nafnet64=tools\restorers\nafnet.py,WIDTH=64,WEIGHTS=..\baselines\NAFNet\NAFNet-GoPro-width64.pth" "deblurganv2=tools\restorers\deblurganv2.py" "wiener=tools\restorers\wiener.py,TABLE=tools\data\cv_v2\fold4\classical.json" "rl=tools\restorers\rl.py,TABLE=tools\data\cv_v2\fold4\classical.json" --segmenter tools\my_segmenter.py --out %R1%\time_like_v2.json
call :state after_video_2

rem ---- video 3: the 650 x 720 px region, the frame and the networks of fold 1
call :run python tools\time_like.py --belt-axis y --sharp-dir tools\data\cv_v3\fold1\test --blur 4.4 2.5 6 --ckpt runs\cv3_beltfold_1\ckpt.pt --method "told=tools\restorers\blind_net.py,WEIGHTS=runs\cv3_told_1\ckpt.pt" "blind=tools\restorers\blind_net.py,WEIGHTS=runs\cv3_blind_1\ckpt.pt" "ablation=tools\restorers\fold_native.py,WEIGHTS=runs\cv3_native_1\ckpt.pt" "nafnet32=tools\restorers\nafnet.py" "nafnet64=tools\restorers\nafnet.py,WIDTH=64,WEIGHTS=..\baselines\NAFNet\NAFNet-GoPro-width64.pth" "deblurganv2=tools\restorers\deblurganv2.py" "wiener=tools\restorers\wiener.py,TABLE=tools\data\cv_v3\fold1\classical.json" "rl=tools\restorers\rl.py,TABLE=tools\data\cv_v3\fold1\classical.json" --segmenter tools\my_segmenter.py --out %R1%\time_like_v3.json
call :state end
echo run_rev1_like finished %date% %time% >> %LOG%
echo.
echo Finished. Results in %R1%\time_like_v2.json and time_like_v3.json, log in %LOG%.
endlocal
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
