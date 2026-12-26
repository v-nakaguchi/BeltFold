@echo off
rem Revision 1: the measurements the two reviewers asked for, on the stops and networks of steps 26 and 27. Nothing of
rem those steps is changed or overwritten: every output is a new file in experiments\results\rev1 (the two learning
rem rate checks of phase H go beside the earlier ones in experiments\results\lrsel, under new names), and the new
rem networks of phase I are new folders in runs.
rem   A  time per frame of every method under one protocol, in FP32 and in FP16 (tools\time_methods.py), and of the
rem      network with a pixel fold of 4, 2 and 1 (tools\time_fold.py)
rem   B  the canonical resampling without the network (tools\restorers\resample_only.py): synthetic blur in every fold
rem      of both videos, real blur on video 2
rem   C  BeltFold told a blur length wrong by 10 and 20 percent (tools\restorers\beltfold_told.py, PSNR by evaluate.py
rem      --length-error): synthetic blur in every fold of both videos; real blur on video 2 with the told length
rem      multiplied by 0.7 to 1.2 (track_eval.py --lam-dom)
rem   D  what the live path measures over the whole of each video: belt shift of every frame, every duty reading, a
rem      cold start of the duty rule every 1000 frames, frame intervals (tools\audit_stream.py)
rem   E  the whole loop (shift, BeltFold, segmenter) sustained for 20 s, free-running and at the camera's 30 frames
rem      per second (tools\stream_bench.py)
rem   F  BeltFold's outlines with the segmenter in FP16, the precision of the timed loop (the study measured in FP32)
rem   G  the canonical resampling without the network on the real blur of video 3
rem   H  the fine-tuned networks at a learning rate above the highest of the grid of step 27 (3e-3), on the same split
rem   I  the network of BeltFold trained without the canonical resampling (tools\train_fold_native.py), in every fold
rem      of both videos and on each whole camera for the other one, scored like every other method; and BeltFold, this
rem      network and the told net on blur lengths beyond the trained range (14 and 17 px)
rem Phases A to H take about 6 hours, phase I about 12 (twelve trainings of 40 to 60 minutes and their scoring). Leave the
rem PC otherwise idle and keep it from sleeping. If the run stops, start it again: finished outputs and finished
rem trainings are kept, an interrupted training starts over.
rem Run from the beltfold folder in rtdetr-seg:  tools\run_rev1.bat      Console output also in experiments\results\run_rev1.log.

setlocal
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set LOG=experiments\results\run_rev1.log
set R1=experiments\results\rev1
set ITERS=40000
set LRIT=10000
set LRDIR=experiments\results\lrsel
if not exist %R1% mkdir %R1%
if not exist %LRDIR% mkdir %LRDIR%
echo run_rev1 started %date% %time% >> %LOG%
for %%f in (tools\time_methods.py tools\time_fold.py tools\audit_stream.py tools\stream_bench.py tools\train_fold_native.py tools\restorers\resample_only.py tools\restorers\beltfold_told.py tools\restorers\fold_native.py tools\data\cv_v3\folds.json tools\data\cv_v2\folds.json runs\cv2_beltfold_4\ckpt.pt runs\cv3_beltfold_1\ckpt.pt tools\20260822_080132.mp4 tools\video_grade_cima_20min.mp4) do (if not exist %%f (echo %%f is missing: revision 1 needs the new tools and the results of steps 26 and 27 & exit /b 1))

rem ======== phase A: time per frame under one protocol
echo phase A started %date% %time% >> %LOG%
call :video2
call :phaseA 4 "9.5 4.4 6"
call :video3
call :phaseA 1 "4.4 2.5 6"

rem ======== phase B: the canonical resampling without the network
echo phase B started %date% %time% >> %LOG%
call :video2
for %%k in (1 2 3 4 5) do call :resample %%k
for %%k in (1 2 3 4 5) do call :resample_real %%k
call :video3
for %%k in (1 2 3 4 5) do call :resample %%k

rem ======== phase C: BeltFold told a wrong blur length
echo phase C started %date% %time% >> %LOG%
call :video2
for %%k in (1 2 3 4 5) do call :told %%k
call :video3
for %%k in (1 2 3 4 5) do call :told %%k
call :video2
for %%k in (1 2 3 4 5) do call :told_real %%k

rem ======== phase D: what the live path measures over each whole video
echo phase D started %date% %time% >> %LOG%
call :video2
if not exist %R1%\audit_v2.json call :run python tools\audit_stream.py --video %VID% --roi %ROI% --belt-axis y --out %R1%\audit_v2.json
call :video3
if not exist %R1%\audit_v3.json call :run python tools\audit_stream.py --video %VID% --roi %ROI% --belt-axis y --out %R1%\audit_v3.json

rem ======== phase E: the whole loop sustained
echo phase E started %date% %time% >> %LOG%
call :video2
if not exist %R1%\stream_v2.json call :run python tools\stream_bench.py --video %VID% --roi %ROI% --belt-axis y --start 33500 --frames 240 --duty 0.48 --ckpt runs\cv2_beltfold_4\ckpt.pt --segmenter tools\my_segmenter.py --seconds 20 --out %R1%\stream_v2.json
call :video3
if not exist %R1%\stream_v3.json call :run python tools\stream_bench.py --video %VID% --roi %ROI% --belt-axis y --start 24300 --frames 240 --duty 0.47 --ckpt runs\cv3_beltfold_3\ckpt.pt --segmenter tools\my_segmenter.py --seconds 20 --out %R1%\stream_v3.json

rem ======== phase F: BeltFold's outlines with the segmenter in FP16
echo phase F started %date% %time% >> %LOG%
call :video2
for %%k in (1 2 3 4 5) do call :segfp16 %%k
call :video3
for %%k in (1 2 3 4 5) do call :segfp16 %%k

rem ======== phase G: the resampling without the network on the real blur of video 3
echo phase G started %date% %time% >> %LOG%
call :video3
for %%k in (1 2 3 4 5) do call :resample_real %%k

rem ======== phase H: the fine-tuned networks at a learning rate above the grid
echo phase H started %date% %time% >> %LOG%
call :lrsel nafnet32 3e-3
call :lrsel deblurganv2 3e-3

rem ======== phase I: the network of BeltFold without the canonical resampling
echo phase I started %date% %time% >> %LOG%
call :video2
for %%k in (1 2 3 4 5) do call :native %%k
call :video3
for %%k in (1 2 3 4 5) do call :native %%k
call :train_native tools\data\sharp_clean tools\data\sharp_masks_clean runs\v2clean_native
call :train_native tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_native
call :video3
for %%k in (1 2 3 4 5) do call :native_other %%k runs\v2clean_native
call :video2
for %%k in (1 2 3 4 5) do call :native_other %%k runs\v3all_native
set FOLD_NATIVE_WEIGHTS=runs\cv2_native_4\ckpt.pt
if exist %FOLD_NATIVE_WEIGHTS% if not exist %R1%\time_v2_native.json call :run python tools\time_methods.py --belt-axis y --sharp-dir tools\data\cv_v2\fold4\test --blur 9.5 4.4 6 --restorer tools\restorers\fold_native.py --out %R1%\time_v2_native.json
set FOLD_NATIVE_WEIGHTS=runs\cv3_native_1\ckpt.pt
if exist %FOLD_NATIVE_WEIGHTS% if not exist %R1%\time_v3_native.json call :run python tools\time_methods.py --belt-axis y --sharp-dir tools\data\cv_v3\fold1\test --blur 4.4 2.5 6 --restorer tools\restorers\fold_native.py --out %R1%\time_v3_native.json
set FOLD_NATIVE_WEIGHTS=

echo run_rev1 finished %date% %time% >> %LOG%
echo.
echo done: the outputs are in %R1%, the log is %LOG%
endlocal
goto :eof

rem ---------------------------------------------------------------------------------------------------- the two videos
:video3
set NAME=video 3
set V=3
set D=tools\data\cv_v3
set P=cv3
set BL=2.5 4.4 6
set OS=51
set VID=tools\20260822_080132.mp4
set ROI=330 0 980 720
set FW=650
set FH=720
goto :eof

:video2
set NAME=video 2
set V=2
set D=tools\data\cv_v2
set P=cv2
set BL=4.4 9.5
set OS=150
set VID=tools\video_grade_cima_20min.mp4
set ROI=0 0 1640 1080
set FW=1640
set FH=1080
goto :eof

:setfold
set K=%1
set F=%D%\fold%K%
set T=%F%\test
set TRUTH=
if exist %T%\*.json set TRUTH=--truth
set EV=--sharp-dir %T% --belt-axis y --blur %BL% --object-size %OS%
set SH=%EV% --segmenter tools\my_segmenter.py %TRUTH%
set TR=--video %VID% --stops-dir %F%\track --belt-axis y --roi %ROI% --segmenter tools\my_segmenter.py --object-size %OS%
echo.
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase A
:phaseA
rem fold %1 gives the frame and the networks; %2 the blur lengths: the frame is degraded with the first
set TM=python tools\time_methods.py --belt-axis y --sharp-dir %D%\fold%1\test --blur %~2
echo ======== %NAME%: time per frame
echo ======== %NAME%: phase A >> %LOG%
if not exist %R1%\time_v%V%_main.json call :run %TM% --ckpt runs\%P%_beltfold_%1\ckpt.pt --restorer tools\restorers\resample_only.py tools\restorers\beltfold_told.py tools\restorers\nafnet.py tools\restorers\deblurganv2.py tools\restorers\estrnn.py tools\restorers\fftformer.py --restorer-set "CKPT=runs\%P%_beltfold_%1\ckpt.pt" --segmenter tools\my_segmenter.py --out %R1%\time_v%V%_main.json
if not exist %R1%\time_v%V%_classical.json call :run %TM% --restorer tools\restorers\wiener.py tools\restorers\rl.py --restorer-set "TABLE=%D%\fold%1\classical.json" --out %R1%\time_v%V%_classical.json
set BLIND_WEIGHTS=runs\%P%_told_%1\ckpt.pt
if not exist %R1%\time_v%V%_told.json call :run %TM% --restorer tools\restorers\blind_net.py --tag told --out %R1%\time_v%V%_told.json
set BLIND_WEIGHTS=runs\%P%_blind_%1\ckpt.pt
if not exist %R1%\time_v%V%_blind.json call :run %TM% --restorer tools\restorers\blind_net.py --tag blind --out %R1%\time_v%V%_blind.json
set BLIND_WEIGHTS=
set NAFNET_WIDTH=64
set NAFNET_WEIGHTS=..\baselines\NAFNet\NAFNet-GoPro-width64.pth
if not exist %R1%\time_v%V%_nafnet64.json call :run %TM% --restorer tools\restorers\nafnet.py --tag width64 --out %R1%\time_v%V%_nafnet64.json
set NAFNET_WIDTH=
set NAFNET_WEIGHTS=
if not exist %R1%\time_fold_v%V%.json call :run python tools\time_fold.py --height %FH% --width %FW% --belt-axis y --blur %~2 --out %R1%\time_fold_v%V%.json
goto :eof

rem ---------------------------------------------------------------------------------------------------- phases B and G
:resample
call :setfold %1
echo ======== %NAME%, fold %K%: the resampling without the network, synthetic blur
if not exist %R1%\shape_resample_v%V%_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\resample_only.py %SH% --wiener none --records %R1%\records_resample_v%V%_f%K%.json --out %R1%\shape_resample_v%V%_f%K%.json
goto :eof

:resample_real
call :setfold %1
echo ======== %NAME%, fold %K%: the resampling without the network, real blur
if exist %F%\track\*.png if not exist %R1%\track_resample_v%V%_f%K%.json call :run python tools\track_eval.py %TR% --restorer tools\restorers\resample_only.py --records %R1%\track_resample_v%V%_f%K%_records.json --out %R1%\track_resample_v%V%_f%K%.json
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase C
:told
call :setfold %1
echo ======== %NAME%, fold %K%: BeltFold told a wrong blur length, synthetic blur
if not exist %R1%\eval_lenerr_v%V%_f%K%.json call :run python tools\evaluate.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %EV% --length-error -20 -10 0 10 20 --out %R1%\eval_lenerr_v%V%_f%K%.json
for %%f in (1.0 0.8 0.9 1.1 1.2) do call :told_one %%f
goto :eof

:told_one
rem the told length multiplied by %1 (1.0 repeats the scores of step 26 through the new file, as a check of it)
if not exist %R1%\shape_told%1_v%V%_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\beltfold_told.py --restorer-set "CKPT=runs\%P%_beltfold_%K%\ckpt.pt" --restorer-set "FACTOR=%1" %SH% --wiener none --records %R1%\records_told%1_v%V%_f%K%.json --out %R1%\shape_told%1_v%V%_f%K%.json
goto :eof

:told_real
call :setfold %1
echo ======== %NAME%, fold %K%: BeltFold told a wrong blur length, real blur
if exist %F%\track\*.png for %%f in (0.7 0.8 0.9 1.1 1.2) do call :told_real_one %%f
goto :eof

:told_real_one
if not exist %R1%\track_lam%1_v%V%_f%K%.json call :run python tools\track_eval.py %TR% --ckpt runs\%P%_beltfold_%K%\ckpt.pt --lam-dom %1 --kernel-dist 0 --records %R1%\track_lam%1_v%V%_f%K%_records.json --out %R1%\track_lam%1_v%V%_f%K%.json
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase F
:segfp16
call :setfold %1
echo ======== %NAME%, fold %K%: BeltFold's outlines with the segmenter in FP16
set EGG_SEG_HALF=1
if not exist %R1%\shape_beltfold_segfp16_v%V%_f%K%.json call :run python tools\shape_eval.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %SH% --wiener none --records %R1%\records_beltfold_segfp16_v%V%_f%K%.json --out %R1%\shape_beltfold_segfp16_v%V%_f%K%.json
set EGG_SEG_HALF=
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase H
:lrsel
rem a short fine-tuning of %1 at the learning rate %2, scored on the eggs of the validation stops (as step 27)
echo.
echo ======== %1 fine-tuned at a learning rate of %2 (the seven early stops of video 2, scored on its two last stops)
python tools\cv_stops.py done runs\lrsel_%1_%2\ckpt.pt --iters %LRIT% >> %LOG% 2>&1
if errorlevel 1 call :run python tools\finetune.py --model %1 --lr %2 --out runs\lrsel_%1_%2 --overwrite --sharp-dir tools\data\sharp_clean --occ-dir tools\data\sharp_masks_clean --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters %LRIT%
python tools\cv_stops.py done runs\lrsel_%1_%2\ckpt.pt --iters %LRIT% >nul 2>&1
if errorlevel 1 (echo %1 at %2: the fine-tuning is not complete, not scored & echo %1 at %2: fine-tuning not complete >> %LOG% & goto :eof)
set NAFNET_WEIGHTS=
set DEBLURGANV2_WEIGHTS=
if "%1"=="nafnet32" (set WRAP=tools\restorers\nafnet.py& set NAFNET_WEIGHTS=runs\lrsel_%1_%2\ckpt.pt)
if "%1"=="deblurganv2" (set WRAP=tools\restorers\deblurganv2.py& set DEBLURGANV2_WEIGHTS=runs\lrsel_%1_%2\ckpt.pt)
if not exist %LRDIR%\eval_%1_%2.json call :run python tools\evaluate.py --restorer %WRAP% --sharp-dir tools\data\sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --out %LRDIR%\eval_%1_%2.json
set NAFNET_WEIGHTS=
set DEBLURGANV2_WEIGHTS=
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase I
:train_native
rem the network of BeltFold on native frames, told the blur length: frames %1, egg masks %2, output folder %3
python tools\cv_stops.py done %3\ckpt.pt --iters %ITERS% >> %LOG% 2>&1
if errorlevel 1 call :run python tools\train_fold_native.py --out %3 --sharp-dir %1 --occ-dir %2 --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters %ITERS% --overwrite
goto :eof

:native
call :setfold %1
echo ======== %NAME%, fold %K%: the network of BeltFold without the canonical resampling
echo ======== %NAME%, fold %K%: phase I >> %LOG%
call :train_native %F%\train %F%\train_masks runs\%P%_native_%K%
python tools\cv_stops.py done runs\%P%_native_%K%\ckpt.pt --iters %ITERS% >nul 2>&1
if errorlevel 1 (echo %NAME%, fold %K%: runs\%P%_native_%K% is not complete, not scored & echo %NAME%, fold %K%: runs\%P%_native_%K% is not complete, not scored >> %LOG% & goto :eof)
set FOLD_NATIVE_WEIGHTS=runs\%P%_native_%K%\ckpt.pt
call :score_native native
rem blur lengths beyond the trained range (2.5 to 11 px): BeltFold, this network and the told net of the fold
set EVO=--sharp-dir %T% --belt-axis y --blur 14 17 --object-size %OS%
set SHO=%EVO% --segmenter tools\my_segmenter.py --wiener none
if not exist %R1%\eval_out_native_v%V%_f%K%.json call :run python tools\evaluate.py --restorer tools\restorers\fold_native.py %EVO% --out %R1%\eval_out_native_v%V%_f%K%.json
if not exist %R1%\shape_out_native_v%V%_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\fold_native.py %SHO% --records %R1%\records_out_native_v%V%_f%K%.json --out %R1%\shape_out_native_v%V%_f%K%.json
set FOLD_NATIVE_WEIGHTS=
if not exist %R1%\eval_out_beltfold_v%V%_f%K%.json call :run python tools\evaluate.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %EVO% --out %R1%\eval_out_beltfold_v%V%_f%K%.json
if not exist %R1%\shape_out_beltfold_v%V%_f%K%.json call :run python tools\shape_eval.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %SHO% --records %R1%\records_out_beltfold_v%V%_f%K%.json --out %R1%\shape_out_beltfold_v%V%_f%K%.json
set BLIND_WEIGHTS=runs\%P%_told_%K%\ckpt.pt
if not exist %R1%\eval_out_told_v%V%_f%K%.json call :run python tools\evaluate.py --restorer tools\restorers\blind_net.py %EVO% --out %R1%\eval_out_told_v%V%_f%K%.json
if not exist %R1%\shape_out_told_v%V%_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\blind_net.py %SHO% --records %R1%\records_out_told_v%V%_f%K%.json --out %R1%\shape_out_told_v%V%_f%K%.json
set BLIND_WEIGHTS=
goto :eof

:native_other
rem the network trained on the other camera (checkpoint folder %2), scored on fold %1 of this video
call :setfold %1
python tools\cv_stops.py done %2\ckpt.pt --iters %ITERS% >nul 2>&1
if errorlevel 1 (echo %NAME%, fold %K%: %2 is not complete, not scored & echo %NAME%, fold %K%: %2 is not complete, not scored >> %LOG% & goto :eof)
echo ======== %NAME%, fold %K%: the same network trained on the other camera
set FOLD_NATIVE_WEIGHTS=%2\ckpt.pt
call :score_native native_other
set FOLD_NATIVE_WEIGHTS=
goto :eof

:score_native
rem PSNR, outlines with the per-egg records, and real blur, under the key %1 (the checkpoint is in FOLD_NATIVE_WEIGHTS)
if not exist %R1%\eval_%1_v%V%_f%K%.json call :run python tools\evaluate.py --restorer tools\restorers\fold_native.py %EV% --out %R1%\eval_%1_v%V%_f%K%.json
if not exist %R1%\shape_%1_v%V%_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\fold_native.py %SH% --wiener none --records %R1%\records_%1_v%V%_f%K%.json --out %R1%\shape_%1_v%V%_f%K%.json
if exist %F%\track\*.png if not exist %R1%\track_%1_v%V%_f%K%.json call :run python tools\track_eval.py %TR% --restorer tools\restorers\fold_native.py --kernel-dist 0 --records %R1%\track_%1_v%V%_f%K%_records.json --out %R1%\track_%1_v%V%_f%K%.json
goto :eof

rem ---------------------------------------------------------------------------------------------------- helper
:run
echo.
echo ==== %*
echo. >> %LOG%
echo ==== %* >> %LOG%
%* 2>&1 | python tools\_tee.py %LOG%
goto :eof
