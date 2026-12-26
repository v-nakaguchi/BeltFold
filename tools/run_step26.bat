@echo off
rem Step 26: both cameras tested by networks trained on the same camera, by five-fold cross-validation over its stops.
rem   Video 3 (20 stops, small eggs): five blocks of four consecutive stops (tools\data\cv_v3\fold1..5).
rem   Video 2 (the other camera position, large eggs; eight stops with eggs): five blocks of one or two consecutive stops
rem   (tools\data\cv_v2\fold1..5). The stop frame of the empty conveyor (16560) always trains. The stop at the start of the
rem   video (15) is tested on its frame but gives no real blur, because the belt carries no egg into it.
rem A SIFT check first makes sure that no training stop shows an egg of a test stop. Each fold trains BeltFold (the recipe of
rem runs\clean_1) and the blind network of the same size (the recipe of runs\blind_small) on the other stops of its camera and
rem tests them on its own stops: PSNR, the outlines against the segmenter's outline of the sharp frame and against the
rem hand-drawn outlines (where drawn), with the per-egg records of the grading test, and the real blur as the belt carries the
rem eggs into those stops. The same two networks trained on the other camera are scored on the same frames: runs\clean_1 and
rem runs\blind_small (trained on video 2) for video 3, and runs\v3all_beltfold and runs\v3all_blind (trained here on all 20
rem stops of video 3) for video 2. At the end every stop of both videos has been tested once by networks that never saw it:
rem tools\cv_stops.py pool pools the folds of each video, and tools\grading_eval.py repeats the grading test with 2 to 6 classes.
rem 22 trainings of about 90 minutes each, plus the scoring: about 37 hours in all; leave the PC otherwise idle. If the run
rem stops, start it again: finished trainings and finished reports are kept, an interrupted training starts over.
rem Run from the beltfold folder in rtdetr-seg:  tools\run_step26.bat      Console output also in experiments\results\run_step26.log.

setlocal
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set LOG=experiments\results\run_step26.log
set ITERS=40000
if not exist experiments\results mkdir experiments\results
echo run_step26 started %date% %time% >> %LOG%
for %%f in (runs\clean_1\ckpt.pt runs\blind_small\ckpt.pt tools\20260822_080132.mp4 tools\video_grade_cima_20min.mp4) do if not exist %%f (echo %%f is missing & exit /b 1)

rem the folds of both videos (made once; delete a folds.json to make them again)
if not exist tools\data\cv_v3\folds.json call :run python tools\cv_stops.py folds --frames tools\data\sharp_v3 --masks tools\data\sharp_v3_masks --folds 5 --out tools\data\cv_v3 --belt-axis y --object-size 51 --check --require-truth
if not exist tools\data\cv_v3\folds.json (echo the folds of video 3 were not written: see %LOG% & exit /b 1)
if not exist tools\data\cv_v2\folds.json call :run python tools\cv_stops.py folds --frames tools\data\sharp_clean tools\data\sharp_test --masks tools\data\sharp_masks_clean tools\data\sharp_masks_test --folds 5 --out tools\data\cv_v2 --belt-axis y --object-size 150 --check --track-exclude 15
if not exist tools\data\cv_v2\folds.json (echo the folds of video 2 were not written: see %LOG% & exit /b 1)

rem ======== video 3; the networks of the other camera are runs\clean_1 and runs\blind_small (trained on video 2)
set NAME=video 3
set D=tools\data\cv_v3
set R=experiments\results\cv3
set P=cv3
set OB=runs\clean_1\ckpt.pt
set OBL=runs\blind_small\ckpt.pt
set BL=2.5 4.4 6
set OS=51
set VID=tools\20260822_080132.mp4
set ROI=330 0 980 720
set OTHER=1
if not exist %R% mkdir %R%
for %%k in (1 2 3 4 5) do call :fold %%k

rem ======== the two networks trained on all 20 stops of video 3: the networks of the other camera for video 2
echo.
echo ======== networks trained on all of video 3 ========
echo ======== networks trained on all of video 3 >> %LOG%
call :train_beltfold tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_beltfold
call :train_blind tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_blind

rem ======== video 2; the networks of the other camera are runs\v3all_beltfold and runs\v3all_blind (trained on video 3)
set NAME=video 2
set D=tools\data\cv_v2
set R=experiments\results\cv2
set P=cv2
set OB=runs\v3all_beltfold\ckpt.pt
set OBL=runs\v3all_blind\ckpt.pt
set BL=4.4 9.5
set OS=150
set VID=tools\video_grade_cima_20min.mp4
set ROI=0 0 1640 1080
set OTHER=
python tools\cv_stops.py done %OB% --iters %ITERS% >nul 2>&1 && python tools\cv_stops.py done %OBL% --iters %ITERS% >nul 2>&1 && set OTHER=1
if not defined OTHER (echo the networks trained on all of video 3 are incomplete: video 2 is scored without them, start the run again to add them & echo networks trained on all of video 3 incomplete >> %LOG%)
if not exist %R% mkdir %R%
for %%k in (1 2 3 4 5) do call :fold %%k

rem ======== pooled over the folds, and the grading test, for each video
call :run python tools\cv_stops.py pool --folds-json tools\data\cv_v3\folds.json --results experiments\results\cv3 --own-label "trained v3" --other-label "trained v2" --out experiments\results\cv3_summary.json
call :run python tools\cv_stops.py pool --folds-json tools\data\cv_v2\folds.json --results experiments\results\cv2 --own-label "trained v2" --other-label "trained v3" --out experiments\results\cv2_summary.json
set R3=experiments\results\cv3
set R2=experiments\results\cv2
set Q=--measure area --quantiles 2 3 4 5 6
set S3=--synthetic "video 3, five folds=%R3%\pooled_beltfold_records.json;network=BeltFold (trained v3);Wiener filter=Wiener filter (told)" "video 3, five folds=%R3%\pooled_blind_records.json;blind_net=Blind net (trained v3);Wiener filter=Wiener filter (told)" "video 3, five folds=%R3%\pooled_beltfold_other_records.json;network=BeltFold (trained v2);Wiener filter=Wiener filter (told)" "video 3, five folds=%R3%\pooled_blind_other_records.json;blind_net=Blind net (trained v2);Wiener filter=Wiener filter (told)"
set S2=--synthetic "video 2, five folds=%R2%\pooled_beltfold_records.json;network=BeltFold (trained v2);Wiener filter=Wiener filter (told)" "video 2, five folds=%R2%\pooled_blind_records.json;blind_net=Blind net (trained v2);Wiener filter=Wiener filter (told)" "video 2, five folds=%R2%\pooled_beltfold_other_records.json;network=BeltFold (trained v3);Wiener filter=Wiener filter (told)" "video 2, five folds=%R2%\pooled_blind_other_records.json;blind_net=Blind net (trained v3);Wiener filter=Wiener filter (told)"
call :run python tools\grading_eval.py %S3% %Q% --out experiments\results\grading_eval_cv3.json --plot experiments\results\grading_eval_cv3.png
call :run python tools\grading_eval.py %S3% --human %Q% --out experiments\results\grading_eval_cv3_human.json --plot experiments\results\grading_eval_cv3_human.png
call :run python tools\grading_eval.py --real "video 3 stops, five folds=%R3%\pooled_track_own_records.json;network=BeltFold (trained v3);blind_net=Blind net (trained v3)" "video 3 stops, five folds=%R3%\pooled_track_other_records.json;network=BeltFold (trained v2);blind_net=Blind net (trained v2)" --max-dist 0.7 --min-blur 2.3 %Q% --out experiments\results\grading_eval_cv3_real_near_rest.json
call :run python tools\grading_eval.py %S2% %Q% --out experiments\results\grading_eval_cv2.json --plot experiments\results\grading_eval_cv2.png
call :run python tools\grading_eval.py %S2% --human %Q% --out experiments\results\grading_eval_cv2_human.json --plot experiments\results\grading_eval_cv2_human.png
call :run python tools\grading_eval.py --real "video 2 stops, five folds=%R2%\pooled_track_own_records.json;network=BeltFold (trained v2);blind_net=Blind net (trained v2)" "video 2 stops, five folds=%R2%\pooled_track_other_records.json;network=BeltFold (trained v3);blind_net=Blind net (trained v3)" --max-dist 0.7 --min-blur 8 %Q% --out experiments\results\grading_eval_cv2_real_near_rest.json

echo run_step26 finished %date% %time% >> %LOG%
echo.
echo done: experiments\results\cv3_summary.json, cv2_summary.json, grading_eval_cv3*.json and grading_eval_cv2*.json (+ .png), the per-fold reports in experiments\results\cv3 and cv2, log %LOG%
endlocal
goto :eof

:fold
rem one fold: train the two networks on the training stops of the fold (skipped when complete), then score all four networks
set K=%1
set F=%D%\fold%K%
set T=%F%\test
set TRUTH=
if exist %T%\*.json set TRUTH=--truth
set EV=--sharp-dir %T% --belt-axis y --blur %BL% --object-size %OS%
set SH=%EV% --segmenter tools\my_segmenter.py %TRUTH%
set TR=--video %VID% --stops-dir %F%\track --belt-axis y --roi %ROI% --segmenter tools\my_segmenter.py --object-size %OS%
echo.
echo ======== %NAME%, fold %K% of 5 (test stops in %T%) ========
echo ======== %NAME%, fold %K% of 5 >> %LOG%
call :train_beltfold %F%\train %F%\train_masks runs\%P%_beltfold_%K%
call :train_blind %F%\train %F%\train_masks runs\%P%_blind_%K%
python tools\cv_stops.py done runs\%P%_beltfold_%K%\ckpt.pt --iters %ITERS% >nul 2>&1 || (echo %NAME%, fold %K%: BeltFold training incomplete, fold not scored & echo %NAME%, fold %K%: BeltFold training incomplete, fold not scored >> %LOG% & goto :eof)
python tools\cv_stops.py done runs\%P%_blind_%K%\ckpt.pt --iters %ITERS% >nul 2>&1 || (echo %NAME%, fold %K%: blind network training incomplete, fold not scored & echo %NAME%, fold %K%: blind network training incomplete, fold not scored >> %LOG% & goto :eof)

rem networks trained on the other stops of this camera: PSNR (synthetic blur on the test stop frames), outlines with the
rem per-egg records, and the real blur as the belt carries the eggs into the track stops (BeltFold and the blind net in one pass)
if not exist %R%\eval_beltfold_f%K%.json call :run python tools\evaluate.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %EV% --out %R%\eval_beltfold_f%K%.json
set BLIND_WEIGHTS=runs\%P%_blind_%K%\ckpt.pt
if not exist %R%\eval_blind_f%K%.json call :run python tools\evaluate.py --restorer tools\restorers\blind_net.py %EV% --out %R%\eval_blind_f%K%.json
if not exist %R%\shape_beltfold_f%K%.json call :run python tools\shape_eval.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %SH% --records %R%\records_beltfold_f%K%.json --out %R%\shape_beltfold_f%K%.json
if not exist %R%\shape_blind_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\blind_net.py %SH% --records %R%\records_blind_f%K%.json --out %R%\shape_blind_f%K%.json
if exist %F%\track\*.png if not exist %R%\track_own_f%K%.json call :run python tools\track_eval.py %TR% --ckpt runs\%P%_beltfold_%K%\ckpt.pt --restorer tools\restorers\blind_net.py --records %R%\track_own_f%K%_records.json --out %R%\track_own_f%K%.json

rem networks trained on the other camera, on the same frames
if defined OTHER call :other
set BLIND_WEIGHTS=
goto :eof

:other
if not exist %R%\eval_beltfold_other_f%K%.json call :run python tools\evaluate.py --ckpt %OB% %EV% --out %R%\eval_beltfold_other_f%K%.json
set BLIND_WEIGHTS=%OBL%
if not exist %R%\eval_blind_other_f%K%.json call :run python tools\evaluate.py --restorer tools\restorers\blind_net.py %EV% --out %R%\eval_blind_other_f%K%.json
if not exist %R%\shape_beltfold_other_f%K%.json call :run python tools\shape_eval.py --ckpt %OB% %SH% --records %R%\records_beltfold_other_f%K%.json --out %R%\shape_beltfold_other_f%K%.json
if not exist %R%\shape_blind_other_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\blind_net.py %SH% --records %R%\records_blind_other_f%K%.json --out %R%\shape_blind_other_f%K%.json
if exist %F%\track\*.png if not exist %R%\track_other_f%K%.json call :run python tools\track_eval.py %TR% --ckpt %OB% --restorer tools\restorers\blind_net.py --records %R%\track_other_f%K%_records.json --out %R%\track_other_f%K%.json
goto :eof

:train_beltfold
rem BeltFold, the recipe of runs\clean_1: frames %1, egg masks %2, output folder %3 (skipped when the checkpoint is complete)
python tools\cv_stops.py done %3\ckpt.pt --iters %ITERS% >> %LOG% 2>&1 || call :run python train.py --preset M --L-star 6 --iters %ITERS% --batch 16 --crop-h 192 --crop-w 192 --workers 4 --ell-min 2.5 --ell-max 11 --belt-axis y --sharp-dir %1 --occ-dir %2 --w-occ 0 --w-egg 2 --out %3 --overwrite
goto :eof

:train_blind
rem the blind network of the same size, the recipe of runs\blind_small: frames %1, egg masks %2, output folder %3
python tools\cv_stops.py done %3\ckpt.pt --iters %ITERS% >> %LOG% 2>&1 || call :run python tools\train_blind.py --arch small --out %3 --sharp-dir %1 --occ-dir %2 --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --crop-w 192 --workers 4 --iters %ITERS% --overwrite
goto :eof

:run
echo.
echo ==== %*
echo. >> %LOG%
echo ==== %* >> %LOG%
%* 2>&1 | python tools\_tee.py %LOG%
goto :eof
