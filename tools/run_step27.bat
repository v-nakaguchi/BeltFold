@echo off
rem Step 27: every method of the comparison under the protocol of step 26 (five folds of whole stops per video, every
rem stop tested once), so that no method has an advantage of data, settings or test frames over another:
rem   * the same test stops and the identical degraded inputs for every method (the fold's test folder, the same seed);
rem   * every learned method trained on the fold's training stops: BeltFold and the blind net (step 26), the told net of
rem     the same size (the length as an input plane, no canonical resampling), NAFNet-32 and DeblurGAN-v2 fine-tuned from
rem     their published weights (tools\finetune.py: same samples, loss, schedule and iterations as the others);
rem   * the one hyper-parameter a fine-tuning needs (its learning rate, of 3e-5 1e-4 3e-4 1e-3) chosen on the split on
rem     which BeltFold's own recipe was chosen: the seven early stops of video 2 to train, its two last stops to validate;
rem   * the classical references told the blur length (Wiener filter, Richardson-Lucy) with their settings chosen on the
rem     fold's training stops (tools\fit_classical.py), not on the test frames;
rem   * the published networks too slow to train here (FFTformer, NAFNet-64, ESTRNN), and NAFNet-32 and DeblurGAN-v2 as
rem     published, scored with their published weights on the same inputs and labelled as such;
rem   * every method on real blur (tools\track_eval.py), and the networks trained on the other camera for each video;
rem   * hand-drawn outlines added since step 26 (video 2: labelme JSON beside the frames in tools\data\sharp_clean) copied
rem     into the folds, and the reports scored without them scored again.
rem Then tools\cv_stops.py pool and report (fold ranges, stop-clustered errors, differences against BeltFold, real over
rem synthetic correction) and tools\grading_eval.py (2 to 6 classes) for both videos.
rem Phases in order of importance: 1 the untrained methods (about 9 h), 2 the learning rate (about 3 h), 3 the told net
rem and the two fine-tuned networks in every fold (40 to 50 h), 4 the same three trained on the other camera (about 11 h),
rem 5 pooling, report and grading (minutes; also run after phases 1 and 3, so that results can be looked at early). About
rem 3 days in all; leave the PC otherwise idle and keep it from sleeping. If the run stops, start it again: finished
rem trainings and finished reports are kept, an interrupted training starts over.
rem Run from the beltfold folder in rtdetr-seg:  tools\run_step27.bat      Console output also in experiments\results\run_step27.log.

setlocal
set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
set LOG=experiments\results\run_step27.log
set ITERS=40000
set LRIT=10000
set LRDIR=experiments\results\lrsel
if not exist %LRDIR% mkdir %LRDIR%
echo run_step27 started %date% %time% >> %LOG%
for %%f in (tools\data\cv_v3\folds.json tools\data\cv_v2\folds.json runs\clean_1\ckpt.pt runs\blind_small\ckpt.pt runs\told_small\ckpt.pt runs\v3all_beltfold\ckpt.pt runs\v3all_blind\ckpt.pt tools\20260822_080132.mp4 tools\video_grade_cima_20min.mp4 ..\baselines\NAFNet\NAFNet-GoPro-width32.pth ..\baselines\NAFNet\NAFNet-GoPro-width64.pth ..\baselines\DeblurGANv2\fpn_mobilenet.h5) do (if not exist %%f (echo %%f is missing: step 27 needs the results of step 26 and the published weights & exit /b 1))

rem ======== phase 0: hand-drawn outlines added since step 26
call :run python tools\cv_stops.py sync-truth --folds-json tools\data\cv_v2\folds.json --results experiments\results\cv2
call :run python tools\cv_stops.py sync-truth --folds-json tools\data\cv_v3\folds.json --results experiments\results\cv3

rem ======== phase 1: the methods that are not trained on the stops
echo phase 1 started %date% %time% >> %LOG%
call :video3
for %%k in (1 2 3 4 5) do call :phase1 %%k
call :phase1all
call :video2
for %%k in (1 2 3 4 5) do call :phase1 %%k
call :phase1all
rem an interim pooling: the untrained methods can be looked at while the trainings run (pooled again at the end)
call :video3
call :phase5
call :video2
call :phase5

rem ======== phase 2: the learning rate of the two fine-tuned networks
echo phase 2 started %date% %time% >> %LOG%
call :phase2
if not defined LRN (echo no learning rate was chosen for NAFNet-32: see %LOG% & exit /b 1)
if not defined LRG (echo no learning rate was chosen for DeblurGAN-v2: see %LOG% & exit /b 1)
echo learning rates: NAFNet-32 %LRN%, DeblurGAN-v2 %LRG% >> %LOG%

rem ======== phase 3: the told net and the fine-tuned networks, trained and scored in every fold
echo phase 3 started %date% %time% >> %LOG%
call :video3
for %%k in (1 2 3 4 5) do call :phase3 %%k
call :video2
for %%k in (1 2 3 4 5) do call :phase3 %%k
rem an interim pooling: every method on its own camera, before the networks of the other camera are trained
call :video3
call :phase5
call :video2
call :phase5

rem ======== phase 4: the same three trained on the other camera, scored in every fold of each video
echo phase 4 started %date% %time% >> %LOG%
call :train_ft nafnet32 %LRN% tools\data\sharp_clean tools\data\sharp_masks_clean runs\v2clean_nafnet
call :train_ft deblurganv2 %LRG% tools\data\sharp_clean tools\data\sharp_masks_clean runs\v2clean_dgan
call :train_told tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_told
call :train_ft nafnet32 %LRN% tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_nafnet
call :train_ft deblurganv2 %LRG% tools\data\sharp_v3 tools\data\sharp_v3_masks runs\v3all_dgan
call :video3
for %%k in (1 2 3 4 5) do call :phase4 %%k
call :video2
for %%k in (1 2 3 4 5) do call :phase4 %%k

rem ======== phase 5: pooled over the folds, the report and the grading test, for each video
echo phase 5 started %date% %time% >> %LOG%
call :video3
call :phase5
call :video2
call :phase5

echo run_step27 finished %date% %time% >> %LOG%
echo.
echo done: experiments\results\cv3_summary_all.json, cv2_summary_all.json, cv3_report.json, cv2_report.json, grading_eval_cv3_all*.json, grading_eval_cv2_all*.json, the per-fold reports in experiments\results\cv3 and cv2, log %LOG%
endlocal
goto :eof

rem ---------------------------------------------------------------------------------------------------- the two videos
:video3
set NAME=video 3
set V=3
set D=tools\data\cv_v3
set R=experiments\results\cv3
set P=cv3
set BL=2.5 4.4 6
set OS=51
set VID=tools\20260822_080132.mp4
set ROI=330 0 980 720
set TALL=--stops-dir tools\data\sharp_v3
set BF_O=runs\clean_1\ckpt.pt
set BL_O=runs\blind_small\ckpt.pt
set TOLD_O=runs\told_small\ckpt.pt
set NAF_O=runs\v2clean_nafnet\ckpt.pt
set DGAN_O=runs\v2clean_dgan\ckpt.pt
set RB=2.5
set BAND=2 4
set NEAR=2.3
goto :eof

:video2
set NAME=video 2
set V=2
set D=tools\data\cv_v2
set R=experiments\results\cv2
set P=cv2
set BL=4.4 9.5
set OS=150
set VID=tools\video_grade_cima_20min.mp4
set ROI=0 0 1640 1080
set TALL=--stops 5115 11565 12930 22635 26190 34110 41490
set BF_O=runs\v3all_beltfold\ckpt.pt
set BL_O=runs\v3all_blind\ckpt.pt
set TOLD_O=runs\v3all_told\ckpt.pt
set NAF_O=runs\v3all_nafnet\ckpt.pt
set DGAN_O=runs\v3all_dgan\ckpt.pt
set RB=9.5
set BAND=8 11
set NEAR=8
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
set SETS=
echo.
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase 1
:phase1
call :setfold %1
echo ======== %NAME%, fold %K%: the methods that are not trained on the stops
echo ======== %NAME%, fold %K%: phase 1 >> %LOG%
call :refresh26
if not exist %F%\classical.json call :run python tools\fit_classical.py --sharp-dir %F%\train --belt-axis y --blur %BL% --object-size %OS% --out %F%\classical.json
if not exist %F%\classical.json (echo %NAME%, fold %K%: the classical settings were not fitted & echo %NAME%, fold %K%: classical settings not fitted >> %LOG% & goto :eof)
set SETS=--restorer-set "TABLE=%F%\classical.json"
call :score wiener_fit tools\restorers\wiener.py
call :track wiener_fit tools\restorers\wiener.py
call :score rl_fit tools\restorers\rl.py
call :track rl_fit tools\restorers\rl.py
set SETS=
call :score nafnet_pub tools\restorers\nafnet.py
set NAFNET_WIDTH=64
set NAFNET_WEIGHTS=..\baselines\NAFNet\NAFNet-GoPro-width64.pth
call :score nafnet64_pub tools\restorers\nafnet.py
set NAFNET_WIDTH=
set NAFNET_WEIGHTS=
call :score dgan_pub tools\restorers\deblurganv2.py
call :score fftformer_pub tools\restorers\fftformer.py
call :score estrnn_pub tools\restorers\estrnn.py
goto :eof

:refresh26
rem step 26's networks scored again on a fold whose reports were moved aside because it gained hand-drawn outlines
if not exist %R%\shape_beltfold_f%K%.json call :run python tools\shape_eval.py --ckpt runs\%P%_beltfold_%K%\ckpt.pt %SH% --records %R%\records_beltfold_f%K%.json --out %R%\shape_beltfold_f%K%.json
if not exist %R%\shape_beltfold_other_f%K%.json call :run python tools\shape_eval.py --ckpt %BF_O% %SH% --records %R%\records_beltfold_other_f%K%.json --out %R%\shape_beltfold_other_f%K%.json
set BLIND_WEIGHTS=runs\%P%_blind_%K%\ckpt.pt
if not exist %R%\shape_blind_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\blind_net.py %SH% --records %R%\records_blind_f%K%.json --out %R%\shape_blind_f%K%.json
set BLIND_WEIGHTS=%BL_O%
if not exist %R%\shape_blind_other_f%K%.json call :run python tools\shape_eval.py --restorer tools\restorers\blind_net.py %SH% --records %R%\records_blind_other_f%K%.json --out %R%\shape_blind_other_f%K%.json
set BLIND_WEIGHTS=
goto :eof

:phase1all
rem real blur of the published networks: one run over every track stop of the video (the same weights in every fold)
set TRA=--video %VID% %TALL% --belt-axis y --roi %ROI% --segmenter tools\my_segmenter.py --object-size %OS%
echo ======== %NAME%: real blur of the published networks >> %LOG%
call :trackall nafnet_pub tools\restorers\nafnet.py
set NAFNET_WIDTH=64
set NAFNET_WEIGHTS=..\baselines\NAFNet\NAFNet-GoPro-width64.pth
call :trackall nafnet64_pub tools\restorers\nafnet.py
set NAFNET_WIDTH=
set NAFNET_WEIGHTS=
call :trackall dgan_pub tools\restorers\deblurganv2.py
call :trackall fftformer_pub tools\restorers\fftformer.py
call :trackall estrnn_pub tools\restorers\estrnn.py
goto :eof

:trackall
if not exist %R%\track_%1_all.json call :run python tools\track_eval.py %TRA% --restorer %2 --records %R%\track_%1_all_records.json --out %R%\track_%1_all.json
goto :eof

rem ---------------------------------------------------------------------------------------------------- scoring
:score
rem synthetic blur on the fold's test stops: PSNR, then the outlines with the per-egg records (key %1, restorer file %2)
if not exist %R%\eval_%1_f%K%.json call :run python tools\evaluate.py --restorer %2 %SETS% %EV% --out %R%\eval_%1_f%K%.json
if not exist %R%\shape_%1_f%K%.json call :run python tools\shape_eval.py --restorer %2 %SETS% %SH% --records %R%\records_%1_f%K%.json --out %R%\shape_%1_f%K%.json
goto :eof

:track
rem real blur as the belt carries the eggs into the fold's track stops (key %1, restorer file %2)
if exist %F%\track\*.png if not exist %R%\track_%1_f%K%.json call :run python tools\track_eval.py %TR% --restorer %2 %SETS% --records %R%\track_%1_f%K%_records.json --out %R%\track_%1_f%K%.json
goto :eof

:scorenet
rem a network trained in this step, scored on the fold (key %1, checkpoint %2, kind %3: told, nafnet32 or deblurganv2)
python tools\cv_stops.py done %2 --iters %ITERS% >nul 2>&1
if errorlevel 1 (echo %NAME%, fold %K%: %2 is not complete, %1 not scored & echo %NAME%, fold %K%: %2 is not complete, %1 not scored >> %LOG% & goto :eof)
call :wrapper %3 %2
call :score %1 %WRAP%
call :track %1 %WRAP%
call :wrapper none
goto :eof

:wrapper
rem the scorer's restorer file and weights for a network of kind %1 with checkpoint %2 ("none" clears the weights)
set BLIND_WEIGHTS=
set NAFNET_WEIGHTS=
set DEBLURGANV2_WEIGHTS=
if "%1"=="told" (set WRAP=tools\restorers\blind_net.py& set BLIND_WEIGHTS=%2)
if "%1"=="nafnet32" (set WRAP=tools\restorers\nafnet.py& set NAFNET_WEIGHTS=%2)
if "%1"=="deblurganv2" (set WRAP=tools\restorers\deblurganv2.py& set DEBLURGANV2_WEIGHTS=%2)
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase 2
:phase2
echo.
echo ======== the learning rate of the fine-tuned networks (trained on the seven early stops of video 2, scored on its two last stops)
for %%l in (3e-5 1e-4 3e-4 1e-3) do call :lrsel nafnet32 %%l
for %%l in (3e-5 1e-4 3e-4 1e-3) do call :lrsel deblurganv2 %%l
for %%m in (nafnet32 deblurganv2) do (if not exist %LRDIR%\lr_%%m.txt call :run python tools\cv_stops.py pick-lr --candidates "3e-5=%LRDIR%\eval_%%m_3e-5.json" "1e-4=%LRDIR%\eval_%%m_1e-4.json" "3e-4=%LRDIR%\eval_%%m_3e-4.json" "1e-3=%LRDIR%\eval_%%m_1e-3.json" --out-txt %LRDIR%\lr_%%m.txt --out-json %LRDIR%\lr_%%m.json)
set LRN=
set LRG=
if exist %LRDIR%\lr_nafnet32.txt set /p LRN=<%LRDIR%\lr_nafnet32.txt
if exist %LRDIR%\lr_deblurganv2.txt set /p LRG=<%LRDIR%\lr_deblurganv2.txt
goto :eof

:lrsel
rem a short fine-tuning of %1 at the learning rate %2, scored on the eggs of the validation stops
python tools\cv_stops.py done runs\lrsel_%1_%2\ckpt.pt --iters %LRIT% >> %LOG% 2>&1
if errorlevel 1 call :run python tools\finetune.py --model %1 --lr %2 --out runs\lrsel_%1_%2 --overwrite --sharp-dir tools\data\sharp_clean --occ-dir tools\data\sharp_masks_clean --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters %LRIT%
python tools\cv_stops.py done runs\lrsel_%1_%2\ckpt.pt --iters %LRIT% >nul 2>&1
if errorlevel 1 goto :eof
call :wrapper %1 runs\lrsel_%1_%2\ckpt.pt
if not exist %LRDIR%\eval_%1_%2.json call :run python tools\evaluate.py --restorer %WRAP% --sharp-dir tools\data\sharp_test --belt-axis y --blur 4.4 9.5 --object-size 150 --out %LRDIR%\eval_%1_%2.json
call :wrapper none
goto :eof

rem ---------------------------------------------------------------------------------------------------- phases 3 and 4
:phase3
call :setfold %1
echo ======== %NAME%, fold %K%: the told net and the fine-tuned networks
echo ======== %NAME%, fold %K%: phase 3 >> %LOG%
call :train_told %F%\train %F%\train_masks runs\%P%_told_%K%
call :train_ft nafnet32 %LRN% %F%\train %F%\train_masks runs\%P%_nafnet_%K%
call :train_ft deblurganv2 %LRG% %F%\train %F%\train_masks runs\%P%_dgan_%K%
call :scorenet told runs\%P%_told_%K%\ckpt.pt told
call :scorenet nafnet_ft runs\%P%_nafnet_%K%\ckpt.pt nafnet32
call :scorenet dgan_ft runs\%P%_dgan_%K%\ckpt.pt deblurganv2
goto :eof

:phase4
call :setfold %1
echo ======== %NAME%, fold %K%: the networks trained on the other camera
echo ======== %NAME%, fold %K%: phase 4 >> %LOG%
call :scorenet told_other %TOLD_O% told
call :scorenet nafnet_ft_other %NAF_O% nafnet32
call :scorenet dgan_ft_other %DGAN_O% deblurganv2
goto :eof

:train_told
rem the told net of the same size, the recipe of runs\told_small: frames %1, egg masks %2, output folder %3
python tools\cv_stops.py done %3\ckpt.pt --iters %ITERS% >> %LOG% 2>&1
if errorlevel 1 call :run python tools\train_blind.py --arch small --blur-channel --out %3 --sharp-dir %1 --occ-dir %2 --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --crop-w 192 --workers 4 --iters %ITERS% --overwrite
goto :eof

:train_ft
rem a published network fine-tuned: model %1, learning rate %2, frames %3, egg masks %4, output folder %5
python tools\cv_stops.py done %5\ckpt.pt --iters %ITERS% >> %LOG% 2>&1
if errorlevel 1 call :run python tools\finetune.py --model %1 --lr %2 --out %5 --overwrite --sharp-dir %3 --occ-dir %4 --w-egg 2 --belt-axis y --ell-min 2.5 --ell-max 11 --workers 4 --iters %ITERS%
goto :eof

rem ---------------------------------------------------------------------------------------------------- phase 5
:phase5
set M=--model "beltfold:network:BeltFold (own camera)" --model "blind:blind_net:Blind net, same size (own camera)" --model "told:blind_net:Told net, same size (own camera)" --model "nafnet_ft:nafnet:NAFNet-32 fine-tuned (own camera)" --model "dgan_ft:deblurganv2:DeblurGAN-v2 fine-tuned (own camera)"
set M=%M% --model "beltfold_other:network:BeltFold (other camera)" --model "blind_other:blind_net:Blind net, same size (other camera)" --model "told_other:blind_net:Told net, same size (other camera)" --model "nafnet_ft_other:nafnet:NAFNet-32 fine-tuned (other camera)" --model "dgan_ft_other:deblurganv2:DeblurGAN-v2 fine-tuned (other camera)"
set M=%M% --model "wiener_fit:wiener:Wiener filter (settings from training stops)" --model "rl_fit:rl:Richardson-Lucy (settings from training stops)" --model "nafnet_pub:nafnet:NAFNet-32 (published weights)" --model "nafnet64_pub:nafnet:NAFNet-64 (published weights)" --model "dgan_pub:deblurganv2:DeblurGAN-v2 (published weights)" --model "fftformer_pub:fftformer:FFTformer (published weights)" --model "estrnn_pub:estrnn:ESTRNN (published weights)"
set TK=--track "own:own camera" --track "other:other camera" --track "told:told net, own camera" --track "told_other:told net, other camera" --track "nafnet_ft:NAFNet-32 fine-tuned, own camera" --track "nafnet_ft_other:NAFNet-32 fine-tuned, other camera" --track "dgan_ft:DeblurGAN-v2 fine-tuned, own camera" --track "dgan_ft_other:DeblurGAN-v2 fine-tuned, other camera"
set TK=%TK% --track "wiener_fit:Wiener filter, settings from training stops" --track "rl_fit:Richardson-Lucy, settings from training stops" --track "nafnet_pub:NAFNet-32, published weights" --track "nafnet64_pub:NAFNet-64, published weights" --track "dgan_pub:DeblurGAN-v2, published weights" --track "fftformer_pub:FFTformer, published weights" --track "estrnn_pub:ESTRNN, published weights"
call :run python tools\cv_stops.py pool --folds-json %D%\folds.json --results %R% %M% %TK% --out experiments\results\cv%V%_summary_all.json
set RAT=--ratio "own:network=beltfold" --ratio "own:blind_net=blind" --ratio "told:blind_net=told" --ratio "nafnet_ft:nafnet=nafnet_ft" --ratio "dgan_ft:deblurganv2=dgan_ft" --ratio "other:network=beltfold_other" --ratio "other:blind_net=blind_other" --ratio "told_other:blind_net=told_other" --ratio "nafnet_ft_other:nafnet=nafnet_ft_other" --ratio "dgan_ft_other:deblurganv2=dgan_ft_other"
set RAT=%RAT% --ratio "wiener_fit:wiener=wiener_fit" --ratio "rl_fit:rl=rl_fit" --ratio "nafnet_pub:nafnet=nafnet_pub" --ratio "nafnet64_pub:nafnet=nafnet64_pub" --ratio "dgan_pub:deblurganv2=dgan_pub" --ratio "fftformer_pub:fftformer=fftformer_pub" --ratio "estrnn_pub:estrnn=estrnn_pub"
call :run python tools\cv_stops.py report --summary experiments\results\cv%V%_summary_all.json --reference beltfold %RAT% --ratio-blur %RB% --band %BAND% --min-blur-near %NEAR% --out experiments\results\cv%V%_report.json
set DS=video %V%, five folds
set W=Wiener filter=Wiener filter (fixed)
set S=--synthetic "%DS%=%R%\pooled_beltfold_records.json;network=BeltFold (own camera);%W%" "%DS%=%R%\pooled_blind_records.json;blind_net=Blind net (own camera);%W%" "%DS%=%R%\pooled_told_records.json;blind_net=Told net (own camera);%W%" "%DS%=%R%\pooled_nafnet_ft_records.json;nafnet=NAFNet-32 fine-tuned (own camera);%W%" "%DS%=%R%\pooled_dgan_ft_records.json;deblurganv2=DeblurGAN-v2 fine-tuned (own camera);%W%"
set S=%S% "%DS%=%R%\pooled_beltfold_other_records.json;network=BeltFold (other camera);%W%" "%DS%=%R%\pooled_blind_other_records.json;blind_net=Blind net (other camera);%W%" "%DS%=%R%\pooled_told_other_records.json;blind_net=Told net (other camera);%W%" "%DS%=%R%\pooled_nafnet_ft_other_records.json;nafnet=NAFNet-32 fine-tuned (other camera);%W%" "%DS%=%R%\pooled_dgan_ft_other_records.json;deblurganv2=DeblurGAN-v2 fine-tuned (other camera);%W%"
set S=%S% "%DS%=%R%\pooled_wiener_fit_records.json;wiener=Wiener filter (fitted);%W%" "%DS%=%R%\pooled_rl_fit_records.json;rl=Richardson-Lucy (fitted);%W%" "%DS%=%R%\pooled_nafnet_pub_records.json;nafnet=NAFNet-32 (published);%W%" "%DS%=%R%\pooled_nafnet64_pub_records.json;nafnet=NAFNet-64 (published);%W%" "%DS%=%R%\pooled_dgan_pub_records.json;deblurganv2=DeblurGAN-v2 (published);%W%" "%DS%=%R%\pooled_fftformer_pub_records.json;fftformer=FFTformer (published);%W%" "%DS%=%R%\pooled_estrnn_pub_records.json;estrnn=ESTRNN (published);%W%"
set Q=--measure area --quantiles 2 3 4 5 6
call :run python tools\grading_eval.py %S% %Q% --out experiments\results\grading_eval_cv%V%_all.json --plot experiments\results\grading_eval_cv%V%_all.png
call :run python tools\grading_eval.py %S% --human %Q% --out experiments\results\grading_eval_cv%V%_all_human.json --plot experiments\results\grading_eval_cv%V%_all_human.png
set DR=video %V% stops, five folds
set RR=--real "%DR%=%R%\pooled_track_own_records.json;network=BeltFold (own camera);blind_net=Blind net (own camera)" "%DR%=%R%\pooled_track_other_records.json;network=BeltFold (other camera);blind_net=Blind net (other camera)" "%DR%=%R%\pooled_track_told_records.json;blind_net=Told net (own camera)" "%DR%=%R%\pooled_track_told_other_records.json;blind_net=Told net (other camera)"
set RR=%RR% "%DR%=%R%\pooled_track_nafnet_ft_records.json;nafnet=NAFNet-32 fine-tuned (own camera)" "%DR%=%R%\pooled_track_nafnet_ft_other_records.json;nafnet=NAFNet-32 fine-tuned (other camera)" "%DR%=%R%\pooled_track_dgan_ft_records.json;deblurganv2=DeblurGAN-v2 fine-tuned (own camera)" "%DR%=%R%\pooled_track_dgan_ft_other_records.json;deblurganv2=DeblurGAN-v2 fine-tuned (other camera)"
set RR=%RR% "%DR%=%R%\pooled_track_wiener_fit_records.json;wiener=Wiener filter (fitted)" "%DR%=%R%\pooled_track_rl_fit_records.json;rl=Richardson-Lucy (fitted)" "%DR%=%R%\pooled_track_nafnet_pub_records.json;nafnet=NAFNet-32 (published)" "%DR%=%R%\pooled_track_nafnet64_pub_records.json;nafnet=NAFNet-64 (published)" "%DR%=%R%\pooled_track_dgan_pub_records.json;deblurganv2=DeblurGAN-v2 (published)" "%DR%=%R%\pooled_track_fftformer_pub_records.json;fftformer=FFTformer (published)" "%DR%=%R%\pooled_track_estrnn_pub_records.json;estrnn=ESTRNN (published)"
call :run python tools\grading_eval.py %RR% --max-dist 0.7 --min-blur %NEAR% %Q% --out experiments\results\grading_eval_cv%V%_all_real_near_rest.json
goto :eof

:run
echo.
echo ==== %*
echo. >> %LOG%
echo ==== %* >> %LOG%
%* 2>&1 | python tools\_tee.py %LOG%
goto :eof
