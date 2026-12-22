# EEG-to-speech research extension (v1.0)
A standalone **experimental implementation**, based on the supplied manuscript, not a modification of the authors' source. No real EEG result, acceptance probability or "90% complete" is claimed. The included fixture is synthetic and must never be cited as human evidence.

## Install & run
Python 3.10–3.12 recommended. From this directory:
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fixture.py fixture_cache
python experiment.py fixture_cache --allow-synthetic --mode loso --cap 400 --permutations 99 --scaling --out smoke
```
The fixture contains an intentionally delayed synthetic response. Passing is a software sanity check only.

## Real dataset and manifest
Dataset: https://openneuro.org/datasets/ds004408/versions/1.0.8
README: https://github.com/OpenNeuroDatasets/ds004408/blob/main/README
Obtain the actual dataset using OpenNeuro's download instructions; do not redistribute raw data unnecessarily. Verify dataset version, participant and run coverage. Arrange a CSV using `manifest.example.csv` as a template. **Example paths are placeholders.** One row per subject/stimulus, using chapter IDs common across subjects. EEG offset describes seconds after EEG recording start corresponding to audio time zero. The dataset README says recording starts are aligned; inspect event metadata and independently verify actual timing before using 0. If source EEG contains separate trials/events, adapt manifest/loader rather than guessing. Build `channels.txt` with the actual canonical 128 EEG channel names, one per line, in identical order; exclude non-EEG channels. Use a fresh cache directory per preparation.

```bash
python -m pip install -r requirements-real.txt
python prepare.py manifest.csv channels.txt cache_real
python experiment.py cache_real --mode within --subject sub-001 --scaling --out results/within001
python experiment.py cache_real --mode within --scaling --out results/within_all
python experiment.py cache_real --mode loso --scaling --out results/loso
```
The default 1200 frame training cap per run makes the ridge audit practical and is recorded. For the final paper run with `--cap 0` or justify a predeclared cap; test predictions use all valid interior frames. Training uses streaming Gram matrices with roughly 9 lag samples and 128 channels (rather than 35 lags) and alpha selection by validation dynamic correlation. Larger grids can be predeclared. All cached samples use the native 86.13 Hz acoustic frame rate. Real preparation needs MNE, librosa, soundfile; it is not end-to-end validated in the supplied runtime because these packages and EEG data are absent. Inspect preprocessing audit and verify audio alignment manually.

## Experimental protocol
- Train/validation/test chapter IDs are globally disjoint; in LOSO, held-out subject is absent from training/validation AND test chapters are new.
- Default deterministic split: final two chapter IDs test, third-last validation, remaining train. Repeat preregistered alternative chapter folds for robust publication results (not yet automated).
- Evaluate post-stimulus (positive), pre-stimulus (negative), and zero lag on common frame indices; choose direction and ridge alpha on validation only.
- Speech envelope is low-pass 8 Hz Hilbert magnitude; separate mel targets use centered 1024 FFT, 256 hop, 80 Slaney filters, magnitude log1p. This convention must be matched to the existing manuscript code before comparing MAE.
- Baselines: stationary train mean and median, true and mismatched-pair ridge. Run-level PCC and MAE/RMSE, subject bootstrap CIs (descriptive; LOSO folds have correlated training data), 999 within-run circular-shift controls with plus-one p-value.
- Fixed validation/test sets across data scaling for envelope and mel decoding.
- Offline zero-phase filtering and noncausal centered acoustic features are explicitly **not** streaming-causal. A real-time version requires delayed output and causal filtering plus perturbation audits of the entire pipeline.
- No inferential claims from overlapping windows. Run averages are primary; repeated folds across subjects are summarized descriptively. Use subject-level or block-level inference with correction for all predeclared comparisons.

## Optional neural extension
This is a candidate architecture for controlled testing, NOT the original manuscript model. Native-rate 344-frame windows; temporal convs, x4 pooled coarse branch, learned gate, fine output, dynamic difference and centered-correlation loss, within-window temporal-block contrastive loss. Evaluation uses non-overlapping windows. No temporal alignment leakage between runs; network is explicitly offline. The added loss and fusion are hypotheses, not established novelty.
```bash
python -m pip install -r requirements-neural.txt
python neural.py cache_real results/loso/report.json --mode loso --subject sub-001 --variant full --seed 42 --device cpu --out results/neural/full001
python neural.py cache_real results/loso/report.json --mode loso --subject sub-001 --variant no_fusion --seed 42 --device cpu --out results/neural/nofusion001
python neural.py cache_real results/loso/report.json --mode loso --subject sub-001 --variant reconstruction_only --seed 42 --device cpu --out results/neural/recon001
```
Repeat for all held-out subjects and seeds (42, 1337, 2026), with separate output folders. Use CUDA if available. **PyTorch not installed in the authoring environment; this module is syntax-checked, not runtime tested.** Neural/ridge window coverage differs, so match exact test frames before formal comparisons.

## Gates before submission
1. Verify real envelope tracking above circular-shift and training-shuffle controls (inspect lag signs, audio timing, EEG channels, filtering if failed). Do not optimize by test score.
2. Complete all available participants, per-person known-stimulus and novel-stimulus evaluations, subject-independent novel-stimulus evaluation; audit subject and stimulus counts.
3. Train actual original and candidate architecture at equal split, windows, compute budget; check improvement on dynamic metrics, against median and simpler literature baselines.
4. Run nonoverlapping retrieval and optional input-surrogate controls; add subject-level paired inference and multiple-comparison correction.
5. Evaluate pretrained vocoder only after checking exact mel normalization and frame lengths. Report original, oracle, static/shuffled prediction, true prediction; aggregate STOI/ESTOI and optional ASR WER/CER over every test run. The included optional Griffin-Lim audit is not a neural vocoder, and has not been run on real audio.
6. Verify environment and test full real pipeline, track seeds/config/hardware and save logs. Rewrite title to remove untested neural-vocoder claim; report null findings if model does not recover dynamic speech.
7. Only then decide whether findings support a Q1 submission. Neither 90% engineering checklist completion nor significant static MAE guarantees publication.

## References
Crosse et al. (2016), mTRF, doi:10.3389/fnhum.2016.00604.
Accou et al. (2023), VLAAI, doi:10.1038/s41598-022-27332-2.
Défossez et al. (2023), doi:10.1038/s42256-023-00714-5.
Bollens et al. (2025), Auditory EEG Decoding Challenge, doi:10.1109/OJSP.2025.3534122.
Original manuscript: Final_Manuscript_EEG_to_Speech_Reconstruction.docx.

## Additional checks
```bash
python experiment.py cache_real --mode loso --permutations 999 --input-permutations 99 --save-predictions --out results/loso_extended
python -m pip install -r requirements-vocoder.txt
python vocoder.py results/loso_extended/predictions cache_real/preparation_audit.json . --out results/waveform_metrics.csv
```
Input surrogates repeat decoding using channel permutation and Fourier phase randomization; mismatched-run audio is a descriptive negative control, not a calibrated test (only two held-out chapters). These can be slow. Retrieval uses disjoint native-rate 344-frame segments and tie-aware expected rank, with candidate pool restricted per held-out subject/fold. Chance is reported, not a significance test. Griffin-Lim uses the exact prepared magnitude-mel convention, and evaluates every complete nonoverlapping window on exported ridge and static baseline predictions. Real-data prep and vocoder modules are syntax-checked only in the present runtime; independently verify audio alignment, scale, waveform length and evaluation coverage before interpreting scores. The neural module exports contiguous nonoverlapping frame predictions starting at the same interior margin; point the vocoder at its predictions directory. Trim ridge predictions to the same complete-window coverage before paired comparisons. No WER/CER or learned vocoder evaluation is provided.

## v0.2: repeated-chapter validation and dynamic-regression extension

The original v0.1 scripts remain unchanged. New modules:

- `audit_cache.py`: verify configured participant/stimulus counts, observed coverage, exact duplicate EEG arrays and expected real-data feature dimensions. Structural checks do not prove stimulus identity or synchrony.
- `advanced.py`: new candidate dynamic-regularized ridge decoder, using a weighted native-rate temporal derivative and within-run demeaned spectral objective. Select lag direction, ridge penalty and objective weights using validation data exclusively. Compare with ridge, mean, median, shuffled-mel and zero-input controls. Evaluate temporal PCC, centered MAE, derivative PCC, variance ratio, retrieval and circular-shift controls.
- Repeated chapter holdouts: partition chapters into disjoint two-chapter blocks; rotate held-out and validation blocks independently of subject LOSO. When using all folds, each complete chapter block is tested once for each subject. Incomplete trailing blocks are training-only; use a divisible block size for the 20-chapter dataset. Freeze the fold plan before inspecting outputs.
- `paired_statistics.py`: pair identical participant/stimulus/fold observations, average within participants, compute exploratory sign-flip tests, bootstrap intervals, paired effect sizes and Holm correction. Shared stimuli/training sets create dependence; these are sensitivity analyses, not definitive independent-population inference.
- `asr_metrics.py`: WER/CER from completed, externally generated ASR transcripts, with shared reference/segment coverage checks. Empty completed hypotheses count as deletions. No ASR model is downloaded or invoked automatically.
- All code is offline; no claim of strict streaming causality or proven algorithmic novelty.

### Run the advanced verification fixture
```bash
python fixture.py fixture_cache
python audit_cache.py fixture_cache --expected-subjects 3 --expected-stimuli 6 --out synthetic_audit.json
python advanced.py fixture_cache --mode loso --cap 300 --permutations 99 --allow-synthetic --out smoke_v02
python paired_statistics.py smoke_v02/run_metrics.csv --out smoke_v02/paired.json
python -m unittest discover -s tests -v
```

### Real data (perform after alignment is verified)
```bash
python audit_cache.py cache_real --out cache_audit.json
python advanced.py cache_real --mode loso --subject sub-001 --chapter-folds 1 --cap 1200 --out results/advanced_pilot
python advanced.py cache_real --mode loso --cap 1200 --out results/advanced_loso
python paired_statistics.py results/advanced_loso/run_metrics.csv --out results/advanced_loso/paired.json
```
Full crossed LOSO can be expensive (19 x 10 chapter-fold fits). Dry run a pilot to verify resource requirements; don't use held-out outcomes to change the predeclared protocol. Final analysis must document cap, compute, all exclusions and split manifest. Evaluate all 19 participants before interpreting cross-subject results.

### ASR metrics
Create a CSV with columns `subject,stimulus,segment,model,reference,hypothesis,status`; include all planned segments for each model and use `status=completed` only after transcription. Provide exact segment-level references derived from the aligned TextGrids (not guessed). Run:
```bash
python asr_metrics.py transcripts.csv --out asr_metrics.json
```
Models must share reference texts and segment keys. This only computes edit-distance metrics; it does not validate the real neural vocoder or ASR itself.

### Verification and limitations
The synthetic v0.2 fixture completed 9 crossed subject/chapter folds (3 simulated participants x 3 folds); 16 tests passed. Mean temporal PCC: ordinary ridge 0.8933, dynamic ridge 0.8932, shuffled-mel ridge 0.0199, static and zero-EEG baselines approximately zero. The candidate does **not** outperform ordinary ridge in this synthetic test. These results validate plumbing only; no report is human EEG evidence. Outputs are clearly labelled inside `verification/v0.2/`.

## v1.0 — final research-extension release

This release adds a validation-learned **per-mel-band lag bank** and **few-shot labeled participant calibration**. It does not modify the faculty's unavailable original implementation. All earlier baseline and PyTorch candidate modules remain intact.

### Candidate method
1. Fit separate ridge decoders for signed lags (-16, -8, 0, 8, 16, 24, 32 native-rate frames); select regularization on source validation chapters.
2. Learn nonnegative mixture weights that sum to one per mel band from centered source validation data; weights are fixed before test. Compare against validation-selected single-lag and joint multelag ridge.
3. For personalization, fit a regularized residual decoder on one or more **labeled** non-test calibration chapters from the held participant. Report zero-shot and calibrated results separately. Calibration is not unsupervised and is not zero-shot.
4. Test channel-group and frequency-band removal without retraining. Channel indices are not anatomical regions; perturbation sensitivity is not causal neuroscience evidence.
5. Export per-fold predictions and optional audio for intelligibility/ASR. Code and synthetic experiment reports are versioned.

### One-command workflow
From the repository root:
```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_final.py fixture_v1 --synthetic --cap 300 --permutations 99 --out results/smoke_v1
```
On actual EEG data, prepare the complete dataset using `prepare.py` first. To run a one-participant, one-fold pilot:
```bash
python run_final.py cache_real --subject sub-001 --chapter-folds 1 --cap 1200 --permutations 99 --out results/pilot
```
The runner intentionally requires configured 19-subject x 20-stimulus coverage before a real-data run. If the official dataset has documented missing recordings, review and predeclare a revised protocol instead of silently changing the requirement.

Full benchmark (potentially expensive — 190 outer folds for each of the advanced and adaptive methods):
```bash
python run_final.py cache_real --cap 1200 --permutations 999 --save-predictions --out results/full_v1
```
Use appropriate CPU/GPU resources and predeclare the cap. The ridge methods are CPU-based; the PyTorch model remains a separate candidate and requires optional dependencies. This command does not train the PyTorch architecture, download any model weights, or perform real waveform reconstruction automatically.

### Optional waveform and Whisper evaluation
```bash
python -m pip install -r requirements-asr.txt
python vocoder.py results/full_v1/adaptive/predictions cache_real/preparation_audit.json . --out results/waveform_metrics.csv --waveforms results/private_waveforms
python whisper_transcribe.py results/private_waveforms/waveform_index.csv references.csv --out results/asr --model base.en
```
Install FFmpeg and download local Whisper model weights as needed. Build `references.csv` from the actual TextGrid annotations with columns `subject,stimulus,segment,reference`; `segment` is the exact start/end sample identifier in waveform_index.csv. Check cut-word policy, transcript text and boundaries in advance. All methods must have matched reference segment coverage; the ASR adapter refuses missing references and unmatched coverage. The waveform audit uses Griffin-Lim, **not** a learned vocoder. HiFi-GAN or another neural vocoder still requires a verified compatible acoustic feature contract and real checkpoint; do not claim one was evaluated. Optional ASR and vocoder runtime not verified in this environment. Keep generated audio and human-data artifacts private and follow dataset licensing.

### v1.0 synthetic verification (not human research evidence)
21 automated tests passed. The full fixture ran nine crossed subject/chapter folds for both the advanced and adaptive benchmarks. The adaptive bank's fixed-lag control selected eight frames in every fold, matching the intentionally inserted synthetic delay. Mean temporal PCC:
- Fixed lag: 0.887553
- Joint multelag ridge: 0.883735
- Adaptive zero-shot: 0.887597
- Adaptive labeled calibration: 0.886960

The candidate does not demonstrate a practically meaningful gain over fixed lag on the fixture, and calibration slightly lowers the fixture mean. Report these outcomes honestly. Real-data evaluation, repeated neural training, external-dataset validation and neural vocoder validation remain pending. Q1 novelty must be checked against prior work and supported by statistically and practically meaningful gains on real data, or by a well-supported negative finding.

## Visual research explainer

The dependency-free static website in `website/` explains the research problem, methods, enhancements and verified synthetic evidence. It includes an interactive illustrative neural-lag simulator rather than real inference. Serve locally with `python -m http.server 8000 --directory website`; on Vercel use the repository's `website` root directory. No raw EEG, confidential manuscript files or model weights are served.
