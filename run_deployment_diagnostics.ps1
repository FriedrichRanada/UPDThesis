<#
run_deployment_diagnostics.ps1
Runs the deployment-model confusion + thin-class diagnostics on YOUR machine
(the one with torch + CUDA + the checkpoints). The Cowork sandbox cannot install
torch, so these must run here.

Order:
  0. Provenance gate  - Get-FileHash on both deployment paths must match.
  1. deployment_confusion.py     - full 4x4 (stratified cache) + figure + recalls.
  2. thin_class_diagnostic.py x2 - natural-prevalence recall + PRED PREVALENCE + ACE
                                   for tab:thinclass (class 1 = Acceptable, 2 = Caution).
  3. thin_recall_crosscheck.py   - agreement check: 4x4 diagonal vs cached-slice recall.

Diagnostics only. No training. The frozen study_evalset.npz is reused, never regenerated.
#>

$ErrorActionPreference = "Stop"
$ckpt   = "nutricontext_headline_v2.pt"
$mirror = "study_ckpts\persona_sumpool\persona_sumpool__persona_on_s3.pt"
$device = "cuda"   # change to "cpu" if no GPU

Write-Host "== 0. Provenance gate: byte-identity of deployment checkpoint ==" -ForegroundColor Cyan
$h1 = (Get-FileHash $ckpt   -Algorithm SHA256).Hash
$h2 = (Get-FileHash $mirror -Algorithm SHA256).Hash
Write-Host "  headline : $h1"
Write-Host "  mirror   : $h2"
if ($h1 -ne $h2) {
    Write-Host "  ABORT: checkpoints differ - you may be pointing at the mean+max arm." -ForegroundColor Red
    exit 1
}
Write-Host "  OK: identical (expected 5c1feb2a...9d9d89)" -ForegroundColor Green
Write-Host ""

Write-Host "== 1. Full 4x4 confusion on deployment model (stratified cache) ==" -ForegroundColor Cyan
python deployment_confusion.py `
    --ckpt $ckpt `
    --evalset study_evalset.npz `
    --out_dir finalfigures `
    --replace_stale v2_figs\fig_confusion_grid.png `
    --device $device

Write-Host ""
Write-Host "== 2. Natural-prevalence thin-class diagnostic (recall + pred prev + ACE) ==" -ForegroundColor Cyan
Write-Host "   re-draws the rejection sample; slow, CPU-bound teacher, expected."
python thin_class_diagnostic.py `
    --off_path off_surviving\off_surviving.tsv `
    --ckpt $ckpt --class_idx 1 `
    --target_argmax 2000 --target_present 4000 --tau 0.20 `
    --n_random 30000 --device $device --out accept_diag_deploy
python thin_class_diagnostic.py `
    --off_path off_surviving\off_surviving.tsv `
    --ckpt $ckpt --class_idx 2 `
    --target_argmax 2000 --target_present 4000 --tau 0.20 `
    --n_random 30000 --device $device --out caution_diag_deploy

Write-Host ""
Write-Host "== 3. Cross-check: 4x4 diagonal vs cached-slice recall ==" -ForegroundColor Cyan
python thin_recall_crosscheck.py `
    --ckpt $ckpt `
    --accept_npz accept_diag_deploy\target_argmax_eval.npz `
    --caution_npz caution_diag_deploy\target_argmax_eval.npz `
    --rownorm_csv finalfigures\deploy_confusion_rownorm.csv `
    --device $device

Write-Host ""
Write-Host "DONE. Numbers to paste live in:" -ForegroundColor Green
Write-Host "  finalfigures\deploy_confusion.txt            (4x4 + per-class recall + bleed)"
Write-Host "  accept_diag_deploy\thin_class_diagnostic.txt (Acceptable: recall, pred prev, ACE)"
Write-Host "  caution_diag_deploy\thin_class_diagnostic.txt (Caution: recall, pred prev, ACE)"
Write-Host "  finalfigures\fig_confusion_deploy.png        (new deployment 4x4 figure)"
Write-Host "Then apply DEPLOYMENT_CONFUSION_EDITMAP.md (or paste the .txt files back to Cowork)."
