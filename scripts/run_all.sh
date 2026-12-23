#!/usr/bin/env bash
# Reproduce every number in paper/p3_binding.pdf. Run from the repository root.
#   VJEPA2_ROOT=/path/to/vjepa2 CUT3R_ROOT=/path/to/CUT3R bash scripts/run_all.sh
# GPU steps run one at a time (an 8 GB GPU is enough). Rendering needs Docker.
set -euo pipefail
PY=${PY:-python}
mkdir -p out

# 1. Render the scenes (CPU, Docker; about 2.5 h for the last-seen set and 6 h for the tracking set with 4 workers)
$PY scripts/kubric/multi_build.py --root out/pair_v1  --script pair_scene.py       --durations 16 --per_duration 60  --workers 4 --spp 16
$PY scripts/kubric/multi_build.py --root out/cross_v1 --script pair_cross_scene.py --durations 10 --per_duration 120 --workers 4 --spp 16

# 2. Features (GPU)
for set in pair_v1 cross_v1; do
  vars=$([ $set = cross_v1 ] && echo "--vars X,Y" || echo "")
  $PY scripts/probe/pair_extract.py out/$set --model vjepa2_vit_large --res 256 $vars
  $PY scripts/probe/pair_extract.py out/$set --model vjepa2_1_vit_large_384 --res 384 $vars
  $PY scripts/probe/pair_extract.py out/$set --model vjepa2_vit_large --res 256 --random $vars
  $PY scripts/probe/pair_extract_other.py out/$set --model videomae $vars
  $PY scripts/probe/pair_extract_other.py out/$set --model dinov2 $vars
done
$PY scripts/probe/pair_rollout.py out/pair_v1
$PY scripts/probe/pair_ablate.py out/pair_v1 --model vjepa2_vit_large --res 256
$PY scripts/probe/pair_ablate.py out/pair_v1 --model vjepa2_1_vit_large_384 --res 384
$PY scripts/probe/pair_ablate.py out/pair_v1 --analyze vjepa2_vit_large vjepa2_1_vit_large_384
# reveal test (walls fall): render the reveal extension from the static set's seeds, then score
$PY scripts/kubric/multi_build.py --root out/pair_reveal_v1 --seeds_from out/pair_v1 --script pair_scene.py --durations 16 --per_duration 60 --workers 4 --spp 16 --extra "--reveal_hold 12"
$PY scripts/probe/pair_reveal.py out/pair_reveal_v1 --model vjepa2_vit_large --res 256
$PY scripts/probe/pair_reveal.py out/pair_reveal_v1 --model vjepa2_1_vit_large_384 --res 384
$PY scripts/probe/pair_reveal.py out/pair_reveal_v1 --analyze vjepa2_vit_large vjepa2_1_vit_large_384
$PY scripts/kubric/multi_build.py --root out/cross_reveal_v1 --seeds_from out/cross_v1 --script pair_cross_scene.py --durations 10 --per_duration 120 --workers 4 --spp 16 --extra "--reveal_hold 12"
for m in "vjepa2_vit_large 256" "vjepa2_1_vit_large_384 384"; do set -- $m; $PY scripts/probe/pair_reveal.py out/cross_reveal_v1 --model $1 --res $2; done
$PY scripts/probe/pair_reveal.py out/cross_reveal_v1 --analyze vjepa2_vit_large vjepa2_1_vit_large_384
(cd "$CUT3R_ROOT" && .venv/bin/python "$OLDPWD/scripts/probe/pair_cut3r.py")   # CUT3R's own environment
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/probe/pair_vlm.py out/pair_v1 --frames 16
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/probe/pair_vlm.py out/cross_v1 --vars X,Y --frames 16
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/probe/pair_vlm_probe.py

# 3. Analyses (CPU)
$PY scripts/probe/pair_analyze.py out/pair_v1 vjepa2_vit_large vjepa2_vit_large_random vjepa2_1_vit_large_384 videomae dinov2
$PY scripts/probe/pair_transfer.py vjepa2_vit_large vjepa2_1_vit_large_384 vjepa2_vit_large_random videomae dinov2
for s in old new all; do $PY scripts/probe/pair_robust.py --subset $s --perms 100; done

# 4. Figure
$PY scripts/make_figure.py
$PY scripts/make_scene_figure.py
