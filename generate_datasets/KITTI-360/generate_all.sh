#!/usr/bin/env bash
# Regenerates the six CrossPlace modality folders from raw KITTI-360 (Env A only).
#
# Before running, fill in generate_datasets/KITTI-360/generation.yaml (raw KITTI-360 root,
# LaMa, Depth-Anything-V2 and MinkUNet paths). Every step skips frames already generated, so
# the script can be interrupted and resumed. Pass sequence ids to restrict the run, e.g.
#   bash generate_datasets/KITTI-360/generate_all.sh 0000 0003
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEQ_ARGS=()
if [ "$#" -gt 0 ]; then SEQ_ARGS=(--sequences "$@"); fi
log() { echo -e "\n\033[1;34m[$(date +%T)] $*\033[0m"; }

log "1/7 equirectangular panoramas (stitching)";               python "$DIR/generate2D_360depth.py" "${SEQ_ARGS[@]}"
log "2/7 camera depth: DAv2 + LaMa + power 5";                   python "$DIR/generate2D_360_dav2.py" "${SEQ_ARGS[@]}"
log "3/7 camera intensity: crop + LaMa";                         python "$DIR/generate2D_360_inpaint_car.py" "${SEQ_ARGS[@]}"
log "4/7 camera semantics: SegFormer";                           python "$DIR/generate2D_360_semantics_segformer.py" "${SEQ_ARGS[@]}"
log "5/7 LiDAR depth: range image + vertical interpolation";     python "$DIR/generate3D_360depth_vertical_inpainted.py" "${SEQ_ARGS[@]}"
log "6/7 LiDAR intensity: remission + vertical interpolation";   python "$DIR/generate3D_360depth_intensity_inpainted.py" "${SEQ_ARGS[@]}"
log "7/7 LiDAR semantics: MinkUNet34C (MinkowskiEngine)";        python "$DIR/generate3D_360depth_semantics_MinkUNet.py" "${SEQ_ARGS[@]}"
log "done"
