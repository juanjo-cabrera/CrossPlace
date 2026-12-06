#!/usr/bin/env bash
# Packs a CrossPlace KITTI-360 folder into the four archives distributed with the repository:
#   CrossPlace_KITTI-360_{common,depth,semantic,intensity}.tar   (+ SHA256SUMS)
# Usage: bash tools/package_release.sh /path/to/CrossPlace_KITTI-360 /path/to/output_dir
set -euo pipefail
ROOT="$(realpath "$1")"; OUT="$(realpath -m "$2")"
mkdir -p "$OUT"
cd "$ROOT"

pack() {  # name, folders...
  local name="$1"; shift
  echo "packing $name"
  tar cf "$OUT/CrossPlace_KITTI-360_$name.tar" "$@"
}

pack common data_poses SaliencyI2PLoc-DataSplitting
pack depth     data_2d_raw/*/equirectangular_dav2_powered               data_3d_raw/*/velodyne_spherical_vertical_inpainted
pack semantic  data_2d_raw/*/equirectangular_segformer_semantic_cropped data_3d_raw/*/velodyne_spherical_semantics_MinkUNet_vertically_car_inpainted
pack intensity data_2d_raw/*/equirectangular_image_cropped_inpainted    data_3d_raw/*/velodyne_remission_vertical_inpainted

cd "$OUT" && sha256sum CrossPlace_KITTI-360_*.tar > SHA256SUMS && ls -lh && cat SHA256SUMS
