"""Helpers of the KITTI-360 generation pipeline (spherical LiDAR projections, vertical
interpolation, MinkUNet semantics, FOV crop of the panoramas and LaMa inpainting)."""
import os
import sys

import cv2
import numba
import numpy as np
import torch
import yaml
from torch.utils.data._utils.collate import default_collate

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from gen_config import PARAMS  # noqa: E402
from unified_labels import map_minkunet_to_unified  # noqa: E402

sys.path.append(PARAMS.lama_path)
from saicinpainting.evaluation.utils import move_to_device  # noqa: E402
from saicinpainting.training.trainers import load_checkpoint  # noqa: E402

try:  # only needed by get_lidar_semantic_images_MinkUNet (step 7)
    import MinkowskiEngine as ME
except ImportError:  # pragma: no cover
    ME = None


def get_pointcloud(seq, frame, kitti360Path):
    sequence = '2013_05_28_drive_%04d_sync' % seq
    file_path = os.path.join(kitti360Path, 'data_3d_raw', sequence, 'velodyne_points', 'data', '%010d.bin' % frame)
    if not os.path.isfile(file_path):
        raise RuntimeError('%s does not exist!' % file_path)
    pcd = np.fromfile(file_path, dtype=np.float32)
    pcd = np.reshape(pcd, [-1, 4])
    return pcd[:, :3], pcd


def do_range_projection(scan):
    """ Project a pointcloud into a spherical projection image.projection.
        Function takes no arguments because it can be also called externally
        if the value of the constructor was not set (in case you change your
        mind about wanting the projection)
    """
    points = scan[:, 0:3]    # get xyz
    remissions = scan[:, 3]  # get remission

    H=64
    W=1024
    fov_up_deg=3.0
    fov_down_deg=-25.0

    proj_W = W  # projection width
    proj_H = H  # projection height

    proj_range = np.full((proj_H, proj_W), -1,
                              dtype=np.float32)

    proj_xyz = np.full((proj_H, proj_W, 3), -1,
                            dtype=np.float32)

    proj_remission = np.full((proj_H, proj_W), -1,
                                  dtype=np.float32)

    proj_idx = np.full((proj_H, proj_W), -1,
                            dtype=np.int32)

    proj_x = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: x
    proj_y = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: y

    proj_mask = np.zeros((proj_H, proj_W),
                              dtype=np.int32)       # [H,W] mask

    fov_up = fov_up_deg / 180.0 * np.pi      # field of view up in rad
    fov_down = fov_down_deg / 180.0 * np.pi  # field of view down in rad
    fov = abs(fov_down) + abs(fov_up)  # get field of view total in rad

    depth = np.linalg.norm(points, 2, axis=1)

    scan_x = points[:, 0]
    scan_y = points[:, 1]
    scan_z = points[:, 2]

    yaw = -np.arctan2(scan_y, scan_x)
    pitch = np.arcsin(scan_z / depth)

    proj_x = 0.5 * (yaw / np.pi + 1.0)          # in [0.0, 1.0]
    proj_y = 1.0 - (pitch + abs(fov_down)) / fov        # in [0.0, 1.0]

    proj_x *= proj_W                              # in [0.0, W]
    proj_y *= proj_H                              # in [0.0, H]

    proj_x = np.floor(proj_x)
    proj_x = np.minimum(proj_W - 1, proj_x)
    proj_x = np.maximum(0, proj_x).astype(np.int32)   # in [0,W-1]
    proj_x = np.copy(proj_x)  # store a copy in orig order

    proj_y = np.floor(proj_y)
    proj_y = np.minimum(proj_H - 1, proj_y)
    proj_y = np.maximum(0, proj_y).astype(np.int32)   # in [0,H-1]
    proj_y = np.copy(proj_y)  # stope a copy in original order

    unproj_range = np.copy(depth)

    indices = np.arange(depth.shape[0])
    order = np.argsort(depth)[::-1]
    depth = depth[order]
    indices = indices[order]
    points = points[order]
    remission = remissions[order]
    proj_y = proj_y[order]
    proj_x = proj_x[order]

    proj_range[proj_y, proj_x] = depth
    proj_xyz[proj_y, proj_x] = points
    proj_remission[proj_y, proj_x] = remission
    proj_idx[proj_y, proj_x] = indices
    proj_mask = (proj_idx > 0).astype(np.int32)
    return proj_range, proj_xyz, proj_remission


def do_range_projection_init_nan(scan):
    """ Project a pointcloud into a spherical projection image.projection.
        Function takes no arguments because it can be also called externally
        if the value of the constructor was not set (in case you change your
        mind about wanting the projection)
    """
    points = scan[:, 0:3]    # get xyz
    remissions = scan[:, 3]  # get remission

    H=64
    W=1024
    fov_up_deg=3.0
    fov_down_deg=-25.0

    proj_W = W  # projection width
    proj_H = H  # projection height

    proj_range = np.full((proj_H, proj_W), np.nan,
                              dtype=np.float32)

    proj_xyz = np.full((proj_H, proj_W, 3), np.nan,
                            dtype=np.float32)

    proj_remission = np.full((proj_H, proj_W), np.nan,
                                  dtype=np.float32)

    proj_idx = np.full((proj_H, proj_W), np.nan,
                            dtype=np.int32)

    proj_x = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: x
    proj_y = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: y

    proj_mask = np.zeros((proj_H, proj_W),
                              dtype=np.int32)       # [H,W] mask

    fov_up = fov_up_deg / 180.0 * np.pi      # field of view up in rad
    fov_down = fov_down_deg / 180.0 * np.pi  # field of view down in rad
    fov = abs(fov_down) + abs(fov_up)  # get field of view total in rad

    depth = np.linalg.norm(points, 2, axis=1)

    scan_x = points[:, 0]
    scan_y = points[:, 1]
    scan_z = points[:, 2]

    yaw = -np.arctan2(scan_y, scan_x)
    pitch = np.arcsin(scan_z / depth)

    proj_x = 0.5 * (yaw / np.pi + 1.0)          # in [0.0, 1.0]
    proj_y = 1.0 - (pitch + abs(fov_down)) / fov        # in [0.0, 1.0]

    proj_x *= proj_W                              # in [0.0, W]
    proj_y *= proj_H                              # in [0.0, H]

    proj_x = np.floor(proj_x)
    proj_x = np.minimum(proj_W - 1, proj_x)
    proj_x = np.maximum(0, proj_x).astype(np.int32)   # in [0,W-1]
    proj_x = np.copy(proj_x)  # store a copy in orig order

    proj_y = np.floor(proj_y)
    proj_y = np.minimum(proj_H - 1, proj_y)
    proj_y = np.maximum(0, proj_y).astype(np.int32)   # in [0,H-1]
    proj_y = np.copy(proj_y)  # stope a copy in original order

    unproj_range = np.copy(depth)

    indices = np.arange(depth.shape[0])
    order = np.argsort(depth)[::-1]
    depth = depth[order]
    indices = indices[order]
    points = points[order]
    remission = remissions[order]
    proj_y = proj_y[order]
    proj_x = proj_x[order]

    proj_range[proj_y, proj_x] = depth
    proj_xyz[proj_y, proj_x] = points
    proj_remission[proj_y, proj_x] = remission
    proj_idx[proj_y, proj_x] = indices
    proj_mask = (proj_idx > 0).astype(np.int32)
    return proj_range, proj_xyz, proj_remission


def do_semantic_range_projection(scan, labels, palette):
    """ Project a pointcloud into a spherical projection image.projection.
        Function takes no arguments because it can be also called externally
        if the value of the constructor was not set (in case you change your
        mind about wanting the projection)
    """
    points = scan[:, 0:3]    # get xyz
    remissions = scan[:, 3]  # get remission

    H=64
    W=1024
    fov_up_deg=3.0
    fov_down_deg=-25.0

    proj_W = W  # projection width
    proj_H = H  # projection height

    proj_range = np.full((proj_H, proj_W), -1,
                              dtype=np.float32)

    proj_xyz = np.full((proj_H, proj_W, 3), -1,
                            dtype=np.float32)

    proj_remission = np.full((proj_H, proj_W), -1,
                                  dtype=np.float32)

    proj_idx = np.full((proj_H, proj_W), -1,
                            dtype=np.int32)

    proj_labels = np.full((proj_H, proj_W), 16,
                            dtype=np.int16)
    proj_labels_color = np.full((proj_H, proj_W, 3), 0,
                            dtype=np.uint8)  # [H,W,3] color (-1 is no data)

    proj_x = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: x
    proj_y = np.zeros((0, 1), dtype=np.int32)        # [m, 1]: y

    proj_mask = np.zeros((proj_H, proj_W),
                              dtype=np.int32)       # [H,W] mask

    fov_up = fov_up_deg / 180.0 * np.pi      # field of view up in rad
    fov_down = fov_down_deg / 180.0 * np.pi  # field of view down in rad
    fov = abs(fov_down) + abs(fov_up)  # get field of view total in rad

    depth = np.linalg.norm(points, 2, axis=1)

    scan_x = points[:, 0]
    scan_y = points[:, 1]
    scan_z = points[:, 2]

    yaw = -np.arctan2(scan_y, scan_x)
    pitch = np.arcsin(scan_z / depth)

    proj_x = 0.5 * (yaw / np.pi + 1.0)          # in [0.0, 1.0]
    proj_y = 1.0 - (pitch + abs(fov_down)) / fov        # in [0.0, 1.0]

    proj_x *= proj_W                              # in [0.0, W]
    proj_y *= proj_H                              # in [0.0, H]

    proj_x = np.floor(proj_x)
    proj_x = np.minimum(proj_W - 1, proj_x)
    proj_x = np.maximum(0, proj_x).astype(np.int32)   # in [0,W-1]
    proj_x = np.copy(proj_x)  # store a copy in orig order

    proj_y = np.floor(proj_y)
    proj_y = np.minimum(proj_H - 1, proj_y)
    proj_y = np.maximum(0, proj_y).astype(np.int32)   # in [0,H-1]
    proj_y = np.copy(proj_y)  # stope a copy in original order

    unproj_range = np.copy(depth)

    indices = np.arange(depth.shape[0])
    order = np.argsort(depth)[::-1]
    depth = depth[order]
    indices = indices[order]
    points = points[order]
    remission = remissions[order]
    label = labels[order]
    proj_y = proj_y[order]
    proj_x = proj_x[order]

    proj_range[proj_y, proj_x] = depth
    proj_xyz[proj_y, proj_x] = points
    proj_remission[proj_y, proj_x] = remission
    proj_labels[proj_y, proj_x] = label
    proj_idx[proj_y, proj_x] = indices
    proj_mask = (proj_idx > 0).astype(np.int32)

    for label_id, color in enumerate(palette):
        proj_labels_color[proj_labels == label_id] = color

    return proj_range, proj_xyz, proj_remission, proj_labels_color


def pad_vertical_gaps(img, max_gap=3):
    for j in range(img.shape[1]):
        for i in range(img.shape[0]):
            if img[i, j] == 0:
                hp = 0
                for h in range(1, max_gap):
                    if i+h < img.shape[0] and img[i+h, j] > 0:
                        hp = h
                        break

                hm = 0
                for h in range(1, max_gap):
                    if i-h >= 0 and img[i-h, j] > 0:
                        hm = h
                        break

                if hp > 0 and hm > 0:
                    img[i, j] = (hm*img[i+hp, j] + hp*img[i-hm, j])/(hp+hm)

    return img


@numba.jit(nopython=True)
def pad_vertical_gaps_nan(img, max_gap=3):
    for j in range(img.shape[1]):
        for i in range(img.shape[0]):
            if np.isnan(img[i, j]):
                hp = 0
                for h in range(1, max_gap):
                    if i+h < img.shape[0] and not np.isnan(img[i+h, j]):
                        hp = h
                        break

                hm = 0
                for h in range(1, max_gap):
                    if i-h >= 0 and not np.isnan(img[i-h, j]):
                        hm = h
                        break

                if hp > 0 and hm > 0:
                    img[i, j] = (hm*img[i+hp, j] + hp*img[i-hm, j])/(hp+hm)

    return img


def pad_vertical_gaps_colour_images(img, max_gap=3):
    img = img.astype(np.uint8)  # Asegúrate de que sea un tipo de dato adecuado

    for j in range(img.shape[1]):
        for i in range(img.shape[0]):
            if np.all(img[i, j] == 0):
                hp = 0
                for h in range(1, max_gap):
                    if i+h < img.shape[0] and np.any(img[i+h, j] > 0):
                        hp = h
                        break

                hm = 0
                for h in range(1, max_gap):
                    if i-h >= 0 and np.any(img[i-h, j] > 0):
                        hm = h
                        break

                if hp > 0 and hm > 0:
                    img[i, j] = img[i+hp, j]
    return img


def get_range_projection_mask(pcd_names, kitti360Path):
    seq = 0
    masks = []
    i = 0
    for image_file in sorted(pcd_names):
        frame_str = image_file.split('.')[0]
        frame = int(frame_str)

        np_pcd, pcd_with_intensity = get_pointcloud(seq, frame, kitti360Path)
        proj_range, proj_xyz, proj_remission = do_range_projection_init_nan(pcd_with_intensity)
        mask = np.isnan(proj_range)
        masks.append(mask)
        print(f"Processed frame {frame_str} with mask shape: {mask.shape}")
        i += 1
        if i > 1000:
            break

    combined_mask = np.logical_and.reduce(masks)
    kernel = np.ones((25, 25), np.uint8)
    combined_mask = cv2.dilate(combined_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    kernel = np.ones((25, 25), np.uint8)
    combined_mask = cv2.erode(combined_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    kernel = np.ones((5, 5), np.uint8)  # 5x5: reproduces the mask used for the released data (lidar_car_mask.png)
    combined_mask = cv2.dilate(combined_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return combined_mask


def get_lidar_intensity_inpainted_images(seq, frame, kitti360Path, mask):

    np_pcd, pcd_with_intensity = get_pointcloud(seq, frame, kitti360Path)

    proj_range, proj_xyz, proj_remission = do_range_projection(pcd_with_intensity)

    mask_range = proj_range == -1

    proj_range[mask_range] = 0

    proj_range = pad_vertical_gaps(proj_range, max_gap=5)

    proj_range = (proj_range - proj_range.min()) / (proj_range.max() - proj_range.min()) * 255.0
    proj_range = proj_range.astype(np.uint8)

    return proj_range, proj_remission


def get_lidar_semantic_images_MinkUNet(seq, frame, kitti360Path, device, model, voxel_size, palette, mask):

    with torch.no_grad():
        coords, feats = get_pointcloud(seq, frame, kitti360Path)
        coords = coords/voxel_size
        bcoords = ME.utils.batched_coordinates([coords])
        feats = torch.tensor(feats, dtype=torch.float32)
        in_field = ME.TensorField(
                    feats.to(dtype=torch.float32),
                    coordinates=bcoords,
                    quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE,
                    minkowski_algorithm=ME.MinkowskiAlgorithm.SPEED_OPTIMIZED,
                    device=device
                )
        output = model(in_field.sparse())
        out_field = output.slice(in_field)
        preds = out_field.F.argmax(dim=1).cpu().numpy()

    pcd_with_intensity = feats.cpu().numpy()
    preds = map_minkunet_to_unified(preds)

    proj_range, proj_xyz, proj_remission, proj_semantic = do_semantic_range_projection(pcd_with_intensity, preds, palette)

    proj_semantic_inpainted = pad_vertical_gaps_colour_images(proj_semantic, max_gap=5)
    proj_semantic_inpainted_car = proj_semantic_inpainted.copy()
    proj_semantic_inpainted_car[mask] = np.array([128, 64, 128], dtype=np.uint8)  # ego-vehicle -> road

    return proj_semantic, proj_semantic_inpainted, proj_semantic_inpainted_car


def reduce_fov(depth_image, lidar_v_fov, lidar_h_fov, lidar_v_resolution, lidar_h_resolution):
    image_height, image_width = depth_image.shape[:2]
    vertical_fov_range = int((lidar_v_fov[1] - lidar_v_fov[0]) / lidar_v_resolution)
    v_start = int((image_height / 2) * (1 + lidar_v_fov[0] / 180))
    v_end = int(v_start + vertical_fov_range * (image_height / 180))
    v_start = v_start + 110
    v_end = v_end - 270
    cropped_image = depth_image[v_start:v_end, :]

    rescaled_width = 1024
    rescaled_height = 64

    rescaled_image = cv2.resize(cropped_image, (rescaled_width, rescaled_height), interpolation=cv2.INTER_LINEAR)

    return rescaled_image


def load_lama_model(config_path, checkpoint_path):
    from omegaconf import OmegaConf
    with open(config_path, 'r') as f:
        train_config = OmegaConf.create(yaml.safe_load(f))

    train_config.training_model.predict_only = True
    train_config.visualizer.kind = 'noop'

    model = load_checkpoint(train_config, checkpoint_path, strict=False, map_location='cpu')
    model.freeze()
    if torch.cuda.is_available():
        device = PARAMS.cuda_device
    else:
        device = "cpu"
    model.to(device)
    return model


def inpaint_with_lama(model, image, mask, device='cuda'):
    if torch.cuda.is_available():
        device = PARAMS.cuda_device
    else:
        device = "cpu"
    torch.set_default_device(device)

    if image.ndim == 2:  # Si la imagen es de un solo canal (grises)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    image = np.transpose(image, (2, 0, 1))
    image = image.astype('float32') / 255
    mask = mask.astype('float32') / 255

    result = dict(image=image, mask=mask[None, ...])
    result['unpad_to_size'] = result['image'].shape[1:]
    result['image'] = pad_img_to_modulo(result['image'], mod=8)
    result['mask'] = pad_img_to_modulo(result['mask'], mod=8)
    batch = default_collate([result])

    with torch.no_grad():
        batch = move_to_device(batch, device)
        batch['mask'] = (batch['mask'] > 0) * 1
        batch = model(batch)
        cur_res = batch['inpainted'][0].permute(1, 2, 0).detach().cpu().numpy()
        unpad_to_size = batch.get('unpad_to_size', None)
        if unpad_to_size is not None:
            orig_height, orig_width = unpad_to_size
            cur_res = cur_res[:orig_height, :orig_width]
        cur_res = np.clip(cur_res * 255, 0, 255).astype('uint8')
        cur_res = cv2.cvtColor(cur_res, cv2.COLOR_RGB2BGR)
    return cur_res


def ceil_modulo(x, mod):
    if x % mod == 0:
        return x
    return (x // mod + 1) * mod


def pad_img_to_modulo(img, mod):
    channels, height, width = img.shape
    out_height = ceil_modulo(height, mod)
    out_width = ceil_modulo(width, mod)
    return np.pad(img, ((0, 0), (0, out_height - height), (0, out_width - width)), mode='symmetric')
