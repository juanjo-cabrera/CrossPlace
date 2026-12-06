from projections import *
import os
import matplotlib.pyplot as plt
import pickle


class SequenceStitcher:
    """Precomputes the per-sequence, per-camera stitching setup once (calibration,
    poses, fisheye->spherical projection geometry) so that stitching each frame only
    pays for image I/O plus the cheap cached remap/gather steps, instead of redoing
    the whole (expensive) geometry from scratch per frame.
    """

    def __init__(self, seq, kitti360Path, path_pose=os.path.join('calibration', 'calib_cam_to_pose.txt'),
                 sequence_name='2013_05_28_drive_%04d_sync', poly=None):
        self.kitti360Path = kitti360Path
        self.sequence = sequence_name % seq

        TrCamToPose = loadCalibrationCameraToPose(os.path.join(kitti360Path, path_pose))

        self.camera_2 = CameraFisheye(kitti360Path, self.sequence, 2)
        T2 = TrCamToPose['image_02']
        R2 = np.linalg.inv(T2[:3, :3])
        self.fish_2 = fisheye(calibration=self.camera_2, pose=np.round(R2))

        self.camera_3 = CameraFisheye(kitti360Path, self.sequence, 3)
        T3 = TrCamToPose['image_03']
        R3 = np.linalg.inv(T3[:3, :3])
        t = T3[:3, 3] - T2[:3, 3]
        T3[:3, 3] = t
        self.fish_3 = fisheye(calibration=self.camera_3, ref=False, pose=np.round(R3))

        self.view360 = dualSphericalStitching(transformation=poly) if poly is not None else dualSphericalStitching()

    def stitch_frame(self, frame):
        frame_2 = self.camera_2.frames[frame]
        image_file_2 = os.path.join(self.kitti360Path, 'data_2d_raw', self.sequence, 'image_02',
                                     'data_rgb', '%010d.png' % frame_2)
        self.camera_2.image = cv2.imread(image_file_2)
        sphericalIm_2 = spherical()
        self.fish_2.spherical_backward(sphericalIm_2)

        frame_3 = self.camera_3.frames[frame]
        image_file_3 = os.path.join(self.kitti360Path, 'data_2d_raw', self.sequence, 'image_03',
                                     'data_rgb', '%010d.png' % frame_3)
        self.camera_3.image = cv2.imread(image_file_3)
        sphericalIm_3 = spherical()
        self.fish_3.spherical_backward(sphericalIm_3)

        image3black = sphericalIm_3.equirectangular_image.copy()
        image2black = sphericalIm_2.equirectangular_image.copy()

        image3black[:, 2048 + 200: -200] = np.zeros((2048, 2048 - 400, 3))
        image2black[:, 200: 2048 - 200] = np.zeros((2048, 2048 - 400, 3))

        image3black[:, 400: 5890 - 4096] = np.zeros((2048, 5890 - 4096 - 400, 3))
        image2black[:, 2150: 3696] = np.zeros((2048, 3696 - 2150, 3))

        image3 = self.view360.alignment(image2black, image3black, sphericalIm_3.equirectangular_image).astype(np.uint8)
        image2 = sphericalIm_2.equirectangular_image

        image360 = self.view360.blending(image2, image3)

        return image360


def generation360kitti(seq, frame, kitti360Path, path_pose=os.path.join('calibration', 'calib_cam_to_pose.txt'),
                       sequence_name='2013_05_28_drive_%04d_sync', poly=None):
    # Thin single-frame wrapper. Callers stitching many frames from the same sequence
    # (e.g. generate2D_360depth.py) should build a SequenceStitcher once and call
    # stitch_frame() per frame instead, to actually get the caching benefit.
    stitcher = SequenceStitcher(seq, kitti360Path, path_pose, sequence_name, poly)
    return stitcher.stitch_frame(frame)
