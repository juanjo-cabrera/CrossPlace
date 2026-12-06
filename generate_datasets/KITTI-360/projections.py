import numpy as np

from project import *
import cv2
from scipy.spatial.transform import Rotation as R
from polynomial2DTransformation import polyTransform
import matplotlib.pyplot as plt


def equirectangularBackward(x, y, factor=False):
    longitude = x * np.pi
    latitude = y * np.pi / 2

    if type(factor) != bool:
        longitude = longitude

    Xs = np.cos(latitude) * np.cos(longitude)
    Ys = np.cos(latitude) * np.sin(longitude)
    Zs = np.sin(latitude)

    return Xs, Ys, Zs


def rampFunction(l, r, n):
    out = np.zeros((l.shape[0], n, 3), dtype=np.uint8)
    for c in range(0, n):
        a1 = c / n
        a2 = ((n - c) / n)
        ll = r[:, c, :] * a1
        rr = l[:, c, :] * a2
        out[:, c, :] = ll.astype('uint8')+ rr.astype('uint8')

    return out.astype('uint8')


class fisheye:
    def __init__(self, projection='Mei', correction=False, calibration=[], ref=True, pose=[]):
        self.projection = projection
        self.calibration = calibration
        self.correction = correction
        # Cache of the backward-projection lookup (x, y, valid_mask): depends only on
        # self.pose and self.calibration.fi/width/height, never on the per-frame image,
        # so it is computed once per instance instead of on every spherical_backward call.
        self._backward_cache = None
        if ref and type(pose) == list:
            self.pose = pose = R.from_euler("ZYX", [90, 180, 90], degrees=True).as_matrix()
        elif not ref and type(pose) == list:
            self.pose = pose = R.from_euler("ZYX", [90, 0, -90], degrees=True).as_matrix()
        elif not ref and type(pose) != list:
            tmp = R.from_euler("ZYX", [0, 0, 180], degrees=True).as_matrix()
            if pose.shape[1] == 3:
                pose = np.matmul(pose, tmp)
            else:
                T_tmp = pose.copy()
                T_tmp[:3, :3] = tmp
                T_tmp[:3, 3] = [0, 0, 0]
                pose = np.matmul(pose, T_tmp)
            self.pose = pose
        else:
            self.pose = pose

    def unitSphere_backward(self, Xs, Ys, Zs):

        Ps = np.stack((Xs, Ys, Zs), axis=-1).reshape(-1, 3)
        T = self.pose
        if T.shape[1] == 4:
            Ps = np.dot(Ps, T[:3, :3]) + T[:3, 3]
        else:
            Ps = np.dot(Ps, T)

        if self.projection == 'Mei':
            x, y, _ = self.calibration.cam2image(Ps.T)

        return x, y

    def spherical_backward(self, outputIm):
        """
        Converts a fisheye image into an spherical image
        outputIm:  spherical class
        Returns:

        """
        width = outputIm.equirectangular_width
        height = outputIm.equirectangular_height

        if self._backward_cache is None or self._backward_cache[0] != (width, height):
            u, v = np.meshgrid(np.arange(width), np.arange(height))

            un, vn = outputIm.normalization(u, v)

            Xs, Ys, Zs = equirectangularBackward(un, vn, self.correction)

            x, y = self.unitSphere_backward(Xs, Ys, Zs)

            x = x.reshape(height, width)
            y = y.reshape(height, width)

            # Check limits
            valid_mask = (0 <= x) & (x < self.calibration.width) & (0 <= y) & (y < self.calibration.height)

            x = x.astype(int)
            y = y.astype(int)

            self._backward_cache = ((width, height), x, y, valid_mask)

        _, x, y, valid_mask = self._backward_cache
        outputIm.equirectangular_image[valid_mask] = self.calibration.image[y[valid_mask], x[valid_mask]]

        return outputIm


class spherical:

    def __init__(self, width=4096, height=2048, center=(4096 / 2, 2048 / 2)):
        self.equirectangular_width = width
        self.equirectangular_height = height
        self.equirectangular_center = center
        self.equirectangular_image = np.zeros((height, width, 3), dtype=np.uint8)

    def normalization(self, u, v):
        ay = self.equirectangular_height / 2  # vertical scale factor
        ax = self.equirectangular_width / 2  # horizontal scale factor

        x = u / ax - 1
        y = v / ay - 1

        return x, -y


def getMatchPoints(I, J):
    from skimage.feature import ORB, match_descriptors, plot_matches, SIFT

    img1 = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    img2 = cv2.cvtColor(J, cv2.COLOR_BGR2GRAY)

    # Search matching feature points
    detector_extractor1 = ORB(n_keypoints=10000)
    detector_extractor2 = ORB(n_keypoints=10000)
    detector_extractor1.detect_and_extract(img1)
    detector_extractor2.detect_and_extract(img2)
    matches = match_descriptors(detector_extractor1.descriptors, detector_extractor2.descriptors,
                                metric='hamming', max_ratio=0.8)
    src = detector_extractor1.keypoints[matches[:, 0]]
    dst = detector_extractor2.keypoints[matches[:, 1]]

    # Remove possible false positives based on pixel distance
    yy = src[:, 0] - dst[:, 0]
    xx = src[:, 1] - dst[:, 1]
    dist = np.sqrt(xx**2 + yy**2)
    src_filt = src[dist < 100, :]
    dst_filt = dst[dist < 100, :]

    return src_filt, dst_filt


class dualSphericalStitching:

    def __init__(self, transformationType='poly', blendingMethod='ramp', transformation=None):
        self.transformationType = transformationType
        self.blendingMethod = blendingMethod
        self.transformation = transformation
        # Cache of the (map_x, map_y) remap grid for self.transformation: the transform
        # is a fixed per-camera-rig calibration constant, so the grid only needs to be
        # evaluated once instead of on every alignment() call (skimage.transform.warp
        # re-evaluates it, per channel, on every call -- this is the dominant per-frame
        # cost of the whole stitching pipeline, see plan/profiling notes).
        self._remap_cache = None

    @staticmethod
    def _compute_remap_grid(h, w, transformation):
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        dest_coords = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
        src_coords = transformation.inverseTransformation(dest_coords)
        map_x = src_coords[:, 0].reshape(h, w).astype(np.float32)
        map_y = src_coords[:, 1].reshape(h, w).astype(np.float32)
        return map_x, map_y

    def alignment(self, I, J, Jout):
        h, w = I.shape[:2]

        if self.transformation is None:
            # No fixed calibration transform available: re-discover it from ORB feature
            # matches every call. The fit is different every time (it depends on this
            # frame's images), so the remap grid must NOT be cached here -- always
            # recompute it fresh for this one-off transform.
            src, dst = getMatchPoints(I, J)

            if self.transformationType == 'poly':
                tform2D = polyTransform()
                tform2D.polynomialParameters(src[:, [1, 0]], dst[:, [1, 0]])
                map_x, map_y = self._compute_remap_grid(h, w, tform2D)
        else:
            # Fixed per-camera-rig transform (e.g. loaded from tform2D_T1.pkl): identical
            # across every frame, so the remap grid is computed once and reused.
            if self._remap_cache is None or self._remap_cache[0] != (h, w):
                map_x, map_y = self._compute_remap_grid(h, w, self.transformation)
                self._remap_cache = ((h, w), map_x, map_y)
            _, map_x, map_y = self._remap_cache

        imwarpJ = cv2.remap(Jout, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return imwarpJ.astype(np.uint8)

    def blending(self, I, imwarpJ, n=100):

        image = np.zeros_like(I)
        x = int(I.shape[0])
        image[:, :int(x - n / 2), :] = imwarpJ[:, :int(x - n / 2), :]
        image[:, int(x + n / 2):, :] = I[:, int(x + n / 2):, :]

        # overlap
        l = imwarpJ[:, int(x - n / 2): int(x + n / 2), :]
        r = I[:, int(x - n / 2): int(x + n / 2), :]
        image[:, int(x - n / 2): int(x + n / 2), :] = rampFunction(l, r, n)

        return image.astype(np.uint8)
