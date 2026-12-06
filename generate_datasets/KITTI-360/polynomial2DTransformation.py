import numpy as np


def normalizeParameters(inPoints):
    """
    calculate the parameters (scale and shift) to normalize:
    centroid is the origin
    RMS distance from the origin is sqrt(2)
    """
    points = np.copy(inPoints)
    N = points.shape[0]
    # Shift parameter
    shift = np.mean(points, axis=0)  # centroid of points (shift)
    points -= shift
    # Scale parameter
    scale = np.sqrt(2 * N) / np.sqrt(np.sum(np.linalg.norm(points) ** 2, axis=-1))
    points *= scale

    return scale, shift


class polyTransform:

    def __init__(self, degree=2, params=None, norm_params=None, denorm_params=None):
        if norm_params is None:
            norm_params = {'scale': 0.000794283707210824, 'shift': np.array([1610.30344084, 791.37259453])}
        if denorm_params is None:
            denorm_params = {'scale': 0.0007958847474680776, 'shift': np.array([1620.65253524, 794.3013632])}
        self.poly_degree = degree
        if params is None:
            params = np.array([[0.0403887675, 1.01170694, 0.0273826661, -0.0199113537, -0.0154059786, - 0.0904261683],
                               [-0.00488115998, -0.000827859989, 1.00331753, 0.00241521899, 0.000628798884, 0.0129568115]])
        self.poly_parameters = params
        self.norm_parameters = norm_params
        self.denorm_parameters = denorm_params

    def polynomialEq(self, x, y, params=None, vector=False):

        n = int((self.poly_degree+1)*(self.poly_degree+2)/2)
        if params is None:
            params = np.ones((2, n))

        ij = 0
        X = None
        Y = None

        for i in range(0, self.poly_degree+1):
            for j in range(0, i+1):
                if X is None:
                    X = params[0, ij] * x ** (i - j) * y ** j
                    Y = params[1, ij] * x ** (i - j) * y ** j
                else:
                    X = np.append(X, params[0, ij] * x ** (i - j) * y ** j, axis=1)
                    Y = np.append(Y, params[1, ij] * x ** (i - j) * y ** j, axis=1)
                ij += 1

        if vector:
            return X
        else:
            return np.sum(X, axis=1), np.sum(Y, axis=1)

    def normalizePoints(self, inPoints, scale=None, shift=None):
        points = np.array(inPoints)
        """
        normalize the points:
        centroid is the origin
        RMS distance from the origin is sqrt(2)
        """
        if scale is None:
            scale = self.norm_parameters['scale']
        if shift is None:
            shift = self.norm_parameters['shift']

        points -= shift
        points *= scale

        return points

    def denormalizePoints(self, points, scale=None, shift=None):
        if scale is None:
            scale = self.denorm_parameters['scale']
        if shift is None:
            shift = self.denorm_parameters['shift']

        points /= scale
        points += shift

        return points

    def inverseTransformation(self, inPoints):
        points = np.copy(inPoints)
        # Normalize points
        normPoints = self.normalizePoints(points)
        x = normPoints[:, 0].reshape(-1, 1)
        y = normPoints[:, 1].reshape(-1, 1)
        # Inverse polynomial transformation
        A = self.poly_parameters[0, :]
        B = self.poly_parameters[1, :]

        u, v = self.polynomialEq(x, y, params=self.poly_parameters)

        points = np.append(u.reshape(-1, 1), v.reshape(-1, 1), axis=1)
        points = self.denormalizePoints(points)

        return points

    def polynomialParameters(self, scr, dst):

        # Normalize dst points
        scale, shift = normalizeParameters(dst)
        self.denorm_parameters = {'scale': scale, 'shift': shift}
        dst_norm = self.normalizePoints(dst, scale=scale, shift=shift)

        # Normalize source points
        scale, shift = normalizeParameters(scr)
        self.norm_parameters = {'scale': scale, 'shift': shift}
        scr_norm = self.normalizePoints(scr, scale=scale, shift=shift)

        x = scr_norm[:, 0].reshape(-1, 1)
        y = scr_norm[:, 1].reshape(-1, 1)
        X = self.polynomialEq(x, y, vector=True)

        params = np.zeros((2, X.shape[1]))
        params[0, :] = np.linalg.lstsq(X, dst_norm[:, 0].reshape(-1, 1), rcond=None)[0].reshape(1, -1)
        params[1, :] = np.linalg.lstsq(X, dst_norm[:, 1].reshape(-1, 1), rcond=None)[0].reshape(1, -1)
        self.poly_parameters = params

        return params
