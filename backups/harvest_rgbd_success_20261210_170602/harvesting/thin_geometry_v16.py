import numpy as np
from scipy.optimize import least_squares


def fit_thin_capsule(xyz, padding=0.001):

    xyz = np.asarray(xyz,float)

    if len(xyz)<12:
        return None

    center = xyz.mean(axis=0)

    X = xyz-center

    values,vectors = np.linalg.eigh(
        X.T@X/len(X)
    )

    axis = vectors[:,2]
    u = vectors[:,0]
    v = vectors[:,1]

    t = X@axis

    if np.ptp(t)<0.005:
        return None

    # Project onto the cross section.

    xy = np.column_stack([
        X@u,
        X@v
    ])

    radius0 = max(
        np.median(
            np.linalg.norm(xy,axis=1)
        ),
        0.0005
    )

    bound = max(
        np.ptp(xy,axis=0).max(),
        0.001
    )

    def residual(z):

        c = z[:2]
        radius = z[2]

        return (
            np.linalg.norm(
                xy-c,axis=1
            )-radius
        )

    result = least_squares(
        residual,
        [0,0,radius0],
        bounds=(
            [-bound,-bound,0.0001],
            [bound,bound,max(bound*3,radius0*2)]
        ),
        loss="soft_l1",
        f_scale=0.001,
        max_nfev=100
    )

    if not result.success:
        return None

    shift = result.x[0]*u+result.x[1]*v

    corrected = center+shift

    a = corrected+axis*t.min()
    b = corrected+axis*t.max()

    radial = np.linalg.norm(
        xy-result.x[:2],
        axis=1
    )

    radius = float(
        radial.max()+padding
    )

    # Full observed point coverage.

    assert np.all(radial<=radius)

    angles = np.arctan2(
        xy[:,1]-result.x[1],
        xy[:,0]-result.x[0]
    )

    sectors = np.unique(
        np.floor(
            (angles+np.pi)/(2*np.pi)*8
        ).astype(int)%8
    )

    return {
        "a":a,
        "b":b,
        "radius":radius,
        "fitted_radius":float(result.x[2]),
        "rmse":float(
            np.sqrt(
                np.mean(
                    residual(result.x)**2
                )
            )
        ),
        "angular_sectors":len(sectors),
        "points":len(xyz)
    }
