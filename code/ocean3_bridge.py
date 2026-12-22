"""Read-only bridge to the Ocean3 toolkit (D:\\OceanSimple\\Ocean3).

Only public interfaces are called. Large global fields are fetched once through
the interfaces and cached under our own DATA directory; per-tile crops are pure
numpy slicing of those cached fields.
"""
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, r"D:\OceanSimple")
os.environ.setdefault("MPLBACKEND", "Agg")

from Ocean3.dataserver import Gravity, NoaaMulti, Products, CrustModel, Sediment  # noqa: E402
from Ocean3.utils.longwave import SandwellLongwave  # noqa: E402
from skimage import transform as sktransform  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)  # Ocean3.utils.ptr forces TkAgg at import; we plot headless

import config as C  # noqa: E402

GRAV_LAT = (80.0, -80.0)
GRAV_LON = (-180.0, 180.0)


class CachedCrust(CrustModel):
    """CrustModel reloads two ~600k-value text files per instantiation; cache them."""

    _rho = None
    _bnds = None

    def __init__(self, lat_up, lat_down, lon_left, lon_right):
        self.lat_up, self.lat_down = lat_up, lat_down
        self.lon_left, self.lon_right = lon_left, lon_right
        if CachedCrust._rho is None:
            base = r"D:\OceanSimple\Ocean3\dataserver\crust"
            CachedCrust._rho = np.loadtxt(base + "/crust1.rho").reshape((180, 360, 9))
            CachedCrust._bnds = np.loadtxt(base + "/crust1.bnds").reshape((180, 360, 9))
        self.rho_matrix = CachedCrust._rho
        self.brs_matrix = CachedCrust._bnds


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def tile_km(bbox):
    lat_up, lat_down, lon_left, lon_right = bbox
    clat = 0.5 * (lat_up + lat_down)
    return haversine_km(lat_up, lon_left, lat_down, lon_left), haversine_km(clat, lon_left, clat, lon_right)


def global_gravity():
    """One interface call per channel; cached as float32 (row 0 = 80N, cell centres)."""
    out = {}
    for key in ("faa", "vgg"):
        path = os.path.join(C.DATA, "blocks", f"gravity_{key}.npy")
        if os.path.exists(path):
            out[key] = np.load(path, mmap_mode="r")
        else:
            g = Gravity(*GRAV_LAT, *GRAV_LON, dtype="swot").gravity(key).astype(np.float32)
            np.save(path, g)
            out[key] = g
    return out


def blocks_for_bbox(bbox):
    lat_up, lat_down, lon_left, lon_right = bbox
    keys = []
    for lat0 in range(int(np.floor(lat_down / 10) * 10), int(np.ceil(lat_up / 10) * 10), 10):
        for lon0 in range(int(np.floor(lon_left / 10) * 10), int(np.ceil(lon_right / 10) * 10), 10):
            keys.append((lon0, lat0))
    return keys


def multibeam_blocks(keys=None):
    """NoaaMulti 1-arc-min block averages for 10x10 deg tiles, cached."""
    if keys is None:
        keys = [(lon0, lat0) for lat0 in range(-90, 90, 10) for lon0 in range(-180, 180, 10)]
    paths = {}
    for lon0, lat0 in keys:
        path = os.path.join(C.DATA, "blocks", f"mb_{lon0}_{lat0}.npy")
        paths[(lon0, lat0)] = path
        if not os.path.exists(path):
            mb = NoaaMulti(lat0 + 10, lat0, lon0, lon0 + 10, step=1 / 60).fetch()
            np.save(path, mb.astype(np.float32))
    return paths


def assemble_multibeam(paths):
    grid = np.full((10800, 21600), np.nan, np.float32)
    for (lon0, lat0), path in paths.items():
        r = (90 - lat0 - 10) * 60
        c = (lon0 + 180) * 60
        grid[r:r + 600, c:c + 600] = np.load(path)
    return grid


def gravity_slice(gfields, bbox):
    lat_up, lat_down, lon_left, lon_right = bbox
    r0 = round((GRAV_LAT[0] - lat_up) * 60)
    c0 = round((lon_left - GRAV_LON[0]) * 60)
    n = round((lat_up - lat_down) * 60)
    m = round((lon_right - lon_left) * 60)
    return {k: np.asarray(v[r0:r0 + n, c0:c0 + m], np.float32) for k, v in gfields.items()}


def multibeam_slice(mb_global, bbox):
    lat_up, lat_down, lon_left, lon_right = bbox
    r0 = round((90 - lat_up) * 60)
    c0 = round((lon_left + 180) * 60)
    n = round((lat_up - lat_down) * 60)
    m = round((lon_right - lon_left) * 60)
    return mb_global[r0:r0 + n, c0:c0 + m].copy()


def bandpass(grid, km_r, km_c, half_gain_km=C.BP_HALF_GAIN_KM):
    """Difference of two Sandwell-type Gaussian spectra: half-gain at 15 and 160 km."""
    f = _freq_km(grid.shape, km_r, km_c)
    lo, hi = half_gain_km
    l_lo, l_hi = lo / 5.33, hi / 5.33
    w = np.exp(-2 * (np.pi * f * l_lo) ** 2) - np.exp(-2 * (np.pi * f * l_hi) ** 2)
    return np.fft.ifft2(np.fft.fft2(grid) * w).real.astype(np.float32)


def _freq_km(shape, km_r, km_c):
    ii = np.fft.fftfreq(shape[0]) * shape[0]
    jj = np.fft.fftfreq(shape[1]) * shape[1]
    return np.sqrt((ii / km_r)[:, None] ** 2 + (jj / km_c)[None, :] ** 2)


def longwave(grid, km_r, km_c, l_km=C.LONGWAVE_L_KM):
    model = SandwellLongwave(l_km)
    if np.isnan(grid).any():
        return model.fit_transform_sparse_safety(grid, km_r, km_c).astype(np.float32)
    return model.fit_transform(grid, km_r, km_c).astype(np.float32)


def crustal_density(bbox, target):
    """Thickness-weighted mean density of the sediment+crust column (CRUST1.0 layers 2-7)."""
    cm = CachedCrust(*bbox)
    b = [cm.layer(layer_number=i) for i in range(2, 9)]
    rho = [cm.rho(layer_number=i) for i in range(2, 8)]
    th = [b[i] - b[i + 1] for i in range(6)]
    tot = sum(th)
    w = sum(t * r for t, r in zip(th, rho)) / np.where(tot > 0, tot, 1.0)
    w = np.where(tot > 0, w, np.nan) * 1000.0
    return sktransform.resize(w, target, order=3, preserve_range=True).astype(np.float32)


def sediment_thickness(bbox, target):
    return Sediment(*bbox).format_sediment(target).astype(np.float32)


def gebco_tile(bbox, target):
    return Products("gebco").format_bathymetry(*bbox, target).astype(np.float32)


def clean_labels(mb, gebco, confidence=5.0):
    """Screen multibeam against GEBCO with a 5-sigma residual rule (per tile)."""
    mask = np.isfinite(mb) & np.isfinite(gebco)
    if mask.sum() < 10:
        return mb
    resid = mb[mask] - gebco[mask]
    thr = confidence * np.sqrt(np.mean(resid ** 2))
    bad = mask & (np.abs(mb - gebco) > thr)
    out = mb.copy()
    out[bad] = np.nan
    return out


def fill_nan_nearest(grid):
    """GlobSed has no-data holes; fill them from the nearest valid cell."""
    if not np.isnan(grid).any():
        return grid
    idx = ndimage.distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True)
    return grid[tuple(idx)]


def build_features(bbox, gfields, mb_global, target=(C.GRID, C.GRID)):
    """Return (x[6,H,W] raw physical units, y multibeam, gebco, ocean mask)."""
    km_r, km_c = tile_km(bbox)
    g = gravity_slice(gfields, bbox)
    mb = multibeam_slice(mb_global, bbox)
    geb = gebco_tile(bbox, target)
    mb = clean_labels(mb, geb)
    ocean = np.isfinite(geb) & (geb < 0)
    geb_ocean = np.where(ocean, geb, np.nan)
    feats = {
        "faa": g["faa"],
        "faa_bp": bandpass(g["faa"], km_r, km_c),
        "vgg_bp": bandpass(g["vgg"], km_r, km_c),
        "rho_c": crustal_density(bbox, target),
        "sed": fill_nan_nearest(sediment_thickness(bbox, target)),
        "longwave": longwave(geb_ocean, km_r, km_c),
    }
    x = np.stack([feats[c] for c in C.CHANNELS], axis=0)
    y = np.where(ocean, mb, np.nan).astype(np.float32)
    return x, y, geb, ocean