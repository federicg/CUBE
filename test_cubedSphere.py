"""End-to-end test: runs cubedSphere.py, unmodified, on a small synthetic DEM."""

import runpy
from pathlib import Path

import matplotlib
import meshio
import netCDF4
import numpy as np
import pytest

matplotlib.use("Agg")

SCRIPT = Path(__file__).with_name("cubedSphere.py")
HILL_LON, HILL_LAT = -85.0, 75.0  # inside the default crop of the script


def write_dem(path, res=0.25):
    """Global DEM, same layout as GTOPO_DEM_30s.nc: one hill on flat land."""
    lon = np.arange(-180 + res / 2, 180, res)
    lat = np.arange(-90 + res / 2, 90, res)
    LON, LAT = np.meshgrid(lon, lat)
    z = 3000 * np.exp(
        -(((LON - HILL_LON) / 4) ** 2) - ((LAT - HILL_LAT) / 2) ** 2
    )
    with netCDF4.Dataset(path, "w") as dem:
        dem.createDimension("lat", lat.size)
        dem.createDimension("lon", lon.size)
        dem.createVariable("lat", "f8", ("lat",))[:] = lat
        dem.createVariable("lon", "f8", ("lon",))[:] = lon
        dem.createVariable("z", "i2", ("lat", "lon"))[:] = z.astype("i2")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the script once; return its variables and the two output meshes."""
    folder = tmp_path_factory.mktemp("cube")
    write_dem(folder / "GTOPO_DEM_30s.nc")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(folder)
        script = runpy.run_path(str(SCRIPT))
    cube = meshio.read(folder / "mesh_final_cube.mesh")
    lonlat = meshio.read(folder / "mesh_final.mesh")
    return script, cube, lonlat


def triangle_areas(mesh):
    p = mesh.points[mesh.cells_dict["triangle"]]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return 0.5 * np.linalg.norm(normal, axis=1)


def test_mesh_lies_on_cube_and_covers_crop(run):
    script, cube, lonlat = run
    np.testing.assert_allclose(np.abs(cube.points).max(axis=1), 1.0)

    lon, lat = lonlat.points[:, 0], lonlat.points[:, 1]
    lon_crop, lat_crop = script["lon_crop_extent"], script["lat_crop_extent"]
    np.testing.assert_allclose([lon.min(), lon.max()], lon_crop, atol=1e-6)
    np.testing.assert_allclose([lat.min(), lat.max()], lat_crop, atol=1e-6)

    # The default crop (lat 60 to 90) is a circular sector on the top face
    radius = 1 / np.tan(np.radians(lat_crop[0]))
    sector = 0.5 * radius**2 * np.radians(lon_crop[1] - lon_crop[0])
    assert triangle_areas(cube).sum() == pytest.approx(sector, rel=1e-3)


def test_mesh_is_refined_on_the_hill(run):
    _, cube, lonlat = run
    size = np.sqrt(triangle_areas(cube))
    centre = lonlat.points[lonlat.cells_dict["triangle"]].mean(axis=1)
    dist2 = ((centre[:, 0] - HILL_LON) / 4) ** 2 + (
        (centre[:, 1] - HILL_LAT) / 2
    ) ** 2
    on_hill, flat = size[dist2 < 2], size[dist2 > 12]
    assert np.median(flat) > 3 * np.median(on_hill)


@pytest.mark.parametrize(
    "face, lon0, lat0",
    [(0, 0, 0), (1, 90, 0), (2, 180, 0), (3, -90, 0), (4, 30, 70), (5, 30, -70)],
)
def test_projection_round_trip(run, face, lon0, lat0):
    """lon/lat -> cube face -> lon/lat gives back the same points."""
    script, _, _ = run
    lon = lon0 + np.array([-20.0, -5.0, 10.0, 25.0])
    lat = lat0 + np.array([-10.0, 5.0, 15.0, -5.0])
    x, y = script["Sphere2Cube"](lon, lat, None, None, face)
    X, Y, Z = script["Local2Global"](x, y, face)
    lat_back, lon_back = script["XYZ2LonLat"](X, Y, Z, [-180, 180])
    np.testing.assert_allclose(lat_back, lat)
    np.testing.assert_allclose((lon_back - lon + 180) % 360, 180)
    np.testing.assert_allclose(script["Global2Local"](X, Y, Z, face), [x, y])


def face_mesh(script, face, n=8, half=0.6):
    """Structured triangle mesh of part of one cube face (avoiding x=y=0)."""
    s = np.linspace(-half, half, n) + 0.013
    x, y = (v.ravel() for v in np.meshgrid(s, s))
    nodes = np.column_stack(script["Local2Global"](x, y, face))
    ij = np.arange(n * n).reshape(n, n)
    a, b, c, d = ij[:-1, :-1], ij[:-1, 1:], ij[1:, :-1], ij[1:, 1:]
    tri = np.vstack([np.column_stack([a.ravel(), b.ravel(), d.ravel()]),
                     np.column_stack([a.ravel(), d.ravel(), c.ravel()])])
    return nodes, tri


@pytest.mark.parametrize("face", range(6))
def test_estimator_vanishes_for_linear_topography(run, face):
    """z = c1 x + c2 y on a cube face is reproduced exactly by P1 elements,
    so the estimated H1-seminorm error must vanish. The exact gradient is
    computed independently, by finite differences in latitude/longitude."""
    script, _, _ = run
    R, c = np.sqrt(3.0), np.array([0.7, -0.4])

    def z(lat, lon):
        x, y = script["Sphere2Cube"](
            np.atleast_1d(lon), np.atleast_1d(lat), None, None, face)
        return c[0] * x + c[1] * y

    h = 1e-5  # degrees

    def d_lat(pts, method=None):
        lat, lon = pts
        dz = (z(lat + h, lon) - z(lat - h, lon)) / np.radians(2 * h)
        return dz / R

    def d_lon(pts, method=None):
        lat, lon = pts
        dz = (z(lat, lon + h) - z(lat, lon - h)) / np.radians(2 * h)
        return dz / (R * np.cos(np.radians(lat)))

    nodes, tri = face_mesh(script, face)
    eta = script["compute_H1_seminorm_error"](
        nodes, tri, lambda pts, method=None: z(*pts), d_lat, d_lon,
        [-180, 180])
    assert eta < 1e-6
