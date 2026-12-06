#!/usr/bin/env python3

"""Cut a 96 mm cube around every lesion in data/lesions.csv.

A cube is what the course trains on: a fixed-size piece of the scan, centred on the
lesion, so that a model never has to see a whole 512x512x220 study and never has to
care where in the body the lesion sits. Every cube has the same size and the same
voxel size, which is what lets cubes cut from scans taken at different resolutions
go into the same network.

Three things happen between the DICOM files and the cube:

    Hounsfield units  A CT file stores plain integers whose meaning depends on the
                      scanner. Two numbers in each slice header rescale them into
                      Hounsfield units (HU), where air is -1000 and water is 0, so
                      the same tissue has the same number in every scan. The result
                      is clipped to [-1024, 3071], the range a CT reports: below
                      -1024 a scanner writes -2000, -2048 or -3024 into the corners of
                      its field, outside the body, and above 3071 there is only metal
                      or noise. Clipping keeps every cube on one scale.

    1 mm voxels       Scans here take a slice every 0.6 to 5 mm and a pixel is 0.46
                      to 0.9 mm wide, so the raw grid is uneven and differs from
                      scan to scan. The cube is resampled onto a 1 mm grid by linear
                      interpolation: coarse enough to stay cheap, fine enough to keep
                      a 3 mm lesion visible.

    padding           Where the box reaches past the last slice or past the edge of
                      the picture, the missing space is filled with air (-1024 HU)
                      and the number of voxel layers filled is written to cubes.csv,
                      so a student can drop those cubes or keep them knowingly.

One .npy file is written per lesion: int16 Hounsfield units, shape [96, 96, 96],
axes [depth, row, column], 1 mm per voxel. The lesion centre falls between voxels
47 and 48 of each axis. Prone scans are turned 180 degrees in plane, so every cube
has the same anatomical directions as a supine scan.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

# the size the course agreed on: 48 mm either side of the lesion
CUBE_MM = 96.0

# the voxel size every cube is resampled to
VOXEL_MM = 1.0

# voxels per side, so CUBE_SIZE * VOXEL_MM == CUBE_MM
CUBE_SIZE = 96

# what the padding is filled with: below lung, inside the range a CT stores
AIR_HU = -1024

# the top of the range a CT reports; above it there is metal, noise or a scanner bug
MAX_HU = 3071

# the order of the columns in cubes.csv
CUBE_COLUMNS = [
    "lesion_id", "cube_file", "scan_id",
    "pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm",
    "hu_min", "hu_max",
]

# =============================================================================
# the scan in memory: every slice of one series, in Hounsfield units
# =============================================================================


@dataclass(slots=True)
class Volume:
    """One CT scan, read into memory as Hounsfield units.

    `hu` is indexed [depth, row, column]: `hu[k]` is one 512x512 picture, `hu[k][y, x]`
    is one voxel, x counting columns from the left of the picture and y rows from the
    top. Depth is the third coordinate of `ImagePositionPatient`, the position along
    the body.
    """
    scan_id: str                # e.g. "1.3.6.1.4.1.14519...": the series, and its folder name
    pixel_spacing_mm: float     # e.g. 0.703: millimetres per pixel, the same down and across
    depths_mm: np.ndarray       # e.g. array([-245.0, -242.5, ...]): depth of each picture, ascending
    hu: np.ndarray              # e.g. shape (220, 512, 512), int16: the pixels, in Hounsfield units


def read_index(index_path: Path) -> dict[str, dict]:
    with open(index_path, encoding="utf-8") as handle:
        return json.load(handle)


def load_volume(scan_path: Path) -> Volume:
    """Read every slice of one scan and convert it to Hounsfield units.

    The whole scan is read although one cube needs only 96 mm of it, because a scan
    holds two or three lesions and their cubes overlap; reading the scan once costs
    about two seconds and saves three passes over the same files.

    The values are clipped to [-1024, 3071]. A scanner writes values far below air
    into the corners of its circular field, outside the body (GE -2000 and -3024,
    Siemens -2048), and values above 3071 are metal or noise. Clipping makes all air
    one number, which is also what the padding uses; without it a cube's corners
    would be darker than the air the cut invented around them.

    The files are sorted by depth rather than by name: the filenames are in depth
    order in none of the 1,018 scans in this archive. Two files occasionally sit at
    the same depth; in LIDC-IDRI-0085 and -0146 that is the seam of two acquisitions
    stitched into one series, and the tie-break below is arbitrary on purpose, so the
    same file is kept on every machine.
    """
    with os.scandir(scan_path) as entries:
        names = [entry.path for entry in entries if entry.name.endswith(".dcm")]

    pictures = []
    spacing_mm = 0.0
    for name in names:
        slice_header = pydicom.dcmread(name)

        # the stored values are integers the scanner chose; these two numbers turn
        # them into Hounsfield units, where air is -1000 and water is 0
        slope = float(slice_header.get("RescaleSlope", 1))
        intercept = float(slice_header.get("RescaleIntercept", 0))
        hu = slice_header.pixel_array.astype(np.float32) * slope + intercept
        hu = np.clip(hu, AIR_HU, MAX_HU)

        assert hu.shape == (512, 512), f"{name}: not a 512x512 slice"

        # the cut moves the same distance down and across, so it needs square pixels
        assert abs(float(slice_header.PixelSpacing[0]) - float(slice_header.PixelSpacing[1])) <= 1e-6, f"{name}: pixels are not square"

        # the same in every slice of a scan; the lesion table already checks that it
        # is the same down and across
        spacing_mm = float(slice_header.PixelSpacing[0])
        pictures.append((
            round(float(slice_header.ImagePositionPatient[2]), 4),
            int(slice_header.get("InstanceNumber", -1)),
            name,
            np.round(hu).astype(np.int16),
        ))

    pictures.sort(key=lambda picture: (picture[0], picture[1], picture[2]))
    unique = []
    for picture in pictures:
        if unique and picture[0] == unique[-1][0]:
            continue
        unique.append(picture)

    assert len(unique) >= 2, f"{scan_path}: a stack of {len(unique)} slice cannot be cut into a cube"

    return Volume(
        scan_id=scan_path.name,
        pixel_spacing_mm=spacing_mm,
        depths_mm=np.array([picture[0] for picture in unique]),
        hu=np.stack([picture[3] for picture in unique]),
    )


# =============================================================================
# one lesion's cube: resample onto a 1 mm grid, pad with air, turn if prone
# =============================================================================


@dataclass(slots=True)
class Lesion:
    """One row of data/lesions.csv, reduced to what the cut needs."""
    lesion_id: str      # e.g. "LIDC-IDRI-0001_s1_l01"
    x_px: float         # e.g. 315.99: column of the centre, from the left edge of the picture
    y_px: float         # e.g. 366.77: row of the centre, from the top edge
    z_mm: float         # e.g. -115.81: depth of the centre, the DICOM patient coordinate
    is_prone: int       # 1 when the patient lay face down, so the picture is turned 180 degrees


@dataclass(slots=True)
class Cube:
    """One finished cube, and the record of how much of it had to be invented."""
    lesion_id: str          # e.g. "LIDC-IDRI-0001_s1_l01"
    hu: np.ndarray          # e.g. shape (96, 96, 96), int16
    pad_z_low_mm: float     # e.g. 0.0: whole voxel layers of air added below the lesion, towards the feet
    pad_z_high_mm: float    # e.g. 12.0: layers added above it, towards the head
    pad_in_plane_mm: float  # e.g. 0.0: the worst of the four picture edges, not their sum


def outside_picture(positions: np.ndarray, last: int) -> np.ndarray:
    """True where a position falls outside the pixels of a picture.

    Pixel centres run from 0 to `last`, so a position at 511.2 on a 512-pixel
    picture sits past the last pixel centre and has nothing to average. The cut and
    the padding count both use this one test, so they cannot disagree about which
    voxels were invented.
    """
    return (positions < 0) | (positions > last)


def sample_picture(picture: np.ndarray, x_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
    """Look up 96x96 positions in one picture, interpolating between the pixels.

    A position falls between pixels rather than on one, so each value is a weighted
    average of its four neighbours: a position at 10.25 across and 20.5 down is
    built from the pixels at (10, 20), (11, 20), (10, 21) and (11, 21), weighted by
    how close it is to each, i.e. 0.75 and 0.25 across, 0.5 and 0.5 down.

    Positions outside the picture have nothing to average, so they are filled with
    air and counted as padding by the caller.
    """
    x0 = np.clip(np.floor(x_src).astype(int), 0, picture.shape[1] - 2)
    y0 = np.clip(np.floor(y_src).astype(int), 0, picture.shape[0] - 2)
    x1 = x0 + 1
    y1 = y0 + 1

    # how far each position sits past its lower neighbour, in [0, 1]
    fx = np.clip(x_src - x0, 0.0, 1.0)[None, :]
    fy = np.clip(y_src - y0, 0.0, 1.0)[:, None]

    top = picture[y0[:, None], x0[None, :]] * (1 - fx) + picture[y0[:, None], x1[None, :]] * fx
    bottom = picture[y1[:, None], x0[None, :]] * (1 - fx) + picture[y1[:, None], x1[None, :]] * fx
    sampled = top * (1 - fy) + bottom * fy

    outside_x = outside_picture(x_src, picture.shape[1] - 1)
    outside_y = outside_picture(y_src, picture.shape[0] - 1)
    sampled[:, outside_x] = AIR_HU
    sampled[outside_y, :] = AIR_HU
    return sampled


def cut_cube(volume: Volume, lesion: Lesion) -> Cube:
    """Cut the 96 mm cube around one lesion out of the scan.

    The target grid is fixed: voxel k of each axis sits at (k - 47.5) mm from the
    lesion, so the box runs from -48 mm to +48 mm and the lesion falls between the
    two middle voxels. Those offsets are converted back into the scan's own units,
    pixels across and slices along the body, and every voxel of the cube is read
    there. Between two slices the value is a weighted average of them, which is what
    gives a stack taken every 2.5 mm a continuous 1 mm cube rather than one made of
    2.5 mm steps.

    The padding is counted from the layers that were actually replaced by air, not
    measured against the edge of the box: a voxel layer is exactly 1 mm, so the
    count is exact where a millimetre comparison could hide one.
    """
    offsets_mm = (np.arange(CUBE_SIZE) - (CUBE_SIZE - 1) / 2) * VOXEL_MM

    x_src = lesion.x_px + offsets_mm / volume.pixel_spacing_mm
    y_src = lesion.y_px + offsets_mm / volume.pixel_spacing_mm
    z_target = lesion.z_mm + offsets_mm

    # for each target depth, the two slices that bracket it, and how far past the
    # lower one it sits (0 means "on it", 1 means "on the upper one")
    upper = np.clip(np.searchsorted(volume.depths_mm, z_target), 1, len(volume.depths_mm) - 1)
    lower = upper - 1
    span = volume.depths_mm[upper] - volume.depths_mm[lower]
    weight = np.clip((z_target - volume.depths_mm[lower]) / span, 0.0, 1.0)

    # depths outside the scan have no pair of slices to blend, so those are air
    missing = (z_target < volume.depths_mm[0]) | (z_target > volume.depths_mm[-1])

    cube = np.empty((CUBE_SIZE, CUBE_SIZE, CUBE_SIZE), dtype=np.int16)
    for k in range(CUBE_SIZE):
        if missing[k]:
            cube[k] = AIR_HU
            continue

        # The two neighbouring slices, blended into the picture at this depth. Both
        # weights are cast to float32 so the blend stays float32: a bare numpy float
        # would promote the whole 512x512 picture to float64 for nothing.
        picture = volume.hu[lower[k]].astype(np.float32) * np.float32(1 - weight[k]) + volume.hu[upper[k]] * np.float32(weight[k])
        cube[k] = np.round(sample_picture(picture, x_src, y_src)).astype(np.int16)

    # a prone scan stores the body turned 180 degrees in plane; turning the finished
    # cube about its centre puts it the same way round as a supine scan and leaves
    # the lesion exactly where it was
    if lesion.is_prone:
        cube = cube[:, ::-1, ::-1]

    width = volume.hu.shape[2]
    height = volume.hu.shape[1]

    # The table's coordinates have to point inside the scan, and the two voxels either
    # side of the centre have to be real readings. This is a check on the geometry,
    # not on the tissue: a cavity is legitimately air, so density cannot decide it.
    centre_x = outside_picture(x_src, width - 1)[[CUBE_SIZE // 2 - 1, CUBE_SIZE // 2]]
    centre_y = outside_picture(y_src, height - 1)[[CUBE_SIZE // 2 - 1, CUBE_SIZE // 2]]
    assert not centre_x.any() and not centre_y.any() and not missing[CUBE_SIZE // 2 - 1:CUBE_SIZE // 2 + 1].any(), f"{lesion.lesion_id}: the centre of the cube falls outside the scan"

    # A second, weaker check: were the axes swapped, the box would land outside the
    # body, where every voxel is air. Four voxels per side leave room for a cavity in
    # the middle while still noticing a box that points at nothing.
    middle = cube[CUBE_SIZE // 2 - 2:CUBE_SIZE // 2 + 2, CUBE_SIZE // 2 - 2:CUBE_SIZE // 2 + 2, CUBE_SIZE // 2 - 2:CUBE_SIZE // 2 + 2]
    assert middle.max() > AIR_HU, f"{lesion.lesion_id}: the centre of the cube is air, so the table's coordinates are wrong"

    # every layer past the scan or past the picture is one millimetre of invented air
    x_outside = outside_picture(x_src, width - 1)
    y_outside = outside_picture(y_src, height - 1)
    half = CUBE_SIZE // 2
    pad_low = float(missing[:half].sum()) * VOXEL_MM
    pad_high = float(missing[half:].sum()) * VOXEL_MM
    pad_in_plane = max(float(x_outside[:half].sum()), float(x_outside[half:].sum()), float(y_outside[:half].sum()), float(y_outside[half:].sum())) * VOXEL_MM

    return Cube(lesion.lesion_id, cube, pad_low, pad_high, pad_in_plane)


# =============================================================================
# writing: one .npy per lesion, plus a record of what was padded
# =============================================================================


def save_cube(cube: Cube, out_dir: Path) -> Path:
    """Write one cube as a .npy file named after its lesion.

    The file is written under a temporary name and then moved into place, so a run
    killed mid-write leaves no half-written cube for a later --skip-existing run to
    mistake for a finished one.
    """
    path = out_dir / f"{cube.lesion_id}.npy"
    temporary = path.with_suffix(".npy.tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, cube.hu)
    temporary.replace(path)
    return path


def manifest_row(lesion: Lesion, scan_id: str, cube: Cube) -> dict:
    """One row of cubes.csv: which cube, from which scan, and how much was padded."""
    return {
        "lesion_id": lesion.lesion_id,
        "cube_file": f"{lesion.lesion_id}.npy",
        "scan_id": scan_id,
        "pad_z_low_mm": round(cube.pad_z_low_mm, 1),
        "pad_z_high_mm": round(cube.pad_z_high_mm, 1),
        "pad_in_plane_mm": round(cube.pad_in_plane_mm, 1),
        "hu_min": int(cube.hu.min()),
        "hu_max": int(cube.hu.max()),
    }


# =============================================================================
# one scan in, its cubes out; then all scans in parallel
# =============================================================================


@dataclass(slots=True)
class ScanTask:
    """One unit of work: a scan folder and the lesions to cut out of it."""
    scan_path: Path      # e.g. /mnt/f/datasets/LIDC-IDRI/LIDC-IDRI-0001/<study>/<series>
    scan_id: str         # e.g. "1.3.6.1.4.1.14519..."
    out_dir: Path        # e.g. data/cubes: where this scan's cubes go
    lesions: list[Lesion]


def collect_tasks(dataset: Path, table: pd.DataFrame, out_dir: Path, already_done: set[str], limit: int | None) -> list[ScanTask]:
    """Group the lesion table by scan and resolve each scan's folder.

    The work is grouped by scan rather than by lesion because a scan holds two or
    three lesions on average: its slices are then read once for all of them instead
    of once per lesion. `already_done` holds the lesions the existing cubes.csv
    records, so a resumed run rebuilds anything the record does not know about.
    """
    index = read_index(dataset / "_download" / "series_index.json")

    tasks = []
    for seen, (scan_id, rows) in enumerate(table.groupby("scan_id", sort=False), start=1):
        # the limit counts scans from the top of the table, so a smoke test always
        # looks at the same scans rather than at whichever are still unfinished
        if limit is not None and seen > limit:
            break

        entry = index[scan_id]
        scan_path = dataset / entry["patient"] / entry["study"] / scan_id

        lesions = [
            Lesion(
                lesion_id=row.lesion_id,
                x_px=float(row.x_px),
                y_px=float(row.y_px),
                z_mm=float(row.z_patient_mm),
                is_prone=int(row.is_prone),
            )
            for row in rows.itertuples()
            if row.lesion_id not in already_done
        ]

        if lesions:
            tasks.append(ScanTask(scan_path=scan_path, scan_id=scan_id, out_dir=out_dir, lesions=lesions))
    return tasks


def process_scan(task: ScanTask) -> list[dict]:
    """Read one scan, cut every cube its lesions need, and return the manifest rows."""
    try:
        volume = load_volume(task.scan_path)
    except Exception as error:
        raise RuntimeError(f"failed to read {task.scan_path}") from error

    rows = []
    for lesion in task.lesions:
        try:
            cube = cut_cube(volume, lesion)
        except Exception as error:
            raise RuntimeError(f"failed on {lesion.lesion_id} in {task.scan_path}") from error
        save_cube(cube, task.out_dir)
        rows.append(manifest_row(lesion, task.scan_id, cube))
    return rows


# =============================================================================
# command line
# =============================================================================


def main(dataset: Path, table_path: Path, out_dir: Path, workers: int, limit: int | None, skip_existing: bool) -> None:
    table = pd.read_csv(table_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "cubes.csv"

    # What counts as built is the record, not the file. A cube left behind by a run
    # that died before it wrote cubes.csv is cut again rather than trusted.
    previous = pd.DataFrame(columns=CUBE_COLUMNS)
    if skip_existing and manifest_path.exists():
        previous = pd.read_csv(manifest_path)
    already_done = set(previous["lesion_id"]) if skip_existing else set()

    tasks = collect_tasks(dataset, table, out_dir, already_done, limit)
    print(f"{len(tasks)} scans, {sum(len(task.lesions) for task in tasks)} lesions")

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, scan_rows in enumerate(pool.map(process_scan, tasks), start=1):
            rows.extend(scan_rows)
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} scans, {len(rows)} cubes")

    manifest = pd.DataFrame(rows, columns=CUBE_COLUMNS)
    if skip_existing:
        manifest = pd.concat([previous, manifest], ignore_index=True)
    manifest = manifest.drop_duplicates("lesion_id", keep="last")
    manifest.to_csv(manifest_path, index=False)

    padded = int((manifest[["pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm"]] > 0).any(axis=1).sum())
    size_mb = len(manifest) * CUBE_SIZE ** 3 * 2 / 1e6
    print(f"wrote {len(rows)} cubes to {out_dir}; {len(manifest)} cubes in the folder, {size_mb:.0f} MB")
    print(f"{padded} cubes reach past the scan and are padded with air")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="folder holding the LIDC-IDRI archive")
    parser.add_argument("--table", type=Path, default=Path("data/lesions.csv"), help="where the lesion table is")
    parser.add_argument("--out", type=Path, default=Path("data/cubes"), help="folder to write the cubes into")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 16), help="how many scans to read at once; capped at 16 because each holds up to 0.4 GB of slices")
    parser.add_argument("--limit", type=int, default=None, help="build only the first this many scans; for a smoke test")
    parser.add_argument("--skip-existing", action="store_true", help="cut only the lesions that cubes.csv does not already record")
    arguments = parser.parse_args()
    main(arguments.dataset, arguments.table, arguments.out, arguments.workers, arguments.limit, arguments.skip_existing)
