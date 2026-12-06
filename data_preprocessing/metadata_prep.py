#!/usr/bin/env python3

"""Build data/lesions.csv: one row per lung nodule, from the LIDC-IDRI archive.

A thoracic CT scan in this archive is a stack of horizontal 2D pictures, called
slices, one DICOM file each, taken a millimetre or two apart from the neck down to
the diaphragm. Up to four radiologists read every scan on their own and circled
each nodule they found, slice by slice, in an XML file; they also gave it a
suspicion score and eight descriptions of its appearance (seven of which are kept
as targets here).

The script reads three things:

    _download/series_index.json              which folders hold CT scans, and whose
    _download/annotations/**/*.xml           the radiologists' circles and scores
    LIDC-IDRI-####/<study>/<series>/*.dcm    the slice headers; pixels are not read

It writes data/lesions.csv, one row per physical nodule: where it is and how big
it is, what the radiologists scored it, and the name of the 3D cube that the next
script will cut around it.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path

from lxml import etree
import numpy as np
import pandas as pd
import pydicom
from pydicom.tag import Tag

# =============================================================================
# the archive index: _download/series_index.json
# =============================================================================

def read_index(index_path: Path) -> dict[str, dict]:
    with open(index_path, encoding="utf-8") as handle:
        return json.load(handle)


def keep_ct_scans(index: dict[str, dict]) -> list[tuple[str, str, str]]:
    """The CT series of the archive, as (patient, study folder, series folder).

    The archive also holds DX and CR series: single chest X-rays, not slice stacks.
    """
    scans = []
    for series_uid, entry in index.items():
        if entry["modality"] != "CT":
            continue
        scans.append((entry["patient"], entry["study"], series_uid))

    # sorting keeps the row order identical between runs
    return sorted(scans, key=lambda scan: (scan[0], scan[2]))


# =============================================================================
# the annotation files: _download/annotations/**/*.xml
# =============================================================================

# every tag in these files sits inside this namespace, so a path has to be written
# "lidc:unblindedReadNodule"; without the prefix lxml finds nothing and says nothing
LIDC_NAMESPACE = {"lidc": "http://www.nih.gov"}
CT_SHEET_TAG = "{http://www.nih.gov}LidcReadMessage"

# every finding the radiologists marked as "nodule >= 3 mm" carries these nine
# scores, as the annotation instructions required (Armato et al. 2011). A finding
# in the "< 3 mm" category is a micronodule and carries none of them.
SCORE_NAMES = (
    "subtlety",
    "internalStructure",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
)


@dataclass(slots=True)
class Micronodule:
    """A finding in the dataset's "< 3 mm" category: a single point on a single slice.

    These are kept only to say how many radiologists called a lesion's position
    "< 3 mm" instead of outlining it as a nodule; they are never merged into one.
    """
    session: int              # e.g. 2 — the radiologist's block in the read sheet
    z_mm: float               # e.g. -118.1 mm along the body; negative is normal in DICOM
    x_px: int                 # e.g. 222 — column of the image, from the left edge
    y_px: int                 # e.g. 258 — row of the image, from the top edge


def read_text(element: etree._Element, path: str) -> str | None:
    """Text of the first child matching the path, if there is one."""
    found = element.find(path, LIDC_NAMESPACE)
    if found is None or found.text is None:
        return None
    return found.text.strip()


def read_int(element: etree._Element, path: str) -> int | None:
    """Same as read_text, converted to a whole number."""
    value = read_text(element, path)
    return int(float(value)) if value is not None else None


def read_scores(nodule: etree._Element) -> dict[str, int | None]:
    """The nine scores of one nodule.

    A micronodule carries no scores at all, so the characteristics block is looked
    for once and the nine lookups are skipped entirely when it is absent. Sixteen
    findings in this archive ship an empty <characteristics/> element instead of no
    element, which reads the same way here.
    """
    characteristics = nodule.find("lidc:characteristics", LIDC_NAMESPACE)
    if characteristics is None:
        return dict.fromkeys(SCORE_NAMES)
    return {name: read_int(characteristics, f"lidc:{name}") for name in SCORE_NAMES}


def read_points(roi: etree._Element) -> list[tuple[int, int]]:
    """The contour of one slice, as pixel coordinates."""
    points = []
    for edge in roi.findall("lidc:edgeMap", LIDC_NAMESPACE):
        x = read_int(edge, "lidc:xCoord")
        y = read_int(edge, "lidc:yCoord")
        if x is not None and y is not None:
            points.append((x, y))
    return points


def read_contours(nodule: etree._Element) -> list[dict]:
    """One entry per contour the radiologist drew for this finding.

    A slice can carry more than one contour: a bilobed or branching nodule is drawn
    as several islands on the same slice. Each island gets its own entry here and the
    islands are put back together by depth later.
    """
    contours = []
    for roi in nodule.findall("lidc:roi", LIDC_NAMESPACE):

        # an exclusion contour marks tissue that is not part of the nodule
        if (read_text(roi, "lidc:inclusion") or "").upper() == "FALSE":
            continue

        z_mm = read_text(roi, "lidc:imageZposition")
        points = read_points(roi)
        if z_mm is None or not points:
            continue

        contours.append({"z_mm": float(z_mm), "points": points})
    return contours


def is_micronodule(contours: list[dict], scores: dict[str, int | None]) -> bool:
    """True for a finding in the dataset's "< 3 mm" category.

    Those findings are stored as a single point on a single slice and carry no
    scores. The point-count half of the test matters: the two findings of which a
    reader forgot to score the attributes, corrected by TCIA in June 2018, have real
    contours, so they stay in the table and simply vote with nothing.
    """
    if any(score is not None for score in scores.values()):
        return False
    return len(contours) == 1 and len(contours[0]["points"]) == 1


def parse_read_sheet(xml_path: Path) -> dict | None:
    """Read one annotation file: what each radiologist marked on one scan.

    Returns None for the 283 chest-radiograph read sheets: they are a different
    document type and hold no CT contours. The "< 3 mm" findings are lifted out into
    "micronodules", so that they can never be merged into a >= 3 mm lesion.

    The result is a plain dict, because it is only a relay between the XML and the
    measured lesions below:

        {
          "series_uid": "1.3.6.1.4.1.14519...",      # links the file to its DICOM folder
          "sessions": [
            {"session": 1, "nodules": [
                {"nodule_id": "3", "scores": {...}, "contours": [{"z_mm": ..., "points": [...]}]},
            ]},
          ],
          "micronodules": [Micronodule(session=1, z_mm=..., x_px=..., y_px=...)],
        }
    """
    with xml_path.open("rb") as handle:
        root = etree.parse(handle).getroot()

    if root.tag != CT_SHEET_TAG:
        return None

    sessions = []
    micronodules = []
    for session_number, session in enumerate(root.findall("lidc:readingSession", LIDC_NAMESPACE), start=1):

        nodules = []
        for nodule in session.findall("lidc:unblindedReadNodule", LIDC_NAMESPACE):
            contours = read_contours(nodule)
            if not contours:
                continue

            scores = read_scores(nodule)
            if is_micronodule(contours, scores):
                micronodules.append(Micronodule(
                    session=session_number,
                    z_mm=contours[0]["z_mm"],
                    x_px=contours[0]["points"][0][0],
                    y_px=contours[0]["points"][0][1],
                ))
                continue

            nodules.append({
                "nodule_id": read_text(nodule, "lidc:noduleID") or "",
                "scores": scores,
                "contours": contours,
            })

        sessions.append({"session": session_number, "nodules": nodules})

    return {
        "series_uid": read_text(root, "lidc:ResponseHeader/lidc:SeriesInstanceUid") or "",
        "sessions": sessions,
        "micronodules": micronodules,
    }


def sheet_fingerprint(read_sheet: dict) -> str:
    """A short code describing what an annotation file says.

    The file's name is not part of it, so two files holding the same readings get
    the same code even when they are stored under different numbers.
    """
    parts = [read_sheet["series_uid"]]
    for session in read_sheet["sessions"]:
        for nodule in session["nodules"]:
            scores = ",".join(f"{name}={nodule['scores'][name]}" for name in SCORE_NAMES)
            outlines = ",".join(f"{c['z_mm']}:{len(c['points'])}:{c['points'][0]}" for c in nodule["contours"])
            parts.append(f"{session['session']}|{nodule['nodule_id']}|{scores}|{outlines}")
    for micronodule in read_sheet["micronodules"]:
        parts.append(f"m|{micronodule.session}|{micronodule.z_mm}|{micronodule.x_px}|{micronodule.y_px}")
    return hashlib.md5("\n".join(parts).encode()).hexdigest()


# =============================================================================
# the scan itself: the DICOM slices of one series
# =============================================================================

# DICOM gives every kind of image a code; this one means "CT slice", as opposed to a chest X-ray
CT_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.2"

# the only header tags this pass needs; pixels are never decoded. They are resolved
# to Tag objects once, because a keyword lookup per tag on 244k slices is work for
# nothing.
HEADER_FIELDS = [
    "SOPClassUID",
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "ImagePositionPatient",
    "ImageOrientationPatient",
]
HEADER_TAGS = [Tag(name) for name in HEADER_FIELDS]

# the two orientations this archive uses, and the only two a cube extractor handles
ORIENTATIONS = {(1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)}


@dataclass(slots=True)
class Scan:
    """The geometry of one CT series: how its slices sit in the body.

    Everything here is about the stack, not about any nodule in it. The pixel
    values themselves are never read; only these header fields are.
    """
    scan_id: str                    # e.g. "1.3.6.1.4.1.14519...": the series, and its folder name
    row_spacing_mm: float           # e.g. 0.703 mm per pixel down the image
    column_spacing_mm: float        # e.g. 0.703 mm per pixel across the image
    slice_thickness_mm: float       # e.g. 2.5 mm: how thick each slice is
    slice_spacing_mm: float | None  # e.g. 2.5 mm between neighbouring slices; smaller than the thickness means the slices overlap
    slices_evenly_spaced: bool      # False when the stack has a gap in it
    has_duplicate_slices: int       # 1 when two files sit at the same depth
    is_prone: int                   # 1 when the patient lay face down: the picture is the supine one rotated 180 degrees in plane (both axes negated), not mirrored
    z_positions_mm: tuple[float, ...]  # e.g. (-245.0, -242.5, ...): depth of each slice, sorted


def read_one_slice(slice_path: str) -> dict:
    """Read the header of one slice. The pixels are never decoded."""
    header = pydicom.dcmread(slice_path, stop_before_pixels=True, specific_tags=HEADER_TAGS)

    spacing = header.get("PixelSpacing")
    position = header.get("ImagePositionPatient")
    orientation = header.get("ImageOrientationPatient")
    thickness = header.get("SliceThickness")

    return {
        "sop_class": str(header.get("SOPClassUID", "")),
        "rows": int(header.get("Rows", 0)),
        "columns": int(header.get("Columns", 0)),
        # PixelSpacing holds two numbers: millimetres per pixel down, then across
        "row_spacing_mm": float(spacing[0]) if spacing is not None else None,
        "column_spacing_mm": float(spacing[1]) if spacing is not None else None,
        "slice_thickness_mm": float(thickness) if thickness is not None else None,
        # for an axial scan the third position value is the depth in the body
        "z_mm": float(position[2]) if position is not None else None,
        "orientation": tuple(float(value) for value in orientation) if orientation is not None else None,
    }


def read_slice_headers(scan_path: Path) -> list[dict]:
    """Read the header of every slice in one scan.

    The folder holds nothing but slices, so the entries are taken as they come: no
    path object per file, no re-stat, and no sorting, because the depths are sorted
    once the stack is measured.
    """
    with os.scandir(scan_path) as entries:
        names = [entry.path for entry in entries if entry.name.endswith(".dcm")]
    return [read_one_slice(name) for name in names]


def typical(values: list[float | None]) -> float | None:
    """Median of the values that are present, or None if there are none."""
    present = [value for value in values if value is not None]
    return float(np.median(present)) if present else None


def measure_slice_stack(slices: list[dict]) -> tuple[list[float], float | None, bool, int]:
    """How far apart neighbouring slices usually are, and whether that holds throughout.

    For example, depths of -340.0, -337.5 and -335.0 give steps of 2.5 mm each: the
    spacing is 2.5 mm and the stack is regular. Depths of -340.0, -337.5 and -327.5
    give steps of 2.5 and 10.0 mm: the spacing is still reported as the usual 2.5 mm,
    but the stack is marked irregular because one gap is far bigger.

    Two files occasionally sit at the same depth. Keeping one copy of each depth
    avoids a step of 0 mm, which would make the stack look broken; the copies are
    counted first, so that they are reported rather than silently dropped.
    """
    repeated = [round(s["z_mm"], 4) for s in slices if s["z_mm"] is not None]
    depths = sorted(set(repeated))
    duplicates = int(len(repeated) > len(depths))

    steps = np.diff(depths)
    if len(steps) == 0:
        return depths, None, False, duplicates

    # The median is used rather than the average so that one unusually large gap
    # cannot drag the typical step upwards.
    usual_step = float(np.median(steps))

    # A step is accepted when it sits within 5% of the typical one, plus a hundredth
    # of a millimetre, because the stored depths are rounded.
    tolerance = 0.05 * usual_step + 0.01
    regular = bool(np.all(np.abs(steps - usual_step) <= tolerance))
    return depths, usual_step, regular, duplicates


def check_scan(slices: list[dict], scan_path: Path) -> None:
    """Refuse a scan that the rest of the pipeline is not written for.

    These are assumptions, not data-quality reports: every CT series in this archive
    is a 512x512 axial stack, and a cube cut from anything else would be wrong.
    """
    assert slices, f"{scan_path}: no DICOM files"
    assert all(s["sop_class"] == CT_SOP_CLASS for s in slices), f"{scan_path}: not a CT series"
    assert all((s["rows"], s["columns"]) == (512, 512) for s in slices), f"{scan_path}: not 512x512"
    assert all(abs(s["row_spacing_mm"] - s["column_spacing_mm"]) <= 1e-6 for s in slices if s["row_spacing_mm"] is not None and s["column_spacing_mm"] is not None), f"{scan_path}: pixel spacing is not square"

    # one orientation per scan, so this runs once rather than per slice
    orientations = {tuple(round(value, 3) for value in s["orientation"] or ()) for s in slices}
    assert len(orientations) == 1 and orientations <= ORIENTATIONS, f"{scan_path}: unexpected orientation {sorted(orientations)}"


def read_scan_headers(scan_path: Path) -> Scan:
    """Read every slice of one scan and describe the stack.

    Only the tags listed in HEADER_TAGS are read, so no image is decoded. The scan is
    checked before it is measured, so that a scan the pipeline cannot handle stops the
    run instead of ending up in the table.
    """
    slices = read_slice_headers(scan_path)
    check_scan(slices, scan_path)

    depths, spacing, regular, duplicates = measure_slice_stack(slices)

    return Scan(
        # the folder is named after the series, which is how the scan identifies itself
        scan_id=scan_path.name,
        row_spacing_mm=typical([s["row_spacing_mm"] for s in slices]),
        column_spacing_mm=typical([s["column_spacing_mm"] for s in slices]),
        slice_thickness_mm=typical([s["slice_thickness_mm"] for s in slices]),
        slice_spacing_mm=spacing,
        slices_evenly_spaced=regular,
        has_duplicate_slices=duplicates,
        is_prone=int(slices[0]["orientation"][0] < 0),
        z_positions_mm=tuple(depths),
    )


# =============================================================================
# measuring outlines and merging them into nodules
# =============================================================================

@dataclass(slots=True)
class SliceContour:
    """One radiologist's outline, measured on one slice of a nodule.

    `x_mm` and `y_mm` count from the top-left pixel of the image, so they are image
    coordinates, not patient coordinates; `z_mm` is the depth of that slice.
    """
    z_mm: float          # e.g. -118.1 mm along the body
    x_mm: float          # e.g. 156.2 mm from the left edge of the image
    y_mm: float          # e.g. 181.4 mm from the top edge
    extent_x_mm: float   # e.g. 8.2 mm wide, including the end pixels
    extent_y_mm: float   # e.g. 7.6 mm tall
    diameter_mm: float   # e.g. 8.5 mm: longest straight line across the outline
    area_mm2: float      # e.g. 38.0 mm^2: the polygon through the pixel centres


@dataclass(slots=True)
class Annotation:
    """One radiologist's >= 3 mm nodule, measured and reduced to a summary.

    This is one reader's opinion about one finding; the table later merges the
    readers' outlines of the same physical nodule into one row.
    """
    session: int                 # e.g. 2 — which block of the read sheet this reader is
    nodule_id: str               # e.g. "3" — that reader's own numbering
    scores: dict[str, int | None]  # e.g. {"malignancy": 3, ...}, None where left blank
    slices: list[SliceContour]   # one per slice the reader drew on, deepest last
    diameter_mm: float           # e.g. 8.5 mm at the widest slice this reader drew
    x_mm: float                  # e.g. 156.2 mm: centre of that widest slice
    y_mm: float                  # e.g. 181.4 mm
    z_mm: float                  # e.g. -115.6 mm: middle of the reader's depth range
    centroid_mm: tuple[float, float, float]  # e.g. (156.3, 181.4, -115.7): 3D centre, area-weighted
    slice_depths: tuple[float, ...]          # e.g. (-118.1, -115.6, -113.1): used to test overlap


def outline_extent(pixel_points: np.ndarray, row_spacing_mm: float, column_spacing_mm: float) -> tuple[float, float]:
    """Bounding box of a contour, in millimetres.

    A contour point is a pixel index, so a run from pixel 10 to pixel 12 covers three
    pixels rather than two; hence the + 1. The area is measured through the pixel
    centres instead, so it is smaller than this box would suggest.
    """
    x = pixel_points[:, 0]
    y = pixel_points[:, 1]
    return (
        float(x.max() - x.min() + 1) * column_spacing_mm,
        float(y.max() - y.min() + 1) * row_spacing_mm,
    )


def longest_chord(points_mm: np.ndarray) -> float:
    """The longest straight line between two points, from points already in millimetres.

    This is what the dataset's authors call the "greatest in-plane dimension", and
    what LUNA16 (Setio et al. 2017) uses for its size filter.
    """
    if len(points_mm) < 2:
        return 0.0
    differences = points_mm[:, None, :] - points_mm[None, :, :]
    squared = np.einsum("ijk,ijk->ij", differences, differences)
    return float(np.sqrt(squared.max()))


def measure_outline(pixel_points: np.ndarray, row_spacing_mm: float, column_spacing_mm: float, z_mm: float = 0.0) -> SliceContour:
    """Measure one contour drawn on one slice.

    The points are pixel coordinates: x counts columns from the left edge of the
    image, y counts rows from the top edge. Converting to millimetres lets outlines
    from scans taken at different resolutions be compared.

    The diameter is not the side of the bounding box, and it is not the extent, so
    multiplying the two extents does not give the area.
    """
    x = pixel_points[:, 0]
    y = pixel_points[:, 1]

    if len(pixel_points) >= 3:
        area_px = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        area_mm2 = area_px * row_spacing_mm * column_spacing_mm
    else:
        area_mm2 = 0.0

    extent_x_mm, extent_y_mm = outline_extent(pixel_points, row_spacing_mm, column_spacing_mm)

    return SliceContour(
        z_mm=z_mm,
        x_mm=float(x.mean()) * column_spacing_mm,
        y_mm=float(y.mean()) * row_spacing_mm,
        extent_x_mm=extent_x_mm,
        extent_y_mm=extent_y_mm,
        diameter_mm=longest_chord(pixel_points * (column_spacing_mm, row_spacing_mm)),
        area_mm2=area_mm2,
    )


def build_annotation(nodule: dict, session: int, scan: Scan) -> tuple[Annotation | None, list[float]]:
    """Join one radiologist's nodule with the pixel size of the scan it sits in.

    A slice can hold several contours, for a bilobed or branching nodule; those
    islands are measured separately and then treated as one slice, so that the size,
    the area and the position all describe the whole finding rather than its larger
    half: the areas add up, the centre is weighed by area, and the diameter spans all
    the islands' points together.

    The second value returned is the depths that were dropped for sitting outside
    the scan: a radiologist occasionally annotates a slice that the series does not
    hold. If every depth is dropped, the annotation itself is dropped and None comes
    back instead.
    """
    lowest = scan.z_positions_mm[0] - DEPTH_TOLERANCE_MM
    highest = scan.z_positions_mm[-1] + DEPTH_TOLERANCE_MM
    dropped = sorted({contour["z_mm"] for contour in nodule["contours"] if not lowest <= contour["z_mm"] <= highest})

    points_by_depth: dict[float, list[np.ndarray]] = defaultdict(list)
    for contour in nodule["contours"]:
        if lowest <= contour["z_mm"] <= highest:
            points_by_depth[contour["z_mm"]].append(np.array(contour["points"], dtype=float))

    if not points_by_depth:
        return None, dropped

    measured = []
    for z_mm, islands_points in sorted(points_by_depth.items()):
        islands = [measure_outline(points, scan.row_spacing_mm, scan.column_spacing_mm, z_mm) for points in islands_points]
        slice_contour = islands[0]

        if len(islands) > 1:
            pooled = np.vstack(islands_points)
            area_mm2 = sum(island.area_mm2 for island in islands)

            # the centre of the slice is weighted by the area of each island, so that
            # a sliver does not pull it away from the bulk of the finding
            if area_mm2 > 0:
                x_mm = sum(island.x_mm * island.area_mm2 for island in islands) / area_mm2
                y_mm = sum(island.y_mm * island.area_mm2 for island in islands) / area_mm2
            else:
                x_mm = sum(island.x_mm for island in islands) / len(islands)
                y_mm = sum(island.y_mm for island in islands) / len(islands)

            extent_x_mm, extent_y_mm = outline_extent(pooled, scan.row_spacing_mm, scan.column_spacing_mm)
            slice_contour = SliceContour(
                z_mm=z_mm,
                x_mm=x_mm,
                y_mm=y_mm,
                extent_x_mm=extent_x_mm,
                extent_y_mm=extent_y_mm,
                diameter_mm=longest_chord(pooled * (scan.column_spacing_mm, scan.row_spacing_mm)),
                area_mm2=area_mm2,
            )

        measured.append(slice_contour)

    # The radiologist reports one size per nodule, measured at its widest.
    diameter_mm = max(slice_contour.diameter_mm for slice_contour in measured)

    # The position comes from the largest slice: the first and last slices of a
    # nodule are thin rims of a few pixels, and they would drag an average off.
    widest = max(measured, key=lambda c: (c.area_mm2, c.extent_x_mm * c.extent_y_mm))

    depths = tuple(sorted({slice_contour.z_mm for slice_contour in measured}))
    total_area = sum(slice_contour.area_mm2 for slice_contour in measured)

    # One 3D centre for this radiologist, weighting every slice by its area. The
    # plain average is the fallback for a nodule made only of single points.
    if total_area > 0:
        centroid = (
            sum(c.x_mm * c.area_mm2 for c in measured) / total_area,
            sum(c.y_mm * c.area_mm2 for c in measured) / total_area,
            sum(c.z_mm * c.area_mm2 for c in measured) / total_area,
        )
    else:
        centroid = (
            float(np.mean([c.x_mm for c in measured])),
            float(np.mean([c.y_mm for c in measured])),
            float(np.mean([c.z_mm for c in measured])),
        )

    return Annotation(
        session=session,
        nodule_id=nodule["nodule_id"],
        scores=nodule["scores"],
        slices=measured,
        diameter_mm=diameter_mm,
        x_mm=widest.x_mm,
        y_mm=widest.y_mm,
        z_mm=(depths[0] + depths[-1]) / 2,
        centroid_mm=centroid,
        slice_depths=depths,
    ), dropped


def same_nodule(first: Annotation, second: Annotation, radius_scale: float = 1.0) -> bool:
    """True when two radiologists' outlines describe the same physical nodule.

    The rule follows LUNA16 (Setio et al. 2017): the two centres are closer together
    than the sum of the two radii, and the two outlines appear on at least one of the
    same slices. The distance is measured in the plane of the slice; the overlap test
    already ties the two together in depth, and a full 3D test was measured to join
    exactly one extra pair of nodules in this whole archive.

    Two outlines from the same session are never the same nodule. One radiologist
    marking two findings close together is describing two findings, and merging them
    would give that radiologist two votes.

    `radius_scale` shrinks the acceptance radius; it is used only to break up a group
    that came out inconsistent, and 1.0 is the rule itself.
    """
    if first.session == second.session:
        return False

    radius_mm = (first.diameter_mm + second.diameter_mm) / 2 * radius_scale
    distance_mm = float(np.hypot(first.x_mm - second.x_mm, first.y_mm - second.y_mm))
    shares_a_slice = not set(first.slice_depths).isdisjoint(second.slice_depths)
    return distance_mm < radius_mm and shares_a_slice


def is_valid_group(group: list[Annotation]) -> bool:
    """True when a group can be one nodule: at most four outlines, no session twice."""
    return 4 >= len(group) == len({annotation.session for annotation in group})


def connected_components(annotations: list[Annotation], radius_scale: float = 1.0) -> list[list[Annotation]]:
    """The groups that same_nodule links together, taken transitively."""
    neighbours = {index: set() for index in range(len(annotations))}
    for first, second in combinations(range(len(annotations)), 2):
        if same_nodule(annotations[first], annotations[second], radius_scale):
            neighbours[first].add(second)
            neighbours[second].add(first)

    groups = []
    visited: set[int] = set()

    for start in range(len(annotations)):
        if start in visited:
            continue

        group = []
        waiting = [start]
        visited.add(start)

        while waiting:
            index = waiting.pop()
            group.append(annotations[index])
            for neighbour in neighbours[index]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    waiting.append(neighbour)

        groups.append(group)

    return groups


def split_inconsistent_group(group: list[Annotation], radius_scale: float = 0.8) -> list[list[Annotation]]:
    """Break up a group that holds one radiologist twice or more than four outlines.

    The radius is shrunk until the chain falls apart into pieces that are all
    consistent; in the last resort every outline is its own nodule.
    """
    if radius_scale < 0.1 or len(group) == 1:
        return [[annotation] for annotation in group]

    pieces = connected_components(group, radius_scale)
    if len(pieces) == 1:
        return split_inconsistent_group(group, radius_scale * 0.8)

    groups = []
    for piece in pieces:
        if is_valid_group(piece):
            groups.append(piece)
        else:
            groups.extend(split_inconsistent_group(piece, radius_scale * 0.8))
    return groups


def merge_annotations(annotations: list[Annotation]) -> tuple[list[list[Annotation]], int]:
    """Group the readers' annotations of one scan into physical nodules.

    Two outlines belong together when same_nodule accepts them, and merging is
    transitive: a chain of three outlines becomes one nodule even when the first and
    the third never touch each other.

    Because the rule uses each outline's own size, two different nodules that happen
    to sit closer together than the sum of their radii end up merged.

    Transitive chaining can also put one radiologist in a group twice: outlines from
    r1 and r2 link, so do r2 and r1's other nodule, and the three come out as one
    group with two votes from r1. Such a group is re-merged with a smaller radius
    instead of being kept or crashing. The second value returned is how many groups
    needed that.
    """
    groups = []
    inconsistent = 0

    for group in connected_components(annotations):
        if is_valid_group(group):
            groups.append(group)
        else:
            inconsistent += 1
            groups.extend(split_inconsistent_group(group))

    return groups, inconsistent


# =============================================================================
# the lesion table: one row per physical nodule
# =============================================================================

# the attributes kept as targets. internalStructure is left out: more than 99% of
# its ratings are 1 = soft tissue, so it carries no signal to learn from
TARGET_ATTRIBUTES = ("subtlety", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture")

# wider than this and the finding is a mass rather than a nodule (Armato et al. 2011)
MASS_MM = 30.0

# narrower than this and the finding is a micronodule, the dataset's own "< 3 mm"
# category, which every >= 3 mm cohort leaves out
MIN_LESION_MM = 3.0

# the cut-off LUNA16 (Setio et al. 2017) uses to separate thin from thick scans
THIN_SLICE_MM = 2.5

# an annotated depth this far outside the scan counts as outside it; the XML stores
# more decimals than the DICOM header, so an exact comparison invents misses
DEPTH_TOLERANCE_MM = 0.05

# TCIA re-issued the annotation file for LIDC-IDRI-0101 on 2012-03-21 and ships the
# superseded copy next to the correction; only the correction belongs in the table
OBSOLETE_READ_SHEETS = {"tcia-lidc-xml/157/161.xml"}

# the order of the columns in the finished table
LESION_COLUMNS = [
    "patient", "scan_id", "lesion_id", "cube_file",
    "z_patient_mm", "x_px", "y_px",
    "diameter_mm", "diameter_per_reader_mm", "n_readers", "n_micronodule_readers",
    "n_slices", "area_per_slice_mm2", "is_mass",
    "slice_thickness_mm", "slice_spacing_mm", "pixel_spacing_mm",
    "malignancy_votes",
] + [f"{name}_votes" for name in TARGET_ATTRIBUTES] + [
    "thin_slices", "has_duplicate_slices", "is_prone", "duplicate_read_sheets", "internal_structure_votes",
]


def as_vote_string(group: list[Annotation], name: str) -> str:
    """One score per radiologist, in session order, joined with semicolons: "2;3;4;4".

    A radiologist who left that score blank is skipped. Since micronodules never
    reach the merge, that only happens for the two >= 3 mm findings whose attributes
    a reader forgot to score, so a column normally holds one number per reader.
    """
    in_session_order = sorted(group, key=lambda annotation: annotation.session)
    scores = [annotation.scores.get(name) for annotation in in_session_order]
    return ";".join(str(score) for score in scores if score is not None)


def nodule_center_mm(group: list[Annotation]) -> tuple[float, float, float]:
    """The centre of a nodule: the mean of the radiologists' own 3D centres.

    Averaging the readers, rather than taking the centre of one reader's widest
    slice, keeps the centre on the bulk of the finding when one reader traced a tail
    further than the others. It is also the origin of the cube cut around the nodule.
    """
    centroids = np.array([annotation.centroid_mm for annotation in group], dtype=float)
    return tuple(float(value) for value in centroids.mean(axis=0))


def n_micronodule_readers(group: list[Annotation], center: tuple[float, float, float], micronodules: list[Micronodule], scan: Scan) -> int:
    """How many *other* radiologists called this spot "< 3 mm" instead of a nodule.

    This is a size disagreement, and it is measured after merging: a micronodule is
    never allowed to take part in the merge itself. A reader who outlined the nodule
    is not counted even when they also marked a small satellite beside it, so the
    two counts stay complementary and add up to at most the four readers.

    The micronodule has to sit within one slice step of the nodule's own depth range,
    which keeps a point far above or below it from matching by its flat position
    alone. Points outside the scan never get this far; `parse_scan` drops them.
    """
    radius_mm = max(annotation.diameter_mm for annotation in group) / 2
    readers = {annotation.session for annotation in group}
    depths = [depth for annotation in group for depth in annotation.slice_depths]
    step_mm = scan.slice_spacing_mm or 0.0
    lowest, highest = min(depths) - step_mm, max(depths) + step_mm

    sessions = set()
    for micronodule in micronodules:
        if micronodule.session in readers or not lowest <= micronodule.z_mm <= highest:
            continue

        # the point is stored in pixels; the nodule centre is in millimetres
        x_mm = micronodule.x_px * scan.column_spacing_mm
        y_mm = micronodule.y_px * scan.row_spacing_mm
        if float(np.hypot(x_mm - center[0], y_mm - center[1])) < radius_mm:
            sessions.add(micronodule.session)

    return len(sessions)


def build_nodule_row(group: list[Annotation], scan: Scan, patient: str, scan_number: int, nodule_number: int, duplicate_read_sheets: int, micronodules: list[Micronodule]) -> dict:
    """Reduce one merged group of outlines to one row of the finished table.

    The group holds every radiologist's outline of the same physical nodule. The row
    keeps one position, one size and one set of scores per radiologist; see
    LESION_COLUMNS for the order of the fields.
    """
    # The size is the mean of the radiologists' own sizes. Taking the widest of them
    # instead is biased upwards, and a mean is what LUNA16 (Setio et al. 2017) uses.
    diameter_mm = float(np.mean([annotation.diameter_mm for annotation in group]))
    center = nodule_center_mm(group)

    # Every depth any radiologist drew on, and on each of them the largest area
    # claimed by a single radiologist. Exclusion contours are skipped, so for a
    # cavitary nodule this is the outer outline, hole included.
    area_per_depth = {}
    for annotation in group:
        for slice_contour in annotation.slices:
            previous = area_per_depth.get(slice_contour.z_mm, 0.0)
            area_per_depth[slice_contour.z_mm] = max(previous, slice_contour.area_mm2)

    depths = sorted(area_per_depth)
    lesion_id = f"{patient}_s{scan_number}_l{nodule_number:02d}"

    row = {
        "patient": patient,
        "scan_id": scan.scan_id,
        "lesion_id": lesion_id,
        "cube_file": f"{lesion_id}.npy",
        # depth in the scan's own patient coordinate system, as in ImagePositionPatient
        "z_patient_mm": center[2],
        # the pixel position follows from the millimetre one by dividing the spacing
        "x_px": center[0] / scan.column_spacing_mm,
        "y_px": center[1] / scan.row_spacing_mm,
        "diameter_mm": diameter_mm,
        "diameter_per_reader_mm": ";".join(f"{a.diameter_mm:.2f}" for a in sorted(group, key=lambda a: a.session)),
        "n_readers": len(group),
        "n_micronodule_readers": n_micronodule_readers(group, center, micronodules, scan),
        "n_slices": len(depths),
        "area_per_slice_mm2": ";".join(f"{area_per_depth[depth]:.1f}" for depth in depths),
        "is_mass": int(diameter_mm > MASS_MM),
        "slice_thickness_mm": scan.slice_thickness_mm,
        "slice_spacing_mm": scan.slice_spacing_mm,
        "pixel_spacing_mm": scan.column_spacing_mm,
        "malignancy_votes": as_vote_string(group, "malignancy"),
        "thin_slices": int(scan.slice_thickness_mm <= THIN_SLICE_MM and scan.slices_evenly_spaced),
        "has_duplicate_slices": scan.has_duplicate_slices,
        "is_prone": scan.is_prone,
        "duplicate_read_sheets": duplicate_read_sheets,
        "internal_structure_votes": as_vote_string(group, "internalStructure"),
    }

    for name in TARGET_ATTRIBUTES:
        row[f"{name}_votes"] = as_vote_string(group, name)

    return row


# =============================================================================
# putting it together: one scan in, its rows out; then all scans in parallel
# =============================================================================

@dataclass(slots=True)
class ScanTask:
    """One unit of work: a scan folder and the readings that describe it."""
    scan_path: Path       # e.g. /mnt/f/datasets/LIDC-IDRI/LIDC-IDRI-0001/<study>/<series>
    patient: str          # e.g. "LIDC-IDRI-0001"
    scan_number: int      # e.g. 1 — which scan of that patient, when there are two
    read_sheet: dict      # e.g. the dict parse_read_sheet returns for this scan
    duplicate_read_sheets: int  # 1 when the archive stores this scan's readings twice


def parse_scan(task: ScanTask) -> tuple[list[dict], list[tuple[str, str, float]], int]:
    """Turn one scan and its annotation file into nodule rows.

    Returns the rows, the contours that had to be dropped for naming a depth the
    scan does not hold, and how many merged groups had to be split. Rows are in the
    order of the finished table, numbered by depth and then left to right.
    """
    scan = read_scan_headers(task.scan_path)

    annotations = []
    dropped = []
    for session in task.read_sheet["sessions"]:
        for nodule in session["nodules"]:
            annotation, dropped_depths = build_annotation(nodule, session["session"], scan)
            dropped.extend((task.patient, scan.scan_id, depth) for depth in dropped_depths)
            if annotation is not None:
                annotations.append(annotation)

    # micronodules only ever count against a nodule, they are never merged into one,
    # and only the ones inside this scan's own depth range are this scan's
    lowest = scan.z_positions_mm[0] - DEPTH_TOLERANCE_MM
    highest = scan.z_positions_mm[-1] + DEPTH_TOLERANCE_MM
    micronodules = [m for m in task.read_sheet["micronodules"] if lowest <= m.z_mm <= highest]

    # the size filter still uses the largest of the readers' outlines: a nodule is
    # in the table when at least one radiologist called it 3 mm or more
    groups, inconsistent = merge_annotations(annotations)
    nodules = [group for group in groups if max(a.diameter_mm for a in group) >= MIN_LESION_MM]
    nodules.sort(key=lambda group: (min(d for a in group for d in a.slice_depths), min(a.x_mm for a in group)))

    rows = [
        build_nodule_row(group, scan, task.patient, task.scan_number, number, task.duplicate_read_sheets, micronodules)
        for number, group in enumerate(nodules, start=1)
    ]
    return rows, dropped, inconsistent


def collect_scans(dataset: Path) -> list[ScanTask]:
    """Pair every CT series with the annotation file that describes it.

    Every annotation file is read once here, in the parent process, because a
    parsed file is small and the files themselves are 174 MB of XML.
    """
    index = read_index(dataset / "_download" / "series_index.json")
    annotations_root = dataset / "_download" / "annotations"

    sheets_by_series = defaultdict(list)
    for xml_path in sorted(annotations_root.rglob("*.xml")):
        relative = xml_path.relative_to(annotations_root).as_posix()
        if relative in OBSOLETE_READ_SHEETS:
            # chosen by name rather than by sort order: the correction and the file
            # it replaces hold different readings for the same scan
            print(f"skipping {relative}: superseded by the 2012 correction of LIDC-IDRI-0101")
            continue

        read_sheet = parse_read_sheet(xml_path)
        if read_sheet is not None:
            sheets_by_series[read_sheet["series_uid"]].append((xml_path.name, read_sheet))

    tasks = []
    scans_per_patient = defaultdict(int)

    for patient, study_uid, series_uid in keep_ct_scans(index):
        read_sheets = sheets_by_series.get(series_uid, [])
        if not read_sheets:
            continue

        # six scans store the same readings two to six times over; their copies are
        # identical, and anything else is an ambiguity this pipeline cannot resolve
        duplicated = int(len(read_sheets) > 1)
        assert len({sheet_fingerprint(sheet) for _, sheet in read_sheets}) == 1, f"{patient}: one scan has several different read sheets: {[name for name, _ in read_sheets]}"
        read_sheet = read_sheets[0][1]

        scans_per_patient[patient] += 1
        tasks.append(ScanTask(
            scan_path=dataset / patient / study_uid / series_uid,
            patient=patient,
            scan_number=scans_per_patient[patient],
            read_sheet=read_sheet,
            duplicate_read_sheets=duplicated,
        ))

    return tasks


def process_scan(task: ScanTask) -> tuple[list[dict], list[tuple[str, str, float]], int]:
    """Run parse_scan for one task, naming the scan if it fails."""
    try:
        return parse_scan(task)
    except Exception as error:
        raise RuntimeError(f"failed on {task.scan_path}") from error


# =============================================================================
# command line
# =============================================================================

def main(dataset: Path, output: Path, workers: int) -> None:
    tasks = collect_scans(dataset)
    print(f"{len(tasks)} scans with annotations")

    rows = []
    dropped = []
    inconsistent = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (scan_rows, scan_dropped, scan_inconsistent) in enumerate(pool.map(process_scan, tasks), start=1):
            rows.extend(scan_rows)
            dropped.extend(scan_dropped)
            inconsistent += scan_inconsistent
            if done % 100 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} scans, {len(rows)} lesions")

    for patient, scan_id, depth in dropped:
        print(f"warning: dropped a contour at z = {depth} mm: {patient} scan {scan_id} does not hold that slice")
    if dropped:
        print(f"warning: {len(dropped)} contours fell outside their scan's depth range")
    if inconsistent:
        print(f"warning: {inconsistent} merged groups held one radiologist twice; split them by shrinking the radius")

    table = pd.DataFrame(rows, columns=LESION_COLUMNS)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(f"wrote {len(table)} lesions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="folder holding the LIDC-IDRI archive")
    parser.add_argument("--out", type=Path, default=Path("data/lesions.csv"), help="where to write the table")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="how many scans to read at once")
    arguments = parser.parse_args()
    main(arguments.dataset, arguments.out, arguments.workers)
