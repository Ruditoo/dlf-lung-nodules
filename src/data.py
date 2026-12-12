"""Data loading and label preparation for the LIDC-IDRI nodule cubes.

Stage 1 (EDA) uses only the metadata part of this module. Dataset classes,
HU windowing, augmentations and the LightningDataModule are added in later stages.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# PL: Stałe
# ---------------------------------------------------------------------------

# Valid rating range for every per-reader vote column (from lesions.txt / the spec).
# Values outside the range (e.g. the stray 0 and 5 in the archive) are treated as missing.
# PL: Poprawny zakres ocen dla każdej kolumny z głosami. Wartości spoza zakresu
# PL: (np. pojedyncze 0 i 5 w archiwum) traktujemy jako brak oceny.
VOTE_COLUMNS: dict[str, tuple[int, int]] = {
    "malignancy": (1, 5),
    "subtlety": (1, 5),
    "calcification": (1, 6),
    "sphericity": (1, 5),
    "margin": (1, 5),
    "lobulation": (1, 5),
    "spiculation": (1, 5),
    "texture": (1, 5),
    "internal_structure": (1, 4),
}

# Morphological attributes used as appearance descriptors (ordinal 1-5 scales).
# Calcification (categorical 1-6) and internal structure are handled separately.
# PL: Cechy morfologiczne na skalach porządkowych 1-5. Calcification (kategorie 1-6)
# PL: i internal structure traktujemy osobno.
ORDINAL_ATTRIBUTES: list[str] = [
    "subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture",
]

# Indeterminate interval of the mean malignancy rating (spec, Figure 5).
# PL: Przedział "niejednoznaczny" średniej oceny złośliwości (specyfikacja, rys. 5).
AMBIGUOUS_RANGE: tuple[float, float] = (2.5, 3.5)


# ---------------------------------------------------------------------------
# Paths
# PL: Ścieżki
# ---------------------------------------------------------------------------

def find_cubes_dir(data_dir: str | Path) -> Path:
    """Return the folder holding the .npy cubes: data/cubes/ if it exists, else data/.

    PL: Zwraca folder z kostkami .npy: data/cubes/, jeśli istnieje, w przeciwnym razie data/.
    """
    data_dir = Path(data_dir)
    cubes_subdir = data_dir / "cubes"
    # Prefer the layout from the specification, fall back to cubes stored directly in data/.
    # PL: Najpierw układ ze specyfikacji, potem kostki leżące bezpośrednio w data/.
    if cubes_subdir.is_dir() and any(cubes_subdir.glob("*.npy")):
        return cubes_subdir
    return data_dir


# ---------------------------------------------------------------------------
# Vote parsing
# PL: Parsowanie głosów
# ---------------------------------------------------------------------------

def parse_votes(text: object, valid_range: tuple[int, int]) -> list[int]:
    """Turn a '2;3;4;4' string into a list of ints, dropping out-of-range values.

    PL: Zamienia tekst '2;3;4;4' na listę liczb, pomijając wartości spoza zakresu.
    """
    # Missing cell -> no votes.
    # PL: Pusta komórka -> brak głosów.
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    low, high = valid_range
    votes = [int(v) for v in str(text).split(";") if v.strip() != ""]
    return [v for v in votes if low <= v <= high]


def count_invalid_votes(text: object, valid_range: tuple[int, int]) -> int:
    """Count how many votes in a '2;3;4' string fall outside the valid range.

    PL: Liczy, ile głosów w tekście wypada poza poprawnym zakresem.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return 0
    low, high = valid_range
    votes = [int(v) for v in str(text).split(";") if v.strip() != ""]
    return sum(not (low <= v <= high) for v in votes)


def _vote_summary(votes: list[int], n_levels: int = 5) -> dict[str, float]:
    """Summary statistics of one lesion's votes: count, mean, median, std, range, distribution.

    PL: Statystyki głosów jednej zmiany: liczba, średnia, mediana, odch. std., rozstęp, rozkład.
    """
    if len(votes) == 0:
        out = {"n": 0, "mean": np.nan, "median": np.nan, "std": np.nan, "range": np.nan}
        out.update({f"p{k}": np.nan for k in range(1, n_levels + 1)})
        return out
    arr = np.asarray(votes, dtype=float)
    out = {
        "n": len(votes),
        "mean": arr.mean(),
        "median": float(np.median(arr)),
        "std": arr.std(ddof=0),          # population std; 0 for a single reader / PL: 0 dla jednego czytającego
        "range": arr.max() - arr.min(),  # max - min, as in the spec / PL: jak w specyfikacji
    }
    # Empirical vote distribution (fraction of readers choosing each level) = soft label.
    # PL: Empiryczny rozkład głosów (odsetek czytających wybierających daną ocenę) = soft label.
    for k in range(1, n_levels + 1):
        out[f"p{k}"] = float(np.mean(arr == k))
    return out


# ---------------------------------------------------------------------------
# Main loader
# PL: Główna funkcja wczytująca
# ---------------------------------------------------------------------------

def load_metadata(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load lesions.csv + cubes.csv and add derived label / subgroup columns.

    Added columns:
      mal_votes, mal_n, mal_mean, mal_median, mal_std, mal_range, mal_p1..mal_p5,
      <attr>_mean for every ordinal attribute, calc_mode, calc_absent_frac,
      n_invalid_votes, is_ambiguous, crosses_boundary, naive_label,
      is_padded, pad_max_mm, slice_group, lesions_per_patient, scans_per_patient.

    PL: Wczytuje lesions.csv i cubes.csv i dodaje kolumny pochodne (etykiety, podgrupy).
    """
    data_dir = Path(data_dir)
    lesions = pd.read_csv(data_dir / "lesions.csv")
    cubes = pd.read_csv(data_dir / "cubes.csv")

    # 1. Merge the cube record (padding, HU bounds); both tables have one row per lesion.
    # PL: 1. Dołączamy dane kostek (padding, zakres HU); obie tabele mają po jednym wierszu na zmianę.
    cube_cols = ["lesion_id", "pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm", "hu_min", "hu_max"]
    df = lesions.merge(cubes[cube_cols], on="lesion_id", how="left", validate="one_to_one")

    # 2. Count out-of-range votes across all vote columns (data-quality check).
    # PL: 2. Liczymy głosy spoza zakresu we wszystkich kolumnach (kontrola jakości danych).
    df["n_invalid_votes"] = 0
    for attr, valid in VOTE_COLUMNS.items():
        df["n_invalid_votes"] += df[f"{attr}_votes"].apply(count_invalid_votes, valid_range=valid)

    # 3. Malignancy: parsed votes + summary statistics + soft-label distribution.
    # PL: 3. Złośliwość: sparsowane głosy, statystyki i rozkład głosów (soft label).
    df["mal_votes"] = df["malignancy_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS["malignancy"])
    mal_stats = pd.DataFrame(df["mal_votes"].apply(_vote_summary).tolist(), index=df.index)
    df = pd.concat([df, mal_stats.add_prefix("mal_")], axis=1)

    # 4. Mean rating of each ordinal morphological attribute.
    # PL: 4. Średnia ocena każdej porządkowej cechy morfologicznej.
    for attr in ORDINAL_ATTRIBUTES:
        votes = df[f"{attr}_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS[attr])
        df[f"{attr}_mean"] = votes.apply(lambda v: np.mean(v) if len(v) else np.nan)

    # 5. Calcification is categorical: most common category and fraction of "absent" (6) votes.
    # PL: 5. Calcification jest kategoryczna: najczęstsza kategoria i odsetek głosów "brak" (6).
    calc = df["calcification_votes"].apply(parse_votes, valid_range=VOTE_COLUMNS["calcification"])
    df["calc_mode"] = calc.apply(lambda v: pd.Series(v).mode().min() if len(v) else np.nan)
    df["calc_absent_frac"] = calc.apply(lambda v: np.mean(np.array(v) == 6) if len(v) else np.nan)

    # 6. Subgroups used throughout the project.
    # PL: 6. Podgrupy używane w całym projekcie.
    low, high = AMBIGUOUS_RANGE
    df["is_ambiguous"] = df["mal_mean"].between(low, high)
    # At least one reader below 3 and one above 3: readers disagree on the benign/malignant side.
    # PL: Co najmniej jeden głos < 3 i jeden > 3: czytający nie zgadzają się co do strony (łagodna/złośliwa).
    df["crosses_boundary"] = df["mal_votes"].apply(lambda v: min(v) < 3 < max(v) if len(v) else False)
    # Naive literature label: mean < 3 -> benign (0), mean > 3 -> malignant (1), mean == 3 -> dropped (NaN).
    # PL: "Naiwna" etykieta z literatury: średnia < 3 -> 0, > 3 -> 1, równa 3 -> odrzucona (NaN).
    df["naive_label"] = np.select(
        [df["mal_mean"] < 3, df["mal_mean"] > 3], [0.0, 1.0], default=np.nan
    )

    # 7. Padding and acquisition subgroups.
    # PL: 7. Podgrupy paddingu i akwizycji.
    pad_cols = ["pad_z_low_mm", "pad_z_high_mm", "pad_in_plane_mm"]
    df["pad_max_mm"] = df[pad_cols].max(axis=1)
    df["is_padded"] = df["pad_max_mm"] > 0
    df["slice_group"] = np.where(df["thin_slices"] == 1, "thin", "thick")

    # 8. Patient structure (needed to justify patient-level splitting).
    # PL: 8. Struktura pacjentów (uzasadnienie podziału po pacjencie).
    df["lesions_per_patient"] = df.groupby("patient")["lesion_id"].transform("count")
    df["scans_per_patient"] = df.groupby("patient")["scan_id"].transform("nunique")

    return df


# ===========================================================================
# Stage 3: image pipeline for the 2.5D model
# PL: Etap 3: przetwarzanie obrazów dla modelu 2.5D
# ===========================================================================
import torch
import torch.nn.functional as F
import lightning as L
from torch.utils.data import DataLoader, Dataset

# Lung window from the specification and ImageNet statistics (needed by the pretrained ResNet).
# PL: Okno płucne ze specyfikacji i statystyki ImageNet (potrzebne pretrenowanemu ResNetowi).
LUNG_WINDOW: tuple[float, float] = (-1000.0, 400.0)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CACHE_PAD = 4   # air border added around cached planes so that random shifts never leave the array
                # PL: ramka powietrza dookoła płaszczyzn, żeby losowe przesunięcia nie wychodziły poza tablicę


def central_planes(cube: np.ndarray) -> np.ndarray:
    """Three orthogonal planes through the lesion centre: axial, coronal, sagittal, each 96 x 96.

    The centre lies between voxels 47 and 48, so each plane is the mean of slices 47 and 48.
    PL: Trzy prostopadłe przekroje przez środek zmiany (osiowy, czołowy, strzałkowy), każdy 96 x 96.
    PL: Środek leży między wokselami 47 i 48, więc każdy przekrój to średnia warstw 47 i 48.
    """
    c = cube.astype(np.float32)
    axial = (c[47] + c[48]) / 2
    coronal = (c[:, 47, :] + c[:, 48, :]) / 2
    sagittal = (c[:, :, 47] + c[:, :, 48]) / 2
    return np.stack([axial, coronal, sagittal]).round().astype(np.int16)


def build_planes_cache(df: pd.DataFrame, cubes_dir: str | Path, out_path: str | Path) -> None:
    """Read every cube once and save its three central planes as one array (N, 3, 96+2p, 96+2p) + lesion order.

    PL: Czyta każdą kostkę raz i zapisuje jej trzy środkowe przekroje w jednej tablicy + kolejność zmian.
    """
    from tqdm.auto import tqdm
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    planes = np.full((len(df), 3, 96 + 2 * CACHE_PAD, 96 + 2 * CACHE_PAD), -1024, dtype=np.int16)
    for i, cube_file in enumerate(tqdm(df["cube_file"], desc="planes cache")):
        cube = np.load(Path(cubes_dir) / cube_file)
        planes[i, :, CACHE_PAD:CACHE_PAD + 96, CACHE_PAD:CACHE_PAD + 96] = central_planes(cube)
    np.save(out_path, planes)
    df[["lesion_id"]].to_csv(out_path.with_suffix(".csv"), index=False)


def load_planes_cache(path: str | Path) -> tuple[np.ndarray, pd.Series]:
    """Load the planes array and the lesion order saved next to it.

    PL: Wczytuje tablicę przekrojów i zapisaną obok kolejność zmian.
    """
    path = Path(path)
    return np.load(path), pd.read_csv(path.with_suffix(".csv"))["lesion_id"]


class NoduleDataset2p5D(Dataset):
    """2.5D input: the three central planes, cropped to `crop_size` mm, windowed, resized to `input_size` px.

    Train-time augmentation: random shift of up to `jitter` voxels and random flips (same for all three planes).
    Targets: mean rating, vote distribution (soft label), naive label (NaN for mean = 3) and the row index.
    PL: Wejście 2.5D: trzy środkowe przekroje przycięte do `crop_size` mm, okno płucne, skalowanie do `input_size` px.
    PL: Augmentacja tylko w treningu: losowe przesunięcie do `jitter` wokseli i losowe odbicia (te same dla 3 przekrojów).
    """

    def __init__(self, planes: np.ndarray, table: pd.DataFrame, crop_size: int, input_size: int,
                 train: bool, jitter: int = 2, imagenet_norm: bool = True):
        self.planes = planes
        # .copy(): pandas may return read-only arrays, which PyTorch cannot wrap safely.
        # PL: .copy(): pandas może zwrócić tablice tylko do odczytu, których PyTorch nie opakuje bezpiecznie.
        self.cache_idx = table["cache_idx"].to_numpy().copy()
        self.mal_mean = table["mal_mean"].to_numpy(np.float32).copy()
        self.votes = table[[f"mal_p{k}" for k in range(1, 6)]].to_numpy(np.float32).copy()
        self.naive = table["naive_label"].to_numpy(np.float32).copy()
        self.crop_size, self.input_size = crop_size, input_size
        self.train, self.jitter, self.imagenet_norm = train, (jitter if train else 0), imagenet_norm

    def __len__(self) -> int:
        return len(self.cache_idx)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        # 1. Crop around the centre (optionally shifted) from the padded cached planes.
        # PL: 1. Wycinamy fragment wokół środka (w treningu lekko przesunięty) z zapisanych przekrojów.
        p = self.planes[self.cache_idx[i]]
        c = CACHE_PAD + 48
        half = self.crop_size // 2
        dy, dx = (np.random.randint(-self.jitter, self.jitter + 1, size=2) if self.jitter else (0, 0))
        x = torch.from_numpy(p[:, c - half + dy:c + half + dy, c - half + dx:c + half + dx].astype(np.float32))

        # 2. Lung window -> [0, 1].
        # PL: 2. Okno płucne -> zakres [0, 1].
        lo, hi = LUNG_WINDOW
        x = (x.clamp(lo, hi) - lo) / (hi - lo)

        # 3. Random flips (train only); the label does not depend on mirror orientation.
        # PL: 3. Losowe odbicia (tylko trening); etykieta nie zależy od odbicia lustrzanego.
        if self.train:
            if np.random.rand() < 0.5:
                x = x.flip(-1)
            if np.random.rand() < 0.5:
                x = x.flip(-2)

        # 4. Resize every crop to the same pixel size (field of view changes, resolution of the input does not).
        # PL: 4. Skalujemy każdy wycinek do tego samego rozmiaru w pikselach (zmienia się pole widzenia, nie rozmiar wejścia).
        x = F.interpolate(x[None], size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)[0]
        if self.imagenet_norm:
            x = (x - IMAGENET_MEAN) / IMAGENET_STD

        return {"x": x, "mal_mean": torch.as_tensor(self.mal_mean[i]), "votes": torch.from_numpy(self.votes[i]),
                "naive": torch.as_tensor(self.naive[i]), "row": torch.as_tensor(i)}


CROP3D_SIZE = 32   # side of the cached 3D crop in voxels (chosen in E4) / PL: bok zapisanego wycinka 3D (wybrany w E4)


def central_crop3d(cube: np.ndarray, size: int = CROP3D_SIZE, pad: int = CACHE_PAD) -> np.ndarray:
    """Central (size + 2*pad)^3 sub-cube around the lesion centre (between voxels 47 and 48).

    PL: Środkowy sześcian o boku size + 2*pad wokół środka zmiany (między wokselami 47 i 48).
    """
    h = size // 2 + pad
    return cube[48 - h:48 + h, 48 - h:48 + h, 48 - h:48 + h].astype(np.int16)


def build_crops3d_cache(df: pd.DataFrame, cubes_dir: str | Path, out_path: str | Path,
                        size: int = CROP3D_SIZE) -> None:
    """Read every cube once and save its central 3D crop (with a shift margin) as one array + lesion order.

    PL: Czyta każdą kostkę raz i zapisuje jej środkowy wycinek 3D (z marginesem na przesunięcia) + kolejność zmian.
    """
    from tqdm.auto import tqdm
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    side = size + 2 * CACHE_PAD
    crops = np.empty((len(df), side, side, side), dtype=np.int16)
    for i, cube_file in enumerate(tqdm(df["cube_file"], desc="3D crops cache")):
        crops[i] = central_crop3d(np.load(Path(cubes_dir) / cube_file), size)
    np.save(out_path, crops)
    df[["lesion_id"]].to_csv(out_path.with_suffix(".csv"), index=False)


class NoduleDataset3D(Dataset):
    """3D input: the central crop_size^3 sub-cube (1 mm voxels, 1 channel), lung window, centred to [-1, 1].

    Train-time augmentation: random shift of up to `jitter` voxels and random flips along each of the three axes.
    PL: Wejście 3D: środkowy sześcian crop_size^3 (woksele 1 mm, 1 kanał), okno płucne, przeskalowanie do [-1, 1].
    PL: Augmentacja tylko w treningu: losowe przesunięcie do `jitter` wokseli i losowe odbicia wzdłuż każdej z 3 osi.
    """

    def __init__(self, crops: np.ndarray, table: pd.DataFrame, crop_size: int, train: bool, jitter: int = 2, **_):
        self.crops = crops
        self.cache_idx = table["cache_idx"].to_numpy().copy()
        self.mal_mean = table["mal_mean"].to_numpy(np.float32).copy()
        self.votes = table[[f"mal_p{k}" for k in range(1, 6)]].to_numpy(np.float32).copy()
        self.naive = table["naive_label"].to_numpy(np.float32).copy()
        self.crop_size, self.train, self.jitter = crop_size, train, (jitter if train else 0)
        self.centre = crops.shape[1] // 2

    def __len__(self) -> int:
        return len(self.cache_idx)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        # 1. Crop (optionally shifted) from the cached sub-cube.
        # PL: 1. Wycinamy (w treningu z przesunięciem) fragment z zapisanego sześcianu.
        v = self.crops[self.cache_idx[i]]
        c, h = self.centre, self.crop_size // 2
        d = np.random.randint(-self.jitter, self.jitter + 1, size=3) if self.jitter else np.zeros(3, dtype=int)
        x = v[c - h + d[0]:c + h + d[0], c - h + d[1]:c + h + d[1], c - h + d[2]:c + h + d[2]].astype(np.float32)
        x = torch.from_numpy(x)

        # 2. Lung window -> [0, 1] -> [-1, 1] (no ImageNet statistics: the 3D network is trained from scratch).
        # PL: 2. Okno płucne -> [0, 1] -> [-1, 1] (bez statystyk ImageNet: sieć 3D uczymy od zera).
        lo, hi = LUNG_WINDOW
        x = (x.clamp(lo, hi) - lo) / (hi - lo) * 2 - 1

        # 3. Random flips along the three axes (train only).
        # PL: 3. Losowe odbicia wzdłuż trzech osi (tylko trening).
        if self.train:
            for axis in range(3):
                if np.random.rand() < 0.5:
                    x = x.flip(axis)

        return {"x": x[None].contiguous(), "mal_mean": torch.as_tensor(self.mal_mean[i]),
                "votes": torch.from_numpy(self.votes[i]), "naive": torch.as_tensor(self.naive[i]),
                "row": torch.as_tensor(i)}


class NoduleDataModule(L.LightningDataModule):
    """Train / inner-validation / prediction loaders for one cross-validation fold.

    num_workers = 0: all planes are already in RAM, so worker processes would only add overhead (lab 2 rule).
    PL: Loadery treningowy / wewnętrzny walidacyjny / predykcyjny dla jednego foldu CV.
    PL: num_workers = 0: wszystkie przekroje są już w RAM, więc procesy robocze tylko dodałyby narzut (zasada z lab 2).
    """

    def __init__(self, planes: np.ndarray, train_table: pd.DataFrame, val_table: pd.DataFrame,
                 predict_table: pd.DataFrame, crop_size: int, input_size: int, batch_size: int,
                 jitter: int = 2, imagenet_norm: bool = True, representation: str = "2.5d"):
        super().__init__()
        self.planes, self.batch_size = planes, batch_size
        # Which dataset class turns the cache into network inputs.
        # PL: Która klasa zbioru zamienia cache na wejście sieci.
        self.dataset_cls = NoduleDataset3D if representation == "3d" else NoduleDataset2p5D
        self.tables = {"train": train_table, "val": val_table, "predict": predict_table}
        self.kw = dict(crop_size=crop_size, input_size=input_size, jitter=jitter, imagenet_norm=imagenet_norm)

    def setup(self, stage: str | None = None) -> None:
        # Build the three datasets; augmentation only in the training one.
        # PL: Tworzymy trzy zbiory; augmentacja tylko w treningowym.
        self.ds = {name: self.dataset_cls(self.planes, t, train=(name == "train"), **self.kw)
                   for name, t in self.tables.items()}

    def train_dataloader(self) -> DataLoader:
        # Shuffle + drop_last (BatchNorm fails on a batch of one).
        # PL: Tasowanie + drop_last (BatchNorm nie działa dla batcha o rozmiarze 1).
        return DataLoader(self.ds["train"], batch_size=self.batch_size, shuffle=True, drop_last=True,
                          num_workers=0, pin_memory=torch.cuda.is_available())

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.ds["val"], batch_size=self.batch_size, shuffle=False, num_workers=0)

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.ds["predict"], batch_size=self.batch_size, shuffle=False, num_workers=0)
