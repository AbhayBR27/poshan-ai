"""Losslessly convert all tabular datasets in data/raw/ into CSV files under data/csv/."""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from pypdf import PdfReader

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_RAW_DIR, PROJECT_ROOT

DATA_CSV_DIR = PROJECT_ROOT / "data" / "csv"

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")

_PDF_BMI_YM_RE = re.compile(
    r"(\d+\s*:\s*\d+)\s+(\d+)\s*†?\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(0\.\d+)\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)
_PDF_BMI_WK_RE = re.compile(
    r"\b(\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(0\.\d+)\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)
_PDF_SFT_P_YM_RE = re.compile(
    r"(\d+\s*:\s*\d+)\s+(\d+)\s*†?\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)
_PDF_SFT_P_WK_RE = re.compile(
    r"\b(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)
_PDF_SFT_Z_YM_RE = re.compile(
    r"(\d+\s*:\s*\d+)\s+(\d+)\s*†?\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)
_PDF_SFT_Z_WK_RE = re.compile(
    r"\b(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)


def _sanitize_name(name: str) -> str:
    return _SANITIZE_RE.sub("_", name.strip()).strip("_")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_pdf_rows(name: str) -> int:
    if "0-13" in name:
        return 14
    if "0-2" in name:
        return 25
    if "2-5" in name:
        return 37
    raise ValueError(f"Unknown WHO PDF range in {name}")


def _extract_who_pdf_table(pdf_path: Path) -> pd.DataFrame:
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    # Strip footer/note numbers that could interfere, and normalize whitespace
    normalized = re.sub(r"\s+", " ", full_text)
    name = pdf_path.name
    expected_n = _expected_pdf_rows(name)

    if name.startswith("bmi-") and "0-13" in name:
        cols = ["Week", "L", "M", "S", "-3 SD", "-2 SD", "-1 SD", "Median", "1 SD", "2 SD", "3 SD"]
        rows = [[int(m.group(1)), *[float(m.group(i)) for i in range(2, 12)]] for m in _PDF_BMI_WK_RE.finditer(normalized)]
    elif name.startswith("bmi-"):
        cols = ["Year_Month", "Month", "L", "M", "S", "-3 SD", "-2 SD", "-1 SD", "Median", "1 SD", "2 SD", "3 SD"]
        rows = [
            [re.sub(r"\s+", "", m.group(1)), int(m.group(2)), *[float(m.group(i)) for i in range(3, 13)]]
            for m in _PDF_BMI_YM_RE.finditer(normalized)
        ]
    elif name.startswith("sft-bfa-") and "-p-" in name and "0-13" in name:
        cols = ["Weeks", "3rd", "15th", "Median", "85th", "97th"]
        rows = [[int(m.group(1)), *[float(m.group(i)) for i in range(2, 7)]] for m in _PDF_SFT_P_WK_RE.finditer(normalized)]
    elif name.startswith("sft-bfa-") and "-p-" in name:
        cols = ["Year_Month", "Months", "3rd", "15th", "Median", "85th", "97th"]
        rows = [
            [re.sub(r"\s+", "", m.group(1)), int(m.group(2)), *[float(m.group(i)) for i in range(3, 8)]]
            for m in _PDF_SFT_P_YM_RE.finditer(normalized)
        ]
    elif name.startswith("sft-bfa-") and "-z-" in name and "0-13" in name:
        cols = ["Weeks", "-3 SD", "-2 SD", "-1 SD", "Median", "1 SD", "2 SD", "3 SD"]
        rows = [[int(m.group(1)), *[float(m.group(i)) for i in range(2, 9)]] for m in _PDF_SFT_Z_WK_RE.finditer(normalized)]
    elif name.startswith("sft-bfa-") and "-z-" in name:
        cols = ["Year_Month", "Months", "-3 SD", "-2 SD", "-1 SD", "Median", "1 SD", "2 SD", "3 SD"]
        rows = [
            [re.sub(r"\s+", "", m.group(1)), int(m.group(2)), *[float(m.group(i)) for i in range(3, 10)]]
            for m in _PDF_SFT_Z_YM_RE.finditer(normalized)
        ]
    else:
        raise ValueError(f"Unsupported PDF table format: {name}")

    df = pd.DataFrame(rows, columns=cols)
    if len(df) != expected_n:
        raise AssertionError(f"{name}: expected {expected_n} rows, parsed {len(df)}")
    return df


def _verify_csv_shape(csv_path: Path, expected_rows: int, expected_cols: int) -> None:
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    # Read header via pandas to get exact column count even if quoted commas exist
    header_df = pd.read_csv(csv_path, nrows=0)
    if len(header_df.columns) != expected_cols:
        raise AssertionError(f"{csv_path.name}: expected {expected_cols} cols, got {len(header_df.columns)}")
    # Fast check for row count via pandas chunking on large files
    actual_rows = sum(len(chunk) for chunk in pd.read_csv(csv_path, usecols=[0], chunksize=50000, low_memory=False))
    if actual_rows != expected_rows:
        raise AssertionError(f"{csv_path.name}: expected {expected_rows} rows, got {actual_rows}")


def convert_all_raw_to_csv(raw_dir: Path = DATA_RAW_DIR, out_dir: Path = DATA_CSV_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    for src in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
        if not src.is_file():
            continue
        ext = src.suffix.lower()

        if ext == ".csv":
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            assert _sha256(src) == _sha256(dst), f"Hash mismatch copying {src.name}"
            manifest_rows.append(
                {
                    "source_file": src.name,
                    "source_type": "csv",
                    "output_file": dst.name,
                    "status": "copied_exact",
                    "rows": None,
                    "cols": None,
                    "notes": "Copied byte-for-byte",
                }
            )

        elif ext == ".xpt":
            df = pd.read_sas(src, format="xport", encoding="latin1")
            dst = out_dir / f"{src.stem}.csv"
            df.to_csv(dst, index=False)
            _verify_csv_shape(dst, len(df), len(df.columns))
            manifest_rows.append(
                {
                    "source_file": src.name,
                    "source_type": "xpt",
                    "output_file": dst.name,
                    "status": "converted",
                    "rows": len(df),
                    "cols": len(df.columns),
                    "notes": "SAS XPORT lossless conversion (encoding=latin1)",
                }
            )

        elif ext == ".dta":
            df = pd.read_stata(src, convert_categoricals=False)
            dst = out_dir / f"{src.stem}.csv"
            df.to_csv(dst, index=False)
            _verify_csv_shape(dst, len(df), len(df.columns))

            # Also preserve Stata embedded variable & value labels in companion CSVs
            with pd.io.stata.StataReader(src) as reader:
                var_labels = reader.variable_labels()
                val_labels = reader.value_labels()

            var_df = pd.DataFrame(
                [{"variable": k, "label": v} for k, v in var_labels.items()]
            )
            var_dst = out_dir / f"{src.stem}__variable_labels.csv"
            var_df.to_csv(var_dst, index=False)

            val_rows = [
                {"label_set": lbl_name, "code": code, "label": text}
                for lbl_name, mapping in val_labels.items()
                for code, text in mapping.items()
            ]
            val_df = pd.DataFrame(val_rows, columns=["label_set", "code", "label"])
            val_dst = out_dir / f"{src.stem}__value_labels.csv"
            val_df.to_csv(val_dst, index=False)

            manifest_rows.append(
                {
                    "source_file": src.name,
                    "source_type": "dta",
                    "output_file": f"{dst.name}; {var_dst.name}; {val_dst.name}",
                    "status": "converted",
                    "rows": len(df),
                    "cols": len(df.columns),
                    "notes": "Raw numeric/string values preserved + variable & value label codebooks exported",
                }
            )

        elif ext == ".xlsx":
            sheets = pd.read_excel(src, sheet_name=None)
            multi = len(sheets) > 1
            for sheet_name, df in sheets.items():
                if multi:
                    out_name = f"{src.stem}__{_sanitize_name(sheet_name)}.csv"
                else:
                    out_name = f"{src.stem}.csv"
                dst = out_dir / out_name
                df.to_csv(dst, index=False)
                if len(df.columns) > 0:
                    _verify_csv_shape(dst, len(df), len(df.columns))
                manifest_rows.append(
                    {
                        "source_file": src.name,
                        "source_type": "xlsx",
                        "output_file": dst.name,
                        "status": "converted",
                        "rows": len(df),
                        "cols": len(df.columns),
                        "notes": f"Sheet: {sheet_name}",
                    }
                )

        elif ext == ".pdf":
            if src.name.startswith("cht-"):
                manifest_rows.append(
                    {
                        "source_file": src.name,
                        "source_type": "pdf_chart",
                        "output_file": "",
                        "status": "skipped_visual_chart",
                        "rows": None,
                        "cols": None,
                        "notes": "WHO graphical growth-curve chart (no tabular data)",
                    }
                )
            else:
                df = _extract_who_pdf_table(src)
                dst = out_dir / f"{src.stem}.csv"
                df.to_csv(dst, index=False)
                _verify_csv_shape(dst, len(df), len(df.columns))
                manifest_rows.append(
                    {
                        "source_file": src.name,
                        "source_type": "pdf_table",
                        "output_file": dst.name,
                        "status": "converted",
                        "rows": len(df),
                        "cols": len(df.columns),
                        "notes": "WHO tabular PDF extracted & row-count verified",
                    }
                )

        else:
            manifest_rows.append(
                {
                    "source_file": src.name,
                    "source_type": ext.lstrip(".") or "other",
                    "output_file": "",
                    "status": "skipped_metadata_file",
                    "rows": None,
                    "cols": None,
                    "notes": "Documentation / Stata dictionary / frequency metadata file",
                }
            )

    manifest_df = pd.DataFrame(manifest_rows)

    # Remove exact SHA-256 duplicate CSVs (keep the first canonical name alphabetically)
    seen_hashes: dict[str, str] = {}
    for p in sorted(out_dir.glob("*.csv"), key=lambda x: (len(x.name), x.name.lower())):
        if p.name == "_conversion_manifest.csv":
            continue
        file_hash = _sha256(p)
        if file_hash in seen_hashes:
            canonical = seen_hashes[file_hash]
            p.unlink()
            mask = manifest_df["output_file"] == p.name
            manifest_df.loc[mask, "status"] = "skipped_duplicate"
            manifest_df.loc[mask, "output_file"] = ""
            manifest_df.loc[mask, "notes"] = f"Exact SHA-256 duplicate of {canonical}"
        else:
            seen_hashes[file_hash] = p.name

    manifest_df.to_csv(out_dir / "_conversion_manifest.csv", index=False)
    return manifest_df


def main() -> None:
    manifest = convert_all_raw_to_csv()
    counts = manifest["status"].value_counts().to_dict()
    csv_count = len(list(DATA_CSV_DIR.glob("*.csv")))
    print(f"Finished raw -> CSV conversion into {DATA_CSV_DIR}")
    print(f"Status summary: {counts}")
    print(f"Total CSV files in {DATA_CSV_DIR}: {csv_count}")


if __name__ == "__main__":
    main()
