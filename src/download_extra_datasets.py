"""Download open-access nutrition datasets (CDC NHANES 1999-2013 & Zenodo child/MUAC cohorts) and convert losslessly to CSV."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT
from src.convert_raw_to_csv import _sanitize_name, _sha256, _verify_csv_shape

EXTRA_CSV_DIR = PROJECT_ROOT / "data" / "extra_csv"

NHANES_CYCLES: list[tuple[str, str, list[str]]] = [
    ("2021", "_L", ["CBC_L.xpt", "DBQ_L.xpt"]),
    ("2017", "P_", ["P_CBC.xpt", "P_DBQ.xpt"]),
    ("2015", "_I", ["CBC_I.xpt", "DBQ_I.xpt"]),
    ("2013", "_H", ["DEMO_H.xpt", "BMX_H.xpt", "DR1TOT_H.xpt", "FSQ_H.xpt", "PAQ_H.xpt", "CBC_H.xpt", "DBQ_H.xpt"]),
    ("2011", "_G", ["DEMO_G.xpt", "BMX_G.xpt", "DR1TOT_G.xpt", "FSQ_G.xpt", "PAQ_G.xpt", "CBC_G.xpt", "DBQ_G.xpt"]),
    ("2009", "_F", ["DEMO_F.xpt", "BMX_F.xpt", "DR1TOT_F.xpt", "FSQ_F.xpt", "PAQ_F.xpt", "CBC_F.xpt", "DBQ_F.xpt"]),
    ("2007", "_E", ["DEMO_E.xpt", "BMX_E.xpt", "DR1TOT_E.xpt", "FSQ_E.xpt", "PAQ_E.xpt", "CBC_E.xpt", "DBQ_E.xpt"]),
    ("2005", "_D", ["DEMO_D.xpt", "BMX_D.xpt", "DR1TOT_D.xpt", "FSQ_D.xpt", "PAQ_D.xpt", "CBC_D.xpt", "DBQ_D.xpt"]),
    ("2003", "_C", ["DEMO_C.xpt", "BMX_C.xpt", "DR1TOT_C.xpt", "FSQ_C.xpt", "PAQ_C.xpt", "L25_C.xpt", "DBQ_C.xpt"]),
    ("2001", "_B", ["DEMO_B.xpt", "BMX_B.xpt", "DRXTOT_B.xpt", "FSQ_B.xpt", "PAQ_B.xpt", "L25_B.xpt", "DBQ_B.xpt"]),
    ("1999", "", ["DEMO.xpt", "BMX.xpt", "DRXTOT.xpt", "FSQ.xpt", "PAQ.xpt", "LAB25.xpt", "DBQ.xpt"]),
]

ZENODO_RECORDS = ["7938179", "7294745", "4947709", "20460015"]
FIGSHARE_ARTICLES = ["5785878", "12236789", "10074344"]


def _download_file(client: httpx.Client, url: str, dest: Path) -> None:
    with client.stream("GET", url, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)


def _convert_file_to_csv(
    src: Path,
    out_dir: Path,
    source_url: str,
    prefix: str,
    manifest_rows: list[dict[str, Any]],
) -> None:
    ext = src.suffix.lower()
    stem = f"{prefix}{src.stem}"

    if ext == ".xpt":
        df = pd.read_sas(src, format="xport", encoding="latin1")
        dst = out_dir / f"{stem}.csv"
        df.to_csv(dst, index=False)
        _verify_csv_shape(dst, len(df), len(df.columns))
        manifest_rows.append(
            {
                "source": source_url,
                "source_file": src.name,
                "output_file": dst.name,
                "status": "converted",
                "rows": len(df),
                "cols": len(df.columns),
                "notes": "CDC NHANES SAS XPORT lossless conversion (encoding=latin1)",
            }
        )

    elif ext == ".dta":
        df = pd.read_stata(src, convert_categoricals=False)
        dst = out_dir / f"{stem}.csv"
        df.to_csv(dst, index=False)
        _verify_csv_shape(dst, len(df), len(df.columns))

        with pd.io.stata.StataReader(src) as reader:
            var_labels = reader.variable_labels()
            val_labels = reader.value_labels()

        var_dst = out_dir / f"{stem}__variable_labels.csv"
        pd.DataFrame([{"variable": k, "label": v} for k, v in var_labels.items()]).to_csv(var_dst, index=False)

        val_dst = out_dir / f"{stem}__value_labels.csv"
        val_rows = [
            {"label_set": lbl_name, "code": code, "label": text}
            for lbl_name, mapping in val_labels.items()
            for code, text in mapping.items()
        ]
        pd.DataFrame(val_rows, columns=["label_set", "code", "label"]).to_csv(val_dst, index=False)

        manifest_rows.append(
            {
                "source": source_url,
                "source_file": src.name,
                "output_file": f"{dst.name}; {var_dst.name}; {val_dst.name}",
                "status": "converted",
                "rows": len(df),
                "cols": len(df.columns),
                "notes": "Stata DTA lossless conversion + variable/value label codebooks",
            }
        )

    elif ext in (".xlsx", ".xls"):
        engine = "xlrd" if ext == ".xls" else None
        sheets = pd.read_excel(src, sheet_name=None, engine=engine)
        multi = len(sheets) > 1
        for sheet_name, df in sheets.items():
            out_name = f"{stem}__{_sanitize_name(sheet_name)}.csv" if multi else f"{stem}.csv"
            dst = out_dir / out_name
            df.to_csv(dst, index=False)
            if len(df.columns) > 0:
                _verify_csv_shape(dst, len(df), len(df.columns))
            manifest_rows.append(
                {
                    "source": source_url,
                    "source_file": src.name,
                    "output_file": dst.name,
                    "status": "converted",
                    "rows": len(df),
                    "cols": len(df.columns),
                    "notes": f"Excel ({ext}) sheet: {sheet_name}",
                }
            )

    elif ext == ".csv":
        dst = out_dir / f"{stem}.csv"
        shutil.copy2(src, dst)
        assert _sha256(src) == _sha256(dst), f"Hash mismatch copying {src.name}"
        hdr = pd.read_csv(dst, nrows=0, encoding_errors="replace")
        nrows = sum(
            len(ch)
            for ch in pd.read_csv(
                dst, usecols=[0], chunksize=50000, low_memory=False, encoding_errors="replace"
            )
        )
        manifest_rows.append(
            {
                "source": source_url,
                "source_file": src.name,
                "output_file": dst.name,
                "status": "copied_exact",
                "rows": nrows,
                "cols": len(hdr.columns),
                "notes": "Copied byte-for-byte",
            }
        )


def download_and_convert_all(out_dir: Path = EXTRA_CSV_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="poshan_extra_") as tmp_str:
        tmp_dir = Path(tmp_str)
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            # 1) Historical CDC NHANES cycles (1999-2013)
            for yr, suffix, files in NHANES_CYCLES:
                prefix = "NHANES_1999_" if suffix == "" else ""
                for fname in files:
                    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{yr}/DataFiles/{fname}"
                    local_path = tmp_dir / f"{prefix}{fname}"
                    print(f"Downloading {fname} ({yr})...", flush=True)
                    _download_file(client, url, local_path)
                    _convert_file_to_csv(local_path, out_dir, url, prefix="", manifest_rows=manifest_rows)
                    local_path.unlink(missing_ok=True)

            # 2) Open-access Zenodo child anthropometry / MUAC / India NFHS datasets
            for rec_id in ZENODO_RECORDS:
                rec_resp = client.get(f"https://zenodo.org/api/records/{rec_id}")
                rec_resp.raise_for_status()
                rec_data = rec_resp.json()
                for fmeta in rec_data.get("files", []):
                    key = fmeta["key"]
                    url = fmeta["links"]["self"]
                    if key.lower().endswith(".zip"):
                        import zipfile

                        zip_path = tmp_dir / _sanitize_name(key)
                        print(f"Downloading Zenodo {rec_id} zip: {key}...", flush=True)
                        _download_file(client, url, zip_path)
                        with zipfile.ZipFile(zip_path) as zf:
                            for member in zf.namelist():
                                if not any(member.lower().endswith(e) for e in (".dta", ".xlsx", ".xls", ".csv")):
                                    continue
                                member_name = Path(member).name
                                extracted = tmp_dir / _sanitize_name(member_name)
                                with zf.open(member) as src_f, open(extracted, "wb") as dst_f:
                                    shutil.copyfileobj(src_f, dst_f)
                                _convert_file_to_csv(
                                    extracted,
                                    out_dir,
                                    f"{url}#{member}",
                                    prefix=f"zenodo_{rec_id}__",
                                    manifest_rows=manifest_rows,
                                )
                                extracted.unlink(missing_ok=True)
                        zip_path.unlink(missing_ok=True)
                        continue
                    if not any(key.lower().endswith(e) for e in (".dta", ".xlsx", ".xls", ".csv")):
                        continue
                    local_path = tmp_dir / _sanitize_name(key)
                    print(f"Downloading Zenodo {rec_id}: {key}...", flush=True)
                    _download_file(client, url, local_path)
                    _convert_file_to_csv(
                        local_path,
                        out_dir,
                        url,
                        prefix=f"zenodo_{rec_id}__",
                        manifest_rows=manifest_rows,
                    )
                    local_path.unlink(missing_ok=True)

            # 3) Open-access Figshare Indian MUAC & nutrition datasets
            for aid in FIGSHARE_ARTICLES:
                art_resp = client.get(f"https://api.figshare.com/v2/articles/{aid}")
                art_resp.raise_for_status()
                for fmeta in art_resp.json().get("files", []):
                    fname = fmeta["name"]
                    if not any(fname.lower().endswith(e) for e in (".dta", ".xlsx", ".xls", ".csv")):
                        continue
                    url = fmeta["download_url"]
                    local_path = tmp_dir / _sanitize_name(fname)
                    print(f"Downloading Figshare {aid}: {fname}...", flush=True)
                    _download_file(client, url, local_path)
                    _convert_file_to_csv(
                        local_path,
                        out_dir,
                        url,
                        prefix=f"figshare_{aid}__",
                        manifest_rows=manifest_rows,
                    )
                    local_path.unlink(missing_ok=True)

    manifest_df = pd.DataFrame(manifest_rows)

    # Exact SHA-256 deduplication inside out_dir
    seen_hashes: dict[str, str] = {}
    for p in sorted(out_dir.glob("*.csv"), key=lambda x: (len(x.name), x.name.lower())):
        if p.name == "_download_manifest.csv":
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

    manifest_df.to_csv(out_dir / "_download_manifest.csv", index=False)
    return manifest_df


def main() -> None:
    manifest = download_and_convert_all()
    counts = manifest["status"].value_counts().to_dict()
    total_csvs = len(list(EXTRA_CSV_DIR.glob("*.csv")))
    print(f"Completed extra dataset downloads -> {EXTRA_CSV_DIR}")
    print(f"Status summary: {counts}")
    print(f"Total CSV files in {EXTRA_CSV_DIR}: {total_csvs}")


if __name__ == "__main__":
    main()
