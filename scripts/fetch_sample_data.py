# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

#!/usr/bin/env python3
"""
Download CCS data from PubChem.

Default: a CCS sample from the CCSbase source.  For each hard-coded PubChem CID the script fetches CCS values from the
CCSbase source and the corresponding SMILES.  Each (CID, adduct) pair
becomes one row; replicate measurements are averaged.

Supported adducts: [M+H]+, [M-H]-, [M+Na]+

The output CSV contains one row per (molecule, adduct) combination
(185 rows for the default CID list).
Output CSV columns: index, smiles, adducts, label

--ccsbench_pubchem: the CCSBench subset available in PubChem
(5,941 rows).  Each row of the pointer file (pubchem_cid, adduct, anid, ref,
k, n) points to one PubChem CCS value: within annotation `anid`, among the
`adduct` values whose data block cites `ref`, the k-th smallest of the n
values present at release.  `index` is the 0-based pointer row.  SMILES are
PubChem's, with the largest fragment kept, neutralised and canonicalised by
RDKit.  Rows PubChem can no longer resolve are omitted and reported, and a
warning lists rows whose data block no longer holds n values.

Usage
-----
    python scripts/fetch_sample_data.py
    python scripts/fetch_sample_data.py -o my_out.csv
    python scripts/fetch_sample_data.py --ccsbench_pubchem
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

# 100 PubChem CIDs with CCSbase measurements (fixed sample, seed 42)
SAMPLE_CIDS = [
    243, 834, 863, 2343, 2378, 2381, 2520, 2581, 2896, 3052, 3410, 3759,
    3779, 3783, 3827, 4034, 4169, 4192, 4497, 4624, 4680, 4977, 5011, 5029,
    5387, 5419, 5504, 5509, 5533, 5879, 5944, 5960, 6291, 6293, 6613, 6723,
    6912, 7027, 7091, 8567, 9687, 9700, 9903, 10250, 10685, 11128, 18381,
    38853, 39965, 65063, 65188, 66461, 67069, 68741, 69867, 74706, 92180,
    92803, 102175, 182362, 439377, 440049, 440707, 440735, 443943, 444679,
    629853, 2761491, 4778266, 5280581, 5281542, 5281807, 5390108, 5460662,
    5464170, 5935070, 5946498, 6708739, 6708809, 21596360, 23728435,
    40490664, 52925136, 54675839, 75302455, 90657965, 135398619, 135398646,
    135398737, 135409400, 136212488, 171114866, 171114940, 171114985,
    171115065, 171115068, 171115083, 171115092, 171115131, 171115212,
]

# PubChem API endpoints
PUG_VIEW_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
    "?source=CCSbase"
)
PROPS_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}/"
    "property/SMILES/JSON"
)

ANNOTATIONS_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON"
    "?heading=Collision%20Cross%20Section&heading_type=Compound&page={page}"
)
CCSBENCH_DIR = Path(__file__).resolve().parent.parent / "data" / "fetch_input"

TARGET_ADDUCTS  = {"[M+H]+", "[M-H]-", "[M+Na]+"}
PROPS_BATCH_SIZE = 100
REQUEST_DELAY    = 0.34   # ~3 requests/s — PubChem's recommended rate limit

# Matches lines like "154.23 Å² [M+H]+"  (Å = U+212B, ² = U+00B2)
CCS_RE = re.compile(r"^([\d.]+)\s*\u212b\u00b2\s*(\[M[^\]]+\][\+\-])")
# Same, also accepting U+00C5 for Å and multiply charged adducts
CCS_ANY_RE = re.compile(r"^\s*([0-9.]+)\s*[\u212b\u00c5]\u00b2\s*(\[[^\]]+\][0-9]*[+-]+)")


def fetch_json(url: str) -> dict:
    """GET url, wait for the polite delay, and return parsed JSON.

    Retries with backoff on rate limits (429) and transient server errors.
    """
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    for attempt in range(6):
        time.sleep(REQUEST_DELAY)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError) as exc:
            if getattr(exc, "code", 503) not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            time.sleep(2 ** attempt)


def find_section(obj, heading: str) -> dict | None:
    """Recursively find the first dict with TOCHeading == heading."""
    if isinstance(obj, dict):
        if obj.get("TOCHeading") == heading:
            return obj
        for v in obj.values():
            result = find_section(v, heading)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for item in obj:
            result = find_section(item, heading)
            if result is not None:
                return result
    return None


def fetch_properties(cids: list[int]) -> dict[int, str]:
    """Return {cid: isomeric_smiles} for all CIDs, fetched in one batch."""
    result: dict[int, str] = {}
    for i in range(0, len(cids), PROPS_BATCH_SIZE):
        batch = cids[i: i + PROPS_BATCH_SIZE]
        url = PROPS_URL.format(cids=",".join(str(c) for c in batch))
        print(f"  Fetching SMILES for {len(batch)} CIDs …", flush=True)
        try:
            data = fetch_json(url)
            for prop in data.get("PropertyTable", {}).get("Properties", []):
                smiles = prop.get("SMILES", "")
                if smiles:
                    result[prop["CID"]] = smiles
        except Exception as exc:
            print(f"  Warning: SMILES batch failed: {exc}", file=sys.stderr)
    return result


def fetch_ccs_for_cid(cid: int) -> dict[str, float]:
    """Return {adduct: mean_ccs} from the CCSbase record for cid."""
    url = PUG_VIEW_URL.format(cid=cid)
    try:
        data = fetch_json(url)
    except Exception as exc:
        print(f"  Warning: CCS fetch failed for CID {cid}: {exc}", file=sys.stderr)
        return {}

    sec = find_section(data, "Collision Cross Section")
    if sec is None:
        return {}

    # Collect all replicate measurements per adduct, then average
    raw: dict[str, list[float]] = defaultdict(list)
    for info in sec.get("Information", []):
        for sv in info.get("Value", {}).get("StringWithMarkup", []):
            m = CCS_RE.match(sv.get("String", ""))
            if m and m.group(2) in TARGET_ADDUCTS:
                raw[m.group(2)].append(float(m.group(1)))

    return {adduct: sum(vals) / len(vals) for adduct, vals in raw.items()}


def fetch_all_ccs() -> dict[tuple[int, str, str, str], list[float]]:
    """Return {(cid, anid, adduct, ref): sorted CCS values} for all PubChem CCS annotations."""
    values: dict[tuple[int, str, str, str], list[float]] = defaultdict(list)
    page, pages = 1, 1
    while page <= pages:
        ann = fetch_json(ANNOTATIONS_URL.format(page=page))["Annotations"]
        pages = ann["TotalPages"]
        print(f"  CCS annotations: page {page}/{pages}", flush=True)
        for rec in ann["Annotation"]:
            for block in rec.get("Data", []):
                ref = (block.get("Reference") or [""])[0].split(" | ")[0]
                for sv in block.get("Value", {}).get("StringWithMarkup", []):
                    m = CCS_ANY_RE.match(sv.get("String", ""))
                    if m:
                        for cid in rec.get("LinkedRecords", {}).get("CID", []):
                            values[(cid, str(rec["ANID"]), m.group(2), ref)].append(float(m.group(1)))
        page += 1
    return {key: sorted(vals) for key, vals in values.items()}


def fetch_ccsbench(pointers: str, output: str) -> None:
    """Rebuild the CCSBench subset from the pointer file."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")

    with open(pointers, newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"Fetching {len(rows)} CCSBench rows from PubChem …")
    ccs = fetch_all_ccs()

    lfc, uncharger = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    smiles: dict[int, str] = {}
    for cid, smi in fetch_properties(sorted({int(r["pubchem_cid"]) for r in rows})).items():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            smiles[cid] = Chem.MolToSmiles(uncharger.uncharge(lfc.choose(mol)))

    missing: list[int] = []
    changed: list[str] = []
    with open(output, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "smiles", "adducts", "label"])
        for idx, r in enumerate(rows):
            cid, k, n = int(r["pubchem_cid"]), int(r["k"]), int(r["n"])
            vals = ccs.get((cid, r["anid"], r["adduct"], r["ref"]), [])
            if vals and len(vals) != n:
                changed.append(f"{idx} (n {n}->{len(vals)})")
            if k > len(vals) or cid not in smiles:
                missing.append(idx)
                continue
            writer.writerow([idx, smiles[cid], r["adduct"], vals[k - 1]])

    print(f"Done. {len(rows) - len(missing)}/{len(rows)} rows written to {output}.")
    if missing:
        print(f"  Warning: not found in PubChem (pointer rows): {missing}", file=sys.stderr)
    if changed:
        print(f"  Warning: PubChem added or removed values in the data block of {len(changed)} rows "
              f"since release; their labels may come from a different measurement (pointer rows): "
              f"{', '.join(changed)}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="data/data.csv",
                        help="Output CSV path (default: data/data.csv)")
    parser.add_argument("--ccsbench_pubchem", action="store_true",
                        help="Download the CCSBench subset from PubChem (5,941 rows) "
                             "instead of the 185-row sample; requires RDKit")
    parser.add_argument("--pointers", default=str(CCSBENCH_DIR / "ccsbench_cid_adduct.csv"),
                        help="--ccsbench_pubchem pointer file (default: data/fetch_input/ccsbench_cid_adduct.csv)")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if args.ccsbench_pubchem:
        fetch_ccsbench(args.pointers, args.output)
        return

    print(f"Fetching data for {len(SAMPLE_CIDS)} CIDs from PubChem …")

    smiles_map = fetch_properties(SAMPLE_CIDS)
    missing = set(SAMPLE_CIDS) - smiles_map.keys()
    if missing:
        print(f"  Warning: no SMILES found for CIDs: {sorted(missing)}", file=sys.stderr)

    print("Fetching CCSbase values per CID …")
    rows: list[tuple[int, str, str, float]] = []
    for i, cid in enumerate(sorted(SAMPLE_CIDS), 1):
        if cid not in smiles_map:
            continue
        print(f"  [{i}/{len(SAMPLE_CIDS)}] CID {cid} …", flush=True)
        ccs_map = fetch_ccs_for_cid(cid)
        for adduct, ccs in sorted(ccs_map.items()):
            rows.append((cid, smiles_map[cid], adduct, ccs))

    print(f"Writing {len(rows)} rows to {args.output} …")
    with open(args.output, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["index", "smiles", "adducts", "label"])
        for idx, (cid, smiles, adduct, ccs) in enumerate(rows):
            writer.writerow([idx, smiles, adduct, ccs])

    print(f"Done. {len(rows)} rows written to {args.output}.")


if __name__ == "__main__":
    main()
