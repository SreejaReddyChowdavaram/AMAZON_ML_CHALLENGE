"""
src/normalization.py — Multi-view normalization for business entities.

Produces multiple representations of each field, from raw to aggressively
compacted.  No information is destroyed: raw fields are always preserved.

Country is treated as an OPEN SET — no hardcoded {US, India}.

Run:  python -m src.normalization
"""

import re
import unicodedata
import pandas as pd
import numpy as np
from typing import Optional

# ---------------------------------------------------------------------------
# Business-name normalization tables (language-agnostic)
# ---------------------------------------------------------------------------
LEGAL_SUFFIX_MAP = {
    # English
    "corp": "corporation",
    "inc": "incorporated",
    "llc": "",
    "llp": "",
    "ltd": "limited",
    "pvt": "private",
    "co": "company",
    "assoc": "associates",
    "intl": "international",
    "natl": "national",
    "govt": "government",
    "dept": "department",
    "svcs": "services",
    "svc": "service",
    "mfg": "manufacturing",
    "mgmt": "management",
    "grp": "group",
    "hldgs": "holdings",
    "tech": "technology",
    "techs": "technologies",
    "sys": "systems",
    "soln": "solutions",
    "solns": "solutions",
    "enterpr": "enterprises",
    "ent": "enterprises",
    "assn": "association",
    "univ": "university",
    "hosp": "hospital",
    "pharm": "pharmacy",
    "ctr": "center",
    "cntr": "center",
    "fdn": "foundation",
    "fndn": "foundation",
}

ADDRESS_ABBREV_MAP = {
    # Directional
    "n": "north", "s": "south", "e": "east", "w": "west",
    "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest",
    # Street types
    "st": "street", "ave": "avenue", "blvd": "boulevard", "dr": "drive",
    "rd": "road", "ln": "lane", "ct": "court", "cir": "circle",
    "pl": "place", "pkwy": "parkway", "hwy": "highway", "trl": "trail",
    "wy": "way", "ter": "terrace", "sq": "square",
    # Units
    "apt": "apartment", "ste": "suite", "fl": "floor", "bldg": "building",
    "rm": "room", "dept": "department", "ofc": "office",
    # Misc
    "mt": "mount", "ft": "fort", "jn": "junction", "jct": "junction",
    "po": "post office",
}

COUNTRY_NORM_MAP = {
    "us": "us", "usa": "us", "united states": "us",
    "united states of america": "us", "u.s.": "us", "u.s.a.": "us",
    "india": "india", "in": "india",
    "france": "france", "fr": "france",
    "uk": "uk", "united kingdom": "uk", "gb": "uk", "great britain": "uk",
    "canada": "canada", "ca": "canada",
    "germany": "germany", "de": "germany", "deutschland": "germany",
    "japan": "japan", "jp": "japan",
    "china": "china", "cn": "china",
    "australia": "australia", "au": "australia",
    "brazil": "brazil", "br": "brazil",
}


# ──────────────────────────────────────────────────────────────────────
# Core normalization functions
# ──────────────────────────────────────────────────────────────────────

def _unicode_normalize(text: str) -> str:
    """NFC → NFKD → strip accents → NFC again."""
    text = unicodedata.normalize("NFKD", text)
    # Remove combining characters (accents) but keep base letters
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", text)


def _basic_clean(text: str) -> str:
    """Lowercase, unicode normalize, collapse whitespace."""
    if not text or not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = _unicode_normalize(text)
    # Replace & with 'and'
    text = text.replace("&", " and ")
    # Replace common punctuation with space
    text = re.sub(r"[/\\|]+", " ", text)
    # Remove most punctuation but keep hyphens and apostrophes initially
    text = re.sub(r"[^\w\s\-']", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_name(raw: str) -> str:
    """
    Normalize a business name → name_norm.
    
    Lowercased, unicode-cleaned, abbreviations expanded, whitespace collapsed.
    """
    text = _basic_clean(raw)
    if not text:
        return ""
    # Expand legal suffixes
    tokens = text.split()
    expanded = []
    for tok in tokens:
        clean_tok = tok.strip(".-,'\"")
        if clean_tok in LEGAL_SUFFIX_MAP:
            replacement = LEGAL_SUFFIX_MAP[clean_tok]
            if replacement:
                expanded.append(replacement)
            # else: drop empty expansions (e.g., LLC → "")
        else:
            expanded.append(tok)
    text = " ".join(expanded)
    # Remove possessive 's
    text = re.sub(r"'s\b", "", text)
    # Remove remaining apostrophes
    text = text.replace("'", "")
    # Collapse whitespace again
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compact_name(norm: str) -> str:
    """
    Aggressively compact a normalized name → name_compact.
    
    Alphanumeric only, no spaces, no punctuation.
    Used for exact-match blocking.
    """
    return re.sub(r"[^a-z0-9]", "", norm)


def tokenize_name(norm: str) -> str:
    """
    Tokenize a normalized name → name_tokens (space-separated, sorted).
    
    Sorting makes token overlap comparison order-invariant.
    Duplicates are removed.
    """
    if not norm:
        return ""
    tokens = sorted(set(norm.split()))
    return " ".join(tokens)


def normalize_address(raw: str) -> str:
    """
    Normalize a business address → address_norm.
    
    Lowercased, abbreviations expanded, numbers preserved, whitespace collapsed.
    """
    text = _basic_clean(raw)
    if not text:
        return ""
    # Expand address abbreviations (only standalone tokens)
    tokens = text.split()
    expanded = []
    for tok in tokens:
        clean_tok = tok.strip(".-,")
        if clean_tok in ADDRESS_ABBREV_MAP:
            expanded.append(ADDRESS_ABBREV_MAP[clean_tok])
        else:
            expanded.append(tok)
    text = " ".join(expanded)
    # Normalize comma-space patterns
    text = re.sub(r"\s*,\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compact_address(norm: str) -> str:
    """
    Aggressively compact a normalized address → address_compact.
    
    Alphanumeric only, no spaces.
    """
    return re.sub(r"[^a-z0-9]", "", norm)


def tokenize_address(norm: str) -> str:
    """
    Tokenize a normalized address → address_tokens (sorted, deduped).
    """
    if not norm:
        return ""
    tokens = sorted(set(norm.split()))
    return " ".join(tokens)


def extract_numbers(text: str) -> str:
    """Extract all numeric sequences from text (for address number matching)."""
    if not text:
        return ""
    numbers = re.findall(r"\d+", text)
    return " ".join(numbers)


def extract_postal_code(text: str) -> str:
    """
    Extract postal/ZIP/PIN code from text for ANY country worldwide.
    
    Handles:
    - US ZIP+4 (12345-6789)
    - UK alphanumeric (e.g., SW1A 1AA, EC1A 1BB)
    - Canada alphanumeric (e.g., M5V 2T6, K1A 0B1)
    - Hyphenated international (e.g., Japan 123-4567, Poland 12-345)
    - Global numeric: 3 to 8 digits (covers Australia 4, US/France/Germany 5,
      India/China 6, Japan/Israel 7, etc.)
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Alphanumeric formats (UK, Canada)
    uk_ca = re.findall(r"\b([a-zA-Z]{1,2}\d[a-zA-Z\d]?\s*\d[a-zA-Z]{2}|[a-zA-Z]\d[a-zA-Z]\s*\d[a-zA-Z]\d)\b", text)
    if uk_ca:
        return re.sub(r"\s+", "", uk_ca[-1]).lower()

    # 2. US ZIP+4 (e.g., 90210-1234)
    m = re.search(r"\b(\d{5})[-\s](\d{4})\b", text)
    if m:
        return m.group(1)

    # 3. Hyphenated codes (e.g., Japan 123-4567, Poland 12-345)
    hyph = re.findall(r"\b\d{2,4}-\d{3,4}\b", text)
    if hyph:
        return hyph[-1].replace("-", "")

    # 4. Global numeric postal codes (3 to 8 digits, e.g., 4-digit AU/CH, 5-digit US/FR, 6-digit IN/CN)
    codes = re.findall(r"\b\d{3,8}\b", text)
    if codes:
        return codes[-1]

    return ""


def normalize_country(raw: str) -> str:
    """
    Normalize country to a canonical lowercase label.
    
    OPEN SET: unknown countries are lowercased and returned as-is.
    """
    if not raw or not isinstance(raw, str):
        return ""
    text = raw.strip().lower()
    text = re.sub(r"[^a-z\s.]", "", text).strip()
    return COUNTRY_NORM_MAP.get(text, text)


# ──────────────────────────────────────────────────────────────────────
# Batch normalization for DataFrames
# ──────────────────────────────────────────────────────────────────────

def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all normalization views to a source DataFrame.
    
    Input columns: entity_id, business_name, business_address, country
    Output adds: name_raw, name_norm, name_compact, name_tokens,
                 address_raw, address_norm, address_compact, address_tokens,
                 country_raw, country_norm,
                 address_numbers, postal_code
    """
    out = df.copy()

    # Preserve raw fields
    out["name_raw"] = out["business_name"].fillna("")
    out["address_raw"] = out["business_address"].fillna("")
    out["country_raw"] = out["country"].fillna("")

    # Name views
    out["name_norm"] = out["name_raw"].apply(normalize_name)
    out["name_compact"] = out["name_norm"].apply(compact_name)
    out["name_tokens"] = out["name_norm"].apply(tokenize_name)

    # Address views
    out["address_norm"] = out["address_raw"].apply(normalize_address)
    out["address_compact"] = out["address_norm"].apply(compact_address)
    out["address_tokens"] = out["address_norm"].apply(tokenize_address)

    # Extracted fields
    out["address_numbers"] = out["address_raw"].apply(extract_numbers)
    out["postal_code"] = out["address_raw"].apply(extract_postal_code)

    # Country
    out["country_norm"] = out["country_raw"].apply(normalize_country)

    return out


# ──────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────

def main():
    """Normalize all source files and save to artifacts/normalized/."""
    import os
    import time
    from src.config import (
        TRAIN_S1, TRAIN_S2, TRAIN_S3,
        TEST_S1, TEST_S2, TEST_S3,
        ARTIFACT_NORMALIZED, ensure_dirs,
    )

    ensure_dirs()

    files = {
        "train_source1": TRAIN_S1,
        "train_source2": TRAIN_S2,
        "train_source3": TRAIN_S3,
        "test_source1": TEST_S1,
        "test_source2": TEST_S2,
        "test_source3": TEST_S3,
    }

    for name, path in files.items():
        print(f"\nNormalizing {name} ...")
        t0 = time.time()
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        df_norm = normalize_dataframe(df)
        out_path = os.path.join(ARTIFACT_NORMALIZED, f"{name}_normalized.parquet")
        df_norm.to_parquet(out_path, index=False)
        elapsed = time.time() - t0
        print(f"  {len(df):,} rows → {out_path}  ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
