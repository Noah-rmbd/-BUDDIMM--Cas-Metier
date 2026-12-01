#!/usr/bin/env python3
"""Préparation, filtrage (dép. 78, personnes morales) et audit des données Sitadel."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"

FILES: dict[str, Path] = {
    "logements": DATA_DIR / "sitadel_logements.csv",
    "locaux": DATA_DIR / "sitadel_locaux.csv",
}

CHUNK_SIZE = 100_000
TARGET_DEP = "78"

DESTINATION_LABELS: dict[str, str] = {
    "1": "Habitation",
    "2": "Hébergement hôtelier",
    "3": "Bureaux",
    "4": "Commerce",
    "5": "Artisanat",
    "6": "Industrie",
    "7": "Exploitation agricole/forestière",
    "8": "Entrepôt",
    "9": "Service public / intérêt collectif",
}

ETAT_LABELS: dict[str, str] = {
    "2": "Autorisé (non commencé)",
    "4": "Annulé / périmé",
    "5": "Commencé (DOC)",
    "6": "Terminé (DAACT)",
}

TYPE_LOGEMENT_LABELS: dict[str, str] = {
    "1": "Individuel pur",
    "2": "Individuel groupé",
    "3": "Collectif",
    "4": "En résidence",
}

USEFUL_COLUMN_GROUPS: dict[str, list[str]] = {
    "Permis": ["TYPE_DAU", "NUM_DAU"],
    "Localisation / département": [
        "REG_CODE",
        "REG_LIBELLE",
        "DEP_CODE",
        "DEP_LIBELLE",
        "COMM",
        "ADR_NUM_TER",
        "ADR_LIBVOIE_TER",
        "ADR_LIEUDIT_TER",
        "ADR_LOCALITE_TER",
        "ADR_CODPOST_TER",
    ],
    "État d'avancement": ["ETAT_DAU"],
    "Dates": [
        "DATE_REELLE_AUTORISATION",
        "DATE_REELLE_DOC",
        "DATE_REELLE_DAACT",
        "AN_DEPOT",
        "DR_DEPOT",
        "DPC_AUT",
        "DPC_DOC",
        "DPC_DERN",
    ],
    "Destination / type de locaux ou logements": [
        "DESTINATION_PRINCIPALE",
        "NATURE_PROJET_DECLAREE",
        "NATURE_PROJET_COMPLETEE",
        "TYPE_PRINCIP_LOGTS_CREES",
        "TYPE_SERVICE_PUBLIC",
        "TYPE_TRANSFO_PRINCIPAL",
        "TYPE_PRINCIP_LOCAUX_TRANSFORMES",
    ],
    "Demandeur": [
        "DENOM_DEM",
        "SIREN_DEM",
        "SIRET_DEM",
        "APE_DEM",
        "CJ_DEM",
        "CODPOST_DEM",
        "LOCALITE_DEM",
    ],
}

STRING_ID_COLS = [
    "REG_CODE",
    "REG_LIBELLE",
    "DEP_CODE",
    "DEP_LIBELLE",
    "COMM",
    "TYPE_DAU",
    "NUM_DAU",
    "ETAT_DAU",
    "DPC_AUT",
    "DPC_DOC",
    "DPC_DERN",
    "APE_DEM",
    "CJ_DEM",
    "DENOM_DEM",
    "SIREN_DEM",
    "SIRET_DEM",
    "CODPOST_DEM",
    "LOCALITE_DEM",
    "ADR_NUM_TER",
    "ADR_LIBVOIE_TER",
    "ADR_LIEUDIT_TER",
    "ADR_LOCALITE_TER",
    "ADR_CODPOST_TER",
    "ZONE_OP",
    "NATURE_PROJET_DECLAREE",
    "NATURE_PROJET_COMPLETEE",
    "DESTINATION_PRINCIPALE",
    "TYPE_PRINCIP_LOGTS_CREES",
    "TYPE_TRANSFO_PRINCIPAL",
    "TYPE_PRINCIP_LOCAUX_TRANSFORMES",
    "TYPE_SERVICE_PUBLIC",
    "UTILISATION",
    "RES_PRINCIP_OU_SECOND",
    "TYP_ANNEXE",
    "RESIDENCE",
]

DATE_COLS = [
    "DATE_REELLE_AUTORISATION",
    "DATE_REELLE_DOC",
    "DATE_REELLE_DAACT",
    "DR_DEPOT",
]

BOOL_MAP = {
    "true": True,
    "t": True,
    "false": False,
    "f": False,
}


def detect_separator(csv_path: Path) -> str:
    """Détecte automatiquement le séparateur (';' ou ',') à partir de l'en-tête."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
    first_line = sample.splitlines()[0] if sample else ""
    try:
        dialect = csv.Sniffer().sniff(first_line, delimiters=";,")
        if dialect.delimiter in (";", ","):
            return dialect.delimiter
    except csv.Error:
        pass
    return ";" if first_line.count(";") >= first_line.count(",") else ","


def read_header(csv_path: Path, sep: str) -> list[str]:
    """Lit la liste exacte des colonnes depuis la première ligne du CSV."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        return next(reader)


def get_surface_and_volume_cols(columns: list[str]) -> list[str]:
    """Retourne les colonnes de surfaces et volumes présentes dans l'en-tête."""
    col_set = set(columns)
    ordered: list[str] = []
    for base in [
        "SUPERFICIE_TERRAIN",
        "EMPRISE_SOL_AVANT",
        "EMPRISE_SOL_CREEE",
        "EMPRISE_SOL_SUPPRIMEE",
        "NB_NIV_MAX",
        "NB_CHAMBRES",
        "NB_LGT_TOT_CREES",
        "NB_LGT_IND_CREES",
        "NB_LGT_COL_CREES",
    ]:
        if base in col_set:
            ordered.append(base)
    for col in columns:
        if col.startswith("SURF_") and col not in ordered:
            ordered.append(col)
    return ordered


def inspect_csv_columns(files: dict[str, Path]) -> dict[str, tuple[str, list[str]]]:
    """Inspecte et affiche le séparateur et les colonnes utiles de chaque CSV."""
    print("=" * 80)
    print("1. INSPECTION DES FICHIERS CSV SITADEL")
    print("=" * 80)

    metadata: dict[str, tuple[str, list[str]]] = {}
    for source_name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")
        sep = detect_separator(path)
        cols = read_header(path, sep)
        col_set = set(cols)
        metadata[source_name] = (sep, cols)

        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"\n[{source_name.upper()}] {path.name} ({size_mb:.1f} Mo)")
        print(f"  Séparateur détecté : {sep!r}")
        print(f"  Nombre total de colonnes : {len(cols)}")
        print("  Colonnes utiles présentes :")

        for group_name, candidates in USEFUL_COLUMN_GROUPS.items():
            present = [c for c in candidates if c in col_set]
            print(f"    - {group_name} ({len(present)}) : {', '.join(present)}")

        surf_cols = get_surface_and_volume_cols(cols)
        print(f"    - Surfaces & volumes ({len(surf_cols)}) : {', '.join(surf_cols)}")

    if "logements" in metadata and "locaux" in metadata:
        cols_lgt = metadata["logements"][1]
        cols_loc = metadata["locaux"][1]
        set_lgt, set_loc = set(cols_lgt), set(cols_loc)
        common = [c for c in cols_loc if c in set_lgt]
        only_lgt = [c for c in cols_lgt if c not in set_loc]
        only_loc = [c for c in cols_loc if c not in set_lgt]
        print("\nComparaison des schémas :")
        print(f"  - Colonnes communes : {len(common)}")
        print(f"  - Spécifiques logements ({len(only_lgt)}) : {', '.join(only_lgt)}")
        print(f"  - Spécifiques locaux ({len(only_loc)}) : {', '.join(only_loc)}")

    return metadata


def load_and_filter_csv(source_name: str, path: Path, sep: str) -> pd.DataFrame:
    """Lit un CSV Sitadel par chunks et filtre dép. 78 + SIREN à 9 chiffres."""
    filtered_chunks: list[pd.DataFrame] = []
    total_rows = 0
    dep78_rows = 0
    kept_rows = 0

    reader = pd.read_csv(
        path,
        sep=sep,
        dtype=str,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False,
        keep_default_na=False,
    )

    for chunk in reader:
        total_rows += len(chunk)
        dep_series = chunk["DEP_CODE"].str.strip()
        mask_dep = dep_series == TARGET_DEP
        dep78_rows += int(mask_dep.sum())

        if not mask_dep.any():
            continue

        sub = chunk.loc[mask_dep].copy()
        siren_series = sub["SIREN_DEM"].str.strip()
        mask_siren = siren_series.str.fullmatch(r"\d{9}", na=False)
        kept = sub.loc[mask_siren].copy()

        if kept.empty:
            continue

        kept["DEP_CODE"] = TARGET_DEP
        kept["SIREN_DEM"] = siren_series.loc[mask_siren]
        if "__id" in kept.columns:
            kept = kept.drop(columns=["__id"])
        kept["source_fichier"] = source_name
        kept_rows += len(kept)
        filtered_chunks.append(kept)

    print(
        f"  [{source_name}] {total_rows:,} lignes lues | "
        f"{dep78_rows:,} dép. {TARGET_DEP} | "
        f"{kept_rows:,} retenues (SIREN 9 chiffres)"
    )

    if not filtered_chunks:
        return pd.DataFrame()
    return pd.concat(filtered_chunks, ignore_index=True)


def unify_and_clean(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Unifie les tables filtrées, normalise les types et calcule les surfaces."""
    df = pd.concat(frames, ignore_index=True)

    # Remplacer les chaînes vides / espaces par pd.NA sur toutes les colonnes texte
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            cleaned = df[col].astype("string").str.strip()
            df[col] = cleaned.mask(cleaned == "", pd.NA)

    # Identifiants & libellés lisibles
    df["id_permis"] = (
        df["TYPE_DAU"].fillna("") + "_" + df["NUM_DAU"].fillna("")
    ).astype("string")
    df["source_fichier"] = df["source_fichier"].astype("string")
    df["destination_libelle"] = (
        df["DESTINATION_PRINCIPALE"].map(DESTINATION_LABELS).astype("string")
    )
    df["etat_libelle"] = df["ETAT_DAU"].map(ETAT_LABELS).astype("string")
    if "TYPE_PRINCIP_LOGTS_CREES" in df.columns:
        df["type_logements_libelle"] = (
            df["TYPE_PRINCIP_LOGTS_CREES"].map(TYPE_LOGEMENT_LABELS).astype("string")
        )

    # Normaliser les dates
    for col in DATE_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce")

    # Normaliser les booléens (y compris colonnes contenant 't'/'f' dans logements)
    bool_candidates = {
        "REC_ARCHI",
        "AGRIVOLTAIQUE",
        "NB_LGT_INDIV_PURS",
        "NB_LGT_PTZ",
        *(c for c in df.columns if c.startswith("I_") or c.startswith("RES_")),
    }
    converted_bool_cols: set[str] = set()
    for col in sorted(bool_candidates):
        if col not in df.columns:
            continue
        non_null = df[col].dropna().str.lower().unique()
        if len(non_null) > 0 and set(non_null).issubset(BOOL_MAP.keys()):
            df[col] = df[col].str.lower().map(BOOL_MAP).astype("boolean")
            converted_bool_cols.add(col)

    # Normaliser les colonnes numériques
    numeric_cols = [
        c
        for c in df.columns
        if c not in converted_bool_cols
        and (
            c.startswith("SURF_")
            or c.startswith("EMPRISE_SOL_")
            or c.startswith("NB_LGT_")
            or c in {"SUPERFICIE_TERRAIN", "AN_DEPOT", "NB_NIV_MAX", "NB_CHAMBRES"}
        )
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Garantir le type string pour les codes / identifiants (préservation zéros initiaux)
    for col in STRING_ID_COLS:
        if col in df.columns:
            df[col] = df[col].astype("string")

    # Surfaces consolidées
    surf_hab_creee = df["SURF_HAB_CREEE"].fillna(0.0)
    surf_loc_creee = df["SURF_LOC_CREEE"].fillna(0.0)
    surf_hab_transfo = df["SURF_HAB_ISSUE_TRANSFO"].fillna(0.0)
    surf_loc_transfo = df["SURF_LOC_ISSUE_TRANSFO"].fillna(0.0)

    df["surface_creee_m2"] = surf_hab_creee + surf_loc_creee
    df["surface_transfo_m2"] = surf_hab_transfo + surf_loc_transfo
    df["surface_hab_m2"] = surf_hab_creee + surf_hab_transfo
    df["surface_loc_m2"] = surf_loc_creee + surf_loc_transfo
    df["surface_totale_m2"] = df["surface_creee_m2"] + df["surface_transfo_m2"]

    return df


def _first_non_null(series: pd.Series) -> object:
    non_null = series.dropna()
    return non_null.iloc[0] if not non_null.empty else pd.NA


def _format_project_summary(
    sources_list: list[str],
    destinations_list: list[str],
) -> str:
    src_counts = Counter(sources_list)
    src_parts = [
        f"{k}: {src_counts[k]}" for k in ("logements", "locaux") if src_counts[k] > 0
    ]

    dest_counts = Counter(d for d in destinations_list if pd.notna(d))
    dest_parts = [f"{dest} ({cnt})" for dest, cnt in dest_counts.most_common()]

    left = ", ".join(src_parts)
    right = ", ".join(dest_parts)
    if left and right:
        return f"{left} | {right}"
    return left or right


def build_demandeurs_table(df_permis: pd.DataFrame) -> pd.DataFrame:
    """Construit la table dédupliquée à la maille SIREN unique."""
    # Dédoublonner d'abord au niveau (SIREN_DEM, id_permis) pour ne pas
    # surcompter les permis mixtes présents dans logements ET locaux.
    work = df_permis.sort_values(
        by=["SIREN_DEM", "DATE_REELLE_AUTORISATION", "source_fichier"],
        ascending=[True, False, True],
        na_position="last",
    )

    if "NB_LGT_TOT_CREES" not in work.columns:
        work["NB_LGT_TOT_CREES"] = 0.0

    permis_level = (
        work.groupby(["SIREN_DEM", "id_permis"], as_index=False, sort=False)
        .agg(
            nb_lignes=("id_permis", "size"),
            has_logements=("source_fichier", lambda s: int((s == "logements").any())),
            has_locaux=("source_fichier", lambda s: int((s == "locaux").any())),
            surface_totale_m2=("surface_totale_m2", "max"),
            surface_creee_m2=("surface_creee_m2", "max"),
            surface_transfo_m2=("surface_transfo_m2", "max"),
            surface_hab_m2=("surface_hab_m2", "max"),
            surface_loc_m2=("surface_loc_m2", "max"),
            nb_logements_crees=("NB_LGT_TOT_CREES", "max"),
            date_autorisation=("DATE_REELLE_AUTORISATION", "max"),
            destination_permis=(
                "destination_libelle",
                lambda s: sorted({str(x) for x in s.dropna()}),
            ),
        )
    )

    # Attributs signalétiques les plus récents par SIREN
    ident_cols = {
        "denomination": ("DENOM_DEM", _first_non_null),
        "siret_principal": ("SIRET_DEM", _first_non_null),
        "code_ape": ("APE_DEM", _first_non_null),
        "categorie_juridique": ("CJ_DEM", _first_non_null),
        "code_postal_dem": ("CODPOST_DEM", _first_non_null),
        "localite_dem": ("LOCALITE_DEM", _first_non_null),
    }
    ident_df = work.groupby("SIREN_DEM", as_index=False, sort=False).agg(**ident_cols)

    # Agrégats de projets par SIREN
    records: list[dict[str, object]] = []
    for siren, grp in permis_level.groupby("SIREN_DEM", sort=False):
        sources_flat: list[str] = []
        if grp["has_logements"].sum() > 0:
            sources_flat.extend(["logements"] * int(grp["has_logements"].sum()))
        if grp["has_locaux"].sum() > 0:
            sources_flat.extend(["locaux"] * int(grp["has_locaux"].sum()))

        dests_flat: list[str] = []
        for dlist in grp["destination_permis"]:
            if dlist:
                dests_flat.append(" + ".join(dlist))

        d_min = grp["date_autorisation"].min()
        d_max = grp["date_autorisation"].max()

        records.append(
            {
                "SIREN_DEM": siren,
                "nb_permis": int(len(grp)),
                "nb_lignes_total": int(grp["nb_lignes"].sum()),
                "nb_permis_logements": int(grp["has_logements"].sum()),
                "nb_permis_locaux": int(grp["has_locaux"].sum()),
                "surface_totale_m2": round(float(grp["surface_totale_m2"].sum()), 1),
                "surface_creee_m2": round(float(grp["surface_creee_m2"].sum()), 1),
                "surface_transfo_m2": round(float(grp["surface_transfo_m2"].sum()), 1),
                "surface_hab_m2": round(float(grp["surface_hab_m2"].sum()), 1),
                "surface_loc_m2": round(float(grp["surface_loc_m2"].sum()), 1),
                "nb_logements_crees": int(grp["nb_logements_crees"].fillna(0).sum()),
                "date_premiere_autorisation": (
                    d_min.strftime("%Y-%m-%d") if pd.notna(d_min) else pd.NA
                ),
                "date_derniere_autorisation": (
                    d_max.strftime("%Y-%m-%d") if pd.notna(d_max) else pd.NA
                ),
                "resume_types_projets": _format_project_summary(
                    sources_flat, dests_flat
                ),
            }
        )

    agg_df = pd.DataFrame(records)
    demandeurs = ident_df.merge(agg_df, on="SIREN_DEM", how="inner")
    demandeurs = demandeurs.rename(columns={"SIREN_DEM": "siren"})

    ordered_cols = [
        "siren",
        "denomination",
        "siret_principal",
        "code_ape",
        "categorie_juridique",
        "code_postal_dem",
        "localite_dem",
        "nb_permis",
        "nb_lignes_total",
        "nb_permis_logements",
        "nb_permis_locaux",
        "surface_totale_m2",
        "surface_creee_m2",
        "surface_transfo_m2",
        "surface_hab_m2",
        "surface_loc_m2",
        "nb_logements_crees",
        "date_premiere_autorisation",
        "date_derniere_autorisation",
        "resume_types_projets",
    ]
    demandeurs = demandeurs[ordered_cols].sort_values(
        by=["nb_permis", "surface_totale_m2", "siren"],
        ascending=[False, False, True],
    )
    return demandeurs.reset_index(drop=True)


def print_audit(
    df_permis: pd.DataFrame,
    df_demandeurs: pd.DataFrame,
    parquet_path: Path,
    csv_path: Path,
) -> None:
    """Affiche l'audit complet dans le terminal."""
    print("\n" + "=" * 80)
    print("3. AUDIT RAPIDE - YVELINES (78) / PERSONNES MORALES")
    print("=" * 80)

    n_rows = len(df_permis)
    n_lgt = int((df_permis["source_fichier"] == "logements").sum())
    n_loc = int((df_permis["source_fichier"] == "locaux").sum())
    n_unique_permis = int(df_permis["id_permis"].nunique())

    ids_lgt = set(df_permis.loc[df_permis["source_fichier"] == "logements", "id_permis"])
    ids_loc = set(df_permis.loc[df_permis["source_fichier"] == "locaux", "id_permis"])
    n_mixed = len(ids_lgt & ids_loc)

    n_sirens = int(df_permis["SIREN_DEM"].nunique())

    print(f"Nombre total de lignes (permis_78) : {n_rows:,}")
    print(f"  - source = logements             : {n_lgt:,}")
    print(f"  - source = locaux                : {n_loc:,}")
    print(f"Nombre de permis uniques           : {n_unique_permis:,}")
    print(f"  - dont mixtes (dans les 2 CSV)   : {n_mixed:,}")
    print(f"Nombre de SIREN uniques            : {n_sirens:,}")

    # DOC et DAACT manquants (global, par source, et sur permis uniques)
    doc_miss_pct = df_permis["DATE_REELLE_DOC"].isna().mean() * 100
    daact_miss_pct = df_permis["DATE_REELLE_DAACT"].isna().mean() * 100
    doc_miss_cnt = int(df_permis["DATE_REELLE_DOC"].isna().sum())
    daact_miss_cnt = int(df_permis["DATE_REELLE_DAACT"].isna().sum())

    permis_uniques = df_permis.groupby("id_permis", as_index=False).agg(
        has_doc=("DATE_REELLE_DOC", lambda s: s.notna().any()),
        has_daact=("DATE_REELLE_DAACT", lambda s: s.notna().any()),
    )
    doc_miss_uniq_pct = (1.0 - permis_uniques["has_doc"].mean()) * 100
    daact_miss_uniq_pct = (1.0 - permis_uniques["has_daact"].mean()) * 100

    print("\nComplétude des dates de suivi :")
    print(
        f"  - DOC manquantes (DATE_REELLE_DOC)        : "
        f"{doc_miss_pct:.2f}% ({doc_miss_cnt:,}/{n_rows:,} lignes | "
        f"{doc_miss_uniq_pct:.2f}% sur permis uniques)"
    )
    for src in ("logements", "locaux"):
        sub = df_permis[df_permis["source_fichier"] == src]
        p = sub["DATE_REELLE_DOC"].isna().mean() * 100
        print(f"      * {src:<10} : {p:.2f}% ({int(sub['DATE_REELLE_DOC'].isna().sum()):,}/{len(sub):,})")

    print(
        f"  - Achèvements manquants (DATE_REELLE_DAACT): "
        f"{daact_miss_pct:.2f}% ({daact_miss_cnt:,}/{n_rows:,} lignes | "
        f"{daact_miss_uniq_pct:.2f}% sur permis uniques)"
    )
    for src in ("logements", "locaux"):
        sub = df_permis[df_permis["source_fichier"] == src]
        p = sub["DATE_REELLE_DAACT"].isna().mean() * 100
        print(f"      * {src:<10} : {p:.2f}% ({int(sub['DATE_REELLE_DAACT'].isna().sum()):,}/{len(sub):,})")

    print("\nRépartition par état d'avancement (ETAT_DAU) :")
    etat_counts = df_permis["ETAT_DAU"].fillna("(Manquant)").value_counts()
    for code, cnt in etat_counts.items():
        label = ETAT_LABELS.get(str(code), "Inconnu")
        print(f"  - {str(code):<4} ({label:<25}) : {cnt:>6,} ({cnt / n_rows * 100:5.2f}%)")

    print("\nTop 10 des codes APE (APE_DEM) :")
    ape_stats = (
        df_permis.assign(APE_CLEAN=df_permis["APE_DEM"].fillna("(Manquant)"))
        .groupby("APE_CLEAN", as_index=False)
        .agg(nb_lignes=("id_permis", "size"), nb_sirens=("SIREN_DEM", "nunique"))
        .sort_values(by=["nb_lignes", "nb_sirens"], ascending=False)
        .head(10)
    )
    for idx, row in enumerate(ape_stats.itertuples(index=False), start=1):
        pct = row.nb_lignes / n_rows * 100
        print(
            f"  {idx:>2}. {row.APE_CLEAN:<12} : {row.nb_lignes:>6,} lignes ({pct:5.2f}%) | "
            f"{row.nb_sirens:>5,} SIREN uniques"
        )

    print("\nTop 10 des catégories juridiques (CJ_DEM) :")
    cj_stats = (
        df_permis.assign(CJ_CLEAN=df_permis["CJ_DEM"].fillna("(Manquant)"))
        .groupby("CJ_CLEAN", as_index=False)
        .agg(nb_lignes=("id_permis", "size"), nb_sirens=("SIREN_DEM", "nunique"))
        .sort_values(by=["nb_lignes", "nb_sirens"], ascending=False)
        .head(10)
    )
    for idx, row in enumerate(cj_stats.itertuples(index=False), start=1):
        pct = row.nb_lignes / n_rows * 100
        print(
            f"  {idx:>2}. {row.CJ_CLEAN:<12} : {row.nb_lignes:>6,} lignes ({pct:5.2f}%) | "
            f"{row.nb_sirens:>5,} SIREN uniques"
        )

    print("\nFichiers générés :")
    pq_size_kb = parquet_path.stat().st_size / 1024
    csv_size_kb = csv_path.stat().st_size / 1024
    print(f"  - {parquet_path} : {len(df_permis):,} lignes, {len(df_permis.columns)} colonnes ({pq_size_kb:.1f} Ko)")
    print(f"  - {csv_path} : {len(df_demandeurs):,} lignes, {len(df_demandeurs.columns)} colonnes ({csv_size_kb:.1f} Ko)")


def main() -> None:
    metadata = inspect_csv_columns(FILES)

    print("\n" + "=" * 80)
    print(f"2. LECTURE & FILTRAGE (DEP_CODE == '{TARGET_DEP}', SIREN 9 CHIFFRES)")
    print("=" * 80)

    filtered_frames: list[pd.DataFrame] = []
    for source_name, path in FILES.items():
        sep, _ = metadata[source_name]
        df_src = load_and_filter_csv(source_name, path, sep)
        if not df_src.empty:
            filtered_frames.append(df_src)

    if not filtered_frames:
        raise RuntimeError("Aucune ligne retenue après filtrage.")

    df_permis = unify_and_clean(filtered_frames)
    df_demandeurs = build_demandeurs_table(df_permis)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = OUT_DIR / "permis_78.parquet"
    csv_path = OUT_DIR / "demandeurs_78.csv"

    df_permis.to_parquet(parquet_path, engine="pyarrow", index=False)
    df_demandeurs.to_csv(csv_path, index=False, encoding="utf-8")

    print_audit(df_permis, df_demandeurs, parquet_path, csv_path)


if __name__ == "__main__":
    main()
