#!/usr/bin/env python3
"""Enrichissement API (RGPD strict) et classification déterministe des demandeurs (dép. 78)."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "out" / "demandeurs_78.csv"
OUTPUT_CSV = BASE_DIR / "out" / "demandeurs_pre_llm.csv"
CACHE_DIR = BASE_DIR / "cache"
API_ENT_CACHE = CACHE_DIR / "api_entreprises.json"
DATA_ASSO_CACHE = CACHE_DIR / "data_asso.json"

API_ENT_URL = "https://recherche-entreprises.api.gouv.fr/search"
DATA_ASSO_URL = "https://www.data-asso.fr/api/associations/search"
SOURCE_URL_TEMPLATE = "https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}"

SLEEP_API_ENT = 0.2
SLEEP_DATA_ASSO = 0.3
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3

BAILLEUR_CJ_EXACT = {"5546", "5646", "5547", "5647"}
BAILLEUR_CJ_WITH_6820A = {"4140", "5516", "5616"}
SCI_CJ_CODES = {"6540", "6541", "6542", "6544"}
COLLECTIVITE_CJ_PREFIXES = ("71", "72", "73", "74")
COMMERCIALE_CJ_PREFIXES = ("54", "55", "56", "57", "58")

BAILLEUR_KW_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:OPH|ESH|HLM)(?![A-Za-z0-9])", re.IGNORECASE
)

AMBIGUOUS_ASSO_EXACT_NAF = {"94.99Z", "70.10Z", "70.22Z"}
AMBIGUOUS_ASSO_NAF_PREFIXES = ("68.", "85.", "86.", "64.", "55.", "41.")

FAMILLE_ORDER = [
    "Medico-social",
    "Bailleur social",
    "Collectivite / Public",
    "SCI / SCCV",
    "Zone grise associative",
    "Autre ESS / Association",
    "Promoteur / Constructeur prive",
    "Entreprise privee classique",
    "Non determine",
]


class RateLimiter:
    """Limiteur de débit thread-safe garantissant un intervalle minimal entre requêtes."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            target = max(now, self._next_time)
            self._next_time = target + self.min_interval
        delay = target - now
        if delay > 0:
            time.sleep(delay)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "<na>"} else s


def _collapse_ws(text: Any) -> str:
    return re.sub(r"\s+", " ", _clean_str(text)).strip()


def load_json_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Charge un cache JSON existant ou retourne un dictionnaire vide."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Format de cache invalide dans {path}")
    return data


def save_json_cache(path: Path, data: dict[str, dict[str, Any]]) -> None:
    """Sauvegarde atomique du cache JSON via un fichier temporaire."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _request_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    rate_limiter: RateLimiter,
) -> tuple[bool, Any]:
    """Effectue une requête GET JSON avec retries et respect du rate limiter."""
    for attempt in range(1, MAX_RETRIES + 1):
        rate_limiter.acquire()
        try:
            resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return True, resp.json()
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < MAX_RETRIES:
                backoff = min(2.0**attempt, 8.0)
                time.sleep(backoff)
                continue
            return False, f"HTTP {resp.status_code}"
        except (requests.RequestException, ValueError) as exc:
            if attempt < MAX_RETRIES:
                backoff = min(2.0**attempt, 8.0)
                time.sleep(backoff)
                continue
            return False, type(exc).__name__
    return False, "MaxRetriesExceeded"


def _empty_entreprise_payload(siren: str, status: str) -> dict[str, Any]:
    return {
        "status": status,
        "siren": siren,
        "nom_complet": None,
        "activite_principale": None,
        "nature_juridique": None,
        "complements": {
            "est_ess": None,
            "est_association": None,
            "est_service_public": None,
        },
        "dirigeants_pm": [],
    }


def _sanitize_entreprise_payload(siren: str, raw_json: Any) -> dict[str, Any]:
    """Filtre STRICTEMENT les champs RGPD autorisés depuis recherche-entreprises."""
    results = raw_json.get("results", []) if isinstance(raw_json, dict) else []
    match = None
    for item in results:
        if isinstance(item, dict) and str(item.get("siren", "")).strip() == siren:
            match = item
            break

    if match is None:
        return _empty_entreprise_payload(siren, "not_found")

    comp = match.get("complements")
    if not isinstance(comp, dict):
        comp = {}

    # RÈGLE RGPD STRICTE : ne jamais extraire, stocker ou loguer les personnes physiques
    dirigeants_pm: list[dict[str, str]] = []
    seen_pm: set[tuple[str, str]] = set()
    for d in match.get("dirigeants") or []:
        if not isinstance(d, dict):
            continue
        if d.get("type_dirigeant") != "personne morale":
            continue
        pm_denom = _collapse_ws(d.get("denomination"))
        pm_siren = _clean_str(d.get("siren"))
        key = (pm_denom, pm_siren)
        if (pm_denom or pm_siren) and key not in seen_pm:
            seen_pm.add(key)
            dirigeants_pm.append({"denomination": pm_denom, "siren": pm_siren})

    return {
        "status": "ok",
        "siren": siren,
        "nom_complet": _collapse_ws(match.get("nom_complet")) or None,
        "activite_principale": _clean_str(match.get("activite_principale")) or None,
        "nature_juridique": _clean_str(match.get("nature_juridique")) or None,
        "complements": {
            "est_ess": comp.get("est_ess"),
            "est_association": comp.get("est_association"),
            "est_service_public": comp.get("est_service_public"),
        },
        "dirigeants_pm": dirigeants_pm,
    }


def fetch_entreprise_rgpd_network(
    siren: str,
    session: requests.Session,
    rate_limiter: RateLimiter,
) -> tuple[str, dict[str, Any], bool]:
    """Interroge l'API Recherche d'Entreprises et applique le filtre RGPD."""
    params = {
        "q": siren,
        "minimal": "true",
        "include": "complements,dirigeants",
    }
    ok, payload = _request_json_with_retry(session, API_ENT_URL, params, rate_limiter)
    if not ok:
        return siren, _empty_entreprise_payload(siren, "error"), True
    return siren, _sanitize_entreprise_payload(siren, payload), False


def _sanitize_data_asso_payload(siren: str, raw_json: Any) -> dict[str, Any]:
    """Extrait uniquement l'objet social et la thématique publics (correspondance exacte SIREN)."""
    items = raw_json if isinstance(raw_json, list) else []
    match = None
    for item in items:
        if not isinstance(item, dict):
            continue
        ident = item.get("identite") if isinstance(item.get("identite"), dict) else {}
        item_siren = _clean_str(item.get("siren") or ident.get("siren"))
        if item_siren == siren:
            match = item
            break

    if match is None:
        return {
            "status": "not_found",
            "siren": siren,
            "nom": None,
            "id_rna": None,
            "forme_juridique": None,
            "utilite_publique": None,
            "objet_social1": None,
            "objet_social1_code": None,
            "objet_social2": None,
            "objet_social2_code": None,
            "objet": None,
            "domaine": None,
            "champ_action_territorial": None,
        }

    ident = match.get("identite") if isinstance(match.get("identite"), dict) else {}
    act = match.get("activites") if isinstance(match.get("activites"), dict) else {}

    return {
        "status": "ok",
        "siren": siren,
        "nom": _collapse_ws(ident.get("nom")) or None,
        "id_rna": _clean_str(ident.get("id_rna")) or None,
        "forme_juridique": _collapse_ws(ident.get("forme_juridique")) or None,
        "utilite_publique": ident.get("utilite_publique"),
        "objet_social1": _collapse_ws(act.get("objet_social1")) or None,
        "objet_social1_code": _clean_str(
            act.get("objet_social1(code)") or act.get("objet_social1_code")
        )
        or None,
        "objet_social2": _collapse_ws(act.get("objet_social2")) or None,
        "objet_social2_code": _clean_str(
            act.get("objet_social2(code)") or act.get("objet_social2_code")
        )
        or None,
        "objet": _collapse_ws(act.get("objet") or ident.get("objet")) or None,
        "domaine": _collapse_ws(act.get("domaine")) or None,
        "champ_action_territorial": _collapse_ws(act.get("champ_action_territorial"))
        or None,
    }


def fetch_data_asso(
    siren: str,
    cache: dict[str, dict[str, Any]],
    session: requests.Session,
    rate_limiter: RateLimiter,
) -> tuple[dict[str, Any], bool, bool]:
    """Interroge Data-Asso pour la zone grise associative avec cache local."""
    if siren in cache:
        return cache[siren], True, False

    ok, payload = _request_json_with_retry(
        session, DATA_ASSO_URL, {"q": siren}, rate_limiter
    )
    if not ok:
        return {"status": "error", "siren": siren}, False, True

    sanitized = _sanitize_data_asso_payload(siren, payload)
    cache[siren] = sanitized
    return sanitized, False, False


def is_ambiguous_asso_naf(naf: str) -> bool:
    """Détermine si le code NAF d'une entité associative/ESS nécessite un examen LLM."""
    if not naf:
        return True
    if naf in AMBIGUOUS_ASSO_EXACT_NAF:
        return True
    return naf.startswith(AMBIGUOUS_ASSO_NAF_PREFIXES)


def format_dirigeant_pm(dirigeants_pm: list[dict[str, str]]) -> str:
    """Formate la liste des dirigeants personnes morales (sans données personnelles)."""
    parts: list[str] = []
    for d in dirigeants_pm:
        denom = _collapse_ws(d.get("denomination"))
        siren = _clean_str(d.get("siren"))
        if denom and siren:
            parts.append(f"{denom} ({siren})")
        elif denom:
            parts.append(denom)
        elif siren:
            parts.append(siren)
    return "; ".join(parts)


def classify_entity(
    sitadel_row: pd.Series,
    api_info: dict[str, Any],
) -> tuple[str, str, bool, str]:
    """Applique les règles déterministes par ordre de priorité strict."""
    naf = (
        _clean_str(api_info.get("activite_principale"))
        or _clean_str(sitadel_row.get("code_ape"))
    ).upper()
    cj = _clean_str(api_info.get("nature_juridique")) or _clean_str(
        sitadel_row.get("categorie_juridique")
    )

    api_nom = _collapse_ws(api_info.get("nom_complet"))
    sitadel_nom = _collapse_ws(sitadel_row.get("denomination"))
    combined_name = f"{api_nom} {sitadel_nom}".strip()

    comp = (
        api_info.get("complements")
        if isinstance(api_info.get("complements"), dict)
        else {}
    )
    est_ess = comp.get("est_ess") is True
    est_association = comp.get("est_association") is True
    est_service_public = comp.get("est_service_public") is True

    dirigeant_pm_str = format_dirigeant_pm(api_info.get("dirigeants_pm") or [])

    # 1. Medico-social : NAF 87.* ou 88.*
    if naf.startswith(("87.", "88.")):
        return "Medico-social", "1_naf_87_88", False, dirigeant_pm_str

    # 2. Bailleur social
    if (
        cj in BAILLEUR_CJ_EXACT
        or (cj in BAILLEUR_CJ_WITH_6820A and naf == "68.20A")
        or bool(BAILLEUR_KW_RE.search(combined_name))
    ):
        return "Bailleur social", "2_bailleur_cj_ou_mot_cle", False, dirigeant_pm_str

    # 3. Collectivite / Public
    if cj[:2] in COLLECTIVITE_CJ_PREFIXES or est_service_public:
        return (
            "Collectivite / Public",
            "3_cj_71_74_ou_service_public",
            False,
            dirigeant_pm_str,
        )

    # 4. SCI / SCCV
    if cj in SCI_CJ_CODES:
        return "SCI / SCCV", "4_cj_sci_sccv", bool(dirigeant_pm_str), dirigeant_pm_str

    # 5 & 6. Associations / ESS
    is_asso_or_ess = cj[:2] in {"92", "93"} or est_association or est_ess
    if is_asso_or_ess:
        if is_ambiguous_asso_naf(naf):
            return (
                "Zone grise associative",
                "5_asso_ess_naf_ambigu",
                True,
                dirigeant_pm_str,
            )
        return "Autre ESS / Association", "6_asso_ess_autre", False, dirigeant_pm_str

    # 7. Promoteur / Constructeur prive
    if naf.startswith(("41.10", "41.20")) or naf == "68.10Z":
        return (
            "Promoteur / Constructeur prive",
            "7_naf_promoteur_constructeur",
            False,
            dirigeant_pm_str,
        )

    # 8. Entreprise privee classique
    if cj[:2] in COMMERCIALE_CJ_PREFIXES:
        return "Entreprise privee classique", "8_cj_54_58", False, dirigeant_pm_str

    # 9. Non determine
    return "Non determine", "9_non_determine", False, dirigeant_pm_str


def format_data_asso_thematique(asso_info: dict[str, Any]) -> str:
    """Construit un libellé synthétique de thématique Data-Asso."""
    parts: list[str] = []
    for key in ("objet_social1", "objet_social2", "domaine"):
        val = _collapse_ws(asso_info.get(key))
        if val and val not in parts:
            parts.append(val)
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrichit et classifie les SIREN uniques de out/demandeurs_78.csv."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limiter le traitement aux N premiers SIREN (utile pour un test rapide).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Fréquence de sauvegarde des caches JSON en nombre de nouveaux appels API.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Nombre de threads pour les appels parallèles plafonnés à 5 req/s.",
    )
    return parser.parse_args()


def enrich_entreprises(
    sirens: list[str],
    ent_cache: dict[str, dict[str, Any]],
    workers: int,
    save_every: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Enrichit la liste de SIREN via le cache puis l'API (parallélisme borné à 5 req/s)."""
    stats = {"cache": 0, "network": 0, "errors": 0, "not_found": 0}
    results_by_siren: dict[str, dict[str, Any]] = {}
    missing_sirens: list[str] = []

    for siren in sirens:
        if siren in ent_cache:
            results_by_siren[siren] = ent_cache[siren]
            stats["cache"] += 1
        else:
            missing_sirens.append(siren)

    print(
        f"  Cache local : {stats['cache']:,} SIREN déjà en cache | "
        f"{len(missing_sirens):,} appels réseau à effectuer"
    )
    if not missing_sirens:
        return results_by_siren, stats

    rate_limiter = RateLimiter(SLEEP_API_ENT)
    thread_local = threading.local()
    sessions_lock = threading.Lock()
    sessions: list[requests.Session] = []

    def get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "User-Agent": "BUDDIMM-Sitadel-Enricher/1.0",
                    "Accept": "application/json",
                }
            )
            thread_local.session = sess
            with sessions_lock:
                sessions.append(sess)
        return sess

    def worker(siren_item: str) -> tuple[str, dict[str, Any], bool]:
        return fetch_entreprise_rgpd_network(siren_item, get_session(), rate_limiter)

    total_missing = len(missing_sirens)
    new_saved = 0
    t0 = time.monotonic()

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(worker, s) for s in missing_sirens]
            for done_cnt, fut in enumerate(as_completed(futures), start=1):
                siren, payload, had_error = fut.result()
                results_by_siren[siren] = payload
                stats["network"] += 1
                if had_error:
                    stats["errors"] += 1
                else:
                    ent_cache[siren] = payload
                    new_saved += 1
                    if payload.get("status") == "not_found":
                        stats["not_found"] += 1
                    if new_saved % save_every == 0:
                        save_json_cache(API_ENT_CACHE, ent_cache)

                if done_cnt % 100 == 0 or done_cnt == total_missing:
                    elapsed = time.monotonic() - t0
                    rate = done_cnt / elapsed if elapsed > 0 else 0.0
                    eta = (total_missing - done_cnt) / rate if rate > 0 else 0.0
                    print(
                        f"  [API Entreprises] {done_cnt:>4}/{total_missing} "
                        f"({done_cnt / total_missing * 100:5.1f}%) | "
                        f"{rate:4.2f} req/s | écoulé {elapsed:6.1f}s | ETA {eta:6.1f}s | "
                        f"err {stats['errors']}"
                    )
    finally:
        save_json_cache(API_ENT_CACHE, ent_cache)
        for sess in sessions:
            sess.close()

    return results_by_siren, stats


def main() -> None:
    args = parse_args()
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_CSV}")

    df = pd.read_csv(
        INPUT_CSV,
        dtype={
            "siren": str,
            "siret_principal": str,
            "code_ape": str,
            "categorie_juridique": str,
            "code_postal_dem": str,
        },
    )
    if args.limit is not None:
        df = df.head(args.limit).copy()

    total = len(df)
    ent_cache = load_json_cache(API_ENT_CACHE)
    asso_cache = load_json_cache(DATA_ASSO_CACHE)

    print("=" * 80)
    print(f"ENRICHISSEMENT & CLASSIFICATION ({total:,} SIREN, workers={args.workers})")
    print("=" * 80)

    sirens = [_clean_str(s) for s in df["siren"]]
    ent_by_siren, ent_stats = enrich_entreprises(
        sirens, ent_cache, workers=args.workers, save_every=args.save_every
    )

    # Classification déterministe
    classifications: list[tuple[str, str, bool, str]] = []
    zone_grise_sirens: list[str] = []
    for siren, (_, row) in zip(sirens, df.iterrows()):
        api_info = ent_by_siren[siren]
        res = classify_entity(row, api_info)
        classifications.append(res)
        if res[0] == "Zone grise associative":
            zone_grise_sirens.append(siren)

    # Enrichissement Data-Asso (séquentiel, uniquement pour Zone grise associative)
    asso_stats = {"cache": 0, "network": 0, "errors": 0, "not_found": 0}
    asso_by_siren: dict[str, dict[str, Any]] = {}
    if zone_grise_sirens:
        print(
            f"\nEnrichissement Data-Asso pour {len(zone_grise_sirens):,} cas "
            "'Zone grise associative'..."
        )
        asso_session = requests.Session()
        asso_session.headers.update(
            {
                "User-Agent": "BUDDIMM-Sitadel-Enricher/1.0",
                "Accept": "application/json",
            }
        )
        asso_limiter = RateLimiter(SLEEP_DATA_ASSO)
        new_asso_calls = 0
        try:
            for idx, siren in enumerate(zone_grise_sirens, start=1):
                asso_info, cached, err = fetch_data_asso(
                    siren, asso_cache, asso_session, asso_limiter
                )
                asso_by_siren[siren] = asso_info
                if cached:
                    asso_stats["cache"] += 1
                else:
                    asso_stats["network"] += 1
                    if err:
                        asso_stats["errors"] += 1
                    else:
                        new_asso_calls += 1
                        if asso_info.get("status") == "not_found":
                            asso_stats["not_found"] += 1
                        if new_asso_calls % 50 == 0:
                            save_json_cache(DATA_ASSO_CACHE, asso_cache)
                if idx % 25 == 0 or idx == len(zone_grise_sirens):
                    print(
                        f"  [Data-Asso] {idx:>3}/{len(zone_grise_sirens)} | "
                        f"net {asso_stats['network']} / cache {asso_stats['cache']} / err {asso_stats['errors']}"
                    )
        finally:
            save_json_cache(DATA_ASSO_CACHE, asso_cache)
            asso_session.close()

    enriched_rows: list[dict[str, Any]] = []
    for siren, (famille, regle, a_qualifier_llm, dirigeant_pm) in zip(
        sirens, classifications
    ):
        api_info = ent_by_siren[siren]
        comp = (
            api_info.get("complements")
            if isinstance(api_info.get("complements"), dict)
            else {}
        )
        asso_info = asso_by_siren.get(siren, {})
        data_asso_thematique = (
            format_data_asso_thematique(asso_info) if asso_info else ""
        )
        data_asso_objet = _collapse_ws(asso_info.get("objet")) if asso_info else ""

        enriched_rows.append(
            {
                "api_nom_complet": api_info.get("nom_complet") or pd.NA,
                "api_naf": api_info.get("activite_principale") or pd.NA,
                "api_nature_juridique": api_info.get("nature_juridique") or pd.NA,
                "est_ess": comp.get("est_ess"),
                "est_association": comp.get("est_association"),
                "est_service_public": comp.get("est_service_public"),
                "dirigeant_pm": dirigeant_pm or pd.NA,
                "famille": famille,
                "regle_declenchee": regle,
                "a_qualifier_llm": bool(a_qualifier_llm),
                "data_asso_thematique": data_asso_thematique or pd.NA,
                "data_asso_objet": data_asso_objet or pd.NA,
                "source_url": SOURCE_URL_TEMPLATE.format(siren=siren),
            }
        )

    enriched_df = pd.DataFrame(enriched_rows, index=df.index)
    out_df = pd.concat([df, enriched_df], axis=1)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("\n" + "=" * 80)
    print("BILAN APPELS API & CLASSIFICATION")
    print("=" * 80)
    print(
        f"API Recherche Entreprises : {ent_stats['cache']:,} cache | "
        f"{ent_stats['network']:,} appels réseau | "
        f"{ent_stats['not_found']:,} non trouvés | {ent_stats['errors']:,} erreurs"
    )
    print(
        f"API Data-Asso (zone grise) : {asso_stats['cache']:,} cache | "
        f"{asso_stats['network']:,} appels réseau | "
        f"{asso_stats['not_found']:,} non trouvés | {asso_stats['errors']:,} erreurs"
    )

    print("\nRépartition par famille :")
    counts = out_df["famille"].value_counts()
    llm_by_fam = out_df.groupby("famille")["a_qualifier_llm"].sum()
    for fam in FAMILLE_ORDER:
        cnt = int(counts.get(fam, 0))
        llm_cnt = int(llm_by_fam.get(fam, 0))
        pct = (cnt / total * 100) if total else 0.0
        print(
            f"  - {fam:<32} : {cnt:>5,} ({pct:5.2f}%) | a_qualifier_llm = {llm_cnt:>4,}"
        )

    total_llm = int(out_df["a_qualifier_llm"].sum())
    sci_llm = int(
        ((out_df["famille"] == "SCI / SCCV") & out_df["a_qualifier_llm"]).sum()
    )
    asso_llm = int(
        (
            (out_df["famille"] == "Zone grise associative")
            & out_df["a_qualifier_llm"]
        ).sum()
    )
    print(f"\nNombre exact de cas marqués a_qualifier_llm = True : {total_llm:,}")
    print(f"  - SCI / SCCV avec dirigeant_pm : {sci_llm:,}")
    print(f"  - Zone grise associative       : {asso_llm:,}")
    print(
        f"\nFichier généré : {OUTPUT_CSV} ({len(out_df):,} lignes, {len(out_df.columns)} colonnes)"
    )


if __name__ == "__main__":
    main()
