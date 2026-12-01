#!/usr/bin/env python3
"""Qualification LLM (Gemini Flash) des cas ambigus et export final des permis."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
PRE_LLM_CSV = BASE_DIR / "out" / "demandeurs_pre_llm.csv"
PERMIS_PARQUET = BASE_DIR / "out" / "permis_78.parquet"
OUT_QUALIFIES_CSV = BASE_DIR / "out" / "permis_78_qualifies.csv"
CACHE_LLM_PATH = BASE_DIR / "cache" / "llm_results.json"
API_KEY_FILE = BASE_DIR / "API_KEY.md"

MAX_ITEMS = 30
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SLEEP = 4.5
GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
REQUEST_TIMEOUT = 45
MAX_RETRIES = 2
SOURCE_URL_TEMPLATE = "https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}"

ALLOWED_FAMILIES = [
    "Medico-social",
    "Bailleur social",
    "Autre ESS / Association",
    "Promoteur / Constructeur prive",
    "Entreprise privee classique",
    "SCI/SCCV (commanditaire non determine)",
    "Non determine",
]
ALLOWED_CONFIANCE = ["haute", "moyenne", "faible"]
ALLOWED_INTERET = ["fort", "moyen", "faible", "hors_cible"]

SYSTEM_PROMPT = """Tu es un analyste immobilier spécialisé dans le médico-social, l'ESS et le logement social.
À partir des données publiques fournies sur une personne morale ayant déposé un permis de construire dans les Yvelines (78), classe-la dans l'une des familles suivantes :
["Medico-social", "Bailleur social", "Autre ESS / Association", "Promoteur / Constructeur prive", "Entreprise privee classique", "SCI/SCCV (commanditaire non determine)", "Non determine"].

Règles strictes :
- Ne devine jamais sans indice factuel dans les données fournies. En cas de doute, réponds "Non determine" ou "SCI/SCCV (commanditaire non determine)".
- Ne mentionne aucun nom de personne physique.
- Réponds UNIQUEMENT en JSON valide respectant ce schéma :
{
  "famille": string,
  "confiance": "haute" | "moyenne" | "faible",
  "justification": string (1 phrase factuelle citant l'indice utilisé),
  "interet_buddimm": "fort" | "moyen" | "faible" | "hors_cible"
}"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "famille": {"type": "STRING", "enum": ALLOWED_FAMILIES},
        "confiance": {"type": "STRING", "enum": ALLOWED_CONFIANCE},
        "justification": {"type": "STRING"},
        "interet_buddimm": {"type": "STRING", "enum": ALLOWED_INTERET},
    },
    "required": ["famille", "confiance", "justification", "interet_buddimm"],
}

DETERMINISTIC_INTERET_MAP: dict[str, str] = {
    "Medico-social": "fort",
    "Bailleur social": "fort",
    "Zone grise associative": "moyen",
    "Autre ESS / Association": "moyen",
    "Collectivite / Public": "moyen",
    "SCI / SCCV": "faible",
    "Promoteur / Constructeur prive": "faible",
    "Entreprise privee classique": "hors_cible",
    "Non determine": "hors_cible",
}

RULE_DESC_MAP: dict[str, str] = {
    "1_naf_87_88": "Code NAF médico-social (87.*/88.*)",
    "2_bailleur_cj_ou_mot_cle": "Catégorie juridique ou mot-clé bailleur social (OPH/ESH/HLM)",
    "3_cj_71_74_ou_service_public": "Catégorie juridique publique (71..74) ou flag service public",
    "4_cj_sci_sccv": "Société civile immobilière / SCCV (6540..6544)",
    "5_asso_ess_naf_ambigu": "Association / ESS avec code NAF ambigu (non encore qualifié par LLM)",
    "6_asso_ess_autre": "Association / ESS hors zone grise",
    "7_naf_promoteur_constructeur": "Code NAF promotion / construction immobilière (41.10*/41.20*/68.10Z)",
    "8_cj_54_58": "Société commerciale classique (catégorie juridique 54..58)",
    "9_non_determine": "Aucune règle déterministe correspondante",
}


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "<na>"} else s


def load_api_key() -> str:
    """Charge la clé Gemini depuis GEMINI_API_KEY ou API_KEY.md sans jamais l'afficher."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if not API_KEY_FILE.exists():
        raise FileNotFoundError(
            f"Clé API introuvable (ni GEMINI_API_KEY ni {API_KEY_FILE})."
        )
    content = API_KEY_FILE.read_text(encoding="utf-8")
    match = re.search(r"API_KEY\s*=\s*(\S+)", content)
    if not match:
        raise ValueError(f"Champ API_KEY non trouvé dans {API_KEY_FILE}.")
    return match.group(1).strip().strip("\"'")


def load_json_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Format de cache invalide dans {path}")
    return data


def save_json_cache(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def build_user_prompt(row: pd.Series) -> str:
    """Construit le message utilisateur contenant uniquement les données publiques PM."""
    denom = _clean_str(row.get("api_nom_complet")) or _clean_str(row.get("denomination"))
    naf = _clean_str(row.get("api_naf")) or _clean_str(row.get("code_ape"))
    cj = _clean_str(row.get("api_nature_juridique")) or _clean_str(
        row.get("categorie_juridique")
    )
    dirigeant_pm = _clean_str(row.get("dirigeant_pm"))
    thematique = _clean_str(row.get("data_asso_thematique"))
    objet = _clean_str(row.get("data_asso_objet"))
    if len(objet) > 1500:
        objet = objet[:1500].rstrip() + "..."

    nb_permis = int(pd.to_numeric(row.get("nb_permis"), errors="coerce") or 0)
    surf_tot = float(pd.to_numeric(row.get("surface_totale_m2"), errors="coerce") or 0.0)
    types_sitadel = _clean_str(row.get("resume_types_projets"))

    payload: dict[str, Any] = {
        "denomination": denom or "Non renseignée",
        "code_naf": naf or "Non renseigné",
        "categorie_juridique": cj or "Non renseignée",
        "dirigeant_personne_morale": dirigeant_pm or "Aucun renseigné",
        "data_asso_thematique": thematique or "Non applicable / absente",
        "data_asso_objet": objet or "Non applicable / absent",
        "nb_permis": nb_permis,
        "surface_totale_m2": round(surf_tot, 1),
        "types_locaux_sitadel": types_sitadel or "Non renseigné",
    }
    return (
        "Analyse et classe cette personne morale selon les données publiques ci-dessous :\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _validate_llm_output(parsed: Any) -> dict[str, str]:
    """Valide strictement le JSON retourné par Gemini."""
    if not isinstance(parsed, dict):
        raise ValueError("Réponse JSON non objet")
    famille = str(parsed.get("famille", "")).strip()
    confiance = str(parsed.get("confiance", "")).strip()
    justification = re.sub(r"\s+", " ", str(parsed.get("justification", ""))).strip()
    interet = str(parsed.get("interet_buddimm", "")).strip()

    if famille not in ALLOWED_FAMILIES:
        raise ValueError(f"Famille invalide: {famille!r}")
    if confiance not in ALLOWED_CONFIANCE:
        raise ValueError(f"Confiance invalide: {confiance!r}")
    if interet not in ALLOWED_INTERET:
        raise ValueError(f"Intérêt invalide: {interet!r}")
    if not justification:
        raise ValueError("Justification vide")

    return {
        "famille": famille,
        "confiance": confiance,
        "justification": justification,
        "interet_buddimm": interet,
    }


def _extract_429_delay(resp: requests.Response) -> float:
    """Extrait retryDelay ou Retry-After d'une réponse 429, borné dans [15, 65]s."""
    retry_after = resp.headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            return min(max(float(retry_after), 15.0), 65.0)
        except ValueError:
            pass
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text)
    if match:
        return min(max(float(match.group(1)) + 1.0, 15.0), 65.0)
    return 20.0


def call_gemini_structured(
    user_prompt: str,
    api_key: str,
    model: str,
    session: requests.Session,
    sleep_seconds: float,
) -> tuple[bool, dict[str, str] | str, int]:
    """Appelle Gemini avec sortie JSON structurée stricte.

    Retourne (ok, resultat_ou_erreur, nb_503_consecutifs).
    """
    url = GEMINI_URL_TEMPLATE.format(model=model)
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    consecutive_503 = 0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.post(
                url,
                params={"key": api_key},
                json=body,
                timeout=REQUEST_TIMEOUT,
            )
            time.sleep(sleep_seconds)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    return False, "NoCandidates", 0
                parts = (candidates[0].get("content") or {}).get("parts") or []
                raw_text = "".join(
                    p.get("text", "") for p in parts if isinstance(p, dict)
                ).strip()
                parsed = json.loads(raw_text)
                return True, _validate_llm_output(parsed), 0

            if resp.status_code == 503:
                consecutive_503 += 1
                if attempt < MAX_RETRIES:
                    time.sleep(4.0)
                    continue
                return False, "HTTP 503", consecutive_503

            consecutive_503 = 0
            if resp.status_code == 429 and attempt < MAX_RETRIES:
                wait_s = _extract_429_delay(resp)
                print(f"    [429] Quota RPM atteint, pause de {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue

            if resp.status_code in {500, 502, 504} and attempt < MAX_RETRIES:
                time.sleep(5.0)
                continue

            return False, f"HTTP {resp.status_code}", 0
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            consecutive_503 = 0
            time.sleep(sleep_seconds)
            if attempt < MAX_RETRIES:
                time.sleep(4.0)
                continue
            return False, type(exc).__name__, 0

    return False, "MaxRetriesExceeded", consecutive_503


def _join_unique_str(series: pd.Series) -> object:
    vals = sorted({str(v).strip() for v in series.dropna() if str(v).strip()})
    return " + ".join(vals) if vals else pd.NA


def _first_non_null(series: pd.Series) -> object:
    non_null = series.dropna()
    return non_null.iloc[0] if not non_null.empty else pd.NA


def _merge_sources(series: pd.Series) -> str:
    vals = {str(v).strip() for v in series.dropna() if str(v).strip()}
    if vals == {"logements", "locaux"}:
        return "logements+locaux"
    return "+".join(sorted(vals))


def _deterministic_justification(row: pd.Series) -> str:
    regle = _clean_str(row.get("regle_declenchee"))
    naf = _clean_str(row.get("api_naf")) or _clean_str(row.get("code_ape")) or "NA"
    cj = (
        _clean_str(row.get("api_nature_juridique"))
        or _clean_str(row.get("categorie_juridique"))
        or "NA"
    )
    desc = RULE_DESC_MAP.get(regle, regle or "Règle déterministe")
    return f"{desc} (NAF={naf}, CJ={cj})."


def build_permis_qualifies(
    df_demandeurs: pd.DataFrame,
    llm_cache: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Fusionne les qualifications déterministes et LLM au niveau permis unique."""
    if not PERMIS_PARQUET.exists():
        raise FileNotFoundError(f"Fichier introuvable : {PERMIS_PARQUET}")

    df_permis = pd.read_parquet(PERMIS_PARQUET)

    # Dédoublonner par id_permis (les permis mixtes apparaissent dans logements ET locaux)
    df_permis = df_permis.sort_values(
        by=["id_permis", "DATE_REELLE_AUTORISATION", "source_fichier"],
        ascending=[True, False, True],
        na_position="last",
    )

    agg_spec: dict[str, tuple[str, Any]] = {
        "source_fichier": ("source_fichier", _merge_sources),
        "TYPE_DAU": ("TYPE_DAU", _first_non_null),
        "NUM_DAU": ("NUM_DAU", _first_non_null),
        "SIREN_DEM": ("SIREN_DEM", _first_non_null),
        "ETAT_DAU": ("ETAT_DAU", _first_non_null),
        "etat_libelle": ("etat_libelle", _first_non_null),
        "DATE_REELLE_AUTORISATION": ("DATE_REELLE_AUTORISATION", "max"),
        "DATE_REELLE_DOC": ("DATE_REELLE_DOC", "max"),
        "DATE_REELLE_DAACT": ("DATE_REELLE_DAACT", "max"),
        "COMM": ("COMM", _first_non_null),
        "ADR_LOCALITE_TER": ("ADR_LOCALITE_TER", _first_non_null),
        "ADR_CODPOST_TER": ("ADR_CODPOST_TER", _first_non_null),
        "destination_libelle": ("destination_libelle", _join_unique_str),
        "surface_totale_m2": ("surface_totale_m2", "max"),
        "surface_creee_m2": ("surface_creee_m2", "max"),
        "surface_transfo_m2": ("surface_transfo_m2", "max"),
        "surface_hab_m2": ("surface_hab_m2", "max"),
        "surface_loc_m2": ("surface_loc_m2", "max"),
        "NB_LGT_TOT_CREES": ("NB_LGT_TOT_CREES", "max"),
    }
    permis_uniques = df_permis.groupby("id_permis", as_index=False, sort=False).agg(
        **agg_spec
    )
    for date_col in (
        "DATE_REELLE_AUTORISATION",
        "DATE_REELLE_DOC",
        "DATE_REELLE_DAACT",
    ):
        permis_uniques[date_col] = pd.to_datetime(
            permis_uniques[date_col], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    qual_rows: list[dict[str, Any]] = []
    for _, row in df_demandeurs.iterrows():
        siren = _clean_str(row["siren"])
        denom = _clean_str(row.get("api_nom_complet")) or _clean_str(
            row.get("denomination")
        )
        naf = _clean_str(row.get("api_naf")) or _clean_str(row.get("code_ape"))
        cj = _clean_str(row.get("api_nature_juridique")) or _clean_str(
            row.get("categorie_juridique")
        )
        source_url = _clean_str(row.get("source_url")) or SOURCE_URL_TEMPLATE.format(
            siren=siren
        )

        if siren in llm_cache:
            llm_res = llm_cache[siren]
            famille_finale = llm_res["famille"]
            confiance = llm_res["confiance"]
            justification = llm_res["justification"]
            interet_buddimm = llm_res["interet_buddimm"]
            methode = "agent_llm"
        else:
            fam_det = _clean_str(row.get("famille")) or "Non determine"
            a_qual = bool(row.get("a_qualifier_llm"))
            famille_finale = fam_det
            confiance = "faible" if a_qual else "haute"
            justification = _deterministic_justification(row)
            interet_buddimm = DETERMINISTIC_INTERET_MAP.get(fam_det, "hors_cible")
            methode = "regle_deterministe"

        qual_rows.append(
            {
                "SIREN_DEM": siren,
                "denomination_demandeur": denom or pd.NA,
                "code_naf": naf or pd.NA,
                "categorie_juridique": cj or pd.NA,
                "dirigeant_pm": row.get("dirigeant_pm"),
                "famille_pre_llm": row.get("famille"),
                "famille_finale": famille_finale,
                "confiance": confiance,
                "interet_buddimm": interet_buddimm,
                "justification": justification,
                "methode_qualification": methode,
                "source_url": source_url,
            }
        )

    qual_df = pd.DataFrame(qual_rows)
    merged = permis_uniques.merge(qual_df, on="SIREN_DEM", how="left")
    merged = merged.sort_values(
        by=["surface_totale_m2", "DATE_REELLE_AUTORISATION", "id_permis"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qualifie un échantillon de cas ambigus avec Gemini Flash."
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=MAX_ITEMS,
        help=f"Nombre max de demandeurs ambigus à qualifier (défaut : {MAX_ITEMS}).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP,
        help=f"Pause en secondes après chaque appel Gemini (défaut : {DEFAULT_SLEEP}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Modèle Gemini principal (défaut : {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL,
        help=(
            "Modèle de repli si le modèle principal renvoie HTTP 503 deux fois de suite "
            f"(défaut : {DEFAULT_FALLBACK_MODEL})."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not PRE_LLM_CSV.exists():
        raise FileNotFoundError(f"Fichier introuvable : {PRE_LLM_CSV}")

    api_key = load_api_key()
    df_dem = pd.read_csv(
        PRE_LLM_CSV,
        dtype={
            "siren": str,
            "siret_principal": str,
            "code_ape": str,
            "categorie_juridique": str,
            "code_postal_dem": str,
            "api_naf": str,
            "api_nature_juridique": str,
        },
    )
    df_dem["surface_totale_m2"] = pd.to_numeric(
        df_dem["surface_totale_m2"], errors="coerce"
    ).fillna(0.0)
    df_dem["nb_permis"] = pd.to_numeric(
        df_dem["nb_permis"], errors="coerce"
    ).fillna(0)

    candidates = (
        df_dem[df_dem["a_qualifier_llm"] == True]  # noqa: E712
        .sort_values(
            by=["surface_totale_m2", "nb_permis", "siren"],
            ascending=[False, False, True],
        )
        .head(args.max_items)
        .copy()
    )

    llm_cache = load_json_cache(CACHE_LLM_PATH)
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json"})

    stats = {"cache": 0, "network": 0, "errors": 0}
    new_calls = 0
    active_model = args.model
    primary_503_streak = 0

    print("=" * 80)
    print(
        f"QUALIFICATION AGENT LLM ({active_model}, fallback={args.fallback_model}) "
        f"- TOP {len(candidates)} CAS PAR SURFACE"
    )
    print("=" * 80)

    try:
        for idx, (_, row) in enumerate(candidates.iterrows(), start=1):
            siren = _clean_str(row["siren"])
            denom = _clean_str(row.get("api_nom_complet")) or _clean_str(
                row.get("denomination")
            )
            surf = float(row["surface_totale_m2"])

            if siren in llm_cache:
                stats["cache"] += 1
                res = llm_cache[siren]
                print(
                    f"  [{idx:>2}/{len(candidates)}] {siren} ({surf:,.0f} m²) [CACHE] -> "
                    f"{res['famille']} | {res['confiance']} | {res['interet_buddimm']}"
                )
                continue

            prompt = build_user_prompt(row)
            ok, out, streak_503 = call_gemini_structured(
                prompt, api_key, active_model, session, args.sleep
            )
            stats["network"] += 1
            model_used = active_model

            if not ok and out == "HTTP 503" and active_model != args.fallback_model and args.fallback_model:
                primary_503_streak += streak_503
                if primary_503_streak >= 2:
                    print(
                        f"  [INFO] {active_model} saturé (HTTP 503 x{primary_503_streak}). "
                        f"Bascule automatique sur {args.fallback_model}."
                    )
                    active_model = args.fallback_model
                    model_used = active_model
                    ok, out, _ = call_gemini_structured(
                        prompt, api_key, active_model, session, args.sleep
                    )
                    stats["network"] += 1
            elif ok:
                primary_503_streak = 0

            if not ok:
                stats["errors"] += 1
                print(
                    f"  [{idx:>2}/{len(candidates)}] {siren} ({denom[:30]}) [ERREUR] -> {out}"
                )
                continue

            assert isinstance(out, dict)
            llm_cache[siren] = {
                "siren": siren,
                "denomination": denom,
                "model_used": model_used,
                **out,
            }
            new_calls += 1
            if new_calls % 5 == 0:
                save_json_cache(CACHE_LLM_PATH, llm_cache)

            print(
                f"  [{idx:>2}/{len(candidates)}] {siren} ({surf:,.0f} m²) [{model_used}] -> "
                f"{out['famille']} | {out['confiance']} | {out['interet_buddimm']}"
            )
    finally:
        save_json_cache(CACHE_LLM_PATH, llm_cache)
        session.close()

    df_qualifies = build_permis_qualifies(df_dem, llm_cache)
    OUT_QUALIFIES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_qualifies.to_csv(OUT_QUALIFIES_CSV, index=False, encoding="utf-8")

    print("\n" + "=" * 80)
    print("SYNTHESE QUALIFICATION & EXPORT FINAL")
    print("=" * 80)
    print(
        f"Appels Gemini (modèle final={active_model}) : {stats['cache']} cache | "
        f"{stats['network']} appels réseau | {stats['errors']} erreurs"
    )

    print("\nRépartition des permis par méthode de qualification :")
    for meth, cnt in df_qualifies["methode_qualification"].value_counts().items():
        print(
            f"  - {meth:<20} : {cnt:>5,} permis ({cnt / len(df_qualifies) * 100:5.2f}%)"
        )

    print("\nRépartition des permis par famille finale :")
    for fam, cnt in df_qualifies["famille_finale"].value_counts().items():
        print(
            f"  - {fam:<40} : {cnt:>5,} permis ({cnt / len(df_qualifies) * 100:5.2f}%)"
        )

    print(
        f"\nFichier généré : {OUT_QUALIFIES_CSV} "
        f"({len(df_qualifies):,} lignes, {len(df_qualifies.columns)} colonnes)"
    )


if __name__ == "__main__":
    main()
