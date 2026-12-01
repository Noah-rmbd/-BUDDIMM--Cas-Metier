# BUDDIMM — Pipeline Sitadel Yvelines (78)

Pipeline Python de préparation, déduplication, enrichissement API (conforme RGPD) et pré-classification des demandeurs personnes morales à partir des données publiques **Sitadel** (permis de construire et autorisations d'urbanisme) pour le département des **Yvelines (78)**.

---

## Structure du projet

```text
.
├── 01_prepare_data.py          # Inspection, filtrage (dép. 78, SIREN 9 chiffres) et déduplication
├── 02_enrich_and_classify.py   # Enrichissement API (RGPD strict) et classification déterministe
├── 03_llm_agent.py             # Qualification LLM (Gemini Flash) des cas ambigus et export final
├── requirements.txt            # Dépendances Python
├── .gitignore                  # Exclusions Git (data/, cache/, out/, .venv/, API_KEY.md)
├── data/                       # [Non suivi par Git] CSV bruts Sitadel
├── cache/                      # [Non suivi par Git] Caches JSON des appels API et LLM
└── out/                        # [Non suivi par Git] Fichiers générés (.parquet, .csv)
```

---

## Prérequis & Installation

- **Python 3.10+** (testé avec Python 3.12)
- Accès Internet pour l'étape 2 (APIs publiques gratuites sans clé : `recherche-entreprises.api.gouv.fr` et `data-asso.fr`) et l'étape 3 (API Gemini)
- Pour l'étape 3, une clé API Gemini (Google AI Studio) fournie soit via la variable d'environnement `GEMINI_API_KEY`, soit dans un fichier local `API_KEY.md` (ignoré par Git) contenant `API_KEY = <votre_cle>`

```bash
# 1. Créer et activer un environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## Données d'entrée (`data/`)

Placez les deux exports CSV Sitadel (disponibles sur *data.gouv.fr* / *SDES*) dans le dossier `data/` :
- `data/sitadel_logements.csv`
- `data/sitadel_locaux.csv`

*(Les scripts détectent automatiquement le séparateur `;` ou `,` et lisent les fichiers volumineux par chunks.)*

---

## Utilisation

### Étape 1 — Préparation & audit des données Sitadel

```bash
python 01_prepare_data.py
```

Ce script :
1. Inspecte le séparateur et les colonnes utiles des deux CSV (`logements` et `locaux`).
2. Filtre le département **78 (Yvelines)** et les demandeurs **personnes morales** (`SIREN_DEM` renseigné sur 9 chiffres).
3. Unifie les deux sources dans `out/permis_78.parquet` (avec la colonne `source_fichier` = `logements` ou `locaux`).
4. Génère la table dédupliquée `out/demandeurs_78.csv` (1 ligne par `siren` unique, avec nombre de permis sans double-compte des permis mixtes, surfaces consolidées et résumé des types de projets).
5. Affiche un audit dans le terminal (volumétrie, % de DOC et DAACT manquants, top 10 des codes APE et catégories juridiques).

### Étape 2 — Enrichissement API & pré-classification

```bash
python 02_enrich_and_classify.py
```

Options disponibles :
- `--limit N` : traiter uniquement les `N` premiers SIREN (pratique pour un test rapide).
- `--workers N` : nombre de threads pour l'API Recherche d'Entreprises (défaut : `8`, plafonné à 5 req/s via un `RateLimiter` à `0.2s`).
- `--save-every N` : fréquence de sauvegarde incrémentale du cache JSON (défaut : `100`).

Ce script :
1. Interroge `https://recherche-entreprises.api.gouv.fr/search` avec cache local dans `cache/api_entreprises.json`.
2. Applique les règles déterministes par ordre de priorité (`Medico-social`, `Bailleur social`, `Collectivite / Public`, `SCI / SCCV`, `Zone grise associative`, `Autre ESS / Association`, `Promoteur / Constructeur prive`, `Entreprise privee classique`, `Non determine`).
3. Pour les cas `Zone grise associative`, interroge l'API publique `https://www.data-asso.fr/api/associations/search` (correspondance exacte sur SIREN, cache dans `cache/data_asso.json`) pour récupérer la thématique et l'objet social.
4. Marque `a_qualifier_llm = True` pour les `SCI / SCCV` ayant un dirigeant personne morale et pour la `Zone grise associative`.
5. Ajoute `source_url` (`https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}`) et exporte `out/demandeurs_pre_llm.csv`.

### Étape 3 — Qualification LLM des cas ambigus & export final

```bash
python 03_llm_agent.py
```

Options disponibles :
- `--max-items N` : nombre maximal de demandeurs ambigus (`a_qualifier_llm == True`) à qualifier, triés par surface totale décroissante (défaut : `30`).
- `--sleep S` : pause en secondes après chaque appel Gemini pour respecter le palier gratuit (défaut : `4.5`).
- `--model NAME` : modèle Gemini principal (défaut : `gemini-3.8-flash`).
- `--fallback-model NAME` : modèle de repli en cas d'indisponibilité HTTP 503 répétée (défaut : `gemini-3.5-flash-lite`).

Ce script :
1. Sélectionne les `N` plus gros demandeurs marqués `a_qualifier_llm == True` dans `out/demandeurs_pre_llm.csv`.
2. Interroge l'API Gemini en sortie JSON structurée stricte (`famille`, `confiance`, `justification`, `interet_buddimm`) avec mise en cache dans `cache/llm_results.json`.
3. Fusionne les qualifications déterministes et LLM au niveau permis unique (`out/permis_78.parquet`) et génère `out/permis_78_qualifies.csv` (1 ligne par permis unique, avec `famille_finale`, `justification`, `methode_qualification` et `source_url`).

---

## Conformité RGPD

Les scripts `02_enrich_and_classify.py` et `03_llm_agent.py` appliquent un filtrage strict avant toute écriture en cache, envoi au LLM, export ou log :
- **Aucune donnée de dirigeant personne physique** (`nom`, `prenoms`, `date_de_naissance`, `nationalite`, etc.) n'est conservée, envoyée ou loguée.
- Seuls les champs publics d'identification des personnes morales (`nom_complet`, `activite_principale`, `nature_juridique`, `complements` publics, dirigeants `type_dirigeant == "personne morale"` et objet social Data-Asso) sont utilisés.
