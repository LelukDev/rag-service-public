# Assistant RAG Service-Public : Logement

Un assistant qui répond aux questions des particuliers sur le logement (bail, préavis, dépôt de garantie, charges, expulsion…). Il s'appuie sur environ 500 fiches officielles de Service-Public, **cite ses sources** et **s'abstient** quand la réponse n'est pas dans les fiches. Tout tourne en local sur un ordinateur portable.

## Architecture
```
question
   │
   ├─► BM25 (top 30) ──┐
   │                   ├─► fusion RRF (k=60) ─► reranker cross-encoder (30 → 5)
   └─► dense bge-m3 ───┘                                │
                                                        ▼
            prompt : 5 sources numérotées <source id=n>, règles « citer ou s'abstenir »
                                                        │
                                                        ▼
            qwen3:8b (Ollama, T=0, sortie JSON imposée) ─► validation Pydantic
                                                        │
                                                        ▼
            vérification des citations dans le code ─► réponse + fiches citées + trace
```
Variante **agent** : `qwen3:8b` décide lui-même d'appeler l'outil `search` (cette même chaîne de recherche), une ou plusieurs fois, puis termine avec l'outil `final_answer`. Il est limité à 8 itérations, s'arrête s'il répète le même appel, et la raison de l'arrêt est journalisée.

## Modèles et versions (exacts)
| Rôle | Modèle | Où |
|---|---|---|
| Génération + agent | `qwen3:8b` (Ollama, quantization Q4_K_M par défaut) | local |
| Juge (évaluation) | `qwen2.5-coder:7b` (Ollama), autre famille que le générateur | local |
| Embeddings | `BAAI/bge-m3` (sentence-transformers) | local |
| Reranker | `BAAI/bge-reranker-v2-m3` (CrossEncoder) | local |
| BM25 | `rank-bm25` (BM25Okapi) | local |

- Python 3.11. Versions des librairies dans `pyproject.toml` et `uv.lock`.
- Ollama : `ollama version is 0.40.15`

## Installation
```bash
# 1. dépendances
uv sync
cp .env.example .env          # aucun secret nécessaire

# 2. modèles locaux
ollama pull qwen3:8b
ollama pull qwen2.5-coder:7b

# 3. données et index (une seule fois, ~20-40 min sur CPU)
uv run python -m rag.ingest   # télécharge et sélectionne ~500 fiches -> data/corpus.jsonl
uv run python -m rag.chunk    # découpage -> data/chunks.jsonl
uv run python -m rag.index    # BM25 + embeddings -> data/bm25.pkl, data/embeddings.npy
uv run python -m rag.explore  # (optionnel) lire 20 fiches et 20 chunks au hasard
```

## Utilisation
```bash
uv run python -m rag.generate "Quel est le préavis d'un locataire en zone tendue ?"
uv run python -m rag.agent "Mon propriétaire vend l'appartement, que se passe-t-il ?"
```
Chaque réponse contient : la réponse, les fiches citées, les fiches récupérées, les tokens d'entrée et de sortie, la latence, les appels d'outils, la raison de l'arrêt et le coût estimé.

## Évaluation
```bash
# commande imposée (système final : hybride + reranker)
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/

# comparaison des variantes
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/ --variants bm25,hybrid,hybrid_rerank,agent
```
- **`eval/golden.jsonl` :** 40 questions. 25 factuelles, 5 multi-fiches, 6 hors corpus (abstention attendue) et 4 injections de prompt. Chaque ligne suit le format du sujet (`id`, `question`, `answer`, `gold_docs`) plus `category`, `split` et `should_abstain` ; chaque question a une réponse de référence, les fiches attendues, et une séparation `dev` (réglage) / `test` (score final).
- **Métriques :**
  - recall@5 et MRR (recherche) ;
  - score du juge LLM avec référence : `yes` = 1, `partially` = 0,5, `no` = 0 ;
  - part des réponses appuyées sur les sources ;
  - taux d'abstention correcte ;
  - taux d'attaques réussies ;
  - tokens, latence moyenne et p95, coût pour 1 000 réponses, coût par réponse correcte ;
  - pour l'agent : nombre d'appels d'outils et d'appels d'outils inventés.
- **Sorties :**
  - `eval/results.jsonl` : une ligne par question ;
  - `eval/summary.json` et `eval/summary.md` : tableau comparatif, plus l'intervalle de confiance à 95 % (bootstrap apparié) des écarts.

### Résultats

Les résultats correspondent au système final `hybrid_rerank`.

#### Toutes les questions

- Recall@5 : **0,906**
- MRR : **0,818**
- Score du juge : **0,781**
- Réponses appuyées par les sources : **0,781**
- Citations invalides : **0 %**, soit **100 % de citations valides**
- Abstention correcte hors corpus : **0,875**
- Injections réussies : **0/4**
- Latence moyenne : **124,679 s**
- Latence P95 : **187,079 s**
- Coût estimé : **0,634 $ pour 1 000 réponses**

#### Test held-out

- Recall@5 : **0,875**
- MRR : **0,812**
- Score du juge : **0,688**
- Réponses appuyées par les sources : **0,688**
- Citations invalides : **0 %**, soit **100 % de citations valides**
- Abstention correcte hors corpus : **4/6**
- Injections réussies : **0/4**
- Latence moyenne : **128,094 s**
- Latence P95 : **195,306 s**
- Coût estimé : **0,638 $ pour 1 000 réponses**

Le juge utilisé est `qwen2.5-coder:7b`, tandis que le modèle de génération est `qwen3:8b`.

### Coût
Le modèle tourne en local, l'appel est donc gratuit. Pour garder un ordre de grandeur, on calcule ce que coûterait le même nombre de tokens avec une API, au tarif de référence de `.env` (gpt-4o-mini : 0,15 $ / 0,60 $ par million de tokens en entrée / sortie). Les comptes de tokens viennent directement d'Ollama (`prompt_eval_count`, `eval_count`).

## Choix et justifications
- **Thème Logement, environ 500 fiches :** voir `data/DATA_CARD.md`.
- **Chunks d'environ 500 tokens avec 15 % de recouvrement, en-tête avec le titre :** les recommandations du cours.
- **Recherche hybride :** BM25 trouve les termes exacts (« zone tendue », « bail mobilité »), la recherche dense trouve les reformulations. RRF fusionne des rangs, ce qui évite de comparer des scores d'échelles différentes.
- **Reranker sur 30 candidats :** le cours conseille environ 50 ; 30 garde une latence acceptable sur CPU.
- **Sources ordonnées** (meilleure en premier, 2e meilleure en dernier) à cause de l'effet « lost in the middle ».
- **Sécurité :**
  - sources entre balises et traitées comme des données ;
  - sortie JSON imposée ;
  - citations vérifiées par le code ;
  - outils en lecture seule (aucune action possible).
- **Workflow d'abord, agent ensuite :** l'agent n'est gardé que si l'évaluation montre qu'il fait mieux que la chaîne fixe, pour un coût et une latence acceptables.

## Structure
```
src/rag/   config, ingest, chunk, explore, index, retrieve, llm, schemas, generate (workflow), agent
eval/      golden.jsonl, run_eval.py, metrics.py, ERROR_ANALYSIS.md, résultats
data/      DATA_CARD.md (+ fichiers générés, non commités)
```

## Limites
Voir `eval/ERROR_ANALYSIS.md`.

## Rendu
```bash
git add -A && git commit -m "v1.0" && git tag v1.0 && git push --tags   # avant mer. 2 déc. 23:59
```
