# Data card : fiches Service-Public, thème Logement

## Source
- **Jeu de données :** [`AgentPublic/service-public`](https://huggingface.co/datasets/AgentPublic/service-public) (DINUM / AgentPublic), dérivé des fiches pratiques de [service-public.gouv.fr](https://www.service-public.gouv.fr), publiées sur data.gouv.fr.
- **Licence :** Licence Ouverte / Etalab 2.0 (réutilisation libre avec mention de la source).
- **Langue :** français.

## Pourquoi ce corpus
- Ce sont des textes officiels, à jour et en français, sur des questions concrètes que se posent les citoyens. C'est exactement le cas d'usage d'un assistant RAG avec citations.
- Le **thème Logement** donne un ensemble cohérent : préavis, dépôt de garantie, bail, charges, expulsion, aides. Beaucoup de questions demandent de croiser plusieurs fiches, ce qui teste bien la recherche.
- Chaque fiche a un identifiant stable (ex. `F31269`) et une URL. On peut donc citer les sources et vérifier facilement les réponses.

## Sélection
1. Fiches dont l'identifiant commence par `F` (fiches pratiques et questions-réponses), public **Particuliers**, thème contenant **Logement**.
2. Reconstruction de chaque fiche entière à partir des chunks du dataset (introduction + sections avec leur titre, colonne `context`) : on refait notre propre découpage et nos propres embeddings, on ne reprend pas ceux de DINUM.
3. Suppression des fiches quasi vides (moins de 200 caractères).
4. Si plus de 500 fiches restent : on garde **toutes les fiches citées dans le golden set**, puis on complète par un tirage aléatoire (graine 42) jusqu'à 500.

## Nettoyage
- Normalisation des espaces (espaces insécables, espaces multiples, lignes vides en trop).
- Pas d'autre transformation : on garde le texte officiel tel quel.
- Lecture des données avant de choisir le découpage : `uv run python -m rag.explore` affiche 20 fiches et 20 chunks au hasard.

## Découpage (chunking)
- On coupe d'abord sur les paragraphes, puis on regroupe jusqu'à **environ 500 tokens** (tokenizer de `bge-m3`), avec **environ 75 tokens (15 %) de recouvrement**. Cela respecte la recommandation du cours (300 à 800 tokens, 10 à 20 % de recouvrement).
- Chaque chunk commence par `Fiche : <titre>` (« contextual chunk ») : un extrait reste compréhensible même sans le reste de la fiche.
- **Pourquoi 500 et pas 1024 (le découpage de DINUM) :** des chunks plus petits sont plus précis pour la recherche, et 5 chunks de 500 tokens tiennent largement dans le contexte du modèle.

## Statistiques
À remplir avec `data/stats.json`, généré par `rag.ingest` et `rag.chunk` :

| | Valeur |
|---|---|
| Fiches disponibles dans le thème | … |
| Fiches retenues | … |
| Mots (médiane / min / max par fiche) | … |
| Nombre de chunks | … |
| Tokens par chunk (médiane / max) | … |

## Limites connues
- **Données à date fixe :** les montants et les règles changent (ex. plafonds des frais d'agence). Le corpus reflète la date du dataset.
- **Seulement des cas généraux :** pas de dossier personnel. Les fiches renvoient souvent vers des simulateurs, que le système ne peut pas utiliser.
- **Un seul thème :** toute question hors du logement doit mener à une abstention.
- **Pas de données personnelles :** ce sont des textes publics.
