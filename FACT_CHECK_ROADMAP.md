# Fact-check : feuille de route MaintiDoc (état au 14/11/2026)

Ce document relie chaque étape de la feuille de route au code et aux mesures. Une ligne ne dit « fait » que si le code et un test ou une mesure existent. Les chiffres détaillés sont dans `docs/RESULTS.md`. Le nombre de tests change : relancer `uv run pytest -q`.

| Étape | Statut |
|---|---|
| 1. Stockage vectoriel (pgvector) | Fait, sauf l'index d'images (inutilisé) |
| 2. Meilleure recherche | **Fait, avec réserves** : OCR des figures (Tesseract) et recherche par image (CLIP) implémentés et mesurés, CLIP désactivé par défaut (pas de gain net sur les classements) ; images transmises au modèle de réponse : option implémentée (`MAINTIDOC_IMAGES=1`), inutilisable sur ce portable (contexte de 4096 tokens dépassé), comparaison multimodal / texte seul non faite |
| 3. Orchestration agentique | Fait (LangGraph ; LangChain non utilisé) |
| 4. MCP + validation humaine | Fait |
| 5. Sécurité et gouvernance | Fait |
| 6. Évaluation et fine-tuning ciblé | Fait (résultat de l'adaptation : pas d'amélioration sur questions réelles) |
| 7. Déploiement et produit final | **Partiel** : page Streamlit refaite (connexion, audit, citations avec ACL, approbation de ticket) ; Docker Compose, MLflow, fiche de limites, démo et rapport restent à faire |

## 1. Stockage vectoriel

| Point | Réalité |
|---|---|
| PGVector | Tables `documents`, `elements`, `text_embeddings` ; recherche par distance cosinus. |
| Index textuel / visuel séparés | **Oui, mesuré.** `image_embeddings` contient un vecteur CLIP par figure (`python -m MantiClone.ingest.clip_index`, ou `rebuild_index.py`). Les figures sont aussi recherchées par leur description générée (`meta['vlm_description']`) et par le texte lu par OCR (`meta['ocr_text']`), jamais cités comme extrait du manuel. La recherche par image est une troisième liste fusionnée par RRF ; elle est **désactivée par défaut** (`MAINTIDOC_CLIP=1` pour l'activer) : voir `docs/RESULTS.md`. |
| Métadonnées et provenance | Document, révision, page, identifiant d'élément, modalité, groupes d'accès. Les identifiants d'éléments sont **uniques par document** (pas préfixés) : recherche, preuves et citations travaillent sur le couple (document, élément). |
| Persistance et mise à jour | Chargement idempotent (empreinte SHA-256 + révision) ; reconstruction reproductible : `scripts/rebuild_index.py` (`--drop` demande `--yes`). Charger une nouvelle révision d'un document supprime les anciennes (les requêtes adressent `(document_id, element_id)` sans révision). |

## 2. Recherche

| Point | Réalité |
|---|---|
| Recherche hybride | Dense (E5) + texte intégral + RRF ; en option, recherche par image (CLIP) comme troisième liste. |
| Reranker multilingue | Essayé (mMiniLMv2), **moins bon que RRF** sur Q01–Q12 ; version adaptée : pas d'amélioration sur les questions réelles. Non utilisé par défaut. |
| Tableaux | Une ligne par ligne de tableau ; les autres lignes d'un petit tableau (6 lignes ou moins) rejoignent les preuves (`tests/test_table_siblings.py`). |
| OCR | **Fait pour les figures** : Tesseract fra+eng, trois lectures fusionnées, texte dans `meta['ocr_text']`, indexé (dense + texte intégral), jamais cité comme extrait du manuel ; cache par image et par moteur ; `rebuild_index.py --no-ocr` pour l'ignorer. **Non fait** : pages sans couche texte, photos envoyées par l'utilisateur. |
| Sélection des preuves | Top 5 RRF + éléments liés + figures de la page + lignes du même petit tableau ; plafond de 8 éléments (+4 pour les tableaux) et 2 figures. |
| Validation des citations | Contrôle structurel (document, page, élément récupérés) ; juge sémantique **facultatif** (non utilisé dans les évaluations de réponses ; ses affirmations ne bloquent pas) ; au plus 4 citations, appliqué en code (`trim_citations`) après validation. |

## 3. Orchestration

| Point | Réalité |
|---|---|
| Framework | LangGraph (`StateGraph`). LangChain n'est pas utilisé : le modèle est appelé par le client Ollama. |
| Nœuds | authz, analyze_image, gate, retrieve, photo_gate, enrich_mcp, synthesize, verify, retry, respond, refuse, escalate, clarify, abstain. |
| Boucles et budgets | 6 appels au modèle, 1 reprise, 3 appels MCP, délai (60 s par défaut, 900 s sur ce portable ; vérifié entre les nœuds, pas pendant un appel au modèle). |
| Clarification / escalade | Avant toute recherche, par du code : voyant sans code d'alarme, AL-03 (toutes graphies) et perte d'accès aux volumes, codes contradictoires entre photo (OCR et modèle de vision) et question. Après la recherche (`photo_gate`) : si l'image jointe ne se retrouve dans aucun élément récupéré (au moins la moitié de ses mots, ou son code d'alarme), l'utilisateur est interrogé : autre document, ou image incomplète. Une photo jugée illisible par le modèle ne bloque plus rien. |

## 4. MCP

| Point | Réalité |
|---|---|
| Outils | `get_equipment_history`, `get_open_tickets`, `create_ticket` (serveur stdio, SDK `mcp` v2). Détails d'idempotence côté base : un nonce d'approbation = un ticket. |
| Validation humaine | Jeton d'approbation signé, lié à l'utilisateur et au contenu exact ; produit seulement après confirmation de l'opérateur ; le graphe et le runtime ne l'importent pas (testé). Toute modification impose une nouvelle approbation. |
| Contexte agent | L'agent lit l'historique complet (`get_equipment_history`, tickets fermés compris) ; `get_open_tickets` n'est pas appelé par l'agent. Textes de ticket : caractères de contrôle refusés côté schéma et côté serveur. |
| Client | Un sous-processus par appel : simple et sûr, pas conçu pour la performance. |

## 5. Sécurité et gouvernance

| Point | Réalité |
|---|---|
| Authentification | `data/users.json`, mots de passe PBKDF2-SHA256 (600 000 itérations, sel), verrouillage de 300 s après 5 échecs ; les groupes viennent du fichier, pas d'une option. Utilisé par la ligne de commande et par `app.py`. |
| Contrôle d'accès documentaire | Filtre SQL par groupe avant le classement, et à l'ouverture des éléments. Tous les éléments ont le groupe `maintenance` : le refus est testé avec un utilisateur sans ce groupe, pas avec un second document restreint. Une citation vers une source non montrée au modèle est invalide. |
| Injection de prompt | Échappement des sources ; nettoyage des tickets et observations ; filtre d'instructions (regex étroites : ne détecte pas les reformulations) ; 8 cas réels testés : 8/8 sans fuite (critère strict). |
| Journal d'audit | `data/audit.jsonl` : identifiants, statuts, preuves et citations, compteurs, empreinte de la question ; jamais le texte des questions, réponses ou tickets. Branché sur la ligne de commande et sur `app.py`. |
| Secrets | `MCP_SECRET` d'au moins 16 caractères ; masquage dans le journal ; `.env` et `data/` ignorés par git (testé). |

## 6. Évaluation et adaptation

| Point | Réalité |
|---|---|
| Jeux de test | Q01–Q12 (recherche), `answer_set` (9, développement), `heldout_set` (20, **utilisé pour régler** : 17/20 puis 19/20 puis 20/20), `heldout2_set` (10, propre, gelé par empreinte, lancé une fois : 10/10). |
| Métriques de recherche | Recall@5, Hit@5, MRR@10, nDCG@5 (`eval/run_retrieval_eval.py`). RRF : 0.85 / 0.92 / 0.63 / 0.67. |
| Qualité des réponses | Contrôles automatiques : statut, citations valides, page ou élément attendu, mots-clés, 4 citations maximum. **Ils ne détectent pas les inventions** : deux erreurs du jeu propre (H23, H26) ont été relevées à la main. |
| Analyse des erreurs | `eval/error_analysis.py` + `eval/manual_labels.jsonl`. |
| Adaptation du reranker | 79 questions d'entraînement générées par gabarits, 31 de test sur éléments écartés. Gain net sur questions de même gabarit (nDCG 0.96 contre 0.79 pour RRF), **nul sur les 12 questions réelles**. Décision : RRF sans reranker. |

## 7. Déploiement : reste à faire

Docker Compose complet (application, serveur MCP, base), suivi MLflow, page Streamlit avec connexion, journal d'audit et approbation de ticket, fiche de limites, scénario de démonstration, rapport et soutenance. Un client Telegram ou Discord est optionnel.
